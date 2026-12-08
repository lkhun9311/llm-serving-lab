"""Seeded request lifecycles over vLLM's OffloadingConnector with a KV content model.

The scheduler, both OffloadingConnector roles, and the CPUOffloadingManager run
for real.
Only the transfer backend and the model are simulated.
The backend completes store and load jobs in a random order and can fail async
loads.
The model tracks what every GPU block and CPU chunk holds.
Each position holds a hash of the token prefix up to it, so a forward pass that
reads a block can tell whether the KV there belongs to the request.

Invariants:
- a forward pass reads only positions whose content matches the request,
- no forward pass reads or writes a block while a load into it is in flight,
- no forward pass writes a block while a store reads from it,
- block ref counts match the requests holding the blocks,
- every output token matches the request and position,
- every request not aborted finishes exactly once.

Import this module with the pinned vLLM checkout on sys.path, because it uses
vLLM's own offloading connector test utilities.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    RequestRunner,
    make_kv_cache_group,
    sliding_window_layer,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
)
from vllm.sampling_params import SamplingParams
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_offload.base import GPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

EOS_TOKEN_ID = 50256
GARBAGE = -1


class InvariantError(AssertionError):
    def __init__(self, msg: str, kind: str):
        super().__init__(msg)
        self.kind = kind


def expected_token(req_id: str, index: int) -> int:
    """Token the simulated model emits at output position `index`."""
    n = int(req_id.rsplit("-", 1)[1])
    return 1 + (n * 997 + index) % 40000


@dataclass
class Config:
    async_scheduling: bool = True
    policy: str = "recompute"
    block_size: int = 4
    num_gpu_blocks: int = 24
    num_cpu_chunks: int = 32
    steps: int = 80
    max_tokens: int = 6
    fail_load_rate: float = 0.2
    sync_load_budget_bytes: int = 0
    blocks_per_chunk: int = 1
    # vLLM's default is True; RequestRunner defaults to False for older tests.
    offload_prompt_only: bool = False
    token_budget: int | None = None
    # A second KV group with this sliding window, or a single full-attention group.
    sliding_window: int | None = None
    complete_rate: float = 0.5
    weights: dict[str, int] = field(default_factory=lambda: {"add": 3, "step": 6, "abort": 1})


@dataclass
class _Job:
    kind: str
    gpu_blocks: list[int]
    chunks: list[tuple[int, int]]
    snapshot: list[list[int]] | None = None
    req_id: str | None = None


class OffloadLifecycle:
    def __init__(self, seed: int, config: Config | None = None):
        self.seed = seed
        self.cfg = config or Config()
        self.rng = random.Random(seed)
        cfg = self.cfg
        self.runner = RequestRunner(
            block_size=cfg.block_size,
            num_gpu_blocks=cfg.num_gpu_blocks,
            async_scheduling=cfg.async_scheduling,
            blocks_per_chunk=cfg.blocks_per_chunk,
            kv_cache_groups=self._groups(),
            extra_config_overrides={
                "sync_load_budget_bytes": cfg.sync_load_budget_bytes,
                "offload_prompt_only": cfg.offload_prompt_only,
            },
        )
        self.manager = CPUOffloadingManager(num_chunks=cfg.num_cpu_chunks, enable_events=True)
        self.runner.connector_scheduler.manager = self.manager
        self.sched = self.runner.scheduler
        self.sched.recompute_kv_load_failures = cfg.policy == "recompute"
        if cfg.token_budget is not None:
            self.sched.max_num_scheduled_tokens = cfg.token_budget
        self.wc = self.runner.worker_connector
        self.handler = self.runner.offloading_spec.handler
        self._wrap_handler()
        self._check_pool()

        bs = cfg.block_size
        self.gpu: dict[int, list[int]] = {}
        self.cpu: dict[tuple[int, int], list[int]] = {}
        self.jobs: dict[int, _Job] = {}
        self.prefixes = [[self.rng.randint(1, 30000) for _ in range(6 * bs)] for _ in range(3)]
        self.next_id = 0
        self.tokens: dict[str, list[int]] = {}
        self.hashes: dict[str, list[int]] = {}
        self.emitted: dict[str, list[int]] = {}
        self.finished: Counter[str] = Counter()
        self.errored: set[str] = set()
        self.aborted: set[str] = set()
        self.all_ids: list[str] = []
        self.prev: tuple | None = None
        self.trace: list[str] = []
        self.stats: Counter[str] = Counter()

    def _check_pool(self) -> None:
        """Refuse a GPU pool that vLLM's startup check would refuse.

        The longest request here has a 6-block shared prefix, a tail of up to
        3 blocks, and max_tokens outputs.
        vLLM sizes the pool so one request of max_model_len fits alone, with
        the per-group need from max_allocated_blocks_per_request.
        A smaller pool stalls requests that a real engine would never admit.
        """
        cfg = self.cfg
        longest = 9 * cfg.block_size + cfg.max_tokens
        # token_budget changes only the scheduler's per-step limit.
        # The sliding-window cap, at startup and at admission, still follows
        # max_num_batched_tokens, so the check keeps that value.
        vc = self.sched.vllm_config
        saved = vc.model_config.max_model_len
        vc.model_config.max_model_len = longest
        try:
            groups = self.sched.kv_cache_config.kv_cache_groups
            need = sum(g.max_allocated_blocks_per_request(vc) for g in groups)
        finally:
            vc.model_config.max_model_len = saved
        # One block is the null block.
        if need > cfg.num_gpu_blocks - 1:
            raise ValueError(
                f"{cfg.num_gpu_blocks} GPU blocks cannot hold one {longest}-token "
                f"request ({need} blocks plus the null block)"
            )

    def _groups(self):
        """KV groups: full attention, plus sliding window when configured."""
        if self.cfg.sliding_window is None:
            self.windows: list[int | None] = [None]
            return None
        spec = {"block_size": self.cfg.block_size, "num_kv_heads": 1, "head_size": 1}
        spec["dtype"] = torch.float32
        self.windows = [None, self.cfg.sliding_window]
        return [
            make_kv_cache_group(["full"], AttentionSpec(**spec)),
            make_kv_cache_group(
                ["swa"], sliding_window_layer(sliding_window=self.cfg.sliding_window, **spec)
            ),
        ]

    # Backend.

    def _wrap_handler(self) -> None:
        h = self.handler
        submit_store, submit_load = h.submit_store, h.submit_load
        complete_jobs = h.complete_jobs

        def store(job_id, device_ptrs, dst_spec):
            ok = submit_store(job_id, device_ptrs, dst_spec)
            gpu_spec, _ = h.transfer_specs[job_id]
            blocks = [int(b) for b in gpu_spec.block_ids]
            chunks = self._slots(gpu_spec, dst_spec, job_id)
            snap = [list(self.gpu.get(b, [GARBAGE] * self.cfg.block_size)) for b in blocks]
            self.jobs[job_id] = _Job("store", blocks, chunks, snapshot=snap)
            self.stats["store"] += 1
            self.trace.append(f"  submit store {job_id} blocks={blocks} slots={chunks}")
            return ok

        def load(job_id, src_spec, device_ptrs, expedited=False):
            ok = submit_load(job_id, src_spec, device_ptrs, expedited)
            _, gpu_spec = h.transfer_specs[job_id]
            blocks = [int(b) for b in gpu_spec.block_ids]
            chunks = self._slots(gpu_spec, src_spec, job_id)
            self.jobs[job_id] = _Job("load", blocks, chunks)
            self.stats["sync_load" if expedited else "async_load"] += 1
            self.trace.append(
                f"  submit load {job_id} blocks={blocks} slots={chunks} sync={expedited}"
            )
            # A sync load failure is fatal by design, so only async loads fail.
            if not expedited and self.rng.random() < self.cfg.fail_load_rate:
                h._failing_jobs.add(job_id)
                self.stats["failed_load"] += 1
            return ok

        def complete(job_ids):
            for job_id in sorted(job_ids):
                if job_id not in h.waiting_jobs:
                    continue
                job = self.jobs.pop(job_id)
                failed = job_id in h._failing_jobs
                if job.kind == "store":
                    for chunk, content in zip(job.chunks, job.snapshot, strict=True):
                        self.cpu[chunk] = content
                else:
                    for b, chunk in zip(job.gpu_blocks, job.chunks, strict=True):
                        src = self.cpu.get(chunk)
                        if failed or src is None:
                            self.gpu[b] = [GARBAGE] * self.cfg.block_size
                        else:
                            self.gpu[b] = list(src)
                self.trace.append(
                    f"  complete job {job_id} {job.kind} blocks={job.gpu_blocks} "
                    f"chunks={job.chunks} failed={failed}"
                )
            complete_jobs(job_ids)

        h.submit_store, h.submit_load, h.complete_jobs = store, load, complete

    def _slots(self, gpu_spec: GPULoadStoreSpec, cpu_spec, job_id: int) -> list:
        """CPU slots (chunk, block within chunk) aligned with the GPU blocks.

        GPU blocks and chunks are both ordered by KV group.
        Within a group the first GPU block may start inside its chunk, so the
        leading slots of that chunk are skipped.
        This mirrors RequestRunner._parse_transfers in vLLM's offloading tests.
        """
        bpc = self.cfg.blocks_per_chunk
        slots = [(int(c), i) for c in cpu_spec.block_ids for i in range(bpc)]
        sizes = gpu_spec.group_sizes or [len(gpu_spec.block_ids)]
        at = 0
        for size, first in zip(sizes, gpu_spec.block_indices, strict=True):
            skip = int(first) % bpc
            del slots[at : at + skip]
            at += size
        if at != len(gpu_spec.block_ids) or at != len(slots):
            self._fail(
                f"job {job_id} maps {len(gpu_spec.block_ids)} GPU blocks "
                f"(groups {list(sizes)}) to {len(slots)} chunk slots",
                "transfer_shape",
            )
        return slots

    def _busy(self, kind: str) -> set[int]:
        return {b for j in self.jobs.values() if j.kind == kind for b in j.gpu_blocks}

    # Requests.

    def _token_at(self, rid: str, pos: int) -> int:
        prompt = self.tokens[rid]
        if pos < len(prompt):
            return prompt[pos]
        return expected_token(rid, pos - len(prompt))

    def _hash_at(self, rid: str, pos: int) -> int:
        hs = self.hashes[rid]
        while len(hs) <= pos:
            prev = hs[-1] if hs else 0
            hs.append(hash((prev, self._token_at(rid, len(hs)))))
        return hs[pos]

    def _add(self) -> None:
        bs = self.cfg.block_size
        base = self.rng.choice(self.prefixes)
        shared = self.rng.randint(0, len(base) // bs) * bs
        tail = [self.rng.randint(30001, 40000) for _ in range(self.rng.randint(1, 3 * bs))]
        prompt = base[:shared] + tail
        self.next_id += 1
        rid = f"off-{self.next_id}"
        sp = SamplingParams(max_tokens=self.cfg.max_tokens)
        sp.update_from_generation_config({}, EOS_TOKEN_ID)
        req = Request(
            request_id=rid,
            prompt_token_ids=prompt,
            sampling_params=sp,
            pooling_params=None,
            block_hasher=self.runner._block_hasher,
        )
        self.tokens[rid] = prompt
        self.hashes[rid] = []
        self.emitted[rid] = []
        self.all_ids.append(rid)
        self.sched.add_request(req)
        self.trace.append(f"add {rid} prompt={len(prompt)} shared={shared}")

    def _abort(self) -> None:
        live = [r for r in self.all_ids if r in self.sched.requests]
        if not live:
            return
        rid = self.rng.choice(live)
        self.aborted.add(rid)
        self.sched.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
        self.trace.append(f"abort {rid}")

    def _reset(self) -> None:
        connector = self.rng.random() < 0.5
        ok = self.sched.reset_prefix_cache(reset_connector=connector)
        self.trace.append(f"reset_prefix_cache connector={connector} ok={ok}")
        self.stats["reset_ok" if ok else "reset_refused"] += 1

    # Engine step.

    def _forward(self, out) -> dict[str, int | None]:
        bs = self.cfg.block_size
        loading, storing = self._busy("load"), self._busy("store")
        tokens: dict[str, int | None] = {}
        null = self.sched.kv_cache_manager.block_pool.null_block.block_id
        for rid, n in out.num_scheduled_tokens.items():
            req = self.sched.requests[rid]
            end = req.num_computed_tokens
            start = end - n
            groups = self.sched.kv_cache_manager.get_block_ids(rid)
            for block_ids, window in zip(groups, self.windows, strict=True):
                # A query at position p attends to [p - window + 1, p].
                lo = 0 if window is None else max(0, start - window + 1)
                self._forward_group(rid, block_ids, lo, start, end, null, loading, storing)
            if req.is_prefill_chunk:
                tokens[rid] = None
            else:
                pending = max(req.num_output_placeholders - 1, 0)
                tokens[rid] = expected_token(rid, len(req.output_token_ids) + pending)
        return tokens

    def _forward_group(self, rid, block_ids, lo, start, end, null, loading, storing):
        bs = self.cfg.block_size
        for pos in range(lo, end):
            b = block_ids[pos // bs]
            if b == null:
                self._fail(
                    f"{rid} needs position {pos} but holds the null block there "
                    f"(start={start}, blocks={block_ids})",
                    "null_block_in_window",
                )
            if pos < start:
                if b in loading:
                    self._fail(f"{rid} reads block {b} during a load", "read_during_load")
                got = self.gpu.get(b, [GARBAGE] * bs)[pos % bs]
                if got != self._hash_at(rid, pos):
                    self._fail(
                        f"{rid} reads wrong KV at position {pos} in block {b} "
                        f"(start={start}, blocks={block_ids})",
                        "stale_kv",
                    )
            else:
                where = f"position {pos} (start={start}, end={end}, blocks={block_ids})"
                if b in loading:
                    self._fail(
                        f"{rid} writes block {b} during a load at {where}", "write_during_load"
                    )
                if b in storing:
                    self._fail(
                        f"{rid} writes block {b} during a store at {where}", "write_during_store"
                    )
                content = self.gpu.setdefault(b, [GARBAGE] * bs)
                content[pos % bs] = self._hash_at(rid, pos)

    def _engine_step(self) -> list[str]:
        out = self.sched.schedule()
        self.stats["preempted"] += len(out.preempted_req_ids or ())
        self.stats["flush"] += len(out.kv_connector_metadata.jobs_to_flush or ())
        meta = out.kv_connector_metadata
        self.wc.handle_preemptions(meta)
        self.wc.bind_connector_metadata(meta)
        self.wc.start_load_kv(self.runner._dummy_ctx)
        tokens = self._forward(out)
        waiting = sorted(self.handler.waiting_jobs)
        done = {j for j in waiting if self.rng.random() < self.cfg.complete_rate}
        self.handler.complete_jobs(done)
        self.wc.wait_for_save()
        results = self.wc.get_transfer_results(out.finished_req_ids)
        worker_meta = self.wc.build_connector_worker_meta() or OffloadingWorkerMetadata()
        self.wc.clear_connector_metadata()
        scheduled = list(out.num_scheduled_tokens)
        mro = ModelRunnerOutput(
            req_ids=scheduled,
            sampled_token_ids=[[] if tokens[r] is None else [tokens[r]] for r in scheduled],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            kv_connector_output=KVConnectorOutput(
                finished_sending=results.finished_sending,
                finished_recving=results.finished_recving,
                kv_connector_worker_meta=worker_meta,
                failed_recving=results.failed_recving,
            ),
        )
        if self.cfg.async_scheduling:
            if self.prev is not None:
                self._record(self.sched.update_from_output(*self.prev))
            self.prev = (out, mro)
        else:
            self._record(self.sched.update_from_output(out, mro))
        self.trace.append(
            f"step scheduled={dict(out.num_scheduled_tokens)} "
            f"recv={sorted(results.finished_recving or ())} "
            f"failed={sorted(results.failed_recving or ())}"
        )
        return scheduled

    def _flush(self) -> None:
        if self.prev is not None:
            self._record(self.sched.update_from_output(*self.prev))
            self.prev = None

    def _record(self, engine_outputs) -> None:
        for eco in engine_outputs.values():
            for o in eco.outputs:
                self.emitted[o.request_id].extend(o.new_token_ids)
                if o.finish_reason is not None:
                    self.finished[o.request_id] += 1
                    if o.finish_reason.name == "ERROR":
                        self.errored.add(o.request_id)

    # Invariants.

    def check(self) -> None:
        pool = self.sched.kv_cache_manager.block_pool
        holders: Counter[int] = Counter()
        for mgr in self.sched.kv_cache_manager.coordinator.single_type_managers:
            for blocks in mgr.req_to_blocks.values():
                for b in blocks:
                    if not b.is_null:
                        holders[b.block_id] += 1
        for _, blocks in getattr(self.sched, "deferred_frees", ()):
            for b in blocks:
                if not b.is_null:
                    holders[b.block_id] += 1
        for b in pool.blocks:
            if not b.is_null and b.ref_cnt != holders[b.block_id]:
                self._fail(
                    f"block {b.block_id} ref_cnt {b.ref_cnt} but held by {holders[b.block_id]}",
                    "ref_cnt",
                )
        for rid, toks in self.emitted.items():
            want = [expected_token(rid, i) for i in range(len(toks))]
            if toks != want:
                self._fail(f"{rid} emitted {toks}, want {want}", "output")
        for rid, n in self.finished.items():
            if n > 1:
                self._fail(f"{rid} finished {n} times", "double_finish")

    def _fail(self, msg: str, kind: str) -> None:
        tail = "\n  ".join(self.trace[-30:])
        raise InvariantError(
            f"seed={self.seed} async={self.cfg.async_scheduling} "
            f"policy={self.cfg.policy}: {msg}\n  {tail}",
            kind,
        )

    # Driver.

    def run(self) -> None:
        events = list(self.cfg.weights)
        weights = [self.cfg.weights[e] for e in events]
        for _ in range(self.cfg.steps):
            event = self.rng.choices(events, weights)[0]
            if event == "add":
                self._add()
            elif event == "abort":
                self._abort()
            elif event == "reset":
                self._reset()
            else:
                self._engine_step()
            self.check()
        self.drain()

    def _progress(self) -> tuple:
        """State that changes whenever the engine makes progress."""
        reqs = tuple(
            (rid, r.status, r.num_computed_tokens, len(r.output_token_ids))
            for rid, r in sorted(self.sched.requests.items())
        )
        jobs = tuple(sorted(self.handler.waiting_jobs))
        return reqs, jobs, sum(self.finished.values())

    def _stuck(self) -> dict:
        return {
            rid: (r.status.name, r.num_computed_tokens, r.num_prompt_tokens)
            for rid, r in self.sched.requests.items()
        }

    def drain(self, idle_steps: int = 50, max_steps: int = 20000) -> None:
        """Run until no request or job is left.

        A run is stuck when its state does not change for idle_steps steps.
        A run that keeps changing but outlives max_steps is reported apart,
        because long decodes under preemption can be slow without being stuck.
        """
        self.cfg.complete_rate = 1.0
        last, idle = None, 0
        for _ in range(max_steps):
            busy = (
                self.sched.requests
                or self.runner.connector_scheduler._job_statuses
                or self.sched.finished_req_ids
                or self.handler.waiting_jobs
            )
            if not busy and self.prev is None:
                break
            scheduled = self._engine_step()
            if not scheduled:
                self._flush()
            self.check()
            state = self._progress()
            idle = idle + 1 if state == last else 0
            last = state
            if idle >= idle_steps:
                self._fail(
                    f"did not drain: no progress in {idle_steps} steps: {self._stuck()}",
                    "did_not_drain",
                )
        else:
            self._fail(
                f"still running after {max_steps} drain steps: {self._stuck()}",
                "drain_budget",
            )
        self._flush()
        self.check()
        for rid in self.all_ids:
            if rid in self.aborted:
                continue
            if self.finished[rid] != 1:
                self._fail(f"{rid} finished {self.finished[rid]} times", "missing_finish")
            if rid in self.errored:
                if self.cfg.policy != "fail":
                    self._fail(f"{rid} ended with an error under recompute", "error_finish")
                continue
            if len(self.emitted[rid]) != self.cfg.max_tokens:
                self._fail(
                    f"{rid} emitted {len(self.emitted[rid])} of {self.cfg.max_tokens}",
                    "short_output",
                )
