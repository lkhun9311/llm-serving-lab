"""Seeded fault injection over vLLM's KV-load request lifecycle.

The scheduler runs for real; the KV connector and the model runner are simulated.
Each step picks one event: a new request, a scheduler step, a load report from
the simulated worker, or an abort from outside.
Invariants are checked after every event, and the run ends by draining every
request and requiring the scheduler to be empty.

Import this module with the pinned vLLM checkout on sys.path, because it uses
vLLM's own scheduler test utilities.
"""

from __future__ import annotations

import random
from collections import Counter, deque
from dataclasses import dataclass, field

from tests.v1.kv_connector.unit.utils import (
    assert_scheduler_empty,
    create_mock_connector,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

BLOCK_SIZE = 16
EOS_TOKEN_ID = 50256


class InvariantError(AssertionError):
    """Raised with the event trace when an invariant fails.

    `kind` names the invariant; `stuck` describes requests left after a failed
    drain, so a known upstream defect can be matched by its exact signature.
    """

    def __init__(
        self,
        msg: str,
        kind: str = "",
        stuck: dict | None = None,
        free_blocks: int | None = None,
    ):
        super().__init__(msg)
        self.kind = kind
        self.stuck = stuck or {}
        self.free_blocks = free_blocks


@dataclass
class Config:
    policy: str = "recompute"
    # GPU deployments default to the async scheduler; the CPU platform does not.
    # Set it explicitly so the result does not depend on which platform vLLM detects.
    async_scheduling: bool = True
    # Batches in flight before the oldest result is consumed.
    # The engine core uses max_concurrent_batches, 2 under the async scheduler.
    # None picks 2 for async and 1 for sync.
    inflight_depth: int | None = None
    num_blocks: int = 64
    # Below the longest prompt plus its output, chunked prefill splits prefills.
    max_num_batched_tokens: int = 4096
    steps: int = 60
    max_prompt_blocks: int = 6
    max_tokens: int = 3
    # Relative weights of the events picked at each step.
    weights: dict[str, int] = field(
        default_factory=lambda: {
            "add": 3,
            "step": 5,
            "report": 3,
            "abort": 1,
        }
    )

    @property
    def depth(self) -> int:
        if self.inflight_depth is not None:
            return self.inflight_depth
        return 2 if self.async_scheduling else 1


def expected_token(req_id: str, index: int) -> int:
    """Token the simulated model emits at output position `index`.

    It depends on the request and the position, so a duplicated, dropped,
    reordered or stale token shows up as a mismatch in the output check.
    It stays below the EOS id, so it never stops a request early.
    """
    n = int(req_id.rsplit("-", 1)[1])
    return 1 + (n * 997 + index) % 40000


@dataclass
class _Load:
    """A load the simulated worker has started and not yet reported."""

    req_id: str
    is_async: bool


class LifecycleFuzz:
    def __init__(self, seed: int, config: Config | None = None):
        self.seed = seed
        self.cfg = config or Config()
        self.rng = random.Random(seed)
        vllm_config = create_vllm_config(
            kv_load_failure_policy=self.cfg.policy,
            max_num_batched_tokens=self.cfg.max_num_batched_tokens,
            max_num_seqs=16,
            block_size=BLOCK_SIZE,
        )
        vllm_config.scheduler_config.async_scheduling = self.cfg.async_scheduling
        self.sched = create_scheduler(vllm_config, num_blocks=self.cfg.num_blocks)
        self.trace: list[str] = []
        # req_id -> external tokens the connector claims on the first lookup.
        self.external: dict[str, int] = {}
        self.async_load: dict[str, bool] = {}
        self.looked_up: set[tuple[str, int]] = set()
        self.pending: dict[str, _Load] = {}
        self.sync_loaded: set[tuple[str, int]] = set()
        self.load_started: set[tuple[str, int]] = set()
        # Request IDs restart at 1 in every run, so a seed reproduces alone.
        self.next_id = 0
        self.sync_failed: set[str] = set()
        self.hit_invalid: set[str] = set()
        self.hit_sync_invalid: set[str] = set()
        self.local_hit: dict[str, int] = {}
        # Block IDs the connector actually loads for the current attempt, captured
        # when the load starts; only these can be reported as failed.
        self.ext_blocks: dict[str, list[int]] = {}
        self.granted: dict[str, int] = {}
        # Finish outputs seen after the request was aborted from outside.
        self.finished_after_abort: Counter[str] = Counter()
        self.finished_outputs: Counter[str] = Counter()
        self.aborted: set[str] = set()
        self.all_ids: list[str] = []
        # Scheduled batches whose model output has not been consumed yet.
        self.inflight: deque[dict] = deque()
        # Worker reports waiting to ride on the next consumed model output.
        self.report_buffer = {"finished": set(), "invalid": set(), "failed": set()}
        # Tokens the scheduler has emitted per request, in order.
        self.emitted: dict[str, list[int]] = {}
        self._install_connector()

    # Simulated connector.

    def _install_connector(self) -> None:
        c = create_mock_connector()
        c.get_loaded_kv_cache_group_ids.return_value = (0,)
        c.request_finished.return_value = (False, None)
        c.take_events.return_value = ()
        # A bare Mock returns a truthy Mock for any method, which silently changes scheduling.
        # For example, a truthy has_pending_block_frees() disables preemption.
        # Every method the scheduler reads is pinned to the KVConnectorBase_V1 consumer default.
        c.has_pending_block_frees.return_value = False
        c.has_pending_push_work.return_value = False
        c.requires_kv_delivery.return_value = False
        c.register_finished_partial_tail.return_value = False
        c.get_kv_connector_stats.return_value = None
        c.request_finished_all_groups.return_value = (False, None)
        c.on_new_request.return_value = None
        c.may_load_async.side_effect = lambda request: self.async_load.get(
            request.request_id, True
        ) and bool(self.external.get(request.request_id, 0))

        def matched(request: Request, num_computed_tokens: int):
            rid = request.request_id
            # Preemption resets num_computed_tokens, so each attempt starts fresh.
            # A request that was looked up but not admitted is looked up again on
            # a later schedule(), and a real connector answers that call too.
            # The answer is recomputed from the current local hit each time.
            # Once this attempt's load has started, the connector offers nothing more.
            # A failed load is then recomputed locally instead of loaded again.
            attempt = (rid, request.num_preemptions)
            if attempt in self.load_started or attempt in self.sync_loaded:
                return 0, False
            if attempt not in self.looked_up:
                self.looked_up.add(attempt)
                self.ext_blocks.pop(rid, None)
            ext = self.external.get(rid, 0)
            # The connector can only offer full blocks beyond the local hit,
            # and never the whole prompt.
            ext = min(ext, request.num_prompt_tokens - 1 - num_computed_tokens)
            ext -= ext % BLOCK_SIZE
            ext = max(ext, 0)
            # Remember where the external range starts and how long it is.
            # Only blocks in that range are loaded by the worker, so only they
            # can be reported as failed.
            self.local_hit[rid] = num_computed_tokens
            self.granted[rid] = ext
            return ext, self.async_load.get(rid, True) and ext > 0

        c.get_num_new_matched_tokens.side_effect = matched
        self.sched.connector = c

    # Events.

    def _add(self) -> None:
        n_blocks = self.rng.randint(2, self.cfg.max_prompt_blocks)
        shared = self.rng.choice([0, BLOCK_SIZE, 2 * BLOCK_SIZE])
        num_tokens = n_blocks * BLOCK_SIZE + self.rng.randint(1, BLOCK_SIZE - 1)
        self.next_id += 1
        req = create_request(
            request_id=self.next_id,
            num_tokens=num_tokens,
            common_prefix_len=min(shared, num_tokens - 1),
            max_tokens=self.cfg.max_tokens,
            block_size=BLOCK_SIZE,
        )
        rid = req.request_id
        self.external[rid] = self.rng.randint(0, n_blocks) * BLOCK_SIZE
        self.async_load[rid] = self.rng.random() < 0.7
        self.all_ids.append(rid)
        self.sched.add_request(req)
        self.trace.append(
            f"add {rid} tokens={num_tokens} shared={shared} "
            f"external={self.external[rid]} async={self.async_load[rid]}"
        )

    def _start_new_loads(self) -> None:
        """Every request now waiting for remote KV has a load in flight.

        The worker starts one load per request and reports it exactly once.
        A reported request can still read WAITING_FOR_REMOTE_KVS until the
        scheduler processes the report, so it must not be counted again.
        """
        for req in list(self.sched.kv_holding_waiting):
            rid = req.request_id
            attempt = (rid, req.num_preemptions)
            if (
                req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and attempt not in self.load_started
            ):
                self.load_started.add(attempt)
                self._capture_ext_blocks(req)
                self.pending[rid] = _Load(rid, True)

    def _schedule_half(self) -> dict:
        """schedule(), then everything the worker fixes at launch time.

        The sampled token of each request is decided here from the request's
        state right after schedule(), the way the GPU step is launched.
        A sync load is performed by the forward pass of the step that first
        schedules it, so its failure is decided here and reported with this
        step's output.
        """
        out = self.sched.schedule()
        self._start_new_loads()
        scheduled = list(out.num_scheduled_tokens)
        tokens: dict[str, int | None] = {}
        sync_invalid: set[int] = set()
        failed_sync: list[str] = []
        for rid in scheduled:
            req = self.sched.requests[rid]
            if req.is_prefill_chunk:
                # schedule() already advanced num_computed_tokens; no token yet.
                tokens[rid] = None
            else:
                # The async scheduler has already added this step's placeholder.
                pending = max(req.num_output_placeholders - 1, 0)
                tokens[rid] = expected_token(rid, len(req.output_token_ids) + pending)
            attempt = (rid, req.num_preemptions)
            if (
                not self.async_load.get(rid, True)
                and self.granted.get(rid, 0)
                and attempt not in self.sync_loaded
                and (rid, req.num_preemptions) in self.looked_up
            ):
                self.sync_loaded.add(attempt)
                self._capture_ext_blocks(req)
                if self.rng.random() < 0.3:
                    ids = self._external_block_ids(req)
                    if ids:
                        bad = self.rng.choice(ids)
                        sync_invalid.add(bad)
                        failed_sync.append(f"{rid}:{bad}")
                        self.sync_failed.add(rid)
        return {
            "out": out,
            "scheduled": scheduled,
            "tokens": tokens,
            "sync_invalid": sync_invalid,
            "failed_sync": failed_sync,
        }

    def _execute_half(self, batch: dict) -> None:
        """Consume one in-flight batch: its model output plus buffered reports."""
        rb = self.report_buffer
        self.report_buffer = {"finished": set(), "invalid": set(), "failed": set()}
        invalid = batch["sync_invalid"] | rb["invalid"]
        kv_out = None
        if rb["finished"] or invalid or rb["failed"]:
            kv_out = KVConnectorOutput(
                finished_recving=set(rb["finished"]),
                invalid_block_ids=invalid,
                failed_recving=set(rb["failed"]),
            )
        # vLLM applies an invalid block to every request that holds it.
        if invalid:
            for req in list(self.sched.running) + list(self.sched.kv_holding_waiting):
                (ids,) = self.sched.kv_cache_manager.get_block_ids(req.request_id)
                if invalid & set(ids):
                    self.hit_invalid.add(req.request_id)
                if batch["sync_invalid"] & set(ids):
                    self.hit_sync_invalid.add(req.request_id)
        scheduled = batch["scheduled"]
        mro = ModelRunnerOutput(
            req_ids=scheduled,
            sampled_token_ids=[
                [] if batch["tokens"][r] is None else [batch["tokens"][r]]
                for r in scheduled
            ],
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            kv_connector_output=kv_out,
        )
        self._record_outputs(self.sched.update_from_output(batch["out"], mro))

    def _engine_step(self) -> tuple[list[str], list[str]]:
        """One engine-core iteration with a batch queue of `depth`.

        Schedule a new batch; once `depth` batches are in flight, or nothing
        new was scheduled, consume the oldest one.
        """
        batch = self._schedule_half()
        self.inflight.append(batch)
        if len(self.inflight) >= self.cfg.depth or not batch["scheduled"]:
            self._execute_half(self.inflight.popleft())
        return batch["scheduled"], batch["failed_sync"]

    def _step(self) -> None:
        scheduled, failed_sync = self._engine_step()
        self.trace.append(
            f"step scheduled={scheduled} sync_invalid={failed_sync} "
            f"inflight={len(self.inflight)}"
        )

    def _capture_ext_blocks(self, req: Request) -> None:
        """Record the blocks this attempt's load writes, once, at load start."""
        rid = req.request_id
        if rid in self.ext_blocks:
            return
        (block_ids,) = self.sched.kv_cache_manager.get_block_ids(rid)
        first = self.local_hit.get(rid, 0) // BLOCK_SIZE
        last = (self.local_hit.get(rid, 0) + self.granted.get(rid, 0)) // BLOCK_SIZE
        self.ext_blocks[rid] = list(block_ids[first:last])

    def _external_block_ids(self, req: Request) -> list[int]:
        """Loaded blocks the request still holds; cache-hit blocks never qualify."""
        rid = req.request_id
        (block_ids,) = self.sched.kv_cache_manager.get_block_ids(rid)
        held = set(block_ids)
        return [b for b in self.ext_blocks.get(rid, []) if b in held]

    def _report(self) -> None:
        """A worker report for one async load, buffered onto the next output.

        Kinds: completion, completion with a failed block, request-level
        failure, or an early failed block that leaves the load in flight
        (the connector contract allows failed blocks in any pass up to and
        including the one that reports completion).
        """
        if not self.pending:
            self.trace.append("report none-pending")
            return
        rid = self.rng.choice(sorted(self.pending, key=self._order))
        kind = self.rng.choice(
            ["ok", "ok", "invalid_with_finish", "invalid_early", "failed_request"]
        )
        req = self.sched.requests.get(rid)
        invalid: set[int] = set()
        if kind in ("invalid_with_finish", "invalid_early") and req is not None:
            ids = self._external_block_ids(req)
            if ids:
                invalid.add(self.rng.choice(ids))
        self.report_buffer["invalid"] |= invalid
        if kind == "failed_request":
            self.report_buffer["failed"].add(rid)
        if kind != "invalid_early":
            self.report_buffer["finished"].add(rid)
            del self.pending[rid]
        scheduled, failed_sync = self._engine_step()
        self.trace.append(
            f"report {rid} kind={kind} invalid={sorted(invalid)} "
            f"aborted={rid in self.aborted} scheduled={scheduled} "
            f"sync_invalid={failed_sync} inflight={len(self.inflight)}"
        )

    @staticmethod
    def _order(rid: str) -> int:
        return int(rid.rsplit("-", 1)[1])

    def _abort(self) -> None:
        live = [r for r in self.all_ids if r in self.sched.requests]
        if not live:
            self.trace.append("abort none-live")
            return
        rid = self.rng.choice(live)
        self.sched.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
        self.aborted.add(rid)
        self.trace.append(f"abort {rid}")

    def _record_outputs(self, engine_outputs) -> None:
        for eco in engine_outputs.values():
            for o in eco.outputs:
                self.emitted.setdefault(o.request_id, []).extend(o.new_token_ids)
                if o.finish_reason is not None:
                    self.finished_outputs[o.request_id] += 1
                    if o.request_id in self.aborted:
                        self.finished_after_abort[o.request_id] += 1

    # Invariants.

    def check(self) -> None:
        pool = self.sched.kv_cache_manager.block_pool
        mgr = self.sched.kv_cache_manager.coordinator.single_type_managers[0]
        holders: Counter[int] = Counter()
        for blocks in mgr.req_to_blocks.values():
            for b in blocks:
                if not b.is_null:
                    holders[b.block_id] += 1
        # With batches in flight, vLLM defers returning a freed request's blocks
        # until the step that may still write them is processed.
        # Each deferred entry keeps one reference per block.
        for _, blocks in getattr(self.sched, "deferred_frees", ()):
            for b in blocks:
                if not b.is_null:
                    holders[b.block_id] += 1
        for b in pool.blocks:
            if b.is_null:
                continue
            if b.ref_cnt < 0:
                self._fail(f"block {b.block_id} ref_cnt {b.ref_cnt} < 0", kind="ref_cnt")
            if b.ref_cnt != holders[b.block_id]:
                self._fail(
                    f"block {b.block_id} ref_cnt {b.ref_cnt} but held by "
                    f"{holders[b.block_id]} request(s)",
                    kind="ref_cnt",
                )
        free_ids = {b.block_id for b in pool.free_block_queue.get_all_free_blocks()}
        for bid in holders:
            if bid in free_ids:
                self._fail(f"block {bid} is held and also in the free queue", kind="free_queue")
        for rid, toks in self.emitted.items():
            want = [expected_token(rid, i) for i in range(len(toks))]
            if toks != want:
                first = next(i for i, (a, b) in enumerate(zip(toks, want, strict=True)) if a != b)
                self._fail(
                    f"request {rid} output position {first}: got {toks[first]}, "
                    f"want {want[first]} (emitted {len(toks)} tokens)",
                    kind="output",
                )
        for rid, n in self.finished_outputs.items():
            if n > 1:
                self._fail(f"request {rid} finished {n} times", kind="double_finish")
        for rid, n in self.finished_after_abort.items():
            # A request aborted from outside must not report a finish later.
            self._fail(
                f"request {rid} reported {n} finish(es) after abort",
                kind="finish_after_abort",
            )

    def _fail(
        self,
        msg: str,
        kind: str = "",
        stuck: dict | None = None,
        free_blocks: int | None = None,
    ) -> None:
        tail = "\n  ".join(self.trace[-25:])
        raise InvariantError(
            f"seed={self.seed} policy={self.cfg.policy} "
            f"async={self.cfg.async_scheduling}: {msg}\n  {tail}",
            kind=kind,
            stuck=stuck,
            free_blocks=free_blocks,
        )

    # Driver.

    def run(self) -> None:
        events = list(self.cfg.weights)
        weights = [self.cfg.weights[e] for e in events]
        for _ in range(self.cfg.steps):
            event = self.rng.choices(events, weights)[0]
            getattr(self, f"_{event}")()
            self.check()
        self.drain()

    def drain(self, max_steps: int = 400) -> None:
        """Report every outstanding load and step until nothing is left."""
        for _ in range(max_steps):
            if self.pending:
                rid = min(self.pending, key=self._order)
                del self.pending[rid]
                self.report_buffer["finished"].add(rid)
                scheduled, failed_sync = self._engine_step()
                self.trace.append(
                    f"drain report {rid} scheduled={scheduled} sync_invalid={failed_sync}"
                )
            elif self.sched.requests or self.inflight:
                if self.sched.requests:
                    self._step()
                else:
                    self._execute_half(self.inflight.popleft())
            else:
                break
            self.check()
        if self.sched.requests or self.pending:
            stuck = {
                rid: {
                    "status": req.status.name,
                    "num_output_placeholders": req.num_output_placeholders,
                    "sync_load_failed": rid in self.sync_failed,
                    "held_invalid_block": rid in self.hit_invalid,
                    "held_sync_invalid_block": rid in self.hit_sync_invalid,
                }
                for rid, req in self.sched.requests.items()
            }
            free = self.sched.kv_cache_manager.block_pool.get_num_free_blocks()
            self._fail(
                f"did not drain: stuck={stuck} free_blocks={free} "
                f"pending={sorted(self.pending)}",
                kind="did_not_drain",
                stuck=stuck,
                free_blocks=free,
            )
        # Finished IDs reach the worker in the next SchedulerOutput, so one
        # empty step is part of a normal shutdown, not a leak.
        self._step()
        while self.inflight:
            self._execute_half(self.inflight.popleft())
        self.check()
        for rid in self.all_ids:
            n = self.finished_outputs[rid]
            if rid not in self.aborted and n != 1:
                self._fail(
                    f"request {rid} was not aborted but reported {n} finishes",
                    kind="missing_finish",
                )
        leftovers = self._leftovers()
        if leftovers:
            self._fail(f"scheduler not empty after drain: {leftovers}")
        # vLLM's own check, in case it covers a field the list above misses.
        try:
            assert_scheduler_empty(self.sched)
        except AssertionError as e:
            self._fail(f"assert_scheduler_empty failed: {e!r}")

    def _leftovers(self) -> dict[str, object]:
        s = self.sched
        mgr = s.kv_cache_manager.coordinator.single_type_managers[0]
        pool = s.kv_cache_manager.block_pool
        found = {
            "requests": sorted(s.requests),
            "waiting": len(s.waiting),
            "kv_holding_waiting": len(s.kv_holding_waiting),
            "async_kv_waiting": len(s.async_kv_waiting),
            "running": len(s.running),
            "finished_req_ids": sorted(s.finished_req_ids),
            "finished_recving_kv_req_ids": sorted(s.finished_recving_kv_req_ids),
            "failed_recving_kv_req_ids": sorted(
                getattr(s, "failed_recving_kv_req_ids", ())
            ),
            "_inflight_prefills": len(s._inflight_prefills),
            "_parked_reservations": len(s._parked_reservations),
            "_kv_fetch_stages": dict(s._kv_fetch_stages),
            "_kv_fetch_counts": {k: v for k, v in s._kv_fetch_counts.items() if v},
            "_aborted_kv_loads": sorted(s._aborted_kv_loads),
            "deferred_frees": len(getattr(s, "deferred_frees", ())),
            "req_to_blocks": sorted(k for k, v in mgr.req_to_blocks.items() if v),
            "num_cached_block": sorted(mgr.num_cached_block),
            "held_blocks": sorted(
                b.block_id for b in pool.blocks if not b.is_null and b.ref_cnt
            ),
        }
        return {k: v for k, v in found.items() if v}
