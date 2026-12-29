"""Seeded producer-side lifecycles over vLLM's NixlConnector.

The prefill (P) engine runs for real: the scheduler, the NIXL connector's
scheduler role, and its pull-mode worker role with vLLM's FakeNixlWrapper.
Only the decode (D) side and the model are simulated.
A finished P request keeps its blocks until a D read notification arrives or
its lease expires.
The simulated D reads a finished request's blocks at a random later step, sends
lease heartbeats, or never reads, and a fake clock lets leases expire.

Invariants:
- when D reads a request's blocks before its lease expires, the blocks still
  belong to that request,
- the worker reports each finished request as sent at most once,
- block ref counts match the requests holding the blocks,
- after the clock passes every lease, no request or block is left.

Import this module with a vLLM checkout on sys.path, because it uses
vLLM's own connector test utilities.
"""

# ruff: noqa: E402

from __future__ import annotations

import os
import random
import sys
import tempfile
import types
from collections import Counter
from dataclasses import dataclass, field
from unittest.mock import patch

# The NIXL test module imports ray, but only one Ray test calls it.
# The CPU environment has no ray, so a stub is enough for the fakes used here.
# The imports below therefore come after this line (E402).
sys.modules.setdefault("ray", types.ModuleType("ray"))

from tests.v1.kv_connector.unit.test_nixl_connector import (
    FakeNixlConnectorWorker,
    FakeNixlWrapper,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import NixlConnector
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import HB_NOTIF_PREFIX
from vllm.forward_context import ForwardContext
from vllm.v1.request import RequestStatus

# CPU attention kernels take block sizes that are multiples of 32.
BLOCK_SIZE = 32


class InvariantError(AssertionError):
    def __init__(self, msg: str, kind: str):
        super().__init__(msg)
        self.kind = kind


class FakeClock:
    """perf_counter replacement, so leases expire without sleeping."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@dataclass
class Config:
    async_scheduling: bool = False
    num_blocks: int = 40
    steps: int = 80
    max_prompt_blocks: int = 4
    lease_s: float = 30.0
    # D workers that read each request, as with a larger TP on D than on P.
    # Each sends its own "req_id:consumers" notification.
    consumers: int = 1
    # Below the longest prompt, chunked prefill splits P prefills, and a small
    # pool then preempts them.
    batch_tokens: int = 4096
    weights: dict[str, int] = field(
        default_factory=lambda: {
            "add": 3,
            "step": 6,
            "read": 3,
            "heartbeat": 1,
            "tick": 1,
            "abort": 1,
        }
    )


_dist_ready = False


def _init_dist() -> None:
    """One-rank torch.distributed, as the dist_init test fixture sets up."""
    global _dist_ready
    if _dist_ready:
        return
    from tests.utils import ensure_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.platforms import current_platform

    fd, path = tempfile.mkstemp()
    os.close(fd)
    with ensure_current_vllm_config():
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"file://{path}",
            local_rank=0,
            backend=current_platform.dist_backend,
        )
        initialize_model_parallel(1, 1)
    _dist_ready = True


class NixlProducer:
    def __init__(self, seed: int, config: Config | None = None):
        _init_dist()
        self.seed = seed
        self.cfg = cfg = config or Config()
        self.rng = random.Random(seed)
        self.clock = FakeClock()
        self._patches = [
            patch("time.perf_counter", self.clock),
            patch(
                "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker.NixlWrapper",
                FakeNixlWrapper,
            ),
        ]
        for p in self._patches:
            p.start()
        vc = create_vllm_config(
            block_size=BLOCK_SIZE,
            max_num_batched_tokens=cfg.batch_tokens,
            kv_role="kv_producer",
            kv_connector_extra_config={"kv_lease_duration": cfg.lease_s},
        )
        vc.scheduler_config.async_scheduling = cfg.async_scheduling
        self.sched = create_scheduler(vc, num_blocks=cfg.num_blocks)
        kcc = make_kv_cache_config(block_size=BLOCK_SIZE, num_blocks=cfg.num_blocks)
        self.conn = NixlConnector(vc, KVConnectorRole.WORKER, kcc)
        self.conn.connector_worker = FakeNixlConnectorWorker(
            vc, self.conn.engine_id, hand_shake_latency=0, kv_cache_config=kcc
        )
        self.worker = self.conn.connector_worker
        self.notifs: list[bytes] = []
        self.worker.nixl_wrapper.get_new_notifs = self._drain_notifs
        self.ctx = ForwardContext(no_compile_layers={}, attn_metadata={}, slot_mapping={})

        self.next_id = 0
        # Finished P requests D may read: id -> (block ids, lease deadline).
        self.readable: dict[str, tuple[list[int], float]] = {}
        # D workers that have not read a request yet.
        self.readers_left: Counter[str] = Counter()
        self.sent: Counter[str] = Counter()
        self.prev = None
        self.trace: list[str] = []
        self.stats: Counter[str] = Counter()

    def close(self) -> None:
        for p in reversed(self._patches):
            p.stop()

    def _drain_notifs(self) -> dict[str, list[bytes]]:
        out, self.notifs = self.notifs, []
        return {"decode_agent": out} if out else {}

    # Events.

    def _add(self) -> None:
        self.next_id += 1
        n = self.rng.randint(1, self.cfg.max_prompt_blocks) * BLOCK_SIZE
        n -= self.rng.randint(0, BLOCK_SIZE - 1)
        shared = self.rng.choice([0, 0, BLOCK_SIZE, 2 * BLOCK_SIZE])
        req = create_request(
            request_id=self.next_id,
            num_tokens=max(n, shared + 1),
            common_prefix_len=min(shared, n - 1) if n > 1 else 0,
            do_remote_decode=True,
            block_size=BLOCK_SIZE,
        )
        self.sched.add_request(req)
        self.trace.append(f"add {req.request_id} tokens={req.num_prompt_tokens}")

    def _abort(self) -> None:
        live = [r for r in self.sched.requests if r not in self.readable]
        if not live:
            return
        rid = self.rng.choice(sorted(live))
        self.sched.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
        self.trace.append(f"abort {rid}")

    def _read(self) -> None:
        if not self.readable:
            return
        self._read_one(self.rng.choice(sorted(self.readable)))

    def _read_one(self, rid: str) -> None:
        """One D worker reads the request and notifies P."""
        # D declines a read this close to the deadline (_is_remote_read_expired).
        blocks, deadline = self.readable[rid]
        self.readers_left[rid] -= 1
        if self.readers_left[rid] == 0:
            del self.readable[rid]
            del self.readers_left[rid]
        expired = self.clock.now + self.worker._lease_safety_margin >= deadline
        if not expired:
            held = self._held(rid)
            for b in blocks:
                if b not in held:
                    self._fail(
                        f"D reads {rid} block {b} before its lease ends "
                        f"(now {self.clock.now}, deadline {deadline}), "
                        f"but {rid} holds {sorted(held)}",
                        "read_freed_block",
                    )
        self.notifs.append(f"{rid}:{self.cfg.consumers}".encode())
        self.stats["read_expired" if expired else "read"] += 1
        self.trace.append(f"D read {rid} expired={expired}")

    def _heartbeat(self) -> None:
        if not self.readable:
            return
        rid = self.rng.choice(sorted(self.readable))
        self.notifs.append(f"{HB_NOTIF_PREFIX}{rid}".encode())
        # Mirror D's _record_heartbeat_sent: a live lease renews, a lapsed one
        # stays lapsed.
        blocks, deadline = self.readable[rid]
        now, ext = self.clock.now, self.worker._lease_extension
        if now + self.worker._lease_safety_margin <= deadline:
            self.readable[rid] = (blocks, max(deadline, now + ext))
        self.trace.append(f"D heartbeat {rid}")

    def _tick(self) -> None:
        """Let time pass while P keeps stepping, as its engine loop does.

        D's read gate assumes P handles a heartbeat within the safety margin,
        so P steps at least once per half margin.
        """
        target = self.clock.now + self.rng.choice([1.0, 5.0, self.cfg.lease_s / 2])
        stride = self.worker._lease_safety_margin / 2
        while self.clock.now < target:
            self.clock.now = min(target, self.clock.now + stride)
            self._engine_step()
        self.trace.append(f"tick now={self.clock.now}")

    # Engine step.

    def _engine_step(self) -> list[str]:
        out = self.sched.schedule()
        self.stats["preempted"] += len(out.preempted_req_ids or ())
        self.stats["chunk"] += sum(
            self.sched.requests[r].is_prefill_chunk for r in out.num_scheduled_tokens
        )
        self.conn.bind_connector_metadata(out.kv_connector_metadata)
        self.conn.start_load_kv(self.ctx)
        sending, _ = self.conn.get_finished(out.finished_req_ids)
        self.conn.clear_connector_metadata()
        for rid in sending:
            self.sent[rid] += 1
            if self.sent[rid] > 1:
                self._fail(f"{rid} reported sent {self.sent[rid]} times", "double_send")
        scheduled = [self.sched.requests[r] for r in out.num_scheduled_tokens]
        mro = create_model_runner_output(scheduled, finished_sending=sending or None)
        # A prefill chunk that does not reach the end of the prompt samples nothing.
        for i, req in enumerate(scheduled):
            if req.is_prefill_chunk:
                mro.sampled_token_ids[i] = []
        if self.cfg.async_scheduling:
            if self.prev is not None:
                self._record(self.sched.update_from_output(*self.prev))
            self.prev = (out, mro)
        else:
            self._record(self.sched.update_from_output(out, mro))
        self.trace.append(
            f"step scheduled={sorted(out.num_scheduled_tokens)} sent={sorted(sending)}"
        )
        return list(out.num_scheduled_tokens)

    def _record(self, engine_outputs) -> None:
        for eco in engine_outputs.values():
            for o in eco.outputs:
                params = o.kv_transfer_params
                if o.finish_reason is None or not params:
                    continue
                if not params.get("remote_block_ids"):
                    continue
                blocks = [b for g in params["remote_block_ids"] for b in g]
                deadline = params.get("remote_blocks_expiry_time")
                if deadline is None:
                    deadline = self.clock.now + self.cfg.lease_s
                self.readable[o.request_id] = (blocks, deadline)
                self.readers_left[o.request_id] = self.cfg.consumers
                self.trace.append(f"  finished {o.request_id} blocks={blocks}")

    def _held(self, rid: str) -> set[int]:
        mgr = self.sched.kv_cache_manager.coordinator.single_type_managers[0]
        return {b.block_id for b in mgr.req_to_blocks.get(rid, ())}

    # Invariants.

    def check(self) -> None:
        pool = self.sched.kv_cache_manager.block_pool
        holders: Counter[int] = Counter()
        for mgr in self.sched.kv_cache_manager.coordinator.single_type_managers:
            for blocks in mgr.req_to_blocks.values():
                for b in blocks:
                    if not b.is_null:
                        holders[b.block_id] += 1
        for b in pool.blocks:
            if not b.is_null and b.ref_cnt != holders[b.block_id]:
                self._fail(
                    f"block {b.block_id} ref_cnt {b.ref_cnt} but held by {holders[b.block_id]}",
                    "ref_cnt",
                )

    def _fail(self, msg: str, kind: str) -> None:
        tail = "\n  ".join(self.trace[-30:])
        raise InvariantError(
            f"seed={self.seed} async={self.cfg.async_scheduling}: {msg}\n  {tail}", kind
        )

    # Driver.

    def run(self) -> None:
        try:
            events = list(self.cfg.weights)
            weights = [self.cfg.weights[e] for e in events]
            for _ in range(self.cfg.steps):
                e = self.rng.choices(events, weights)[0]
                getattr(self, "_engine_step" if e == "step" else f"_{e}")()
                self.check()
            self.drain()
        finally:
            self.close()

    def drain(self, idle_steps: int = 50) -> None:
        """Read half of what is left, let the rest expire, and require an empty engine.

        The clock moves a full lease every step, so requests that finish during
        the drain expire too.
        """
        for rid in sorted(self.readable):
            if self.rng.random() < 0.5:
                self._read_one(rid)
        self.readable.clear()
        self.readers_left.clear()
        last, idle = None, 0
        while idle < idle_steps:
            self.clock.now += self.cfg.lease_s
            self._engine_step()
            self.readable.clear()
            self.readers_left.clear()
            if self.cfg.async_scheduling and self.prev is not None:
                self._record(self.sched.update_from_output(*self.prev))
                self.prev = None
            self.check()
            state = (tuple(sorted(self.sched.requests)), len(self.sent))
            idle = idle + 1 if state == last else 0
            last = state
            if not self.sched.requests and not self.sched.finished_req_ids:
                break
        if self.sched.requests:
            left = {r: self.sched.requests[r].status.name for r in sorted(self.sched.requests)}
            self._fail(f"left after every lease ended: {left}", "leak")
        free = self.sched.kv_cache_manager.block_pool.get_num_free_blocks()
        if free != self.cfg.num_blocks - 1:
            self._fail(f"{free} free blocks of {self.cfg.num_blocks - 1}", "leak")
