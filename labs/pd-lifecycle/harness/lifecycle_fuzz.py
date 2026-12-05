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
from collections import Counter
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
        self.looked_up: set[str] = set()
        self.pending: dict[str, _Load] = {}
        self.sync_loaded: set[str] = set()
        self.load_started: set[str] = set()
        # Request IDs restart at 1 in every run, so a seed reproduces alone.
        self.next_id = 0
        self.sync_failed: set[str] = set()
        self.hit_invalid: set[str] = set()
        self.hit_sync_invalid: set[str] = set()
        self.local_hit: dict[str, int] = {}
        self.granted: dict[str, int] = {}
        # Finish outputs seen after the request was aborted from outside.
        self.finished_after_abort: Counter[str] = Counter()
        self.finished_outputs: Counter[str] = Counter()
        self.aborted: set[str] = set()
        self.all_ids: list[str] = []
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
            if rid in self.looked_up:
                return 0, False
            self.looked_up.add(rid)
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
            if (
                req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
                and rid not in self.load_started
            ):
                self.load_started.add(rid)
                self.pending[rid] = _Load(rid, True)

    def _model_step(
        self,
        finished_recving: set[str] | None = None,
        invalid_block_ids: set[int] | None = None,
        failed_recving: set[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        """Run one scheduler step and its simulated forward pass.

        Every path that advances the engine goes through here, so a sync load
        is performed (and may fail) in the forward pass of the step that first
        schedules it, whichever event caused the step.
        Load reports from the worker ride on the same model output.
        """
        out = self.sched.schedule()
        self._start_new_loads()
        scheduled = list(out.num_scheduled_tokens)
        invalid = set(invalid_block_ids or ())
        sync_bad: set[int] = set()
        failed_sync: list[str] = []
        for rid in scheduled:
            req = self.sched.requests.get(rid)
            if req is None or self.async_load.get(rid, True):
                continue
            if not self.granted.get(rid, 0) or rid in self.sync_loaded:
                continue
            self.sync_loaded.add(rid)
            if self.rng.random() < 0.3:
                ids = self._external_block_ids(req)
                if ids:
                    bad = self.rng.choice(ids)
                    invalid.add(bad)
                    sync_bad.add(bad)
                    failed_sync.append(f"{rid}:{bad}")
                    self.sync_failed.add(rid)
        sampled = []
        for rid in scheduled:
            req = self.sched.requests[rid]
            done_prefill = (
                req.num_computed_tokens + out.num_scheduled_tokens[rid]
                >= req.num_prompt_tokens
            )
            sampled.append([0] if done_prefill else [])
        kv_out = None
        if finished_recving or invalid or failed_recving:
            kv_out = KVConnectorOutput(
                finished_recving=set(finished_recving or ()),
                invalid_block_ids=invalid,
                failed_recving=set(failed_recving or ()),
            )
        # vLLM applies an invalid block to every running request that holds it,
        # so record which requests a reported failure can reach.
        if invalid:
            for req in list(self.sched.running) + list(self.sched.kv_holding_waiting):
                (ids,) = self.sched.kv_cache_manager.get_block_ids(req.request_id)
                if invalid & set(ids):
                    self.hit_invalid.add(req.request_id)
                if sync_bad & set(ids):
                    self.hit_sync_invalid.add(req.request_id)
        mro = ModelRunnerOutput(
            req_ids=scheduled,
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=None,
            kv_connector_output=kv_out,
        )
        self._record_finishes(self.sched.update_from_output(out, mro))
        return scheduled, failed_sync

    def _step(self) -> None:
        scheduled, failed_sync = self._model_step()
        self.trace.append(f"step scheduled={scheduled} sync_invalid={failed_sync}")

    def _external_block_ids(self, req: Request) -> list[int]:
        rid = req.request_id
        (block_ids,) = self.sched.kv_cache_manager.get_block_ids(rid)
        first = self.local_hit.get(rid, 0) // BLOCK_SIZE
        last = (self.local_hit.get(rid, 0) + self.granted.get(rid, 0)) // BLOCK_SIZE
        return list(block_ids[first:last])

    def _report(self) -> None:
        if not self.pending:
            self.trace.append("report none-pending")
            return
        rid = self.rng.choice(sorted(self.pending, key=self._order))
        kind = self.rng.choice(["ok", "ok", "invalid_block", "failed_request"])
        req = self.sched.requests.get(rid)
        invalid: set[int] = set()
        failed: set[str] = set()
        if kind == "invalid_block" and req is not None:
            ids = self._external_block_ids(req)
            if ids:
                invalid.add(self.rng.choice(ids))
        elif kind == "failed_request":
            failed.add(rid)
        del self.pending[rid]
        # A report arrives with the next model step, which may schedule nothing.
        scheduled, failed_sync = self._model_step({rid}, invalid, failed)
        self.trace.append(
            f"report {rid} kind={kind} invalid={sorted(invalid)} "
            f"aborted={rid in self.aborted} scheduled={scheduled} "
            f"sync_invalid={failed_sync}"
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

    def _record_finishes(self, engine_outputs) -> None:
        for eco in engine_outputs.values():
            for o in eco.outputs:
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
                scheduled, failed_sync = self._model_step({rid})
                self.trace.append(
                    f"drain report {rid} scheduled={scheduled} sync_invalid={failed_sync}"
                )
            elif self.sched.requests:
                self._step()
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
        self.check()
        leftovers = self._leftovers()
        if leftovers:
            self._fail(f"scheduler not empty after drain: {leftovers}")
        # vLLM's own check, in case it covers a field the list above misses.
        try:
            assert_scheduler_empty(self.sched)
        except AssertionError as e:
            self._fail(f"assert_scheduler_empty failed: {e!r}")

    def release_and_drain(self, req_ids: list[str]) -> InvariantError | None:
        """Abort the given requests and drain again with every invariant on.

        Used after a failed drain to test whether the remaining requests were
        only waiting behind these.
        Returns None when everything else drained cleanly, else the new failure.
        """
        self.sched.finish_requests(req_ids, RequestStatus.FINISHED_ABORTED)
        self.aborted.update(req_ids)
        self.trace.append(f"release {req_ids}")
        try:
            self.drain()
        except InvariantError as e:
            return e
        return None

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
            "req_to_blocks": sorted(k for k, v in mgr.req_to_blocks.items() if v),
            "num_cached_block": sorted(mgr.num_cached_block),
            "held_blocks": sorted(
                b.block_id for b in pool.blocks if not b.is_null and b.ref_cnt
            ),
        }
        return {k: v for k, v in found.items() if v}
