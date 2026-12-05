"""Defects injected into vLLM in memory, to show each invariant can fail.

Each mutation is a context manager that patches the pinned vLLM scheduler or
block pool for the duration of one fuzz run. Nothing on disk changes.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus


@contextmanager
def keep_blocks_of_aborted_requests():
    """Aborted requests never give their blocks back (a leak)."""
    original = Scheduler._free_blocks

    def mutated(self, request):
        if request.status == RequestStatus.FINISHED_ABORTED:
            return
        original(self, request)

    with patch.object(Scheduler, "_free_blocks", mutated):
        yield


@contextmanager
def skip_one_ref_decrement():
    """The first freed block keeps its reference count (a miscount)."""
    original = BlockPool.free_blocks
    state = {"skipped": False}

    def mutated(self, ordered_blocks, *args, **kwargs):
        blocks = list(ordered_blocks)
        if not state["skipped"]:
            for b in blocks:
                if not b.is_null and b.ref_cnt > 0:
                    state["skipped"] = True
                    b.ref_cnt += 1
                    break
        return original(self, blocks, *args, **kwargs)

    with patch.object(BlockPool, "free_blocks", mutated):
        yield


@contextmanager
def ignore_abort_of_running_requests():
    """An abort of a running request is dropped, so it later finishes normally."""
    original = Scheduler.finish_requests

    def mutated(self, request_ids, finished_status):
        if finished_status == RequestStatus.FINISHED_ABORTED:
            ids = [request_ids] if isinstance(request_ids, str) else list(request_ids)
            ids = [
                r
                for r in ids
                if r not in self.requests
                or self.requests[r].status != RequestStatus.RUNNING
            ]
            return original(self, ids, finished_status)
        return original(self, request_ids, finished_status)

    with patch.object(Scheduler, "finish_requests", mutated):
        yield


MUTATIONS = {
    "keep_blocks_of_aborted_requests": keep_blocks_of_aborted_requests,
    "skip_one_ref_decrement": skip_one_ref_decrement,
    "ignore_abort_of_running_requests": ignore_abort_of_running_requests,
}
