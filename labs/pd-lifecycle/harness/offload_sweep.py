"""Run a seed range of offload_lifecycle and print failure kinds and coverage.

    VLLM_ROOT=/path/to/vllm python offload_sweep.py '{"policy": "recompute"}' 0:100

MUT=<name> plants one defect first, to show the invariants catch it:
no_flush_wait, no_sync_wait, fail_as_success.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from collections import Counter


def plant(name: str) -> None:
    from tests.v1.kv_connector.unit.offloading_connector import utils
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import worker

    cls = worker.OffloadingConnectorWorker
    if name == "no_flush_wait":
        utils.MockOffloadingWorker.wait = lambda self, job_ids: None
    elif name == "no_sync_wait":
        start = cls.start_kv_transfers

        def start_without_wait(self, metadata):
            real = self.worker.wait
            self.worker.wait = lambda job_ids: None
            try:
                start(self, metadata)
            finally:
                self.worker.wait = real

        cls.start_kv_transfers = start_without_wait
    elif name == "fail_as_success":
        take = cls.take_failed_recving

        def drop_failures(self):
            take(self)
            return set()

        cls.take_failed_recving = drop_failures
    else:
        raise SystemExit(f"unknown mutation {name}")


def main() -> int:
    sys.path.insert(0, os.environ["VLLM_ROOT"])
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    logging.disable(logging.CRITICAL)
    if os.environ.get("MUT"):
        plant(os.environ["MUT"])
    from offload_lifecycle import Config, InvariantError, OffloadLifecycle

    cfg = json.loads(sys.argv[1])
    start, stop = map(int, sys.argv[2].split(":"))
    kinds: Counter[str] = Counter()
    coverage: Counter[str] = Counter()
    first: dict[str, tuple[int, str]] = {}
    for seed in range(start, stop):
        run = OffloadLifecycle(seed, Config(**cfg))
        try:
            run.run()
            kinds["ok"] += 1
        except InvariantError as e:
            kinds[e.kind] += 1
            first.setdefault(e.kind, (seed, str(e)))
        except Exception as e:
            kind = f"crash:{type(e).__name__}"
            kinds[kind] += 1
            first.setdefault(kind, (seed, repr(e)))
        coverage.update(run.stats)
    print(json.dumps({"kinds": kinds, "coverage": coverage}))
    for kind, (seed, msg) in first.items():
        print(f"== {kind} seed {seed}\n{msg[:2500]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
