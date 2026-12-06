"""Replay seeds against one vLLM checkout and print one JSON line per seed.

Used by the tests to classify a failure on the pinned commit: the same seed and
config are run in a separate process against a checkout that carries a known
upstream fix.

    VLLM_ROOT=/path/to/vllm python replay.py '{"policy": "recompute"}' 3 17 42

MUTATION=<name> applies the same in-memory mutation as the original run, so the
replay differs from it only by the vLLM checkout.
"""

from __future__ import annotations

import json
import logging
import os
import sys


def main() -> int:
    root = os.environ.get("VLLM_ROOT")
    if not root:
        print("VLLM_ROOT is not set", file=sys.stderr)
        return 2
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    logging.disable(logging.CRITICAL)
    from contextlib import nullcontext

    from lifecycle_fuzz import Config, InvariantError, LifecycleFuzz
    from mutations import MUTATIONS

    cfg_kwargs = json.loads(sys.argv[1])
    mutation = os.environ.get("MUTATION")
    for seed in (int(s) for s in sys.argv[2:]):
        try:
            with MUTATIONS[mutation]() if mutation else nullcontext():
                LifecycleFuzz(seed, Config(**cfg_kwargs)).run()
            result = {"seed": seed, "ok": True}
        except InvariantError as e:
            result = {"seed": seed, "ok": False, "kind": e.kind, "error": str(e)[:300]}
        print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
