"""Run the lifecycle fuzzer over a range of seeds and report the first failures.

Usage, from the repository root:

    VLLM_ROOT=/path/to/vllm python labs/pd-lifecycle/harness/run.py --seeds 0:200
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback
from collections import Counter


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0:50", help="start:stop")
    ap.add_argument("--policy", choices=["recompute", "fail"], default="recompute")
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--show", type=int, default=3, help="failures to print in full")
    args = ap.parse_args()

    root = os.environ.get("VLLM_ROOT")
    if not root:
        print("VLLM_ROOT is not set", file=sys.stderr)
        return 2
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, root)
    sys.path.insert(0, os.path.dirname(__file__))
    from lifecycle_fuzz import Config, InvariantError, LifecycleFuzz

    start, stop = (int(x) for x in args.seeds.split(":"))
    kinds: Counter[str] = Counter()
    shown = 0
    for seed in range(start, stop):
        fuzz = LifecycleFuzz(seed, Config(policy=args.policy, steps=args.steps))
        try:
            fuzz.run()
            kinds["ok"] += 1
        except InvariantError as e:
            first = str(e).split("\n", 1)[0].split(": ", 1)[1]
            kinds[f"invariant: {first.split(' ', 2)[0]} ..."] += 1
            if shown < args.show:
                print(str(e), end="\n\n")
                shown += 1
        except Exception:
            kinds["crash"] += 1
            if shown < args.show:
                print(f"seed={seed} crash")
                traceback.print_exc()
                print("  " + "\n  ".join(fuzz.trace[-25:]), end="\n\n")
                shown += 1
    for k, v in kinds.most_common():
        print(f"{v:5d}  {k}")
    return 0 if kinds["ok"] == stop - start else 1


if __name__ == "__main__":
    sys.exit(main())
