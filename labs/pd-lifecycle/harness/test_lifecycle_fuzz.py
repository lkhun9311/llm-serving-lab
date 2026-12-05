"""Fuzz runs and mutation checks against a pinned vLLM checkout.

These need VLLM_ROOT pointing at a vLLM checkout with its Python dependencies
installed. Without it they are skipped with that reason, and the skip is
visible in the pytest summary; CI does not install vLLM.
"""

from __future__ import annotations

import os
import sys

import pytest

ROOT = os.environ.get("VLLM_ROOT")
if not ROOT:
    pytest.skip("VLLM_ROOT is not set; vLLM fuzz tests not run", allow_module_level=True)

os.environ.setdefault("HF_HUB_OFFLINE", "1")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(__file__))

from lifecycle_fuzz import Config, InvariantError, LifecycleFuzz  # noqa: E402
from mutations import MUTATIONS  # noqa: E402

SEEDS = range(int(os.environ.get("FUZZ_SEEDS", "30")))

# At the pinned commit a sync load failure under the async scheduler leaves an
# output placeholder behind, and the request never drains.
# Same root cause as vllm#65131; vllm#65159 fixes it.
# strict=True turns this into a failure once the pinned vLLM includes a fix.
KNOWN_65131 = pytest.mark.xfail(
    reason="vllm#65131: sync load failure under async scheduling (fix: vllm#65159)",
    raises=InvariantError,
    strict=True,
)


@pytest.mark.parametrize(
    ("policy", "async_scheduling"),
    [
        ("recompute", False),
        ("fail", False),
        pytest.param("recompute", True, marks=KNOWN_65131),
        ("fail", True),
    ],
)
def test_unmutated_vllm_holds_invariants(policy, async_scheduling):
    for seed in SEEDS:
        LifecycleFuzz(seed, Config(policy=policy, async_scheduling=async_scheduling)).run()


@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_each_mutation_is_caught(name):
    caught = 0
    for seed in SEEDS:
        with MUTATIONS[name]():
            try:
                LifecycleFuzz(seed, Config(policy="fail")).run()
            except InvariantError:
                caught += 1
    assert caught > 0, f"mutation {name} survived {len(SEEDS)} seeds"
