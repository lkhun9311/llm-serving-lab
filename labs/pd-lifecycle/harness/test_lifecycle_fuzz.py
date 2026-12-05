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

# Each test is skipped, not the module, so pytest reports "N skipped" with this
# reason and exits 0 instead of collecting nothing.
pytestmark = pytest.mark.skipif(
    not ROOT, reason="VLLM_ROOT is not set; vLLM fuzz tests not run"
)

MUTATION_NAMES = [
    "ignore_abort_of_running_requests",
    "keep_blocks_of_aborted_requests",
    "skip_one_ref_decrement",
]

if ROOT:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.dirname(__file__))
    from lifecycle_fuzz import Config, InvariantError, LifecycleFuzz
    from mutations import MUTATIONS

SEEDS = range(int(os.environ.get("FUZZ_SEEDS", "30")))
CONFIGS = [
    ("recompute", False),
    ("fail", False),
    ("recompute", True),
    ("fail", True),
]


def is_known_65131(err, cfg) -> bool:
    """vllm#65131: a sync load failure under the async scheduler with the
    recompute policy leaves an output placeholder behind, so a request that held
    a block whose sync load failed stays RUNNING and never drains. Fixed by vllm#65159.

    Matches only that signature; any other failure is not excused.
    """
    if not (cfg.async_scheduling and cfg.policy == "recompute"):
        return False
    if err.kind != "did_not_drain" or not err.stuck:
        return False
    return all(
        s["status"] == "RUNNING"
        and s["num_output_placeholders"] > 0
        and s["held_sync_invalid_block"]
        for s in err.stuck.values()
    )


def run_seeds(cfg_kwargs: dict) -> tuple[int, list[str]]:
    """Run every seed; return the count of known failures and the unknown ones."""
    known, unknown = 0, []
    for seed in SEEDS:
        cfg = Config(**cfg_kwargs)
        try:
            LifecycleFuzz(seed, cfg).run()
        except InvariantError as e:
            if is_known_65131(e, cfg):
                known += 1
            else:
                unknown.append(str(e).split("\n", 1)[0])
    return known, unknown


@pytest.mark.parametrize(("policy", "async_scheduling"), CONFIGS)
def test_no_unknown_invariant_violation(policy, async_scheduling):
    _, unknown = run_seeds({"policy": policy, "async_scheduling": async_scheduling})
    assert not unknown, "\n".join(unknown)


def test_vllm_65131_still_reproduces():
    """Fails once the pinned vLLM includes a fix: the signal to move the pin."""
    known, _ = run_seeds({"policy": "recompute", "async_scheduling": True})
    assert known > 0, "vllm#65131 no longer reproduces; update the pinned commit"


def test_mutation_list_matches_module():
    assert sorted(MUTATIONS) == MUTATION_NAMES


@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_each_mutation_is_caught(name):
    caught = 0
    for seed in SEEDS:
        with MUTATIONS[name]():
            try:
                LifecycleFuzz(seed, Config(policy="fail")).run()
            except InvariantError:
                caught += 1
    assert caught > 0, f"mutation {name} survived {len(SEEDS)} seeds"
