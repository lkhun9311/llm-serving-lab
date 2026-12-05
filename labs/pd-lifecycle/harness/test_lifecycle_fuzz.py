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

# Event weights and pool sizes per profile.
# "pressure" makes every run preempt.
# "pressure_chunked" also splits prefills with a 64-token batch budget.
PRESSURE_WEIGHTS = {"add": 5, "step": 5, "report": 3, "abort": 1}
PROFILES = {
    "default": {},
    "pressure": {"num_blocks": 20, "max_tokens": 32, "weights": PRESSURE_WEIGHTS},
    "pressure_chunked": {
        "num_blocks": 20,
        "max_tokens": 32,
        "max_num_batched_tokens": 64,
        "weights": PRESSURE_WEIGHTS,
    },
}


def stalled_65131(stuck: dict) -> list[str]:
    """Requests with the vllm#65131 signature: RUNNING, an output placeholder
    left behind, and a block whose sync load was reported failed."""
    return [
        rid
        for rid, s in stuck.items()
        if s["status"] == "RUNNING"
        and s["num_output_placeholders"] > 0
        and s["held_sync_invalid_block"]
    ]


def is_known_65131(err, cfg, fuzz, rounds: int = 5) -> bool:
    """vllm#65131 under the async scheduler and the recompute policy; fixed by
    vllm#65159.

    Every stuck request must either carry the signature, or drain cleanly once
    the signature requests are aborted (it was only waiting behind them).
    The extra drain keeps injecting sync failures, so a released run may stall
    again with the same signature; that repeats for at most `rounds` rounds.
    Any other failure is not excused.
    """
    if not (cfg.async_scheduling and cfg.policy == "recompute"):
        return False
    for _ in range(rounds):
        if err.kind != "did_not_drain" or not err.stuck:
            return False
        stalled = stalled_65131(err.stuck)
        if not stalled:
            return False
        # Release even when every stuck request matches.
        # That way the final leak and emptiness checks still run after the known stall is removed.
        err = fuzz.release_and_drain(stalled)
        if err is None:
            return True
    return False


def run_seeds(cfg_kwargs: dict) -> tuple[int, list[str]]:
    """Run every seed; return the count of known failures and the unknown ones."""
    known, unknown = 0, []
    for seed in SEEDS:
        cfg = Config(**cfg_kwargs)
        fuzz = LifecycleFuzz(seed, cfg)
        try:
            fuzz.run()
        except InvariantError as e:
            if is_known_65131(e, cfg, fuzz):
                known += 1
            else:
                unknown.append(str(e).split("\n", 1)[0])
    return known, unknown


@pytest.mark.parametrize("profile", sorted(PROFILES))
@pytest.mark.parametrize(("policy", "async_scheduling"), CONFIGS)
def test_no_unknown_invariant_violation(profile, policy, async_scheduling):
    _, unknown = run_seeds(
        {"policy": policy, "async_scheduling": async_scheduling, **PROFILES[profile]}
    )
    assert not unknown, "\n".join(unknown)


def test_pressure_profile_preempts():
    """Guards the profile itself: if a harness change stops preemption, fail."""
    from unittest.mock import patch

    from vllm.v1.core.sched.scheduler import Scheduler

    original = Scheduler._preempt_request
    count = {"n": 0}

    def counting(self, *args, **kwargs):
        count["n"] += 1
        return original(self, *args, **kwargs)

    runs_with_preemption = 0
    for seed in SEEDS:
        before = count["n"]
        with patch.object(Scheduler, "_preempt_request", counting):
            LifecycleFuzz(seed, Config(policy="fail", **PROFILES["pressure"])).run()
        runs_with_preemption += count["n"] > before
    threshold = max(1, -(-len(SEEDS) // 2))
    assert runs_with_preemption >= threshold, (
        f"only {runs_with_preemption}/{len(SEEDS)} runs preempted"
    )


def test_vllm_65131_still_reproduces():
    """Fails once the pinned vLLM includes a fix: the signal to move the pin."""
    known, _ = run_seeds({"policy": "recompute", "async_scheduling": True})
    assert known > 0, "vllm#65131 no longer reproduces; update the pinned commit"


def test_mutation_list_matches_module():
    assert sorted(MUTATIONS) == MUTATION_NAMES


@pytest.mark.parametrize("policy", ["fail", "recompute"])
@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_each_mutation_is_caught(name, policy):
    """Under `recompute` the vllm#65131 release path is active, so this also
    checks that excusing the known stall does not hide an injected defect."""
    caught = 0
    for seed in SEEDS:
        cfg = Config(policy=policy, **PROFILES["pressure"])
        fuzz = LifecycleFuzz(seed, cfg)
        with MUTATIONS[name]():
            try:
                fuzz.run()
            except InvariantError as e:
                if not is_known_65131(e, cfg, fuzz):
                    caught += 1
    assert caught > 0, f"mutation {name} survived {len(SEEDS)} seeds ({policy})"
