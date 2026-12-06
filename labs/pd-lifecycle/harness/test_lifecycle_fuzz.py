"""Fuzz runs and mutation checks against a pinned vLLM checkout.

These need VLLM_ROOT pointing at a vLLM checkout with its Python dependencies
installed. Without it they are skipped with that reason, and the skip is
visible in the pytest summary; CI does not install vLLM.

VLLM_FIX_ROOT points at the same commit with the open fix vllm#65159 applied.
A failure on VLLM_ROOT counts as that known defect only if the same seed,
config and mutation pass on VLLM_FIX_ROOT in a separate process.
Without VLLM_FIX_ROOT every failure counts as unknown.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

ROOT = os.environ.get("VLLM_ROOT")
FIX_ROOT = os.environ.get("VLLM_FIX_ROOT")
HERE = os.path.dirname(os.path.abspath(__file__))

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


def replay_on_fix(cfg_kwargs: dict, seeds: list[int], mutation: str | None) -> dict:
    """Run seeds on VLLM_FIX_ROOT in a separate process; seed -> passed there."""
    if not FIX_ROOT or not seeds:
        return {}
    env = dict(os.environ, VLLM_ROOT=FIX_ROOT, HF_HUB_OFFLINE="1")
    env.pop("MUTATION", None)
    if mutation:
        env["MUTATION"] = mutation
    proc = subprocess.run(
        [sys.executable, os.path.join(HERE, "replay.py"), json.dumps(cfg_kwargs)]
        + [str(s) for s in seeds],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or len(lines) != len(seeds):
        raise RuntimeError(
            f"replay failed with exit {proc.returncode}: {proc.stderr[-500:]}"
        )
    return {r["seed"]: r["ok"] for r in map(json.loads, lines)}


def run_seeds(cfg_kwargs: dict, mutation: str | None = None) -> tuple[int, list[str]]:
    """Run every seed; return the count of known failures and the unknown ones.

    A failure is known (vllm#65131) only if the same seed, config and mutation
    pass on the fixed checkout.
    """
    failed: dict[int, str] = {}
    for seed in SEEDS:
        fuzz = LifecycleFuzz(seed, Config(**cfg_kwargs))
        try:
            if mutation:
                with MUTATIONS[mutation]():
                    fuzz.run()
            else:
                fuzz.run()
        except InvariantError as e:
            failed[seed] = str(e).split("\n", 1)[0]
    on_fix = replay_on_fix(cfg_kwargs, sorted(failed), mutation)
    known = [s for s in failed if on_fix.get(s)]
    unknown = [msg for s, msg in failed.items() if not on_fix.get(s)]
    return len(known), unknown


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


@pytest.mark.skipif(not FIX_ROOT, reason="VLLM_FIX_ROOT is not set")
def test_vllm_65131_still_reproduces():
    """Fails once the pinned vLLM includes a fix: the signal to move the pin."""
    known, _ = run_seeds({"policy": "recompute", "async_scheduling": True})
    assert known > 0, "vllm#65131 no longer reproduces; update the pinned commit"


def test_mutation_list_matches_module():
    assert sorted(MUTATIONS) == MUTATION_NAMES


@pytest.mark.parametrize("policy", ["fail", "recompute"])
@pytest.mark.parametrize("name", MUTATION_NAMES)
def test_each_mutation_is_caught(name, policy):
    """The replay on the fixed checkout carries the same mutation, so a
    mutation-caused failure is never excused as vllm#65131."""
    _, unknown = run_seeds(
        {"policy": policy, **PROFILES["pressure"]}, mutation=name
    )
    assert unknown, f"mutation {name} survived {len(SEEDS)} seeds ({policy})"
