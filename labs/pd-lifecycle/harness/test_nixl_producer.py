"""Producer-side NIXL runs and mutation checks against a vLLM checkout.

These need VLLM_ROOT pointing at a vLLM checkout with its Python dependencies
installed.
Without it they are skipped with that reason; CI does not install vLLM.
"""

from __future__ import annotations

import os
import sys
import time

import pytest

ROOT = os.environ.get("VLLM_ROOT")

pytestmark = pytest.mark.skipif(
    not ROOT, reason="VLLM_ROOT is not set; vLLM producer tests not run"
)

if ROOT:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    sys.path.insert(0, ROOT)
    sys.path.insert(0, os.path.dirname(__file__))
    from nixl_producer import Config, InvariantError, NixlProducer
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import base_worker

SEEDS = range(int(os.environ.get("FUZZ_SEEDS", "30")))
CONFIGS = {
    "sync": {},
    "async": {"async_scheduling": True},
    "sync_small_pool": {"num_blocks": 16},
    "async_small_pool": {"async_scheduling": True, "num_blocks": 16},
}


def _kinds(config: dict) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for seed in SEEDS:
        try:
            NixlProducer(seed, Config(**config)).run()
        except InvariantError as e:
            found.setdefault(e.kind, []).append(seed)
    return found


@pytest.mark.parametrize("name", list(CONFIGS))
def test_clean(name):
    assert _kinds(CONFIGS[name]) == {}


def _reap_all(self, done):
    """Release every lease at once, ignoring its deadline."""
    for req_id in list(self._reqs_to_send):
        self._reqs_to_process.discard(req_id)
        del self._reqs_to_send[req_id]
        done.add(req_id)


def _reap_without_forgetting(self, done):
    """Release expired leases but keep tracking them, so they are released again."""
    now = time.perf_counter()
    for req_id, expires in list(self._reqs_to_send.items()):
        if now >= expires:
            done.add(req_id)


def _drop_finished_sending(original):
    def get_transfer_results(self):
        results = original(self)
        results.finished_sending = set()
        return results

    return get_transfer_results


@pytest.mark.parametrize(
    "attr, make, kind",
    [
        ("_reap_expired_send_leases", lambda _: _reap_all, "read_freed_block"),
        ("_reap_expired_send_leases", lambda _: _reap_without_forgetting, "double_send"),
        ("get_transfer_results", _drop_finished_sending, "leak"),
    ],
    ids=["free_before_lease_ends", "report_sent_twice", "never_report_sent"],
)
def test_mutation_is_caught(monkeypatch, attr, make, kind):
    cls = base_worker.NixlBaseConnectorWorker
    monkeypatch.setattr(cls, attr, make(getattr(cls, attr)))
    assert kind in _kinds(CONFIGS["sync"])
