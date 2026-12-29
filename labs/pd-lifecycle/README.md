# pd-lifecycle

Tracking issue: #3.

## Abstract

| Part | Text |
|---|---|
| Background | In prefill/decode disaggregated serving, the decode worker loads KV blocks computed elsewhere, and a request can be aborted, fail to load, or finish loading late while those blocks are shared or reused. |
| Gap | vLLM's unit tests in this area cover the normal lifecycle and individual failure scenarios. About 35 open issues report cases found one at a time, several by contributors with their own harnesses. |
| Purpose | Find out whether combinations of abort, load failure, late reports and block reuse leave the scheduler in a state that no open issue describes. |
| Method | A fault-injecting connector on vLLM's scheduler test utilities, a generator of short step sequences over those events, invariants checked after every step, and one mutation per invariant to prove it can fail. CPU only, vLLM pinned to `d4d5313`. |
| Results | At vLLM `d4d5313`, 200 seeds of 60 events per configuration, in three profiles (default, block pressure where every run preempts, and pressure with chunked prefill). Sync scheduler: no violation. Async scheduler (the GPU default): `fail` policy clean; `recompute` policy leaves requests that never drain in 65/200 (default), 51/200 (pressure) and 39/200 (pressure, chunked) seeds. Every one has a request stalled with an output placeholder after a sync load failure, the root cause of the open issue vllm#65131; with the open fix vllm#65159 applied, all drain. No new upstream defect yet. Three injected defects are each caught: block leak of aborted requests 30/30 seeds, skipped reference decrement 30/30, dropped abort of a running request 21/30 (`fail`) and 25/30 (`recompute`), under the pressure profile. Producer side (NixlConnector on P, simulated D readers and a fake clock for leases): 200 seeds of 80 events in each of seven configurations, no violation; four injected defects are caught, freeing blocks before the lease ends 30/30, reporting a request as sent twice 15/30, never reporting it as sent 30/30, and freeing after the first of two D readers 29/30. |
| Significance | A confirmed case becomes an upstream issue with a reproduction and a fix; a null result bounds which combinations are already safe at this commit. |

Keywords: P/D disaggregation, KV transfer, fault injection, vLLM scheduler

Question: do combinations of abort, KV load failure, late completion and block reuse in vLLM's P/D path leave the scheduler in an inconsistent state that upstream tests do not reach?

## Pinned upstream

vLLM [`d4d5313`](https://github.com/vllm-project/vllm/tree/d4d5313884d22fa94973c61919dcda97b8a75084) (2026-12-05).

## Code paths

All in [`vllm/v1/core/sched/scheduler.py`](https://github.com/vllm-project/vllm/blob/d4d5313884d22fa94973c61919dcda97b8a75084/vllm/v1/core/sched/scheduler.py) at the pinned commit.

| Function | Line | Role |
|---|---|---|
| `__init__` | 203 | `kv_load_failure_policy == "recompute"` sets `recompute_kv_load_failures` |
| `finish_requests` | 3266 | An abort while a KV load is in flight adds the request to `_aborted_kv_loads` (line 3332) |
| `_update_from_kv_xfer_finished` | 3922 | `finished_recving` moves a waiting request to `KV_FETCH_COMPLETED_WAITING`, or frees an aborted one; `finished_sending` frees blocks |
| `_update_requests_with_invalid_blocks` | 3952 | Truncates `num_computed_tokens` at the first invalid block; shared invalid blocks are recomputed by the first request only |
| `_handle_failed_recving` | 4057 | Request-level failure for layouts whose block IDs are not globally unique |
| `_handle_invalid_blocks` | 4073 | Block-level failure: async loads in `kv_holding_waiting`, sync loads in `running`; evicts only under the fail policy |

## Upstream tests in this area

All five files pass on CPU at the pinned commit: 46 tests in the first three, 3 in the last two (`--mem 4G --cpus 4`).
The scenario column comes from the test names and bodies; it is an inventory, not a coverage measurement.

| File | Scenarios |
|---|---|
| `tests/v1/kv_connector/unit/test_kv_load_failure_recovery.py` | Failure policy on receive completion; async, sync and progressive load failure; sync failure with shared blocks; multi-group layouts fail closed |
| `tests/v1/kv_connector/unit/test_invalid_blocks_correctness.py` | Recompute keeps blocks of running requests; fail policy evicts invalid blocks; async recompute does not cache invalid blocks |
| `tests/v1/kv_connector/unit/test_remote_prefill_lifecycle.py` | Basic and interleaved lifecycle; aborted loads count until transfer done; fetch stages cleared on abort; block reservation for in-flight loads |
| `tests/v1/kv_connector/unit/test_error_propagation.py` | Error propagation for sync and async loads |
| `tests/v1/kv_connector/unit/test_cache_pollution_prevention.py` | Invalid blocks evicted so they are not reused |

The files cover the normal lifecycle and individual failure scenarios; whether combinations of abort, failure, late reports and block reuse are untested is the hypothesis this lab checks.

## Known upstream issues and RFCs

Open vLLM issues and RFCs on this lifecycle as of 2026-12-05.
A mismatch is called a duplicate only after it is confirmed to be the same case as one of these.

| Issue | Case |
|---|---|
| [#61768](https://github.com/vllm-project/vllm/issues/61768) | Abort before load-failure processing leaves an invalid prefix-cache block |
| [#61905](https://github.com/vllm-project/vllm/issues/61905) | Late load-failure reports affect unrelated requests after block-ID reuse |
| [#69291](https://github.com/vllm-project/vllm/issues/69291) | Under `recompute`, a failed sync-load block stays cached |
| [#49250](https://github.com/vllm-project/vllm/issues/49250) | `recompute` gives wrong output when a connector rejects a load |
| [#45138](https://github.com/vllm-project/vllm/issues/45138) | Request never finishes after a load failure |
| [#43226](https://github.com/vllm-project/vllm/issues/43226), [#57938](https://github.com/vllm-project/vllm/issues/57938) | `assert req_id in self.requests` in `_update_from_kv_xfer_finished` |
| [#45474](https://github.com/vllm-project/vllm/issues/45474), [#47812](https://github.com/vllm-project/vllm/issues/47812) | Load failure on hybrid-KV models |
| [#65131](https://github.com/vllm-project/vllm/issues/65131) | Sync recovery trips the `num_output_placeholders` assertion |
| [#65938](https://github.com/vllm-project/vllm/issues/65938) | Parked async loads exhaust the pool and stall |
| [#68024](https://github.com/vllm-project/vllm/issues/68024) | Prefill stats keep the full external hit after recovery |
| [#70408](https://github.com/vllm-project/vllm/issues/70408) | Connector-loaded KV is prefix-cached as if vLLM computed it |
| [#63465](https://github.com/vllm-project/vllm/issues/63465) | Mooncake Store split-load omits unattempted blocks from invalidation |
| [#64859](https://github.com/vllm-project/vllm/issues/64859) | Bidirectional NIXL request hangs in `WAITING_FOR_REMOTE_KVS` |
| [#60986](https://github.com/vllm-project/vllm/issues/60986), [#63336](https://github.com/vllm-project/vllm/issues/63336) | RFCs on scheduler-owned transfer obligations and MoRIIO reclamation |

This area is crowded: about 35 open issues match the search terms, and several authors run their own harnesses.
The harness has to reach combinations none of the rows above describe, or it finds nothing new.

## Harness

`harness/lifecycle_fuzz.py` runs the real vLLM scheduler with a simulated connector and model runner.
Each event is one of: add a request (random length, shared prefix, external tokens, async or sync load), a scheduler step, a load report from the worker (success, one failed block, or a request-level failure), or an abort.

Worker contract the simulation follows, so a violation is the scheduler's and not the harness's:

- one load per request, reported exactly once, including after an abort;
- a failed block is reported only from the range the connector actually granted, not from the local prefix hit;
- a sync load fails in the forward pass of the step that first schedules it, whichever event caused that step;
- request IDs restart at 1 in every run, so a failing seed reproduces when run alone.

The scheduler is created with `async_scheduling` set explicitly (default on, as on GPU), because vLLM's CPU platform turns it off and another environment may not.

Invariants after every event: each block's `ref_cnt` equals the number of requests holding it; no held block is in the free queue; no request finishes twice; no request reports a finish after an abort.
At the end every load is reported, the scheduler is stepped until empty, and both the harness's own leftover list and vLLM's `assert_scheduler_empty` must pass.

`harness/mutations.py` patches vLLM in memory with three defects; `harness/test_lifecycle_fuzz.py` requires each to be caught.

```bash
VLLM_ROOT=/path/to/vllm python labs/pd-lifecycle/harness/run.py --seeds 0:300 --policy fail
VLLM_ROOT=/path/to/vllm python -m pytest -q labs/pd-lifecycle/harness/test_lifecycle_fuzz.py
```

CI does not install vLLM, so these tests are skipped there with the reason printed.

A run is excused as vllm#65131 only if every stuck request either carries its signature (async scheduler, `recompute` policy, RUNNING, an output placeholder left, and a block whose sync load was reported failed), or drains cleanly once the signature requests are aborted, with all invariants and the final leak checks run during that extra drain. The signature requests are always released, even when every stuck request matches, so a known stall cannot hide a leak. The release repeats at most five times, because the extra drain can hit the same defect again. The mutation tests also run under `recompute`, so the release path is shown not to hide an injected defect. A separate test fails once the pinned vLLM no longer reproduces vllm#65131, which is the signal to move the pin.

Profiles: `default`; `pressure` (20 blocks, 32 output tokens, more arrivals), where every run preempts and a test fails if fewer than half do; `pressure_chunked` (the same with a 64-token batch budget).

The simulated connector is vLLM's `create_mock_connector`, a bare `Mock`. Its unset methods return a truthy `Mock`, and a truthy `has_pending_block_frees()` makes the scheduler skip preemption. Every method the scheduler reads is pinned to the `KVConnectorBase_V1` consumer default; before that, a block-pressure run that could not preempt looked like a new deadlock.

Limits of the current event model: no multiple KV cache groups, and load reports never arrive out of order with schedule steps.
The producer side is covered by the separate harness below.

### Producer side

`harness/nixl_producer.py` runs the prefill (P) engine for real: the scheduler, the NIXL connector's scheduler role, and its pull-mode worker role with vLLM's `FakeNixlWrapper`.
Only the decode (D) readers and the model are simulated.
A finished P request keeps its blocks until every D reader has sent its read notification, or until its lease expires.
Each simulated D reader reads at a random later step, sends lease heartbeats, or never reads; a fake `perf_counter` lets leases expire without sleeping.

Invariants: a D read before the lease expires finds the blocks still owned by that request; the worker reports each request as sent at most once; block reference counts match the requests holding them; after the clock passes every lease, no request or block is left.

Configurations: sync and async scheduler, a 16-block pool that preempts, two D readers (sync) and four (async), and chunked prefill with a 32-token batch budget.
`harness/test_nixl_producer.py` requires each configuration to run clean and each of four injected defects to be caught.

```bash
VLLM_ROOT=/path/to/vllm PYTHONPATH=/path/to/vllm python -m pytest -q labs/pd-lifecycle/harness/test_nixl_producer.py
```

## Next

1. Hybrid layouts with multiple KV cache groups.
2. Load reports that arrive out of order with schedule steps.

## Earlier plan

1. A fault-injecting connector on `tests/v1/kv_connector/unit/utils.py` (`create_scheduler`, `create_request`, `create_model_runner_output`) that can, per step, report `invalid_block_ids`, `failed_recving` or `finished_recving` for any in-flight request, or drop and delay those reports.
2. A generator of short step sequences mixing those reports with `finish_requests` (abort), new arrivals that share prefixes, and preemption.
3. Invariants checked after every step: block reference counts consistent with live requests, no cached block with invalid content, every request finishes exactly once, `_aborted_kv_loads` drains.
4. A mutation for each invariant, so a check that cannot fail is caught.
