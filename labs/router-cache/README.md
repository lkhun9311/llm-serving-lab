# router-cache

Tracking issue: #4.

## Abstract

| Part | Text |
|---|---|
| Background | A cache-aware router sends a request to the engine it predicts holds the longest cached prefix; a wrong prediction costs a full prefill on the chosen engine. |
| Gap | llm-d-router exports predicted and delivered cached tokens as separate aggregate histograms, so a gap between them does not show which requests diverged or why. Prediction defects in this producer are reported and fixed quickly, one at a time. |
| Purpose | Measure, per request, the difference between the router's predicted cached tokens and the count vLLM reports, and find the divergences with a fixable cause. |
| Method | A replayer that joins the router's prediction and vLLM's `cached_tokens` by request ID, run under one perturbation at a time (block size mismatch, `cache_salt`, eviction, dropped KV events, engine restart), with a mutated join to prove the comparison can fail. CPU or simulator first, llm-d-router pinned to `8aee2f8`. |
| Results | None yet. |
| Significance | A confirmed divergence becomes an upstream issue with a reproduction and a fix; the per-request join itself may be worth proposing upstream as a span attribute. |

Keywords: prefix-cache routing, llm-d, KV events, vLLM

Question: for a request routed by llm-d-router's precise prefix-cache producer to vLLM, how far is the router's predicted cached-token count from the count vLLM reports for that same request, and which divergences have a fixable cause?

## Pinned upstream

llm-d-router [`8aee2f8`](https://github.com/llm-d/llm-d-router/tree/8aee2f8509be3468be72db00bf43026c234a835d) (2026-12-04).

## Code paths

Paths are under `pkg/epp/framework/plugins/requesthandling/dataproducer/` at the pinned commit.

| File | Function | Role |
|---|---|---|
| `preciseprefixcache/producer.go` | `New` (223) | Builds the KV-block index and the KV-event pool for the configured engine type |
| `preciseprefixcache/producer.go` | `Produce` (406), `matchEndpointBlockKeys` (513) | Hashes the tokenized request into block keys and looks up each endpoint's match |
| `preciseprefixcache/prerequest.go` | `predictedCachedTokens` (114), `gpuCachedTokens` (120), `recordPrediction` (145) | Turns the match into the predicted count and records it for the chosen endpoint |
| `prefixmetrics/metrics.go` | `RecordPrediction` (183), `RecordGPUMiss` (208), `PredictionTarget` (245) | Prometheus histograms and counters; picks the prefill endpoint for P/D requests |

## What upstream already measures

[`docs/metrics.md`](https://github.com/llm-d/llm-d-router/blob/8aee2f8509be3468be72db00bf43026c234a835d/docs/metrics.md#prefix-cache-prediction) at the pinned commit documents:

- predicted, best-selected and best-available cached tokens, and prompt tokens, observed in one call per request;
- `prefix_gpu_miss_tokens_total`, split by whether the missing tokens were on a filtered or an unpicked endpoint;
- a delivered pair, `request_cached_tokens` over `request_input_tokens`, from the response usage.

The predicted and delivered pairs are separate histograms, so their ratio compares aggregates over two different observation points.
The span attributes in `pkg/common/observability/semconv/llm_d.go` carry the match key count and longest chain, but not a per-request predicted count next to the delivered count.
That per-request pairing is what this lab adds; whether it finds causes the aggregates hide is the hypothesis.

## Known upstream issues and PRs

Open as of 2026-12-05. A divergence is called a duplicate only after it is confirmed to be the same case.

| Item | Case |
|---|---|
| [#4373](https://github.com/llm-d/llm-d-router/issues/4373) (ours), fix in [#4525](https://github.com/llm-d/llm-d-router/pull/4525) by another contributor | The block holding the last prompt token is credited, but vLLM always recomputes it |
| [#2889](https://github.com/llm-d/llm-d-router/issues/2889) | Overcounts CPU hits when splitting larger blocks |
| [#2873](https://github.com/llm-d/llm-d-router/issues/2873) | Engine-specific block size adaptation (assigned) |
| [#3574](https://github.com/llm-d/llm-d-router/issues/3574) | In-memory index: evicting one engine block strips keys a sibling block shares |
| [#3788](https://github.com/llm-d/llm-d-router/issues/3788) | 1:many realign copies an engine block's extra keys to every sub-block |
| [#4636](https://github.com/llm-d/llm-d-router/issues/4636) | Repeated prompt blocks complete prefill early in the in-flight load producer |
| [#4844](https://github.com/llm-d/llm-d-router/issues/4844) | `kv_cache_events_missed_total` recounts a sequence gap on every frame |
| [#4886](https://github.com/llm-d/llm-d-router/issues/4886) | Speculative rows written to Redis by an earlier version are never cleared |
| [#3861](https://github.com/llm-d/llm-d-router/issues/3861), [#4467](https://github.com/llm-d/llm-d-router/issues/4467) | SGLang precise prefix-cache gap trackers (out of scope here) |
| [#3912](https://github.com/llm-d/llm-d-router/pull/3912) | Resolves external session block paths against KV-event residency |

Prediction-accuracy defects in this producer get claimed quickly, including the one this account reported.
New findings need a reproduction and a fix ready before the upstream issue is opened (see `docs/process.md`).

## Next

1. A replayer that sends a fixed request set through the EPP to one vLLM endpoint and joins, per request ID, the predicted count with the response's `cached_tokens`.
   First on CPU with a small model or the llm-d inference simulator, before any GPU run.
2. Perturbations one at a time: block size mismatch, `cache_salt`, eviction under KV pressure, dropped KV events, engine restart.
3. A mutation of the join (off-by-one block, swapped request IDs) to show the comparison can fail.
