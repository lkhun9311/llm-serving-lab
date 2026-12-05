# llm-serving-lab

Experiments on LLM serving engines (vLLM, SGLang, llm-d) that look for correctness and performance defects in
prefill/decode disaggregation, KV-cache transfer and cache-aware routing.

Each lab states its question, the oracle it checks against, the commands that reproduce it and the result.
Defects found here are filed upstream with a minimal reproduction.

| Lab | Question | Status |
|---|---|---|
| `labs/pd-lifecycle` | Do abort, retry, late completion and block reuse during KV transfer leave the engine in a consistent state? | planned |
| `labs/router-cache` | Does the router's predicted prefix-cache hit match what the engine actually reuses? | planned |
| `labs/adaptive-pd` | When does prefilling a follow-up turn on the decode worker beat ordinary P/D, and when does it lose? | planned |
