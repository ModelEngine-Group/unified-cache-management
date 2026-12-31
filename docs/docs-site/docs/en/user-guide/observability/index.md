# Operations

First establish that requests complete, then verify external reuse, then investigate performance and failures. Service health describes the engine, a cache hit describes matching, and transfer/error metrics describe storage operations.

**Runtime mode control (hot switch).** A running vLLM engine using UCM can be switched on or off through `GET/POST /v1/ucm/runtime_mode` without restarting. `runtime_mode` (default `enabled`) is the only startup option; the switch is in memory and resets on restart. Disabling only bypasses new scheduler lookups: in-flight load/dump, dumps of already-admitted requests, and configured Store health probes and GC continue. See [Runtime mode control](runtime-mode.md) for the API, DP scope and limitations.

| Question | Guide |
| --- | --- |
| Is external reuse actually enabled? | [Verify external cache](verify-cache.md) |
| How do I switch UCM on or off while the engine is running? | [Runtime mode control](runtime-mode.md) |
| How do I collect and view metrics? | [Metrics setup](metrics.md) |
| Why has a backend stopped accepting cache work? | [Storage health](health-metrics.md) |
| How can I estimate prefix reuse opportunities? | [Trace mode](../diagnostics/trace-mode.md) |
| What should I check after an error or failed initialization? | [Troubleshooting](../../reference/troubleshooting.md) |
| What are the units, labels and denominators? | [Metric semantics](metrics-reference.md) |

Compare latency and throughput under the same workload. The [toolkit](../../toolkit/index.md) supports ad hoc metric and network inspection.
