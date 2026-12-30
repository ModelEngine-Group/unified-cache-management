# AISBench Performance Test — GLM5.3 + A5 4-Node 1P1D PD Disaggregation with UCM

This page records the AISBench performance baseline for GLM5.3 deployed with 1P1D (one Prefill instance plus one Decode instance) prefill-decode disaggregation and UCM on four A5 nodes (eight devices per node). The deployment follows the A5 section of the [model tutorial](../user-guide/model-tour/vllm/glm/glm-5.3.md); metric definitions are in [AISBench](aisbench.md).

## Benchmark Results

### Performance Testing

The test ran on **vLLM-Ascend 0.34rc** with the 1P1D four-node PD disaggregation deployment, driven by [aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix). It covers three output lengths — 64K/128K/256K, all with a 1K input length — and three cache hit rates (90%/95%/97%), nine workloads in total.

### Detailed Performance Data

| Output Length | Input Length | Cache Hit Rate | Concurrency | TTFT Avg (ms) | TPOT Avg (ms) | QPS | E2E Throughput (tokens/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64K | 1K | 90% | 64 | 10595.6 | 12.4 | 2.5431 | 169302.274 |
| 64K | 1K | 95% | 76 | 10132.8 | 12.5 | 3.0228 | 201233.3673 |
| 64K | 1K | 97% | 60 | 10115.4 | 12.3 | 2.4197 | 161086.5869 |
| 128K | 1K | 90% | 32 | 11510 | 12.6 | 1.216 | 160638.126 |
| 128K | 1K | 95% | 34 | 10076 | 12.7 | 1.374 | 181491.9101 |
| 128K | 1K | 97% | 28 | 10663 | 12.2 | 1.133 | 149683.813 |
| 256K | 1K | 90% | 12 | 11202 | 12.8 | 0.467 | 122860.2318 |
| 256K | 1K | 95% | 12 | 10470 | 13 | 0.482 | 126918.8283 |
| 256K | 1K | 97% | 11 | 10197 | 12.8 | 0.452 | 118864.5454 |

## Test Environment

| Item | Configuration |
| --- | --- |
| Model | GLM5.3-w8a8c8-mxfp8 |
| Hardware | 4 × A5 nodes (two for Prefill, two for Decode) |
| Deployment | PD disaggregation (1P1D) |
| Parallelism | P: MLA PP2+TP8, MoE EP16+TP1; D: MLA DP16+TP1, MoE EP16+TP1 |
| Inference engine | vLLM-Ascend 0.34rc |
| Test script | [aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix) |
| Benchmark | AISBench |
