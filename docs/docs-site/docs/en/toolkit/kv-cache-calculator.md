---
template: calculator.html
---

# KV Cache Size Calculator

The KV Cache calculator estimates KV memory usage from model architecture, token count, batch size and parallelism settings. It runs in the browser without starting a model, helping you plan capacity for context length and concurrent requests before deployment.

Use it when:

- Estimating how much memory to reserve for KV Cache before increasing context length or batch size.
- Comparing per-device and cluster KV capacity under the displayed formulas when changing KV data types or TP/DP settings.
- Estimating total token capacity from a known memory budget available to KV Cache.
- Comparing vLLM, vLLM-Ascend on Atlas A2/A3 and vLLM-Ascend on Ascend 950 (A5), including their different block sizes and KV cache layouts.

The catalog covers the model families in the User Guide — DeepSeek V3/V3.1/V3.2/V4/V4.1, Qwen2.5/Qwen3/Qwen3.5/Qwen3.6/Qwen3.8/Qwen4, GLM, Kimi, MiniMax and Llama. Choose a model family and a model, set the execution parameters, and inspect the capacity result and formula. For the reverse token calculation, enter memory available to KV after subtracting model weights, runtime overhead and reserved space. Results follow the model formulas shown on the page; verify the inference engine's actual KV layout and TP sharding or replication behavior before deployment.

The calculator uses a single model selector for standard and hybrid architectures; the inputs adapt to the selected model. The calculator follows the documentation site language; use the language selector in the site header to switch between English and Chinese. For hybrid models, the calculator uses the selected engine/platform capabilities (for example, DeepSeek V4 page tables and the A2/A3 versus A5 cache formats) and separates HBM occupancy from the UCM dump volume. Open **Ascend Atlas A2/A3 vs A5 (950): KV cache layout changes** under the formula reference for the main differences.
