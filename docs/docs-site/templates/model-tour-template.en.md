# <Model-Name>

!!! info "Document Baseline"
    - **UCM Version**: `<verified-ucm-version, e.g. v0.11.0>`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`<ver1>`, `<ver2>`) · vLLM (`<ver3>`)</span>

## Overview

<!-- Optional: 1-2 sentences summarizing cross-hardware or cross-version notes. Do NOT place version/tab selection instructions inside Sections 1–5. -->

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A2 | `vLLM-Ascend <ver1> / <ver2>` | [<Model-Name-Quant>](<modelscope-or-hf-url>) |
| H100 | `vLLM <ver3>` | [<Model-Name>](<huggingface-or-modelscope-url>) |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a2", "versions": ["<ver1>", "<ver2>"]}, {"device": "h100", "versions": ["<ver3>"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="a2" data-version="<ver1>,<ver2>" markdown>

<!-- Fill in supported features (e.g. Prefix Cache, PD Disaggregation, MTP, parallelism) and known restrictions for this hardware/version, or keep a concise TBD note. -->

</div>

<div class="ucm-variant" data-device="h100" data-version="<ver3>" markdown>

<!-- Fill in supported features and known restrictions for this hardware/version, or keep a concise TBD note. -->

</div>

## 2. Start the Docker Container

<!-- Prefer a single shared container startup block per (hardware, engine version).
     Only separate by deployment mode (e.g. Mixed vs PD) if container mounts, env vars, or startup parameters genuinely differ. -->

<div class="ucm-variant" data-device="a2" markdown>

<!-- Provide the host-side image selection note (linking ../../../quick_start/index.md) and Docker container startup command for this hardware/version. -->

</div>

<div class="ucm-variant" data-device="h100" markdown>

<!-- Provide the host-side Docker container startup command for H100. -->

</div>

## 3. Configure UCM

<!-- Prefer a single shared UCM configuration per (hardware, engine version).
     Use local === tabs or subsections only when real configuration variants exist (e.g. Connector v1/v2, HiCache/Linker, or genuinely distinct PD config).
     Link ../../../../reference/config-parameters.md for parameter definitions. -->

<!-- Provide the UCM configuration file creation command and brief parameter notes here. -->

## 4. Launch the Service

<!-- Use ### 4.1 / ### 4.2 subheadings to separate deployment modes (e.g. Mixed Prefill/Decode vs PD Disaggregation).
     Local === tabs may be used for integration/connector or mode switches when needed. -->

<div class="ucm-variant" data-device="a2" data-version="<ver1>,<ver2>" markdown>

### 4.1 Mixed Prefill/Decode

<!-- Optional link to upstream official tutorial + launch command for colocated/mixed deployment. -->

### 4.2 PD Disaggregation

<!-- Launch commands for Prefill, Decode, and Proxy (if validated for this hardware/version). -->

</div>

<div class="ucm-variant" data-device="h100" data-version="<ver3>" markdown>

<!-- Launch command on H100. -->

</div>

## 5. Call the API

<!-- Provide health check, model list check, and a sample chat/completion verification command with expected output.
     If endpoints or model names differ across variants, wrap only the differing blocks in .ucm-variant. -->
