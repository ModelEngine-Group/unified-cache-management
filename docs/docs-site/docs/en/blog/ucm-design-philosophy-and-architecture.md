---
title: "UCM Design Philosophy and Architecture"
date: 2026-12-30
authors: UCM Team
summary: This post explains UCM's design philosophy and overall architecture: why KV Cache is externalized, how it takes effect in an inference system, and how the Connector, Store and Pipeline cooperate to reuse KV Cache.
cover: assets/images/blog/UCM-logo.png
---

# UCM Design Philosophy and Architecture

During Prefill, the model builds KV Cache for the input context. Multi-turn chat, long-context reasoning, coding and multi-agent workflows share a common trait: system prompts, tool definitions, repository context and conversation history repeat across successive requests. Recomputing those prefixes on every request means paying for the same Prefill again and again.

KV Cache kept inside a single inference process is also bounded by GPU memory and process lifetime. After a restart, a scale-out event or a move to another instance, the work is often lost. UCM's goal is to persist reusable KV Cache to external storage and share it across requests and compatible inference instances, so results that were computed once remain reusable.

## Design philosophy

### 1. Cache is inference infrastructure, not an add-on

UCM does not treat cache as an optional optimization trick. It treats cache as part of the inference infrastructure: persistent, shareable, observable and plannable. The goal is not merely a larger cache, but cache as a first-class citizen of the inference system.

### 2. Externalize instead of over-expanding

Rather than forcing all KV Cache into single-machine GPU memory, UCM externalizes reusable blocks to external storage (filesystems, object storage, shared memory and so on), turning cache capacity from a per-process resource into a larger shared pool. Cache can then be reused across requests, processes and instances, instead of being limited by single-machine memory and process lifetime.

### 3. Reuse before recompute

Under prefix-heavy workloads, reusing existing KV Cache is far cheaper than running Prefill again. UCM looks up and reuses existing blocks first; only the unmatched portion needs to be computed. Inference latency moves from "full Prefill every time" to "incremental Prefill plus loading".

### 4. Compatible, not invasive

UCM integrates with vLLM, vLLM-Ascend and SGLang through engine integration (Connectors/Adapters) rather than requiring engines to be rewritten. Store and Pipeline provide a unified storage interface; the engine owns scheduling, buffers and Attention, while storage owns data movement and persistence.

### 5. Observable and plannable

Whether cache is effective, whether backends are healthy and whether capacity is sufficient should all be observable and plannable. UCM provides metrics, health wrappers and a KV Cache calculator to judge cache reuse in production and to plan capacity.

## Overall architecture

Three kinds of components cooperate to reuse KV Cache:

- **Inference engine**: owns requests, batches, the model and device KV Cache; schedules compute and buffers, executes Attention and manages request lifetime.
- **Engine integration / Connector**: owns hooks, layouts, block identifiers and device addresses; finds reusable blocks, builds transfer metadata, loads and saves, and handles completion.
- **Store interface and factory**: owns Store names, configuration and task interfaces; constructs backends and exposes lookup, prefetch, transfer and completion checks.
- **Pipeline**: owns registered stage combinations and native Store objects; connects storage stages and optional health-check wrappers.
- **Storage stage**: owns host buffers or backend resources; moves data between devices, host memory, filesystems and remote stores.

### How components cooperate

On the KV Cache reuse path, engine integration translates scheduling information into storage operations. Store receives block identifiers and transfer descriptions rather than inferring the model structure. Responsibilities are separated: the engine owns compute and buffers, the integration layer owns block mapping and transfer metadata, Store owns backend construction and task interfaces, Pipeline owns stage combinations, and storage stages own data movement.

### Where reuse happens

In vLLM, the Scheduler-side Connector queries external blocks and reports additional reusable tokens. After the engine allocates destination KV blocks, the Connector maps UCM blocks to engine blocks using the scheduling result. The Worker receives that metadata and loads Store data into engine-provided buffers. The corresponding load must complete before Attention uses the data.

The engine computes the unmatched portion and the Connector submits complete blocks for saving. Lookup, computation and storage have separate completion conditions: finding a block, completing its load and finishing its save are distinct events. See the [request lifecycle](../developer-guide/request-lifecycle.md) for per-step and per-layer ordering.

### Store and Pipeline

`UcmKVStoreBaseV1` is the Python interface used by engine integration. The V1 factory currently registers `UcmPipelineStore`. Pipeline is a Store implementation, not a mandatory extra layer for every backend.

In `Cache|Posix`, Cache owns host buffers and device/host transfers, while Posix owns host/filesystem I/O. Pipeline loads a registered stage combination; names cannot be assembled arbitrarily. Other combinations support 3FS, compression or shared-memory storage. Selection and configuration are covered in the [cache guide](../developer-guide/cache-configuration/index.md).

A health wrapper can prevent unhealthy stages from accepting new operations. Engine integration still handles misses, transfer failures and request completion. The wrapper does not retry inference requests.

### Engine-specific entry points

| Engine | Entry point | Important difference |
| --- | --- | --- |
| vLLM / vLLM-Ascend | `ucm/integration/vllm/ucm_connector.py` | Scheduler/Worker roles; direct, layerwise or model-specific Connector selected by layout |
| SGLang | `ucm/integration/sglang/unifiedcache_store.py` | HiCache owns host caching; the adapter defaults to Posix, preserves other configured pipelines and warns about possible incompatibility |

A common Store interface does not give these engines identical hooks or configuration formats. A backend extension owns storage resources; an engine or cache-layout extension belongs in integration. Continue with [how caching works](../developer-guide/capability-principles.md) and [Store extension](../developer-guide/extending-store.md).

## Why this design

UCM's design revolves around one core question: how to make KV Cache that has been computed once continuously reusable inside an inference system. The answer is to externalize cache, prioritize reuse, decouple storage and build in observability. Cache then graduates from a per-process add-on to part of the inference infrastructure: persistent, shareable, observable and plannable.

## Where to start

- **Run it first**: use the [Quickstart](../user-guide/quick_start/index.md) to choose artifacts, configure your engine and start your first UCM-enabled service;
- **Check your stack**: see the [support matrix](../user-guide/support-matrix/index.md) for engine, model, device and feature coverage;
- **Understand the internals**: follow a request through the [developer guide](../developer-guide/index.md) to learn about cache keys, storage backends and metrics;
- **Debug in production**: read [Operations](../user-guide/observability/index.md) to check whether cache reuse is working and backends are healthy;
- **Plan capacity**: use the [KV Cache calculator](../toolkit/kv-cache-calculator.md) to estimate memory and storage requirements.

UCM provides integration paths for vLLM, vLLM-Ascend and SGLang. The exact engine and backend combinations available for installation are defined by the release artifacts on the Quickstart page.
