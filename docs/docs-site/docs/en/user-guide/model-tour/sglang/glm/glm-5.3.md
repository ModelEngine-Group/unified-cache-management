# GLM-5.3

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>SGLang (`0.5.23`, `1.0.0`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| H100 | `SGLang 0.5.23 / 1.0.0` | [GLM-5.3-W4A8](https://huggingface.co/gpustack/GLM-5.3-W4A8#sglang) |

<div class="ucm-model-selector" data-ucm-model-selector data-engine="sglang" data-catalog='[{"device": "h100", "versions": ["0.5.23", "1.0.0"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="h100" data-version="0.5.23" markdown>

*TBD — Supported features and restrictions for **H100 / SGLang 0.5.23** will be documented here.*

</div>

<div class="ucm-variant" data-device="h100" data-version="1.0.0" markdown>

*TBD — Supported features and restrictions for **H100 / SGLang 1.0.0** will be documented here.*

</div>

## 2. Start the Docker Container

Deploy `GLM-5.3-W4A8` with UCM on SGLang using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

The launch settings follow the [GPUStack GLM-5.3-W4A8](https://huggingface.co/gpustack/GLM-5.3-W4A8#sglang) model card, tested with SGLang dev on 8 × H20-3e. The H100 example with UCM has not been verified on hardware.

Keep `sitecustomize.py` in the checkpoint repository root. The launch commands add this directory to `PYTHONPATH` so each worker can remap FP8 scale names when loading the weights.

Set `MODEL_PATH` to the local model directory and copy an SGLang CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#sglang-image) into `IMAGE`. Run on the **host**:

```bash
export MODEL_PATH=/mnt/model/GLM-5.3-W4A8
export IMAGE='<full CUDA UCM image reference from Quickstart>'
export CONTAINER_NAME=h100-ucm

mkdir -p /data/ucm/cache /data/ucm/GLM-5.3-W4A8/log
docker pull "$IMAGE"

docker run --rm -it \
    --name "$CONTAINER_NAME" \
    --gpus '"device=0,1,2,3,4,5,6,7"' \
    --ipc=host \
    --network=host \
    -v "$MODEL_PATH:/mnt/model/GLM-5.3-W4A8:ro" \
    -v /data/ucm:/data/ucm \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

## 3. Configure UCM

Select the same integration as in step 4 and create its configuration file **inside the container**.

=== "HiCache"

    ```bash
    mkdir -p /data/ucm/cache /data/ucm/GLM-5.3-W4A8/log

    cat > /workspace/ucm_hicache.yaml <<'EOF'
    ucm_connectors:
      - ucm_connector_name: "UcmPipelineStore"
        ucm_connector_config:
          store_pipeline: "Posix"
          storage_backends: "/data/ucm/cache"
          # Specify the maximum filesystem capacity available to UCM (GiB).
          # By default, eviction starts when the estimated KV cache usage reaches 70% of the configured capacity.
          # For remote filesystems, we recommend dedicating the filesystem to the UCM KV cache and specifying its total available capacity.
          #posix_capacity_gb:
          posix_io_engine: "psync"
          posix_data_trans_concurrency: 128
    EOF
    ```

    - `Posix` persists the KV cache under `/data/ucm/cache`.
    - `posix_io_engine: "psync"` selects the synchronous I/O engine.

=== "Linker"

    ```bash
    mkdir -p /data/ucm/cache /data/ucm/GLM-5.3-W4A8/log

    cat > /workspace/ucm_linker.yaml <<'EOF'
    ucm_connectors:
      - ucm_connector_name: "UcmPipelineStore"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          storage_backends: "/data/ucm/cache"
          # Specify the maximum filesystem capacity available to UCM (GiB).
          # By default, eviction starts when the estimated KV cache usage reaches 70% of the configured capacity.
          # For remote filesystems, we recommend dedicating the filesystem to the UCM KV cache and specifying its total available capacity.
          #posix_capacity_gb:
          posix_io_engine: "psync"
          posix_data_trans_concurrency: 128
    EOF
    ```

    - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
    - `posix_io_engine: "psync"` selects the synchronous I/O engine.

For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

## 4. Launch the Service

Choose an integration and run the corresponding command **inside the container**:

=== "HiCache"

    ```bash
    export UCM_LOG_PATH=/data/ucm/GLM-5.3-W4A8/log
    export UC_LOGGER_LEVEL=info
    export ENABLE_UCM_PATCH=1

    export PYTHONPATH="/mnt/model/GLM-5.3-W4A8${PYTHONPATH:+:$PYTHONPATH}"

    python3 -m sglang.launch_server \
      --model-path /mnt/model/GLM-5.3-W4A8 \
      --served-model-name zai-org/GLM-5.3 \
      --tp-size 8 \
      --trust-remote-code \
      --mem-fraction-static 0.85 \
      --reasoning-parser glm45 \
      --tool-call-parser glm47 \
      --context-length 300000 \
      --kv-cache-dtype fp8_e4m3 \
      --cuda-graph-max-bs-decode 32 \
      --speculative-algorithm EAGLE \
      --speculative-num-steps 5 \
      --speculative-eagle-topk 1 \
      --speculative-num-draft-tokens 6 \
      --host 0.0.0.0 \
      --port 7800 \
      --enable-hierarchical-cache \
      --hicache-ratio 2.0 \
      --hicache-mem-layout page_first \
      --hicache-write-policy write_through \
      --hicache-storage-backend dynamic \
      --hicache-storage-prefetch-policy wait_complete \
      --hicache-storage-backend-extra-config '{
        "backend_name": "unifiedcache",
        "module_path": "ucm.integration.sglang.unifiedcache_store",
        "class_name": "UnifiedCacheStore",
        "interface_v1": 1,
        "kv_connector_extra_config": {"UCM_CONFIG_FILE": "/workspace/ucm_hicache.yaml"}
      }'
    ```

    `--hicache-ratio 2.0` sets the host KV cache pool to twice the size of the device KV cache pool. Adjust the ratio to fit available host memory. Setting `--hicache-size` in GB per rank overrides the ratio. See [SGLang HiCache sizing](https://docs.sglang.io/docs/advanced_features/hicache_design#related-parameters).

    `--hicache-storage-backend-extra-config` connects HiCache to UCM using the configuration file from the previous step.

    | Field | Purpose |
    | --- | --- |
    | `module_path` | Specifies the UCM storage adapter module. |
    | `interface_v1` | Set to `1` with the `page_first` memory layout. |
    | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_hicache.yaml`. |

=== "Linker"

    ```bash
    export UCM_LOG_PATH=/data/ucm/GLM-5.3-W4A8/log
    export UC_LOGGER_LEVEL=info
    export ENABLE_UCM_PATCH=1

    export PYTHONPATH="/mnt/model/GLM-5.3-W4A8${PYTHONPATH:+:$PYTHONPATH}"

    python3 -m sglang.launch_server \
      --model-path /mnt/model/GLM-5.3-W4A8 \
      --served-model-name zai-org/GLM-5.3 \
      --tp-size 8 \
      --trust-remote-code \
      --mem-fraction-static 0.85 \
      --reasoning-parser glm45 \
      --tool-call-parser glm47 \
      --context-length 300000 \
      --kv-cache-dtype fp8_e4m3 \
      --cuda-graph-max-bs-decode 32 \
      --speculative-algorithm EAGLE \
      --speculative-num-steps 5 \
      --speculative-eagle-topk 1 \
      --speculative-num-draft-tokens 6 \
      --host 0.0.0.0 \
      --port 7800 \
      --enable-unified-cache-external-linker \
      --unified-cache-external-linker-backend dynamic \
      --unified-cache-external-linker-config '{
        "linker": "UcmDirectLinker",
        "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
        "linker_extra_config": {"UCM_CONFIG_FILE": "/workspace/ucm_linker.yaml"}
      }'
    ```

    `--unified-cache-external-linker-config` connects Linker to UCM using the configuration file from the previous step.

    | Field | Purpose |
    | --- | --- |
    | `linker` | Selects `UcmDirectLinker`. |
    | `linker_module_path` | Specifies the Linker module. |
    | `linker_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_linker.yaml`. |

## 5. Call the API

Once the service is ready, open a **second host terminal**:

```bash
curl --fail http://127.0.0.1:7800/health
curl --fail http://127.0.0.1:7800/v1/models

curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "zai-org/GLM-5.3",
        "messages": [
            {
                "role": "user",
                "content": "Explain the role of KV cache in large language model inference."
            }
        ],
        "max_tokens": 1024,
        "temperature": 0
    }'
```

Expect HTTP 200, `zai-org/GLM-5.3` in the model list, and a chat completion response containing the `choices` field.

To verify cache reuse, replace the prompt with a fixed input that spans multiple cache pages and resend the request. After the cache write completes, keep the host cache directory, restart the service with the same settings and replay the request. Check the server logs for an external HiCache prefetch or a Linker hit followed by a block load.
