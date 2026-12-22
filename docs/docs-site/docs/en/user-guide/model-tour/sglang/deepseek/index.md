# DeepSeek Model Family

=== "H100"

    === "DeepSeek-V4-Flash-0731"

        <span id="h100-deepseek-v4-flash"></span>

        Deploy `DeepSeek-V4-Flash-0731` with UCM on SGLang using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

        The launch flags follow the H100 single-node FP4 High Throughput recipe in the [SGLang Cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/DeepSeek/DeepSeek-V4#hw=h100&variant=flash-official&quant=fp4&strategy=high-throughput&nodes=single).
        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an SGLang CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#sglang-image) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/mnt/model/DeepSeek-V4-Flash-0731
        export IMAGE='<full CUDA UCM image reference from Quickstart>'
        export CONTAINER_NAME=h100-ucm

        mkdir -p /data/ucm/cache /data/ucm/DeepSeek-V4-Flash-0731/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --gpus '"device=0,1,2,3,4,5,6,7"' \
            --ipc=host \
            --network=host \
            -v "$MODEL_PATH:/mnt/model/DeepSeek-V4-Flash-0731:ro" \
            -v /data/ucm:/data/ucm \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h3>2. Configure UCM</h3>

        Select the same integration as in step 3 and create its configuration file **inside the container**.

        === "HiCache"

            <span id="h100-deepseek-v4-flash-config-hicache"></span>

            ```bash
            mkdir -p /data/ucm/cache /data/ucm/DeepSeek-V4-Flash-0731/log

            cat > /workspace/ucm_hicache.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UcmPipelineStore"
                ucm_connector_config:
                  store_pipeline: "Posix"
                  storage_backends: "/data/ucm/cache"
                  posix_io_engine: "psync"
            EOF
            ```

            - `Posix` persists the KV cache under `/data/ucm/cache`.
            - `posix_io_engine: "psync"` selects the synchronous I/O engine.

        === "Linker"

            <span id="h100-deepseek-v4-flash-config-linker"></span>

            ```bash
            mkdir -p /data/ucm/cache /data/ucm/DeepSeek-V4-Flash-0731/log

            cat > /workspace/ucm_linker.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UcmPipelineStore"
                ucm_connector_config:
                  store_pipeline: "Cache|Posix"
                  storage_backends: "/data/ucm/cache"
                  posix_io_engine: "psync"
            EOF
            ```

            - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
            - `posix_io_engine: "psync"` selects the synchronous I/O engine.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        Choose an integration and run the corresponding command **inside the container**:

        === "HiCache"

            <span id="h100-deepseek-v4-flash-hicache"></span>

            ```bash
            export UCM_LOG_PATH=/data/ucm/DeepSeek-V4-Flash-0731/log
            export UC_LOGGER_LEVEL=info

            sglang serve \
              --trust-remote-code \
              --model-path /mnt/model/DeepSeek-V4-Flash-0731 \
              --served-model-name deepseek-ai/DeepSeek-V4-Flash-0731 \
              --tp 8 \
              --moe-runner-backend marlin \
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

            <span id="h100-deepseek-v4-flash-linker"></span>

            ```bash
            export UCM_LOG_PATH=/data/ucm/DeepSeek-V4-Flash-0731/log
            export UC_LOGGER_LEVEL=info

            sglang serve \
              --trust-remote-code \
              --model-path /mnt/model/DeepSeek-V4-Flash-0731 \
              --served-model-name deepseek-ai/DeepSeek-V4-Flash-0731 \
              --tp 8 \
              --moe-runner-backend marlin \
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

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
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

        Expect HTTP 200, `deepseek-ai/DeepSeek-V4-Flash-0731` in the model list, and a chat completion response containing the `choices` field.

        To verify cache reuse, replace the prompt with a fixed input that spans multiple cache pages and resend the request. After the cache write completes, keep the host cache directory, restart the service with the same settings and replay the request. Check the server logs for an external HiCache prefetch or a Linker hit followed by a block load.

    === "DeepSeek-V4.1-Flash-1017"

        <span id="h100-deepseek-v4-1-flash"></span>

        Deploy `DeepSeek-V4.1-Flash-1017` with UCM on SGLang using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

        This example adapts the single-node FP4 High Throughput recipe for V4 Flash Official from the [SGLang Cookbook](https://lmsysorg.mintlify.app/cookbook/autoregressive/DeepSeek/DeepSeek-V4#hw=h100&variant=flash-official&quant=fp4&strategy=high-throughput&nodes=single).

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an SGLang CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#sglang-image) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/mnt/model/DeepSeek-V4.1-Flash-1017
        export IMAGE='<full CUDA UCM image reference from Quickstart>'
        export CONTAINER_NAME=h100-ucm

        mkdir -p /data/ucm/cache /data/ucm/DeepSeek-V4.1-Flash-1017/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --gpus '"device=0,1,2,3,4,5,6,7"' \
            --ipc=host \
            --network=host \
            -v "$MODEL_PATH:/mnt/model/DeepSeek-V4.1-Flash-1017:ro" \
            -v /data/ucm:/data/ucm \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h3>2. Configure UCM</h3>

        Select the same integration as in step 3 and create its configuration file **inside the container**.

        === "HiCache"

            <span id="h100-deepseek-v4-1-flash-config-hicache"></span>

            ```bash
            mkdir -p /data/ucm/cache /data/ucm/DeepSeek-V4.1-Flash-1017/log

            cat > /workspace/ucm_hicache.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UcmPipelineStore"
                ucm_connector_config:
                  store_pipeline: "Posix"
                  storage_backends: "/data/ucm/cache"
                  posix_io_engine: "psync"
            EOF
            ```

            - `Posix` persists the KV cache under `/data/ucm/cache`.
            - `posix_io_engine: "psync"` selects the synchronous I/O engine.

        === "Linker"

            <span id="h100-deepseek-v4-1-flash-config-linker"></span>

            ```bash
            mkdir -p /data/ucm/cache /data/ucm/DeepSeek-V4.1-Flash-1017/log

            cat > /workspace/ucm_linker.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UcmPipelineStore"
                ucm_connector_config:
                  store_pipeline: "Cache|Posix"
                  storage_backends: "/data/ucm/cache"
                  posix_io_engine: "psync"
            EOF
            ```

            - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
            - `posix_io_engine: "psync"` selects the synchronous I/O engine.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        Choose an integration and run the corresponding command **inside the container**:

        === "HiCache"

            <span id="h100-deepseek-v4-1-flash-hicache"></span>

            ```bash
            export UCM_LOG_PATH=/data/ucm/DeepSeek-V4.1-Flash-1017/log
            export UC_LOGGER_LEVEL=info

            sglang serve \
              --trust-remote-code \
              --model-path /mnt/model/DeepSeek-V4.1-Flash-1017 \
              --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1017 \
              --tp 8 \
              --host 0.0.0.0 \
              --port 7800 \
              --mem-fraction-static 0.85 \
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

            <span id="h100-deepseek-v4-1-flash-linker"></span>

            ```bash
            export UCM_LOG_PATH=/data/ucm/DeepSeek-V4.1-Flash-1017/log
            export UC_LOGGER_LEVEL=info

            sglang serve \
              --trust-remote-code \
              --model-path /mnt/model/DeepSeek-V4.1-Flash-1017 \
              --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1017 \
              --tp 8 \
              --host 0.0.0.0 \
              --port 7800 \
              --mem-fraction-static 0.85 \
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

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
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

        Expect HTTP 200, `deepseek-ai/DeepSeek-V4.1-Flash-1017` in the model list, and a chat completion response containing the `choices` field.

        To verify cache reuse, replace the prompt with a fixed input that spans multiple cache pages and resend the request. After the cache write completes, keep the host cache directory, restart the service with the same settings and replay the request. Check the server logs for an external HiCache prefetch or a Linker hit followed by a block load.
