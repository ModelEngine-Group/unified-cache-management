# GLM Model Family

=== "A2"

    === "GLM-4.7-W8A8-floatmtp"

        Deploy [GLM-4.7-W8A8-floatmtp](https://www.modelscope.cn/models/Eco-Tech/GLM-4.7-W8A8-floatmtp) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800 A2.

        ## 1. Start the Docker container

        Set `MODEL_PATH` to the local model directory and copy a **UCM image** reference supporting GLM-4.7 and your Ascend hardware from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-4.7-W8A8-floatmtp
        export IMAGE='<full Ascend UCM image reference from Quickstart>'
        export CONTAINER_NAME=glm47-ucm

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --ipc=host \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci_manager \
            --device /dev/devmm_svm \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi:ro \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
            -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
            -v /etc/hccn.conf:/etc/hccn.conf:ro \
            -v "$MODEL_PATH:/data/weights/GLM-4.7-W8A8-floatmtp:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        ## 2. Configure UCM

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 32
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 32` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        ## 3. Launch the service

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM4.x.html).

        Run **inside the container**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-4.7-W8A8-floatmtp
        export ENABLE_UCM_PATCH=1
        export VLLM_CPU_AFFINITY=1
        export HCCL_BUFFSIZE=512

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_OP_EXPANSION_MODE=AIV

        export VLLM_ASCEND_BALANCE_SCHEDULING=1
        export VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE=1

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --data-parallel-size 1 \
            --tensor-parallel-size 8 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name glm \
            --max-model-len 133000 \
            --max-num-batched-tokens 8192 \
            --max-num-seqs 16 \
            --async-scheduling \
            --quantization ascend \
            --trust-remote-code \
            --gpu-memory-utilization 0.9 \
            --speculative-config '{"num_speculative_tokens":3,"method":"mtp"}' \
            --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"enable_cpu_binding":false,"enable_shared_expert_dp":true,"ascend_fusion_config":{"fusion_ops_gmmswigluquant":false}}' \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'
        ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        ## 4. Call the API

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "glm",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

    === "GLM-5.2-w4a8c8"

        <span id="a2-glm-5-2-w4a8c8"></span>

        Deploy [GLM-5.2-w4a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.2-w4a8c8) with UCM on vLLM-Ascend 0.34.0rc1 using a prebuilt Docker image on a single Atlas 800 A2 node (8 cards, TP8). Both Connector v1 and Connector v2 configurations are provided.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.2-w4a8c8
        export IMAGE='<full A2 UCM image reference from Quickstart>'
        export CONTAINER_NAME=glm52w4a8c8-ucm-a2

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --ipc=host \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci_manager \
            --device /dev/devmm_svm \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi:ro \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
            -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
            -v /etc/hccn.conf:/etc/hccn.conf:ro \
            -v "$MODEL_PATH:/data/weights/GLM-5.2-w4a8c8:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h3>2. Configure UCM</h3>

        Run **inside the container** to create the UCM configuration file for your chosen connector version:

        === "Connector v1"

            ```bash
            cat > /workspace/ucm_config_example.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UcmPipelineStore"
                ucm_connector_config:
                  store_pipeline: "Cache|Posix"
                  storage_backends: "/data/ucm/cache"
                  posix_capacity_gb: 10240
                  posix_io_engine: "psync"
                  posix_data_trans_concurrency: 32
            EOF
            ```

        === "Connector v2"

            ```bash
            cat > /workspace/ucm_config_v2.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UCMConnectorV2"
                ucm_connector_config:
                  store_pipeline: "Cache|Posix"
                  cache_buffer_capacity_gb: 128
                  storage_backends: "/data/ucm/cache"
                  posix_capacity_gb: 10240
                  posix_io_engine: "psync"
            EOF
            ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O. Connector v1 uses `posix_data_trans_concurrency: 32` to limit concurrent Posix transfer tasks; Connector v2 uses `cache_buffer_capacity_gb: 128` to configure host memory cache capacity in GiB.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        Run **inside the container**:

        === "Connector v1"

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.2-w4a8c8
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            export VLLM_USE_V2_MODEL_RUNNER=1
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=200
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            export ACL_OP_INIT_MODE=1
            export CPU_AFFINITY_CONF=1
            export VLLM_ASCEND_ENABLE_MLAPO=1
            export VLLM_ENGINE_READY_TIMEOUT_S=3600
            export VLLM_RPC_TIMEOUT=3600000
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export TASK_QUEUE_ENABLE=1
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port 7800 \
                --served-model-name glm52 \
                --data-parallel-size 1 \
                --tensor-parallel-size 8 \
                --enable-expert-parallel \
                --seed 1024 \
                --max-model-len 65536 \
                --max-num-batched-tokens 8192 \
                --max-num-seqs 128 \
                --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
                --trust-remote-code \
                --quantization ascend \
                --gpu-memory-utilization 0.9 \
                --kv-cache-dtype int8 \
                --attention_config.indexer_kv_dtype int8 \
                --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
                --enable-prefix-caching \
                --async-scheduling \
                --api-server-count 1 \
                --kv-transfer-config '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                    }
                }'
            ```

        === "Connector v2"

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.2-w4a8c8
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            export VLLM_USE_V2_MODEL_RUNNER=1
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=200
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            export ACL_OP_INIT_MODE=1
            export CPU_AFFINITY_CONF=1
            export VLLM_ASCEND_ENABLE_MLAPO=1
            export VLLM_ENGINE_READY_TIMEOUT_S=3600
            export VLLM_RPC_TIMEOUT=3600000
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export TASK_QUEUE_ENABLE=1
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port 7800 \
                --served-model-name glm52 \
                --data-parallel-size 1 \
                --tensor-parallel-size 8 \
                --enable-expert-parallel \
                --seed 1024 \
                --max-model-len 65536 \
                --max-num-batched-tokens 8192 \
                --max-num-seqs 128 \
                --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
                --trust-remote-code \
                --quantization ascend \
                --gpu-memory-utilization 0.9 \
                --kv-cache-dtype int8 \
                --attention_config.indexer_kv_dtype int8 \
                --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
                --enable-prefix-caching \
                --async-scheduling \
                --api-server-count 1 \
                --kv-transfer-config '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.v2.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_load_failure_policy": "fail",
                    "kv_connector_extra_config": {
                        "UCM_CONFIG_FILE": "/workspace/ucm_config_v2.yaml"
                    }
                }'
            ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Uses `ucm.integration.vllm.ucm_connector` for Connector v1 or `ucm.integration.vllm.v2.ucm_connector` for Connector v2. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml` (v1) or `/workspace/ucm_config_v2.yaml` (v2). |

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "glm52",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `glm52` in the model list, and a chat completion response containing the `choices` field.

    === "GLM-5.3-Flash-w4a8"

        <span id="a2-glm-5-3-flash-w4a8"></span>

        Deploy `GLM-5.3-Flash-w4a8` with UCM on vLLM-Ascend 0.34.0rc1 using a prebuilt Docker image on a single Atlas 800 A2 node (8 cards, TP8). Both Connector v1 and Connector v2 configurations are provided.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.3-Flash-w4a8
        export IMAGE='<full A2 UCM image reference from Quickstart>'
        export CONTAINER_NAME=glm53flashw4a8-ucm-a2

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --ipc=host \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci_manager \
            --device /dev/devmm_svm \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi:ro \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
            -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
            -v /etc/hccn.conf:/etc/hccn.conf:ro \
            -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w4a8:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h3>2. Configure UCM</h3>

        Run **inside the container** to create the UCM configuration file for your chosen connector version:

        === "Connector v1"

            ```bash
            cat > /workspace/ucm_config_example.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UcmPipelineStore"
                ucm_connector_config:
                  store_pipeline: "Cache|Posix"
                  storage_backends: "/data/ucm/cache"
                  posix_capacity_gb: 10240
                  posix_io_engine: "psync"
                  posix_data_trans_concurrency: 32
            EOF
            ```

        === "Connector v2"

            ```bash
            cat > /workspace/ucm_config_v2.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UCMConnectorV2"
                ucm_connector_config:
                  store_pipeline: "Cache|Posix"
                  cache_buffer_capacity_gb: 128
                  storage_backends: "/data/ucm/cache"
                  posix_capacity_gb: 10240
                  posix_io_engine: "psync"
            EOF
            ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O. Connector v1 uses `posix_data_trans_concurrency: 32` to limit concurrent Posix transfer tasks; Connector v2 uses `cache_buffer_capacity_gb: 128` to configure host memory cache capacity in GiB.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        Run **inside the container**:

        === "Connector v1"

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w4a8
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=1024
            export TASK_QUEUE_ENABLE=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export OMP_NUM_THREADS=10
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
            export VLLM_RPC_TIMEOUT=3600000
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export VLLM_ENGINE_READY_TIMEOUT_S=3600

            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port 7800 \
                --served-model-name glm53 \
                --max-model-len 65536 \
                --max-num-batched-tokens 8192 \
                --max-num-seqs 64 \
                --gpu-memory-utilization 0.85 \
                --data-parallel-size 1 \
                --tensor-parallel-size 8 \
                --enable-expert-parallel \
                --seed 1024 \
                --safetensors-load-strategy prefetch \
                --trust-remote-code \
                --quantization ascend \
                --limit-mm-per-prompt '{"image":1,"video":0}' \
                --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
                --api-server-count 1 \
                --enable-prefix-caching \
                --kv-transfer-config '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                    }
                }'
            ```

        === "Connector v2"

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w4a8
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=1024
            export TASK_QUEUE_ENABLE=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export OMP_NUM_THREADS=10
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
            export VLLM_RPC_TIMEOUT=3600000
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export VLLM_ENGINE_READY_TIMEOUT_S=3600

            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port 7800 \
                --served-model-name glm53 \
                --max-model-len 65536 \
                --max-num-batched-tokens 8192 \
                --max-num-seqs 64 \
                --gpu-memory-utilization 0.85 \
                --data-parallel-size 1 \
                --tensor-parallel-size 8 \
                --enable-expert-parallel \
                --seed 1024 \
                --safetensors-load-strategy prefetch \
                --trust-remote-code \
                --quantization ascend \
                --limit-mm-per-prompt '{"image":1,"video":0}' \
                --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
                --api-server-count 1 \
                --enable-prefix-caching \
                --kv-transfer-config '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.v2.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_load_failure_policy": "fail",
                    "kv_connector_extra_config": {
                        "UCM_CONFIG_FILE": "/workspace/ucm_config_v2.yaml"
                    }
                }'
            ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Uses `ucm.integration.vllm.ucm_connector` for Connector v1 or `ucm.integration.vllm.v2.ucm_connector` for Connector v2. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml` (v1) or `/workspace/ucm_config_v2.yaml` (v2). |

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "glm53",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `glm53` in the model list, and a chat completion response containing the `choices` field.

    === "GLM-5.3-Flash-w8a8"

        Deploy [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) with UCM on vLLM-Ascend on Atlas 800 A2. Per the [official guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.3-Flash.html), this checkpoint runs on two A2 nodes with DP2 (one DP rank per node, TP8 inside each node), so the steps run on **every node**.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
        export IMAGE='<full A2 UCM image reference from Quickstart>'
        export CONTAINER_NAME=glm53flashw8a8-ucm-a2

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --ipc=host \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci_manager \
            --device /dev/devmm_svm \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi:ro \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
            -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
            -v /etc/hccn.conf:/etc/hccn.conf:ro \
            -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h3>2. Configure UCM</h3>

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 32
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 32` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.3-Flash.html).

        Run **inside the container** on **every node**:

        ```bash
        ```bash
        nic_name="<NIC_NAME>"
        local_ip="<LOCAL_IP>"
        node0_ip="<NODE0_IP>"

        export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

        export VLLM_USE_V2_MODEL_RUNNER=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=1024
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
        export HCCL_EXEC_TIMEOUT=3600
        export HCCL_CONNECT_TIMEOUT=1200
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export HCCL_IF_IP=$local_ip
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \

            --max-model-len 133120 \
            --data-parallel-size 2 \
            --data-parallel-size-local 1 \

            --data-parallel-address $node0_ip \
            --data-parallel-rpc-port 12321 \
            --tensor-parallel-size 8 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name glm \
            --safetensors-load-strategy prefetch \
            --max-num-seqs 32 \
            --max-num-batched-tokens 8192 \
            --trust-remote-code \
            --quantization ascend \
            --limit-mm-per-prompt '{"image":1,"video":0}' \
            --gpu-memory-utilization 0.85 \
            --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
            --api-server-count 1 \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'

        Node 1 additionally starts headless with `--data-parallel-start-rank 1`:

        ```bash
        nic_name="<NIC_NAME>"
        local_ip="<LOCAL_IP>"
        node0_ip="<NODE0_IP>"

        export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

        export VLLM_USE_V2_MODEL_RUNNER=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_OP_EXPANSION_MODE=AIV
        export HCCL_BUFFSIZE=1024
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
        export HCCL_EXEC_TIMEOUT=3600
        export HCCL_CONNECT_TIMEOUT=1200
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export HCCL_IF_IP=$local_ip
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --headless \
            --max-model-len 133120 \
            --data-parallel-size 2 \
            --data-parallel-size-local 1 \
            --data-parallel-start-rank 1 \
            --data-parallel-address $node0_ip \
            --data-parallel-rpc-port 12321 \
            --tensor-parallel-size 8 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name glm \
            --safetensors-load-strategy prefetch \
            --max-num-seqs 32 \
            --max-num-batched-tokens 8192 \
            --trust-remote-code \
            --quantization ascend \
            --limit-mm-per-prompt '{"image":1,"video":0}' \
            --gpu-memory-utilization 0.85 \
            --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \

            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'
        ```
        ```
        ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions     -H 'Content-Type: application/json'     -d '{
                "model": "glm",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

        ## 5. Performance test data

        - Source: Data only | Test points: 6
        - Image v0.32.0rc1: baseline v0.10.0 | deployment: 2 nodes, 16 cards | 6 test points

        **Image v0.32.0rc1**

        | Input | Output | Requests | Concurrency | TTFT baseline (ms) | TTFT-UCM (ms) | TTFT gain | TPOT baseline (ms) | TPOT-UCM (ms) | TPOT gain | Throughput baseline (TPS) | Throughput UCM (TPS) | Throughput gain |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 10 | 128 | 3,513.2 | 3,761.2 | -7.1% | 21.10 | 21.00 | +0.5% | 1,319.6 | 1,345.8 | +2.0% |
        | 32768 | 512 | 128 | 128 | 193,772.4 | 38,584.6 | +80.1% | 278.60 | 73.00 | +73.8% | 661.3 | 2,751.2 | +316.1% |
        | 65536 | 512 | 5 | 64 | 23,279.3 | 5,058.9 | +78.3% | 38.30 | 22.60 | +41.0% | 477.9 | 1,159.7 | +142.7% |
        | 65536 | 512 | 64 | 64 | 193,327.5 | 29,612.5 | +84.7% | 314.30 | 73.60 | +76.6% | 689.1 | 3,429.1 | +397.6% |
        | 131072 | 512 | 2 | 64 | 5,412.1 | 5,519.9 | -2.0% | 17.60 | 18.20 | -3.4% | 1,135.8 | 1,081.1 | -4.8% |
        | 131072 | 512 | 32 | 64 | 210,789.0 | 30,608.5 | +85.5% | 319.50 | 68.30 | +78.6% | 655.6 | 3,536.2 | +439.4% |

    === "GLM-5.3-w8a8c8"

        Deploy [GLM-5.3-w8a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8) with UCM on vLLM-Ascend on Atlas 800 A2. Per the [official guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html), this checkpoint runs on four A2 nodes with DP4 (one DP rank per node, TP8 inside each node), so the steps run on **every node**.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.3-w8a8c8
        export IMAGE='<full A2 UCM image reference from Quickstart>'
        export CONTAINER_NAME=glm53w8a8c8-ucm-a2

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --ipc=host \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci_manager \
            --device /dev/devmm_svm \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi:ro \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
            -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
            -v /etc/hccn.conf:/etc/hccn.conf:ro \
            -v "$MODEL_PATH:/data/weights/GLM-5.3-w8a8c8:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h3>2. Configure UCM</h3>

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 32
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 32` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html).

        Run **inside the container** on **every node**:

        ```bash
        ```bash
        nic_name="<NIC_NAME>"
        local_ip="<LOCAL_IP>"
        node0_ip="<NODE0_IP>"

        export MODEL_PATH=/data/weights/GLM-5.3-w8a8c8

        export HCCL_OP_EXPANSION_MODE="AIV"
        export HCCL_IF_IP=$local_ip
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export VLLM_RPC_TIMEOUT=360000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=3600
        export HCCL_CONNECT_TIMEOUT=120
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export ACL_OP_INIT_MODE=1
        export CPU_AFFINITY_CONF=1
        export VLLM_ENGINE_READY_TIMEOUT_S=1200
        export VLLM_USE_V2_MODEL_RUNNER=1
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \

            --max-model-len 135000 \
            --data-parallel-size 4 \
            --data-parallel-size-local 1 \

            --data-parallel-address "${node0_ip}" \
            --data-parallel-rpc-port 12980 \
            --tensor-parallel-size 8 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name glm \
            --reasoning-parser glm47 \
            --safetensors-load-strategy prefetch \
            --max-num-seqs 128 \
            --max-num-batched-tokens 8192 \
            --trust-remote-code \
            --quantization ascend \
            --gpu-memory-utilization 0.92 \
            --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}' \
            --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --additional-config '{
                "scheduler_config": {"enable_balance_scheduling": true},
                "ascend_compilation_config": {"fuse_muls_add": true},
                "multistream_overlap_shared_expert": true,
                "enable_flashcomm1": true
            }' \
            --enable-prefix-caching \
            --async-scheduling \
            --api-server-count 1 \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'

        Nodes 1-3 additionally start headless with `--data-parallel-start-rank` set to 1, 2 and 3:

        ```bash
        nic_name="<NIC_NAME>"
        local_ip="<LOCAL_IP>"
        node0_ip="<NODE0_IP>"
        # node1: dp_start_rank=1, node2: dp_start_rank=2, node3: dp_start_rank=3
        dp_start_rank=1

        export MODEL_PATH=/data/weights/GLM-5.3-w8a8c8

        export HCCL_OP_EXPANSION_MODE="AIV"
        export HCCL_IF_IP=$local_ip
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export VLLM_RPC_TIMEOUT=360000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=3600
        export HCCL_CONNECT_TIMEOUT=120
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export ACL_OP_INIT_MODE=1
        export CPU_AFFINITY_CONF=1
        export VLLM_ENGINE_READY_TIMEOUT_S=1200
        export VLLM_USE_V2_MODEL_RUNNER=1
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --headless \
            --max-model-len 135000 \
            --data-parallel-size 4 \
            --data-parallel-size-local 1 \
            --data-parallel-start-rank ${dp_start_rank} \
            --data-parallel-address "${node0_ip}" \
            --data-parallel-rpc-port 12980 \
            --tensor-parallel-size 8 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name glm \
            --reasoning-parser glm47 \
            --safetensors-load-strategy prefetch \
            --max-num-seqs 128 \
            --max-num-batched-tokens 8192 \
            --trust-remote-code \
            --quantization ascend \
            --gpu-memory-utilization 0.92 \
            --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}' \
            --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
            --kv-cache-dtype int8 \
            --attention_config.indexer_kv_dtype int8 \
            --additional-config '{
                "scheduler_config": {"enable_balance_scheduling": true},
                "ascend_compilation_config": {"fuse_muls_add": true},
                "multistream_overlap_shared_expert": true,
                "enable_flashcomm1": true
            }' \
            --enable-prefix-caching \
            --async-scheduling \

            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'
        ```
        ```
        ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions     -H 'Content-Type: application/json'     -d '{
                "model": "glm",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

        <h3>5. Performance test data</h3>

        - Source: Data only | Test points: 6
        - Image v0.32.0rc1: baseline v0.10.0 | deployment: 4 nodes, 32 cards | 6 test points

        **Image v0.32.0rc1**

        | Input | Output | Requests | Concurrency | TTFT baseline (ms) | TTFT-UCM (ms) | TTFT gain | TPOT baseline (ms) | TPOT-UCM (ms) | TPOT gain | Throughput baseline (TPS) | Throughput UCM (TPS) | Throughput gain |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 10 | 128 | 34,107.2 | 17,140.2 | +49.7% | 53.00 | 26.80 | +49.4% | 167.0 | 333.8 | +99.9% |
        | 32768 | 512 | 128 | 128 | 326,258.4 | 102,361.3 | +68.6% | 404.20 | 203.60 | +49.6% | 184.3 | 418.9 | +127.2% |
        | 65536 | 512 | 5 | 64 | 45,922.7 | 9,559.7 | +79.2% | 58.90 | 24.60 | +58.2% | 134.8 | 457.3 | +239.4% |
        | 65536 | 512 | 64 | 64 | 371,662.4 | 98,923.1 | +73.4% | 435.80 | 176.30 | +59.5% | 162.4 | 429.5 | +164.4% |
        | 131072 | 512 | 2 | 64 | 75,301.9 | 12,486.8 | +83.4% | 20.30 | 23.80 | -17.2% | 95.5 | 328.2 | +243.6% |
        | 131072 | 512 | 32 | 64 | 395,092.4 | 234,505.0 | +40.6% | 349.90 | 350.70 | -0.2% | 159.2 | 209.0 | +31.3% |

=== "A3"

    === "GLM-5.3-Flash-w8a8"

        Deploy [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800I A3.

        <h3>1. Start the Docker container</h2>

        Set `MODEL_PATH` to the local model directory and copy an A3-compatible **UCM image** reference from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
        export IMAGE='<full A3 UCM image reference from Quickstart>'
        export CONTAINER_NAME=glm53flash-ucm-a3

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --ipc=host \
            --device /dev/davinci0 \
            --device /dev/davinci1 \
            --device /dev/davinci2 \
            --device /dev/davinci3 \
            --device /dev/davinci4 \
            --device /dev/davinci5 \
            --device /dev/davinci6 \
            --device /dev/davinci7 \
            --device /dev/davinci8 \
            --device /dev/davinci9 \
            --device /dev/davinci10 \
            --device /dev/davinci11 \
            --device /dev/davinci12 \
            --device /dev/davinci13 \
            --device /dev/davinci14 \
            --device /dev/davinci15 \
            --device /dev/davinci_manager \
            --device /dev/devmm_svm \
            --device /dev/hisi_hdc \
            -v /usr/local/dcmi:/usr/local/dcmi:ro \
            -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool:ro \
            -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
            -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
            -v /etc/hccn.conf:/etc/hccn.conf:ro \
            -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h3>2. Configure UCM</h2>

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 32
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 32` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h2>

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.3-Flash.html).

        Run **inside the container**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        export VLLM_USE_V2_MODEL_RUNNER=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_OP_EXPANSION_MODE="AIV"
        export HCCL_BUFFSIZE=1024

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --data-parallel-size 1 \
            --tensor-parallel-size 16 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name glm \
            --safetensors-load-strategy prefetch \
            --max-num-seqs 32 \
            --max-model-len 1048576 \
            --max-num-batched-tokens 8192 \
            --trust-remote-code \
            --quantization ascend \
            --kv-cache-dtype int8 \
            --mamba-ssm-cache-dtype bfloat16 \
            --limit-mm-per-prompt '{"image":1,"video":0}' \
            --gpu-memory-utilization 0.92 \
            --speculative-config '{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":false}' \
            --compilation-config '{"mode":"NONE","cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"multistream_overlap_shared_expert":true}' \
            --api-server-count 1 \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'
        ```

        `--compilation-config` adds `"mode": "NONE"`. This is the setting recommended for Layerwise loading with GLM-5.3-Flash in the [UCM v0.10.0 release notes](https://github.com/ModelEngine-Group/unified-cache-management/releases/tag/v0.10.0); without it, UCM falls back to non-Layerwise loading.

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        <h3>4. Call the API</h2>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "glm",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

=== "A5"

    === "GLM-5.3-Flash-w8a8-mxfp8"

        Deploy [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

        <h3>1. Start the Docker container</h2>

        Set `MODEL_PATH` to the local model directory. The [Quickstart](../../../quick_start/index.md#vllm-ascend) selector does not list A5, so `IMAGE` is set to the A5 **UCM image** published with UCM v0.11.0rc1. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
        export IMAGE=docker.io/unifiedcachemanager/vllm-ascend:v0.30.0-a5-ucm-0.11.0rc1
        export CONTAINER_NAME=glm53flash-ucm-a5

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --shm-size=1g \
            -e ASCEND_VISIBLE_DEVICES=0-7 \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
            -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
            -v /etc/hixlep/:/etc/hixlep/ \
            -v /usr/local/sbin:/usr/local/sbin \
            -v /lib/route.conf:/lib/route.conf \
            -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8-mxfp8:ro" \
            -v /data/ucm:/data/ucm \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        This command requires [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime) on the host. It reads `ASCEND_VISIBLE_DEVICES`, mounts the driver and binds the selected devices to the container, so no `/dev/davinci*` device is mapped manually.

        <h3>2. Configure UCM</h2>

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 32
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 32` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        This is a 1P1D PD-disaggregated deployment on two 950DT nodes: the Prefill node runs one PCP8/TP1 engine and the Decode node runs eight DP8/TP1 engines (API ports 8000-8007).

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.3-Flash.html).

        **Node P (Prefill)** - run inside the container on the Prefill node:

        ```bash
        nic_name="<NIC_NAME>"
        local_ip="<PREFILL_NODE_IP>"
        MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_IF_IP=$local_ip
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_BUFFSIZE=3072
        export HCCL_OP_EXPANSION_MODE="AIV"
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "$MODEL_PATH" \
          --host 0.0.0.0 \
          --port 8000 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 8 \
          --enable-expert-parallel \
          --seed 1024 \
          --served-model-name glm \
          --safetensors-load-strategy prefetch \
          --kv-cache-dtype fp8 \
          --attention-config.indexer_kv_dtype fp8 \
          --max-num-seqs 32 \
          --max-model-len 1048576 \
          --max-num-batched-tokens 32768 \
          --trust-remote-code \
          --quantization ascend \
          --tool-call-parser glm47 \
          --enable-auto-tool-choice \
          --reasoning-parser glm47 \
          --enable-prefix-caching \
          --limit-mm-per-prompt '{"image": 7, "video": 0}' \
          --gpu-memory-utilization 0.95 \
          --enforce-eager \
          --use-replayssm \
          --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
          --additional-config '{"enable_cpu_binding": true, "enable_fused_mc2": 2}' \
          --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "engine_id": "0",
              "kv_connector_extra_config": {
                  "connectors": [
                      {
                          "kv_connector": "MooncakeConnectorV2",
                          "kv_role": "kv_producer",
                          "engine_id": "0",
                          "kv_port": "30100",
                          "kv_connector_extra_config": {
                              "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
                              "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1}
                          }
                      },
                      {
                          "kv_connector": "UCMConnector",
                          "kv_role": "kv_both",
                          "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                          "kv_connector_extra_config": {
                              "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                          }
                      }
                  ]
              }
          }'
        ```

        **Node D (Decode)** - run inside the container on the Decode node:

        ```bash
        set -e
        nic_name="<NIC_NAME>"
        local_ip="<DECODE_NODE_IP>"
        MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_IF_IP=$local_ip
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_BUFFSIZE=2048
        export HCCL_OP_EXPANSION_MODE="AIV"

        for local_rank in 0 1 2 3 4 5 6 7; do
          export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
          vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port "$((8000 + local_rank))" \
            --data-parallel-size 8 \
            --data-parallel-rank "$local_rank" \
            --data-parallel-address "$local_ip" \
            --data-parallel-rpc-port 12325 \
            --tensor-parallel-size 1 \
            --prefill-context-parallel-size 1 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name glm \
            --safetensors-load-strategy prefetch \
            --kv-cache-dtype fp8 \
            --attention-config.indexer_kv_dtype fp8 \
            --max-num-seqs 60 \
            --max-model-len 1048576 \
            --max-num-batched-tokens 360 \
            --trust-remote-code \
            --quantization ascend \
            --tool-call-parser glm47 \
            --enable-auto-tool-choice \
            --reasoning-parser glm47 \
            --enable-prefix-caching \
            --limit-mm-per-prompt '{"image": 7, "video": 0}' \
            --gpu-memory-utilization 0.95 \
            --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
            --use-replayssm \
            --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
            --additional-config '{"enable_fused_mc2": 0, "multistream_overlap_shared_expert": true, "scheduler_config": {"recompute_scheduler_enable": true}, "ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false, "enable_super_kernel": false}}' \
            --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "engine_id": "1",
                "kv_port": "30800",
                "kv_connector_extra_config": {
                    "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
                    "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1}
                }
            }' &
          sleep 3
        done
        wait
        ```

        **PD proxy** - once all endpoints are healthy, start the proxy:

        ```bash
        P0_IP="<PREFILL_NODE_IP>"
        D0_IP="<DECODE_NODE_IP>"

        python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
            --host 0.0.0.0 --port 8000 \
            --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
            --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
            --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
        ```

        The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`. Requests go through the proxy at `<PROXY_IP>:8000`.


        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        <h3>4. Call the API</h3>

        Once Prefill, Decode, and the proxy are ready, open a **second host terminal**:

        ```bash
        export SERVICE_URL="http://<PROXY_IP>:8000"

        curl --fail "$SERVICE_URL/v1/models"

        curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "glm",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

        <h3>5. Performance test data</h3>

        - Source: Both | Test points: 6
        - Image v0.30.0: baseline v0.10.0 | deployment: 2-node 1P1D | 6 test points

        **Image v0.30.0**

        | Input | Output | Requests | Concurrency | TTFT baseline (ms) | TTFT-UCM (ms) | TTFT gain | TPOT baseline (ms) | TPOT-UCM (ms) | TPOT gain | Throughput baseline (TPS) | Throughput UCM (TPS) | Throughput gain |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 10 | 200 | 2,021.8 | 2,253.1 | -11.4% | 73.10 | 82.80 | -13.3% | 446.8 | 404.3 | -9.5% |
        | 32768 | 512 | 200 | 200 | 234,498.2 | 68,802.4 | +70.7% | 307.20 | 122.70 | +60.1% | 746.5 | 1,710.1 | +129.1% |
        | 65536 | 512 | 15 | 128 | 5,883.1 | 6,083.5 | -3.4% | 106.90 | 114.60 | -7.2% | 850.3 | 838.5 | -1.4% |
        | 65536 | 512 | 100 | 128 | 243,516.5 | 70,372.6 | +71.1% | 352.60 | 134.10 | +62.0% | 711.7 | 1,845.6 | +159.3% |
        | 131072 | 512 | 5 | 64 | 4,239.2 | 4,486.2 | -5.8% | 83.00 | 77.30 | +6.9% | 803.8 | 794.1 | -1.2% |
        | 131072 | 512 | 64 | 64 | 300,092.8 | 92,200.7 | +69.3% | 338.50 | 140.90 | +58.4% | 784.0 | 1,970.9 | +151.4% |

    === "GLM-5.3-W8A8C8-mxfp8"

        Deploy [GLM-5.3-W8A8C8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-W8A8C8-mxfp8) with UCM on vLLM-Ascend on Ascend 950DT. Per the [official guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html), this checkpoint runs on two 950DT nodes in a PP2/TP8 topology, so the steps run on **every node**.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory. `IMAGE` is the A5 **UCM image** published with UCM v0.11.0rc1. Run on **every node**:

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.3-W8A8C8-mxfp8
        export IMAGE=docker.io/unifiedcachemanager/vllm-ascend:v0.30.0-a5-ucm-0.11.0rc1
        export CONTAINER_NAME=glm53w8a8c8mxfp8-ucm-a5

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --shm-size=512g \
            -e ASCEND_VISIBLE_DEVICES=0-7 \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
            -v /usr/local/sbin:/usr/local/sbin \
            -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
            -v "$MODEL_PATH:/data/weights/GLM-5.3-W8A8C8-mxfp8:ro" \
            -v /data/ucm:/data/ucm \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        This command requires [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime) on the host. It reads `ASCEND_VISIBLE_DEVICES`, mounts the driver and binds the selected devices to the container, so no `/dev/davinci*` device is mapped manually.

        <h3>2. Configure UCM</h3>

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 32
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 32` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html).

        Run **inside the container** on **every node**:

        ```bash
        ```bash
        nic_name="<NIC_NAME>"
        local_ip="<LOCAL_IP>"
        P0_IP="<NODE0_IP>"

        export MODEL_PATH=/data/weights/GLM-5.3-W8A8C8-mxfp8

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        unset HCCL_INTRA_ROCE_ENABLE
        export HCCL_IF_IP=$local_ip
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export HCCL_ALGO=level0:fullmesh
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=3600
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=1200
        export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
        export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export TASK_QUEUE_ENABLE=1
        export VLLM_PP_LAYER_PARTITION="42,36"
        export VLLM_USE_FASTOKENS=1
        export VLLM_DISABLE_COMPILE_CACHE=1
        export VLLM_USE_V2_MODEL_RUNNER=1
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \

            --tensor-parallel-size 8 \
            --enable-expert-parallel \
            --pipeline-parallel-size 2 \
            --distributed-executor-backend mp \
            --master-addr "$P0_IP" \
            --master-port 7060 \
            --nnodes 2 \
            --node-rank 0 \
            --max-model-len 135000 \
            --max-num-batched-tokens 16384 \
            --served-model-name glm \
            --gpu-memory-utilization 0.9 \
            --max-num-seqs 500 \
            --trust-remote-code \
            --enforce-eager \
            --quantization ascend \
            --enable-auto-tool-choice \
            --tool-call-parser glm47 \
            --reasoning-parser glm47 \
            --async-scheduling \
            --enable-prefix-caching \
            --speculative-config '{"num_speculative_tokens": 5,"method": "deepseek_mtp", "enforce_eager":true}' \
            --kv-cache-dtype fp8 \
            --attention_config.indexer_kv_dtype fp8 \
            --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true, "enable_fused_mc2": 1}' \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'

        Node 1 additionally starts headless with `--node-rank 1`:

        ```bash
        nic_name="<NIC_NAME>"
        local_ip="<LOCAL_IP>"
        P0_IP="<NODE0_IP>"

        export MODEL_PATH=/data/weights/GLM-5.3-W8A8C8-mxfp8

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        unset HCCL_INTRA_ROCE_ENABLE
        export HCCL_IF_IP=$local_ip
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export HCCL_ALGO=level0:fullmesh
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=3600
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=1200
        export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
        export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export TASK_QUEUE_ENABLE=1
        export VLLM_PP_LAYER_PARTITION="42,36"
        export VLLM_USE_FASTOKENS=1
        export VLLM_DISABLE_COMPILE_CACHE=1
        export VLLM_USE_V2_MODEL_RUNNER=1
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --headless \
            --tensor-parallel-size 8 \
            --enable-expert-parallel \
            --pipeline-parallel-size 2 \
            --distributed-executor-backend mp \
            --master-addr "$P0_IP" \
            --master-port 7060 \
            --nnodes 2 \
            --node-rank 1 \
            --max-model-len 135000 \
            --max-num-batched-tokens 16384 \
            --served-model-name glm \
            --gpu-memory-utilization 0.9 \
            --max-num-seqs 500 \
            --trust-remote-code \
            --enforce-eager \
            --quantization ascend \
            --enable-auto-tool-choice \
            --tool-call-parser glm47 \
            --reasoning-parser glm47 \
            --async-scheduling \
            --enable-prefix-caching \
            --speculative-config '{"num_speculative_tokens": 5,"method": "deepseek_mtp", "enforce_eager":true}' \
            --kv-cache-dtype fp8 \
            --attention_config.indexer_kv_dtype fp8 \
            --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true, "enable_fused_mc2": 1}' \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'
        ```
        ```
        ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions     -H 'Content-Type: application/json'     -d '{
                "model": "glm",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

        <h3>5. Performance test data</h3>

        - Source: Data only | Test points: 6
        - Image v0.32.0rc1: baseline v0.10.0 | deployment: 2 nodes, 16 cards | 6 test points

        **Image v0.32.0rc1**

        | Input | Output | Requests | Concurrency | TTFT baseline (ms) | TTFT-UCM (ms) | TTFT gain | TPOT baseline (ms) | TPOT-UCM (ms) | TPOT gain | Throughput baseline (TPS) | Throughput UCM (TPS) | Throughput gain |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 10 | 200 | 2,917.2 | 3,165.5 | -8.5% | 46.90 | 47.70 | -1.7% | 772.2 | 753.9 | -2.4% |
        | 32768 | 512 | 200 | 200 | 473,238.7 | 165,086.1 | +65.1% | 169.60 | 62.50 | +63.1% | 429.4 | 1,171.4 | +172.8% |
        | 65536 | 512 | 15 | 128 | 7,479.2 | 7,633.8 | -2.1% | 56.10 | 57.00 | -1.6% | 1,706.3 | 1,676.5 | -1.7% |
        | 65536 | 512 | 100 | 128 | 436,567.9 | 111,362.1 | +74.5% | 240.10 | 63.40 | +73.6% | 457.9 | 1,596.2 | +248.6% |
        | 131072 | 512 | 5 | 64 | 6,081.1 | 6,176.2 | -1.6% | 48.10 | 48.60 | -1.0% | 1,337.1 | 1,322.7 | -1.1% |
        | 131072 | 512 | 50 | 64 | 448,964.4 | 107,564.8 | +76.0% | 229.40 | 59.40 | +74.1% | 448.6 | 1,658.8 | +269.8% |

=== "H100"

    === "GLM-5.3-Flash"

        <span id="h100-glm-5-3-flash"></span>

        Deploy `GLM-5.3-Flash` with UCM on vLLM 0.35.0 using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/mnt/model/GLM-5.3-Flash
        export IMAGE='<full CUDA UCM image reference from Quickstart>'
        export CONTAINER_NAME=h100-ucm

        mkdir -p /data/ucm/GLM-5.3-Flash/cache /data/ucm/GLM-5.3-Flash/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --ulimit nofile=1048576:1048576 \
            --name "$CONTAINER_NAME" \
            --gpus '"device=0,1,2,3,4,5,6,7"' \
            --ipc=host \
            --network=host \
            -v "$MODEL_PATH:/mnt/model/GLM-5.3-Flash:ro" \
            -v /data/ucm:/data/ucm \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h3>2. Configure UCM</h3>

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        mkdir -p /data/ucm/GLM-5.3-Flash/cache /data/ucm/GLM-5.3-Flash/log

        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/GLM-5.3-Flash/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 128
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/GLM-5.3-Flash/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 128` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        Run **inside the container**:

        ```bash
        export PLATFORM=cuda
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/GLM-5.3-Flash/log
        export UC_LOGGER_LEVEL=info
        export VLLM_ENGINE_READY_TIMEOUT_S=3600
        export VLLM_SERVER_DEV_MODE=1

        KVT='{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.ucm_connector","kv_role":"kv_both","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"}}'

        vllm serve /mnt/model/GLM-5.3-Flash \
          --host 0.0.0.0 --port 9000 \
          --served-model-name zai-org/GLM-5.3-Flash \
          --tensor-parallel-size 8 \
          --tool-call-parser glm47 \
          --enable-auto-tool-choice \
          --reasoning-parser glm47 \
          --no-enable-flashinfer-autotune \
          --limit-mm-per-prompt '{"image": 0, "video": 0}' \
          --language-model-only \
          --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
          --kv-transfer-config "$KVT"
        ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:9000/health
        curl --fail http://127.0.0.1:9000/v1/models

        curl --fail-with-body http://127.0.0.1:9000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "zai-org/GLM-5.3-Flash",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `zai-org/GLM-5.3-Flash` in the model list, and a chat completion response containing the `choices` field.

    === "GLM-5.3-W4A8"

        <span id="h100-glm-5-3-w4a8"></span>

        Deploy `GLM-5.3-W4A8` with UCM on vLLM 0.35.0 using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/mnt/model/GLM-5.3-W4A8
        export IMAGE='<full CUDA UCM image reference from Quickstart>'
        export CONTAINER_NAME=h100-ucm

        mkdir -p /data/ucm/GLM-5.3-W4A8/cache /data/ucm/GLM-5.3-W4A8/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --ulimit nofile=1048576:1048576 \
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

        <h3>2. Configure UCM</h3>

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        mkdir -p /data/ucm/GLM-5.3-W4A8/cache /data/ucm/GLM-5.3-W4A8/log

        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/GLM-5.3-W4A8/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 128
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/GLM-5.3-W4A8/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 128` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        Run **inside the container**:

        ```bash
        export PLATFORM=cuda
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/GLM-5.3-W4A8/log
        export UC_LOGGER_LEVEL=info
        export VLLM_DEEP_GEMM_WARMUP=skip
        export VLLM_ENGINE_READY_TIMEOUT_S=3600
        export VLLM_SERVER_DEV_MODE=1

        SPEC='{"method":"mtp","num_speculative_tokens":5}'
        KVT='{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.ucm_connector","kv_role":"kv_both","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"}}'

        vllm serve /mnt/model/GLM-5.3-W4A8 \
          --host 0.0.0.0 --port 9000 \
          --served-model-name zai-org/GLM-5.3 \
          --tensor-parallel-size 8 \
          --enable-expert-parallel \
          --trust-remote-code \
          --max-model-len 262144 \
          --max-num-seqs 4 \
          --gpu-memory-utilization 0.92 \
          --kv-cache-dtype fp8_ds_mla \
          --tool-call-parser glm47 \
          --enable-auto-tool-choice \
          --reasoning-parser glm47 \
          --no-enable-flashinfer-autotune \
          --speculative-config "$SPEC" \
          --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
          --kv-transfer-config "$KVT"
        ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:9000/health
        curl --fail http://127.0.0.1:9000/v1/models

        curl --fail-with-body http://127.0.0.1:9000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "zai-org/GLM-5.3",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_completion_tokens": 1024,
                "temperature": 0
            }'
        ```

        Expect HTTP 200, `zai-org/GLM-5.3` in the model list, and a chat completion response containing the `choices` field.
