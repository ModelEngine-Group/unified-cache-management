# DeepSeek Model Family

=== "A2"

    === "DeepSeek-V4-Flash-w8a8-mtp"

        Deploy [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800 A2.

        ## 1. Start the Docker container

        Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting DeepSeek V4 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8-mtp
        export IMAGE='<full A2 UCM image reference from Quickstart>'
        export CONTAINER_NAME=deepseekv4-ucm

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
            -v "$MODEL_PATH:/data/weights/DeepSeek-V4-Flash-w8a8-mtp:ro" \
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

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html).

        Run **inside the container**:

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8-mtp

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

        export HCCL_BUFFSIZE=1024
        export TASK_QUEUE_ENABLE=1
        export HCCL_OP_EXPANSION_MODE=AIV

        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --max-model-len 133120 \
            --max-num-batched-tokens 8192 \
            --served-model-name dsv4 \
            --gpu-memory-utilization 0.9 \
            --max-num-seqs 32 \
            --data-parallel-size 1 \
            --tensor-parallel-size 8 \
            --enable-expert-parallel \
            --tokenizer-mode deepseek_v4 \
            --tool-call-parser deepseek_v4 \
            --enable-auto-tool-choice \
            --reasoning-parser deepseek_v4 \
            --no-enable-prefix-caching \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --quantization ascend \
            --block-size 128 \
            --speculative-config '{"num_speculative_tokens":1,"method":"mtp","enforce_eager":true}' \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},"enable_cpu_binding":true,"enable_dsa_cp":true,"enable_flashcomm1":true,"multistream_overlap_shared_expert":true}' \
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
                "model": "dsv4",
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

        Expect HTTP 200, `dsv4` in the model list, and a chat completion response containing the `choices` field.

    === "DeepSeek-V4-Flash-0731-w8a8 (Single Node)"

        <span id="a2-deepseek-v4-flash-0731"></span>

        Deploy [DeepSeek-V4-Flash-0731-w8a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8) with UCM on vLLM-Ascend 0.34.0rc1 using a prebuilt Docker image on a single Atlas 800 A2 node (8 cards, TP8). Both Connector v1 and Connector v2 configurations are provided.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731-w8a8
        export IMAGE='<full A2 UCM image reference from Quickstart>'
        export CONTAINER_NAME=dsv40731w8a8-ucm-a2-single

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
            -v "$MODEL_PATH:/data/weights/DeepSeek-V4-Flash-0731-w8a8:ro" \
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
            chunk_size: 512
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
        - `posix_io_engine: "psync"` selects synchronous I/O. Connector v2 additionally sets `chunk_size: 512` for logical chunk granularity and `cache_buffer_capacity_gb: 128` for host memory cache capacity in GiB.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        Run **inside the container**:

        === "Connector v1"

            ```bash
            export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731-w8a8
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
                --served-model-name dsv4 \
                --max-model-len 131072 \
                --max-num-batched-tokens 8192 \
                --gpu-memory-utilization 0.9 \
                --max-num-seqs 128 \
                --data-parallel-size 1 \
                --tensor-parallel-size 8 \
                --enable-expert-parallel \
                --tokenizer-mode deepseek_v4 \
                --tool-call-parser deepseek_v4 \
                --enable-auto-tool-choice \
                --reasoning-parser deepseek_v4 \
                --no-disable-hybrid-kv-cache-manager \
                --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
                --quantization ascend \
                --block-size 128 \
                --attention_config.indexer_kv_dtype int8 \
                --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enforce_eager":true}' \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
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
            export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731-w8a8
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
                --served-model-name dsv4 \
                --max-model-len 131072 \
                --max-num-batched-tokens 8192 \
                --gpu-memory-utilization 0.9 \
                --max-num-seqs 128 \
                --data-parallel-size 1 \
                --tensor-parallel-size 8 \
                --enable-expert-parallel \
                --tokenizer-mode deepseek_v4 \
                --tool-call-parser deepseek_v4 \
                --enable-auto-tool-choice \
                --reasoning-parser deepseek_v4 \
                --no-disable-hybrid-kv-cache-manager \
                --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
                --quantization ascend \
                --block-size 128 \
                --attention_config.indexer_kv_dtype int8 \
                --speculative-config '{"method":"dspark","num_speculative_tokens":7,"enforce_eager":true}' \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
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
                "model": "dsv4",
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

        Expect HTTP 200, `dsv4` in the model list, and a chat completion response containing the `choices` field.

    === "DeepSeek-V4-Flash-0731-w8a8 (2P2D)"

        Deploy [DeepSeek-V4-Flash-0731-w8a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800 A2. The service runs as a 2P2D PD-disaggregated cluster on four A2 nodes (2 Prefill + 2 Decode).

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node**:

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731-w8a8
        export IMAGE='<full A2 UCM image reference from Quickstart>'
        export CONTAINER_NAME=dsv40731w8a8-ucm-a2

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
            -v "$MODEL_PATH:/data/weights/DeepSeek-V4-Flash-0731-w8a8:ro" \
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

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html).

        This is a 2P2D PD-disaggregated deployment on four A2 nodes: Prefill runs ExternalDP2 x PCP8 x TP1 (one engine per node) and Decode runs DP16 x TP1 (eight engines per node).

        **Node P (Prefill)** - run inside the container on each Prefill node:

        ```bash
        set -euo pipefail
        nic_name="<NETWORK_INTERFACE>"
        local_ip="<THIS_PREFILL_NODE_IP>"
        head_ip="<PREFILL_NODE_A_IP>"
        p_rank=0  # Set to 1 on Prefill node B.
        model_path=/data/weights/DeepSeek-V4-Flash-0731-w8a8

        unset https_proxy
        unset http_proxy
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["roce:device","hccs:device"]}'
        export HCCL_INTRA_ROCE_ENABLE=1
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=3600
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_BUFFSIZE=1200
        export HCCL_OP_EXPANSION_MODE="AIV"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_IF_IP="$local_ip"
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export VLLM_SERVER_DEV_MODE=1
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        kv_config='{
          "kv_connector": "MultiConnector",
          "kv_role": "kv_producer",
          "kv_connector_extra_config": {
            "connectors": [
              {
                "kv_connector": "MooncakeHybridConnector",
                "kv_role": "kv_producer",
                "kv_port": "30000",
                "kv_connector_extra_config": {
                  "prefill": {"tp_size": 1, "pcp_size": 8, "dp_size": 2},
                  "decode": {"dp_size": 16, "tp_size": 1}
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

        vllm serve "$model_path" \
          --host 0.0.0.0 \
          --port "$((7100 + p_rank))" \
          --data-parallel-size 2 \
          --data-parallel-rank "$p_rank" \
          --data-parallel-address "$head_ip" \
          --data-parallel-rpc-port 12321 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 8 \
          --served-model-name dsv4 \
          --enable-expert-parallel \
          --max-model-len 262144 \
          --max-num-batched-tokens 8192 \
          --max-num-seqs 16 \
          --block-size 32 \
          --gpu-memory-utilization 0.95 \
          --no-disable-hybrid-kv-cache-manager \
          --enable-prefix-caching \
          --enforce-eager \
          --quantization ascend \
          --tokenizer-mode deepseek_v4 \
          --attention_config.indexer_kv_dtype int8 \
          --tool-call-parser deepseek_v4 \
          --enable-auto-tool-choice \
          --reasoning-parser deepseek_v4 \
          --trust-remote-code \
          --seed 1024 \
          --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
          --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
          --additional-config '{"enable_cpu_binding":true}' \
          --kv-transfer-config "$kv_config"
        ```

        **Node D (Decode)** - run inside the container on each Decode node:

        ```bash
        set -euo pipefail
        nic_name="<NETWORK_INTERFACE>"
        local_ip="<THIS_DECODE_NODE_IP>"
        head_ip="<DECODE_NODE_A_IP>"
        model_path=/data/weights/DeepSeek-V4-Flash-0731-w8a8
        rank_offset=0  # Set to 8 on Decode node B.

        unset https_proxy
        unset http_proxy
        export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=3600
        export HCCL_CONNECT_TIMEOUT=120
        export HCCL_BUFFSIZE=1800
        export GLOO_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_IF_IP="$local_ip"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export OMP_NUM_THREADS=10
        export OMP_PROC_BIND=false
        export VLLM_SERVER_DEV_MODE=1

        for local_rank in 0 1 2 3 4 5 6 7; do
          global_rank=$((local_rank + rank_offset))
          export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
          kv_config='{
            "kv_connector": "MooncakeHybridConnector",
            "kv_role": "kv_consumer",
            "kv_port": "30100",
            "kv_connector_extra_config": {
              "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
              "decode": {"dp_size": 16, "tp_size": 1}
            }
          }'
          vllm serve "$model_path" \
            --host 0.0.0.0 \
            --port "$((7100 + local_rank))" \
            --data-parallel-size 16 \
            --data-parallel-rank "$global_rank" \
            --data-parallel-address "$head_ip" \
            --data-parallel-rpc-port 12321 \
            --tensor-parallel-size 1 \
            --enable-expert-parallel \
            --seed 1024 \
            --max-model-len 262144 \
            --max-num-batched-tokens 720 \
            --max-num-seqs 42 \
            --async-scheduling \
            --block-size 32 \
            --served-model-name dsv4 \
            --attention_config.indexer_kv_dtype int8 \
            --no-enable-prefix-caching \
            --no-disable-hybrid-kv-cache-manager \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --trust-remote-code \
            --tokenizer-mode deepseek_v4 \
            --tool-call-parser deepseek_v4 \
            --enable-auto-tool-choice \
            --reasoning-parser deepseek_v4 \
            --gpu-memory-utilization 0.95 \
            --quantization ascend \
            --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --kv-transfer-config "$kv_config" \
            --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"scheduler_config": {"recompute_scheduler_enable": true}}' &
          sleep 3
        done
        wait
        ```

        **PD proxy** - once all endpoints are healthy, start the proxy:

        ```bash
        set -euo pipefail
        ulimit -n 65536
        p_a="<PREFILL_NODE_A_IP>"
        p_b="<PREFILL_NODE_B_IP>"
        d_a="<DECODE_NODE_A_IP>"
        d_b="<DECODE_NODE_B_IP>"
        decode_hosts=()
        decode_ports=()
        for node in "$d_a" "$d_b"; do
          for port in 7100 7101 7102 7103 7104 7105 7106 7107; do
            decode_hosts+=("$node")
            decode_ports+=("$port")
          done
        done
        python3 examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
          --host 0.0.0.0 \
          --port 18590 \
          --workers 4 \
          --prefiller-hosts "$p_a" "$p_b" \
          --prefiller-ports 7100 7101 \
          --decoder-hosts "${decode_hosts[@]}" \
          --decoder-ports "${decode_ports[@]}"
        ```

        The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeHybridConnector` through `MultiConnector`, so KV offloading runs alongside the P-to-D transfer. Requests go through the proxy at `<PROXY_IP>:18590`.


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
        export SERVICE_URL="http://<PROXY_IP>:18590"

        curl --fail "$SERVICE_URL/v1/models"

        curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "dsv4",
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

        Expect HTTP 200, `dsv4` in the model list, and a chat completion response containing the `choices` field.

        ## 5. Performance test data

        - Source: Data only | Test points: 4
        - Image v0.32.0rc1: baseline v0.10.0 | deployment: 4 nodes, 32 cards (PD) | 4 test points

        **Image v0.32.0rc1**

        | Input | Output | Requests | Concurrency | TTFT baseline (ms) | TTFT-UCM (ms) | TTFT gain | TPOT baseline (ms) | TPOT-UCM (ms) | TPOT gain | Throughput baseline (TPS) | Throughput UCM (TPS) | Throughput gain |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 18 | 36 | 14,383.8 | 5,745.7 | +60.1% | 25.40 | 27.70 | -9.1% | 449.0 | 731.0 | +62.8% |
        | 32768 | 512 | 180 | 36 | 50,580.3 | 7,324.0 | +85.5% | 25.80 | 28.90 | -12.0% | 534.5 | 1,535.5 | +187.3% |
        | 131072 | 512 | 4 | 8 | 6,799.2 | 6,111.5 | +10.1% | 26.40 | 25.10 | +4.9% | 764.7 | 796.4 | +4.1% |
        | 131072 | 512 | 80 | 8 | 45,864.3 | 10,814.6 | +76.4% | 26.00 | 28.30 | -8.8% | 535.9 | 1,261.6 | +135.4% |

    === "DeepSeek-V4.1-Flash-1017-w4a8"

        <span id="a2-deepseek-v4-1-flash-1017"></span>

        Deploy [DeepSeek-V4.1-Flash-1017-w4a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8) with UCM on vLLM-Ascend on a single Atlas 800 A2 node (both Connector v1 and Connector v2 configurations are provided), matching the tested single-node deployment; serving parameters follow the [official guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html).

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017-w4a8
        export IMAGE='<full A2 UCM image reference from Quickstart>'
        export CONTAINER_NAME=dsv41w4a8-ucm-a2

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
            -v "$MODEL_PATH:/data/weights/DeepSeek-V4.1-Flash-1017-w4a8:ro" \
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
            export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017-w4a8
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            nic_name="<NIC_NAME>"
            local_ip="<LOCAL_IP>"

            export HCCL_IF_IP="$local_ip"
            export GLOO_SOCKET_IFNAME="$nic_name"
            export TP_SOCKET_IFNAME="$nic_name"
            export HCCL_SOCKET_IFNAME="$nic_name"
            export HCCL_BUFFSIZE=1024
            export HCCL_CONNECT_TIMEOUT=1200
            export HCCL_INTRA_ROCE_ENABLE=1
            export VLLM_ENGINE_READY_TIMEOUT_S=36000
            export VLLM_USE_V2_MODEL_RUNNER=1
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port 7800 \
                --data-parallel-size 1 \
                --tensor-parallel-size 8 \
                --enable-expert-parallel \
                --seed 1024 \
                --served-model-name dsv41 \
                --max-model-len 1048576 \
                --max-num-batched-tokens 8192 \
                --max-num-seqs 32 \
                --async-scheduling \
                --block-size 128 \
                --enable-prefix-caching \
                --trust-remote-code \
                --tokenizer-mode deepseek_v41 \
                --reasoning-parser deepseek_v41 \
                --tool-call-parser deepseek_v41 \
                --enable-auto-tool-choice \
                --safetensors-load-strategy lazy \
                --gpu-memory-utilization 0.9 \
                --quantization ascend \
                --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
                --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
                --additional-config '{
                    "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},
                    "enable_cpu_binding":true,
                    "enable_flashcomm1":true,
                    "enable_shared_expert_dp":true
                }' \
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
            export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017-w4a8
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            export VLLM_USE_V2_MODEL_RUNNER=1
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=1024
            export HCCL_CONNECT_TIMEOUT=1200
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_OP_EXPANSION_MODE=AIV
            export TASK_QUEUE_ENABLE=1
            export OMP_NUM_THREADS=10
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
            export VLLM_ENGINE_READY_TIMEOUT_S=36000
            export VLLM_RPC_TIMEOUT=3600000
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000

            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port 7800 \
                --data-parallel-size 1 \
                --tensor-parallel-size 8 \
                --enable-expert-parallel \
                --seed 1024 \
                --served-model-name dsv41 \
                --max-model-len 131072 \
                --max-num-batched-tokens 8192 \
                --max-num-seqs 128 \
                --async-scheduling \
                --block-size 128 \
                --enable-prefix-caching \
                --trust-remote-code \
                --tokenizer-mode deepseek_v41 \
                --reasoning-parser deepseek_v41 \
                --tool-call-parser deepseek_v41 \
                --enable-auto-tool-choice \
                --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
                --gpu-memory-utilization 0.9 \
                --quantization ascend \
                --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
                --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
                --additional-config '{
                    "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},
                    "enable_cpu_binding":true,
                    "enable_flashcomm1":true,
                    "enable_shared_expert_dp":true
                }' \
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

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions     -H 'Content-Type: application/json'     -d '{
                "model": "dsv41",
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

        Expect HTTP 200, `dsv41` in the model list, and a chat completion response containing the `choices` field.

        <h3>5. Performance test data</h3>

        - Source: Data only | Test points: 6
        - Image v0.32.0rc1: baseline v0.10.0 | deployment: single node, 8 cards | 6 test points

        **Image v0.32.0rc1**

        | Input | Output | Requests | Concurrency | TTFT baseline (ms) | TTFT-UCM (ms) | TTFT gain | TPOT baseline (ms) | TPOT-UCM (ms) | TPOT gain | Throughput baseline (TPS) | Throughput UCM (TPS) | Throughput gain |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 22 | 45 | 7,556.7 | 7,950.7 | -5.2% | 60.10 | 64.00 | -6.5% | 1,943.0 | 1,879.8 | -3.3% |
        | 32768 | 512 | 220 | 45 | 98,923.8 | 4,306.5 | +95.6% | 280.50 | 92.40 | +67.1% | 747.0 | 3,403.6 | +355.6% |
        | 131072 | 512 | 5 | 11 | 7,989.8 | 8,382.9 | -4.9% | 55.80 | 64.40 | -15.4% | 1,771.4 | 1,681.1 | -5.1% |
        | 131072 | 512 | 50 | 11 | 93,388.4 | 7,672.7 | +91.8% | 265.30 | 79.50 | +70.0% | 778.1 | 3,472.5 | +346.3% |
        | 256000 | 512 | 2 | 5 | 8,599.6 | 9,291.4 | -8.0% | 38.90 | 43.20 | -11.1% | 2,128.3 | 2,022.3 | -5.0% |
        | 256000 | 512 | 20 | 5 | 82,323.0 | 10,600.6 | +87.1% | 234.60 | 68.50 | +70.8% | 762.2 | 3,354.4 | +340.1% |

=== "A3"

    === "DeepSeek-V4.1-Flash-1017-w4a8"

        Deploy [DeepSeek-V4.1-Flash-1017-w4a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800I A3.

        <h3>1. Start the Docker container</h2>

        Set `MODEL_PATH` to the local model directory and copy an A3-compatible **UCM image** reference supporting DeepSeek V4.1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017-w4a8
        export IMAGE='<full A3 UCM image reference from Quickstart>'
        export CONTAINER_NAME=deepseekv41-ucm-a3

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
            -v "$MODEL_PATH:/data/weights/DeepSeek-V4.1-Flash-1017-w4a8:ro" \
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

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html).

        Run **inside the container**:

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017-w4a8
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_ENGINE_READY_TIMEOUT_S=36000
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_BUFFSIZE=1024
        export HCCL_OP_EXPANSION_MODE="AIV"

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --max-model-len 150000 \
            --max-num-batched-tokens 8192 \
            --served-model-name dsv41 \
            --gpu-memory-utilization 0.9 \
            --max-num-seqs 32 \
            --data-parallel-size 4 \
            --tensor-parallel-size 4 \
            --enable-expert-parallel \
            --tokenizer-mode deepseek_v41 \
            --reasoning-parser deepseek_v41 \
            --tool-call-parser deepseek_v41 \
            --enable-auto-tool-choice \
            --safetensors-load-strategy lazy \
            --quantization ascend \
            --block-size 128 \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
            --async-scheduling \
            --no-swa-bounded-replay \
            --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
            --additional-config '{
                "ascend_compilation_config":{
                    "enable_npugraph_ex":true,
                    "enable_static_kernel":false
                },
                "enable_cpu_binding":true,
                "enable_fused_mc2":1,
                "enable_flashcomm1":false,
                "enable_shared_expert_dp":true
            }' \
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

        <h3>4. Call the API</h2>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "dsv41",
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

        Expect HTTP 200, `dsv41` in the model list, and a chat completion response containing the `choices` field.

    === "DeepSeek-V4-Flash-w8a8-mtp"

        Deploy [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800I A3. The topology follows the official single-node A3 configuration for this model family; the MTP checkpoint uses `mtp` speculative decoding instead of the DSpark variant.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy an A3-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8-mtp
        export IMAGE='<full A3 UCM image reference from Quickstart>'
        export CONTAINER_NAME=dsv4mtp-ucm-a3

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
            -v "$MODEL_PATH:/data/weights/DeepSeek-V4-Flash-w8a8-mtp:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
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

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html).

        Run **inside the container**:

        ```bash
        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8-mtp
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_BUFFSIZE=2400
        export TASK_QUEUE_ENABLE=1
        export HCCL_OP_EXPANSION_MODE="AIV"

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --max-model-len 1048576 \
            --max-num-batched-tokens 10240 \
            --served-model-name dsv4 \
            --gpu-memory-utilization 0.9 \
            --max-num-seqs 64 \
            --data-parallel-size 4 \
            --tensor-parallel-size 1 \
            --prefill-context-parallel-size 4 \
            --enable-expert-parallel \
            --tokenizer-mode deepseek_v4 \
            --tool-call-parser deepseek_v4 \
            --enable-auto-tool-choice \
            --reasoning-parser deepseek_v4 \
            --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 128}' \
            --quantization ascend \
            --block-size 32 \
            --attention_config.indexer_kv_dtype int8 \
            --speculative-config '{"num_speculative_tokens":1,"method":"mtp","enforce_eager":true}' \
            --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
            --additional-config '{
                "ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": false},
                "enable_cpu_binding": true,
                "multistream_overlap_shared_expert": true
            }' \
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
                "model": "dsv4",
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

        Expect HTTP 200, `dsv4` in the model list, and a chat completion response containing the `choices` field.

=== "A5"

    === "DeepSeek-V4.1-Flash-1017"

        === "v0.34.0rc1"

            Deploy [DeepSeek-V4.1-Flash-1017](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

            <h3>1. Start the Docker container</h2>

            On the host, set the local weights directory and the A5 image reference for UCM with vLLM-Ascend v0.34.0rc1.

            ```bash
            export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017
            export IMAGE='<A5 UCM image with vLLM-Ascend v0.34.0rc1>'
            export CONTAINER_NAME=deepseekv41-ucm-a5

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
                -v "$MODEL_PATH:/data/weights/DeepSeek-V4.1-Flash-1017:ro" \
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

            <h3>3. Launch the service</h2>

            For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html).

            Run **inside the container**:

            ```bash
            export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            export VLLM_USE_V2_MODEL_RUNNER=1
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
            export TASK_QUEUE_ENABLE=1
            export HCCL_OP_EXPANSION_MODE=CCU_SCHED
            export HCCL_BUFFSIZE=1600
            export VLLM_USE_FASTOKENS=1

            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port 7800 \
                --served-model-name dsv41 \
                --data-parallel-size 8 \
                --tensor-parallel-size 1 \
                --data-parallel-size-local 8 \
                --data-parallel-start-rank 0 \
                --data-parallel-address 127.0.0.1 \
                --data-parallel-rpc-port 12321 \
                --enable-expert-parallel \
                --max-model-len 131072 \
                --max-num-batched-tokens 4096 \
                --max-num-seqs 64 \
                --gpu-memory-utilization 0.90 \
                --block-size 128 \
                --quantization deepseek_v4_fp8 \
                --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
                --tokenizer-mode deepseek_v41 \
                --tool-call-parser deepseek_v41 \
                --reasoning-parser deepseek_v41 \
                --enable-auto-tool-choice \
                --trust-remote-code \
                --enforce-eager \
                --no-enable-prefix-caching \
                --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
                --additional-config '{"enable_cpu_binding":true,"multistream_engram_overlap":false,"multistream_overlap_shared_expert":true,"multistream_dsv4_dsa_overlap":true}' \
                --data-parallel-multi-port-external-lb \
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

            <h3>4. Call the API</h2>

            Once the service is ready, open a **second host terminal**:

            ```bash
            curl --fail http://127.0.0.1:7800/health
            curl --fail http://127.0.0.1:7800/v1/models

            curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
                -H 'Content-Type: application/json' \
                -d '{
                    "model": "dsv41",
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

            Expect HTTP 200, `dsv41` in the model list, and a chat completion response containing the `choices` field.

        === "v0.35.0rc1"

            <span id="a5-deepseek-v4-1-flash-1017-v0350rc1"></span>

            Deploy `DeepSeek-V4.1-Flash-1017` on a single Ascend A5 host (eight 950PR or 950DT devices) using DP8 + EP. The service name is `dsv41`.

            <h3>1. Start the Docker container</h3>

            On a host with Ascend Docker Runtime, set `MODEL_PATH` to the local weights directory and `IMAGE` to an A5 image containing UCM and vLLM-Ascend v0.35.0rc1.

            ```bash
            export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017
            export IMAGE='<A5 UCM image with vLLM-Ascend v0.35.0rc1>'
            export CONTAINER_NAME=a5-deepseek-v4-1-flash-1017-v0350rc1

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
                -v "$MODEL_PATH:/share/models/DeepSeek-V4.1-Flash-1017:ro" \
                -v /data/ucm:/data/ucm \
                -e ENABLE_UCM_PATCH=1 \
                -e UCM_LOG_PATH=/data/ucm/log \
                --workdir /workspace \
                --entrypoint /bin/bash \
                "$IMAGE"
            ```

            <h3>2. Configure UCM</h3>

            Create the configuration file inside the container. Adjust `posix_capacity_gb` to fit the available disk space.

            ```bash
            cat > /workspace/ucm_config.yaml <<'EOF'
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

            <h3>3. Launch the service</h3>

            Run the following command in the same container.

            ```bash
            MODEL_PATH=/share/models/DeepSeek-V4.1-Flash-1017
            LOG_FILE="/workspace/vllm_dsv41_$(date +%Y%m%d_%H%M%S).log"

            export ENABLE_UCM_PATCH=1
            export VLLM_SERVER_DEV_MODE=1
            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_OP_EXPANSION_MODE=CCU_SCHED
            export HCCL_BUFFSIZE=1600
            export HCCL_CONNECT_TIMEOUT=1200
            export HCCL_EXEC_TIMEOUT=2040
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port 8000 \
                --served-model-name dsv41 \
                --data-parallel-size 8 \
                --tensor-parallel-size 1 \
                --enable-expert-parallel \
                --max-model-len 1048576 \
                --max-num-batched-tokens 4096 \
                --max-num-seqs 64 \
                --gpu-memory-utilization 0.90 \
                --block-size 128 \
                --quantization deepseek_v4_fp8 \
                --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
                --tokenizer-mode deepseek_v41 \
                --tool-call-parser deepseek_v41 \
                --reasoning-parser deepseek_v41 \
                --enable-auto-tool-choice \
                --trust-remote-code \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
                --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}' \
                --additional-config '{
                    "enable_cpu_binding": true,
                    "multistream_engram_overlap": true,
                    "multistream_overlap_shared_expert": true,
                    "multistream_dsv4_dsa_overlap": true,
                    "combine_quant_mode": 4
                }' \
                --kv-transfer-config \
                '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                            "UCM_CONFIG_FILE":"/workspace/ucm_config.yaml"
                    }
                }' \
                2>&1 | tee "$LOG_FILE"
            ```

            <h3>4. Call the API</h3>

            Once the service is ready, open another terminal on the host to check its health and send a request.

            ```bash
            curl --fail http://127.0.0.1:8000/health
            curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
                -H 'Content-Type: application/json' \
                -d '{
                    "model": "dsv41",
                    "messages": [{"role": "user", "content": "Explain KV cache reuse."}],
                    "max_completion_tokens": 1024,
                    "temperature": 0
                }'
            ```

            Expect a response containing `choices`. Follow [Verify external cache](../../../observability/verify-cache.md) to check UCM hits.

    === "DeepSeek-V4-Flash-0731"

        === "v0.34.0rc1"

            Deploy [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

            <h3>1. Start the Docker container</h3>

            On the host, set the local weights directory and the A5 image reference for UCM with vLLM-Ascend v0.34.0rc1.

            ```bash
            export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731
            export IMAGE='<A5 UCM image with vLLM-Ascend v0.34.0rc1>'
            export CONTAINER_NAME=deepseekv40731-ucm-a5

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
                -v "$MODEL_PATH:/data/weights/DeepSeek-V4-Flash-0731:ro" \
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

            For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html).

            Run **inside the container**:

            ```bash
            ```bash
            export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            export VLLM_USE_V2_MODEL_RUNNER=1
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
            export TASK_QUEUE_ENABLE=1
            export HCCL_OP_EXPANSION_MODE=CCU_SCHED
            export HCCL_BUFFSIZE=1024
            export VLLM_USE_FASTOKENS=1

            vllm serve "$MODEL_PATH" \
                --host 0.0.0.0 \
                --port 7800 \
                --served-model-name dsv4 \
                --data-parallel-size 8 \
                --prefill-context-parallel-size 1 \
                --enable-expert-parallel \
                --enable-chunked-prefill \
                --max-model-len 1048576 \
                --max-num-batched-tokens 16384 \
                --max-num-seqs 32 \
                --gpu-memory-utilization 0.9 \
                --block-size 32 \
                --safetensors-load-strategy prefetch \
                --tokenizer-mode deepseek_v4 \
                --tool-call-parser deepseek_v4 \
                --enable-auto-tool-choice \
                --reasoning-parser deepseek_v4 \
                --kv-cache-dtype fp8 \
                --attention_config.indexer_kv_dtype fp8 \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
                --no-disable-hybrid-kv-cache-manager \
                --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
                --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true}' \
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
                    "model": "dsv4",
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

            Expect HTTP 200, `dsv4` in the model list, and a chat completion response containing the `choices` field.

            <h3>5. Performance test data</h3>

            - Source: Data only | Test points: 11
            - Image v0.30.0: baseline v0.10.0, v0.9.0 | deployment: single node, 8 cards | 11 test points

            **Image v0.30.0**

            | Input | Output | Requests | Concurrency | TTFT baseline (ms) | TTFT-UCM (ms) | TTFT gain | TPOT baseline (ms) | TPOT-UCM (ms) | TPOT gain | Throughput baseline (TPS) | Throughput UCM (TPS) | Throughput gain |
            |---|---|---|---|---|---|---|---|---|---|---|---|---|
            | 32768 | 512 | 180 | 128 | 103,284.7 | 16,593.9 | +83.9% | 5.80 | 10.40 | -79.3% | 3,268.5 | 16,711.9 | +411.3% |
            | 32768 | 512 | 320 | 64 | 53,283.7 | 7,618.0 | +85.7% | 4.60 | 7.00 | -52.2% | 4,303.4 | 21,764.0 | +405.7% |
            | 32768 | 512 | 640 | 128 | 143,668.9 | 25,434.3 | +82.3% | 5.90 | 10.20 | -72.9% | 3,270.0 | 15,536.2 | +375.1% |
            | 65536 | 512 | 90 | 64 | 105,713.5 | 17,602.0 | +83.3% | 5.20 | 8.20 | -57.7% | 3,167.8 | 16,870.3 | +432.6% |
            | 65536 | 512 | 320 | 64 | 147,183.7 | 29,497.5 | +80.0% | 5.00 | 7.70 | -54.0% | 3,183.3 | 14,233.3 | +347.1% |
            | 131072 | 512 | 32 | 32 | 12,837.5 | 13,294.9 | -3.6% | 8.40 | 6.90 | +17.9% | 18,664.4 | 18,278.8 | -2.1% |
            | 131072 | 512 | 45 | 32 | 109,751.0 | 17,676.3 | +83.9% | 4.50 | 6.70 | -48.9% | 3,063.9 | 17,863.5 | +483.0% |
            | 131072 | 512 | 80 | 16 | 57,674.7 | 9,351.0 | +83.8% | 3.80 | 5.00 | -31.6% | 3,990.8 | 20,103.7 | +403.8% |
            | 131072 | 512 | 160 | 32 | 153,380.4 | 29,017.1 | +81.1% | 4.80 | 6.60 | -37.5% | 3,050.1 | 14,878.8 | +387.8% |
            | 1044480 | 512 | 20 | 4 | 211,023.6 | 39,689.1 | +81.2% | 4.20 | 5.40 | -28.6% | 2,266.5 | 11,486.1 | +406.8% |
            | 1044480 | 512 | 20 | 4 | 235,384.1 | 45,331.0 | +80.7% | 9.20 | 6.10 | +33.7% | 2,004.4 | 10,014.8 | +399.6% |

        === "v0.35.0rc1"

            <span id="a5-deepseek-v4-flash-0731-v0350rc1"></span>

            Deploy `DeepSeek-V4-Flash-0731` on a single Ascend A5 host (eight 950PR or 950DT devices) using DP8 + EP. The service name is `dsv4`.

            <h3>1. Start the Docker container</h3>

            On a host with Ascend Docker Runtime, set `MODEL_PATH` to the local weights directory and `IMAGE` to an A5 image containing UCM and vLLM-Ascend v0.35.0rc1.

            ```bash
            export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731
            export IMAGE='<A5 UCM image with vLLM-Ascend v0.35.0rc1>'
            export CONTAINER_NAME=a5-deepseek-v4-flash-0731-v0350rc1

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
                -v "$MODEL_PATH:/share/models/DeepSeek-V4-Flash-0731:ro" \
                -v /data/ucm:/data/ucm \
                -e ENABLE_UCM_PATCH=1 \
                -e UCM_LOG_PATH=/data/ucm/log \
                --workdir /workspace \
                --entrypoint /bin/bash \
                "$IMAGE"
            ```

            <h3>2. Configure UCM</h3>

            Create the configuration file inside the container. Adjust `posix_capacity_gb` to fit the available disk space.

            ```bash
            cat > /workspace/ucm_config.yaml <<'EOF'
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

            <h3>3. Launch the service</h3>

            Run the following command in the same container.

            ```bash
            LOG_FILE="/workspace/vllm_dsv4_$(date +%Y%m%d_%H%M%S).log"

            export ENABLE_UCM_PATCH=1
            export VLLM_SERVER_DEV_MODE=1
            export VLLM_USE_V2_MODEL_RUNNER=1
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
            export TASK_QUEUE_ENABLE=1
            export HCCL_OP_EXPANSION_MODE=CCU_SCHED
            export HCCL_BUFFSIZE=1024
            export VLLM_USE_FASTOKENS=1

            vllm serve /share/models/DeepSeek-V4-Flash-0731 \
                --port 8000 \
                --served-model-name dsv4 \
                --data-parallel-size 8 \
                --prefill-context-parallel-size 1 \
                --enable-expert-parallel \
                --enable-chunked-prefill \
                --max-model-len 1048576 \
                --max-num-batched-tokens 16384 \
                --max-num-seqs 32 \
                --gpu-memory-utilization 0.9 \
                --block-size 32 \
                --safetensors-load-strategy prefetch \
                --tokenizer-mode deepseek_v4 \
                --tool-call-parser deepseek_v4 \
                --enable-auto-tool-choice \
                --reasoning-parser deepseek_v4 \
                --kv-cache-dtype fp8 \
                --attention_config.indexer_kv_dtype fp8 \
                --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
                --no-disable-hybrid-kv-cache-manager \
                --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
                --additional-config '{"enable_cpu_binding":"True","multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true}' \
                --kv-transfer-config \
                '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                            "UCM_CONFIG_FILE":"/workspace/ucm_config.yaml"
                    }
                }' \
                2>&1 | tee "$LOG_FILE"
            ```

            <h3>4. Call the API</h3>

            Once the service is ready, open another terminal on the host to check its health and send a request.

            ```bash
            curl --fail http://127.0.0.1:8000/health
            curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
                -H 'Content-Type: application/json' \
                -d '{
                    "model": "dsv4",
                    "messages": [{"role": "user", "content": "Explain KV cache reuse."}],
                    "max_completion_tokens": 1024,
                    "temperature": 0
                }'
            ```

            Expect a response containing `choices`. Follow [Verify external cache](../../../observability/verify-cache.md) to check UCM hits.

    === "DeepSeek-V4.1-Flash"

        Deploy [DeepSeek-V4.1-Flash](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT. The service runs as a 1P1D PD-disaggregated deployment on two 950DT nodes.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory. `IMAGE` is the A5 **UCM image** published with UCM v0.11.0rc1. Run on **every node**:

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash
        export IMAGE=docker.io/unifiedcachemanager/vllm-ascend:v0.30.0-a5-ucm-0.11.0rc1
        export CONTAINER_NAME=deepseekv41flash-ucm-a5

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
            -v "$MODEL_PATH:/data/weights/DeepSeek-V4.1-Flash:ro" \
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

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html).

        This is a 1P1D PD-disaggregated deployment on two 950DT nodes: the Prefill node and the Decode node each run DP8/TP1/EP8 with eight engine processes (API ports 7100-7107).

        **Node P (Prefill)** - run inside the container on the Prefill node:

        ```bash
        set -e
        nic_name="<NIC_NAME>"
        local_ip="<PREFILL_NODE_IP>"
        model_path=/data/weights/DeepSeek-V4.1-Flash

        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_USE_FASTOKENS=1
        export VLLM_HOST_IP="$local_ip"
        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=CCU_SCHED
        export HCCL_BUFFSIZE=1024
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_EXEC_TIMEOUT=3600
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        for local_rank in 0 1 2 3 4 5 6 7; do
          export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
          vllm serve "$model_path" \
              --host 0.0.0.0 \
              --port "$((7100 + local_rank))" \
              --served-model-name dsv41 \
              --data-parallel-size 8 \
              --data-parallel-rank "$local_rank" \
              --data-parallel-address "$local_ip" \
              --data-parallel-rpc-port 12321 \
              --tensor-parallel-size 1 \
              --enable-expert-parallel \
              --enable-eplb \
              --eplb-config '{"window_size":100,"step_interval":200,"policy":"stair","num_redundant_experts":16,"communicator":"torch_gloo"}' \
              --max-model-len 1048576 \
              --max-num-batched-tokens 8192 \
              --max-num-seqs 16 \
              --gpu-memory-utilization 0.90 \
              --block-size 128 \
              --quantization deepseek_v4_fp8 \
              --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
              --tokenizer-mode deepseek_v41 \
              --tool-call-parser deepseek_v41 \
              --reasoning-parser deepseek_v41 \
              --enable-auto-tool-choice \
              --trust-remote-code \
              --renderer-num-workers 4 \
              --enable-prefix-caching \
              --swa-bounded-replay \
              --enforce-eager \
              --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
              --additional-config '{"multistream_engram_overlap":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":3}' \
              --kv-transfer-config '{
                  "kv_connector": "MultiConnector",
                  "kv_role": "kv_producer",
                  "kv_connector_extra_config": {
                      "connectors": [
                          {
                              "kv_connector": "MooncakeConnectorV2",
                              "kv_role": "kv_producer",
                              "kv_port": 26010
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
              }' &
          sleep 3
        done
        wait
        ```

        **Node D (Decode)** - run inside the container on the Decode node:

        ```bash
        set -e
        nic_name="<NIC_NAME>"
        local_ip="<DECODE_NODE_IP>"
        model_path=/data/weights/DeepSeek-V4.1-Flash

        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_USE_FASTOKENS=1
        export VLLM_HOST_IP="$local_ip"
        export HCCL_IF_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export HCCL_OP_EXPANSION_MODE=CCU_SCHED
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_EXEC_TIMEOUT=3600
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

        for local_rank in 0 1 2 3 4 5 6 7; do
          export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
          vllm serve "$model_path" \
              --host 0.0.0.0 \
              --port "$((7100 + local_rank))" \
              --served-model-name dsv41 \
              --data-parallel-size 8 \
              --data-parallel-rank "$local_rank" \
              --data-parallel-address "$local_ip" \
              --data-parallel-rpc-port 12321 \
              --tensor-parallel-size 1 \
              --enable-expert-parallel \
              --max-model-len 1048576 \
              --max-num-batched-tokens 1024 \
              --max-num-seqs 86 \
              --gpu-memory-utilization 0.92 \
              --block-size 128 \
              --quantization deepseek_v4_fp8 \
              --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
              --tokenizer-mode deepseek_v41 \
              --tool-call-parser deepseek_v41 \
              --reasoning-parser deepseek_v41 \
              --enable-auto-tool-choice \
              --trust-remote-code \
              --renderer-num-workers 4 \
              --enable-prefix-caching \
              --no-swa-bounded-replay \
              --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":86}' \
              --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
              --additional-config '{"multistream_overlap_shared_expert":false,"enable_fused_mc2":3,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true}}' \
              --kv-transfer-config '{
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_consumer",
                  "kv_port": 27010
              }' &
          sleep 3
        done
        wait
        ```

        **PD proxy** - once all endpoints are healthy, start the proxy:

        ```bash
        P_IP="<PREFILL_NODE_IP>"
        D_IP="<DECODE_NODE_IP>"

        python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
            --host 0.0.0.0 \
            --port 1999 \
            --workers 4 \
            --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
            --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 \
            --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
            --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
        ```

        The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`. Requests go through the proxy at `<PROXY_IP>:1999`.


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
        export SERVICE_URL="http://<PROXY_IP>:1999"

        curl --fail "$SERVICE_URL/v1/models"

        curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "dsv41",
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

        Expect HTTP 200, `dsv41` in the model list, and a chat completion response containing the `choices` field.

        <h3>5. Performance test data</h3>

        - Source: Data only | Test points: 6
        - Image v0.30.0: baseline v0.10.0 | deployment: 2 nodes, 16 cards (PD) | 6 test points

        **Image v0.30.0**

        | Input | Output | Requests | Concurrency | TTFT baseline (ms) | TTFT-UCM (ms) | TTFT gain | TPOT baseline (ms) | TPOT-UCM (ms) | TPOT gain | Throughput baseline (TPS) | Throughput UCM (TPS) | Throughput gain |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 64 | 128 | 24,159.7 | 3,744.0 | +84.5% | 9.00 | 9.80 | -8.9% | 2,633.8 | 8,895.5 | +237.8% |
        | 32768 | 512 | 640 | 128 | 73,232.9 | 3,811.1 | +94.8% | 9.40 | 14.10 | -50.0% | 3,092.1 | 21,205.9 | +585.8% |
        | 131072 | 512 | 16 | 32 | 5,466.1 | 5,714.1 | -4.5% | 6.90 | 7.10 | -2.9% | 10,408.1 | 10,176.8 | -2.2% |
        | 131072 | 512 | 160 | 32 | 77,234.1 | 7,266.4 | +90.6% | 9.00 | 7.10 | +21.1% | 3,027.1 | 22,322.6 | +637.4% |
        | 1044480 | 512 | 4 | 8 | 98,735.2 | 33,640.1 | +65.9% | 9.30 | 8.10 | +12.9% | 1,567.0 | 7,271.2 | +364.0% |
        | 1044480 | 512 | 40 | 8 | 207,561.3 | 37,961.1 | +81.7% | 9.00 | 8.00 | +11.1% | 2,489.1 | 13,100.6 | +426.3% |

=== "H100"

    === "DeepSeek-V4-Flash-0731"

        <span id="h100-deepseek-v4-flash-0731"></span>

        Deploy [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) with UCM on vLLM 0.35.0 using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/mnt/model/DeepSeek-V4-Flash-0731
        export IMAGE='<full CUDA UCM image reference from Quickstart>'
        export CONTAINER_NAME=h100-ucm

        mkdir -p /data/ucm/DeepSeek-V4-Flash-0731/cache /data/ucm/DeepSeek-V4-Flash-0731/log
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

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        mkdir -p /data/ucm/DeepSeek-V4-Flash-0731/cache /data/ucm/DeepSeek-V4-Flash-0731/log

        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/DeepSeek-V4-Flash-0731/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 128
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/DeepSeek-V4-Flash-0731/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 128` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        Run **inside the container**:

        ```bash
        export PLATFORM=cuda
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/DeepSeek-V4-Flash-0731/log
        export UC_LOGGER_LEVEL=info
        export VLLM_DEEP_GEMM_WARMUP=skip
        export VLLM_ENGINE_READY_TIMEOUT_S=3600
        export VLLM_SERVER_DEV_MODE=1

        SPEC='{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}'
        REASON='{"reasoning_parser":"deepseek_v4","reasoning_start_str":"","reasoning_end_str":""}'
        KVT='{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.ucm_connector","kv_role":"kv_both","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"}}'

        vllm serve /mnt/model/DeepSeek-V4-Flash-0731 \
          --host 0.0.0.0 --port 9000 \
          --served-model-name deepseek-ai/DeepSeek-V4-Flash-0731 \
          --trust-remote-code \
          --kv-cache-dtype fp8 \
          --block-size 256 \
          --enable-expert-parallel \
          --tensor-parallel-size 8 \
          --gpu-memory-utilization 0.85 \
          --speculative-config "$SPEC" \
          --tokenizer-mode deepseek_v4 \
          --tool-call-parser deepseek_v4 \
          --enable-auto-tool-choice \
          --reasoning-parser deepseek_v4 \
          --reasoning-config "$REASON" \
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
                "model": "deepseek-ai/DeepSeek-V4-Flash-0731",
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

        Expect HTTP 200, `deepseek-ai/DeepSeek-V4-Flash-0731` in the model list, and a chat completion response containing the `choices` field.

    === "DeepSeek-V4.1-Flash-1017"

        <span id="h100-deepseek-v4-1-flash-1017"></span>

        Deploy `DeepSeek-V4.1-Flash-1017` with UCM on vLLM 0.35.0 using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/mnt/model/DeepSeek-V4.1-Flash-1017
        export IMAGE='<full CUDA UCM image reference from Quickstart>'
        export CONTAINER_NAME=h100-ucm

        mkdir -p /data/ucm/DeepSeek-V4.1-Flash-1017/cache /data/ucm/DeepSeek-V4.1-Flash-1017/log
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

        Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

        ```bash
        mkdir -p /data/ucm/DeepSeek-V4.1-Flash-1017/cache /data/ucm/DeepSeek-V4.1-Flash-1017/log

        cat > /workspace/ucm_config_example.yaml <<'EOF'
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/DeepSeek-V4.1-Flash-1017/cache"
              posix_capacity_gb: 10240
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 128
        EOF
        ```

        - `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/DeepSeek-V4.1-Flash-1017/cache`.
        - `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
        - `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 128` limits concurrent Posix transfer tasks.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        <h3>3. Launch the service</h3>

        Run **inside the container**:

        ```bash
        export PLATFORM=cuda
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/DeepSeek-V4.1-Flash-1017/log
        export UC_LOGGER_LEVEL=info
        export VLLM_USE_V2_MODEL_RUNNER=1
        export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
        export VLLM_ENGINE_READY_TIMEOUT_S=3600
        export VLLM_SERVER_DEV_MODE=1

        SPEC='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'
        KVT='{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.ucm_connector","kv_role":"kv_both","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"}}'

        vllm serve /mnt/model/DeepSeek-V4.1-Flash-1017 \
          --host 0.0.0.0 --port 9000 \
          --served-model-name deepseek-ai/DeepSeek-V4.1-Flash-1017 \
          --tokenizer-mode deepseek_v41 \
          --engram-config '{"cpu_offload":true}' \
          --max-num-batched-tokens 4096 \
          --max-num-seqs 32 \
          --gpu-memory-utilization 0.92 \
          --tensor-parallel-size 8 \
          --tool-call-parser deepseek_v41 \
          --enable-auto-tool-choice \
          --reasoning-parser deepseek_v41 \
          --mm-encoder-tp-mode data \
          --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
          --speculative-config "$SPEC" \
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
                "model": "deepseek-ai/DeepSeek-V4.1-Flash-1017",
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

        Expect HTTP 200, `deepseek-ai/DeepSeek-V4.1-Flash-1017` in the model list, and a chat completion response containing the `choices` field.
