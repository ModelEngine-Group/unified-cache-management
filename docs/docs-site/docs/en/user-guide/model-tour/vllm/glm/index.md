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

        ## 1. Start the Docker container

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

        ## 2. Configure UCM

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

        ## 3. Launch the service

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

        ## 4. Call the API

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

    === "GLM-5.3-Flash"

        <span id="a2-glm-5-3-flash-w8a8"></span>

        Deploy GLM-5.3-Flash with UCM on vLLM-Ascend on Atlas 800 A2. For vLLM-Ascend 0.30.0, 0.32.0rc1, and 0.34.0rc1, the [official guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.3-Flash.html) uses [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) across two A2 nodes with DP2 (one DP rank per node, TP8 inside each node); for 0.35.0rc1, a single-node 8-card TP8 recipe using [`GLM-5.3-Flash-w4a8`](https://www.modelscope.cn/models/macdoor/GLM-5.3-Flash-w4a8) is provided. Pick the tab that matches your vLLM-Ascend version (0.30.0, 0.32.0rc1, 0.34.0rc1, 0.35.0rc1).

        === "vLLM-Ascend 0.30.0"

            <span id="a2-glm-5-3-flash-w8a8-0-30-0"></span>

            Official tutorial: [vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory and copy the A2-compatible **UCM image** reference for vLLM-Ascend 0.30.0 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node** (2 nodes for 3.1, 4 nodes for 3.2):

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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Two A2 nodes with DP2 across the nodes (one DP rank per node, TP8 inside each node). Run **inside the container** on **every node**; node 1 starts headless with `--data-parallel-start-rank 1`.

            Node 0 (API server):

            ```bash
            # Obtain the current node IP and its network interface using ifconfig.
            # Set nic_name to the network interface corresponding to local_ip on this node.
            nic_name="<NIC_NAME>"
            local_ip="<LOCAL_IP>"

            # The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
            node0_ip="<NODE0_IP>"

            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export VLLM_USE_V2_MODEL_RUNNER=0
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
            ```

            Node 1 starts headless with `--data-parallel-start-rank 1`:

            ```bash
            # Obtain the current node IP and its network interface using ifconfig.
            # Set nic_name to the network interface corresponding to local_ip on this node.
            nic_name="<NIC_NAME>"
            local_ip="<LOCAL_IP>"

            # The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
            node0_ip="<NODE0_IP>"

            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export VLLM_USE_V2_MODEL_RUNNER=0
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

            **3.2 PD Disaggregation**

            Four A2 nodes: Prefill P0/P1 (DP2/TP8) and Decode D0/D1 (DP8/TP2). UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Common Prefill template** - save as `run_p.sh` on P0 and P1:

            ```bash
            #!/usr/bin/env bash
            # Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
            #   <dp_rank> <dp_address> <rpc_port> <tp_size>

            : "${LOCAL_IP:?Set LOCAL_IP in the P0 or P1 wrapper}"
            : "${NIC_NAME:?Set NIC_NAME in the P0 or P1 wrapper}"
            : "${MODEL_PATH:?Set MODEL_PATH in the P0 or P1 wrapper}"

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export VLLM_HOST_IP="$LOCAL_IP"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export VLLM_SERVER_DEV_MODE=1
            export VLLM_USE_V2_MODEL_RUNNER=0
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export VLLM_RPC_TIMEOUT=3600000
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export PYTHONHASHSEED=0
            export VLLM_TORCH_PROFILER_DIR="./vllm_profile"
            export VLLM_TORCH_PROFILER_WITH_STACK=1
            export PYTHONPATH="/usr/local/python3.12.13/lib/python3.12/site-packages:${PYTHONPATH:-}"
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            exec vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-size-local 1 \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --enable-expert-parallel \
              --enable-chunked-prefill \
              --enable-prefix-caching \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-model-len 1048576 \
              --max-num-seqs 64 \
              --max-num-batched-tokens 8192 \
              --trust-remote-code \
              --quantization ascend \
              --kv-cache-dtype int8 \
              --attention_config.indexer_kv_dtype int8 \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --gpu-memory-utilization 0.9 \
              --async-scheduling \
              --enforce-eager \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --speculative-config '{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":true}' \
              --additional-config '{"mc2_comm_alg":"hierarchy","multistream_overlap_shared_expert":true,"enable_flashcomm1":true,"enable_shared_expert_dp":true}' \
              ${SERVER_ROLE_ARGS:-} \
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
                        "kv_port": "36000",
                        "kv_connector_extra_config": {
                          "use_ascend_direct": true,
                          "prefill": {
                            "dp_size": 2,
                            "tp_size": 8
                          },
                          "decode": {
                            "dp_size": 8,
                            "tp_size": 2
                          }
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
              }' \
              --prefix-cache-retention-interval None
            ```

            **P0 wrapper** - save as `run_p0.sh` on P0:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE0_IP>"
            export NIC_NAME="<PREFILL_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--api-server-count 1"
            exec bash ./run_p.sh "$@"
            ```

            **P1 wrapper** - save as `run_p1.sh` on P1:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE1_IP>"
            export NIC_NAME="<PREFILL_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
            exec bash ./run_p.sh "$@"
            ```

            **Start the two Prefill ranks**:

            ```bash
            # P0
            python launch_online_dp.py \
              --template ./run_p0.sh \
              --dp-size 2 \
              --tp-size 8 \
              --dp-size-local 1 \
              --dp-rank-start 0 \
              --dp-address "<PREFILL_NODE0_IP>" \
              --dp-rpc-port 12321 \
              --vllm-start-port 9081

            # P1
            python launch_online_dp.py \
              --template ./run_p1.sh \
              --dp-size 2 \
              --tp-size 8 \
              --dp-size-local 1 \
              --dp-rank-start 1 \
              --dp-address "<PREFILL_NODE0_IP>" \
              --dp-rpc-port 12321 \
              --vllm-start-port 9082
            ```

            **Common Decode template** - save as `run_d.sh` on D0 and D1:

            ```bash
            #!/usr/bin/env bash
            # Usage: bash run_d.sh <visible_devices> <http_port> <dp_size> \
            #   <dp_rank> <dp_address> <rpc_port> <tp_size>

            : "${LOCAL_IP:?Set LOCAL_IP in the D0 or D1 wrapper}"
            : "${NIC_NAME:?Set NIC_NAME in the D0 or D1 wrapper}"
            : "${MODEL_PATH:?Set MODEL_PATH in the D0 or D1 wrapper}"

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export VLLM_HOST_IP="$LOCAL_IP"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
            export VLLM_SERVER_DEV_MODE=1
            export VLLM_USE_V2_MODEL_RUNNER=0
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export VLLM_RPC_TIMEOUT=3600000
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            # Reserve disjoint HCCL port ranges per DP rank so multiple engines on
            # one node never share host/NPU socket ports.
            export HCCL_HOST_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
            export HCCL_NPU_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export PYTHONHASHSEED=0
            export PYTHONPATH="/usr/local/python3.12.13/lib/python3.12/site-packages:${PYTHONPATH:-}"

            exec vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-rank "$4" \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --enable-expert-parallel \
              --enable-chunked-prefill \
              --enable-prefix-caching \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-model-len 1048576 \
              --max-num-seqs 60 \
              --max-num-batched-tokens 192 \
              --trust-remote-code \
              --quantization ascend \
              --kv-cache-dtype int8 \
              --attention_config.indexer_kv_dtype int8 \
              --gpu-memory-utilization 0.85 \
              --skip-mm-profiling \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --async-scheduling \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
              --additional-config '{"mc2_comm_alg": "hierarchy","multistream_overlap_shared_expert": true, "ascend_compilation_config": {"enable_static_kernel": true}}' \
              --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "engine_id": "1",
                "kv_port": "30100",
                "kv_connector_extra_config": {
                  "use_ascend_direct": true,
                  "prefill": {"dp_size": 2, "tp_size": 8},
                  "decode": {"dp_size": 8, "tp_size": 2}
                }
              }' \
              --prefix-cache-retention-interval None
            ```

            **D0 wrapper** - save as `run_d0.sh` on D0:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE0_IP>"
            export NIC_NAME="<DECODE_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **D1 wrapper** - save as `run_d1.sh` on D1:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE1_IP>"
            export NIC_NAME="<DECODE_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **Start the Decode ranks**:

            ```bash
            # D0
            python launch_online_dp.py \
              --template ./run_d0.sh \
              --dp-size 8 \
              --tp-size 2 \
              --dp-size-local 4 \
              --dp-rank-start 0 \
              --dp-address "<DECODE_NODE0_IP>" \
              --vllm-start-port 9900

            # D1
            python launch_online_dp.py \
              --template ./run_d1.sh \
              --dp-size 8 \
              --tp-size 2 \
              --dp-size-local 4 \
              --dp-rank-start 4 \
              --dp-address "<DECODE_NODE0_IP>" \
              --vllm-start-port 9900
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            #!/usr/bin/env bash

            P0_IP="${P0_IP:-<PREFILL_NODE0_IP>}"
            D0_IP="${D0_IP:-<DECODE_NODE0_IP>}"
            D1_IP="${D1_IP:-<DECODE_NODE1_IP>}"

            unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
            python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
              --host 0.0.0.0 \
              --port 8081 \
              --prefiller-hosts "$P0_IP" \
              --prefiller-ports 9081 \
              --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
              --decoder-ports 9900 9901 9902 9903 9900 9901 9902 9903
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8081`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8081
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        === "vLLM-Ascend 0.32.0rc1"

            <span id="a2-glm-5-3-flash-w8a8-0-32-0rc1"></span>

            Official tutorial: [vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory and copy the A2-compatible **UCM image** reference for vLLM-Ascend 0.32.0rc1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node** (2 nodes for 3.1, 4 nodes for 3.2):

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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Two A2 nodes with DP2 across the nodes (one DP rank per node, TP8 inside each node). Run **inside the container** on **every node**; node 1 starts headless with `--data-parallel-start-rank 1`.

            Node 0 (API server):

            ```bash
            # Obtain the current node IP and its network interface using ifconfig.
            # Set nic_name to the network interface corresponding to local_ip on this node.
            nic_name="<NIC_NAME>"
            local_ip="<LOCAL_IP>"

            # The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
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
            ```

            Node 1 starts headless with `--data-parallel-start-rank 1`:

            ```bash
            # Obtain the current node IP and its network interface using ifconfig.
            # Set nic_name to the network interface corresponding to local_ip on this node.
            nic_name="<NIC_NAME>"
            local_ip="<LOCAL_IP>"

            # The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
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

            **3.2 PD Disaggregation**

            Four A2 nodes: Prefill P0/P1 (DP2/TP1/PCP8) and Decode D0/D1 (DP8/TP2). UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Common Prefill template** - save as `run_p.sh` on P0 and P1:

            ```bash
            #!/usr/bin/env bash
            # Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
            #   <dp_rank> <dp_address> <rpc_port> <tp_size> <pcp_size>

            : "${LOCAL_IP:?Set LOCAL_IP in the P0 or P1 wrapper}"
            : "${NIC_NAME:?Set NIC_NAME in the P0 or P1 wrapper}"
            : "${MODEL_PATH:?Set MODEL_PATH in the P0 or P1 wrapper}"

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export VLLM_HOST_IP="$LOCAL_IP"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export VLLM_RPC_TIMEOUT=3600000
            export HCCL_INTRA_ROCE_ENABLE=1
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            export PYTHONHASHSEED=0
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            exec vllm serve "$MODEL_PATH" \
              --device-ids "$1" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-size-local 1 \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --prefill-context-parallel-size "$8" \
              --enable-expert-parallel \
              --enable-chunked-prefill \
              --enable-prefix-caching \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-model-len 1048576 \
              --max-num-seqs 64 \
              --max-num-batched-tokens 4096 \
              --trust-remote-code \
              --quantization ascend \
              --kv-cache-dtype int8 \
              --attention_config.indexer_kv_dtype int8 \
              --gpu-memory-utilization 0.9 \
              --async-scheduling \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
              --additional-config '{
                "enable_flashcomm1": true,
                "enable_shared_expert_dp": true
              }' \
              ${SERVER_ROLE_ARGS:-} \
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
                        "kv_port": "36000",
                        "kv_connector_extra_config": {
                          "use_ascend_direct": true,
                          "prefill": {
                            "dp_size": 2,
                            "tp_size": 1,
                            "pcp_size": 8
                          },
                          "decode": {
                            "dp_size": 8,
                            "tp_size": 2,
                            "pcp_size": 1
                          }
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
              }' \
              --prefix-cache-retention-interval None
            ```

            **P0 wrapper** - save as `run_p0.sh` on P0:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE0_IP>"
            export NIC_NAME="<PREFILL_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--api-server-count 1"
            exec bash ./run_p.sh "$@"
            ```

            **P1 wrapper** - save as `run_p1.sh` on P1:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE1_IP>"
            export NIC_NAME="<PREFILL_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
            exec bash ./run_p.sh "$@"
            ```

            **Start the two Prefill ranks**:

            ```bash
            # P0
            python launch_online_dp.py \
              --template ./run_p0.sh \
              --dp-size 2 \
              --tp-size 1 \
              --pcp-size 8 \
              --dp-size-local 1 \
              --dp-rank-start 0 \
              --dp-address "<PREFILL_NODE0_IP>" \
              --dp-rpc-port 12321 \
              --vllm-start-port 9081

            # P1
            python launch_online_dp.py \
              --template ./run_p1.sh \
              --dp-size 2 \
              --tp-size 1 \
              --pcp-size 8 \
              --dp-size-local 1 \
              --dp-rank-start 1 \
              --dp-address "<PREFILL_NODE0_IP>" \
              --dp-rpc-port 12321 \
              --vllm-start-port 9082
            ```

            **Common Decode template** - save as `run_d.sh` on D0 and D1:

            ```bash
            #!/usr/bin/env bash
            # Usage: bash run_d.sh <visible_devices> <http_port> <dp_size> \
            #   <dp_rank> <dp_address> <rpc_port> <tp_size> <pcp_size>

            : "${LOCAL_IP:?Set LOCAL_IP in the D0 or D1 wrapper}"
            : "${NIC_NAME:?Set NIC_NAME in the D0 or D1 wrapper}"
            : "${MODEL_PATH:?Set MODEL_PATH in the D0 or D1 wrapper}"

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export VLLM_HOST_IP="$LOCAL_IP"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export VLLM_RPC_TIMEOUT=3600000
            export HCCL_INTRA_ROCE_ENABLE=1
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            # Reserve disjoint HCCL port ranges per DP rank so multiple engines on
            # one node never share host/NPU socket ports.
            export HCCL_HOST_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
            export HCCL_NPU_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
            export PYTHONHASHSEED=0
            export PYTHONPATH="/usr/local/python3.12.13/lib/python3.12/site-packages:${PYTHONPATH:-}"

            exec vllm serve "$MODEL_PATH" \
              --device-ids "$1" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-rank "$4" \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --enable-expert-parallel \
              --enable-chunked-prefill \
              --enable-prefix-caching \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-model-len 1048576 \
              --max-num-seqs 40 \
              --max-num-batched-tokens 240 \
              --trust-remote-code \
              --quantization ascend \
              --kv-cache-dtype int8 \
              --attention_config.indexer_kv_dtype int8 \
              --gpu-memory-utilization 0.92 \
              --async-scheduling \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
              --additional-config '{
                "enable_shared_expert_dp": true,
                "scheduler_config": {
                  "recompute_scheduler_enable": true
                },
                "enable_flashcomm1": false,
                "ascend_compilation_config": {
                  "enable_npugraph_ex": true,
                  "enable_static_kernel": false,
                  "enable_super_kernel": false
                }
              }' \
              --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "engine_id": "1",
                "kv_port": "30100",
                "kv_connector_extra_config": {
                  "use_ascend_direct": true,
                  "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
                  "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
                }
              }' \
              --prefix-cache-retention-interval None
            ```

            **D0 wrapper** - save as `run_d0.sh` on D0:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE0_IP>"
            export NIC_NAME="<DECODE_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **D1 wrapper** - save as `run_d1.sh` on D1:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE1_IP>"
            export NIC_NAME="<DECODE_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **Start the Decode ranks**:

            ```bash
            # D0
            python launch_online_dp.py \
              --template ./run_d0.sh \
              --dp-size 8 \
              --tp-size 2 \
              --dp-size-local 4 \
              --dp-rank-start 0 \
              --dp-address "<DECODE_NODE0_IP>" \
              --vllm-start-port 9900

            # D1
            python launch_online_dp.py \
              --template ./run_d1.sh \
              --dp-size 8 \
              --tp-size 2 \
              --dp-size-local 4 \
              --dp-rank-start 4 \
              --dp-address "<DECODE_NODE0_IP>" \
              --vllm-start-port 9900
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            #!/usr/bin/env bash

            P0_IP="${P0_IP:-<PREFILL_NODE0_IP>}"
            D0_IP="${D0_IP:-<DECODE_NODE0_IP>}"
            D1_IP="${D1_IP:-<DECODE_NODE1_IP>}"

            unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
            python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
              --host 0.0.0.0 \
              --port 8081 \
              --prefiller-hosts "$P0_IP" \
              --prefiller-ports 9081 \
              --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
              --decoder-ports 9900 9901 9902 9903 9900 9901 9902 9903
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8081`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8081
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        === "vLLM-Ascend 0.34.0rc1"

            <span id="a2-glm-5-3-flash-w8a8-0-34-0rc1"></span>

            Official tutorial: [vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory and copy the A2-compatible **UCM image** reference for vLLM-Ascend 0.34.0rc1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node** (2 nodes for 3.1, 4 nodes for 3.2):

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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Two A2 nodes with DP2 across the nodes (one DP rank per node, TP8 inside each node). Run **inside the container** on **every node**; node 1 starts headless with `--data-parallel-start-rank 1`.

            Node 0 (API server):

            ```bash
            # Obtain the current node IP and its network interface using ifconfig.
            # Set nic_name to the network interface corresponding to local_ip on this node.
            nic_name="<NIC_NAME>"
            local_ip="<LOCAL_IP>"

            # The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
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
            ```

            Node 1 starts headless with `--data-parallel-start-rank 1`:

            ```bash
            # Obtain the current node IP and its network interface using ifconfig.
            # Set nic_name to the network interface corresponding to local_ip on this node.
            nic_name="<NIC_NAME>"
            local_ip="<LOCAL_IP>"

            # The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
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

            **3.2 PD Disaggregation**

            Four A2 nodes: Prefill P0/P1 (DP2/TP1/PCP8) and Decode D0/D1 (DP8/TP2). UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Common Prefill template** - save as `run_p.sh` on P0 and P1:

            ```bash
            #!/usr/bin/env bash
            # Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
            #   <dp_rank> <dp_address> <rpc_port> <tp_size>

            : "${LOCAL_IP:?Set LOCAL_IP in the P0 or P1 wrapper}"
            : "${NIC_NAME:?Set NIC_NAME in the P0 or P1 wrapper}"
            : "${MODEL_PATH:?Set MODEL_PATH in the P0 or P1 wrapper}"

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export VLLM_HOST_IP="$LOCAL_IP"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export VLLM_RPC_TIMEOUT=3600000
            export HCCL_INTRA_ROCE_ENABLE=1
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            export PYTHONHASHSEED=0
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            exec vllm serve "$MODEL_PATH" \
              --device-ids "$1" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-size-local 1 \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --prefill-context-parallel-size 8 \
              --enable-expert-parallel \
              --enable-chunked-prefill \
              --enable-prefix-caching \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-model-len 1048576 \
              --max-num-seqs 64 \
              --max-num-batched-tokens 4096 \
              --trust-remote-code \
              --quantization ascend \
              --kv-cache-dtype int8 \
              --attention-config.indexer_kv_dtype int8 \
              --gpu-memory-utilization 0.9 \
              --async-scheduling \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
              --additional-config '{
                "enable_flashcomm1": true,
                "enable_shared_expert_dp": true
              }' \
              ${SERVER_ROLE_ARGS:-} \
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
                        "kv_port": "36000",
                        "kv_connector_extra_config": {
                          "use_ascend_direct": true,
                          "prefill": {
                            "dp_size": 2,
                            "tp_size": 1,
                            "pcp_size": 8
                          },
                          "decode": {
                            "dp_size": 8,
                            "tp_size": 2,
                            "pcp_size": 1
                          }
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
              }' \
              --prefix-cache-retention-interval None
            ```

            **P0 wrapper** - save as `run_p0.sh` on P0:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE0_IP>"
            export NIC_NAME="<PREFILL_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--api-server-count 1"
            exec bash ./run_p.sh "$@"
            ```

            **P1 wrapper** - save as `run_p1.sh` on P1:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE1_IP>"
            export NIC_NAME="<PREFILL_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
            exec bash ./run_p.sh "$@"
            ```

            **Start the two Prefill ranks**:

            ```bash
            # P0
            python3 launch_online_dp.py \
              --template ./run_p0.sh \
              --dp-size 2 \
              --tp-size 1 \
              --pcp-size 8 \
              --dp-size-local 1 \
              --dp-rank-start 0 \
              --dp-address "<PREFILL_NODE0_IP>" \
              --dp-rpc-port 12321 \
              --vllm-start-port 9081

            # P1
            python3 launch_online_dp.py \
              --template ./run_p1.sh \
              --dp-size 2 \
              --tp-size 1 \
              --pcp-size 8 \
              --dp-size-local 1 \
              --dp-rank-start 1 \
              --dp-address "<PREFILL_NODE0_IP>" \
              --dp-rpc-port 12321 \
              --vllm-start-port 9082
            ```

            **Common Decode template** - save as `run_d.sh` on D0 and D1:

            ```bash
            #!/usr/bin/env bash
            # Usage: bash run_d.sh <visible_devices> <http_port> <dp_size> \
            #   <dp_rank> <dp_address> <rpc_port> <tp_size>

            : "${LOCAL_IP:?Set LOCAL_IP in the D0 or D1 wrapper}"
            : "${NIC_NAME:?Set NIC_NAME in the D0 or D1 wrapper}"
            : "${MODEL_PATH:?Set MODEL_PATH in the D0 or D1 wrapper}"

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export VLLM_HOST_IP="$LOCAL_IP"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
            export HCCL_EXEC_TIMEOUT=3600
            export HCCL_CONNECT_TIMEOUT=1200
            export VLLM_RPC_TIMEOUT=3600000
            export HCCL_INTRA_ROCE_ENABLE=1
            export OMP_PROC_BIND=false
            export OMP_NUM_THREADS=10
            # Reserve disjoint HCCL port ranges per DP rank so multiple engines on
            # one node never share host/NPU socket ports.
            export HCCL_HOST_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
            export HCCL_NPU_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
            export PYTHONHASHSEED=0
            export PYTHONPATH="/usr/local/python3.12.13/lib/python3.12/site-packages:${PYTHONPATH:-}"

            exec vllm serve "$MODEL_PATH" \
              --device-ids "$1" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-rank "$4" \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --enable-expert-parallel \
              --enable-chunked-prefill \
              --enable-prefix-caching \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-model-len 1048576 \
              --max-num-seqs 40 \
              --max-num-batched-tokens 240 \
              --trust-remote-code \
              --quantization ascend \
              --kv-cache-dtype int8 \
              --attention-config.indexer_kv_dtype int8 \
              --gpu-memory-utilization 0.92 \
              --async-scheduling \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
              --additional-config '{
                "enable_shared_expert_dp": true,
                "scheduler_config": {
                  "recompute_scheduler_enable": true
                },
                "enable_flashcomm1": false,
                "ascend_compilation_config": {
                  "enable_npugraph_ex": true,
                  "enable_static_kernel": false,
                  "enable_super_kernel": false
                }
              }' \
              --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "engine_id": "1",
                "kv_port": "30100",
                "kv_connector_extra_config": {
                  "use_ascend_direct": true,
                  "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
                  "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
                }
              }' \
              --prefix-cache-retention-interval None
            ```

            **D0 wrapper** - save as `run_d0.sh` on D0:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE0_IP>"
            export NIC_NAME="<DECODE_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **D1 wrapper** - save as `run_d1.sh` on D1:

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE1_IP>"
            export NIC_NAME="<DECODE_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **Start the Decode ranks**:

            ```bash
            # D0
            python3 launch_online_dp.py \
              --template ./run_d0.sh \
              --dp-size 8 \
              --tp-size 2 \
              --dp-size-local 4 \
              --dp-rank-start 0 \
              --dp-address "<DECODE_NODE0_IP>" \
              --vllm-start-port 9900

            # D1
            python3 launch_online_dp.py \
              --template ./run_d1.sh \
              --dp-size 8 \
              --tp-size 2 \
              --dp-size-local 4 \
              --dp-rank-start 4 \
              --dp-address "<DECODE_NODE0_IP>" \
              --vllm-start-port 9900
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            #!/usr/bin/env bash

            P0_IP="${P0_IP:-<PREFILL_NODE0_IP>}"
            D0_IP="${D0_IP:-<DECODE_NODE0_IP>}"
            D1_IP="${D1_IP:-<DECODE_NODE1_IP>}"

            unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
            python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
              --host 0.0.0.0 \
              --port 8081 \
              --prefiller-hosts "$P0_IP" \
              --prefiller-ports 9081 \
              --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
              --decoder-ports 9900 9901 9902 9903 9900 9901 9902 9903
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8081`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8081
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        === "vLLM-Ascend 0.35.0rc1"

            <span id="a2-glm-5-3-flash-0-35-0rc1"></span>

            Deploy [`GLM-5.3-Flash-w4a8`](https://www.modelscope.cn/models/macdoor/GLM-5.3-Flash-w4a8) with UCM on a single Atlas 800 A2 node (8 cards, TP8). This checkpoint is an Ascend 910B-oriented W4A8 quantization of GLM-5.3-Flash. The Connector v1 recipe below has been validated on **vLLM-Ascend nightly v0.35.0rc** with **UCM `develop` built from source**; Connector v2 configuration is also listed below, though this validation covered Connector v1 only.

            ## 1. Start the Docker container

            The validated setup starts from a standard vLLM-Ascend nightly v0.35.0rc container and builds UCM from the official `develop` source inside the container. Set `MODEL_PATH` to the local W4A8 checkpoint directory, `UCM_SOURCE` to a local UCM source checkout, and `IMAGE` to the full vLLM-Ascend nightly v0.35.0rc image reference for Atlas 800 A2. Run on the **host**:

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w4a8
            export UCM_SOURCE=/path/to/unified-cache-management
            export IMAGE='<full vLLM-Ascend nightly v0.35.0rc image reference for Atlas 800 A2>'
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
                -v "$UCM_SOURCE:/workspace/unified-cache-management" \
                -v /data/ucm:/data/ucm \
                -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
                -e ENABLE_UCM_PATCH=1 \
                -e UCM_LOG_PATH=/data/ucm/log \
                --workdir /workspace \
                --entrypoint /bin/bash \
                "$IMAGE"
            ```

            Then build and install UCM from source **inside the container**:

            ```bash
            cd /workspace/unified-cache-management
            export PLATFORM=ascend
            python -m pip install -v -e . --no-build-isolation
            python -c 'import ucm; print(ucm.__file__)'
            ```

            `PLATFORM=ascend` selects the Atlas A2 build target. Use a UCM `develop` revision that includes the hybrid linear-attention connector. See [Build and Install UCM from Source](../../../../developer-guide/build_from_source.md) for build dependencies and network requirements. The editable install lasts for the lifetime of the container; cached KV data under `/data/ucm` persists independently on the host.

            ## 2. Configure UCM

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

            - `Cache|Posix` transfers KV data through host memory and persists it to `/data/ucm/cache`.
            - `posix_capacity_gb: 10240` sets the filesystem capacity (GiB) available to UCM; garbage collection is expected to start when KV cache usage reaches roughly 70%.
            - `posix_io_engine: "psync"` selects the synchronous I/O engine; Connector v1 uses `posix_data_trans_concurrency: 32` to limit concurrent transfer tasks, while Connector v2 uses `cache_buffer_capacity_gb: 128` to set host-memory cache capacity (GiB).

            !!! note "Size `posix_capacity_gb` to your actual filesystem"
                `posix_capacity_gb` must fit inside the available POSIX filesystem while remaining large enough for UCM garbage collection. During validation of this checkpoint at `--max-model-len 65536`, `128` GiB was rejected with `Minimum recommended: 479GB`; reserving `1024` GiB on a 2 TiB filesystem worked. The example value `10240` GiB assumes that much actual usable space—do not copy it verbatim onto a smaller disk.

            See [Configuration Parameters](../../../../reference/config-parameters.md) for parameter definitions.

            ## 3. Start the online service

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

            ## 4. Call the API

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

            **Verification notes**

            The Connector v1 recipe above was verified end-to-end on a single Atlas 800 A2 node (8×Ascend 910B3, 64 GiB HBM per NPU) with vLLM-Ascend nightly v0.35.0rc and UCM `develop` commit `73d05e0255a99caf8f117a09089b86b3b28ca07a`:

            - A cold 6297-token prompt returned HTTP 200 with no HBM or external cache hits; UCM then asynchronously persisted 9 logical blocks (396 shards) to Posix, increasing `save_bytes_total` by 253,460,480 bytes.
            - After terminating all vLLM processes with `SIGKILL` while keeping the same external cache directory and restarting the server, replaying the identical prompt returned HTTP 200. `ucm_hit_tokens_total` increased by 5760 (91.47% of 6297), `posix_s2h_bytes_total` increased by 264,601,600 bytes, and `cache_posix_load_success_shards_total` increased by 915; the final answer matched the cold run.
            - UCM metrics are exposed at `/metrics`. These figures document one functional cache-reuse check and do not represent a performance benchmark or full evaluation. While the final answer matched under this launch configuration, free-form reasoning traces are not guaranteed to be bitwise identical across restarts.

            !!! note "Observed behavior on v0.35 nightly"
                UCM may log that no version-specific patch list exists for vLLM 0.35.0 and may normalize the `vllm-ascend` package metadata differently from the source revision. On this stack, UCM still initialized `UCMHybridLinearAttentionLayerWiseConnector` and completed external cache reuse as reported above. When HugeTLB memory is unavailable, UCM falls back to base pages with non-fatal warnings; ensure the container has sufficient host memory for the shared cache buffer.

        The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 3.2 requests go through the proxy at `<PROXY_IP>:8081`.

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
        | `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
        | `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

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

        ## 1. Start the Docker container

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

        ## 4. Call the API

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

        <span id="a3-glm-5-3-flash-w8a8"></span>

        Deploy [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800I A3. Step 3 lists the launch command per vLLM-Ascend version (0.30.0, 0.32.0rc1, 0.34.0rc1); pick the tab that matches your image.

        === "vLLM-Ascend 0.30.0"

            <span id="a3-glm-5-3-flash-w8a8-0-30-0"></span>

            Official tutorial: [vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory and copy the A3-compatible **UCM image** reference for vLLM-Ascend 0.30.0 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host** of every node (1 node for 3.1, 2 nodes for 3.2):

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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Single A3 node with TP16. Run **inside the container**.

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info


            export VLLM_USE_V2_MODEL_RUNNER=0
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

            export HCCL_OP_EXPANSION_MODE="AIV"
            export HCCL_BUFFSIZE=1024

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port 7800 \
              --max-model-len 1048576 \
              --data-parallel-size 1 \
              --tensor-parallel-size 16 \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-num-seqs 32 \
              --max-num-batched-tokens 8192 \
              --trust-remote-code \
              --quantization ascend \
              --kv-cache-dtype int8 \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --gpu-memory-utilization 0.92 \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --additional-config '{"multistream_overlap_shared_expert": true}' \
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

            **3.2 PD Disaggregation**

            Two A3 nodes: Prefill DP2/TP8 and Decode DP4/TP4. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Prefill template** - save as `run_p.sh` on the Prefill node:

            ```bash
            #!/usr/bin/env bash
            # Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
            #   <dp_rank> <dp_address> <rpc_port> <tp_size>

            # This A3 series supernode uses HCCS; its device RoCE ports are down.
            export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
            export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'

            LOCAL_IP="<PREFILL_NODE_IP>"
            NIC_NAME="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=0
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            exec vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-rank "$4" \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-num-seqs 64 \
              --max-model-len 1048576 \
              --max-num-batched-tokens 4096 \
              --trust-remote-code \
              --quantization ascend \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --gpu-memory-utilization 0.92 \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --kv-cache-dtype int8 \
              --prefix-cache-retention-interval None \
              --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}' \
              --additional-config '{
                "enable_flashcomm1": true,
                "enable_dsa_cp": true,
                "enable_prefill_mc2": true,
                "enable_fused_mc2": 1,
                "enable_shared_expert_dp": true,
                "multistream_overlap_shared_expert": false
              }' \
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
                        "kv_port": "36680"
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

            **Start the Prefill engine**:

            ```bash
            python launch_online_dp.py \
              --template ./run_p.sh \
              --dp-size 2 \
              --tp-size 8 \
              --dp-address "<PREFILL_NODE_IP>" \
              --vllm-start-port 9081
            ```

            **Decode template** - save as `run_d.sh` on the Decode node:

            ```bash
            #!/usr/bin/env bash
            # Usage is the same as run_p.sh.

            # This A3 series supernode uses HCCS; its device RoCE ports are down.
            export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
            export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'

            LOCAL_IP="<DECODE_NODE_IP>"
            NIC_NAME="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=0
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export ASCEND_RT_VISIBLE_DEVICES="$1"

            exec vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-rank "$4" \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-num-seqs 32 \
              --max-model-len 1048576 \
              --max-num-batched-tokens 192 \
              --trust-remote-code \
              --quantization ascend \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --gpu-memory-utilization 0.92 \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --kv-cache-dtype int8 \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
              --additional-config '{
                "multistream_overlap_shared_expert": true,
                "recompute_scheduler_enable": true,
                "enable_shared_expert_dp": true,
                "enable_flashcomm1": true
              }' \
              --kv-transfer-config \
              '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "engine_id": "1", "kv_port": "36580"}'
            ```

            **Start the Decode engines**:

            ```bash
            python launch_online_dp.py \
              --template ./run_d.sh \
              --dp-size 4 \
              --tp-size 4 \
              --dp-address "<DECODE_NODE_IP>" \
              --vllm-start-port 9900
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            #!/usr/bin/env bash

            P_IP="${P_IP:-<PREFILL_NODE_IP>}"
            P_N=${P_N:-2}
            P_PORT0=${P_PORT0:-9081}
            D_IP="${D_IP:-<DECODE_NODE_IP>}"
            D_N=${D_N:-4}
            D_PORT0=${D_PORT0:-9900}

            unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
            python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
              --host 0.0.0.0 \
              --port 8081 \
              --prefiller-hosts $(printf "$P_IP %.0s" $(seq 1 "$P_N")) \
              --prefiller-ports $(seq "$P_PORT0" $((P_PORT0 + P_N - 1))) \
              --decoder-hosts $(printf "$D_IP %.0s" $(seq 1 "$D_N")) \
              --decoder-ports $(seq "$D_PORT0" $((D_PORT0 + D_N - 1)))
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8081`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8081
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        === "vLLM-Ascend 0.32.0rc1"

            <span id="a3-glm-5-3-flash-w8a8-0-32-0rc1"></span>

            Official tutorial: [vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory and copy the A3-compatible **UCM image** reference for vLLM-Ascend 0.32.0rc1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host** of every node (1 node for 3.1, 2 nodes for 3.2):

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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Single A3 node with TP16. Run **inside the container**.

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
              --max-model-len 1048576 \
              --data-parallel-size 1 \
              --tensor-parallel-size 16 \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-num-seqs 32 \
              --max-num-batched-tokens 8192 \
              --trust-remote-code \
              --quantization ascend \
              --kv-cache-dtype int8 \
              --attention-config.indexer_kv_dtype int8 \
              --mamba-ssm-cache-dtype bfloat16 \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --gpu-memory-utilization 0.92 \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --additional-config '{"multistream_overlap_shared_expert": true}' \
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

            **3.2 PD Disaggregation**

            Two A3 nodes: Prefill DP2/TP1/PCP8 and Decode DP8/TP2. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Prefill template** - save as `run_p.sh` on the Prefill node:

            ```bash
            #!/usr/bin/env bash
            # Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
            #   <dp_rank> <dp_address> <rpc_port> <tp_size> <pcp_size>

            # This A3 series supernode uses HCCS; its device RoCE ports are down.
            export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

            LOCAL_IP="<PREFILL_NODE_IP>"
            NIC_NAME="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            exec vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-rank "$4" \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --prefill-context-parallel-size "$8" \
              --enable-expert-parallel \
              --enable-eplb \
              --eplb-config '{"window_size":3000,"step_interval":3000,"num_redundant_experts":0,"use_async":true,"policy":"stair","communicator":"hixl"}' \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-num-seqs 32 \
              --max-model-len 1048576 \
              --max-num-batched-tokens 16384 \
              --trust-remote-code \
              --quantization ascend \
              --limit-mm-per-prompt '{"image":1}' \
              --gpu-memory-utilization 0.92 \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --kv-cache-dtype int8 \
              --attention-config.indexer_kv_dtype int8 \
              --prefix-cache-retention-interval None \
              --enforce-eager \
              --use-replayssm \
              --mamba-ssm-cache-dtype bfloat16 \
              --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
              --additional-config '{"enable_shared_expert_dp": true,"enable_fused_mc2":2}' \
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
                        "kv_port": "36680"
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

            **Start the Prefill engine**:

            ```bash
            python launch_online_dp.py \
              --template ./run_p.sh \
              --dp-size 2 \
              --tp-size 1 \
              --pcp-size 8 \
              --dp-address "<PREFILL_NODE_IP>" \
              --vllm-start-port 9081
            ```

            **Decode template** - save as `run_d.sh` on the Decode node:

            ```bash
            #!/usr/bin/env bash
            # Usage is the same as run_p.sh.

            # This A3 series supernode uses HCCS; its device RoCE ports are down.
            export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

            LOCAL_IP="<DECODE_NODE_IP>"
            NIC_NAME="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

            export HCCL_IF_IP="$LOCAL_IP"
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export ASCEND_RT_VISIBLE_DEVICES="$1"

            exec vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-rank "$4" \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-num-seqs 40 \
              --max-model-len 1048576 \
              --max-num-batched-tokens 240 \
              --trust-remote-code \
              --quantization ascend \
              --limit-mm-per-prompt '{"image":1}' \
              --gpu-memory-utilization 0.92 \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --kv-cache-dtype int8 \
              --attention-config.indexer_kv_dtype int8 \
              --use-replayssm \
              --mamba-ssm-cache-dtype bfloat16 \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
              --additional-config '{
                "multistream_overlap_shared_expert": true,
                "scheduler_config": {"recompute_scheduler_enable": true},
                "enable_shared_expert_dp": true,
                "enable_flashcomm1": true
              }' \
              --kv-transfer-config \
              '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "engine_id": "1", "kv_port": "36580"}'
            ```

            **Start the Decode engines**:

            ```bash
            python launch_online_dp.py \
              --template ./run_d.sh \
              --dp-size 8 \
              --tp-size 2 \
              --dp-address "<DECODE_NODE_IP>" \
              --vllm-start-port 9900
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            #!/usr/bin/env bash

            P_IP="${P_IP:-<PREFILL_NODE_IP>}"
            P_N=${P_N:-2}
            P_PORT0=${P_PORT0:-9081}
            D_IP="${D_IP:-<DECODE_NODE_IP>}"
            D_N=${D_N:-8}
            D_PORT0=${D_PORT0:-9900}

            unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
            python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
              --host 0.0.0.0 \
              --port 8081 \
              --prefiller-hosts $(printf "$P_IP %.0s" $(seq 1 "$P_N")) \
              --prefiller-ports $(seq "$P_PORT0" $((P_PORT0 + P_N - 1))) \
              --decoder-hosts $(printf "$D_IP %.0s" $(seq 1 "$D_N")) \
              --decoder-ports $(seq "$D_PORT0" $((D_PORT0 + D_N - 1)))
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8081`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8081
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        === "vLLM-Ascend 0.34.0rc1"

            <span id="a3-glm-5-3-flash-w8a8-0-34-0rc1"></span>

            Official tutorial: [vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory and copy the A3-compatible **UCM image** reference for vLLM-Ascend 0.34.0rc1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host** of every node (1 node for 3.1, 2 nodes for 3.2):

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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Single A3 node with TP16. Run **inside the container**.

            ```bash
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info


            export VLLM_USE_V2_MODEL_RUNNER=1
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

            export HCCL_OP_EXPANSION_MODE="AIV"
            export HCCL_BUFFSIZE=1024

            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port 7800 \
              --max-model-len 1048576 \
              --data-parallel-size 1 \
              --tensor-parallel-size 16 \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-num-seqs 32 \
              --max-num-batched-tokens 8192 \
              --trust-remote-code \
              --quantization ascend \
              --kv-cache-dtype int8 \
              --mamba-ssm-cache-dtype bfloat16 \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --gpu-memory-utilization 0.92 \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --additional-config '{"multistream_overlap_shared_expert": true}' \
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

            **3.2 PD Disaggregation**

            Two A3 nodes: Prefill DP1/TP1/PCP16 and Decode DP16/TP1. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Prefill template** - save as `run_p.sh` on the Prefill node:

            ```bash
            #!/usr/bin/env bash
            # Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
            #   <dp_rank> <dp_address> <rpc_port> <tp_size>

            # This A3 series supernode uses HCCS; its device RoCE ports are down.
            export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

            LOCAL_IP="<PREFILL_NODE_IP>"
            NIC_NAME="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

            export HCCL_IF_IP="$LOCAL_IP"
            export VLLM_USE_FASTOKENS=1
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export VLLM_HOST_IP="$LOCAL_IP"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export PYTHONHASHSEED=0
            export ACL_OP_INIT_MODE=1
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            exec vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-rank "$4" \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --api-server-count 1 \
              --prefill-context-parallel-size 16 \
              --enable-expert-parallel \
              --enable-eplb \
              --eplb-config '{"window_size":300,"step_interval":300,"num_redundant_experts":0,"use_async":true,"policy":"stair","communicator":"hixl"}' \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-num-seqs 64 \
              --max-model-len 1048576 \
              --max-num-batched-tokens 16384 \
              --trust-remote-code \
              --quantization ascend \
              --limit-mm-per-prompt '{"image":7,"video":0}' \
              --gpu-memory-utilization 0.92 \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --kv-cache-dtype int8 \
              --prefix-cache-retention-interval None \
              --enforce-eager \
              --use-replayssm \
              --enable-prefix-caching \
              --mamba-ssm-cache-dtype bfloat16 \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
              --additional-config '{"enable_shared_expert_dp": true,"enable_fused_mc2":2}' \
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
                        "kv_port": "36680"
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

            **Start the Prefill engine**:

            ```bash
            python3 launch_online_dp.py \
              --template ./run_p.sh \
              --dp-size 1 \
              --tp-size 1 \
              --pcp-size 16 \
              --dp-address "<PREFILL_NODE_IP>" \
              --vllm-start-port 9081
            ```

            **Decode template** - save as `run_d.sh` on the Decode node:

            ```bash
            #!/usr/bin/env bash
            # Usage is the same as run_p.sh.

            # This A3 series supernode uses HCCS; its device RoCE ports are down.
            export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

            LOCAL_IP="<DECODE_NODE_IP>"
            NIC_NAME="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

            export HCCL_IF_IP="$LOCAL_IP"
            export VLLM_USE_FASTOKENS=1
            export GLOO_SOCKET_IFNAME="$NIC_NAME"
            export TP_SOCKET_IFNAME="$NIC_NAME"
            export HCCL_SOCKET_IFNAME="$NIC_NAME"
            export VLLM_HOST_IP="$LOCAL_IP"
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_OP_EXPANSION_MODE=AIV
            export HCCL_BUFFSIZE=1024
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export PYTHONHASHSEED=0
            export ACL_OP_INIT_MODE=1

            exec vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port "$2" \
              --data-parallel-size "$3" \
              --data-parallel-rank "$4" \
              --data-parallel-address "$5" \
              --data-parallel-rpc-port "$6" \
              --tensor-parallel-size "$7" \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --max-num-seqs 40 \
              --max-model-len 1048576 \
              --max-num-batched-tokens 240 \
              --trust-remote-code \
              --quantization ascend \
              --limit-mm-per-prompt '{"image":7,"video":0}' \
              --gpu-memory-utilization 0.92 \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --kv-cache-dtype int8 \
              --use-replayssm \
              --enable-prefix-caching \
              --mamba-ssm-cache-dtype bfloat16 \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
              --additional-config '{
                "multistream_overlap_shared_expert": false,
                "scheduler_config": {"recompute_scheduler_enable": true},
                "enable_shared_expert_dp": true,
                "enable_flashcomm1": false,
                "enable_fused_mc2": 2,
                "finegrained_tp_config": {"qkv_iproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":1},
                "ascend_compilation_config": {"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}
              }' \
              --kv-transfer-config \
              '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "engine_id": "1", "kv_port": "36580"}'
            ```

            **Start the Decode engines**:

            ```bash
            python3 launch_online_dp.py \
              --template ./run_d.sh \
              --dp-size 16 \
              --tp-size 1 \
              --dp-address "<DECODE_NODE_IP>" \
              --vllm-start-port 9900
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            #!/usr/bin/env bash

            P_IP="${P_IP:-<PREFILL_NODE_IP>}"
            P_N=${P_N:-1}
            P_PORT0=${P_PORT0:-9081}
            D_IP="${D_IP:-<DECODE_NODE_IP>}"
            D_N=${D_N:-16}
            D_PORT0=${D_PORT0:-9900}

            unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
            python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
              --host 0.0.0.0 \
              --port 8081 \
              --prefiller-hosts $(printf "$P_IP %.0s" $(seq 1 "$P_N")) \
              --prefiller-ports $(seq "$P_PORT0" $((P_PORT0 + P_N - 1))) \
              --decoder-hosts $(printf "$D_IP %.0s" $(seq 1 "$D_N")) \
              --decoder-ports $(seq "$D_PORT0" $((D_PORT0 + D_N - 1)))
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8081`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8081
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 3.2 requests go through the proxy at `<PROXY_IP>:8081`.

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
        | `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
        | `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |
=== "A5"

    === "GLM-5.3-w4a4c8-mxfp4"

        === "v0.35.0rc1"

            <span id="a5-glm-5-3-w4a4c8-mxfp4-v0350rc1"></span>

            Deploy `GLM-5.3-w4a4c8-mxfp4` on a single Ascend A5 host (eight 950PR or 950DT devices) using TP8 + EP. The service name is `glm`.

            ## 1. Start the Docker container

            On a host with Ascend Docker Runtime, set `MODEL_PATH` to the local weights directory and `IMAGE` to an A5 image containing UCM and vLLM-Ascend v0.35.0rc1.

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-w4a4c8-mxfp4
            export IMAGE='<A5 UCM image with vLLM-Ascend v0.35.0rc1>'
            export CONTAINER_NAME=a5-glm-5-3-w4a4c8-mxfp4-v0350rc1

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
                -v "$MODEL_PATH:/share/models/GLM-5.3-w4a4c8-mxfp4:ro" \
                -v /data/ucm:/data/ucm \
                -e ENABLE_UCM_PATCH=1 \
                -e UCM_LOG_PATH=/data/ucm/log \
                --workdir /workspace \
                --entrypoint /bin/bash \
                "$IMAGE"
            ```

            ## 2. Configure UCM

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

            ## 3. Launch the service

            Run the following command in the same container.

            ```bash
            LOG_FILE="/workspace/vllm_glm53_$(date +%Y%m%d_%H%M%S).log"

            export ENABLE_UCM_PATCH=1
            export VLLM_SERVER_DEV_MODE=1
            export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
            export HCCL_OP_EXPANSION_MODE="AIV"
            export HCCL_BUFFSIZE=400
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export TASK_QUEUE_ENABLE=1
            export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
            export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1

            vllm serve /share/models/GLM-5.3-w4a4c8-mxfp4 \
              --host 0.0.0.0 \
              --port 8000 \
              --served-model-name glm \
              --trust-remote-code \
              --tokenizer-mode auto \
              --quantization ascend \
              --kv-cache-dtype fp8 \
              --attention-config '{"indexer_kv_dtype":"fp8"}' \
              --gpu-memory-utilization 0.9 \
              --enable-prefix-caching \
              --max-model-len 135000 \
              --max-num-batched-tokens 16384 \
              --max-num-seqs 20 \
              --api-server-count 1 \
              --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"multistream_overlap_shared_expert":true}' \
              --enable-expert-parallel \
              --tensor-parallel-size 8 \
              --tool-call-parser glm47 \
              --enable-auto-tool-choice \
              --reasoning-parser glm47 \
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

            ## 4. Call the API

            Once the service is ready, open another terminal on the host to check its health and send a request.

            ```bash
            curl --fail http://127.0.0.1:8000/health
            curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
                -H 'Content-Type: application/json' \
                -d '{
                    "model": "glm",
                    "messages": [{"role": "user", "content": "Explain KV cache reuse."}],
                    "max_completion_tokens": 1024,
                    "temperature": 0
                }'
            ```

            Expect a response containing `choices`. Follow [Verify external cache](../../../observability/verify-cache.md) to check UCM hits.

    === "GLM-5.3-Flash-w8a8-mxfp8"

        <span id="950dt-glm-5-3-flash-w8a8-mxfp8"></span>

        Deploy [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

        === "vLLM-Ascend 0.30.0"

            <span id="950dt-glm-5-3-flash-w8a8-mxfp8-0-30-0"></span>

            Official tutorial: [vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory. The [Quickstart](../../../quick_start/index.md#vllm-ascend) selector does not list A5, so `IMAGE` uses the A5 **UCM image** published with UCM v0.11.0rc1 (vLLM-Ascend 0.30.0). Run on the **host** of every node (1 node for 3.1, 2 nodes for 3.2):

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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Single 950DT node with TP8. Run **inside the container**.

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info


            export VLLM_USE_V2_MODEL_RUNNER=0
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=1024

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port 7800 \
              --data-parallel-size 1 \
              --tensor-parallel-size 8 \
              --enable-expert-parallel \
              --seed 1024 \
              --quantization ascend \
              --kv-cache-dtype fp8 \
              --served-model-name glm \
              --max-num-seqs 32 \
              --max-model-len 132096 \
              --max-num-batched-tokens 8192 \
              --trust-remote-code \
              --gpu-memory-utilization 0.9 \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1,2,4,8,16,32,64,96,128]}' \
              --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}' \
                --kv-transfer-config '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                      "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                    }
                }'
            ```

            **3.2 PD Disaggregation**

            Two 950DT nodes, 1P1D: Prefill DP1/TP8 and Decode DP8/TP1. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Prefill template** - save as `run_dp_template.sh` on the Prefill node:

            ```bash
            #!/usr/bin/env bash

            local_ip="<P0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

            export HCCL_IF_IP=$local_ip
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=3072
            export HCCL_OP_EXPANSION_MODE="AIV"
            export ASCEND_RT_VISIBLE_DEVICES=$1
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --kv-cache-dtype fp8 \
              --max-num-seqs 256 \
              --max-model-len 133120 \
              --max-num-batched-tokens 24576 \
              --trust-remote-code \
              --quantization ascend \
              --tool-call-parser glm47 \
              --enable-auto-tool-choice \
              --reasoning-parser glm47 \
              --enable-prefix-caching \
              --limit-mm-per-prompt '{"image": 1, "video": 0}' \
              --gpu-memory-utilization 0.9 \
              --compilation-config '{"cudagraph_capture_sizes":[1, 2, 4, 8, 16, 32, 64, 128, 256, 512]}' \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
              --additional-config '{
                "enable_cpu_binding": true,
                "enable_flashcomm1": true,
                "enable_dsa_cp": true,
                "enable_fused_mc2": 0,
                "enable_shared_expert_dp": true,
                "multistream_overlap_shared_expert": true
              }' \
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
                          "prefill": {
                            "dp_size": 1,
                            "tp_size": 8
                          },
                          "decode": {
                            "dp_size": 8,
                            "tp_size": 1
                          }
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

            **Decode template** - save as `run_dp_template.sh` on the Decode node:

            ```bash
            #!/usr/bin/env bash

            local_ip="<D0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

            export HCCL_IF_IP=$local_ip
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=1024
            export HCCL_OP_EXPANSION_MODE="AIV"
            export ASCEND_RT_VISIBLE_DEVICES=$1

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --kv-cache-dtype fp8 \
              --max-num-seqs 30 \
              --max-model-len 133120 \
              --max-num-batched-tokens 120 \
              --trust-remote-code \
              --quantization ascend \
              --tool-call-parser glm47 \
              --enable-auto-tool-choice \
              --reasoning-parser glm47 \
              --enable-prefix-caching \
              --limit-mm-per-prompt '{"image": 1, "video": 0}' \
              --gpu-memory-utilization 0.95 \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
              --additional-config '{
                "enable_shared_expert_dp": true,
                "multistream_overlap_shared_expert": true,
                "recompute_scheduler_enable": true
              }' \
              --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "engine_id": "1",
                "kv_port": "30800",
                "kv_connector_extra_config": {
                  "prefill": {"dp_size": 1, "tp_size": 8},
                  "decode": {"dp_size": 8, "tp_size": 1}
                }
              }'
            ```

            **Start the engines** - run on the Prefill node, then on the Decode node:

            ```bash
            P0_IP="<P0_IP>"
            python launch_online_dp.py --template ./run_dp_template.sh \
                --dp-size 1 --tp-size 8 --dp-size-local 1 \
                --dp-rank-start 0 --dp-address "$P0_IP" --dp-rpc-port 12325 \
                --vllm-start-port 8000
            ```

            ```bash
            D0_IP="<D0_IP>"
            python launch_online_dp.py --template ./run_dp_template.sh \
                --dp-size 8 --tp-size 1 --dp-size-local 8 \
                --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 12325 \
                --vllm-start-port 8000
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            P0_IP="<P0_IP>"
            D0_IP="<D0_IP>"

            python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
                --host 0.0.0.0 --port 8000 \
                --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
                --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                    "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8000`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8000
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        === "vLLM-Ascend 0.32.0rc1"

            <span id="950dt-glm-5-3-flash-w8a8-mxfp8-0-32-0rc1"></span>

            Official tutorial: [vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory. The [Quickstart](../../../quick_start/index.md#vllm-ascend) selector does not list A5, so set `IMAGE` to the A5 **UCM image** built on vLLM-Ascend 0.32.0rc1 (`docker.io/unifiedcachemanager/vllm-ascend:0.32.0rc1-a5-ucm-<ucm-version>`); if none is published yet, start the official A5 image of that version and [install UCM inside the container](../../../quick_start/index.md#vllm-ascend-wheel). Run on the **host** of every node (1 node for 3.1, 2 nodes for 3.2):

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
            export IMAGE='<A5 UCM image for vLLM-Ascend 0.32.0rc1>'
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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Single 950DT node with TP8. Run **inside the container**.

            ```bash
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
            export VLLM_USE_V2_MODEL_RUNNER=1
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=1024

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port 7800 \
              --data-parallel-size 1 \
              --tensor-parallel-size 8 \
              --enable-expert-parallel \
              --seed 1024 \
              --quantization ascend \
              --kv-cache-dtype fp8 \
              --attention-config.indexer_kv_dtype fp8 \
              --served-model-name glm \
              --max-num-seqs 32 \
              --max-model-len 133120 \
              --max-num-batched-tokens 8192 \
              --trust-remote-code \
              --gpu-memory-utilization 0.9 \
              --enable-prefix-caching \
              --enable-chunked-prefill \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
                --kv-transfer-config '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                      "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                    }
                }'
            ```

            **3.2 PD Disaggregation**

            Two 950DT nodes, 1P1D: Prefill TP1/PCP8/DP1 and Decode TP1/PCP1/DP8. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Prefill template** - save as `run_dp_template.sh` on the Prefill node:

            ```bash
            #!/usr/bin/env bash

            local_ip="<P0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_IF_IP=$local_ip
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=2048
            export HCCL_OP_EXPANSION_MODE="AIV"
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export PYTHONHASHSEED=0
            export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            vllm serve "$MODEL_PATH" \
              --allowed-local-media-path / \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
              --prefill-context-parallel-size $8 \
              --enable-expert-parallel \
              --seed 1024 \
              --served-model-name glm \
              --safetensors-load-strategy prefetch \
              --kv-cache-dtype fp8 \
              --attention-config.indexer_kv_dtype fp8 \
              --max-num-seqs 128 \
              --max-model-len 1048576 \
              --max-num-batched-tokens 32768 \
              --trust-remote-code \
              --quantization ascend \
              --tool-call-parser glm47 \
              --enable-auto-tool-choice \
              --reasoning-parser glm47 \
              --enable-prefix-caching \
              --limit-mm-per-prompt '{"video": 0}' \
              --gpu-memory-utilization 0.95 \
              --enforce-eager \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
              --additional-config '{
                "enable_cpu_binding": true,
                "enable_flashcomm1": false,
                "enable_fused_mc2": 0,
                "enable_shared_expert_dp": false,
                "multistream_overlap_shared_expert": false
              }' \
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
                        "kv_port": "30000",
                        "kv_connector_extra_config": {
                          "prefill": {
                            "dp_size": 1,
                            "tp_size": 1,
                            "pcp_size": 8
                          },
                          "decode": {
                            "dp_size": 8,
                            "tp_size": 1,
                            "pcp_size": 1
                          }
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

            **Decode template** - save as `run_dp_template.sh` on the Decode node:

            ```bash
            #!/usr/bin/env bash

            local_ip="<D0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_IF_IP=$local_ip
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=1024
            export HCCL_OP_EXPANSION_MODE="AIV"
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export PYTHONHASHSEED=0
            export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

            vllm serve "$MODEL_PATH" \
              --allowed-local-media-path / \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
              --prefill-context-parallel-size $8 \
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
              --limit-mm-per-prompt '{"video": 0}' \
              --gpu-memory-utilization 0.95 \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
              --additional-config '{
                "enable_fused_mc2": 2,
                "multistream_overlap_shared_expert": true,
                "scheduler_config": {"recompute_scheduler_enable": true},
                "ascend_compilation_config": {
                  "enable_npugraph_ex": true,
                  "enable_static_kernel": false,
                  "enable_super_kernel": false
                }
              }' \
              --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "engine_id": "1",
                "kv_port": "30800",
                "kv_connector_extra_config": {
                  "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
                  "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1},
                  "use_ascend_direct": true
                }
              }'
            ```

            **Start the engines** - run on the Prefill node, then on the Decode node:

            ```bash
            P0_IP="<P0_IP>"
            python launch_online_dp.py --template ./run_dp_template.sh \
                --dp-size 1 --tp-size 1 --pcp-size 8 --dp-size-local 1 \
                --dp-rank-start 0 --dp-address "$P0_IP" --dp-rpc-port 12325 \
                --vllm-start-port 8000
            ```

            ```bash
            D0_IP="<D0_IP>"
            python launch_online_dp.py --template ./run_dp_template.sh \
                --dp-size 8 --tp-size 1 --dp-size-local 8 \
                --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 12325 \
                --vllm-start-port 8000
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            P0_IP="<P0_IP>"
            D0_IP="<D0_IP>"

            python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
                --host 0.0.0.0 --port 8000 \
                --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
                --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                    "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8000`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8000
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        === "vLLM-Ascend 0.34.0rc1"

            <span id="950dt-glm-5-3-flash-w8a8-mxfp8-0-34-0rc1"></span>

            Official tutorial: [vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory. The [Quickstart](../../../quick_start/index.md#vllm-ascend) selector does not list A5, so set `IMAGE` to the A5 **UCM image** built on vLLM-Ascend 0.34.0rc1 (`docker.io/unifiedcachemanager/vllm-ascend:0.34.0rc1-a5-ucm-<ucm-version>`); if none is published yet, start the official A5 image of that version and [install UCM inside the container](../../../quick_start/index.md#vllm-ascend-wheel). Run on the **host** of every node (1 node for 3.1, 2 nodes for 3.2):

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
            export IMAGE='<A5 UCM image for vLLM-Ascend 0.34.0rc1>'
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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Single 950DT node with TP8. Run **inside the container**.

            ```bash
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
            export VLLM_USE_V2_MODEL_RUNNER=1
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=1024
            export HCCL_OP_EXPANSION_MODE="AIV"

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port 7800 \
              --data-parallel-size 1 \
              --tensor-parallel-size 8 \
              --enable-expert-parallel \
              --seed 1024 \
              --quantization ascend \
              --kv-cache-dtype fp8 \
              --attention-config.indexer_kv_dtype fp8 \
              --served-model-name glm \
              --max-num-seqs 32 \
              --max-model-len 133120 \
              --max-num-batched-tokens 8192 \
              --trust-remote-code \
              --gpu-memory-utilization 0.9 \
              --enable-prefix-caching \
              --enable-chunked-prefill \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
                --kv-transfer-config '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                      "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                    }
                }'
            ```

            **3.2 PD Disaggregation**

            Two 950DT nodes, 1P1D: Prefill TP1/PCP8/DP1 and Decode TP1/PCP1/DP8. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Prefill template** - save as `run_dp_template.sh` on the Prefill node:

            ```bash
            #!/usr/bin/env bash

            local_ip="<P0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_IF_IP=$local_ip
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=3072
            export HCCL_OP_EXPANSION_MODE="AIV"
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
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
              --additional-config '{
                "enable_cpu_binding": true,
                "enable_flashcomm1": true,
                "enable_fused_mc2": 2,
                "enable_shared_expert_dp": true
              }' \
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
                          "prefill": {
                            "dp_size": 1,
                            "tp_size": 1,
                            "pcp_size": 8
                          },
                          "decode": {
                            "dp_size": 8,
                            "tp_size": 1,
                            "pcp_size": 1
                          }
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

            **Decode template** - save as `run_dp_template.sh` on the Decode node:

            ```bash
            #!/usr/bin/env bash

            local_ip="<D0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_IF_IP=$local_ip
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=2048
            export HCCL_OP_EXPANSION_MODE="AIV"
            export ASCEND_RT_VISIBLE_DEVICES="$1"

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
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
              --additional-config '{
                "enable_fused_mc2": 0,
                "multistream_overlap_shared_expert": true,
                "scheduler_config": {"recompute_scheduler_enable": true},
                "ascend_compilation_config": {
                  "enable_npugraph_ex": true,
                  "enable_static_kernel": false,
                  "enable_super_kernel": false
                }
              }' \
              --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "engine_id": "1",
                "kv_port": "30800",
                "kv_connector_extra_config": {
                  "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
                  "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1}
                }
              }'
            ```

            **Start the engines** - run on the Prefill node, then on the Decode node:

            ```bash
            P0_IP="<P0_IP>"
            python3 launch_online_dp.py --template ./run_dp_template.sh \
                --dp-size 1 --tp-size 1 --pcp-size 8 --dp-size-local 1 \
                --dp-rank-start 0 --dp-address "$P0_IP" --dp-rpc-port 12325 \
                --vllm-start-port 8000
            ```

            ```bash
            D0_IP="<D0_IP>"
            python3 launch_online_dp.py --template ./run_dp_template.sh \
                --dp-size 8 --tp-size 1 --dp-size-local 8 \
                --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 12325 \
                --vllm-start-port 8000
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            P0_IP="<P0_IP>"
            D0_IP="<D0_IP>"

            python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
                --host 0.0.0.0 --port 8000 \
                --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
                --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                    "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8000`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8000
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        === "vLLM-Ascend 0.35.0rc1"

            <span id="950dt-glm-5-3-flash-w8a8-mxfp8-0-35-0rc1"></span>

            Official tutorial: [vLLM-Ascend 0.35.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. Start the Docker container

            Set `MODEL_PATH` to the local model directory. The [Quickstart](../../../quick_start/index.md#vllm-ascend) selector does not list A5, so set `IMAGE` to the A5 **UCM image** built on vLLM-Ascend 0.35.0rc1 (`docker.io/unifiedcachemanager/vllm-ascend:0.35.0rc1-a5-ucm-<ucm-version>`); if none is published yet, start the official A5 image of that version and [install UCM inside the container](../../../quick_start/index.md#vllm-ascend-wheel). Run on the **host** of every node (1 node for 3.1, 2 nodes for 3.2):

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
            export IMAGE='<A5 UCM image for vLLM-Ascend 0.35.0rc1>'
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

            Each tab follows the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 3.1 is the non-disaggregated deployment, 3.2 is PD disaggregation with UCM chained on the Prefill side only.

            **3.1 Mixed Prefill/Decode**

            Single 950DT node with TP8. Run **inside the container**.

            ```bash
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
            export VLLM_USE_V2_MODEL_RUNNER=1
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=1024
            export HCCL_OP_EXPANSION_MODE="AIV"

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port 7800 \
              --data-parallel-size 1 \
              --tensor-parallel-size 8 \
              --enable-expert-parallel \
              --seed 1024 \
              --quantization ascend \
              --kv-cache-dtype fp8 \
              --attention-config.indexer_kv_dtype fp8 \
              --served-model-name glm \
              --max-num-seqs 32 \
              --max-model-len 133120 \
              --max-num-batched-tokens 8192 \
              --trust-remote-code \
              --gpu-memory-utilization 0.9 \
              --enable-prefix-caching \
              --enable-chunked-prefill \
              --tool-call-parser glm47 \
              --reasoning-parser glm47 \
              --enable-auto-tool-choice \
              --limit-mm-per-prompt '{"image":1,"video":0}' \
              --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
              --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
                --kv-transfer-config '{
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                      "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                    }
                }'
            ```

            **3.2 PD Disaggregation**

            Two 950DT nodes, 1P1D: Prefill TP1/PCP8/DP1 and Decode TP1/PCP1/DP8. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

            **Prefill template** - save as `run_dp_template.sh` on the Prefill node:

            ```bash
            #!/usr/bin/env bash

            local_ip="<P0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_IF_IP=$local_ip
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=3072
            export HCCL_OP_EXPANSION_MODE="AIV"
            export ASCEND_RT_VISIBLE_DEVICES="$1"
            export ENABLE_UCM_PATCH=1
            export UCM_LOG_PATH=/data/ucm/log
            export UC_LOGGER_LEVEL=info

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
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
              --additional-config '{
                "enable_cpu_binding": true,
                "enable_flashcomm1": true,
                "enable_fused_mc2": 2,
                "enable_shared_expert_dp": true
              }' \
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
                          "prefill": {
                            "dp_size": 1,
                            "tp_size": 1,
                            "pcp_size": 8
                          },
                          "decode": {
                            "dp_size": 8,
                            "tp_size": 1,
                            "pcp_size": 1
                          }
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

            **Decode template** - save as `run_dp_template.sh` on the Decode node:

            ```bash
            #!/usr/bin/env bash

            local_ip="<D0_IP>"
            nic_name="<NETWORK_INTERFACE>"
            MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

            export VLLM_USE_V2_MODEL_RUNNER=1
            export HCCL_IF_IP=$local_ip
            export GLOO_SOCKET_IFNAME=$nic_name
            export TP_SOCKET_IFNAME=$nic_name
            export HCCL_SOCKET_IFNAME=$nic_name
            export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
            export HCCL_BUFFSIZE=2048
            export HCCL_OP_EXPANSION_MODE="AIV"
            export ASCEND_RT_VISIBLE_DEVICES="$1"

            vllm serve "$MODEL_PATH" \
              --host 0.0.0.0 \
              --port $2 \
              --data-parallel-size $3 \
              --data-parallel-rank $4 \
              --data-parallel-address $5 \
              --data-parallel-rpc-port $6 \
              --tensor-parallel-size $7 \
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
              --additional-config '{
                "enable_fused_mc2": 0,
                "multistream_overlap_shared_expert": true,
                "scheduler_config": {"recompute_scheduler_enable": true},
                "ascend_compilation_config": {
                  "enable_npugraph_ex": true,
                  "enable_static_kernel": false,
                  "enable_super_kernel": false
                }
              }' \
              --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer",
                "engine_id": "1",
                "kv_port": "30800",
                "kv_connector_extra_config": {
                  "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
                  "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1}
                }
              }'
            ```

            **Start the engines** - run on the Prefill node, then on the Decode node:

            ```bash
            P0_IP="<P0_IP>"
            python3 launch_online_dp.py --template ./run_dp_template.sh \
                --dp-size 1 --tp-size 1 --pcp-size 8 --dp-size-local 1 \
                --dp-rank-start 0 --dp-address "$P0_IP" --dp-rpc-port 12325 \
                --vllm-start-port 8000
            ```

            ```bash
            D0_IP="<D0_IP>"
            python3 launch_online_dp.py --template ./run_dp_template.sh \
                --dp-size 8 --tp-size 1 --dp-size-local 8 \
                --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 12325 \
                --vllm-start-port 8000
            ```

            **Start the proxy** - once every endpoint is healthy:

            ```bash
            P0_IP="<P0_IP>"
            D0_IP="<D0_IP>"

            python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
                --host 0.0.0.0 --port 8000 \
                --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
                --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                    "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
            ```

            ## 4. Call the API

            Once the service is ready, open a **second host terminal**. For 3.1 use the node API (`<NODE_IP>:7800`); for 3.2 use the proxy (`<PROXY_IP>:8000`):

            ```bash
            # 3.1: <NODE_IP>:7800    3.2: <PROXY_IP>:8000
            export SERVICE_URL="http://<HOST>:<PORT>"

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

        The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 3.2 requests go through the proxy at `<PROXY_IP>:8000`.

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
        | `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
        | `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        ## 5. Performance test data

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

        This section deploys GLM5.2 / GLM5.3 on A5 with prefill-decode disaggregation and UCM, covering two parallel scenarios: **Context Below 1M** and **1M Long Context**. Both use the [transfer connector combined with UCM](../../../capabilities/pd-disaggregation/distributed.md) KV path: the Prefill side combines two sub-connectors with `MultiConnector` — `MooncakeConnectorV2` sends the current request's KV to Decode, while `UCMConnector` loads and saves reusable prefix blocks from external storage; the Decode side runs only the Mooncake consumer and is **completely unaware of UCM**. This lets Prefill reuse prefixes without requiring Decode to read UCM storage.

        ## 1. Context Below 1M

        <span id="a5-glm-5-3-w8a8c8-034rc"></span>

        Based on **vLLM-Ascend 0.34rc**, this deploys GLM5.2 in the Context Below 1M scenario (`--max-model-len 135000`). Layout, scripts, and parameters follow the 2P1D topology of the [vLLM-Ascend GLM5.2 official tutorial](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#51-context-below-1m).

        ### 1.1 Start Containers

        The Context Below 1M scenario uses the official vLLM-Ascend 0.34rc A5 image and starts a container on every node (see the [vLLM-Ascend tutorial Installation section](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#4-installation)). The command requires **Ascend Docker Runtime** on the host (it reads `ASCEND_VISIBLE_DEVICES`; without it no NPU is visible inside the container):

        ```bash
        export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
        export NAME=vllm-ascend

        docker run --rm \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        --name $NAME \
        --net=host \
        --shm-size=1g \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
        -v /etc/hixlep/:/etc/hixlep/ \
        -v /root/.cache:/root/.cache \
        -v /usr/local/sbin:/usr/local/sbin \
        -v /lib/route.conf:/lib/route.conf \
        -itd $IMAGE bash
        ```

        The Prefill engine runs `UCMConnector` and needs a UCM-enabled image with configuration mounts: pick a UCM image based on vLLM-Ascend 0.34rc from the [Quickstart](../../../quick_start/index.md#vllm-ascend) to replace `$IMAGE` (or install UCM inside the official image), and additionally mount `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` plus the shared storage directory that `storage_backends` in `pd.yaml` points to. The Decode side is unaware of UCM and can use the official image directly.

        ### 1.2 Topology

        2P1D: two independent Prefill instances plus one Decode group. Each Prefill instance is PP2 × TP1 × PCP8 across two eight-device nodes — P0/P1 form the first instance and P2/P3 the second; P0 and P2 expose the Prefill API while P1 and P3 run with `--headless`. Decode is DP16 × TP1 across D0/D1, with eight local ranks per node (global ranks 0–15). Prefill uses 1 MTP token; Decode uses 5 MTP tokens, a 360-token batch budget, and 60 sequences per rank.

        ### 1.3 Configure UCM (Prefill side only)

        Save this as `/etc/ucm/pd.yaml` in the engine environment of **every Prefill node**; Decode nodes do not need this file. `storage_backends` must point to a file system shared by the Prefill instances — when P0–P3 mount the same storage, any Prefill instance can reuse prefix blocks written by the others:

        ```yaml
        ucm_connectors:
          - ucm_connector_name: "UcmPipelineStore"
            ucm_connector_config:
              store_pipeline: "Cache|Posix"
              storage_backends: "/data/ucm/kv-shared"
              posix_capacity_gb: 20480
              posix_io_engine: "psync"
              posix_data_trans_concurrency: 32
        use_layerwise: false
        ```

        - `use_layerwise: false` selects **asynchronous whole-tensor I/O**: KV is loaded and saved asynchronously in whole tensors instead of layer-by-layer layerwise transfers.
        - `posix_capacity_gb: 20480` sets the shared L3 capacity budget; the `psync` engine with `posix_data_trans_concurrency: 32` controls read concurrency.
        - In this deployment Decode does not read UCM storage, so no UCM configuration or `UCM_CONFIG_FILE` is needed.

        For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

        ### 1.4 Prepare the Scripts

        Prepare `launch_online_dp.py` on every Decode node. It passes seven positional arguments to `run_dp_template.sh`: `$1` visible devices, `$2` API port, `$3` global DP size, `$4` global DP rank, `$5` DP master IP, `$6` DP RPC port, `$7` TP size. Start it from the directory that contains both scripts; do not invoke the template without arguments.

        ```python
        import argparse
        import multiprocessing
        import subprocess
        import sys


        def run_command(args, local_rank):
            dp_rank = args.dp_rank_start + local_rank
            devices = ",".join(str(i) for i in range(
                local_rank * args.tp_size, (local_rank + 1) * args.tp_size))
            subprocess.run([
                "bash", args.script, devices, str(args.vllm_start_port + local_rank),
                str(args.dp_size), str(dp_rank), args.dp_address,
                str(args.dp_rpc_port), str(args.tp_size),
            ], check=True)


        def main():
            parser = argparse.ArgumentParser()
            parser.add_argument("--dp-size", type=int, required=True)
            parser.add_argument("--tp-size", type=int, required=True)
            parser.add_argument("--dp-size-local", type=int, required=True)
            parser.add_argument("--dp-rank-start", type=int, required=True)
            parser.add_argument("--dp-address", required=True)
            parser.add_argument("--dp-rpc-port", type=int, default=16600)
            parser.add_argument("--vllm-start-port", type=int, default=8000)
            parser.add_argument("--script", default="./run_dp_template.sh")
            args = parser.parse_args()
            if min(args.dp_size, args.tp_size, args.dp_size_local) <= 0:
                parser.error("Parallel sizes must be positive")
            if args.dp_rank_start < 0 or args.dp_rank_start + args.dp_size_local > args.dp_size:
                parser.error("Local ranks must be within the global DP group")
            if args.dp_size_local * args.tp_size > 8:
            parser.error("This configuration exposes eight devices per node")
            processes = []
            for local_rank in range(args.dp_size_local):
                process = multiprocessing.Process(target=run_command, args=(args, local_rank))
                processes.append(process)
                process.start()
            for process in processes:
                process.join()
            return 1 if any(process.exitcode != 0 for process in processes) else 0


        if __name__ == "__main__":
            sys.exit(main())
        ```

        #### 1.4.1 Prefill Template

        The two templates serve PP rank 0 (deployed on P0/P2, exposing the API) and PP rank 1 (deployed on P1/P3, launched with `--headless`) respectively:

        ```bash
        #!/usr/bin/env bash

        : "${MODEL_PATH:?Set the checkpoint path on every node}"
        : "${LOCAL_IP:?Set this node address}"
        : "${NIC_NAME:?Set the matching network interface}"
        local_ip="$LOCAL_IP"
        nic_name="$NIC_NAME"
            # P0/P1 use <P0_IP>; P2/P3 use <P2_IP>.
        PP_MASTER_IP="<P0_IP>"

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

        export ENABLE_UCM_PATCH=1

        LOG_DIR="${LOG_DIR:-$PWD/logs}"
        mkdir -p "$LOG_DIR"
        export ASCEND_PROCESS_LOG_PATH="$LOG_DIR"

        export VLLM_PP_LAYER_PARTITION="42,36"
        export VLLM_USE_FASTOKENS=1

        export VLLM_DISABLE_COMPILE_CACHE=1

        export VLLM_USE_V2_MODEL_RUNNER=1
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_KV_CACHE_LAYOUT=HND

        vllm serve "$MODEL_PATH" \
          --host 0.0.0.0 \
          --port 8000 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 8 \
          --enable-expert-parallel \
          --pipeline-parallel-size 2 \
          --distributed-executor-backend mp \
          --master-addr "$PP_MASTER_IP" \
          --master-port 7060 \
          --nnodes 2 \
          --node-rank 0 \
          --max-model-len 135000 \
          --max-num-batched-tokens 16384 \
          --served-model-name glm \
          --gpu-memory-utilization 0.95 \
          --max-num-seqs 500 \
          --trust-remote-code \
          --enforce-eager \
          --quantization ascend \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm47 \
          --async-scheduling \
          --enable-prefix-caching \
          --speculative-config '{"num_speculative_tokens": 1,"method": "deepseek_mtp", "enforce_eager":true}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": "29100",
                  "kv_connector_extra_config": {
                    "use_ascend_direct": true,
                    "prefill": {
                      "dp_size": 1,
                      "tp_size": 1,
                      "pcp_size": 8,
                      "pp_size": 2,
                      "pp_layer_partition": "42,36"
                    },
                    "decode": {
                      "dp_size": 16,
                      "tp_size": 1
                    }
                  }
                },
                {
                  "kv_connector": "UCMConnector",
                  "kv_role": "kv_both",
                  "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                  "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/etc/ucm/pd.yaml"
                  }
                }
              ]
            }
          }' \
          --kv-cache-dtype fp8 \
          --attention_config.indexer_kv_dtype fp8 \
          --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true, "enable_fused_mc2": 2, "multistream_overlap_shared_expert": false, "enable_shared_expert_dp": true}'
        ```

        Compared with the PP rank 0 template there are three differences: `--node-rank 1`, `engine_id` set to `"1"` in `--kv-transfer-config`, and a trailing `--headless`; everything else is line-for-line identical:

        ```bash
        #!/usr/bin/env bash

        : "${MODEL_PATH:?Set the checkpoint path on every node}"
        : "${LOCAL_IP:?Set this node address}"
        : "${NIC_NAME:?Set the matching network interface}"
        local_ip="$LOCAL_IP"
        nic_name="$NIC_NAME"
            # P0/P1 use <P0_IP>; P2/P3 use <P2_IP>.
        PP_MASTER_IP="<P0_IP>"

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

        export ENABLE_UCM_PATCH=1

        LOG_DIR="${LOG_DIR:-$PWD/logs}"
        mkdir -p "$LOG_DIR"
        export ASCEND_PROCESS_LOG_PATH="$LOG_DIR"

        export VLLM_PP_LAYER_PARTITION="42,36"
        export VLLM_USE_FASTOKENS=1

        export VLLM_DISABLE_COMPILE_CACHE=1

        export VLLM_USE_V2_MODEL_RUNNER=1
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_KV_CACHE_LAYOUT=HND

        vllm serve "$MODEL_PATH" \
          --host 0.0.0.0 \
          --port 8000 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 8 \
          --enable-expert-parallel \
          --pipeline-parallel-size 2 \
          --distributed-executor-backend mp \
          --master-addr "$PP_MASTER_IP" \
          --master-port 7060 \
          --nnodes 2 \
          --node-rank 1 \
          --max-model-len 135000 \
          --max-num-batched-tokens 16384 \
          --served-model-name glm \
          --gpu-memory-utilization 0.95 \
          --max-num-seqs 500 \
          --trust-remote-code \
          --enforce-eager \
          --quantization ascend \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm47 \
          --async-scheduling \
          --enable-prefix-caching \
          --speculative-config '{"num_speculative_tokens": 1,"method": "deepseek_mtp", "enforce_eager":true}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "1",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": "29100",
                  "kv_connector_extra_config": {
                    "use_ascend_direct": true,
                    "prefill": {
                      "dp_size": 1,
                      "tp_size": 1,
                      "pcp_size": 8,
                      "pp_size": 2,
                      "pp_layer_partition": "42,36"
                    },
                    "decode": {
                      "dp_size": 16,
                      "tp_size": 1
                    }
                  }
                },
                {
                  "kv_connector": "UCMConnector",
                  "kv_role": "kv_both",
                  "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                  "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/etc/ucm/pd.yaml"
                  }
                }
              ]
            }
          }' \
          --kv-cache-dtype fp8 \
          --attention_config.indexer_kv_dtype fp8 \
          --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true, "enable_fused_mc2": 2, "multistream_overlap_shared_expert": false, "enable_shared_expert_dp": true}' \
          --headless
        ```

        #### 1.4.2 Decode Template

        ```bash
        #!/usr/bin/env bash

        : "${MODEL_PATH:?Set the checkpoint path on every node}"
        : "${LOCAL_IP:?Set this node address}"
        : "${NIC_NAME:?Set the matching network interface}"
        local_ip="$LOCAL_IP"
        nic_name="$NIC_NAME"

        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

        unset ftp_proxy
        unset https_proxy
        unset http_proxy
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
        export HCCL_BUFFSIZE=1800

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

        export TASK_QUEUE_ENABLE=1

        LOG_DIR="${LOG_DIR:-$PWD/logs}"
        mkdir -p "$LOG_DIR"
        export ASCEND_PROCESS_LOG_PATH="$LOG_DIR"

        export ASCEND_RT_VISIBLE_DEVICES=$1
        export VLLM_USE_FASTOKENS=1

        export VLLM_DISABLE_COMPILE_CACHE=1

        export VLLM_USE_V2_MODEL_RUNNER=1
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

        export VLLM_KV_CACHE_LAYOUT=HND

        vllm serve "$MODEL_PATH" \
          --host 0.0.0.0 \
          --port "$2" \
          --data-parallel-size $3 \
          --data-parallel-rank $4 \
          --data-parallel-address $5 \
          --data-parallel-rpc-port $6 \
          --tensor-parallel-size $7 \
          --max-model-len 135000 \
          --max-num-batched-tokens 360 \
          --served-model-name glm \
          --gpu-memory-utilization 0.95 \
          --enable-expert-parallel \
          --max-num-seqs 60 \
          --trust-remote-code \
          --quantization ascend \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm47 \
          --async-scheduling \
          --enable-prefix-caching \
          --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "engine_id": "2",
            "kv_port": "29200",
            "kv_connector_extra_config": {
              "use_ascend_direct": true,
              "prefill": {
                "dp_size": 1,
                "pp_size": 2,
                "pp_layer_partition": "42,36",
                "pcp_size": 8,
                "tp_size": 1
              },
              "decode": {
                "tp_size": 1,
                "dp_size": 16
              }
            }
          }' \
          --kv-cache-dtype fp8 \
          --attention_config.indexer_kv_dtype fp8 \
          --additional-config '{"weight_nz_mode": 1, "enable_cpu_binding": true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false, "enable_super_kernel": false}, "scheduler_config": {"recompute_scheduler_enable": true}, "multistream_overlap_shared_expert": true,"finegrained_tp_config": {"lmhead_tensor_parallel_size":8}, "enable_mlapo": true, "enable_shared_expert_dp": true}'
        ```

        ### 1.5 Start the Engines

        On each node export the node-specific `MODEL_PATH`, `LOCAL_IP`, and `NIC_NAME` plus the shared `D0_IP`; set `PP_MASTER_IP` inside the Prefill templates (P0/P1 use the P0 IP, P2/P3 use the P2 IP). Run each command in its own terminal on the corresponding node: start all 4 PP ranks of both Prefill instances and both Decode nodes first, then wait for the APIs to become ready.

        ```bash
            # Prefill node 0/1/2/3 (one terminal each, matching template placed on each node)
        bash run_dp_template.sh
        ```

        ```bash
            # Decode node 0 (global ranks 0–7)
        python launch_online_dp.py --dp-size 16 --tp-size 1 --dp-size-local 8 \
            --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 16600 --vllm-start-port 8000

            # Decode node 1 (global ranks 8–15)
        python launch_online_dp.py --dp-size 16 --tp-size 1 --dp-size-local 8 \
            --dp-rank-start 8 --dp-address "$D0_IP" --dp-rpc-port 16600 --vllm-start-port 8000
        ```

        ### 1.6 Start the Proxy

        Once all APIs are ready, start the load-balancing proxy on a separate proxy node (inside a vLLM-Ascend container). Register only the two Prefill endpoints P0 and P2 — P1 and P3 are headless and must not be registered as API endpoints; register all 16 Decode endpoints (ports 8000–8007 on each node):

        ```bash
        P0_IP="<P0_IP>"
        P2_IP="<P2_IP>"
        D0_IP="<D0_IP>"
        D1_IP="<D1_IP>"

        python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
            --host 0.0.0.0 --port 8000 \
            --prefiller-hosts "$P0_IP" "$P2_IP" --prefiller-ports 8000 8000 \
            --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
                "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
                "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
            --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007 \
                8000 8001 8002 8003 8004 8005 8006 8007
        ```

        Use `glm` as the model name to send a smoke request through the proxy:

        ```bash
        curl --fail http://127.0.0.1:8000/v1/chat/completions \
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

        ### 1.7 KV Path Notes

        | Field | Purpose |
        | --- | --- |
        | `kv_connector: MultiConnector` | Prefill side only: combines the sub-connectors. |
        | Sub-connector `MooncakeConnectorV2` (`kv_producer`, `kv_port: 29100`) | Sends the current request's KV to Decode over the `use_ascend_direct` direct link and declares the prefill/decode topology. |
        | Sub-connector `UCMConnector` (`kv_both` + `UCM_CONFIG_FILE`) | Prefill-side external cache: loads and saves reusable prefix blocks. |
        | Decode-side `MooncakeConnectorV2` (`kv_consumer`, `kv_port: 29200`) | Receives the KV transfer only; loads no UCM YAML and is unaware of UCM. |

        The only difference from the official tutorial is the Prefill `--kv-transfer-config`: the outer layer becomes `MultiConnector`, appending a `UCMConnector` sub-connector next to the original `MooncakeConnectorV2` producer entry; the Decode-side configuration is identical to the official one. Mooncake's `kv_port`, `engine_id`, `use_ascend_direct`, and topology declaration blocks are all kept. The UCM cache provides best-effort prefix reuse and does not participate in per-request P-to-D handoff; see [Combining Transfer Connectors with UCM](../../../capabilities/pd-disaggregation/distributed.md) for verifying reuse.

        ## 2. 1M Long-Context Version

        <span id="a5-glm-5-3-w8a8c8-030"></span>

        This chapter is based on **vLLM-Ascend 0.30** and deploys the GLM5.3 1M long-context scenario (`--max_model_len 1048576`). Unlike Context Below 1M above (0.34rc): Prefill is **TP8 × PP2** across two nodes without PCP; Decode is **TP8 × DCP8** (`--decode-context-parallel-size 8 --cp-kv-cache-interleave-size 128`). The KV path is still the transfer-connector-plus-UCM combination: the Prefill side combines MooncakeConnectorV2 (P-to-D transfer) and UCMConnector (prefix cache) via `MultiConnector`, while the Decode side runs only the Mooncake consumer and is **unaware of UCM**. Mooncake ports are P:30000 / D:30300; the Prefill-side MultiConnector `engine_id` is filled in per DP rank (the two Prefill instances use `"0"` and `"1"`). The UCM configuration reuses the `/etc/ucm/pd.yaml` from 1.3.

        ### 2.1 Start Containers

        Use the official vLLM-Ascend 0.30 A5 image and start a container on every node (run node by node in multi-node environments; see the [vLLM-Ascend tutorial Installation section](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.2.html#4-installation)):

        ```bash
        export IMAGE=quay.io/ascend/vllm-ascend:v0.30.0.post2-a5
        export NAME=vllm-ascend

        docker run --rm \
        --name $NAME \
        --net=host \
        --shm-size=1g \
        --device /dev/davinci0 \
        --device /dev/davinci1 \
        --device /dev/davinci2 \
        --device /dev/davinci3 \
        --device /dev/davinci4 \
        --device /dev/davinci5 \
        --device /dev/davinci6 \
        --device /dev/davinci7 \
        --device /dev/davinci_manager \
        --device /dev/hisi_hdc \
        --device /dev/ummu \
        --device /dev/uburma \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
        -v /etc/ascend_install.info:/etc/ascend_install.info \
        -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
        -v /etc/hixlep/:/etc/hixlep/ \
        -v /root/.cache:/root/.cache \
        -v /usr/local/sbin:/usr/local/sbin \
        -v /usr/local/dcmi:/usr/local/dcmi \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
        -v /usr/bin/urma_admin:/usr/bin/urma_admin \
        -v /lib/route.conf:/lib/route.conf \
        -itd $IMAGE bash
        ```

        The Prefill engine runs `UCMConnector` and needs a UCM-enabled image with configuration mounts: pick a UCM image based on vLLM-Ascend 0.30 from the [Quickstart](../../../quick_start/index.md#vllm-ascend) to replace `$IMAGE` (or install UCM inside the official image), and additionally mount `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` plus the shared storage directory that `storage_backends` in `pd.yaml` points to. The Decode side is unaware of UCM and can use the official image directly.

        ### 2.2 Prefill Template

        ```bash
            # Clear proxy environment variables
        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY
        source /root/.bashrc
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        unset ftp_proxy
        unset https_proxy
        unset http_proxy
        unset HCCL_INTRA_ROCE_ENABLE

            # Auto-detected configuration (fill in the actual NIC and IP, or let the deployment script fetch them)
            nic_name="<nic name>"
            local_ip="<this node IP>"

            # Environment variables below need no changes
        export HCCL_IF_IP=$local_ip
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export VLLM_HOST_IP=$local_ip

        export HCCL_ALGO=level0:fullmesh

        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=1800
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=1200

        export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
        export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export TASK_QUEUE_ENABLE=1

        export ENABLE_UCM_PATCH=1

        export VLLM_PP_LAYER_PARTITION="42,36"
        export VLLM_USE_FASTOKENS=1

            # Disable compilation cache
        export VLLM_DISABLE_COMPILE_CACHE=1

        export VLLM_USE_V2_MODEL_RUNNER=0
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

        vllm serve /data/weights/GLM-5.3 \
          --host 0.0.0.0 \
          --port $2 \
          --tensor-parallel-size 8 \
          --enable-expert-parallel \
          --pipeline-parallel-size 2 \
          --distributed-executor-backend mp \
          --master-addr $local_ip \
          --master-port 7060 \
          --nnodes 2 \
          --node-rank 0 \
          --max_model_len 1048576 \
          --max-num-batched-tokens 32768 \
          --served-model-name glm \
          --gpu-memory-utilization 0.9 \
          --max-num-seqs 64 \
          --trust-remote-code \
          --enforce-eager \
          --quantization ascend \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm45 \
          --async-scheduling \
          --enable-prefix-caching \
          --speculative-config '{"num_speculative_tokens": 1,"method": "deepseek_mtp", "enforce_eager":true}' \
          --kv-transfer-config '{
            "kv_connector": "MultiConnector",
            "kv_role": "kv_producer",
            "engine_id": "<dp_rank>",
            "kv_connector_extra_config": {
              "connectors": [
                {
                  "kv_connector": "MooncakeConnectorV2",
                  "kv_role": "kv_producer",
                  "kv_port": "30000",
                  "kv_connector_extra_config": {
                    "use_ascend_direct": true,
                    "prefill": { "dp_size": 2, "tp_size": 8 },
                    "decode": { "dp_size": 2, "tp_size": 8 }
                  }
                },
                {
                  "kv_connector": "UCMConnector",
                  "kv_role": "kv_both",
                  "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                  "kv_connector_extra_config": { "UCM_CONFIG_FILE": "/etc/ucm/pd.yaml" }
                }
              ]
            }
          }' \
          --kv-cache-dtype fp8 \
          --attention_config.indexer_kv_dtype fp8 \
          --additional_config '{"enable_kvpp": true,"enable_cpu_binding": "True", "multistream_overlap_shared_expert": "True", "recompute_scheduler_enable": "True", "enable_dsa_cp": true, "enable_flashcomm1": true, "enable_fused_mc2": 2}'
        ```

        On the PP rank 1 node run the same command with `--node-rank 1`, `--master-addr` pointing at the rank 0 node's IP, and an appended `--headless`; the second Prefill instance switches the MultiConnector `engine_id` to `"1"`.

        ### 2.3 Decode Template

        ```bash
        source /root/.bashrc
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

        unset ftp_proxy
        unset https_proxy
        unset http_proxy
        unset HCCL_INTRA_ROCE_ENABLE

            # Auto-detected configuration (fill in the actual NIC and IP, or let the deployment script fetch them)
            nic_name="<nic name>"
            local_ip="<this node IP>"

            # Environment variables below need no changes
        export HCCL_IF_IP=$local_ip
        export GLOO_SOCKET_IFNAME=$nic_name
        export TP_SOCKET_IFNAME=$nic_name
        export HCCL_SOCKET_IFNAME=$nic_name
        export VLLM_HOST_IP=$local_ip

        export HCCL_ALGO=level0:fullmesh

        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=1800
        export HCCL_CONNECT_TIMEOUT=1800
        export HCCL_BUFFSIZE=900

        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

        export TASK_QUEUE_ENABLE=1

        # export DYNAMIC_EPLB="true"
        # export EXPERT_MAP_RECORD="true"

        export ASCEND_RT_VISIBLE_DEVICES=$1
        export VLLM_USE_FASTOKENS=1

            # Disable compilation cache
        export VLLM_DISABLE_COMPILE_CACHE=1

        export VLLM_USE_V2_MODEL_RUNNER=0
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

        vllm serve /data/weights/GLM-5.3 \
          --host 0.0.0.0 \
          --port $2 \
          --data-parallel-size $3 \
          --data-parallel-rank $4 \
          --data-parallel-address $5 \
          --data-parallel-rpc-port $6 \
          --tensor-parallel-size $7 \
          --max_model_len 1048576 \
          --max-num-batched-tokens 192 \
          --served-model-name glm \
          --gpu-memory-utilization 0.90 \
          --enable-expert-parallel \
          --prefill-context-parallel-size 1 \
          --decode-context-parallel-size 8 \
          --cp-kv-cache-interleave-size 128 \
          --max-num-seqs 32 \
          --trust-remote-code \
          --quantization ascend \
          --enable-auto-tool-choice \
          --tool-call-parser glm47 \
          --reasoning-parser glm45 \
          --async-scheduling \
          --no-enable-prefix-caching \
          --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --speculative-config '{"num_speculative_tokens": 5,"method": "deepseek_mtp", "enforce_eager":true}' \
          --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_consumer",
            "kv_port": "30300",
            "engine_id": "3",
            "kv_connector_extra_config": {
              "use_ascend_direct": true,
              "prefill": {
                "dp_size": 1,
                "tp_size": 8,
                "pp_size": 2,
                "pp_layer_partition": "42,36"
              },
              "decode": {
                "dp_size": 2,
                "tp_size": 8
              }
            }
          }' \
          --kv-cache-dtype fp8 \
          --attention_config.indexer_kv_dtype fp8 \
          --additional-config '{"enable_cpu_binding": "True","ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false, "enable_super_kernel": false}, "recompute_scheduler_enable": "True", "multistream_overlap_shared_expert": "True", "enable_mlapo": true}'
        ```

        The startup order is the same as above: first bring up every Prefill PP rank and the Decode instances (`launch_online_dp.py` starts them in batches with the `$1`–`$7` positional arguments), then have the load-balancing proxy register each instance endpoint, and finally send a smoke request with `glm` as the model name.

=== "H100"

    === "GLM-5.3-Flash"

        <span id="h100-glm-5-3-flash"></span>

        Deploy `GLM-5.3-Flash` with UCM on vLLM 0.35.0 using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

        ## 1. Start the Docker container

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

        ## 2. Configure UCM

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

        ## 3. Launch the service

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

        ## 4. Call the API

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

        ## 1. Start the Docker container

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

        ## 2. Configure UCM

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

        ## 3. Launch the service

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

        ## 4. Call the API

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
