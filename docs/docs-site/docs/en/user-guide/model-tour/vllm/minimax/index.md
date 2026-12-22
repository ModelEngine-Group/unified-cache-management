# MiniMax Model Family

=== "A2"

    === "MiniMax-M2.7-w8a8-QuaRot"

        Deploy [MiniMax-M2.7-w8a8-QuaRot](https://www.modelscope.ai/models/vllm-ascend/MiniMax-M2.7-w8a8-QuaRot) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800 A2.

        ## 1. Start the Docker container

        Set `MODEL_PATH` to the local model directory and copy a **UCM image** reference supporting MiniMax-M2.7 and your Ascend hardware from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**; the `sysctl` commands require root privileges and change host kernel settings:

        ```bash
        export MODEL_PATH=/data/weights/MiniMax-M2.7-w8a8-QuaRot
        export IMAGE='<full Ascend UCM image reference from Quickstart>'
        export CONTAINER_NAME=minimax27-ucm

        sysctl -w vm.swappiness=0
        sysctl -w kernel.numa_balancing=0
        sysctl -w kernel.sched_migration_cost_ns=50000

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
            -v "$MODEL_PATH:/data/weights/MiniMax-M2.7-w8a8-QuaRot:ro" \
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

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M2.html).

        Run **inside the container**:

        ```bash
        export MODEL_PATH=/data/weights/MiniMax-M2.7-w8a8-QuaRot

        export HCCL_BUFFSIZE=512
        export HCCL_OP_EXPANSION_MODE=AIV
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "$MODEL_PATH" \
            --served-model-name MiniMax-M2.7 \
            --host 0.0.0.0 \
            --port 7800 \
            --trust-remote-code \
            --tensor-parallel-size 8 \
            --quantization ascend \
            --enable-expert-parallel \
            --max-num-seqs 32 \
            --seed 1024 \
            --max-num-batched-tokens 32768 \
            --gpu-memory-utilization 0.85 \
            --enable-prefix-caching \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"enable_cpu_binding":true}' \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":16}' \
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
                "model": "MiniMax-M2.7",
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

        Expect HTTP 200, `MiniMax-M2.7` in the model list, and a chat completion response containing the `choices` field.

=== "A3"

    === "MiniMax-M3-w8a8"

        <span id="a3-minimax-m3-w8a8"></span>

        Deploy `MiniMax-M3-w8a8` (with `MiniMax-M3-DSpark` speculative decoding) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800I A3.

        <h2>1. Start the Docker container</h2>

        Set `MODEL_PATH` and `DSPARK_MODEL_PATH` to the local model and DSpark weight directories, then run on the **host** (if you prefer a preinstalled UCM image, copy an A3-compatible **UCM image** reference from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`):

        ```bash
        export MODEL_PATH=/mnt/model/MiniMax-M3-w8a8
        export DSPARK_MODEL_PATH=/mnt/model/MiniMax-M3-DSpark
        export IMAGE=quay.io/ascend/vllm-ascend:nightly-releases-v0.34.0-a3-openeuler
        export CONTAINER_NAME=minimax-m3-a3-ucm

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
            -v "$MODEL_PATH:/data/weights/MiniMax-M3-w8a8:ro" \
            -v "$DSPARK_MODEL_PATH:/data/weights/MiniMax-M3-DSpark:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        If you use a standard vLLM-Ascend image without UCM preinstalled, enter the prepared official `develop` source directory **inside the container** and run:

        ```bash
        cd /workspace/unified-cache-management

        export PLATFORM=ascend-a3
        pip install -v -e . --no-build-isolation

        # Verify installation
        python -c "import ucm; print(ucm.__file__)"
        ```

        <h2>2. Configure UCM</h2>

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

        <h2>3. Launch the service</h2>

        Run **inside the container**:

        ```bash
        WEIGHT_PATH="/data/weights/MiniMax-M3-w8a8"
        DSPARK_WEIGHT_PATH="/data/weights/MiniMax-M3-DSpark"
        LOG_PATH="./minimax-m3-w8a8.log"

        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_OP_EXPANSION_MODE="AIV"
        export HCCL_BUFFSIZE=256
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

        # UCM
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        vllm serve "${WEIGHT_PATH}" \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --host 0.0.0.0 \
            --port 11223 \
            --served-model-name minimax-m3 \
            --trust-remote-code \
            --quantization ascend \
            --max-model-len 133000 \
            --disable-hybrid-kv-cache-manager \
            --tensor-parallel-size 4 \
            --data-parallel-size 4 \
            --api-server-count 1 \
            --max-num-batched-tokens 32768 \
            --long-prefill-token-threshold 4096 \
            --enable-expert-parallel \
            --max-num-seqs 32 \
            --distributed-executor-backend "mp" \
            --gpu-memory-utilization 0.92 \
            --reasoning-parser minimax_m3 \
            --limit-mm-per-prompt '{"image":1,"video":0}' \
            --enable-chunked-prefill \
            --enable-prefix-caching \
            --speculative-config '{"model":"'"${DSPARK_WEIGHT_PATH}"'", "method":"dspark", "num_speculative_tokens":7, "enforce_eager":true}' \
            --additional-config '{
                "enable_cpu_binding": true,
                "enable_flashcomm1": true,
                "ascend_compilation_config": {
                    "fuse_norm_quant": false
                },
                "multistream_overlap_shared_expert": true,
                "enable_shared_expert_dp": true,
                "weight_nz_mode": 2
            }' \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }' > "${LOG_PATH}" 2>&1 &
        ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        <h2>4. Call the API</h2>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:11223/health
        curl --fail http://127.0.0.1:11223/v1/models

        curl --fail-with-body http://127.0.0.1:11223/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "minimax-m3",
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

        Expect HTTP 200, `minimax-m3` in the model list, and a chat completion response containing the `choices` field.

    === "MiniMax-M3.1-Flash-W4A8"

        <span id="a3-minimax-m3-1-flash-w4a8"></span>

        Deploy [MiniMax-M3.1-Flash-W4A8](https://www.modelscope.cn/models/vllm-ascend/MiniMax-M3.1-Flash-W4A8) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800I A3.

        <h2>1. Start the Docker container</h2>

        Set `MODEL_PATH` to the local model directory and copy an A3-compatible **UCM image** reference supporting MiniMax-M3.1-Flash from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W4A8
        export IMAGE='<full A3 UCM image reference from Quickstart>'
        export CONTAINER_NAME=minimax31flash-ucm-a3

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
            -v "$MODEL_PATH:/data/weights/MiniMax-M3.1-Flash-W4A8:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h2>2. Configure UCM</h2>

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

        <h2>3. Launch the service</h2>

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M3.1-Flash.html). Set `HCCL_IF_IP` to the host communication IP of the current node, as required by the official A3 example.

        Run **inside the container**:

        ```bash
        export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W4A8
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        export VLLM_USE_V2_MODEL_RUNNER=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_BUFFSIZE=1024
        export HCCL_IF_BASE_PORT=61000
        export HCCL_OP_EXPANSION_MODE="AIV"
        export HCCL_IF_IP="<host communication IP>"

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --served-model-name minimax-m3.1-flash \
            --trust-remote-code \
            --max-model-len 133000 \
            --tensor-parallel-size 4 \
            --data-parallel-size 4 \
            --enable-expert-parallel \
            --max-num-seqs 32 \
            --disable-hybrid-kv-cache-manager \
            --gpu-memory-utilization 0.92 \
            --quantization ascend \
            --reasoning-parser minimax_m3 \
            --enable-auto-tool-choice \
            --tool-call-parser minimax_m3 \
            --limit-mm-per-prompt '{"image":1,"video":0}' \
            --enable-chunked-prefill \
            --enable-prefix-caching \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{
                "enable_cpu_binding": true,
                "enable_flashcomm1": true,
                "multistream_overlap_shared_expert": true,
                "enable_shared_expert_dp": true,
                "weight_nz_mode": 1
            }' \
            --speculative-config '{
                "method":"dspark",
                "num_speculative_tokens":7,
                "enforce_eager":false,
                "kv_cache_dtype":"bfloat16"
            }' \
            --safetensors-load-strategy prefetch \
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

        <h2>4. Call the API</h2>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "minimax-m3.1-flash",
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

        Expect HTTP 200, `minimax-m3.1-flash` in the model list, and a chat completion response containing the `choices` field.

=== "A5"

    === "MiniMax-M3.1-Flash"

        <span id="a5-minimax-m3-1-flash"></span>

        <h2 id="a5-0">Single-node deployment</h2>

        Deploy [MiniMax-M3.1-Flash-W8A8-MXFP8](https://www.modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8-mxfp8) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

        <h3>1. Start the Docker container</h3>

        Set `MODEL_PATH` to the local model directory. The [Quickstart](../../../quick_start/index.md#vllm-ascend) selector does not list A5, so `IMAGE` is set to the A5 **UCM image** published with UCM v0.11.0rc1. Run on the **host**:

        ```bash
        export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8
        export IMAGE=docker.io/unifiedcachemanager/vllm-ascend:v0.30.0-a5-ucm-0.11.0rc1
        export CONTAINER_NAME=minimax31flash-ucm-a5

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --shm-size=100g \
            -e ASCEND_VISIBLE_DEVICES=0-7 \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
            -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
            -v /etc/hixlep/:/etc/hixlep/ \
            -v /usr/local/sbin:/usr/local/sbin \
            -v /lib/route.conf:/lib/route.conf \
            -v "$MODEL_PATH:/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8:ro" \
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

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M3.1-Flash.html).

        Run **inside the container**:

        ```bash
        export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log
        export UC_LOGGER_LEVEL=info

        export VLLM_USE_V2_MODEL_RUNNER=1
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export HCCL_BUFFSIZE=1024
        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port 7800 \
            --served-model-name minimax-m3.1-flash \
            --trust-remote-code \
            --max-model-len 133000 \
            --tensor-parallel-size 4 \
            --data-parallel-size 2 \
            --enable-expert-parallel \
            --max-num-seqs 32 \
            --disable-hybrid-kv-cache-manager \
            --gpu-memory-utilization 0.92 \
            --quantization ascend \
            --reasoning-parser minimax_m3 \
            --limit-mm-per-prompt '{"image":1,"video":0}' \
            --enable-chunked-prefill \
            --enable-prefix-caching \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{
                "enable_cpu_binding": true,
                "enable_flashcomm1": true,
                "multistream_overlap_shared_expert": false,
                "enable_shared_expert_dp": true
            }' \
            --speculative-config '{
                "method":"dspark",
                "num_speculative_tokens":7,
                "enforce_eager":true,
                "kv_cache_dtype":"bfloat16"
            }' \
            --safetensors-load-strategy prefetch \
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

        <h3>4. Call the API</h3>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "minimax-m3.1-flash",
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

        Expect HTTP 200, `minimax-m3.1-flash` in the model list, and a chat completion response containing the `choices` field.

        <h2 id="a5-1">PD disaggregation</h2>

        Run MiniMax-M3.1-Flash-W8A8-MXFP8 with vLLM-Ascend on three hosts with eight Ascend 950DT devices each. The Prefill host (DP1, TP4, PP2) uses MultiConnector to cache KV in UCM and transfer it via MooncakeConnectorV1 to one Decode instance (DP4, TP4, PP1) spanning two hosts. The first runs DP ranks 0 and 1, and the second runs ranks 2 and 3.

        <h3>1. Start the Docker container</h3>

        Set the weights path and a [UCM image](../../../quick_start/index.md) that supports this model on all three hosts, then start Docker.

        ```bash
        export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8
        export IMAGE='<A5 UCM image with vLLM-Ascend>'
        export CONTAINER_NAME=minimax31flash-ucm-a5

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --network host \
            --shm-size=100g \
            -e ASCEND_VISIBLE_DEVICES=0-7 \
            -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
            -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
            -v /etc/hixlep/:/etc/hixlep/ \
            -v /usr/local/sbin:/usr/local/sbin \
            -v /lib/route.conf:/lib/route.conf \
            -v "$MODEL_PATH:/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8:ro" \
            -v /data/ucm:/data/ucm \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h3>2. Configure UCM</h3>

        Run only in the Prefill container.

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

        <h3>3. Launch the service</h3>

        Run the following in all three containers, replacing the example IPs and local network interface.

        ```bash
        export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8
        export NIC_NAME=eth0
        export PREFILL_IP=192.0.2.10
        export DECODE1_IP=192.0.2.11
        export DECODE2_IP=192.0.2.12
        ```

        **Prefill**

        ```bash
        LOCAL_IP=$PREFILL_IP
        UCM_CONFIG_FILE=/workspace/ucm_config_example.yaml
        SERVICE_PORT=31050
        DP_RPC_PORT=6884
        KV_PORT=30000
        MAX_NUM_SEQS=128
        MAX_MODEL_LEN=133000
        MAX_BATCHED_TOKENS=8000
        GPU_MEMORY_UTILIZATION=0.85
        export ENABLE_UCM_PATCH=1
        export VLLM_CPU_AFFINITY=1
        export VLLM_SERVER_DEV_MODE=1

        export VLLM_USE_FASTOKENS=1
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export HCCL_BUFFSIZE=512
        export HCCL_IF_IP="$LOCAL_IP"
        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export HCCL_SOCKET_IFNAME="$NIC_NAME"
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export GLOO_SOCKET_IFNAME="$NIC_NAME"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

        KV_ROLE=kv_producer

        read -r -d '' KV_CONFIG <<KVEOF || true
        {
            "kv_connector": "MultiConnector",
            "kv_role": "${KV_ROLE}",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV1",
                        "kv_buffer_device": "npu",
                        "kv_role": "${KV_ROLE}",
                        "kv_port": ${KV_PORT},
                        "kv_connector_extra_config": {
                            "use_ascend_direct": true,
                            "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 2},
                            "decode": {"dp_size": 4, "tp_size": 4, "pp_size": 1}
                        }
                    },
                    {
                        "kv_connector": "UCMConnector",
                        "kv_role": "kv_both",
                        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                        "kv_connector_extra_config": {
                            "UCM_CONFIG_FILE": "${UCM_CONFIG_FILE}"
                        }
                    }
                ]
            }
        }
        KVEOF

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port "$SERVICE_PORT" \
            --data-parallel-size 1 \
            --data-parallel-size-local 1 \
            --data-parallel-address "$LOCAL_IP" \
            --data-parallel-rpc-port "$DP_RPC_PORT" \
            --tensor-parallel-size 4 \
            --pipeline-parallel-size 2 \
            --served-model-name minimax-m3.1-flash \
            --trust-remote-code \
            --dtype bfloat16 \
            --max-num-seqs "$MAX_NUM_SEQS" \
            --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
            --max-model-len "$MAX_MODEL_LEN" \
            --disable-hybrid-kv-cache-manager \
            --enable-expert-parallel \
            --quantization ascend \
            --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
            --distributed-executor-backend mp \
            --kv-cache-dtype fp8 \
            --reasoning-parser minimax_m3 \
            --enable-auto-tool-choice \
            --tool-call-parser minimax_m3 \
            --language-model-only \
            --safetensors-load-strategy prefetch \
            --enforce-eager \
            --enable-chunked-prefill \
            --enable-prefix-caching \
            --additional-config '{
                "enable_cpu_binding": true,
                "multistream_overlap_shared_expert": true,
                "enable_shared_expert_dp": true,
                "enable_flashcomm1": true,
                "enable_fused_mc2": 0
            }' \
            --speculative-config '{
                "method":"dspark",
                "num_speculative_tokens":7,
                "enforce_eager":true,
                "kv_cache_dtype":"bfloat16"
            }' \
            --kv-transfer-config "$KV_CONFIG"
        ```

        Save the following as `decode.sh` in both Decode containers. Run `bash decode.sh "$DECODE1_IP" 0` on the first and `bash decode.sh "$DECODE2_IP" 2` on the second concurrently.

        ```bash
        LOCAL_IP=$1
        DECODE_HEAD_IP=$DECODE1_IP
        SERVICE_PORT=31060
        DP_RPC_PORT=6885
        KV_PORT=26900
        MAX_NUM_SEQS=128
        MAX_MODEL_LEN=133000
        MAX_BATCHED_TOKENS=8000
        GPU_MEMORY_UTILIZATION=0.92

        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_ENGINE_READY_TIMEOUT_S=1800
        export HCCL_BUFFSIZE=1024
        export HCCL_IF_IP="$LOCAL_IP"
        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export HCCL_SOCKET_IFNAME="$NIC_NAME"
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export GLOO_SOCKET_IFNAME="$NIC_NAME"
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

        vllm serve "$MODEL_PATH" \
            --host 0.0.0.0 \
            --port "$SERVICE_PORT" \
            --data-parallel-size 4 \
            --data-parallel-size-local 2 \
            --data-parallel-start-rank "$2" \
            --data-parallel-address "$DECODE_HEAD_IP" \
            --data-parallel-rpc-port "$DP_RPC_PORT" \
            --tensor-parallel-size 4 \
            --pipeline-parallel-size 1 \
            --served-model-name minimax-m3.1-flash \
            --trust-remote-code \
            --dtype bfloat16 \
            --max-num-seqs "$MAX_NUM_SEQS" \
            --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
            --max-model-len "$MAX_MODEL_LEN" \
            --disable-hybrid-kv-cache-manager \
            --enable-expert-parallel \
            --quantization ascend \
            --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
            --distributed-executor-backend mp \
            --kv-cache-dtype fp8 \
            --reasoning-parser minimax_m3 \
            --enable-auto-tool-choice \
            --tool-call-parser minimax_m3 \
            --language-model-only \
            --safetensors-load-strategy prefetch \
            --enable-prefix-caching \
            --seed 1024 \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":1024}' \
            --additional-config '{
                "enable_cpu_binding": true,
                "ascend_compilation_config": {
                    "fuse_norm_quant": false,
                    "fuse_qknorm_rope": true
                },
                "multistream_overlap_shared_expert": true,
                "enable_shared_expert_dp": true,
                "enable_flashcomm1": true
            }' \
            --speculative-config '{
                "method":"dspark",
                "num_speculative_tokens":7,
                "enforce_eager":true,
                "kv_cache_dtype":"bfloat16"
            }' \
            --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV1",
                "kv_role": "kv_consumer",
                "kv_port": "'"$KV_PORT"'",
                "kv_connector_extra_config": {
                    "use_ascend_direct": true,
                    "prefill": {
                        "dp_size": 1,
                        "tp_size": 4,
                        "pp_size": 2
                    },
                    "decode": {
                        "dp_size": 4,
                        "tp_size": 4,
                        "pp_size": 1
                    }
                }
            }'
        ```

        Open another shell in the Prefill container, export the IP variables again, and set `PROXY_PY` to the script path in your image before starting the proxy.

        ```bash
        PROXY_PORT=19080

        PROXY_PY="/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"

        export no_proxy="${no_proxy:+${no_proxy},}${PREFILL_IP},${DECODE1_IP},${DECODE2_IP}"
        export NO_PROXY="$no_proxy"
        python3 "$PROXY_PY" \
            --host 0.0.0.0 \
            --port "$PROXY_PORT" \
            --prefiller-hosts "$PREFILL_IP" \
            --prefiller-ports 31050 \
            --decoder-hosts "$DECODE1_IP" "$DECODE2_IP" \
            --decoder-ports 31060 31060 \
            --max-retries 0 \
            --workers 4
        ```

        <h3>4. Call the API</h3>

        On the Prefill host, replace the example IPs, check all three services and send a request through the proxy.

        ```bash
        curl -fsS http://192.0.2.10:31050/health
        curl -fsS http://192.0.2.11:31060/health
        curl -fsS http://192.0.2.12:31060/health

        curl --fail-with-body http://127.0.0.1:19080/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "minimax-m3.1-flash",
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

        Expect a response containing `choices`. Repeat requests with the same long prefix and follow [Verify external cache](../../../observability/verify-cache.md) to check UCM hits.

=== "H100"

    === "MiniMax-M3"

        <span id="h100-minimax-m3"></span>

        Deploy MiniMax-M3 on two hosts with eight NVIDIA H100 GPUs each. vLLM uses TP16 across both hosts and EAGLE3 with three speculative tokens per step.

        <h2>1. Start the Docker container</h2>

        Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

        On both hosts, set the main and EAGLE3 weights paths. Replace the example RDMA device with the one for the local adapter and ensure the container can access it.

        ```bash
        export MODEL_PATH=/data/weights/MiniMax-M3
        export DRAFT_PATH=/data/weights/MiniMax-M3-EAGLE3
        export IMAGE='<full CUDA UCM image reference from Quickstart>'
        export CONTAINER_NAME=minimax3-ucm-h100

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --gpus '"device=0,1,2,3,4,5,6,7"' \
            --ipc=host \
            --network=host \
            --device=/dev/infiniband/uverbs0 \
            --device=/dev/infiniband/rdma_cm \
            -v "$MODEL_PATH:/models/MiniMax-M3:ro" \
            -v "$DRAFT_PATH:/models/MiniMax-M3-EAGLE3:ro" \
            -v /data/ucm:/data/ucm \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h2>2. Configure UCM</h2>

        Create the same UCM configuration file in both containers.

        ```bash
        mkdir -p /data/ucm/cache /data/ucm/log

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

        <h2>3. Launch the service</h2>

        Set `MASTER_ADDR` to the reachable address of the primary node on both hosts. Adjust the Gloo interface, NCCL HCA and GID index for each host. Start the primary first, then start the worker while the primary waits for it to join on port `29501`.

        When using vLLM v0.34.0, add `--no-numa-bind` before `--tool-call-parser` in both the primary and worker launch commands to work around an issue in this release.

        **Primary (rank 0)**

        ```bash
        export MASTER_ADDR=192.0.2.10
        export GLOO_SOCKET_IFNAME=enp25s0f1np1
        export GLOO_SOCKET_FAMILY=AF_INET

        export NCCL_IB_DISABLE=0
        export NCCL_IB_HCA="=mlx5_1:1"
        export NCCL_IB_GID_INDEX=3

        export ENABLE_UCM_PATCH=1
        export VLLM_SERVER_DEV_MODE=1

        vllm serve /models/MiniMax-M3 \
          --host 0.0.0.0 \
          --port 29511 \
          --block-size 128 \
          --tensor-parallel-size 16 \
          --nnodes 2 \
          --node-rank 0 \
          --master-addr "$MASTER_ADDR" \
          --master-port 29501 \
          --tool-call-parser minimax_m3 \
          --enable-auto-tool-choice \
          --reasoning-parser minimax_m3 \
          --max-model-len 240000 \
          --max-num-seqs 64 \
          --max-num-batched-tokens 8192 \
          --speculative-config '{"method": "eagle3", "model": "/models/MiniMax-M3-EAGLE3", "num_speculative_tokens": 3, "attention_backend": "FLASH_ATTN"}' \
          --kv-transfer-config \
            '{
                 "kv_connector": "UCMConnector",
                 "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                 "kv_role": "kv_both",
                 "kv_connector_extra_config": {
                         "UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"
                 }
             }' \
          2>&1 | tee "minimaxm3_server_node0_$(date +%Y%m%d_%H%M%S).log"
        ```

        **Worker (rank 1)**

        ```bash
        export MASTER_ADDR=192.0.2.10
        export GLOO_SOCKET_IFNAME=enp25s0f1np1
        export GLOO_SOCKET_FAMILY=AF_INET

        export NCCL_IB_DISABLE=0
        export NCCL_IB_HCA="=mlx5_1:1"
        export NCCL_IB_GID_INDEX=3

        export ENABLE_UCM_PATCH=1
        export VLLM_SERVER_DEV_MODE=1

        vllm serve /models/MiniMax-M3 \
          --host 0.0.0.0 \
          --port 29511 \
          --block-size 128 \
          --tensor-parallel-size 16 \
          --nnodes 2 \
          --node-rank 1 \
          --master-addr "$MASTER_ADDR" \
          --master-port 29501 \
          --headless \
          --tool-call-parser minimax_m3 \
          --enable-auto-tool-choice \
          --reasoning-parser minimax_m3 \
          --max-model-len 240000 \
          --max-num-seqs 64 \
          --max-num-batched-tokens 8192 \
          --speculative-config '{"method": "eagle3", "model": "/models/MiniMax-M3-EAGLE3", "num_speculative_tokens": 3, "attention_backend": "FLASH_ATTN"}' \
          --kv-transfer-config \
            '{
                 "kv_connector": "UCMConnector",
                 "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                 "kv_role": "kv_both",
                 "kv_connector_extra_config": {
                         "UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"
                 }
             }' \
          2>&1 | tee "minimaxm3_server_node1_$(date +%Y%m%d_%H%M%S).log"
        ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        <h2>4. Call the API</h2>

        Run these checks on the primary host once the service is ready. The worker runs with `--headless`.

        ```bash
        curl --fail http://127.0.0.1:29511/health
        curl --fail http://127.0.0.1:29511/v1/models

        curl --fail-with-body http://127.0.0.1:29511/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "/models/MiniMax-M3",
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

        Expect HTTP 200, `/models/MiniMax-M3` in the model list, and a chat completion response containing the `choices` field.

    === "MiniMax-M3.1-Flash"

        <span id="h100-minimax-m3-1-flash"></span>

        Serve MiniMax-M3.1-Flash with vLLM on eight H100 GPUs in one host using TP8 and FP8 KV cache.

        <h2>1. Start the Docker container</h2>

        Set the weights path and a [UCM image](../../../quick_start/index.md) that supports this model on the host, then start Docker.

        ```bash
        export MODEL_PATH=/models/MiniMax-M3.1-Flash
        export IMAGE='<H100 UCM image with vLLM>'
        export CONTAINER_NAME=minimax31flash-ucm-h100

        mkdir -p /data/ucm/cache /data/ucm/log
        docker pull "$IMAGE"

        docker run --rm -it \
            --name "$CONTAINER_NAME" \
            --gpus '"device=0,1,2,3,4,5,6,7"' \
            --ipc=host \
            --network=host \
            -v "$MODEL_PATH:/models/MiniMax-M3.1-Flash:ro" \
            -v /data/ucm:/data/ucm \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        <h2>2. Configure UCM</h2>

        Run inside the container.

        ```bash
        mkdir -p /data/ucm/cache /data/ucm/log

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

        <h2>3. Launch the service</h2>

        Start the service inside the container. The model name defaults to the weights path.

        ```bash
        export ENABLE_UCM_PATCH=1
        export VLLM_SERVER_DEV_MODE=1

        vllm serve /models/MiniMax-M3.1-Flash \
          --host 0.0.0.0 \
          --port 8000 \
          --block-size 128 \
          --disable-hybrid-kv-cache-manager \
          --kv-cache-dtype fp8 \
          --attention-config '{"indexer_kv_dtype": "fp8"}' \
          --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' \
          --tensor-parallel-size 8 \
          --moe-backend marlin \
          --reasoning-parser minimax_m3 \
          --tool-call-parser minimax_m3 \
          --enable-auto-tool-choice \
          --kv-transfer-config \
            '{
                 "kv_connector": "UCMConnector",
                 "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                 "kv_role": "kv_both",
                 "kv_connector_extra_config": {
                         "UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"
                 }
             }' \
          2>&1 | tee "minimaxm31_server.log"
        ```

        <h2>4. Call the API</h2>

        Once the service is ready, open a **second host terminal**:

        ```bash
        curl --fail http://127.0.0.1:8000/health
        curl --fail http://127.0.0.1:8000/v1/models

        curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "/models/MiniMax-M3.1-Flash",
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

        Expect HTTP 200, `/models/MiniMax-M3.1-Flash` in the model list, and a chat completion response containing the `choices` field.

        Repeat requests with the same long prefix and follow [Verify external cache](../../../observability/verify-cache.md) to check UCM hits.
