# MiniMax Model Family

=== "A2"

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

    Deploy [MiniMax-M3.1-Flash-W8A8-MXFP8](https://www.modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8-mxfp8) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

    <h2>1. Start the Docker container</h2>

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

=== "H100"

    Deploy `MiniMax-M3` with UCM on vLLM using a prebuilt Docker image on NVIDIA H100.

    <h2>1. Start the Docker container</h2>

    Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

    ```bash
    export MODEL_PATH=/data/weights/MiniMax-M3
    export IMAGE='<full CUDA UCM image reference from Quickstart>'
    export CONTAINER_NAME=minimax3-ucm-h100

    mkdir -p /data/ucm/cache /data/ucm/log
    docker pull "$IMAGE"

    docker run --rm -it \
        --name "$CONTAINER_NAME" \
        --gpus '"device=0,1,2,3,4,5,6,7"' \
        --ipc=host \
        --network=host \
        -v "$MODEL_PATH:/data/weights/MiniMax-M3:ro" \
        -v /data/ucm:/data/ucm \
        --workdir /workspace \
        --entrypoint /bin/bash \
        "$IMAGE"
    ```

    <h2>2. Configure UCM</h2>

    Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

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

    Run **inside the container**:

    ```bash
    export MODEL_PATH=/data/weights/MiniMax-M3
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --data-parallel-size 1 \
        --tensor-parallel-size 4 \
        --served-model-name minimax-m3 \
        --trust-remote-code \
        --max-model-len 32768 \
        --max-num-seqs 8 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.90 \
        --enable-prefix-caching \
        --block-size 128 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --reasoning-parser minimax_m3 \
        --enforce-eager \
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
