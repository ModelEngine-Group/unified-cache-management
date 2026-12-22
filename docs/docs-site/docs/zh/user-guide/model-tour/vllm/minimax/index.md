# MiniMax 系列模型

=== "A2"

    本教程使用预构建 Docker 镜像，在 Atlas 800 A2 上通过 vLLM-Ascend 部署 [MiniMax-M2.7-w8a8-QuaRot](https://www.modelscope.ai/models/vllm-ascend/MiniMax-M2.7-w8a8-QuaRot) 并接入 UCM。

    ## 1. 启动 Docker 容器

    将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持 MiniMax-M2.7 且匹配 Ascend 硬件的 **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行；其中 `sysctl` 命令需要 root 权限，会修改宿主机内核参数：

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

    ## 2. 配置 UCM

    在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

    - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
    - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
    - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

    参数定义见[配置参数](../../../../reference/config-parameters.md)。

    ## 3. 启动在线服务

    服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M2.html)。

    在**容器内**执行：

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

    `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

    | 字段 | 作用 |
    | --- | --- |
    | `kv_connector` | 选择 `UCMConnector`。 |
    | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
    | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
    | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

    ## 4. 调用 API

    服务就绪后，打开**第二个宿主机终端**：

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

    预期返回 HTTP 200，模型列表包含 `MiniMax-M2.7`，Chat Completions 响应包含 `choices` 字段。

=== "A3"

    === "MiniMax-M3-w8a8"

        <span id="a3-minimax-m3-w8a8"></span>

        本教程使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 `MiniMax-M3-w8a8`（搭配 `MiniMax-M3-DSpark` 推测解码）并接入 UCM。

        <h2>1. 启动 Docker 容器</h2>

        将 `MODEL_PATH` 和 `DSPARK_MODEL_PATH` 分别设为本地模型与 DSpark 权重目录，在**宿主机**执行（如需使用预装 UCM 的镜像，也可从[快速开始](../../../quick_start/index.md#vllm-ascend)复制适配 Atlas 800I A3 的 **UCM 镜像**地址到 `IMAGE`）：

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

        如果使用的是没有预装 UCM 的标准 vLLM-Ascend 镜像，在**容器内**进入已准备好的官方 `develop` 源码目录后执行：

        ```bash
        cd /workspace/unified-cache-management

        export PLATFORM=ascend-a3
        pip install -v -e . --no-build-isolation

        # 验证安装
        python -c "import ucm; print(ucm.__file__)"
        ```

        <h2>2. 配置 UCM</h2>

        在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        <h2>3. 启动在线服务</h2>

        在**容器内**执行：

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

        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        <h2>4. 调用 API</h2>

        服务就绪后，打开**第二个宿主机终端**：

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

        预期返回 HTTP 200，模型列表包含 `minimax-m3`，Chat Completions 响应包含 `choices` 字段。

    === "MiniMax-M3.1-Flash-W4A8"

        <span id="a3-minimax-m3-1-flash-w4a8"></span>

        本教程使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 [MiniMax-M3.1-Flash-W4A8](https://www.modelscope.cn/models/vllm-ascend/MiniMax-M3.1-Flash-W4A8) 并接入 UCM。

        <h2>1. 启动 Docker 容器</h2>

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持 MiniMax-M3.1-Flash 且适配 Atlas 800I A3 的 **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

        <h2>2. 配置 UCM</h2>

        在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        <h2>3. 启动在线服务</h2>

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M3.1-Flash.html)。按官方 A3 示例要求，将 `HCCL_IF_IP` 设为当前节点的主机通信 IP。

        在**容器内**执行：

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

        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        <h2>4. 调用 API</h2>

        服务就绪后，打开**第二个宿主机终端**：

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

        预期返回 HTTP 200，模型列表包含 `minimax-m3.1-flash`，Chat Completions 响应包含 `choices` 字段。

=== "A5"

    本教程使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [MiniMax-M3.1-Flash-W8A8-MXFP8](https://www.modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8-mxfp8) 并接入 UCM。

    <h2>1. 启动 Docker 容器</h2>

    将 `MODEL_PATH` 设为本地模型目录。[快速开始](../../../quick_start/index.md#vllm-ascend)的选择器不列出 A5，因此 `IMAGE` 直接使用 UCM v0.11.0rc1 发布的 A5 **UCM 镜像**，在**宿主机**执行：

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

    该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

    <h2>2. 配置 UCM</h2>

    在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

    - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
    - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
    - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

    参数定义见[配置参数](../../../../reference/config-parameters.md)。

    <h2>3. 启动在线服务</h2>

    服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M3.1-Flash.html)。

    在**容器内**执行：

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

    `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

    | 字段 | 作用 |
    | --- | --- |
    | `kv_connector` | 选择 `UCMConnector`。 |
    | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
    | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
    | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

    <h2>4. 调用 API</h2>

    服务就绪后，打开**第二个宿主机终端**：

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

    预期返回 HTTP 200，模型列表包含 `minimax-m3.1-flash`，Chat Completions 响应包含 `choices` 字段。

=== "H100"

    本教程使用预构建 Docker 镜像，在 NVIDIA H100 上通过 vLLM 部署 `MiniMax-M3` 并接入 UCM。

    <h2>1. 启动 Docker 容器</h2>

    将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

    <h2>2. 配置 UCM</h2>

    在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

    - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
    - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
    - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

    参数定义见[配置参数](../../../../reference/config-parameters.md)。

    <h2>3. 启动在线服务</h2>

    在**容器内**执行：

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

    `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

    | 字段 | 作用 |
    | --- | --- |
    | `kv_connector` | 选择 `UCMConnector`。 |
    | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
    | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
    | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

    <h2>4. 调用 API</h2>

    服务就绪后，打开**第二个宿主机终端**：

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

    预期返回 HTTP 200，模型列表包含 `minimax-m3`，Chat Completions 响应包含 `choices` 字段。
