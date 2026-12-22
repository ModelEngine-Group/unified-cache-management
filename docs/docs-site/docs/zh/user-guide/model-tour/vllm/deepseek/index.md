# DeepSeek 系列模型

=== "A2"

    === "DeepSeek-V4-Flash-w8a8-mtp"

        本教程使用预构建 Docker 镜像，在 Atlas 800 A2 上通过 vLLM-Ascend 部署 [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) 并接入 UCM。

        ## 1. 启动 Docker 容器

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持 DeepSeek V4 的 A2 兼容 **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html)。

        在**容器内**执行：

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

        预期返回 HTTP 200，模型列表包含 `dsv4`，Chat Completions 响应包含 `choices` 字段。

    === "DeepSeek-V4-Flash-0731-w8a8（单机 8 卡）"

        <span id="a2-deepseek-v4-flash-0731"></span>

        本节使用预构建 Docker 镜像，在单个 Atlas 800 A2 节点（8 卡 TP8）上通过 vLLM-Ascend 0.34.0rc1 部署 [DeepSeek-V4-Flash-0731-w8a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8) 并接入 UCM（同时提供 Connector v1 与 Connector v2 配置）。

        <h3>1. 启动 Docker 容器</h3>

        将 `MODEL_PATH` 设为本地模型目录，并从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持该模型的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**宿主机**执行：

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731-w8a8
        export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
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

        <h3>2. 配置 UCM</h3>

        在**容器内**执行，按所用连接器版本创建 UCM 配置文件：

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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎。Connector v2 额外通过 `chunk_size: 512` 指定逻辑 chunk 粒度，并通过 `cache_buffer_capacity_gb: 128` 配置主机内存缓存容量（GiB）。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        <h3>3. 启动在线服务</h3>

        在**容器内**执行：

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

        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | Connector v1 使用 `ucm.integration.vllm.ucm_connector`，Connector v2 使用 `ucm.integration.vllm.v2.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`（v1）或 `/workspace/ucm_config_v2.yaml`（v2）。 |

        <h3>4. 调用 API</h3>

        服务就绪后，打开**第二个宿主机终端**：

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

        预期返回 HTTP 200，模型列表包含 `dsv4`，Chat Completions 响应包含 `choices` 字段。

    === "DeepSeek-V4-Flash-0731-w8a8（2P2D）"

        本节使用预构建 Docker 镜像，在 Atlas 800 A2 上通过 vLLM-Ascend 部署 [DeepSeek-V4-Flash-0731-w8a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-0731-w8a8) 并接入 UCM。服务以 2P2D PD 分离架构部署在四个 A2 节点（2 Prefill + 2 Decode）。

        <h3>1. 启动 Docker 容器</h3>

        将 `MODEL_PATH` 设为本地模型目录，并从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持该模型的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行：

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731-w8a8
        export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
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

        <h3>2. 配置 UCM</h3>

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

        <h3>3. 启动在线服务</h3>

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html)。

        采用 2P2D PD 分离部署，共四个 A2 节点：Prefill 为 ExternalDP2 x PCP8 x TP1（每节点 1 个引擎），Decode 为 DP16 x TP1（每节点 8 个引擎）。

        **节点 P（Prefill）** - 在每个 Prefill 节点的容器内执行：

        ```bash
        set -euo pipefail
        nic_name="<NETWORK_INTERFACE>"
        local_ip="<THIS_PREFILL_NODE_IP>"
        head_ip="<PREFILL_NODE_A_IP>"
        p_rank=0  # Prefill 节点 B 上改为 1。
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

        **节点 D（Decode）** - 在每个 Decode 节点的容器内执行：

        ```bash
        set -euo pipefail
        nic_name="<NETWORK_INTERFACE>"
        local_ip="<THIS_DECODE_NODE_IP>"
        head_ip="<DECODE_NODE_A_IP>"
        model_path=/data/weights/DeepSeek-V4-Flash-0731-w8a8
        rank_offset=0  # Decode 节点 B 上改为 8。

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

        **PD 代理** - 待所有端点就绪后，启动负载均衡代理：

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

        Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeHybridConnector` 串联，KV 卸载与 P-to-D 传输并行生效。请求统一走 `<PROXY_IP>:18590` 的代理。


        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        <h3>4. 调用 API</h3>

        待 Prefill、Decode 与代理就绪后，在**第二个宿主机终端**执行：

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

        预期返回 HTTP 200，模型列表包含 `dsv4`，Chat Completions 响应包含 `choices` 字段。

        ## 5. 性能测试数据

        - 来源：仅数据　｜　测试点：4 条
        - 镜像 v0.32.0rc1：基线 v0.10.0 ｜ 部署 四机32卡PD ｜ 4 条

        **镜像 v0.32.0rc1**

        | 输入 | 输出 | 请求 | 并发 | TTFT基线(ms) | TTFT-UCM(ms) | TTFT提升 | TPOT基线(ms) | TPOT-UCM(ms) | TPOT提升 | 吞吐基线(TPS) | 吞吐UCM(TPS) | 吞吐提升 |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 18 | 36 | 14,383.8 | 5,745.7 | +60.1% | 25.40 | 27.70 | -9.1% | 449.0 | 731.0 | +62.8% |
        | 32768 | 512 | 180 | 36 | 50,580.3 | 7,324.0 | +85.5% | 25.80 | 28.90 | -12.0% | 534.5 | 1,535.5 | +187.3% |
        | 131072 | 512 | 4 | 8 | 6,799.2 | 6,111.5 | +10.1% | 26.40 | 25.10 | +4.9% | 764.7 | 796.4 | +4.1% |
        | 131072 | 512 | 80 | 8 | 45,864.3 | 10,814.6 | +76.4% | 26.00 | 28.30 | -8.8% | 535.9 | 1,261.6 | +135.4% |

    === "DeepSeek-V4.1-Flash-1017-w4a8"

        <span id="a2-deepseek-v4-1-flash-1017"></span>

        本节在单个 Atlas 800 A2 节点（8 卡承载完整权重）上通过 vLLM-Ascend 部署 [DeepSeek-V4.1-Flash-1017-w4a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8) 并接入 UCM（同时提供 Connector v1 与 Connector v2 配置），与测试时的单机部署方式一致；服务参数参考 [官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)。

        <h3>1. 启动 Docker 容器</h3>

        将 `MODEL_PATH` 设为本地模型目录，并从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持该模型的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**宿主机**执行：

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017-w4a8
        export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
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

        <h3>2. 配置 UCM</h3>

        在**容器内**执行，按所用连接器版本创建 UCM 配置文件：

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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎；Connector v1 使用 `posix_data_trans_concurrency: 32` 限制并发传输任务数，Connector v2 使用 `cache_buffer_capacity_gb: 128` 配置主机内存缓存容量（GiB）。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        <h3>3. 启动在线服务</h3>

        在**容器内**执行：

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

        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | Connector v1 使用 `ucm.integration.vllm.ucm_connector`，Connector v2 使用 `ucm.integration.vllm.v2.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`（v1）或 `/workspace/ucm_config_v2.yaml`（v2）。 |

        <h3>4. 调用 API</h3>

        服务就绪后，打开**第二个宿主机终端**：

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

        预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

        <h3>5. 性能测试数据</h3>

        - 来源：仅数据　｜　测试点：6 条
        - 镜像 v0.32.0rc1：基线 v0.10.0 ｜ 部署 单机8卡 ｜ 6 条

        **镜像 v0.32.0rc1**

        | 输入 | 输出 | 请求 | 并发 | TTFT基线(ms) | TTFT-UCM(ms) | TTFT提升 | TPOT基线(ms) | TPOT-UCM(ms) | TPOT提升 | 吞吐基线(TPS) | 吞吐UCM(TPS) | 吞吐提升 |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 22 | 45 | 7,556.7 | 7,950.7 | -5.2% | 60.10 | 64.00 | -6.5% | 1,943.0 | 1,879.8 | -3.3% |
        | 32768 | 512 | 220 | 45 | 98,923.8 | 4,306.5 | +95.6% | 280.50 | 92.40 | +67.1% | 747.0 | 3,403.6 | +355.6% |
        | 131072 | 512 | 5 | 11 | 7,989.8 | 8,382.9 | -4.9% | 55.80 | 64.40 | -15.4% | 1,771.4 | 1,681.1 | -5.1% |
        | 131072 | 512 | 50 | 11 | 93,388.4 | 7,672.7 | +91.8% | 265.30 | 79.50 | +70.0% | 778.1 | 3,472.5 | +346.3% |
        | 256000 | 512 | 2 | 5 | 8,599.6 | 9,291.4 | -8.0% | 38.90 | 43.20 | -11.1% | 2,128.3 | 2,022.3 | -5.0% |
        | 256000 | 512 | 20 | 5 | 82,323.0 | 10,600.6 | +87.1% | 234.60 | 68.50 | +70.8% | 762.2 | 3,354.4 | +340.1% |

=== "A3"

    === "DeepSeek-V4.1-Flash-1017-w4a8"

        本教程使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 [DeepSeek-V4.1-Flash-1017-w4a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8) 并接入 UCM。

        <h3>1. 启动 Docker 容器</h2>

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持 DeepSeek V4.1 的 A3 兼容 **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

        <h3>2. 配置 UCM</h2>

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

        <h3>3. 启动在线服务</h2>

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)。

        在**容器内**执行：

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

        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        <h3>4. 调用 API</h2>

        服务就绪后，打开**第二个宿主机终端**：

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

        预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

    === "DeepSeek-V4-Flash-w8a8-mtp"

        本节使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) 并接入 UCM。拓扑沿用该模型家族的官方 A3 单机配置；MTP 权重使用 `mtp` 投机解码，替代官方示例中的 DSpark 变体。

        <h3>1. 启动 Docker 容器</h3>

        将 `MODEL_PATH` 设为本地模型目录，并从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持该模型的 A3 兼容 **UCM 镜像**引用填入 `IMAGE`。在**宿主机**执行：

        ```bash
        export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8-mtp
        export IMAGE='<A3 UCM 镜像完整引用，来自快速开始>'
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

        <h3>2. 配置 UCM</h3>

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

        <h3>3. 启动在线服务</h3>

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html)。

        在**容器内**执行：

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

        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        <h3>4. 调用 API</h3>

        服务就绪后，打开**第二个宿主机终端**：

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

        预期返回 HTTP 200，模型列表包含 `dsv4`，Chat Completions 响应包含 `choices` 字段。

=== "A5"

    === "DeepSeek-V4.1-Flash-1017"

        === "v0.34.0rc1"

            本教程使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [DeepSeek-V4.1-Flash-1017](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) 并接入 UCM。

            <h3>1. 启动 Docker 容器</h2>

            在宿主机上设置本地权重目录和包含 UCM 与 vLLM-Ascend v0.34.0rc1 的 A5 镜像地址。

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

            该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

            <h3>2. 配置 UCM</h2>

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

            <h3>3. 启动在线服务</h2>

            服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)。

            在**容器内**执行：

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

            `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

            | 字段 | 作用 |
            | --- | --- |
            | `kv_connector` | 选择 `UCMConnector`。 |
            | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
            | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
            | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

            <h3>4. 调用 API</h2>

            服务就绪后，打开**第二个宿主机终端**：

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

            预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

        === "v0.35.0rc1"

            <span id="a5-deepseek-v4-1-flash-1017-v0350rc1"></span>

            在单机 8 卡 Ascend A5（950PR 或 950DT）上部署 `DeepSeek-V4.1-Flash-1017`，采用 DP8 + EP。服务名为 `dsv41`。

            <h3>1. 启动 Docker 容器</h3>

            在安装了 Ascend Docker Runtime 的宿主机上，将 `MODEL_PATH` 设为本地权重目录，将 `IMAGE` 替换为包含 UCM 和 vLLM-Ascend v0.35.0rc1 的 A5 镜像地址。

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

            <h3>2. 配置 UCM</h3>

            在容器内创建配置文件，按缓存盘可用空间调整 `posix_capacity_gb`。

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

            <h3>3. 启动在线服务</h3>

            在同一容器内执行以下命令。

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

            <h3>4. 调用 API</h3>

            服务就绪后，在宿主机另开终端，检查服务状态并发送请求。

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

            响应应包含 `choices`。按[验证外部缓存](../../../observability/verify-cache.md)检查 UCM 命中。

    === "DeepSeek-V4-Flash-0731"

        === "v0.34.0rc1"

            本节使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) 并接入 UCM。

            <h3>1. 启动 Docker 容器</h3>

            在宿主机上设置本地权重目录和包含 UCM 与 vLLM-Ascend v0.34.0rc1 的 A5 镜像地址。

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

            该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

            <h3>2. 配置 UCM</h3>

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

            <h3>3. 启动在线服务</h3>

            服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html)。

            在**容器内**执行：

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

            `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

            | 字段 | 作用 |
            | --- | --- |
            | `kv_connector` | 选择 `UCMConnector`。 |
            | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
            | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
            | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

            <h3>4. 调用 API</h3>

            服务就绪后，打开**第二个宿主机终端**：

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

            预期返回 HTTP 200，模型列表包含 `dsv4`，Chat Completions 响应包含 `choices` 字段。

            <h3>5. 性能测试数据</h3>

            - 来源：仅数据　｜　测试点：11 条
            - 镜像 v0.30.0：基线 v0.10.0, v0.9.0 ｜ 部署 单机8卡 ｜ 11 条

            **镜像 v0.30.0**

            | 输入 | 输出 | 请求 | 并发 | TTFT基线(ms) | TTFT-UCM(ms) | TTFT提升 | TPOT基线(ms) | TPOT-UCM(ms) | TPOT提升 | 吞吐基线(TPS) | 吞吐UCM(TPS) | 吞吐提升 |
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

            在单机 8 卡 Ascend A5（950PR 或 950DT）上部署 `DeepSeek-V4-Flash-0731`，采用 DP8 + EP。服务名为 `dsv4`。

            <h3>1. 启动 Docker 容器</h3>

            在安装了 Ascend Docker Runtime 的宿主机上，将 `MODEL_PATH` 设为本地权重目录，将 `IMAGE` 替换为包含 UCM 和 vLLM-Ascend v0.35.0rc1 的 A5 镜像地址。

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

            <h3>2. 配置 UCM</h3>

            在容器内创建配置文件，按缓存盘可用空间调整 `posix_capacity_gb`。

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

            <h3>3. 启动在线服务</h3>

            在同一容器内执行以下命令。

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

            <h3>4. 调用 API</h3>

            服务就绪后，在宿主机另开终端，检查服务状态并发送请求。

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

            响应应包含 `choices`。按[验证外部缓存](../../../observability/verify-cache.md)检查 UCM 命中。

    === "DeepSeek-V4.1-Flash"

        本节使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [DeepSeek-V4.1-Flash](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash) 并接入 UCM。服务以 1P1D PD 分离架构部署在两个 950DT 节点。

        <h3>1. 启动 Docker 容器</h3>

        将 `MODEL_PATH` 设为本地模型目录。`IMAGE` 使用 UCM v0.11.0rc1 发布的 A5 **UCM 镜像**。在**每个节点**的宿主机执行：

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

        该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

        <h3>2. 配置 UCM</h3>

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

        <h3>3. 启动在线服务</h3>

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)。

        采用 1P1D PD 分离部署，两个 950DT 节点：Prefill 与 Decode 均为 DP8/TP1/EP8（每节点 8 个引擎进程，API 端口 7100-7107）。

        **节点 P（Prefill）** - 在 Prefill 节点的容器内执行：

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

        **节点 D（Decode）** - 在 Decode 节点的容器内执行：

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

        **PD 代理** - 待所有端点就绪后，启动负载均衡代理：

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

        Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联。请求统一走 `<PROXY_IP>:1999` 的代理。


        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        <h3>4. 调用 API</h3>

        待 Prefill、Decode 与代理就绪后，在**第二个宿主机终端**执行：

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

        预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

        <h3>5. 性能测试数据</h3>

        - 来源：仅数据　｜　测试点：6 条
        - 镜像 v0.30.0：基线 v0.10.0 ｜ 部署 双机16卡PD ｜ 6 条

        **镜像 v0.30.0**

        | 输入 | 输出 | 请求 | 并发 | TTFT基线(ms) | TTFT-UCM(ms) | TTFT提升 | TPOT基线(ms) | TPOT-UCM(ms) | TPOT提升 | 吞吐基线(TPS) | 吞吐UCM(TPS) | 吞吐提升 |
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

        本教程使用预构建 Docker 镜像，在 8 × NVIDIA H100 80GB 上通过 vLLM 0.35.0 部署 [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) 并接入 UCM。

        <h3>1. 启动 Docker 容器</h3>

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

        <h3>2. 配置 UCM</h3>

        在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/DeepSeek-V4-Flash-0731/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 128` 限制并发传输任务数。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        <h3>3. 启动在线服务</h3>

        在**容器内**执行：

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

        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        <h3>4. 调用 API</h3>

        服务就绪后，打开**第二个宿主机终端**：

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

        预期返回 HTTP 200，模型列表包含 `deepseek-ai/DeepSeek-V4-Flash-0731`，Chat Completions 响应包含 `choices` 字段。

    === "DeepSeek-V4.1-Flash-1017"

        <span id="h100-deepseek-v4-1-flash-1017"></span>

        本教程使用预构建 Docker 镜像，在 8 × NVIDIA H100 80GB 上通过 vLLM 0.35.0 部署 `DeepSeek-V4.1-Flash-1017` 并接入 UCM。

        <h3>1. 启动 Docker 容器</h3>

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

        <h3>2. 配置 UCM</h3>

        在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/DeepSeek-V4.1-Flash-1017/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 128` 限制并发传输任务数。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        <h3>3. 启动在线服务</h3>

        在**容器内**执行：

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

        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        <h3>4. 调用 API</h3>

        服务就绪后，打开**第二个宿主机终端**：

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

        预期返回 HTTP 200，模型列表包含 `deepseek-ai/DeepSeek-V4.1-Flash-1017`，Chat Completions 响应包含 `choices` 字段。
