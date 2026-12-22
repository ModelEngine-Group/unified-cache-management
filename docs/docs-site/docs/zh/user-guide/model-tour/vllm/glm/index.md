# GLM 系列模型

=== "A2"

    === "GLM-4.7-W8A8-floatmtp"

        本教程使用预构建 Docker 镜像，在 Atlas 800 A2 上通过 vLLM-Ascend 部署 [GLM-4.7-W8A8-floatmtp](https://www.modelscope.cn/models/Eco-Tech/GLM-4.7-W8A8-floatmtp) 并接入 UCM。

        ## 1. 启动 Docker 容器

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持 GLM-4.7 且匹配 Ascend 硬件的 **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM4.x.html)。

        在**容器内**执行：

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

        预期返回 HTTP 200，模型列表包含 `glm`，Chat Completions 响应包含 `choices` 字段。

    === "GLM-5.2-w4a8c8"

        <span id="a2-glm-5-2-w4a8c8"></span>

        本节使用预构建 Docker 镜像，在单个 Atlas 800 A2 节点（8 卡 TP8）上通过 vLLM-Ascend 0.34.0rc1 部署 [GLM-5.2-w4a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.2-w4a8c8) 并接入 UCM（同时提供 Connector v1 与 Connector v2 配置）。

        ## 1. 启动 Docker 容器

        将 `MODEL_PATH` 设为本地模型目录，并从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持该模型的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**宿主机**执行：

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.2-w4a8c8
        export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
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

        ## 2. 配置 UCM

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

        ## 3. 启动在线服务

        在**容器内**执行：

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

        `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_module_path` | Connector v1 使用 `ucm.integration.vllm.ucm_connector`，Connector v2 使用 `ucm.integration.vllm.v2.ucm_connector`。 |
        | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`（v1）或 `/workspace/ucm_config_v2.yaml`（v2）。 |

        ## 4. 调用 API

        服务就绪后，打开**第二个宿主机终端**：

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

        预期返回 HTTP 200，模型列表包含 `glm52`，Chat Completions 响应包含 `choices` 字段。

    === "GLM-5.3-Flash"

        <span id="a2-glm-5-3-flash-w8a8"></span>

        本节在 Atlas 800 A2 上通过 vLLM-Ascend 部署 GLM-5.3-Flash 并接入 UCM。vLLM-Ascend 0.30.0、0.32.0rc1 与 0.34.0rc1 按[官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.3-Flash.html)使用 [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) 跨两个 A2 节点以 DP2（每节点 1 个 DP rank、节点内 TP8）部署；0.35.0rc1 提供基于 [`GLM-5.3-Flash-w4a8`](https://www.modelscope.cn/models/macdoor/GLM-5.3-Flash-w4a8) 的单机 8 卡 TP8 方案。请按镜像对应的 vLLM-Ascend 版本（0.30.0、0.32.0rc1、0.34.0rc1、0.35.0rc1）选择页签。

        === "vLLM-Ascend 0.30.0"

            <span id="a2-glm-5-3-flash-w8a8-0-30-0"></span>

            官方教程：[vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.30.0 匹配的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行（2 个节点（3.1）/ 4 个节点（3.2））：

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            两个 A2 节点跨节点 DP2（每节点 1 个 DP rank、节点内 TP8）。在**每个节点**的容器内执行；节点 1 以 `--data-parallel-start-rank 1` 无头启动。

            节点 0（API 服务节点）：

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

            节点 1 以 `--data-parallel-start-rank 1` 无头启动：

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

            **3.2 PD 分离（PD Disaggregation）**

            四个 A2 节点：Prefill P0/P1（DP2/TP8）、Decode D0/D1（DP8/TP2）。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 公共模板** - 在 P0、P1 保存为 `run_p.sh`：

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

            **P0 wrapper** - 在 P0 保存为 `run_p0.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE0_IP>"
            export NIC_NAME="<PREFILL_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--api-server-count 1"
            exec bash ./run_p.sh "$@"
            ```

            **P1 wrapper** - 在 P1 保存为 `run_p1.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE1_IP>"
            export NIC_NAME="<PREFILL_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
            exec bash ./run_p.sh "$@"
            ```

            **启动两个 Prefill rank**：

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

            **Decode 公共模板** - 在 D0、D1 保存为 `run_d.sh`：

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

            **D0 wrapper** - 在 D0 保存为 `run_d0.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE0_IP>"
            export NIC_NAME="<DECODE_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **D1 wrapper** - 在 D1 保存为 `run_d1.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE1_IP>"
            export NIC_NAME="<DECODE_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **启动 Decode rank**：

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

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8081`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        === "vLLM-Ascend 0.32.0rc1"

            <span id="a2-glm-5-3-flash-w8a8-0-32-0rc1"></span>

            官方教程：[vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.32.0rc1 匹配的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行（2 个节点（3.1）/ 4 个节点（3.2））：

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            两个 A2 节点跨节点 DP2（每节点 1 个 DP rank、节点内 TP8）。在**每个节点**的容器内执行；节点 1 以 `--data-parallel-start-rank 1` 无头启动。

            节点 0（API 服务节点）：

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

            节点 1 以 `--data-parallel-start-rank 1` 无头启动：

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

            **3.2 PD 分离（PD Disaggregation）**

            四个 A2 节点：Prefill P0/P1（DP2/TP1/PCP8）、Decode D0/D1（DP8/TP2）。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 公共模板** - 在 P0、P1 保存为 `run_p.sh`：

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

            **P0 wrapper** - 在 P0 保存为 `run_p0.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE0_IP>"
            export NIC_NAME="<PREFILL_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--api-server-count 1"
            exec bash ./run_p.sh "$@"
            ```

            **P1 wrapper** - 在 P1 保存为 `run_p1.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE1_IP>"
            export NIC_NAME="<PREFILL_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
            exec bash ./run_p.sh "$@"
            ```

            **启动两个 Prefill rank**：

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

            **Decode 公共模板** - 在 D0、D1 保存为 `run_d.sh`：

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

            **D0 wrapper** - 在 D0 保存为 `run_d0.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE0_IP>"
            export NIC_NAME="<DECODE_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **D1 wrapper** - 在 D1 保存为 `run_d1.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE1_IP>"
            export NIC_NAME="<DECODE_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **启动 Decode rank**：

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

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8081`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        === "vLLM-Ascend 0.34.0rc1"

            <span id="a2-glm-5-3-flash-w8a8-0-34-0rc1"></span>

            官方教程：[vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.34.0rc1 匹配的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行（2 个节点（3.1）/ 4 个节点（3.2））：

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            两个 A2 节点跨节点 DP2（每节点 1 个 DP rank、节点内 TP8）。在**每个节点**的容器内执行；节点 1 以 `--data-parallel-start-rank 1` 无头启动。

            节点 0（API 服务节点）：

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

            节点 1 以 `--data-parallel-start-rank 1` 无头启动：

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

            **3.2 PD 分离（PD Disaggregation）**

            四个 A2 节点：Prefill P0/P1（DP2/TP1/PCP8）、Decode D0/D1（DP8/TP2）。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 公共模板** - 在 P0、P1 保存为 `run_p.sh`：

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

            **P0 wrapper** - 在 P0 保存为 `run_p0.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE0_IP>"
            export NIC_NAME="<PREFILL_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--api-server-count 1"
            exec bash ./run_p.sh "$@"
            ```

            **P1 wrapper** - 在 P1 保存为 `run_p1.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<PREFILL_NODE1_IP>"
            export NIC_NAME="<PREFILL_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
            exec bash ./run_p.sh "$@"
            ```

            **启动两个 Prefill rank**：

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

            **Decode 公共模板** - 在 D0、D1 保存为 `run_d.sh`：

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

            **D0 wrapper** - 在 D0 保存为 `run_d0.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE0_IP>"
            export NIC_NAME="<DECODE_NODE0_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **D1 wrapper** - 在 D1 保存为 `run_d1.sh`：

            ```bash
            #!/usr/bin/env bash
            export LOCAL_IP="<DECODE_NODE1_IP>"
            export NIC_NAME="<DECODE_NODE1_NIC>"
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
            exec bash ./run_d.sh "$@"
            ```

            **启动 Decode rank**：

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

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8081`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        === "vLLM-Ascend 0.35.0rc1"

            <span id="a2-glm-5-3-flash-0-35-0rc1"></span>

            本节在单个 Atlas 800 A2 节点（8 卡 TP8）上部署 [`GLM-5.3-Flash-w4a8`](https://www.modelscope.cn/models/macdoor/GLM-5.3-Flash-w4a8) 并接入 UCM。该权重是面向昇腾 910B 的 GLM-5.3-Flash W4A8 量化版本。下方 Connector v1 方案已在 **vLLM-Ascend nightly v0.35.0rc** 与**源码编译的 UCM `develop`** 上验证；同时列出 Connector v2 配置，但本次验证仅覆盖 Connector v1。

            ## 1. 启动 Docker 容器

            验证用方案以标准 vLLM-Ascend nightly v0.35.0rc 容器为基础，在容器内从官方 `develop` 源码编译安装 UCM。将 `MODEL_PATH` 设为本地 W4A8 权重目录，`UCM_SOURCE` 设为本地 UCM 源码检出目录，`IMAGE` 设为镜像仓库中适用于 Atlas 800 A2 的 vLLM-Ascend nightly v0.35.0rc 镜像完整引用。在**宿主机**执行：

            ```bash
            export MODEL_PATH=/data/weights/GLM-5.3-Flash-w4a8
            export UCM_SOURCE=/path/to/unified-cache-management
            export IMAGE='<适用于 Atlas 800 A2 的 vLLM-Ascend nightly v0.35.0rc 镜像完整引用>'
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

            随后在**容器内**从源码安装 UCM：

            ```bash
            cd /workspace/unified-cache-management
            export PLATFORM=ascend
            python -m pip install -v -e . --no-build-isolation
            python -c 'import ucm; print(ucm.__file__)'
            ```

            `PLATFORM=ascend` 选择 Atlas A2 构建目标。请使用包含混合线性注意力连接器的 UCM `develop` 版本。构建依赖和网络要求见[从源码构建和安装 UCM](../../../../developer-guide/build_from_source.md)。该 editable 安装仅在当前容器生命周期内有效；`/data/ucm` 下的缓存数据独立持久化。

            ## 2. 配置 UCM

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

            !!! note "按实际文件系统容量设置 `posix_capacity_gb`"
                `posix_capacity_gb` 既要能放入实际可用的 POSIX 文件系统，也要足以让 UCM 垃圾回收正常工作。使用 `--max-model-len 65536` 验证本模型时，`128` GiB 被拒绝并提示 `Minimum recommended: 479GB`；在 2 TiB 文件系统上预留 `1024` GiB 可正常运行。示例中的 `10240` GiB 以具有相应可用空间为前提，请勿直接照搬到更小的磁盘。

            参数定义见[配置参数](../../../../reference/config-parameters.md)。

            ## 3. 启动在线服务

            在**容器内**执行：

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

            `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

            | 字段 | 作用 |
            | --- | --- |
            | `kv_connector` | 选择 `UCMConnector`。 |
            | `kv_connector_module_path` | Connector v1 使用 `ucm.integration.vllm.ucm_connector`，Connector v2 使用 `ucm.integration.vllm.v2.ucm_connector`。 |
            | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
            | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`（v1）或 `/workspace/ucm_config_v2.yaml`（v2）。 |

            ## 4. 调用 API

            服务就绪后，打开**第二个宿主机终端**：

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

            预期返回 HTTP 200，模型列表包含 `glm53`，Chat Completions 响应包含 `choices` 字段。

            **验证记录**

            上述 Connector v1 方案已在单台 Atlas 800 A2 节点（8×Ascend 910B3，每 NPU 64 GiB HBM）上，使用 vLLM-Ascend nightly v0.35.0rc 和 UCM `develop` 提交 `73d05e0255a99caf8f117a09089b86b3b28ca07a` 完成端到端验证：

            - 6297 tokens 的冷请求返回 HTTP 200，UCM 在 HBM 与外部缓存中均未命中；随后异步持久化 9 个逻辑块（396 个分片）到 Posix，`save_bytes_total` 增加 253,460,480 字节。
            - 用 `SIGKILL` 结束全部 vLLM 进程并保留同一外部缓存目录，重新启动后复放完全相同的请求，返回 HTTP 200。`ucm_hit_tokens_total` 增加 5760（占 6297 的 91.47%），`posix_s2h_bytes_total` 增加 264,601,600 字节，`cache_posix_load_success_shards_total` 增加 915；最终回答与冷请求一致。
            - UCM 指标通过 `/metrics` 暴露。上述数据仅用于单次功能性的缓存复用验证，不代表性能评测或全量基准结果。该启动配置下最终回答一致，但不同重启间的自由推理轨迹不保证逐位一致。

            !!! note "v0.35 nightly 实测现象"
                UCM 可能提示尚无针对 vLLM 0.35.0 的专属补丁列表，并且对 `vllm-ascend` 包元数据的版本归一结果可能与源码版本不同。在本组合上 UCM 仍成功初始化 `UCMHybridLinearAttentionLayerWiseConnector`，并完成上述外部缓存复用。HugeTLB 内存不可用时 UCM 会回退到普通页并打印警告；共享缓存缓冲区可能因此需要容器具备足够内存。

        Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。3.2 的请求统一走 `<PROXY_IP>:8081` 的代理。

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
        | `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
        | `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        ## 5. 性能测试数据

        - 来源：仅数据　｜　测试点：6 条
        - 镜像 v0.32.0rc1：基线 v0.10.0 ｜ 部署 双机16卡 ｜ 6 条

        **镜像 v0.32.0rc1**

        | 输入 | 输出 | 请求 | 并发 | TTFT基线(ms) | TTFT-UCM(ms) | TTFT提升 | TPOT基线(ms) | TPOT-UCM(ms) | TPOT提升 | 吞吐基线(TPS) | 吞吐UCM(TPS) | 吞吐提升 |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 10 | 128 | 3,513.2 | 3,761.2 | -7.1% | 21.10 | 21.00 | +0.5% | 1,319.6 | 1,345.8 | +2.0% |
        | 32768 | 512 | 128 | 128 | 193,772.4 | 38,584.6 | +80.1% | 278.60 | 73.00 | +73.8% | 661.3 | 2,751.2 | +316.1% |
        | 65536 | 512 | 5 | 64 | 23,279.3 | 5,058.9 | +78.3% | 38.30 | 22.60 | +41.0% | 477.9 | 1,159.7 | +142.7% |
        | 65536 | 512 | 64 | 64 | 193,327.5 | 29,612.5 | +84.7% | 314.30 | 73.60 | +76.6% | 689.1 | 3,429.1 | +397.6% |
        | 131072 | 512 | 2 | 64 | 5,412.1 | 5,519.9 | -2.0% | 17.60 | 18.20 | -3.4% | 1,135.8 | 1,081.1 | -4.8% |
        | 131072 | 512 | 32 | 64 | 210,789.0 | 30,608.5 | +85.5% | 319.50 | 68.30 | +78.6% | 655.6 | 3,536.2 | +439.4% |

    === "GLM-5.3-w8a8c8"

        本节在 Atlas 800 A2 上通过 vLLM-Ascend 部署 [GLM-5.3-w8a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8) 并接入 UCM。按[官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html)，该权重需四个 A2 节点以 DP4（每节点 1 个 DP rank、节点内 TP8）部署，以下步骤在**每个节点**执行。

        ## 1. 启动 Docker 容器

        将 `MODEL_PATH` 设为本地模型目录，并从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持该模型的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行：

        ```bash
        export MODEL_PATH=/data/weights/GLM-5.3-w8a8c8
        export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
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

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html)。

        在**每个节点**的容器内执行：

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

        预期返回 HTTP 200，模型列表包含 `glm`，Chat Completions 响应包含 `choices` 字段。

        ## 5. 性能测试数据

        - 来源：仅数据　｜　测试点：6 条
        - 镜像 v0.32.0rc1：基线 v0.10.0 ｜ 部署 4机32卡 ｜ 6 条

        **镜像 v0.32.0rc1**

        | 输入 | 输出 | 请求 | 并发 | TTFT基线(ms) | TTFT-UCM(ms) | TTFT提升 | TPOT基线(ms) | TPOT-UCM(ms) | TPOT提升 | 吞吐基线(TPS) | 吞吐UCM(TPS) | 吞吐提升 |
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

        本教程使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) 并接入 UCM。第 3 节按 vLLM-Ascend 版本（0.30.0、0.32.0rc1、0.34.0rc1）分别给出启动命令，请选择与镜像匹配的页签。

        === "vLLM-Ascend 0.30.0"

            <span id="a3-glm-5-3-flash-w8a8-0-30-0"></span>

            官方教程：[vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.30.0 匹配的 A3 **UCM 镜像**地址到 `IMAGE`。在每个节点的**宿主机**执行（1 个节点（3.1）/ 2 个节点（3.2））：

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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            单个 A3 节点，TP16。在**容器内**执行。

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

            **3.2 PD 分离（PD Disaggregation）**

            两个 A3 节点：Prefill DP2/TP8、Decode DP4/TP4。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 模板** - 在 Prefill 节点保存为 `run_p.sh`：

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

            **启动 Prefill 引擎**：

            ```bash
            python launch_online_dp.py \
              --template ./run_p.sh \
              --dp-size 2 \
              --tp-size 8 \
              --dp-address "<PREFILL_NODE_IP>" \
              --vllm-start-port 9081
            ```

            **Decode 模板** - 在 Decode 节点保存为 `run_d.sh`：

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

            **启动 Decode 引擎**：

            ```bash
            python launch_online_dp.py \
              --template ./run_d.sh \
              --dp-size 4 \
              --tp-size 4 \
              --dp-address "<DECODE_NODE_IP>" \
              --vllm-start-port 9900
            ```

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8081`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        === "vLLM-Ascend 0.32.0rc1"

            <span id="a3-glm-5-3-flash-w8a8-0-32-0rc1"></span>

            官方教程：[vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.32.0rc1 匹配的 A3 **UCM 镜像**地址到 `IMAGE`。在每个节点的**宿主机**执行（1 个节点（3.1）/ 2 个节点（3.2））：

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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            单个 A3 节点，TP16。在**容器内**执行。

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

            **3.2 PD 分离（PD Disaggregation）**

            两个 A3 节点：Prefill DP2/TP1/PCP8、Decode DP8/TP2。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 模板** - 在 Prefill 节点保存为 `run_p.sh`：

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

            **启动 Prefill 引擎**：

            ```bash
            python launch_online_dp.py \
              --template ./run_p.sh \
              --dp-size 2 \
              --tp-size 1 \
              --pcp-size 8 \
              --dp-address "<PREFILL_NODE_IP>" \
              --vllm-start-port 9081
            ```

            **Decode 模板** - 在 Decode 节点保存为 `run_d.sh`：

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

            **启动 Decode 引擎**：

            ```bash
            python launch_online_dp.py \
              --template ./run_d.sh \
              --dp-size 8 \
              --tp-size 2 \
              --dp-address "<DECODE_NODE_IP>" \
              --vllm-start-port 9900
            ```

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8081`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        === "vLLM-Ascend 0.34.0rc1"

            <span id="a3-glm-5-3-flash-w8a8-0-34-0rc1"></span>

            官方教程：[vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.34.0rc1 匹配的 A3 **UCM 镜像**地址到 `IMAGE`。在每个节点的**宿主机**执行（1 个节点（3.1）/ 2 个节点（3.2））：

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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            单个 A3 节点，TP16。在**容器内**执行。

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

            **3.2 PD 分离（PD Disaggregation）**

            两个 A3 节点：Prefill DP1/TP1/PCP16、Decode DP16/TP1。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 模板** - 在 Prefill 节点保存为 `run_p.sh`：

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

            **启动 Prefill 引擎**：

            ```bash
            python3 launch_online_dp.py \
              --template ./run_p.sh \
              --dp-size 1 \
              --tp-size 1 \
              --pcp-size 16 \
              --dp-address "<PREFILL_NODE_IP>" \
              --vllm-start-port 9081
            ```

            **Decode 模板** - 在 Decode 节点保存为 `run_d.sh`：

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

            **启动 Decode 引擎**：

            ```bash
            python3 launch_online_dp.py \
              --template ./run_d.sh \
              --dp-size 16 \
              --tp-size 1 \
              --dp-address "<DECODE_NODE_IP>" \
              --vllm-start-port 9900
            ```

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8081`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。3.2 的请求统一走 `<PROXY_IP>:8081` 的代理。

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
        | `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
        | `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |
=== "A5"

    === "GLM-5.3-w4a4c8-mxfp4"

        === "v0.35.0rc1"

            <span id="a5-glm-5-3-w4a4c8-mxfp4-v0350rc1"></span>

            在单机 8 卡 Ascend A5（950PR 或 950DT）上部署 `GLM-5.3-w4a4c8-mxfp4`，采用 TP8 + EP。服务名为 `glm`。

            ## 1. 启动 Docker 容器

            在安装了 Ascend Docker Runtime 的宿主机上，将 `MODEL_PATH` 设为本地权重目录，将 `IMAGE` 替换为包含 UCM 和 vLLM-Ascend v0.35.0rc1 的 A5 镜像地址。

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

            ## 2. 配置 UCM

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

            ## 3. 启动在线服务

            在同一容器内执行以下命令。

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

            ## 4. 调用 API

            服务就绪后，在宿主机另开终端，检查服务状态并发送请求。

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

            响应应包含 `choices`。按[验证外部缓存](../../../observability/verify-cache.md)检查 UCM 命中。

    === "GLM-5.3-Flash-w8a8-mxfp8"

        <span id="950dt-glm-5-3-flash-w8a8-mxfp8"></span>

        本教程使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) 并接入 UCM。

        === "vLLM-Ascend 0.30.0"

            <span id="950dt-glm-5-3-flash-w8a8-mxfp8-0-30-0"></span>

            官方教程：[vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录。[快速开始](../../../quick_start/index.md#vllm-ascend)的选择器不列出 A5，因此 `IMAGE` 使用 UCM v0.11.0rc1 发布的 A5 **UCM 镜像**（vLLM-Ascend 0.30.0）。在每个节点的**宿主机**执行（1 个节点（3.1）/ 2 个节点（3.2））：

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

            该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            单个 950DT 节点，TP8。在**容器内**执行。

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

            **3.2 PD 分离（PD Disaggregation）**

            两个 950DT 节点，1P1D：Prefill DP1/TP8、Decode DP8/TP1。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 模板** - 在 Prefill 节点保存为 `run_dp_template.sh`：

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

            **Decode 模板** - 在 Decode 节点保存为 `run_dp_template.sh`：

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

            **启动引擎** - 先在 Prefill 节点执行，再在 Decode 节点执行：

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

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8000`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        === "vLLM-Ascend 0.32.0rc1"

            <span id="950dt-glm-5-3-flash-w8a8-mxfp8-0-32-0rc1"></span>

            官方教程：[vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录。[快速开始](../../../quick_start/index.md#vllm-ascend)的选择器不列出 A5，因此 `IMAGE` 需使用基于 vLLM-Ascend 0.32.0rc1 的 A5 **UCM 镜像**（`docker.io/unifiedcachemanager/vllm-ascend:0.32.0rc1-a5-ucm-<ucm-version>`）；若尚未发布，请使用该版本的官方 A5 镜像，并在[容器内安装 UCM](../../../quick_start/index.md#vllm-ascend-wheel)。在每个节点的**宿主机**执行（1 个节点（3.1）/ 2 个节点（3.2））：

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

            该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            单个 950DT 节点，TP8。在**容器内**执行。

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

            **3.2 PD 分离（PD Disaggregation）**

            两个 950DT 节点，1P1D：Prefill TP1/PCP8/DP1、Decode TP1/PCP1/DP8。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 模板** - 在 Prefill 节点保存为 `run_dp_template.sh`：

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

            **Decode 模板** - 在 Decode 节点保存为 `run_dp_template.sh`：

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

            **启动引擎** - 先在 Prefill 节点执行，再在 Decode 节点执行：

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

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8000`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        === "vLLM-Ascend 0.34.0rc1"

            <span id="950dt-glm-5-3-flash-w8a8-mxfp8-0-34-0rc1"></span>

            官方教程：[vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录。[快速开始](../../../quick_start/index.md#vllm-ascend)的选择器不列出 A5，因此 `IMAGE` 需使用基于 vLLM-Ascend 0.34.0rc1 的 A5 **UCM 镜像**（`docker.io/unifiedcachemanager/vllm-ascend:0.34.0rc1-a5-ucm-<ucm-version>`）；若尚未发布，请使用该版本的官方 A5 镜像，并在[容器内安装 UCM](../../../quick_start/index.md#vllm-ascend-wheel)。在每个节点的**宿主机**执行（1 个节点（3.1）/ 2 个节点（3.2））：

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

            该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            单个 950DT 节点，TP8。在**容器内**执行。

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

            **3.2 PD 分离（PD Disaggregation）**

            两个 950DT 节点，1P1D：Prefill TP1/PCP8/DP1、Decode TP1/PCP1/DP8。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 模板** - 在 Prefill 节点保存为 `run_dp_template.sh`：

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

            **Decode 模板** - 在 Decode 节点保存为 `run_dp_template.sh`：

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

            **启动引擎** - 先在 Prefill 节点执行，再在 Decode 节点执行：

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

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8000`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        === "vLLM-Ascend 0.35.0rc1"

            <span id="950dt-glm-5-3-flash-w8a8-mxfp8-0-35-0rc1"></span>

            官方教程：[vLLM-Ascend 0.35.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/GLM5.3-Flash.html)

            ## 1. 启动 Docker 容器

            将 `MODEL_PATH` 设为本地模型目录。[快速开始](../../../quick_start/index.md#vllm-ascend)的选择器不列出 A5，因此 `IMAGE` 需使用基于 vLLM-Ascend 0.35.0rc1 的 A5 **UCM 镜像**（`docker.io/unifiedcachemanager/vllm-ascend:0.35.0rc1-a5-ucm-<ucm-version>`）；若尚未发布，请使用该版本的官方 A5 镜像，并在[容器内安装 UCM](../../../quick_start/index.md#vllm-ascend-wheel)。在每个节点的**宿主机**执行（1 个节点（3.1）/ 2 个节点（3.2））：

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

            该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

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

            每个页签均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。3.1 为非分离部署，3.2 为 PD 分离（UCM 只接在 Prefill 侧）。

            **3.1 PD 混合（Mixed Prefill/Decode）**

            单个 950DT 节点，TP8。在**容器内**执行。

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

            **3.2 PD 分离（PD Disaggregation）**

            两个 950DT 节点，1P1D：Prefill TP1/PCP8/DP1、Decode TP1/PCP1/DP8。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

            **Prefill 模板** - 在 Prefill 节点保存为 `run_dp_template.sh`：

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

            **Decode 模板** - 在 Decode 节点保存为 `run_dp_template.sh`：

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

            **启动引擎** - 先在 Prefill 节点执行，再在 Decode 节点执行：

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

            **启动 Proxy** - 所有端点健康后执行：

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

            ## 4. 调用 API

            服务就绪后，在**第二个宿主机终端**执行。3.1 用节点 API（`<NODE_IP>:7800`），3.2 用 Proxy（`<PROXY_IP>:8000`）：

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

            返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

        Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。3.2 的请求统一走 `<PROXY_IP>:8000` 的代理。

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
        | `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
        | `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
        | `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
        | `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
        | `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        ## 5. 性能测试数据

        - 来源：双方　｜　测试点：6 条
        - 镜像 v0.30.0：基线 v0.10.0 ｜ 部署 双机1P1D ｜ 6 条

        **镜像 v0.30.0**

        | 输入 | 输出 | 请求 | 并发 | TTFT基线(ms) | TTFT-UCM(ms) | TTFT提升 | TPOT基线(ms) | TPOT-UCM(ms) | TPOT提升 | 吞吐基线(TPS) | 吞吐UCM(TPS) | 吞吐提升 |
        |---|---|---|---|---|---|---|---|---|---|---|---|---|
        | 32768 | 512 | 10 | 200 | 2,021.8 | 2,253.1 | -11.4% | 73.10 | 82.80 | -13.3% | 446.8 | 404.3 | -9.5% |
        | 32768 | 512 | 200 | 200 | 234,498.2 | 68,802.4 | +70.7% | 307.20 | 122.70 | +60.1% | 746.5 | 1,710.1 | +129.1% |
        | 65536 | 512 | 15 | 128 | 5,883.1 | 6,083.5 | -3.4% | 106.90 | 114.60 | -7.2% | 850.3 | 838.5 | -1.4% |
        | 65536 | 512 | 100 | 128 | 243,516.5 | 70,372.6 | +71.1% | 352.60 | 134.10 | +62.0% | 711.7 | 1,845.6 | +159.3% |
        | 131072 | 512 | 5 | 64 | 4,239.2 | 4,486.2 | -5.8% | 83.00 | 77.30 | +6.9% | 803.8 | 794.1 | -1.2% |
        | 131072 | 512 | 64 | 64 | 300,092.8 | 92,200.7 | +69.3% | 338.50 | 140.90 | +58.4% | 784.0 | 1,970.9 | +151.4% |

    === "GLM-5.3-W8A8C8-mxfp8"

        本节在 A5 上以 PD 分离方式部署 GLM5.2 / GLM5.3 并接入 UCM，覆盖两个并列场景：**Context Below 1M**与 **1M 长上下文**。两者的 KV 路径均采用[传输连接器与 UCM 组合](../../../capabilities/pd-disaggregation/distributed.md)：Prefill 侧用 `MultiConnector` 组合两个子 connector——`MooncakeConnectorV2` 把当前请求的 KV 发送给 Decode，`UCMConnector` 从外部存储加载并保存可复用的前缀块；Decode 侧只运行 Mooncake consumer，**完全不感知 UCM**。这样 Prefill 可以复用前缀，而不要求 Decode 读取 UCM 存储。

        ## 1. 上下文长度小于1M

        <span id="a5-glm-5-3-w8a8c8-034rc"></span>

        基于 **vLLM-Ascend 0.34rc**，部署 GLM5.2 的 Context Below 1M 场景（`--max-model-len 135000`）。布局、脚本与参数对照 [vLLM-Ascend GLM5.2 官方教程](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#51-context-below-1m)的 2P1D 拓扑。

        ### 1.1 启动容器

        Context Below 1M 场景使用 vLLM-Ascend 0.34rc 官方 A5 镜像，在每个节点启动容器（参考 [vLLM-Ascend 官方教程 Installation](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#4-installation)）。命令依赖宿主机安装的 **Ascend Docker Runtime**（读取 `ASCEND_VISIBLE_DEVICES`，未安装时容器内看不到 NPU）：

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

        Prefill 侧引擎运行 `UCMConnector`，需要带 UCM 的镜像与配置挂载：从[快速开始](../../../quick_start/index.md#vllm-ascend)选择基于 vLLM-Ascend 0.34rc 的 UCM 镜像替换 `$IMAGE`（或在官方镜像内安装 UCM），并额外挂载 `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` 与 `pd.yaml` 中 `storage_backends` 指向的共享存储目录。Decode 侧不感知 UCM，可直接使用官方镜像。

        ### 1.2 拓扑

        2P1D：两个独立 Prefill 实例 + 一个 Decode 组。每个 Prefill 实例为 PP2 × TP1 × PCP8，跨两个八卡节点——P0/P1 构成第一个实例，P2/P3 构成第二个；P0、P2 暴露 Prefill API，P1、P3 以 `--headless` 运行。Decode 为 DP16 × TP1，跨 D0/D1 两节点，每节点 8 个本地 rank（全局 rank 0–15）。Prefill 使用 1 个 MTP token；Decode 使用 5 个 MTP token、360 token 批预算、每 rank 60 序列。

        ### 1.3 配置 UCM（仅 Prefill 侧）

        在**每个 Prefill 节点**的引擎环境保存为 `/etc/ucm/pd.yaml`；Decode 节点不需要此文件。`storage_backends` 指向 Prefill 实例间共享的文件系统——P0–P3 挂同一存储时，任一 Prefill 实例都能复用其他实例写入的前缀块：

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

        - `use_layerwise: false` 采用**异步整存取**：KV 以整张量为单位异步加载与保存，而非 layerwise 的逐层搬运。
        - `posix_capacity_gb: 20480` 设置共享 L3 容量预算；`psync` 引擎搭配 `posix_data_trans_concurrency: 32` 控制读并发。
        - 本方案中 Decode 不读取 UCM 存储，无需 UCM 配置与 `UCM_CONFIG_FILE`。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        ### 1.4 准备脚本

        在每个 Decode 节点准备 `launch_online_dp.py`。它向 `run_dp_template.sh` 传递 7 个位置参数：`$1` 可见设备、`$2` API 端口、`$3` 全局 DP size、`$4` 全局 DP rank、`$5` DP master IP、`$6` DP RPC 端口、`$7` TP size。与模板放在同一目录启动，不要无参调用模板。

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
                parser.error("此配置每节点暴露八个设备")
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

        #### 1.4.1 Prefill 模板

        两份模板分别用于 PP rank 0（部署在 P0/P2，对外提供 API）与 PP rank 1（部署在 P1/P3，以 `--headless` 启动）：

        ```bash
        #!/usr/bin/env bash

        : "${MODEL_PATH:?Set the checkpoint path on every node}"
        : "${LOCAL_IP:?Set this node address}"
        : "${NIC_NAME:?Set the matching network interface}"
        local_ip="$LOCAL_IP"
        nic_name="$NIC_NAME"
        # P0/P1 使用 <P0_IP>；P2/P3 使用 <P2_IP>。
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

        与 PP rank 0 模板相比有三处差异：`--node-rank 1`、`--kv-transfer-config` 中 `engine_id` 为 `"1"`、结尾追加 `--headless`，其余逐行相同：

        ```bash
        #!/usr/bin/env bash

        : "${MODEL_PATH:?Set the checkpoint path on every node}"
        : "${LOCAL_IP:?Set this node address}"
        : "${NIC_NAME:?Set the matching network interface}"
        local_ip="$LOCAL_IP"
        nic_name="$NIC_NAME"
        # P0/P1 使用 <P0_IP>；P2/P3 使用 <P2_IP>。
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

        #### 1.4.2 Decode 模板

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

        ### 1.5 启动引擎

        在各节点导出节点相关的 `MODEL_PATH`、`LOCAL_IP`、`NIC_NAME` 与共享的 `D0_IP`；Prefill 模板内设置 `PP_MASTER_IP`（P0/P1 用 P0 的 IP，P2/P3 用 P2 的 IP）。每个命令在对应节点独立终端执行：先启动两个 Prefill 实例的全部 4 个 PP rank 与两个 Decode 节点，再等待 API 就绪。

        ```bash
        # Prefill 节点 0/1/2/3（各自终端，按节点放置对应模板）
        bash run_dp_template.sh
        ```

        ```bash
        # Decode 节点 0（全局 rank 0–7）
        python launch_online_dp.py --dp-size 16 --tp-size 1 --dp-size-local 8 \
            --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 16600 --vllm-start-port 8000

        # Decode 节点 1（全局 rank 8–15）
        python launch_online_dp.py --dp-size 16 --tp-size 1 --dp-size-local 8 \
            --dp-rank-start 8 --dp-address "$D0_IP" --dp-rpc-port 16600 --vllm-start-port 8000
        ```

        ### 1.6 启动代理

        所有 API 就绪后，在独立代理节点（vLLM-Ascend 容器内）启动负载代理。只注册 P0、P2 两个 Prefill 端点——P1、P3 为 headless，不得注册为 API 端点；Decode 需注册全部 16 个端点（每节点端口 8000–8007）：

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

        使用 `glm` 作为模型名向代理发送冒烟请求：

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

        ### 1.7 KV 路径说明

        | 字段 | 作用 |
        | --- | --- |
        | `kv_connector: MultiConnector` | 仅 Prefill 侧：组合多个子 connector。 |
        | 子项 `MooncakeConnectorV2`（`kv_producer`，`kv_port: 29100`） | 把当前请求的 KV 经 `use_ascend_direct` 直连发给 Decode，声明 prefill/decode 拓扑。 |
        | 子项 `UCMConnector`（`kv_both` + `UCM_CONFIG_FILE`） | Prefill 侧外部缓存：加载并保存可复用的前缀块。 |
        | Decode 侧 `MooncakeConnectorV2`（`kv_consumer`，`kv_port: 29200`） | 只接收 KV 传输，不加载 UCM YAML，不感知 UCM。 |

        与官方教程的差异仅在 Prefill 的 `--kv-transfer-config`：外层换成 `MultiConnector`，在原 `MooncakeConnectorV2` 生产者子项之外追加 `UCMConnector` 子项；Decode 侧配置与官方完全一致。Mooncake 的 `kv_port`、`engine_id`、`use_ascend_direct` 与拓扑声明块全部保留。UCM 缓存为 best-effort 前缀复用，不参与请求级 P→D 交接；复用效果验证见[传输连接器与 UCM 组合](../../../capabilities/pd-disaggregation/distributed.md)。

        ## 2. 1M 长上下文版本

        <span id="a5-glm-5-3-w8a8c8-030"></span>

        本小节基于 **vLLM-Ascend 0.30**，部署 GLM5.3 的 1M 长上下文场景（`--max_model_len 1048576`）。与上文 Context Below 1M（0.34rc）不同：Prefill 为 **TP8 × PP2** 跨两节点、无 PCP；Decode 为 **TP8 × DCP8**（`--decode-context-parallel-size 8 --cp-kv-cache-interleave-size 128`）。KV 路径仍为"传输连接器与 UCM 组合"：Prefill 侧 `MultiConnector` 组合 MooncakeConnectorV2（P→D 传输）与 UCMConnector（前缀缓存），Decode 侧仅 Mooncake consumer，**不感知 UCM**。Mooncake 端口为 P:30000 / D:30300；P 侧 MultiConnector 的 `engine_id` 按所在 DP rank 填写（两个 Prefill 实例分别填 `"0"`、`"1"`）。UCM 配置沿用 1.3 节的 `/etc/ucm/pd.yaml`。

        ### 2.1 启动容器

        使用 vLLM-Ascend 0.30 官方 A5 镜像，在每个节点启动容器（多节点环境逐节点执行，参考 [vLLM-Ascend 官方教程 Installation](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.2.html#4-installation)）：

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

        Prefill 侧引擎运行 `UCMConnector`，需要带 UCM 的镜像与配置挂载：从[快速开始](../../../quick_start/index.md#vllm-ascend)选择基于 vLLM-Ascend 0.30 的 UCM 镜像替换 `$IMAGE`（或在官方镜像内安装 UCM），并额外挂载 `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` 与 `pd.yaml` 中 `storage_backends` 指向的共享存储目录。Decode 侧不感知 UCM，可直接使用官方镜像。

        ### 2.2 Prefill 模板

        ```bash
        # 清除代理环境变量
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

        # 自动获取配置（按节点实际网卡与 IP 填写，或由部署脚本自动获取）
        nic_name="<网卡名>"
        local_ip="<本机 IP>"

        # 以下环境变量无需修改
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

        # 缓存禁用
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

        PP rank 1 节点执行相同命令，将 `--node-rank` 改为 `1`、`--master-addr` 指向 rank 0 节点的 IP，并追加 `--headless`；第二个 Prefill 实例把 MultiConnector 的 `engine_id` 换成 `"1"`。

        ### 2.3 Decode 模板

        ```bash
        source /root/.bashrc
        export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
        export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
        export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

        unset ftp_proxy
        unset https_proxy
        unset http_proxy
        unset HCCL_INTRA_ROCE_ENABLE

        # 自动获取配置（按节点实际网卡与 IP 填写，或由部署脚本自动获取）
        nic_name="<网卡名>"
        local_ip="<本机 IP>"

        # 以下环境变量无需修改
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

        # 缓存禁用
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

        启动顺序与上文相同：先拉起各 Prefill PP rank 与 Decode 实例（`launch_online_dp.py` 以 `$1`–`$7` 位置参数批量启动），再由负载代理注册各实例端点，最后以 `glm` 为模型名发送冒烟请求验证。

=== "H100"

    === "GLM-5.3-Flash"

        <span id="h100-glm-5-3-flash"></span>

        本教程使用预构建 Docker 镜像，在 8 × NVIDIA H100 80GB 上通过 vLLM 0.35.0 部署 `GLM-5.3-Flash` 并接入 UCM。

        ## 1. 启动 Docker 容器

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

        ## 2. 配置 UCM

        在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/GLM-5.3-Flash/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 128` 限制并发传输任务数。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        ## 3. 启动在线服务

        在**容器内**执行：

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

        预期返回 HTTP 200，模型列表包含 `zai-org/GLM-5.3-Flash`，Chat Completions 响应包含 `choices` 字段。

    === "GLM-5.3-W4A8"

        <span id="h100-glm-5-3-w4a8"></span>

        本教程使用预构建 Docker 镜像，在 8 × NVIDIA H100 80GB 上通过 vLLM 0.35.0 部署 `GLM-5.3-W4A8` 并接入 UCM。

        ## 1. 启动 Docker 容器

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

        ## 2. 配置 UCM

        在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/GLM-5.3-W4A8/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 128` 限制并发传输任务数。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        ## 3. 启动在线服务

        在**容器内**执行：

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

        预期返回 HTTP 200，模型列表包含 `zai-org/GLM-5.3`，Chat Completions 响应包含 `choices` 字段。
