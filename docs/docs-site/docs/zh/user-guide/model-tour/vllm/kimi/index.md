# Kimi

vLLM Ascend 已发布的 Moonshot AI Kimi 模型教程。

[支持矩阵](../../../support-matrix/index.md)列出 Kimi-K3 与 Kimi-K3.1-Pro 支持 A5 950DT，对应 vLLM-Ascend 0.34.0rc1。本页只覆盖这些组合。官方引擎教程说明引擎的使用方式，并不单独证明该模型的 UCM 外部缓存行为已经通过验证。

=== "A5 950DT"

    === "Kimi-K3"

        本教程使用预构建 Docker 镜像，在 950DT 产品上通过 vLLM-Ascend 部署 `Kimi-K3` 并接入 UCM。已验证的混合部署跨 4 个节点，每个节点 8 张卡（DP4/TP8）。Kimi K3 只支持 Model Runner V2，因此每个节点都要设置 `VLLM_USE_V2_MODEL_RUNNER=1`。

        ## 1. 启动 Docker 容器

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制 950DT 兼容的 **UCM 镜像**地址到 `IMAGE`，在**每个节点**执行：

        ```bash
        export MODEL_PATH=/data/weights/Kimi-K3
        export IMAGE='<full 950DT UCM image reference from Quickstart>'
        export CONTAINER_NAME=kimik3-ucm-950dt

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
            -v "$MODEL_PATH:/data/weights/Kimi-K3:ro" \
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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并持久化到 `/data/ucm/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        ## 3. 启动在线服务

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Kimi-K3.html)。先启动 Node 0，再启动各 worker 节点。

        **Node 0**

        ```bash
        # 需要按目标环境修改的取值。
        export MODEL_PATH=<YOUR_MODEL_PATH>
        export LOCAL_IP=<NODE0_LOCAL_IP>
        export NIC_NAME=<NODE0_NIC_NAME>
        export PORT=<SERVICE_PORT>
        export RPC_PORT=<DP_RPC_PORT>
        export DRAFT_MODEL_PATH=<YOUR_DRAFT_MODEL_PATH>

        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_BUFFSIZE=800
        export HCCL_IF_IP=$LOCAL_IP
        export HCCL_SOCKET_IFNAME=$NIC_NAME
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export GLOO_SOCKET_IFNAME=$NIC_NAME
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":7,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":true}' \
          "$DRAFT_MODEL_PATH"
        )"

        vllm serve $MODEL_PATH \
            --served-model-name kimi-k3 \
            --port $PORT \
            --allowed-local-media-path / \
            --trust-remote-code \
            --tensor-parallel-size 8 \
            --data-parallel-size 4 \
            --data-parallel-size-local 1 \
            --data-parallel-address $LOCAL_IP \
            --data-parallel-rpc-port $RPC_PORT \
            --enable-prefix-caching \
            --enable-expert-parallel \
            --max-num-seqs 16 \
            --max-model-len 131072 \
            --max-num-batched-tokens 24576 \
            --gpu-memory-utilization 0.9 \
            --speculative-config "$SPECULATIVE_CONFIG" \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --mm-processor-cache-gb 0 \
            --additional-config '{"enable_cpu_binding":true, "enable_flashcomm1":true}' \
            --mm-encoder-tp-mode data \
            --limit-mm-per-prompt '{"vision_chunk": 2}' \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'
        ```

        **Nodes 1-3**

        把 `LOCAL_IP`、`NIC_NAME` 设为当前节点，`NODE0_IP` 设为 Node 0，`DP_START_RANK` 设为 `1`、`2` 或 `3`。

        ```bash
        export MODEL_PATH=<YOUR_MODEL_PATH>
        export LOCAL_IP=<WORKER_LOCAL_IP>
        export NODE0_IP=<NODE0_LOCAL_IP>
        export NIC_NAME=<WORKER_NIC_NAME>
        export PORT=<SERVICE_PORT>
        export RPC_PORT=<DP_RPC_PORT>
        export DP_START_RANK=<1_OR_2_OR_3>
        export DRAFT_MODEL_PATH=<YOUR_DRAFT_MODEL_PATH>

        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_BUFFSIZE=800
        export HCCL_IF_IP=$LOCAL_IP
        export HCCL_SOCKET_IFNAME=$NIC_NAME
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export GLOO_SOCKET_IFNAME=$NIC_NAME
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":7,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":true}' \
          "$DRAFT_MODEL_PATH"
        )"

        vllm serve $MODEL_PATH \
            --headless \
            --served-model-name kimi-k3 \
            --port $PORT \
            --allowed-local-media-path / \
            --trust-remote-code \
            --tensor-parallel-size 8 \
            --data-parallel-size 4 \
            --data-parallel-size-local 1 \
            --data-parallel-start-rank $DP_START_RANK \
            --data-parallel-address $NODE0_IP \
            --data-parallel-rpc-port $RPC_PORT \
            --enable-prefix-caching \
            --enable-expert-parallel \
            --max-num-seqs 16 \
            --max-model-len 131072 \
            --max-num-batched-tokens 24576 \
            --gpu-memory-utilization 0.9 \
            --speculative-config "$SPECULATIVE_CONFIG" \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --mm-processor-cache-gb 0 \
            --additional-config '{"enable_cpu_binding":true, "enable_flashcomm1":true}' \
            --mm-encoder-tp-mode data \
            --limit-mm-per-prompt '{"vision_chunk": 2}' \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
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
        | `kv_role` | `kv_both` 同时启用缓存加载与保存。 |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

        ## 4. 调用 API

        4 个 DP rank 全部就绪后，打开**第二个宿主机终端**，向 Node 0 的 API 端点发送请求：

        ```bash
        curl --fail http://<NODE0_LOCAL_IP>:<SERVICE_PORT>/v1/models

        curl --fail-with-body http://<NODE0_LOCAL_IP>:<SERVICE_PORT>/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "kimi-k3",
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

        预期返回 HTTP 200，响应中包含 `choices` 字段。Node 1 到 Node 3 是 headless worker，不直接接收 HTTP 请求。

    === "Kimi-K3.1-Pro"

        本教程使用预构建 Docker 镜像，在 950DT 产品上通过 vLLM-Ascend 部署 `Kimi-K3.1-Pro` 并接入 UCM。Kimi K3.1 Pro 以 PD 分离集群部署：1 个 4 节点 Prefill 实例 + 1 个 4 节点 Decode 实例。

        ## 1. 启动 Docker 容器

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制 950DT 兼容的 **UCM 镜像**地址到 `IMAGE`，在**每个节点**执行：

        ```bash
        export MODEL_PATH=/data/weights/Kimi-K3.1-Pro-w4a8-mxfp
        export IMAGE='<full 950DT UCM image reference from Quickstart>'
        export CONTAINER_NAME=kimik31pro-ucm-950dt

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
            -v "$MODEL_PATH:/data/weights/Kimi-K3.1-Pro-w4a8-mxfp:ro" \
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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并持久化到 `/data/ucm/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        ## 3. 启动在线服务

        [官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Kimi-K3.1-Pro.html)提供 Prefill 与 Decode 两份模板，均使用 `MooncakeConnectorV2`。保持模板不变，在两侧都接入 UCM：

        - 在每个 Prefill、Decode 节点导出 `ENABLE_UCM_PATCH=1` 和 `UCM_LOG_PATH=/data/ucm/log`。
        - 把外层 `kv_connector` 改为 `MultiConnector`，并在 `connectors` 列表中于 `MooncakeConnectorV2` 之后追加 UCM 连接器：

        ```json
        {
          "kv_connector": "UCMConnector",
          "kv_role": "kv_both",
          "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
          "kv_connector_extra_config": {
            "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
          }
        }
        ```

        外层 `kv_role` 仍为 Prefill 的 `kv_producer` 与 Decode 的 `kv_consumer`。连接器串联方式与 Proxy 请参考 [PD 分离](../../../capabilities/pd-disaggregation/index.md)。

        ## 4. 调用 API

        Prefill、Decode 引擎与 Proxy 全部就绪后，打开**第二个宿主机终端**，向 Proxy 发送请求：

        ```bash
        export SERVICE_URL="http://<PROXY_IP>:<PROXY_PORT>"

        curl --fail "$SERVICE_URL/v1/models"

        curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "kimi-k3.1-pro",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_tokens": 1024
            }'
        ```

        预期返回 HTTP 200，响应中包含 `choices` 字段。
