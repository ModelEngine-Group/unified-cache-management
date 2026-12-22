# Kimi

vLLM Ascend 已发布的 Moonshot AI Kimi 模型教程。

[支持矩阵](../../../support-matrix/index.md)列出 Kimi-K3 与 Kimi-K3.1-Pro 支持 A5 950DT，对应 vLLM-Ascend 0.34.0rc1。本页只覆盖这些组合。官方引擎教程说明引擎的使用方式，并不单独证明该模型的 UCM 外部缓存行为已经通过验证。

=== "A5 950DT"

    === "Kimi-K3"

        <span id="950dt-kimi-k3"></span>

        本教程使用预构建 Docker 镜像，在 950DT 产品上通过 vLLM-Ascend 部署 `Kimi-K3` 并接入 UCM。Kimi K3 只支持 Model Runner V2，因此每个节点都要设置 `VLLM_USE_V2_MODEL_RUNNER=1`。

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

        **3.1 混合部署（Mixed Prefill/Decode）**

        已验证的混合部署跨 4 个节点，每个节点 8 张卡（DP4/TP8）。先启动 Node 0，再启动各 worker 节点。

        服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Kimi-K3.html)。

        **Node 0**

        ```bash
        # Values that must be adapted to the target environment.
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

        **3.2 PD 分离（PD Disaggregation）**

        已验证的 PD 分离示例使用 1 个 Prefill 实例（P0-P3，DP1/TP8/PP4，层划分 `24,24,24,21`）和 1 个 Decode 实例（D0-D3，DP4/TP8），共 8 个节点。只在 Prefill 侧的 `MultiConnector` 中于 `MooncakeConnectorV2` 之后串入 UCM；Decode 侧保持官方只有 Mooncake 的连接器（P 到 D 的 KV 传输走 Mooncake，UCM 只用于 Prefill 的 prefix cache）。

        把下面的 Prefill 模板保存为 `run_dp_template.sh` 放在 P0-P3，把 Decode 模板保存为 `run_dp_template.sh` 放在 D0-D3。模板保留官方的位置参数，UCM 侧唯一的改动是在 **Prefill** 模板的 `--kv-transfer-config` 的 `connectors` 列表末尾追加 `UCMConnector`；Decode 模板与官方完全一致，不需要 `ENABLE_UCM_PATCH`。

        **Prefill 模板**

        ```bash
        #!/usr/bin/env bash
        # Prefill engine template: save as run_dp_template.sh on P0-P3.
        KV_PORT=<PREFILL_KV_PORT>

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY
        nic_name=<PREFILL_NIC_NAME>
        local_ip=<PREFILL_LOCAL_IP>

        export DRAFT_MODEL_PATH=<YOUR_DRAFT_MODEL_PATH>
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_BUFFSIZE=800
        export HCCL_IF_IP=${local_ip}
        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export HCCL_SOCKET_IFNAME=${nic_name}
        export ASCEND_RT_VISIBLE_DEVICES=$1
        export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:$LD_LIBRARY_PATH
        export GLOO_SOCKET_IFNAME=${nic_name}
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export PYTHONHASHSEED=0
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_HOST_IP=${local_ip}
        export VLLM_PP_LAYER_PARTITION="24,24,24,21"
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":7,"draft_tensor_parallel_size":'"$7"',"draft_sample_method":"greedy","enforce_eager":true}' \
          "$DRAFT_MODEL_PATH"
        )"

        vllm serve <YOUR_MODEL_PATH> \
            --host 0.0.0.0 \
            --port $2 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size $3 \
            --pipeline-parallel-size 4 \
            --nnodes 4 \
            --node-rank $4 \
            --distributed-executor-backend mp \
            --master-addr "$5" \
            --master-port "$6" \
            --tensor-parallel-size $7 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3 \
            --max-model-len 262144 \
            --max-num-batched-tokens 16384 \
            --max-num-seqs 32 \
            --enforce-eager \
            --trust-remote-code \
            --gpu-memory-utilization 0.80 \
            --speculative-config "$SPECULATIVE_CONFIG" \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --enable-prefix-caching \
            --additional-config '{"enable_flashcomm1":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_shared_expert_dp":true}' \
            --limit-mm-per-prompt '{"vision_chunk": 2}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_port": "'"$KV_PORT"'",
                    "kv_connector_extra_config": {
                      "prefill": {
                        "dp_size": 1,
                        "tp_size": '"$7"',
                        "pp_size": 4
                      },
                      "decode": {
                        "dp_size": 4,
                        "tp_size": '"$7"'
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

        **Decode 模板**

        ```bash
        #!/usr/bin/env bash
        # Decode engine template: save as run_dp_template.sh on D0-D3.
        KV_PORT=<DECODE_KV_PORT>

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY
        nic_name=<DECODE_NIC_NAME>
        local_ip=<DECODE_LOCAL_IP>

        export DRAFT_MODEL_PATH=<YOUR_DRAFT_MODEL_PATH>
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_BUFFSIZE=800
        export HCCL_IF_IP=${local_ip}
        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export HCCL_SOCKET_IFNAME=${nic_name}
        export ASCEND_RT_VISIBLE_DEVICES=$1
        export LD_LIBRARY_PATH=/usr/local/Ascend/ascend-toolkit/latest/python/site-packages/mooncake:$LD_LIBRARY_PATH
        export GLOO_SOCKET_IFNAME=${nic_name}
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export VLLM_USE_V2_MODEL_RUNNER=1

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":7,"draft_tensor_parallel_size":'"$7"',"draft_sample_method":"greedy","enforce_eager":false}' \
          "$DRAFT_MODEL_PATH"
        )"

        vllm serve <YOUR_MODEL_PATH> \
            --host 0.0.0.0 \
            --port $2 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --data-parallel-size $3 \
            --data-parallel-rank $4 \
            --data-parallel-address $5 \
            --data-parallel-rpc-port $6 \
            --tensor-parallel-size $7 \
            --cp-kv-cache-interleave-size 768 \
            --block-size 768 \
            --enable-expert-parallel \
            --seed 1024 \
            --served-model-name kimi-k3 \
            --max-model-len 262144 \
            --max-num-batched-tokens 768 \
            --max-num-seqs 32 \
            --trust-remote-code \
            --gpu-memory-utilization 0.90 \
            --speculative-config "$SPECULATIVE_CONFIG" \
            --mm-encoder-tp-mode data \
            --mm-processor-cache-gb 1 \
            --skip-mm-profiling \
            --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
            --enable-prefix-caching \
            --additional-config '{"multistream_overlap_shared_expert":true,"enable_mlapo":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
            --limit-mm-per-prompt '{"vision_chunk":2}' \
            --kv-transfer-config '{
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": "'"$KV_PORT"'",
              "kv_connector_extra_config": {
                "prefill": {
                  "dp_size": 1,
                  "tp_size": '"$7"',
                  "pp_size": 4
                },
                "decode": {
                  "dp_size": 4,
                  "tp_size": '"$7"'
                }
              }
            }'
        ```

        **启动引擎**

        模板的第一个参数传 `0,1,2,3,4,5,6,7`。Prefill 的 rank 1-3 需要在模板里加 `--headless`；保持 `--nnodes 4`、PP4、TP8 与层划分一致，先启动 master 再启动 worker。

        ```bash
        # Prefill nodes P0-P3: DP1/TP8/PP4, one PP stage per node.
        python launch_online_dp.py \
            --dp-size 1 \
            --tp-size 8 \
            --dp-size-local 1 \
            --dp-rank-start <PREFILL_NODE_RANK> \
            --dp-address <PREFILL_MASTER_IP> \
            --dp-rpc-port <PREFILL_DP_RPC_PORT> \
            --vllm-start-port <PREFILL_API_PORT>

        # Decode nodes D0-D3: DP4/TP8, one DP rank per node.
        python launch_online_dp.py \
            --dp-size 4 \
            --tp-size 8 \
            --dp-size-local 1 \
            --dp-rank-start <DECODE_DP_RANK> \
            --dp-address <DECODE_MASTER_IP> \
            --dp-rpc-port <DECODE_DP_RPC_PORT> \
            --vllm-start-port <DECODE_API_PORT>
        ```

        **启动 Proxy**

        P0 的 API 与 4 个 Decode API 全部就绪后，在 Proxy 节点启动负载均衡代理，并把 P0 注册为 Prefill 端点：

        ```bash
        python '<VLLM_ASCEND_SOURCE_DIR>/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py' \
            --host 0.0.0.0 \
            --port '<PROXY_PORT>' \
            --workers 1 \
            --prefiller-hosts '<P0_IP>' \
            --prefiller-ports '<P0_API_PORT>' \
            --decoder-hosts '<D0_IP>' '<D1_IP>' '<D2_IP>' '<D3_IP>' \
            --decoder-ports '<D0_API_PORT>' '<D1_API_PORT>' '<D2_API_PORT>' '<D3_API_PORT>'
        ```

        ## 4. 调用 API

        服务就绪后，打开**第二个宿主机终端**。混合部署填 Node 0 的 API 地址；PD 分离填 Proxy 地址（Proxy 会把请求转发到 P0 和 4 个 Decode 节点）：

        ```bash
        export SERVICE_URL="http://<NODE0_LOCAL_IP_OR_PROXY_IP>:<PORT>"

        curl --fail "$SERVICE_URL/v1/models"

        curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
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

        预期返回 HTTP 200，响应中包含 `choices` 字段。混合部署的 worker 节点与 PD 分离的 P1-P3 不直接接收 HTTP 请求。

    === "Kimi-K3.1-Pro"

        <span id="950dt-kimi-k3-1-pro"></span>

        本教程使用预构建 Docker 镜像，在 950DT 产品上通过 vLLM-Ascend 部署 `Kimi-K3.1-Pro` 并接入 UCM。Kimi K3.1 Pro 以 PD 分离集群部署：1 个 4 节点 Prefill 实例（DP1/TP1/PP4/PCP8/DCP8）+ 1 个 4 节点 Decode 实例（DP4/TP8/DCP8）。只在 Prefill 侧的 `MultiConnector` 中于 `MooncakeConnectorV2` 之后串入 UCM；Decode 侧保持官方只有 Mooncake 的连接器（P 到 D 的 KV 传输走 Mooncake，UCM 只用于 Prefill 的 prefix cache）。

        <h2>1. 启动 Docker 容器</h2>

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

        - `Cache|Posix` 通过主机内存传输 KV 数据，并持久化到 `/data/ucm/cache`。
        - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
        - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        <h2>3. 启动在线服务</h2>

        **3.1 PD 分离（PD Disaggregation）**

        把下面的 Prefill 模板保存为 `run_dp_template.sh` 放在 P0-P3，把 Decode 模板保存为 `run_dp_template.sh` 放在 D0-D3。模板保留官方的位置参数，UCM 侧唯一的改动是在 **Prefill** 模板的 `--kv-transfer-config` 的 `connectors` 列表末尾追加 `UCMConnector`；Decode 模板与官方完全一致，不需要 `ENABLE_UCM_PATCH`。

        **Prefill 模板**

        ```bash
        #!/usr/bin/env bash
        # Prefill engine template: save as run_dp_template.sh on P0-P3 and start it with bash.
        set -e

        API_PORT="<PREFILL_API_PORT>"
        NODE_RANK="<PREFILL_NODE_RANK>"
        MASTER_ADDR="<PREFILL_MASTER_IP>"
        MASTER_PORT="<PREFILL_MASTER_PORT>"

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY
        unset LD_PRELOAD HCCL_OP_EXPANSION_MODE VLLM_PP_LAYER_PARTITION

        nic_name="<PREFILL_NIC_NAME>"
        local_ip="<PREFILL_LOCAL_IP>"
        KV_PORT="<PREFILL_KV_PORT>"
        ENGINE_ID="<PREFILL_ENGINE_ID>"
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        headless_args=()
        if (( NODE_RANK > 0 )); then
            headless_args=(--headless)
        fi

        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=2000
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":1,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1
        export VLLM_PP_LAYER_PARTITION=24,24,24,21
        export VLLM_SSM_CONV_STATE_LAYOUT=SD

        vllm serve "$MODEL_PATH" \
            --use-replayssm \
            --host 0.0.0.0 \
            --port "$API_PORT" \
            --data-parallel-size "1" \
            --tensor-parallel-size "1" \
            --prefill-context-parallel-size 8 \
            --decode-context-parallel-size 8 \
            --nnodes 4 \
            --node-rank "$NODE_RANK" \
            --master-addr "$MASTER_ADDR" \
            --master-port "$MASTER_PORT" \
            --pipeline-parallel-size 4 \
            "${headless_args[@]}" \
            --block-size 1536 \
            --cp-kv-cache-interleave-size 1536 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 140000 \
            --max-num-batched-tokens 24576 \
            --gpu-memory-utilization 0.90 \
            --num-gpu-blocks-override 246 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --enforce-eager \
            --additional-config '{"enable_mlapo":false,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":false,"enable_fused_mc2":2,"enable_force_eplb":false}' \
            --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                "connectors": [
                  {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_port": "'"$KV_PORT"'",
                    "engine_id": "'"$ENGINE_ID"'",
                    "kv_connector_extra_config": {
                      "prefill": {
                        "pp_size": 4,
                        "pcp_size": 8,
                        "dcp_size": 8,
                        "dp_size": 1,
                        "tp_size": 1
                      },
                      "decode": {
                        "dp_size": 4,
                        "tp_size": 8,
                        "pcp_size": 1,
                        "dcp_size": 8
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
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

        **Decode 模板**

        ```bash
        #!/usr/bin/env bash
        # Decode engine template: save as run_dp_template.sh on D0-D3 and start it with launch_online_dp.py.
        set -e

        unset ftp_proxy FTP_PROXY
        unset https_proxy HTTPS_PROXY
        unset http_proxy HTTP_PROXY
        unset LD_PRELOAD VLLM_PP_LAYER_PARTITION

        nic_name="<DECODE_NIC_NAME>"
        local_ip="<DECODE_LOCAL_IP>"
        KV_PORT="<DECODE_KV_PORT>"
        ENGINE_ID="<DECODE_ENGINE_ID>"
        MODEL_PATH="<YOUR_MODEL_PATH>"
        DRAFT_MODEL_PATH="<YOUR_DRAFT_MODEL_PATH>"

        export ASCEND_RT_VISIBLE_DEVICES="$1"
        export HCCL_IF_IP="$local_ip"
        export VLLM_HOST_IP="$local_ip"
        export GLOO_SOCKET_IFNAME="$nic_name"
        export TP_SOCKET_IFNAME="$nic_name"
        export HCCL_SOCKET_IFNAME="$nic_name"
        export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
        export VLLM_RPC_TIMEOUT=3600000
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
        export HCCL_EXEC_TIMEOUT=2040
        export HCCL_CONNECT_TIMEOUT=1200
        export HCCL_BUFFSIZE=800
        export OMP_PROC_BIND=false
        export OMP_NUM_THREADS=10
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export TASK_QUEUE_ENABLE=1

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":3,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":false,"kv_cache_dtype":"auto"}' \
          "$DRAFT_MODEL_PATH"
        )"

        export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
        export VLLM_USE_V2_MODEL_RUNNER=1

        vllm serve "$MODEL_PATH" \
            --use-replayssm \
            --host 0.0.0.0 \
            --port "$2" \
            --data-parallel-size "$3" \
            --data-parallel-rank "$4" \
            --data-parallel-address "$5" \
            --data-parallel-rpc-port "$6" \
            --tensor-parallel-size "$7" \
            --decode-context-parallel-size 8 \
            --prefill-context-parallel-size 1 \
            --pipeline-parallel-size 1 \
            --block-size 1536 \
            --cp-kv-cache-interleave-size 1536 \
            --served-model-name kimi-k3.1-pro \
            --allowed-local-media-path / \
            --trust-remote-code \
            --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
            --enable-expert-parallel \
            --max-num-seqs 64 \
            --max-model-len 140000 \
            --max-num-batched-tokens 768 \
            --gpu-memory-utilization 0.92 \
            --enable-prefix-caching \
            --kv-cache-dtype fp8 \
            --quantization ascend \
            --attention_config.indexer_kv_dtype fp8 \
            --tokenizer-mode kimi_k3 \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --mm-processor-cache-gb 0 \
            --mm-encoder-tp-mode data \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{"enable_mlapo":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true}}' \
            --kv-transfer-config '{
              "kv_connector": "MooncakeConnectorV2",
              "kv_role": "kv_consumer",
              "kv_port": "'"$KV_PORT"'",
              "engine_id": "'"$ENGINE_ID"'",
              "kv_connector_extra_config": {
                "prefill": {
                  "pp_size": 4,
                  "pcp_size": 8,
                  "dcp_size": 8,
                  "dp_size": 1,
                  "tp_size": 1
                },
                "decode": {
                  "dp_size": 4,
                  "tp_size": 8,
                  "pcp_size": 1,
                  "dcp_size": 8
                }
              }
            }' \
            --speculative-config "$SPECULATIVE_CONFIG"
        ```

        **启动引擎**

        P0-P3 上把 `NODE_RANK` 设为 `0, 1, 2, 3`，四个节点都用 P0 的 IP 和同一个 master 端口；模板会在 P1-P3 自动加 `--headless`。先启动 P0 再启动 P1-P3，先启动 D0 再启动 D1-D3。

        ```bash
        # Prefill nodes P0-P3: start the template directly (NODE_RANK 0..3, P1-P3 run headless).
        bash run_dp_template.sh

        # Decode nodes D0-D3: one DP rank per node, started through the repository launcher.
        python launch_online_dp.py \
            --dp-size 4 \
            --tp-size 8 \
            --dp-size-local 1 \
            --dp-rank-start '<DECODE_DP_RANK>' \
            --dp-address '<DECODE_MASTER_IP>' \
            --dp-rpc-port '<DECODE_DP_RPC_PORT>' \
            --vllm-start-port '<DECODE_API_PORT>'
        ```

        **启动 Proxy**

        P0 的 API 与 4 个 Decode API 全部就绪后，在 Proxy 节点启动负载均衡代理，并把 P0 注册为 Prefill 端点：

        ```bash
        python '<VLLM_ASCEND_SOURCE_DIR>/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py' \
            --host 0.0.0.0 \
            --port '<PROXY_PORT>' \
            --workers 1 \
            --prefiller-hosts '<P0_IP>' \
            --prefiller-ports '<P0_API_PORT>' \
            --decoder-hosts '<D0_IP>' '<D1_IP>' '<D2_IP>' '<D3_IP>' \
            --decoder-ports '<D0_API_PORT>' '<D1_API_PORT>' '<D2_API_PORT>' '<D3_API_PORT>'
        ```

        <h2>4. 调用 API</h2>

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
