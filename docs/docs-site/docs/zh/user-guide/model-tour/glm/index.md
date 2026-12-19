# GLM5.2 / GLM5.3

=== "A5"

    本节在 A5 上以 PD 分离方式部署 GLM5.2 / GLM5.3 并接入 UCM，覆盖两个并列场景：**Context Below 1M**与 **1M 长上下文**。两者的 KV 路径均采用[传输连接器与 UCM 组合](../../capabilities/pd-disaggregation/distributed.md)：Prefill 侧用 `MultiConnector` 组合两个子 connector——`MooncakeConnectorV2` 把当前请求的 KV 发送给 Decode，`UCMConnector` 从外部存储加载并保存可复用的前缀块；Decode 侧只运行 Mooncake consumer，**完全不感知 UCM**。这样 Prefill 可以复用前缀，而不要求 Decode 读取 UCM 存储。

    ## 1. 上下文长度小于1M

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

    Prefill 侧引擎运行 `UCMConnector`，需要带 UCM 的镜像与配置挂载：从[快速开始](../../quick_start/index.md#vllm-ascend)选择基于 vLLM-Ascend 0.34rc 的 UCM 镜像替换 `$IMAGE`（或在官方镜像内安装 UCM），并额外挂载 `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` 与 `pd.yaml` 中 `storage_backends` 指向的共享存储目录。Decode 侧不感知 UCM，可直接使用官方镜像。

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

    与官方教程的差异仅在 Prefill 的 `--kv-transfer-config`：外层换成 `MultiConnector`，在原 `MooncakeConnectorV2` 生产者子项之外追加 `UCMConnector` 子项；Decode 侧配置与官方完全一致。Mooncake 的 `kv_port`、`engine_id`、`use_ascend_direct` 与拓扑声明块全部保留。UCM 缓存为 best-effort 前缀复用，不参与请求级 P→D 交接；复用效果验证见[传输连接器与 UCM 组合](../../capabilities/pd-disaggregation/distributed.md)。

    ## 2. 1M 长上下文版本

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

    Prefill 侧引擎运行 `UCMConnector`，需要带 UCM 的镜像与配置挂载：从[快速开始](../../quick_start/index.md#vllm-ascend)选择基于 vLLM-Ascend 0.30 的 UCM 镜像替换 `$IMAGE`（或在官方镜像内安装 UCM），并额外挂载 `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` 与 `pd.yaml` 中 `storage_backends` 指向的共享存储目录。Decode 侧不感知 UCM，可直接使用官方镜像。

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
