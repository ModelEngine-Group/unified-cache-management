# GLM5.2 / GLM5.3

=== "A5"

    This section deploys GLM5.2 / GLM5.3 on A5 with prefill-decode disaggregation and UCM, covering two parallel scenarios: **Context Below 1M** and **1M Long Context**. Both use the [transfer connector combined with UCM](../../capabilities/pd-disaggregation/distributed.md) KV path: the Prefill side combines two sub-connectors with `MultiConnector` — `MooncakeConnectorV2` sends the current request's KV to Decode, while `UCMConnector` loads and saves reusable prefix blocks from external storage; the Decode side runs only the Mooncake consumer and is **completely unaware of UCM**. This lets Prefill reuse prefixes without requiring Decode to read UCM storage.

    ## 1. Context Below 1M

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

    The Prefill engine runs `UCMConnector` and needs a UCM-enabled image with configuration mounts: pick a UCM image based on vLLM-Ascend 0.34rc from the [Quickstart](../../quick_start/index.md#vllm-ascend) to replace `$IMAGE` (or install UCM inside the official image), and additionally mount `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` plus the shared storage directory that `storage_backends` in `pd.yaml` points to. The Decode side is unaware of UCM and can use the official image directly.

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

    The only difference from the official tutorial is the Prefill `--kv-transfer-config`: the outer layer becomes `MultiConnector`, appending a `UCMConnector` sub-connector next to the original `MooncakeConnectorV2` producer entry; the Decode-side configuration is identical to the official one. Mooncake's `kv_port`, `engine_id`, `use_ascend_direct`, and topology declaration blocks are all kept. The UCM cache provides best-effort prefix reuse and does not participate in per-request P-to-D handoff; see [Combining Transfer Connectors with UCM](../../capabilities/pd-disaggregation/distributed.md) for verifying reuse.

    ## 2. 1M Long-Context Version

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

    The Prefill engine runs `UCMConnector` and needs a UCM-enabled image with configuration mounts: pick a UCM image based on vLLM-Ascend 0.30 from the [Quickstart](../../quick_start/index.md#vllm-ascend) to replace `$IMAGE` (or install UCM inside the official image), and additionally mount `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` plus the shared storage directory that `storage_backends` in `pd.yaml` points to. The Decode side is unaware of UCM and can use the official image directly.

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
