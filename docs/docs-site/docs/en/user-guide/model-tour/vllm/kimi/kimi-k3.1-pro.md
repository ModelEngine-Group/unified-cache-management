# Kimi-K3.1-Pro

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.34.0rc1`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A5 950DT | `vLLM-Ascend 0.34.0rc1` | `Kimi-K3.1-Pro-w4a8-mxfp` |

<div class="ucm-model-selector" data-ucm-model-selector data-engine="vllm-ascend" data-catalog='[{"device": "950dt", "versions": ["0.34.0rc1"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="950dt" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A5 950DT / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

## 2. Start the Docker Container

Deploy `Kimi-K3.1-Pro` with UCM on vLLM-Ascend using a prebuilt Docker image on 950DT products.
Kimi K3.1 Pro runs as a PD-disaggregated cluster: one four-node Prefill instance
(DP1/TP1/PP4/PCP8/DCP8) and one four-node Decode instance (DP4/TP8/DCP8). UCM is chained into
`MultiConnector` next to `MooncakeConnectorV2` on the Prefill role only; the Decode side keeps the official Mooncake-only connector, because the P-to-D KV transfer runs over Mooncake and UCM only serves the Prefill prefix cache.

Set `MODEL_PATH` to the local model directory and copy a 950DT-compatible **UCM image** reference
from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node**:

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

## 3. Configure UCM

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

## 4. Launch the Service

### 4.1 PD Disaggregation

Save the Prefill template below as `run_dp_template.sh` on P0-P3 and the Decode template as `run_dp_template.sh` on D0-D3. The templates keep the official positional arguments; the only UCM change is the extra `UCMConnector` entry appended to the `connectors` list of the **Prefill** template's `--kv-transfer-config`; the Decode template stays exactly as the official one and needs no `ENABLE_UCM_PATCH`.

**Prefill template**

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

**Decode template**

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

**Start the engines**

Set `NODE_RANK` to `0, 1, 2, 3` on P0-P3 and use the P0 IP and the same master port on all four nodes; the template adds `--headless` on P1-P3. Start P0 before P1-P3, and D0 before D1-D3.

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

**Start the proxy**

After the P0 API and all four Decode APIs are ready, start the load-balancing proxy on the proxy node and register P0 as the Prefill endpoint:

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

## 5. Call the API

Once the Prefill and Decode engines and the proxy are ready, open a **second host terminal** and send the request to the proxy:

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

Expect HTTP 200 and a chat completion response containing the `choices` field.
