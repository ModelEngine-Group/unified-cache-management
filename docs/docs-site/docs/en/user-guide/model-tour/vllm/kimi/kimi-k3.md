# Kimi-K3

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.34.0rc1`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A5 950DT | `vLLM-Ascend 0.34.0rc1` | `Kimi-K3` |

<div class="ucm-model-selector" data-ucm-model-selector data-engine="vllm-ascend" data-catalog='[{"device": "950dt", "versions": ["0.34.0rc1"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="950dt" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A5 950DT / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

## 2. Start the Docker Container

Deploy `Kimi-K3` with UCM on vLLM-Ascend using a prebuilt Docker image on 950DT products.
Kimi K3 requires Model Runner V2, so keep `VLLM_USE_V2_MODEL_RUNNER=1` on every node.

Set `MODEL_PATH` to the local model directory and copy a 950DT-compatible **UCM image** reference
from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node**:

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

### 4.1 Mixed Prefill/Decode

The validated mixed deployment spans four nodes with eight devices per node (DP4/TP8).
Start Node 0 first, then the worker nodes.

For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Kimi-K3.html).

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

Set `LOCAL_IP` and `NIC_NAME` to the current node, `NODE0_IP` to Node 0, and `DP_START_RANK` to `1`, `2`, or `3`.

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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

### 4.2 PD Disaggregation

The validated PD disaggregation example uses one Prefill instance on P0-P3 (DP1/TP8/PP4, layer
partition `24,24,24,21`) and one Decode instance on D0-D3 (DP4/TP8), eight nodes in total.
UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the Prefill role only; the Decode side keeps the official Mooncake-only connector, because the P-to-D KV transfer runs over Mooncake and UCM only serves the Prefill prefix cache.

Save the Prefill template below as `run_dp_template.sh` on P0-P3 and the Decode template as `run_dp_template.sh` on D0-D3. The templates keep the official positional arguments; the only UCM change is the extra `UCMConnector` entry appended to the `connectors` list of the **Prefill** template's `--kv-transfer-config`; the Decode template stays exactly as the official one and needs no `ENABLE_UCM_PATCH`.

**Prefill template**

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

**Decode template**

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

**Start the engines**

Pass `0,1,2,3,4,5,6,7` as the template's first argument. Add `--headless` to the Prefill template on ranks 1-3, keep `--nnodes 4`, PP4, TP8 and the layer partition consistent, and start the master before the workers.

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

Once the service is ready, open a **second host terminal**. Use the Node 0 API endpoint for the mixed deployment, or the proxy endpoint for PD disaggregation (the proxy forwards the request to P0 and the four Decode nodes):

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

Expect HTTP 200 and a chat completion response containing the `choices` field. Worker nodes of the mixed deployment and P1-P3 of the PD Prefill instance do not accept HTTP requests directly.
