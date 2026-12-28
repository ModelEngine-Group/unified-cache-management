# MiniMax-M3

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.34.0rc1`) · vLLM (`0.34.0`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A3 | `vLLM-Ascend 0.34.0rc1` | `MiniMax-M3-w8a8` |
| H100 | `vLLM 0.34.0` | `MiniMax-M3` |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a3", "versions": ["0.34.0rc1"]}, {"device": "h100", "versions": ["0.34.0"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A3 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.34.0" markdown>

*TBD — Supported features and restrictions for **H100 / vLLM 0.34.0** will be documented here.*

</div>

## 2. Start the Docker Container

<div class="ucm-variant" data-device="a3" markdown>

Deploy `MiniMax-M3-w8a8` (with `MiniMax-M3-DSpark` speculative decoding) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800I A3.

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Deploy MiniMax-M3 on two hosts with eight NVIDIA H100 GPUs each. vLLM uses TP16 across both hosts and EAGLE3 with three speculative tokens per step.

Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

On both hosts, set the main and EAGLE3 weights paths. Replace the example RDMA device with the one for the local adapter and ensure the container can access it.

```bash
export MODEL_PATH=/data/weights/MiniMax-M3
export DRAFT_PATH=/data/weights/MiniMax-M3-EAGLE3
export IMAGE='<full CUDA UCM image reference from Quickstart>'
export CONTAINER_NAME=minimax3-ucm-h100

mkdir -p /data/ucm/cache /data/ucm/log
docker pull "$IMAGE"

docker run --rm -it \
    --name "$CONTAINER_NAME" \
    --gpus '"device=0,1,2,3,4,5,6,7"' \
    --ipc=host \
    --network=host \
    --device=/dev/infiniband/uverbs0 \
    --device=/dev/infiniband/rdma_cm \
    -v "$MODEL_PATH:/models/MiniMax-M3:ro" \
    -v "$DRAFT_PATH:/models/MiniMax-M3-EAGLE3:ro" \
    -v /data/ucm:/data/ucm \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

## 3. Configure UCM

<div class="ucm-variant" data-device="a3" markdown>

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Create the same UCM configuration file in both containers.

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

</div>

## 4. Launch the Service

<div class="ucm-variant" data-device="a3" markdown>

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Set `MASTER_ADDR` to the reachable address of the primary node on both hosts. Adjust the Gloo interface, NCCL HCA and GID index for each host. Start the primary first, then start the worker while the primary waits for it to join on port `29501`.

When using vLLM v0.34.0, add `--no-numa-bind` before `--tool-call-parser` in both the primary and worker launch commands to work around an issue in this release.

**Primary (rank 0)**

```bash
export MASTER_ADDR=192.0.2.10
export GLOO_SOCKET_IFNAME=enp25s0f1np1
export GLOO_SOCKET_FAMILY=AF_INET

export NCCL_IB_DISABLE=0
export NCCL_IB_HCA="=mlx5_1:1"
export NCCL_IB_GID_INDEX=3

export ENABLE_UCM_PATCH=1
export VLLM_SERVER_DEV_MODE=1

vllm serve /models/MiniMax-M3 \
  --host 0.0.0.0 \
  --port 29511 \
  --block-size 128 \
  --tensor-parallel-size 16 \
  --nnodes 2 \
  --node-rank 0 \
  --master-addr "$MASTER_ADDR" \
  --master-port 29501 \
  --tool-call-parser minimax_m3 \
  --enable-auto-tool-choice \
  --reasoning-parser minimax_m3 \
  --max-model-len 240000 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --speculative-config '{"method": "eagle3", "model": "/models/MiniMax-M3-EAGLE3", "num_speculative_tokens": 3, "attention_backend": "FLASH_ATTN"}' \
  --kv-transfer-config \
    '{
         "kv_connector": "UCMConnector",
         "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
         "kv_role": "kv_both",
         "kv_connector_extra_config": {
                 "UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"
         }
     }' \
  2>&1 | tee "minimaxm3_server_node0_$(date +%Y%m%d_%H%M%S).log"
```

**Worker (rank 1)**

```bash
export MASTER_ADDR=192.0.2.10
export GLOO_SOCKET_IFNAME=enp25s0f1np1
export GLOO_SOCKET_FAMILY=AF_INET

export NCCL_IB_DISABLE=0
export NCCL_IB_HCA="=mlx5_1:1"
export NCCL_IB_GID_INDEX=3

export ENABLE_UCM_PATCH=1
export VLLM_SERVER_DEV_MODE=1

vllm serve /models/MiniMax-M3 \
  --host 0.0.0.0 \
  --port 29511 \
  --block-size 128 \
  --tensor-parallel-size 16 \
  --nnodes 2 \
  --node-rank 1 \
  --master-addr "$MASTER_ADDR" \
  --master-port 29501 \
  --headless \
  --tool-call-parser minimax_m3 \
  --enable-auto-tool-choice \
  --reasoning-parser minimax_m3 \
  --max-model-len 240000 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --speculative-config '{"method": "eagle3", "model": "/models/MiniMax-M3-EAGLE3", "num_speculative_tokens": 3, "attention_backend": "FLASH_ATTN"}' \
  --kv-transfer-config \
    '{
         "kv_connector": "UCMConnector",
         "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
         "kv_role": "kv_both",
         "kv_connector_extra_config": {
                 "UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"
         }
     }' \
  2>&1 | tee "minimaxm3_server_node1_$(date +%Y%m%d_%H%M%S).log"
```

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

## 5. Call the API

<div class="ucm-variant" data-device="a3" markdown>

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Run these checks on the primary host once the service is ready. The worker runs with `--headless`.

```bash
curl --fail http://127.0.0.1:29511/health
curl --fail http://127.0.0.1:29511/v1/models

curl --fail-with-body http://127.0.0.1:29511/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "/models/MiniMax-M3",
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

Expect HTTP 200, `/models/MiniMax-M3` in the model list, and a chat completion response containing the `choices` field.

</div>
