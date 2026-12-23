# GLM-5.3

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.32.0rc1`, `0.34.0rc1`, `0.30.0`, `0.35.0rc1`) · vLLM (`0.33.0`, `0.34.0`, `0.35.0`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.32.0rc1 / 0.34.0rc1` | [GLM-5.3-w8a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8) |
| A5 | `vLLM-Ascend 0.30.0 / 0.34.0rc1` | `GLM-5.3-W8A8C8-mxfp8` |
| A5 | `vLLM-Ascend 0.35.0rc1` | `GLM-5.3-w4a4c8-mxfp4` |
| H100 | `vLLM 0.33.0 / 0.34.0 / 0.35.0` | `GLM-5.3-W4A8` |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a2", "versions": ["0.32.0rc1", "0.34.0rc1"]}, {"device": "a5", "versions": ["0.30.0", "0.34.0rc1", "0.35.0rc1"]}, {"device": "h100", "versions": ["0.33.0", "0.34.0", "0.35.0"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="a2" data-version="0.32.0rc1" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.32.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

- **Context length**: 1M long-context deployment (`--max_model_len 1048576`) with PD disaggregation (Prefill: TP1/PP2/DP1; Decode: TP1/DP16).
- *Additional supported features and restrictions for **A5 / vLLM-Ascend 0.30.0** will be documented here (TBD).*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

- **Context length**: Context below 1M deployment with 2P1D PD disaggregation (`GLM-5.3-W8A8C8-mxfp8`).
- *Additional supported features and restrictions for **A5 / vLLM-Ascend 0.34.0rc1** will be documented here (TBD).*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

- **Deployment mode**: Single-node 8-card TP8 + EP (`GLM-5.3-w4a4c8-mxfp4`).
- *Additional supported features and restrictions for **A5 / vLLM-Ascend 0.35.0rc1** will be documented here (TBD).*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.33.0" markdown>

*TBD — Supported features and restrictions for **H100 / vLLM 0.33.0** will be documented here.*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.34.0" markdown>

*TBD — Supported features and restrictions for **H100 / vLLM 0.34.0** will be documented here.*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.35.0" markdown>

*TBD — Supported features and restrictions for **H100 / vLLM 0.35.0** will be documented here.*

</div>

## 2. Start the Docker Container

<div class="ucm-variant" data-device="a2" markdown>

Deploy [GLM-5.3-w8a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8) with UCM on vLLM-Ascend on Atlas 800 A2. Per the [official guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html), this checkpoint runs on four A2 nodes with DP4 (one DP rank per node, TP8 inside each node), so the steps run on **every node**.

Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node**:

```bash
export MODEL_PATH=/data/weights/GLM-5.3-w8a8c8
export IMAGE='<full A2 UCM image reference from Quickstart>'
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

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

Deploy `GLM-5.3-W8A8C8-mxfp8` on Ascend A5 (PD disaggregation, 1M long-context configuration).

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

The Prefill engine runs `UCMConnector` and needs a UCM-enabled image with configuration mounts: pick a UCM image based on vLLM-Ascend 0.30 from the [Quickstart](../../../quick_start/index.md#vllm-ascend) to replace `$IMAGE` (or install UCM inside the official image), and additionally mount `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` plus the shared storage directory that `storage_backends` in `pd.yaml` points to. The Decode side is unaware of UCM and can use the official image directly.

### 2.1 Topology

2P1D: two independent Prefill instances plus one Decode group. Each Prefill instance is PP2 × TP1 × PCP8 across two eight-device nodes — P0/P1 form the first instance and P2/P3 the second; P0 and P2 expose the Prefill API while P1 and P3 run with `--headless`. Decode is DP16 × TP1 across D0/D1, with eight local ranks per node (global ranks 0–15). Prefill uses 1 MTP token; Decode uses 5 MTP tokens, a 360-token batch budget, and 60 sequences per rank.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

Deploy `GLM-5.3-W8A8C8-mxfp8` on Ascend A5 (PD disaggregation, context below 1M).

Based on **vLLM-Ascend 0.34rc**, this deploys GLM5.2 in the Context Below 1M scenario (`--max-model-len 135000`). Layout, scripts, and parameters follow the 2P1D topology of the [vLLM-Ascend GLM5.2 official tutorial](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#51-context-below-1m).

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

The Prefill engine runs `UCMConnector` and needs a UCM-enabled image with configuration mounts: pick a UCM image based on vLLM-Ascend 0.34rc from the [Quickstart](../../../quick_start/index.md#vllm-ascend) to replace `$IMAGE` (or install UCM inside the official image), and additionally mount `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` plus the shared storage directory that `storage_backends` in `pd.yaml` points to. The Decode side is unaware of UCM and can use the official image directly.

### 2.1 Topology

2P1D: two independent Prefill instances plus one Decode group. Each Prefill instance is PP2 × TP1 × PCP8 across two eight-device nodes — P0/P1 form the first instance and P2/P3 the second; P0 and P2 expose the Prefill API while P1 and P3 run with `--headless`. Decode is DP16 × TP1 across D0/D1, with eight local ranks per node (global ranks 0–15). Prefill uses 1 MTP token; Decode uses 5 MTP tokens, a 360-token batch budget, and 60 sequences per rank.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

Deploy `GLM-5.3-w4a4c8-mxfp4` on a single Ascend A5 host (eight 950PR or 950DT devices) using TP8 + EP. The service name is `glm`.

On a host with Ascend Docker Runtime, set `MODEL_PATH` to the local weights directory and `IMAGE` to an A5 image containing UCM and vLLM-Ascend v0.35.0rc1.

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Deploy `GLM-5.3-W4A8` with UCM on vLLM 0.35.0 using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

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

</div>

## 3. Configure UCM

<div class="ucm-variant" data-device="a2" markdown>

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

<div class="ucm-variant" data-device="a5" data-version="0.30.0,0.34.0rc1" markdown>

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

For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

Create the configuration file inside the container. Adjust `posix_capacity_gb` to fit the available disk space.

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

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

- `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/GLM-5.3-W4A8/cache`.
- `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
- `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 128` limits concurrent Posix transfer tasks.

For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

</div>

## 4. Launch the Service

<div class="ucm-variant" data-device="a2" markdown>

For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html).

Run **inside the container** on **every node**:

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
```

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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

### 4.1 Prefill Template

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

### 4.2 Decode Template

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

### 4.3 Start the Engines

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

### 4.4 Start the Proxy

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

### 4.5 KV Path Notes

| Field | Purpose |
| --- | --- |
| `kv_connector: MultiConnector` | Prefill side only: combines the sub-connectors. |
| Sub-connector `MooncakeConnectorV2` (`kv_producer`, `kv_port: 29100`) | Sends the current request's KV to Decode over the `use_ascend_direct` direct link and declares the prefill/decode topology. |
| Sub-connector `UCMConnector` (`kv_both` + `UCM_CONFIG_FILE`) | Prefill-side external cache: loads and saves reusable prefix blocks. |
| Decode-side `MooncakeConnectorV2` (`kv_consumer`, `kv_port: 29200`) | Receives the KV transfer only; loads no UCM YAML and is unaware of UCM. |

The only difference from the official tutorial is the Prefill `--kv-transfer-config`: the outer layer becomes `MultiConnector`, appending a `UCMConnector` sub-connector next to the original `MooncakeConnectorV2` producer entry; the Decode-side configuration is identical to the official one. Mooncake's `kv_port`, `engine_id`, `use_ascend_direct`, and topology declaration blocks are all kept. The UCM cache provides best-effort prefix reuse and does not participate in per-request P-to-D handoff; see [Combining Transfer Connectors with UCM](../../../capabilities/pd-disaggregation/distributed.md) for verifying reuse.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

### 4.1 Prepare the Scripts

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

#### 4.1.1 Prefill Template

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

#### 4.1.2 Decode Template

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

### 4.2 Start the Engines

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

### 4.3 Start the Proxy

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

### 4.4 KV Path Notes

| Field | Purpose |
| --- | --- |
| `kv_connector: MultiConnector` | Prefill side only: combines the sub-connectors. |
| Sub-connector `MooncakeConnectorV2` (`kv_producer`, `kv_port: 29100`) | Sends the current request's KV to Decode over the `use_ascend_direct` direct link and declares the prefill/decode topology. |
| Sub-connector `UCMConnector` (`kv_both` + `UCM_CONFIG_FILE`) | Prefill-side external cache: loads and saves reusable prefix blocks. |
| Decode-side `MooncakeConnectorV2` (`kv_consumer`, `kv_port: 29200`) | Receives the KV transfer only; loads no UCM YAML and is unaware of UCM. |

The only difference from the official tutorial is the Prefill `--kv-transfer-config`: the outer layer becomes `MultiConnector`, appending a `UCMConnector` sub-connector next to the original `MooncakeConnectorV2` producer entry; the Decode-side configuration is identical to the official one. Mooncake's `kv_port`, `engine_id`, `use_ascend_direct`, and topology declaration blocks are all kept. The UCM cache provides best-effort prefix reuse and does not participate in per-request P-to-D handoff; see [Combining Transfer Connectors with UCM](../../../capabilities/pd-disaggregation/distributed.md) for verifying reuse.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

Run the following command in the same container.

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Run **inside the container**:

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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

## 5. Call the API

<div class="ucm-variant" data-device="a2" markdown>

Once the service is ready, open a **second host terminal**:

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

Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0,0.34.0rc1" markdown>

Once the proxy and Prefill/Decode engines are ready, verify health and send a chat completion request to the proxy endpoint:

```bash
curl --fail http://<PROXY_IP>:8000/health
curl --fail http://<PROXY_IP>:8000/v1/models

curl --fail-with-body http://<PROXY_IP>:8000/v1/chat/completions \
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

Expect HTTP 200 and a valid response containing `choices`.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

Once the service is ready, open another terminal on the host to check its health and send a request.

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

Expect a response containing `choices`. Follow [Verify external cache](../../../observability/verify-cache.md) to check UCM hits.

</div>

<div class="ucm-variant" data-device="h100" markdown>

Once the service is ready, open a **second host terminal**:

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

Expect HTTP 200, `zai-org/GLM-5.3` in the model list, and a chat completion response containing the `choices` field.

</div>
