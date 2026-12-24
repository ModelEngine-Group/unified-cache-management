# DeepSeek-V4-Flash

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.30.0`, `0.32.0rc1`, `0.34.0rc1`, `0.35.0rc1`) · vLLM (`0.33.0`, `0.34.0`, `0.35.0`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1 / 0.35.0rc1` | [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) / `DeepSeek-V4-Flash-w8a8` |
| A3 | `vLLM-Ascend 0.34.0rc1` | [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) |
| A5 | `vLLM-Ascend 0.34.0rc1 / 0.35.0rc1` | [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) |
| H100 | `vLLM 0.33.0 / 0.34.0 / 0.35.0` | [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a2", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1", "0.35.0rc1"]}, {"device": "a3", "versions": ["0.34.0rc1"]}, {"device": "a5", "versions": ["0.34.0rc1", "0.35.0rc1"]}, {"device": "h100", "versions": ["0.33.0", "0.34.0", "0.35.0"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="a2" data-version="0.30.0" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.30.0** will be documented here.*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.32.0rc1" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.32.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.35.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A3 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A5 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

*TBD — Supported features and restrictions for **A5 / vLLM-Ascend 0.35.0rc1** will be documented here.*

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

Set `MODEL_PATH` to the selected DeepSeek-V4 checkpoint directory (use the same path as the selected launch mode below) and copy an A2-compatible **UCM image** reference from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node** used by the selected deployment:

```bash
export MODEL_PATH=<PATH_TO_SELECTED_CHECKPOINT>
export IMAGE='<full A2 UCM image reference from Quickstart>'
export CONTAINER_NAME=deepseekv4-ucm-a2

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
    -v "$MODEL_PATH:$MODEL_PATH:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a3" markdown>

Deploy [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800I A3. The topology follows the official single-node A3 configuration for this model family; the MTP checkpoint uses `mtp` speculative decoding instead of the DSpark variant.

Set `MODEL_PATH` to the local model directory and copy an A3-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8-mtp
export IMAGE='<full A3 UCM image reference from Quickstart>'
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

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

Deploy [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

On the host, set the local weights directory and the A5 image reference for UCM with vLLM-Ascend v0.34.0rc1.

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

This command requires [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime) on the host. It reads `ASCEND_VISIBLE_DEVICES`, mounts the driver and binds the selected devices to the container, so no `/dev/davinci*` device is mapped manually.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

Deploy `DeepSeek-V4-Flash-0731` on a single Ascend A5 host (eight 950PR or 950DT devices) using DP8 + EP. The service name is `dsv4`.

On a host with Ascend Docker Runtime, set `MODEL_PATH` to the local weights directory and `IMAGE` to an A5 image containing UCM and vLLM-Ascend v0.35.0rc1.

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Deploy [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) with UCM on vLLM using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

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

</div>

## 3. Configure UCM

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1" markdown>

Run **inside the container** to create the UCM configuration file for your chosen connector version:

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

- `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
- `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
- `posix_io_engine: "psync"` selects synchronous I/O. Connector v1 uses `posix_data_trans_concurrency: 32` to limit concurrent Posix transfer tasks; Connector v2 uses `cache_buffer_capacity_gb: 128` to configure host memory cache capacity in GiB.

For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

Run **inside the container** to create `/workspace/ucm_config_example.yaml` (adjust `posix_capacity_gb` to fit your mounted volume):

```bash
cat > /workspace/ucm_config_example.yaml <<'EOF'
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/data/ucm/cache"
      posix_capacity_gb: 1024
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 32
enable_metrics: true
use_layerwise: false
EOF
```

- `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/cache`.
- `posix_capacity_gb` sets the UCM-visible filesystem capacity (GiB) and should fit inside the mounted volume (for example, `1024` on a 2 TiB volume).
- `use_layerwise: false` is recommended for DeepSeek V4, and `enable_metrics: true` exposes UCM metrics on `/metrics`.

For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

</div>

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

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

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

- `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/DeepSeek-V4-Flash-0731/cache`.
- `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
- `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 128` limits concurrent Posix transfer tasks.

For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

</div>

## 4. Launch the Service

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1" markdown>

### 4.1 Single Node (W8A8, MTP)

For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html).

Run **inside the container**:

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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

### 4.2 Single Node (W8A8)

Run **inside the container**:

=== "Connector v1"

    ```bash
    export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8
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
    export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8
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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Uses `ucm.integration.vllm.ucm_connector` for Connector v1 or `ucm.integration.vllm.v2.ucm_connector` for Connector v2. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml` (v1) or `/workspace/ucm_config_v2.yaml` (v2). |

### 4.3 2P2D (W8A8)

For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html).

This is a 2P2D PD-disaggregated deployment on four A2 nodes: Prefill runs ExternalDP2 x PCP8 x TP1 (one engine per node) and Decode runs DP16 x TP1 (eight engines per node).

**Node P (Prefill)** - run inside the container on each Prefill node:

```bash
set -euo pipefail
nic_name="<NETWORK_INTERFACE>"
local_ip="<THIS_PREFILL_NODE_IP>"
head_ip="<PREFILL_NODE_A_IP>"
p_rank=0  # Set to 1 on Prefill node B.
model_path=/data/weights/DeepSeek-V4-Flash-w8a8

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

**Node D (Decode)** - run inside the container on each Decode node:

```bash
set -euo pipefail
nic_name="<NETWORK_INTERFACE>"
local_ip="<THIS_DECODE_NODE_IP>"
head_ip="<DECODE_NODE_A_IP>"
model_path=/data/weights/DeepSeek-V4-Flash-w8a8
rank_offset=0  # Set to 8 on Decode node B.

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

**PD proxy** - once all endpoints are healthy, start the proxy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeHybridConnector` through `MultiConnector`, so KV offloading runs alongside the P-to-D transfer. Requests go through the proxy at `<PROXY_IP>:18590`.

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

### 4.1 Single Node (W8A8, TP8)

Run **inside the container**:

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AIV
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 8000 \
    --max-model-len 800000 \
    --max-num-batched-tokens 8192 \
    --served-model-name dsv4 \
    --gpu-memory-utilization 0.95 \
    --max-num-seqs 32 \
    --data-parallel-size 1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --no-disable-hybrid-kv-cache-manager \
    --model-loader-extra-config='{"enable_multithread_load": true, "num_threads": 128}' \
    --quantization ascend \
    --block-size 128 \
    --attention_config.indexer_kv_dtype int8 \
    --speculative-config '{"method": "dspark", "num_speculative_tokens": 7, "enforce_eager": true}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a3" markdown>

For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html).

Run **inside the container**:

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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html).

Run **inside the container**:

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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

Run the following command in the same container.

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Run **inside the container**:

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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

## 5. Call the API

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1" markdown>

Use the endpoint of the deployment mode you started: single-node modes use port 7800; the 2P2D deployment uses the proxy on port 18590.

```bash
export SERVICE_URL="http://<HOST_OR_PROXY>:<PORT>"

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

Expect HTTP 200, `dsv4` in the model list, and a chat completion response containing the `choices` field.

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

Once the service is ready, open a **second host terminal**:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models

curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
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

Expect HTTP 200, `dsv4` in the model list, and a chat completion response containing the `choices` field. Check UCM cache hits following [Verify External Cache](../../../observability/verify-cache.md).

</div>

<div class="ucm-variant" data-device="a3" markdown>

Once the service is ready, open a **second host terminal**:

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

Expect HTTP 200, `dsv4` in the model list, and a chat completion response containing the `choices` field.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

Once the service is ready, open a **second host terminal**:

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

Expect HTTP 200, `dsv4` in the model list, and a chat completion response containing the `choices` field.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

Once the service is ready, open another terminal on the host to check its health and send a request.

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

Expect HTTP 200, `deepseek-ai/DeepSeek-V4-Flash-0731` in the model list, and a chat completion response containing the `choices` field.

</div>
