# MiniMax-M3.1-Flash

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.34.0rc1`) · vLLM (`0.34.0`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A3 | `vLLM-Ascend 0.34.0rc1` | [MiniMax-M3.1-Flash-W4A8](https://www.modelscope.cn/models/vllm-ascend/MiniMax-M3.1-Flash-W4A8) |
| A5 | `vLLM-Ascend 0.34.0rc1` | [MiniMax-M3.1-Flash-W8A8-MXFP8](https://www.modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8-mxfp8) |
| H100 | `vLLM 0.34.0` | `MiniMax-M3.1-Flash` |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a3", "versions": ["0.34.0rc1"]}, {"device": "a5", "versions": ["0.34.0rc1"]}, {"device": "h100", "versions": ["0.34.0"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A3 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A5 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.34.0" markdown>

*TBD — Supported features and restrictions for **H100 / vLLM 0.34.0** will be documented here.*

</div>

## 2. Start the Docker Container

<div class="ucm-variant" data-device="a3" markdown>

Deploy [MiniMax-M3.1-Flash-W4A8](https://www.modelscope.cn/models/vllm-ascend/MiniMax-M3.1-Flash-W4A8) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800I A3.

Set `MODEL_PATH` to the local model directory and copy an A3-compatible **UCM image** reference supporting MiniMax-M3.1-Flash from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

```bash
export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W4A8
export IMAGE='<full A3 UCM image reference from Quickstart>'
export CONTAINER_NAME=minimax31flash-ucm-a3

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
    -v "$MODEL_PATH:/data/weights/MiniMax-M3.1-Flash-W4A8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a5" markdown>

=== "Single-node deployment"

    Deploy [MiniMax-M3.1-Flash-W8A8-MXFP8](https://www.modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8-mxfp8) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

    Set the weights path and a [UCM image](../../../quick_start/index.md) for A5 based on vLLM-Ascend v0.34.0rc1 on the host, then start Docker.

    ```bash
    export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8
    export IMAGE='<A5 UCM image with vLLM-Ascend v0.34.0rc1>'
    export CONTAINER_NAME=minimax31flash-ucm-a5

    mkdir -p /data/ucm/cache /data/ucm/log
    docker pull "$IMAGE"

    docker run --rm -it \
        --name "$CONTAINER_NAME" \
        --network host \
        --shm-size=100g \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
        -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
        -v /etc/hixlep/:/etc/hixlep/ \
        -v /usr/local/sbin:/usr/local/sbin \
        -v /lib/route.conf:/lib/route.conf \
        -v "$MODEL_PATH:/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8:ro" \
        -v /data/ucm:/data/ucm \
        -e ENABLE_UCM_PATCH=1 \
        -e UCM_LOG_PATH=/data/ucm/log \
        --workdir /workspace \
        --entrypoint /bin/bash \
        "$IMAGE"
    ```

    This command requires [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime) on the host. It reads `ASCEND_VISIBLE_DEVICES`, mounts the driver and binds the selected devices to the container, so no `/dev/davinci*` device is mapped manually.

=== "PD disaggregation"

    Run MiniMax-M3.1-Flash-W8A8-MXFP8 with vLLM-Ascend on three hosts with eight Ascend 950DT devices each. The Prefill host (DP1, TP4, PP2) uses MultiConnector to cache KV in UCM and transfer it via MooncakeConnectorV1 to one Decode instance (DP4, TP4, PP1) spanning two hosts. The first runs DP ranks 0 and 1, and the second runs ranks 2 and 3.

    Set the weights path and a [UCM image](../../../quick_start/index.md) that supports this model on all three hosts, then start Docker.

    ```bash
    export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8
    export IMAGE='<A5 UCM image with vLLM-Ascend>'
    export CONTAINER_NAME=minimax31flash-ucm-a5

    mkdir -p /data/ucm/cache /data/ucm/log
    docker pull "$IMAGE"

    docker run --rm -it \
        --name "$CONTAINER_NAME" \
        --network host \
        --shm-size=100g \
        -e ASCEND_VISIBLE_DEVICES=0-7 \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
        -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
        -v /etc/hixlep/:/etc/hixlep/ \
        -v /usr/local/sbin:/usr/local/sbin \
        -v /lib/route.conf:/lib/route.conf \
        -v "$MODEL_PATH:/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8:ro" \
        -v /data/ucm:/data/ucm \
        -e UCM_LOG_PATH=/data/ucm/log \
        --workdir /workspace \
        --entrypoint /bin/bash \
        "$IMAGE"
    ```

</div>

<div class="ucm-variant" data-device="h100" markdown>

Serve MiniMax-M3.1-Flash with vLLM on eight H100 GPUs in one host using TP8 and FP8 KV cache.

Set the weights path and a [UCM image](../../../quick_start/index.md) that supports this model on the host, then start Docker.

```bash
export MODEL_PATH=/models/MiniMax-M3.1-Flash
export IMAGE='<H100 UCM image with vLLM>'
export CONTAINER_NAME=minimax31flash-ucm-h100

mkdir -p /data/ucm/cache /data/ucm/log
docker pull "$IMAGE"

docker run --rm -it \
    --name "$CONTAINER_NAME" \
    --gpus '"device=0,1,2,3,4,5,6,7"' \
    --ipc=host \
    --network=host \
    -v "$MODEL_PATH:/models/MiniMax-M3.1-Flash:ro" \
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

<div class="ucm-variant" data-device="a5" markdown>

=== "Single-node deployment"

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

=== "PD disaggregation"

    Run only in the Prefill container.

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

Run inside the container.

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

</div>

## 4. Launch the Service

<div class="ucm-variant" data-device="a3" markdown>

For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M3.1-Flash.html). Set `HCCL_IF_IP` to the host communication IP of the current node, as required by the official A3 example.

Run **inside the container**:

```bash
export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W4A8
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_IF_BASE_PORT=61000
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_IF_IP="<host communication IP>"

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --served-model-name minimax-m3.1-flash \
    --trust-remote-code \
    --max-model-len 133000 \
    --tensor-parallel-size 4 \
    --data-parallel-size 4 \
    --enable-expert-parallel \
    --max-num-seqs 32 \
    --disable-hybrid-kv-cache-manager \
    --gpu-memory-utilization 0.92 \
    --quantization ascend \
    --reasoning-parser minimax_m3 \
    --enable-auto-tool-choice \
    --tool-call-parser minimax_m3 \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --enable-chunked-prefill \
    --enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --additional-config '{
        "enable_cpu_binding": true,
        "enable_flashcomm1": true,
        "multistream_overlap_shared_expert": true,
        "enable_shared_expert_dp": true,
        "weight_nz_mode": 1
    }' \
    --speculative-config '{
        "method":"dspark",
        "num_speculative_tokens":7,
        "enforce_eager":false,
        "kv_cache_dtype":"bfloat16"
    }' \
    --safetensors-load-strategy prefetch \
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

<div class="ucm-variant" data-device="a5" markdown>

=== "Single-node deployment"

    For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M3.1-Flash.html).

    Run **inside the container**:

    ```bash
    export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --max-model-len 133000 \
        --tensor-parallel-size 4 \
        --data-parallel-size 2 \
        --enable-expert-parallel \
        --max-num-seqs 32 \
        --disable-hybrid-kv-cache-manager \
        --gpu-memory-utilization 0.92 \
        --quantization ascend \
        --reasoning-parser minimax_m3 \
        --limit-mm-per-prompt '{"image":1,"video":0}' \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{
            "enable_cpu_binding": true,
            "enable_flashcomm1": true,
            "multistream_overlap_shared_expert": false,
            "enable_shared_expert_dp": true
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true,
            "kv_cache_dtype":"bfloat16"
        }' \
        --safetensors-load-strategy prefetch \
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

=== "PD disaggregation"

    Run the following in all three containers, replacing the example IPs and local network interface.

    ```bash
    export MODEL_PATH=/data/weights/MiniMax-M3.1-Flash-W8A8-MXFP8
    export NIC_NAME=eth0
    export PREFILL_IP=192.0.2.10
    export DECODE1_IP=192.0.2.11
    export DECODE2_IP=192.0.2.12
    ```

    **Prefill**

    ```bash
    LOCAL_IP=$PREFILL_IP
    UCM_CONFIG_FILE=/workspace/ucm_config_example.yaml
    SERVICE_PORT=31050
    DP_RPC_PORT=6884
    KV_PORT=30000
    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=133000
    MAX_BATCHED_TOKENS=8000
    GPU_MEMORY_UTILIZATION=0.85
    export ENABLE_UCM_PATCH=1
    export VLLM_CPU_AFFINITY=1
    export VLLM_SERVER_DEV_MODE=1

    export VLLM_USE_FASTOKENS=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=512
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    KV_ROLE=kv_producer

    read -r -d '' KV_CONFIG <<KVEOF || true
    {
        "kv_connector": "MultiConnector",
        "kv_role": "${KV_ROLE}",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV1",
                    "kv_buffer_device": "npu",
                    "kv_role": "${KV_ROLE}",
                    "kv_port": ${KV_PORT},
                    "kv_connector_extra_config": {
                        "use_ascend_direct": true,
                        "prefill": {"dp_size": 1, "tp_size": 4, "pp_size": 2},
                        "decode": {"dp_size": 4, "tp_size": 4, "pp_size": 1}
                    }
                },
                {
                    "kv_connector": "UCMConnector",
                    "kv_role": "kv_both",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_connector_extra_config": {
                        "UCM_CONFIG_FILE": "${UCM_CONFIG_FILE}"
                    }
                }
            ]
        }
    }
    KVEOF

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 1 \
        --data-parallel-size-local 1 \
        --data-parallel-address "$LOCAL_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 2 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --dtype bfloat16 \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --enforce-eager \
        --enable-chunked-prefill \
        --enable-prefix-caching \
        --additional-config '{
            "enable_cpu_binding": true,
            "multistream_overlap_shared_expert": true,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true,
            "enable_fused_mc2": 0
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config "$KV_CONFIG"
    ```

    Save the following as `decode.sh` in both Decode containers. Run `bash decode.sh "$DECODE1_IP" 0` on the first and `bash decode.sh "$DECODE2_IP" 2` on the second concurrently.

    ```bash
    LOCAL_IP=$1
    DECODE_HEAD_IP=$DECODE1_IP
    SERVICE_PORT=31060
    DP_RPC_PORT=6885
    KV_PORT=26900
    MAX_NUM_SEQS=128
    MAX_MODEL_LEN=133000
    MAX_BATCHED_TOKENS=8000
    GPU_MEMORY_UTILIZATION=0.92

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=1800
    export HCCL_BUFFSIZE=1024
    export HCCL_IF_IP="$LOCAL_IP"
    export HCCL_OP_EXPANSION_MODE="CCU_SCHED"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port "$SERVICE_PORT" \
        --data-parallel-size 4 \
        --data-parallel-size-local 2 \
        --data-parallel-start-rank "$2" \
        --data-parallel-address "$DECODE_HEAD_IP" \
        --data-parallel-rpc-port "$DP_RPC_PORT" \
        --tensor-parallel-size 4 \
        --pipeline-parallel-size 1 \
        --served-model-name minimax-m3.1-flash \
        --trust-remote-code \
        --dtype bfloat16 \
        --max-num-seqs "$MAX_NUM_SEQS" \
        --max-num-batched-tokens "$MAX_BATCHED_TOKENS" \
        --max-model-len "$MAX_MODEL_LEN" \
        --disable-hybrid-kv-cache-manager \
        --enable-expert-parallel \
        --quantization ascend \
        --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
        --distributed-executor-backend mp \
        --kv-cache-dtype fp8 \
        --reasoning-parser minimax_m3 \
        --enable-auto-tool-choice \
        --tool-call-parser minimax_m3 \
        --language-model-only \
        --safetensors-load-strategy prefetch \
        --enable-prefix-caching \
        --seed 1024 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":1024}' \
        --additional-config '{
            "enable_cpu_binding": true,
            "ascend_compilation_config": {
                "fuse_norm_quant": false,
                "fuse_qknorm_rope": true
            },
            "multistream_overlap_shared_expert": true,
            "enable_shared_expert_dp": true,
            "enable_flashcomm1": true
        }' \
        --speculative-config '{
            "method":"dspark",
            "num_speculative_tokens":7,
            "enforce_eager":true,
            "kv_cache_dtype":"bfloat16"
        }' \
        --kv-transfer-config '{
            "kv_connector": "MooncakeConnectorV1",
            "kv_role": "kv_consumer",
            "kv_port": "'"$KV_PORT"'",
            "kv_connector_extra_config": {
                "use_ascend_direct": true,
                "prefill": {
                    "dp_size": 1,
                    "tp_size": 4,
                    "pp_size": 2
                },
                "decode": {
                    "dp_size": 4,
                    "tp_size": 4,
                    "pp_size": 1
                }
            }
        }'
    ```

    Open another shell in the Prefill container, export the IP variables again, and set `PROXY_PY` to the script path in your image before starting the proxy.

    ```bash
    PROXY_PORT=19080

    PROXY_PY="/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py"

    export no_proxy="${no_proxy:+${no_proxy},}${PREFILL_IP},${DECODE1_IP},${DECODE2_IP}"
    export NO_PROXY="$no_proxy"
    python3 "$PROXY_PY" \
        --host 0.0.0.0 \
        --port "$PROXY_PORT" \
        --prefiller-hosts "$PREFILL_IP" \
        --prefiller-ports 31050 \
        --decoder-hosts "$DECODE1_IP" "$DECODE2_IP" \
        --decoder-ports 31060 31060 \
        --max-retries 0 \
        --workers 4
    ```

</div>

<div class="ucm-variant" data-device="h100" markdown>

Start the service inside the container. The model name defaults to the weights path.

```bash
export ENABLE_UCM_PATCH=1
export VLLM_SERVER_DEV_MODE=1

vllm serve /models/MiniMax-M3.1-Flash \
  --host 0.0.0.0 \
  --port 8000 \
  --block-size 128 \
  --disable-hybrid-kv-cache-manager \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype": "fp8"}' \
  --compilation-config '{"cudagraph_mode": "FULL_AND_PIECEWISE"}' \
  --tensor-parallel-size 8 \
  --moe-backend marlin \
  --reasoning-parser minimax_m3 \
  --tool-call-parser minimax_m3 \
  --enable-auto-tool-choice \
  --kv-transfer-config \
    '{
         "kv_connector": "UCMConnector",
         "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
         "kv_role": "kv_both",
         "kv_connector_extra_config": {
                 "UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"
         }
     }' \
  2>&1 | tee "minimaxm31_server.log"
```

</div>

## 5. Call the API

<div class="ucm-variant" data-device="a3" markdown>

Once the service is ready, open a **second host terminal**:

```bash
curl --fail http://127.0.0.1:7800/health
curl --fail http://127.0.0.1:7800/v1/models

curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "minimax-m3.1-flash",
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

Expect HTTP 200, `minimax-m3.1-flash` in the model list, and a chat completion response containing the `choices` field.

</div>

<div class="ucm-variant" data-device="a5" markdown>

=== "Single-node deployment"

    Once the service is ready, open a **second host terminal**:

    ```bash
    curl --fail http://127.0.0.1:7800/health
    curl --fail http://127.0.0.1:7800/v1/models

    curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{
            "model": "minimax-m3.1-flash",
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

    Expect HTTP 200, `minimax-m3.1-flash` in the model list, and a chat completion response containing the `choices` field.

=== "PD disaggregation"

    On the Prefill host, replace the example IPs, check all three services and send a request through the proxy.

    ```bash
    curl -fsS http://192.0.2.10:31050/health
    curl -fsS http://192.0.2.11:31060/health
    curl -fsS http://192.0.2.12:31060/health

    curl --fail-with-body http://127.0.0.1:19080/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{
            "model": "minimax-m3.1-flash",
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

    Expect a response containing `choices`. Repeat requests with the same long prefix and follow [Verify external cache](../../../observability/verify-cache.md) to check UCM hits.

</div>

<div class="ucm-variant" data-device="h100" markdown>

Once the service is ready, open a **second host terminal**:

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models

curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "/models/MiniMax-M3.1-Flash",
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

Expect HTTP 200, `/models/MiniMax-M3.1-Flash` in the model list, and a chat completion response containing the `choices` field.

Repeat requests with the same long prefix and follow [Verify external cache](../../../observability/verify-cache.md) to check UCM hits.

</div>
