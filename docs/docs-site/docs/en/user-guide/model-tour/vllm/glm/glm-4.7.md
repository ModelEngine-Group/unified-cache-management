# GLM-4.7

!!! info "Document Baseline"
    - **UCM Version**: `≤ v0.8.1`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.23.0`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.23.0` | [GLM-4.7-W8A8-floatmtp](https://www.modelscope.cn/models/Eco-Tech/GLM-4.7-W8A8-floatmtp) |

<div class="ucm-model-selector" data-ucm-model-selector data-engine="vllm-ascend" data-catalog='[{"device": "a2", "versions": ["0.23.0"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="a2" data-version="0.23.0" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.23.0** will be documented here.*

</div>

## 2. Start the Docker Container

Deploy [GLM-4.7-W8A8-floatmtp](https://www.modelscope.cn/models/Eco-Tech/GLM-4.7-W8A8-floatmtp) with UCM on vLLM-Ascend using a prebuilt Docker image on Atlas 800 A2.

Set `MODEL_PATH` to the local model directory and copy a **UCM image** reference supporting GLM-4.7 and your Ascend hardware from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

```bash
export MODEL_PATH=/data/weights/GLM-4.7-W8A8-floatmtp
export IMAGE='<full Ascend UCM image reference from Quickstart>'
export CONTAINER_NAME=glm47-ucm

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
    -v "$MODEL_PATH:/data/weights/GLM-4.7-W8A8-floatmtp:ro" \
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

For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM4.x.html).

Run **inside the container**:

```bash
export MODEL_PATH=/data/weights/GLM-4.7-W8A8-floatmtp
export ENABLE_UCM_PATCH=1
export VLLM_CPU_AFFINITY=1
export HCCL_BUFFSIZE=512

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV

export VLLM_ASCEND_BALANCE_SCHEDULING=1
export VLLM_ASCEND_ENABLE_TOPK_OPTIMIZE=1

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --data-parallel-size 1 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --max-model-len 133000 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 16 \
    --async-scheduling \
    --quantization ascend \
    --trust-remote-code \
    --gpu-memory-utilization 0.9 \
    --speculative-config '{"num_speculative_tokens":3,"method":"mtp"}' \
    --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,512],"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --additional-config '{"enable_cpu_binding":false,"enable_shared_expert_dp":true,"ascend_fusion_config":{"fusion_ops_gmmswigluquant":false}}' \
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

## 5. Call the API

Once the service is ready, open a **second host terminal**:

```bash
curl --fail http://127.0.0.1:7800/health
curl --fail http://127.0.0.1:7800/v1/models

curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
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

Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.
