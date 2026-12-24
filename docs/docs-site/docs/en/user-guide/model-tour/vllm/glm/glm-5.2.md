# GLM-5.2

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.34.0rc1`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.34.0rc1` | [GLM-5.2-w4a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.2-w4a8c8) |

<div class="ucm-model-selector" data-ucm-model-selector data-engine="vllm-ascend" data-catalog='[{"device": "a2", "versions": ["0.34.0rc1"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="a2" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

## 2. Start the Docker Container

Deploy [GLM-5.2-w4a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.2-w4a8c8) with UCM on vLLM-Ascend 0.34.0rc1 using a prebuilt Docker image on a single Atlas 800 A2 node (8 cards, TP8). Both Connector v1 and Connector v2 configurations are provided.

Set `MODEL_PATH` to the local model directory and copy an A2-compatible **UCM image** reference supporting this model from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host**:

```bash
export MODEL_PATH=/data/weights/GLM-5.2-w4a8c8
export IMAGE='<full A2 UCM image reference from Quickstart>'
export CONTAINER_NAME=glm52w4a8c8-ucm-a2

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
    -v "$MODEL_PATH:/data/weights/GLM-5.2-w4a8c8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

## 3. Configure UCM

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

## 4. Launch the Service

Run **inside the container**:

=== "Connector v1"

    ```bash
    export MODEL_PATH=/data/weights/GLM-5.2-w4a8c8
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_BUFFSIZE=200
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export ACL_OP_INIT_MODE=1
    export CPU_AFFINITY_CONF=1
    export VLLM_ASCEND_ENABLE_MLAPO=1
    export VLLM_ENGINE_READY_TIMEOUT_S=3600
    export VLLM_RPC_TIMEOUT=3600000
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_CONNECT_TIMEOUT=1200
    export TASK_QUEUE_ENABLE=1
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --served-model-name glm52 \
        --data-parallel-size 1 \
        --tensor-parallel-size 8 \
        --enable-expert-parallel \
        --seed 1024 \
        --max-model-len 65536 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 128 \
        --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
        --trust-remote-code \
        --quantization ascend \
        --gpu-memory-utilization 0.9 \
        --kv-cache-dtype int8 \
        --attention_config.indexer_kv_dtype int8 \
        --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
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

=== "Connector v2"

    ```bash
    export MODEL_PATH=/data/weights/GLM-5.2-w4a8c8
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_OP_EXPANSION_MODE=AIV
    export HCCL_BUFFSIZE=200
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export ACL_OP_INIT_MODE=1
    export CPU_AFFINITY_CONF=1
    export VLLM_ASCEND_ENABLE_MLAPO=1
    export VLLM_ENGINE_READY_TIMEOUT_S=3600
    export VLLM_RPC_TIMEOUT=3600000
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_CONNECT_TIMEOUT=1200
    export TASK_QUEUE_ENABLE=1
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --served-model-name glm52 \
        --data-parallel-size 1 \
        --tensor-parallel-size 8 \
        --enable-expert-parallel \
        --seed 1024 \
        --max-model-len 65536 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 128 \
        --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
        --trust-remote-code \
        --quantization ascend \
        --gpu-memory-utilization 0.9 \
        --kv-cache-dtype int8 \
        --attention_config.indexer_kv_dtype int8 \
        --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --enable-prefix-caching \
        --async-scheduling \
        --api-server-count 1 \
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

## 5. Call the API

Once the service is ready, open a **second host terminal**:

```bash
curl --fail http://127.0.0.1:7800/health
curl --fail http://127.0.0.1:7800/v1/models

curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "glm52",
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

Expect HTTP 200, `glm52` in the model list, and a chat completion response containing the `choices` field.
