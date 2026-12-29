# Qwen4-35B-A3B

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.35.0rc1`)</span>

## Overview

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.35.0rc1` | [Qwen4-35B-A3B-w4a8](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8) |

<div class="ucm-model-selector" data-ucm-model-selector data-engine="vllm-ascend" data-catalog='[{"device": "a2", "versions": ["0.35.0rc1"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

| Deployment | Topology | External cache |
| --- | --- | --- |
| Mixed Prefill/Decode | TP2 × PP1 × DP1 | UCM KV prefix cache with default layerwise transfers |
| PD disaggregation | TP2 × PP1 × DP1 per role | Mooncake KV transfer and UCM KV prefix cache on Prefill |
| Encoder Cache Connector | TP2 × PP1 × DP1 | UCM encoder cache |

- **PD disaggregation restriction**. Use TP2 × PP1 × DP1 and `BLNHC` on both roles, and remove the upstream `VLLM_KV_CACHE_LAYOUT=BLHNC` setting. TP2 places one of the model's two KV heads on each rank, which meets the Mooncake NHD requirement. UCM v0.11.0 rejects `BLHNC` on Ascend. See [PD Disaggregation](#42-pd-disaggregation).

</div>

## 2. Start the Docker Container

```bash
# Reuse the host model cache at /root/.cache.
export IMAGE=quay.io/ascend/vllm-ascend:v0.35.0rc1
export NAME=vllm-ascend

docker run --rm \
  -e ASCEND_VISIBLE_DEVICES=0-7 \
  --name $NAME \
  --net=host \
  --shm-size=128g \
  -v /usr/local/Ascend/driver/tools/hccn_tool:/usr/local/Ascend/driver/tools/hccn_tool \
  -v /etc/hccn.conf:/etc/hccn.conf:ro \
  -v /root/.cache:/root/.cache \
  -it $IMAGE bash
```

## 3. Configure UCM

Save the configuration below as `/workspace/ucm_config_example.yaml`. When starting the container, bind-mount a writable SSD directory at `/mnt/test` with `-v /path/to/ssd:/mnt/test`. The UCM example leaves `posix_capacity_gb` commented out. `Cache|Posix` requires this field. The test used `10240` GiB. Set it to the SSD capacity available to UCM. [UCM example YAML](https://github.com/ModelEngine-Group/unified-cache-management/blob/4c8705d997422abbdbf9023426db88a857c60df3/examples/ucm_config_example.yaml) · [Configuration parameters](../../../../reference/config-parameters.md)

```yaml
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/mnt/test"
      posix_capacity_gb: 10240
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 128
```

## 4. Launch the Service

### 4.1 Mixed Prefill/Decode

```bash
export VLLM_USE_MODELSCOPE=True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_OP_EXPANSION_MODE="AIV"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1

export ENABLE_UCM_PATCH=1

vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name qwen4-35B \
    --trust-remote-code \
    --quantization ascend \
    --data-parallel-size 1 \
    --tensor-parallel-size 2 \
    --enable-expert-parallel \
    --max-model-len 1048576 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

### 4.2 PD Disaggregation

The [upstream Atlas A2 example](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/Qwen4-35B-A3B.html#52-basic-pd-separation-deployment) uses TP1 × PP2 × DP1 for Prefill and TP1 × PP1 × DP2 for Decode. It sets `VLLM_KV_CACHE_LAYOUT=BLHNC` on both roles for Mooncake's per-head transfer at TP1. UCM v0.11.0 rejects this layout on Ascend.

This deployment uses TP2 × PP1 × DP1 on both roles. TP2 splits the model's two KV heads across two ranks, one per rank, which meets the Mooncake NHD requirement for `BLNHC`. PP2 splits layers and leaves both KV heads on each TP1 rank. **Remove `export VLLM_KV_CACHE_LAYOUT=BLHNC` from both Prefill and Decode and unset `VLLM_KV_CACHE_LAYOUT`** so the engine can select `BLNHC`. Prefill uses `MultiConnector` with Mooncake and UCM. Decode uses Mooncake and disables Engram DP shared memory for DP1. [Mooncake layout requirement](https://github.com/vllm-project/vllm-ascend/issues/28020)

#### Prefill

```bash
local_ip="<LOCAL_SERVICE_IP>"
nic_name="<SERVICE_NETWORK_INTERFACE>"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
unset VLLM_KV_CACHE_LAYOUT

export VLLM_USE_MODELSCOPE=True
export PYTHONHASHSEED=0
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_HOST_IP="${local_ip}"
export HCCL_IF_IP="${local_ip}"
export GLOO_SOCKET_IFNAME="${nic_name}"
export TP_SOCKET_IFNAME="${nic_name}"
export HCCL_SOCKET_IFNAME="${nic_name}"
export HCCL_NPU_SOCKET_PORT_RANGE=63000-63099
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export HCCL_BUFFSIZE=512
export HCCL_BUFFSIZE_EP=512
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export VLLM_ENGINE_READY_TIMEOUT_S=2400
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

export ENABLE_UCM_PATCH=1

vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
    --host 127.0.0.1 \
    --port 18511 \
    --served-model-name Qwen4-35B-A3B \
    --trust-remote-code \
    --quantization ascend \
    --dtype bfloat16 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --data-parallel-size 1 \
    --tensor-parallel-size 2 \
    --pipeline-parallel-size 1 \
    --enable-expert-parallel \
    --data-parallel-address "${local_ip}" \
    --data-parallel-rpc-port 19511 \
    --master-addr "${local_ip}" \
    --master-port 29610 \
    --max-model-len 135168 \
    --max-num-seqs 64 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.9 \
    --enable-prefix-caching \
    --async-scheduling \
    --mamba-ssm-cache-dtype bfloat16 \
    --enforce-eager \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_prefill_mc2":false,"enable_fused_mc2":0,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"ascend_compilation_config":{"fuse_norm_quant":false}}' \
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_port": 33610,
                    "kv_connector_extra_config": {
                        "prefill": {
                            "dp_size": 1,
                            "tp_size": 2,
                            "pp_size": 1
                        },
                        "decode": {
                            "dp_size": 1,
                            "tp_size": 2,
                            "pp_size": 1
                        }
                    }
                },
                {
                    "kv_connector": "UCMConnector",
                    "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {
                        "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                    }
                }
            ]
        }
    }'
```

#### Decode

```bash
local_ip="<LOCAL_SERVICE_IP>"
nic_name="<SERVICE_NETWORK_INTERFACE>"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
unset VLLM_KV_CACHE_LAYOUT

export VLLM_USE_MODELSCOPE=True
export PYTHONHASHSEED=0
export ASCEND_RT_VISIBLE_DEVICES=2,3
export VLLM_HOST_IP="${local_ip}"
export HCCL_IF_IP="${local_ip}"
export GLOO_SOCKET_IFNAME="${nic_name}"
export TP_SOCKET_IFNAME="${nic_name}"
export HCCL_SOCKET_IFNAME="${nic_name}"
export HCCL_NPU_SOCKET_PORT_RANGE=63100-63199
export ASCEND_ENABLE_USE_FABRIC_MEM=1
export HCCL_BUFFSIZE=768
export HCCL_BUFFSIZE_EP=768
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True
export VLLM_ENGINE_READY_TIMEOUT_S=4800
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export LD_LIBRARY_PATH="$(python -c 'import mooncake; print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"

vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
    --host 127.0.0.1 \
    --port 18513 \
    --served-model-name Qwen4-35B-A3B \
    --trust-remote-code \
    --quantization ascend \
    --dtype bfloat16 \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --data-parallel-size 1 \
    --tensor-parallel-size 2 \
    --pipeline-parallel-size 1 \
    --enable-expert-parallel \
    --data-parallel-address "${local_ip}" \
    --data-parallel-rpc-port 19513 \
    --master-addr "${local_ip}" \
    --master-port 29630 \
    --max-model-len 135168 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.9 \
    --no-enable-prefix-caching \
    --async-scheduling \
    --mamba-ssm-cache-dtype bfloat16 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":false}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"enable_shared_expert_dp":true,"multistream_overlap_shared_expert":true,"scheduler_config":{"recompute_scheduler_enable":true},"ascend_compilation_config":{"fuse_norm_quant":false,"enable_npugraph_ex":true,"enable_static_kernel":true,"enable_super_kernel":false}}' \
    --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": 33630,
        "kv_connector_extra_config": {
            "prefill": {
                "dp_size": 1,
                "tp_size": 2,
                "pp_size": 1
            },
            "decode": {
                "dp_size": 1,
                "tp_size": 2,
                "pp_size": 1
            }
        }
    }'
```

#### MindIE Coordinator

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy

python -m coord --host 127.0.0.1 --port 18510 \
    --prefill 127.0.0.1:18511 \
    --decode 127.0.0.1:18513 \
    --dispatch-mode cpcd
```

### 4.3 Encoder Cache Connector Deployment

Save the configuration as `/workspace/ucm_ec_config.yaml`. Use a separate writable SSD directory for the encoder cache.

```yaml
ucm_ec_connector:
  ucm_connector_name: UcmPipelineStore
  ucm_connector_config:
    store_pipeline: "Cache|Posix"
    storage_backends: "/root/.cache/ucm-qwen4-ec"
    posix_io_engine: psync
    io_direct: true
    cache_rank_capacity_gb: 4
    posix_capacity_gb: 64
  enable_metrics: true
  encoder_cache_config:
    chunk_bytes_kb: 512
```

```bash
export VLLM_USE_MODELSCOPE=True
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES=0,1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_OP_EXPANSION_MODE="AIV"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export TASK_QUEUE_ENABLE=1

export ENABLE_UCM_PATCH=1

vllm serve Eco-Tech/Qwen4-35B-A3B-w4a8 \
    --host 0.0.0.0 \
    --port 8000 \
    --served-model-name qwen4-35B \
    --trust-remote-code \
    --quantization ascend \
    --data-parallel-size 1 \
    --tensor-parallel-size 2 \
    --enable-expert-parallel \
    --max-model-len 1048576 \
    --max-num-seqs 32 \
    --max-num-batched-tokens 4096 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser qwen4 \
    --reasoning-parser qwen4 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --additional-config '{"enable_cpu_binding":true,"multistream_overlap_shared_expert":false,"enable_shared_expert_dp":true}' \
    --ec-transfer-config '{
        "ec_connector": "UCMECConnector",
        "ec_connector_module_path": "ucm.integration.vllm.ucm_ec_connector",
        "ec_role": "ec_both",
        "ec_connector_extra_config": {
            "UCM_CONFIG_FILE": "/workspace/ucm_ec_config.yaml"
        }
    }'
```

## 5. Call the API

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/models

curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "qwen4-35B",
        "messages": [{"role": "user", "content": "Explain KV cache in one sentence."}],
        "max_completion_tokens": 128,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": false}
    }'
```

Expect HTTP 200 and generated text in `choices[0].message.content`. For PD disaggregation, use Coordinator port `18510` and model name `Qwen4-35B-A3B` in the chat request. For image requests, see [Encoder Cache Reuse](../../../../developer-guide/features/ec-connector.md).
