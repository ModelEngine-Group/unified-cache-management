# Qwen4-35B-A3B

!!! info "文档基线"
    - **UCM 版本**: `v0.11.0`
    - **推理引擎**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.35.0rc1`)</span>

## 概览

| 硬件平台 | 推理引擎镜像版本 | 权重 / 量化版本 |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.35.0rc1` | [Qwen4-35B-A3B-w4a8](https://www.modelscope.cn/models/Eco-Tech/Qwen4-35B-A3B-w4a8) |

<div class="ucm-model-selector" data-ucm-model-selector data-engine="vllm-ascend" data-catalog='[{"device": "a2", "versions": ["0.35.0rc1"]}]'></div>

## 1. 支持特性与限制

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

| 部署方式 | 并行配置 | 外部缓存 |
| --- | --- | --- |
| PD 混合部署 | TP2 × PP1 × DP1 | UCM KV 前缀缓存，默认逐层读写 |
| PD 分离部署 | 两端各为 TP2 × PP1 × DP1 | Mooncake KV 传输，Prefill 使用 UCM KV 前缀缓存 |
| Encoder Cache Connector | TP2 × PP1 × DP1 | UCM 编码缓存 |

- **PD 分离限制**：两端使用 TP2 × PP1 × DP1 和 `BLNHC`，并移除官方示例中的 `VLLM_KV_CACHE_LAYOUT=BLHNC`。TP2 将两个 KV head 分到两个 rank，满足 Mooncake 的 NHD 传输要求。UCM v0.11.0 在昇腾上不支持 `BLHNC`。详见 [PD 分离部署](#42-pd)。

</div>

## 2. 启动 Docker 容器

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

## 3. 配置 UCM

将下面的配置保存为 `/workspace/ucm_config_example.yaml`。启动容器时用 `-v /path/to/ssd:/mnt/test` 挂载可写的 SSD 目录。UCM 示例将 `posix_capacity_gb` 留作注释，`Cache|Posix` 起服时要求填写该项。实测使用 `10240` GiB，部署时按可供 UCM 使用的 SSD 容量填写。 [UCM 示例 YAML](https://github.com/ModelEngine-Group/unified-cache-management/blob/4c8705d997422abbdbf9023426db88a857c60df3/examples/ucm_config_example.yaml) · [配置参数](../../../../reference/config-parameters.md)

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

## 4. 启动推理服务

### 4.1 混合部署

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

### 4.2 PD 分离部署

[vLLM Ascend 官方 A2 示例](https://docs.vllm.ai/projects/ascend/zh-cn/v0.35.0rc/tutorials/models/Qwen4-35B-A3B.html#52-basic-pd-separation-deployment)的 Prefill 使用 TP1 × PP2 × DP1，Decode 使用 TP1 × PP1 × DP2。两端设置 `VLLM_KV_CACHE_LAYOUT=BLHNC`，让 Mooncake 在 TP1 下按 KV head 传输。UCM v0.11.0 在昇腾上会拒绝该布局。

本文的 Prefill 和 Decode 都使用 TP2 × PP1 × DP1。TP2 将模型的两个 KV head 分到两个 rank，每个 rank 一个，满足 Mooncake 对 `BLNHC` 的 NHD 传输要求。PP2 只拆分模型层，TP1 的每个 rank 仍有两个 KV head。**P、D 两端都要删除 `export VLLM_KV_CACHE_LAYOUT=BLHNC`，并清除 `VLLM_KV_CACHE_LAYOUT`，让引擎自动选择 `BLNHC`。** Prefill 通过 `MultiConnector` 组合 Mooncake 和 UCM，Decode 保留 Mooncake 并在 DP1 下关闭 Engram DP 共享内存。 [Mooncake 布局要求](https://github.com/vllm-project/vllm-ascend/issues/28020)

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

### 4.3 Encoder Cache Connector 部署

将下面的配置保存为 `/workspace/ucm_ec_config.yaml`。编码缓存使用单独的可写 SSD 目录。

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

## 5. 调用 API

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

预期返回 HTTP 200，生成文本位于 `choices[0].message.content`。PD 分离的聊天请求发往 Coordinator 的 `18510` 端口，模型名为 `Qwen4-35B-A3B`。图像请求见 [Encoder Cache 复用](../../../../developer-guide/features/ec-connector.md)。
