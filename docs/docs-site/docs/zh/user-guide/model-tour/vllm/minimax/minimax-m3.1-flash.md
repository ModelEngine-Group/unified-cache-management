# MiniMax-M3.1-Flash

!!! info "文档基线"
    - **UCM 版本**: `v0.11.0`
    - **推理引擎**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.34.0rc1`) · vLLM (`0.34.0`)</span>

## 概览

| 硬件平台 | 推理引擎镜像版本 | 权重 / 量化版本 |
| --- | --- | --- |
| A3 | `vLLM-Ascend 0.34.0rc1` | [MiniMax-M3.1-Flash-W4A8](https://www.modelscope.cn/models/vllm-ascend/MiniMax-M3.1-Flash-W4A8) |
| A5 | `vLLM-Ascend 0.34.0rc1` | [MiniMax-M3.1-Flash-W8A8-MXFP8](https://www.modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8-mxfp8) |
| H100 | `vLLM 0.34.0` | `MiniMax-M3.1-Flash` |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a3", "versions": ["0.34.0rc1"]}, {"device": "a5", "versions": ["0.34.0rc1"]}, {"device": "h100", "versions": ["0.34.0"]}]'></div>

## 1. 支持特性与限制

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

*待补充 — **A3 / vLLM-Ascend 0.34.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

*待补充 — **A5 / vLLM-Ascend 0.34.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.34.0" markdown>

*待补充 — **H100 / vLLM 0.34.0** 的支持特性与限制将在此补充。*

</div>

## 2. 启动 Docker 容器

<div class="ucm-variant" data-device="a3" markdown>

本教程使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 [MiniMax-M3.1-Flash-W4A8](https://www.modelscope.cn/models/vllm-ascend/MiniMax-M3.1-Flash-W4A8) 并接入 UCM。

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持 MiniMax-M3.1-Flash 且适配 Atlas 800I A3 的 **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

=== "单机部署"

    本教程使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [MiniMax-M3.1-Flash-W8A8-MXFP8](https://www.modelscope.cn/models/Eco-Tech/Minimax-M3.1-Flash-w8a8-mxfp8) 并接入 UCM。

    在宿主机上设置权重路径和基于 vLLM-Ascend v0.34.0rc1 的 A5 [UCM 镜像](../../../quick_start/index.md)，然后启动容器。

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

    该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

=== "PD 分离"

    使用 vLLM-Ascend 在三台 8 卡 Ascend 950DT 上部署 MiniMax-M3.1-Flash-W8A8-MXFP8。Prefill 独占一台（DP1、TP4、PP2），通过 MultiConnector 将 KV 写入 UCM，并通过 MooncakeConnectorV1 传给 Decode。一个 Decode 实例（DP4、TP4、PP1）跨两台主机运行，第一台负责 DP rank 0 和 1，第二台负责 DP rank 2 和 3。

    在三台宿主机上设置权重路径和支持该模型的 [UCM 镜像](../../../quick_start/index.md)，然后启动容器。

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

使用 vLLM 在单机 8 卡 H100 上部署 MiniMax-M3.1-Flash，使用 TP8 和 FP8 KV 缓存。

在一台宿主机上设置权重路径和支持该模型的 [UCM 镜像](../../../quick_start/index.md)，然后启动容器。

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

## 3. 配置 UCM

<div class="ucm-variant" data-device="a3" markdown>

在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

<div class="ucm-variant" data-device="a5" markdown>

=== "单机部署"

    在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

    - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
    - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
    - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

    参数定义见[配置参数](../../../../reference/config-parameters.md)。

=== "PD 分离"

    仅在 Prefill 容器内执行。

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

在容器内执行。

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

## 4. 启动推理服务

<div class="ucm-variant" data-device="a3" markdown>

服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M3.1-Flash.html)。按官方 A3 示例要求，将 `HCCL_IF_IP` 设为当前节点的主机通信 IP。

在**容器内**执行：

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

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a5" markdown>

=== "单机部署"

    服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/MiniMax-M3.1-Flash.html)。

    在**容器内**执行：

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

    `--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

    | 字段 | 作用 |
    | --- | --- |
    | `kv_connector` | 选择 `UCMConnector`。 |
    | `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
    | `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
    | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

=== "PD 分离"

    在三个容器中执行以下命令，将示例 IP 和本机通信网卡改为实际值。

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

    在两台 Decode 容器中分别保存以下内容为 `decode.sh`。在第一台运行 `bash decode.sh "$DECODE1_IP" 0`，同时在第二台运行 `bash decode.sh "$DECODE2_IP" 2`。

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

    在 Prefill 容器另开终端，重新设置上述 IP 变量，按镜像中的实际路径设置 `PROXY_PY` 并启动代理。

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

在容器内启动服务，默认模型名为权重路径。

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

## 5. 调用 API

<div class="ucm-variant" data-device="a3" markdown>

服务就绪后，打开**第二个宿主机终端**：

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

预期返回 HTTP 200，模型列表包含 `minimax-m3.1-flash`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a5" markdown>

=== "单机部署"

    服务就绪后，打开**第二个宿主机终端**：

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

    预期返回 HTTP 200，模型列表包含 `minimax-m3.1-flash`，Chat Completions 响应包含 `choices` 字段。

=== "PD 分离"

    在 Prefill 宿主机替换示例 IP，检查三个服务，再通过代理发送请求。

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

    响应应包含 `choices`。重复发送具有相同长前缀的请求，按[验证外部缓存](../../../observability/verify-cache.md)检查 UCM 命中。

</div>

<div class="ucm-variant" data-device="h100" markdown>

服务就绪后，打开**第二个宿主机终端**：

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

预期返回 HTTP 200，模型列表包含 `/models/MiniMax-M3.1-Flash`，Chat Completions 响应包含 `choices` 字段。

重复发送具有相同长前缀的请求，按[验证外部缓存](../../../observability/verify-cache.md)检查 UCM 命中。

</div>
