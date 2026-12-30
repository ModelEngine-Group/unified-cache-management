# MiniMax-M3

!!! info "文档基线"
    - **UCM 版本**: `v0.11.0`
    - **推理引擎**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.34.0rc1`) · vLLM (`0.34.0`)</span>

## 概览

| 硬件平台 | 推理引擎镜像版本 | 权重 / 量化版本 |
| --- | --- | --- |
| A3 | `vLLM-Ascend 0.34.0rc1` | `MiniMax-M3-w8a8` |
| H100 | `vLLM 0.34.0` | `MiniMax-M3` |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a3", "versions": ["0.34.0rc1"]}, {"device": "h100", "versions": ["0.34.0"]}]'></div>

## 1. 支持特性与限制

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

*待补充 — **A3 / vLLM-Ascend 0.34.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.34.0" markdown>

*待补充 — **H100 / vLLM 0.34.0** 的支持特性与限制将在此补充。*

</div>

## 2. 启动 Docker 容器

<div class="ucm-variant" data-device="a3" markdown>

本教程使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 `MiniMax-M3-w8a8`（搭配 `MiniMax-M3-DSpark` 推测解码）并接入 UCM。

将 `MODEL_PATH` 和 `DSPARK_MODEL_PATH` 分别设为本地模型与 DSpark 权重目录，在**宿主机**执行（如需使用预装 UCM 的镜像，也可从[快速开始](../../../quick_start/index.md#vllm-ascend)复制适配 Atlas 800I A3 的 **UCM 镜像**地址到 `IMAGE`）：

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

如果使用的是没有预装 UCM 的标准 vLLM-Ascend 镜像，在**容器内**进入已准备好的官方 `develop` 源码目录后执行：

```bash
cd /workspace/unified-cache-management

export PLATFORM=ascend-a3
pip install -v -e . --no-build-isolation

# 验证安装
python -c "import ucm; print(ucm.__file__)"
```

</div>

<div class="ucm-variant" data-device="h100" markdown>

使用两台各配备 8 张 NVIDIA H100 的主机部署 MiniMax-M3。vLLM 跨节点使用 TP16，并通过 EAGLE3 每次推测 3 个 token。

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

在两台主机上分别设置主模型和 EAGLE3 权重路径。将示例 RDMA 设备替换为本机网卡对应的设备，确保容器可访问该设备。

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

<div class="ucm-variant" data-device="h100" markdown>

在两个容器中分别创建相同的 UCM 配置文件。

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

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

## 4. 启动推理服务

<div class="ucm-variant" data-device="a3" markdown>

在**容器内**执行：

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

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="h100" markdown>

两端都将 `MASTER_ADDR` 设为主节点的可达 IP，并按本机网络调整 Gloo 网卡、NCCL HCA 和 GID 索引。先启动主节点，趁它等待其他节点加入时启动从节点。两端通过端口 `29501` 建立通信。

为规避 vLLM v0.34.0 的版本问题，使用该版本时，需在主节点和从节点的启动命令中均添加 `--no-numa-bind`，可放在 `--tool-call-parser` 前。

**主节点 (rank 0)**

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

**从节点 (rank 1)**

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

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

## 5. 调用 API

<div class="ucm-variant" data-device="a3" markdown>

服务就绪后，打开**第二个宿主机终端**：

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

预期返回 HTTP 200，模型列表包含 `minimax-m3`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="h100" markdown>

服务就绪后，在主节点宿主机上执行以下命令。从节点以 `--headless` 模式运行。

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

预期返回 HTTP 200，模型列表包含 `/models/MiniMax-M3`，Chat Completions 响应包含 `choices` 字段。

</div>
