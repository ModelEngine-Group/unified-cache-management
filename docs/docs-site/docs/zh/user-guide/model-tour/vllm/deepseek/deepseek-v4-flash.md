# DeepSeek-V4-Flash

!!! info "文档基线"
    - **UCM 版本**: `v0.11.0`
    - **推理引擎**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.30.0`, `0.32.0rc1`, `0.34.0rc1`, `0.35.0rc1`) · vLLM (`0.33.0`, `0.34.0`, `0.35.0`)</span>

## 概览

| 硬件平台 | 推理引擎镜像版本 | 权重 / 量化版本 |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1 / 0.35.0rc1` | [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) / `DeepSeek-V4-Flash-w8a8` |
| A3 | `vLLM-Ascend 0.34.0rc1` | [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) |
| A5 | `vLLM-Ascend 0.34.0rc1 / 0.35.0rc1` | [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) |
| H100 | `vLLM 0.33.0 / 0.34.0 / 0.35.0` | [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a2", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1", "0.35.0rc1"]}, {"device": "a3", "versions": ["0.34.0rc1"]}, {"device": "a5", "versions": ["0.34.0rc1", "0.35.0rc1"]}, {"device": "h100", "versions": ["0.33.0", "0.34.0", "0.35.0"]}]'></div>

## 1. 支持特性与限制

<div class="ucm-variant" data-device="a2" data-version="0.30.0" markdown>

*待补充 — **A2 / vLLM-Ascend 0.30.0** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.32.0rc1" markdown>

*待补充 — **A2 / vLLM-Ascend 0.32.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.34.0rc1" markdown>

*待补充 — **A2 / vLLM-Ascend 0.34.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

*待补充 — **A2 / vLLM-Ascend 0.35.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

*待补充 — **A3 / vLLM-Ascend 0.34.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

*待补充 — **A5 / vLLM-Ascend 0.34.0rc1** 的支持特性与限制将在此补充。*

- 单节点内 DP 数为 1 时，建议在 UCM YAML 根节点打开 `use_prefetch: true` 以获得更好的性能；单节点内多 DP 保持默认。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

*待补充 — **A5 / vLLM-Ascend 0.35.0rc1** 的支持特性与限制将在此补充。*

- 单节点内 DP 数为 1 时，建议在 UCM YAML 根节点打开 `use_prefetch: true` 以获得更好的性能；单节点内多 DP 保持默认。

</div>

<div class="ucm-variant" data-device="h100" data-version="0.33.0" markdown>

*待补充 — **H100 / vLLM 0.33.0** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.34.0" markdown>

*待补充 — **H100 / vLLM 0.34.0** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.35.0" markdown>

*待补充 — **H100 / vLLM 0.35.0** 的支持特性与限制将在此补充。*

</div>

## 2. 启动 Docker 容器

<div class="ucm-variant" data-device="a2" markdown>

在 Atlas 800 A2 上使用 UCM 部署 DeepSeek-V4-Flash，下面按部署方式分别说明。

将 `MODEL_PATH` 设为所选 DeepSeek-V4 的 checkpoint 目录（与下面所选部署方式中的路径一致），从[快速开始](../../../quick_start/index.md#vllm-ascend)复制 A2 兼容的 **UCM 镜像**地址到 `IMAGE`。在所选部署涉及的**每个节点**上执行：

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

本节使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 [DeepSeek-V4-Flash-w8a8-mtp](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4-Flash-w8a8-mtp) 并接入 UCM。拓扑沿用该模型家族的官方 A3 单机配置；MTP 权重使用 `mtp` 投机解码，替代官方示例中的 DSpark 变体。

将 `MODEL_PATH` 设为本地模型目录，并从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持该模型的 A3 兼容 **UCM 镜像**引用填入 `IMAGE`。在**宿主机**执行：

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8-mtp
export IMAGE='<A3 UCM 镜像完整引用，来自快速开始>'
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

本节使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) 并接入 UCM。

在宿主机上设置本地权重目录和包含 UCM 与 vLLM-Ascend v0.34.0rc1 的 A5 镜像地址。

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

该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

在单机 8 卡 Ascend A5（950PR 或 950DT）上部署 `DeepSeek-V4-Flash-0731`，采用 DP8 + EP。服务名为 `dsv4`。

在安装了 Ascend Docker Runtime 的宿主机上，将 `MODEL_PATH` 设为本地权重目录，将 `IMAGE` 替换为包含 UCM 和 vLLM-Ascend v0.35.0rc1 的 A5 镜像地址。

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
    -v "$MODEL_PATH:/data/weights/DeepSeek-V4-Flash-0731:ro" \
    -v /data/ucm:/data/ucm \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="h100" markdown>

本教程使用预构建 Docker 镜像，在 8 × NVIDIA H100 80GB 上通过 vLLM 部署 [DeepSeek-V4-Flash-0731](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4-Flash-0731) 并接入 UCM。

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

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

## 3. 配置 UCM

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1" markdown>

在**容器内**执行，按所选 Connector 版本创建 UCM 配置文件：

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

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB）；预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O。Connector v1 通过 `posix_data_trans_concurrency: 32` 限制并发 Posix 传输任务；Connector v2 通过 `cache_buffer_capacity_gb: 128` 配置主机内存缓存容量（GiB）。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`（请按实际存储卷容量调整 `posix_capacity_gb`）：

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

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
- `posix_capacity_gb` 设置 UCM 可使用的文件系统容量（GiB），应小于实际可用存储空间（例如 2 TiB 卷设为 `1024`）。
- `use_layerwise: false` 为 DeepSeek V4 的推荐配置，`enable_metrics: true` 开启 `/metrics` 指标暴露。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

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

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1,0.35.0rc1" markdown>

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

单节点内 DP 数为 1 时，建议在 YAML 根节点打开 `use_prefetch: true` 以获得更好的性能；单节点内多 DP 保持默认。4.2 的 Prefill 实例为单 DP，按下面这份创建配置文件：

```bash
cat > /workspace/ucm_config_example.yaml <<'EOF'
use_prefetch: true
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

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

<div class="ucm-variant" data-device="h100" markdown>

在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/DeepSeek-V4-Flash-0731/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 128` 限制并发传输任务数。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

## 4. 启动推理服务

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1" markdown>

### 4.1 单机部署（W8A8，MTP）

服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html)。

在**容器内**执行：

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

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

### 4.2 单机部署（W8A8）

在**容器内**执行：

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

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | Connector v1 使用 `ucm.integration.vllm.ucm_connector`，Connector v2 使用 `ucm.integration.vllm.v2.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`（v1）或 `/workspace/ucm_config_v2.yaml`（v2）。 |

### 4.3 2P2D（W8A8）

服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html)。

采用 2P2D PD 分离部署，共四个 A2 节点：Prefill 为 ExternalDP2 x PCP8 x TP1（每节点 1 个引擎），Decode 为 DP16 x TP1（每节点 8 个引擎）。

**节点 P（Prefill）** - 在每个 Prefill 节点的容器内执行：

```bash
set -euo pipefail
nic_name="<NETWORK_INTERFACE>"
local_ip="<THIS_PREFILL_NODE_IP>"
head_ip="<PREFILL_NODE_A_IP>"
p_rank=0  # Prefill 节点 B 上改为 1。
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

**节点 D（Decode）** - 在每个 Decode 节点的容器内执行：

```bash
set -euo pipefail
nic_name="<NETWORK_INTERFACE>"
local_ip="<THIS_DECODE_NODE_IP>"
head_ip="<DECODE_NODE_A_IP>"
model_path=/data/weights/DeepSeek-V4-Flash-w8a8
rank_offset=0  # Decode 节点 B 上改为 8。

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

**PD 代理** - 待所有端点就绪后，启动负载均衡代理：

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

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeHybridConnector` 串联，KV 卸载与 P-to-D 传输并行生效。请求统一走 `<PROXY_IP>:18590` 的代理。

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

### 4.1 单机部署（W8A8，DP2/TP4）

在单个 Atlas 800 A2 节点上通过 DP2/TP4 部署 DeepSeek-V4-Flash，并接入 UCM（vLLM-Ascend 0.35.0rc1）。

在**容器内**执行：

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-w8a8

export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AIV
export VLLM_SERVER_DEV_MODE=1
export ENABLE_UCM_PATCH=1
export VLLM_CPU_AFFINITY=1

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 10045 \
    --max-model-len 131072 \
    --max-num-batched-tokens 8192 \
    --served-model-name dsv4 \
    --gpu-memory-utilization 0.9 \
    --data-parallel-size 2 \
    --tensor-parallel-size 4 \
    --enable-expert-parallel \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --no-disable-hybrid-kv-cache-manager \
    --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 128}' \
    --quantization ascend \
    --block-size 128 \
    --attention_config.indexer_kv_dtype int8 \
    --speculative-config '{"method": "dspark", "num_speculative_tokens": 7, "enforce_eager": true}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

### 4.2 单机部署（W8A8，TP8）

在**容器内**执行：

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

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a3" markdown>

服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html)。

在**容器内**执行：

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

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

### 4.1 单机部署

服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html)。

在**容器内**执行：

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

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

### 4.1 单机部署

在同一容器内执行以下命令。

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

vllm serve /data/weights/DeepSeek-V4-Flash-0731 \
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
                "UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"
        }
    }' \
    2>&1 | tee "$LOG_FILE"
```

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1,0.35.0rc1" markdown>

### 4.2 单机 PD 分离部署

单台 950DT：Prefill 在 NPU 0-3 上以 DP1/TP1 + PCP4 运行，Decode 在 NPU 4-7 上以 DP4/TP1 + PCP1 运行。两个角色都在第 2 节启动的容器内、分终端执行，使用同一个节点 IP、不同的 DP RPC 端口（Prefill `12321`，Decode `12325`）。脚本沿用[官方 950DT PD 分离示例](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4-Flash.html#524-950dt-series-pd-separation-deployment)，UCM 只额外加入 `ENABLE_UCM_PATCH` 相关环境变量，并在 Prefill 的 `kv-transfer-config` 中串联 `UCMConnector`。

将官方示例中的公共启动器 `launch_online_dp.py` 与下方两个模板放在同一目录。两个模板都使用第 2 节的容器内权重路径 `/data/weights/DeepSeek-V4-Flash-0731` 和第 3 节的 UCM 配置文件 `/workspace/ucm_config_example.yaml`；Prefill 实例在本节点内为单 DP，该文件按第 3 节在 YAML 根节点带 `use_prefetch: true`。

**Prefill 模板** - 保存为 `run_prefill.sh`：

```bash
#!/usr/bin/env bash
nic_name="<NIC_NAME>"
local_ip="<NODE_IP>"

export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731

export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=120
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export TASK_QUEUE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export VLLM_USE_FASTOKENS=1
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

# With --pcp-size 4, the launcher passes 0,1,2,3 for this Prefill instance.
export ASCEND_RT_VISIBLE_DEVICES="$1"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

vllm serve "$MODEL_PATH" \
    --host "$local_ip" \
    --port "$2" \
    --served-model-name dsv4 \
    --data-parallel-size "$3" \
    --data-parallel-rank "$4" \
    --data-parallel-address "$5" \
    --data-parallel-rpc-port "$6" \
    --tensor-parallel-size "$7" \
    --prefill-context-parallel-size "$8" \
    --enable-expert-parallel \
    --seed 1024 \
    --max-model-len 1048576 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 16 \
    --no-disable-hybrid-kv-cache-manager \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
    --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
    --trust-remote-code \
    --block-size 32 \
    --kv-cache-dtype fp8 \
    --attention_config.indexer_kv_dtype fp8 \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --gpu-memory-utilization 0.9 \
    --enforce-eager \
    --additional-config '{"enable_cpu_binding":true,"enable_fused_mc2":0,"multistream_overlap_shared_expert":true,"enable_shared_expert_dp":true}' \
    --kv-transfer-config '{
        "kv_connector": "MultiConnector",
        "kv_role": "kv_producer",
        "kv_connector_extra_config": {
            "connectors": [
                {
                    "kv_connector": "MooncakeConnectorV2",
                    "kv_role": "kv_producer",
                    "kv_port": "30000",
                    "kv_connector_extra_config": {
                        "prefill": {
                            "dp_size": 1,
                            "tp_size": 1
                        },
                        "decode": {
                            "dp_size": 4,
                            "tp_size": 1
                        }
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
    }' \
    2>&1 | tee v4_flash_p.log
```

**Decode 模板** - 保存为 `run_decode.sh`：

```bash
#!/usr/bin/env bash
nic_name="<NIC_NAME>"
local_ip="<NODE_IP>"

export MODEL_PATH=/data/weights/DeepSeek-V4-Flash-0731

export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=120
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export TASK_QUEUE_ENABLE=1
export VLLM_USE_FASTOKENS=1

# The Decode group uses NPUs 4-7; each DP rank sees one of those NPUs.
export ASCEND_RT_VISIBLE_DEVICES="$(( $1 + 4 ))"
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

vllm serve "$MODEL_PATH" \
    --host "$local_ip" \
    --served-model-name dsv4 \
    --port "$2" \
    --data-parallel-size "$3" \
    --data-parallel-rank "$4" \
    --data-parallel-address "$5" \
    --data-parallel-rpc-port "$6" \
    --tensor-parallel-size "$7" \
    --prefill-context-parallel-size "$8" \
    --enable-expert-parallel \
    --seed 1024 \
    --max-model-len 1048576 \
    --max-num-batched-tokens 1024 \
    --max-num-seqs 56 \
    --async-scheduling \
    --block-size 32 \
    --kv-cache-dtype fp8 \
    --attention_config.indexer_kv_dtype fp8 \
    --no-enable-prefix-caching \
    --no-disable-hybrid-kv-cache-manager \
    --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
    --trust-remote-code \
    --tokenizer-mode deepseek_v4 \
    --tool-call-parser deepseek_v4 \
    --enable-auto-tool-choice \
    --reasoning-parser deepseek_v4 \
    --gpu-memory-utilization 0.9 \
    --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":false}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --kv-transfer-config '{
        "kv_connector": "MooncakeConnectorV2",
        "kv_role": "kv_consumer",
        "kv_port": "30100",
        "kv_connector_extra_config": {
            "prefill": {
                "dp_size": 1,
                "tp_size": 1
            },
            "decode": {
                "dp_size": 4,
                "tp_size": 1
            }
        }
    }' \
    --additional-config '{
        "ascend_compilation_config": {"enable_npugraph_ex": true,"enable_static_kernel": false},
        "enable_cpu_binding": true,"multistream_overlap_shared_expert": true,"scheduler_config": {"recompute_scheduler_enable": true},"enable_shared_expert_dp": true,"combine_quant_mode": 4
    }' \
    2>&1 | tee "v4_flash_d_dp${4}.log"
```

**启动 Decode 与 Prefill** - 在同一容器内分终端执行，工作目录为启动器与模板所在目录：

```bash
# Decode (NPUs 4-7)
python ./launch_online_dp.py --script ./run_decode.sh --dp-size 4 --tp-size 1 --pcp-size 1 --dp-size-local 4 --dp-rank-start 0 --dp-address "<NODE_IP>" --dp-rpc-port 12325 --vllm-start-port 7200

# Prefill (NPUs 0-3)
python ./launch_online_dp.py --script ./run_prefill.sh --dp-size 1 --tp-size 1 --pcp-size 4 --dp-size-local 1 --dp-rank-start 0 --dp-address "<NODE_IP>" --dp-rpc-port 12321 --vllm-start-port 7100
```

**PD proxy** - 待 Prefill 端点与四个 Decode 端点全部健康后启动 proxy：

```bash
python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 1999 \
  --workers 4 \
  --prefiller-hosts "<NODE_IP>" \
  --prefiller-ports 7100 \
  --decoder-hosts "<NODE_IP>" "<NODE_IP>" "<NODE_IP>" "<NODE_IP>" \
  --decoder-ports 7200 7201 7202 7203
```

Prefill 的 `--kv-transfer-config` 通过 `MultiConnector` 串联 `UCMConnector` 和 `MooncakeConnectorV2`；Decode 脚本只保留 Mooncake consumer，不读取 UCM 存储。请求通过 `<NODE_IP>:1999` 访问。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 选择 `MultiConnector`；Decode 保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` producer 条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="h100" markdown>

在**容器内**执行：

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

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

## 5. 调用 API

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1" markdown>

按你实际启动的部署方式选择 endpoint：单机模式使用端口 7800；2P2D 使用代理端口 18590。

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

预期返回 HTTP 200，模型列表包含 `dsv4`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

按你实际启动的部署方式选择端口：4.1 使用端口 `10045`，4.2 使用端口 `8000`：

```bash
export SERVICE_URL="http://<HOST>:<PORT>"

curl --fail "$SERVICE_URL/health"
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

预期返回 HTTP 200，模型列表包含 `dsv4`，Chat Completions 响应包含 `choices` 字段。可按[验证外部缓存](../../../observability/verify-cache.md)检查 UCM 命中。

</div>

<div class="ucm-variant" data-device="a3" markdown>

服务就绪后，打开**第二个宿主机终端**：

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

预期返回 HTTP 200，模型列表包含 `dsv4`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

服务就绪后，打开**第二个宿主机终端**：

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

预期返回 HTTP 200，模型列表包含 `dsv4`，Chat Completions 响应包含 `choices` 字段。

4.2 请向 `http://127.0.0.1:1999` 的 proxy 发送同样的请求。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

服务就绪后，在宿主机另开终端，检查服务状态并发送请求。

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

响应应包含 `choices`。按[验证外部缓存](../../../observability/verify-cache.md)检查 UCM 命中。

4.2 请向 `http://127.0.0.1:1999` 的 proxy 发送同样的请求。

</div>

<div class="ucm-variant" data-device="h100" markdown>

服务就绪后，打开**第二个宿主机终端**：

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

预期返回 HTTP 200，模型列表包含 `deepseek-ai/DeepSeek-V4-Flash-0731`，Chat Completions 响应包含 `choices` 字段。

</div>
