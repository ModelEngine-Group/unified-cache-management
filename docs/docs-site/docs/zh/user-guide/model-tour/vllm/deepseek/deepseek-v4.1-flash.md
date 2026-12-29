# DeepSeek-V4.1-Flash

!!! info "文档基线"
    - **UCM 版本**: `v0.11.0`
    - **推理引擎**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.30.0`, `0.32.0rc1`, `0.34.0rc1`, `0.35.0rc1`) · vLLM (`0.33.0`, `0.34.0`, `0.35.0`)</span>

## 概览

| 硬件平台 | 推理引擎镜像版本 | 权重 / 量化版本 |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1` | `DeepSeek-V4.1-Flash-w4a8` / `DeepSeek-V4.1-Flash-w8a8` |
| A2 | `vLLM-Ascend 0.35.0rc1` | `DeepSeek-V4.1-Flash-1214-w4a8` |
| A3 | `vLLM-Ascend 0.34.0rc1` | [DeepSeek-V4.1-Flash-w4a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8) |
| A5 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1` | [DeepSeek-V4.1-Flash-1017](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) |
| A5 | `vLLM-Ascend 0.35.0rc1` | [DeepSeek-V4.1-Flash-1214](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214) |
| H100 | `vLLM 0.33.0 / 0.34.0 / 0.35.0` | `DeepSeek-V4.1-Flash` |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a2", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1", "0.35.0rc1"]}, {"device": "a3", "versions": ["0.34.0rc1"]}, {"device": "a5", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1", "0.35.0rc1"]}, {"device": "h100", "versions": ["0.33.0", "0.34.0", "0.35.0"]}]'></div>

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

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

*待补充 — **A5 / vLLM-Ascend 0.30.0** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.32.0rc1" markdown>

*待补充 — **A5 / vLLM-Ascend 0.32.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

*待补充 — **A5 / vLLM-Ascend 0.34.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

*待补充 — **A5 / vLLM-Ascend 0.35.0rc1** 的支持特性与限制将在此补充。*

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

在 Atlas 800 A2 上使用 UCM 部署 DeepSeek-V4.1-Flash，下面按部署方式分别说明。

将 `MODEL_PATH` 设为所选 DeepSeek-V4.1 的 checkpoint 目录（与下面所选部署方式中的路径一致），从[快速开始](../../../quick_start/index.md#vllm-ascend)复制 A2 兼容的 **UCM 镜像**地址到 `IMAGE`。在所选部署涉及的**每个节点**上执行：

```bash
export MODEL_PATH=<PATH_TO_SELECTED_CHECKPOINT>
export IMAGE='<full A2 UCM image reference from Quickstart>'
export CONTAINER_NAME=deepseekv41-ucm-a2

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

本教程使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 [DeepSeek-V4.1-Flash-w4a8](https://www.modelscope.cn/models/Eco-Tech/DeepSeek-V4.1-Flash-1017-w4a8) 并接入 UCM。

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持 DeepSeek V4.1 的 A3 兼容 **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-w4a8
export IMAGE='<full A3 UCM image reference from Quickstart>'
export CONTAINER_NAME=deepseekv41-ucm-a3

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
    -v "$MODEL_PATH:/data/weights/DeepSeek-V4.1-Flash-w4a8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

本节使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [DeepSeek-V4.1-Flash-1017](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) 并接入 UCM。服务以 1P1D PD 分离架构部署在两个 950DT 节点。

将 `MODEL_PATH` 设为本地模型目录。`IMAGE` 使用 UCM v0.11.0rc1 发布的 A5 **UCM 镜像**。在**每个节点**的宿主机执行：

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017
export IMAGE=docker.io/unifiedcachemanager/vllm-ascend:v0.30.0-a5-ucm-0.11.0rc1
export CONTAINER_NAME=deepseekv41flash-ucm-a5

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
    -v "$MODEL_PATH:/data/weights/DeepSeek-V4.1-Flash-1017:ro" \
    -v /data/ucm:/data/ucm \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.32.0rc1" markdown>

使用 A5 UCM 镜像在 Ascend 950DT 上通过 vLLM-Ascend 0.32.0rc1 部署 [DeepSeek-V4.1-Flash-1017](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) 并接入 UCM。提供单机（DP8/EP8）和两个 950DT 节点的 1P1D PD 分离两种部署方式；服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)。

在宿主机上将 `MODEL_PATH` 设为本地权重目录，将 `IMAGE` 设为包含 UCM 和 vLLM-Ascend v0.32.0rc1 的 A5 镜像。每个节点都执行：

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017
export IMAGE='<A5 UCM image with vLLM-Ascend v0.32.0rc1>'
export CONTAINER_NAME=deepseekv41flash-ucm-a5-v0320rc1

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
    -v "$MODEL_PATH:/data/weights/DeepSeek-V4.1-Flash-1017:ro" \
    -v /data/ucm:/data/ucm \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

该命令要求宿主机安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，无需手动映射 `/dev/davinci*` 设备。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

使用 A5 UCM 镜像在 Ascend 950DT 上通过 vLLM-Ascend 0.34.0rc1 部署 [DeepSeek-V4.1-Flash-1017](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1017) 并接入 UCM。提供单机（DP8/EP8）和两个 950DT 节点的 1P1D PD 分离两种部署方式；服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)。

在宿主机上将 `MODEL_PATH` 设为本地权重目录，将 `IMAGE` 设为包含 UCM 和 vLLM-Ascend v0.34.0rc1 的 A5 镜像。每个节点都执行：

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017
export IMAGE='<A5 UCM image with vLLM-Ascend v0.34.0rc1>'
export CONTAINER_NAME=deepseekv41flash-ucm-a5-v0340rc1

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
    -v "$MODEL_PATH:/data/weights/DeepSeek-V4.1-Flash-1017:ro" \
    -v /data/ucm:/data/ucm \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

该命令要求宿主机安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，无需手动映射 `/dev/davinci*` 设备。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

在单机 8 卡 Ascend A5（950PR 或 950DT）上部署 [DeepSeek-V4.1-Flash-1214](https://www.modelscope.cn/models/deepseek-ai/DeepSeek-V4.1-Flash-1214)，采用 DP8 + EP。服务名为 `dsv41`。

在安装了 Ascend Docker Runtime 的宿主机上，将 `MODEL_PATH` 设为本地权重目录，将 `IMAGE` 替换为包含 UCM 和 vLLM-Ascend v0.35.0rc1 的 A5 镜像地址。

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1214
export IMAGE='<A5 UCM image with vLLM-Ascend v0.35.0rc1>'
export CONTAINER_NAME=a5-deepseek-v4-1-flash-v0350rc1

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
    -v "$MODEL_PATH:/share/models/DeepSeek-V4.1-Flash-1214:ro" \
    -v /data/ucm:/data/ucm \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="h100" markdown>

本教程使用预构建 Docker 镜像，在 8 × NVIDIA H100 80GB 上通过 vLLM 部署 `DeepSeek-V4.1-Flash` 并接入 UCM。

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

```bash
export MODEL_PATH=/mnt/model/DeepSeek-V4.1-Flash
export IMAGE='<full CUDA UCM image reference from Quickstart>'
export CONTAINER_NAME=h100-ucm

mkdir -p /data/ucm/DeepSeek-V4.1-Flash/cache /data/ucm/DeepSeek-V4.1-Flash/log
docker pull "$IMAGE"

docker run --rm -it \
    --name "$CONTAINER_NAME" \
    --gpus '"device=0,1,2,3,4,5,6,7"' \
    --ipc=host \
    --network=host \
    -v "$MODEL_PATH:/mnt/model/DeepSeek-V4.1-Flash:ro" \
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

在 **Prefill 容器内**执行，按所选 Connector 版本创建 UCM 配置文件（Decode 节点不加载 UCM）：

=== "Connector v1"

    ```bash
    cat > /workspace/ucm_config_prefill.yaml <<'EOF'
    ucm_connectors:
      - ucm_connector_name: "UcmPipelineStore"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          storage_backends: "/data/ucm/cache"
          posix_capacity_gb: 1024
          posix_io_engine: "psync"
          posix_data_trans_concurrency: 32
          cache_rank_capacity_gb: 2
    enable_metrics: true
    use_layerwise: false
    EOF
    ```

=== "Connector v2"

    ```bash
    cat > /workspace/ucm_config_prefill_v2.yaml <<'EOF'
    ucm_connectors:
      - ucm_connector_name: "UCMConnectorV2"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          cache_buffer_capacity_gb: 80
          storage_backends: "/data/ucm/cache"
          posix_capacity_gb: 1024
          posix_io_engine: "psync"
    EOF
    ```

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
- `posix_capacity_gb: 1024` 设置 UCM 可使用的文件系统容量（GiB），可按缓存盘可用空间调整。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎。Connector v1 通过 `posix_data_trans_concurrency: 32` 限制并发 Posix 传输任务数，通过 `cache_rank_capacity_gb: 2` 限制每张卡的主机缓存容量（GiB），并配置 `enable_metrics: true`、`use_layerwise: false`；Connector v2 通过 `cache_buffer_capacity_gb` 配置单个 DP 域的主机内存缓存容量（GiB），本页 Prefill DP2 场景按单机 160 GiB 总预算拆分，设为 `80`。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

<div class="ucm-variant" data-device="a3" markdown>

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
          cache_buffer_capacity_gb: 40
          storage_backends: "/data/ucm/cache"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
    EOF
    ```

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎。Connector v1 通过 `posix_data_trans_concurrency: 32` 限制并发传输任务数；Connector v2 通过 `cache_buffer_capacity_gb` 配置单个 DP 域的主机内存缓存容量（GiB），本页 DP4 场景按单机 160 GiB 总预算拆分，设为 `40`。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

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
          cache_buffer_capacity_gb: 20
          storage_backends: "/data/ucm/cache"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
    EOF
    ```

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎。Connector v1 通过 `posix_data_trans_concurrency: 32` 限制并发传输任务数；Connector v2 通过 `cache_buffer_capacity_gb` 配置单个 DP 域的主机内存缓存容量（GiB），本页 DP8 场景按单机 160 GiB 总预算拆分，设为 `20`。
- Connector v1 下，若使用 PCP8 拉起服务，请在 `ucm_connector_config` 中添加 `cache_rank_capacity_gb: 20`，避免 A5 默认值（`40 GiB/卡`）在 PCP8 下触发主机内存注册失败。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.32.0rc1,0.34.0rc1" markdown>

在容器内执行，按所选 Connector 版本创建 UCM 配置文件：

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
          cache_buffer_capacity_gb: 20
          storage_backends: "/data/ucm/cache"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
    EOF
    ```

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB）；预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎。Connector v1 通过 `posix_data_trans_concurrency: 32` 限制并发 Posix 传输任务数；Connector v2 通过 `cache_buffer_capacity_gb` 配置单个 DP 域的主机内存缓存容量（GiB），本页 DP8 场景按单机 160 GiB 总预算拆分，设为 `20`。
- Connector v1 下，若使用 PCP8 拉起服务，请在 `ucm_connector_config` 中添加 `cache_rank_capacity_gb: 20`，避免 A5 默认值（`40 GiB/卡`）在 PCP8 下触发主机内存注册失败。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

在容器内按所选 Connector 版本创建配置文件，按缓存盘可用空间调整 `posix_capacity_gb`。

=== "Connector v1"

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

=== "Connector v2"

    ```bash
    cat > /workspace/ucm_config_v2.yaml <<'EOF'
    ucm_connectors:
      - ucm_connector_name: "UCMConnectorV2"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          cache_buffer_capacity_gb: 20
          storage_backends: "/data/ucm/cache"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
    EOF
    ```

- Connector v1 下，若使用 PCP8 拉起服务，请在 `ucm_connector_config` 中添加 `cache_rank_capacity_gb: 20`，避免 A5 默认值（`40 GiB/卡`）在 PCP8 下触发主机内存注册失败。
- Connector v2 通过 `cache_buffer_capacity_gb` 配置单个 DP 域的主机内存缓存容量（GiB），本页 DP8 场景按单机 160 GiB 总预算拆分，设为 `20`。

</div>

<div class="ucm-variant" data-device="h100" markdown>

在**容器内**执行，按所选 Connector 版本创建 UCM 配置文件：

=== "Connector v1"

    ```bash
    mkdir -p /data/ucm/DeepSeek-V4.1-Flash/cache /data/ucm/DeepSeek-V4.1-Flash/log

    cat > /workspace/ucm_config_example.yaml <<'EOF'
    ucm_connectors:
      - ucm_connector_name: "UcmPipelineStore"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          storage_backends: "/data/ucm/DeepSeek-V4.1-Flash/cache"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
          posix_data_trans_concurrency: 128
    EOF
    ```

=== "Connector v2"

    ```bash
    mkdir -p /data/ucm/DeepSeek-V4.1-Flash/cache /data/ucm/DeepSeek-V4.1-Flash/log

    cat > /workspace/ucm_config_v2.yaml <<'EOF'
    ucm_connectors:
      - ucm_connector_name: "UCMConnectorV2"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          cache_buffer_capacity_gb: 128
          storage_backends: "/data/ucm/DeepSeek-V4.1-Flash/cache"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
    EOF
    ```

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/DeepSeek-V4.1-Flash/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎。Connector v1 通过 `posix_data_trans_concurrency: 128` 限制并发传输任务数；Connector v2 通过 `cache_buffer_capacity_gb: 128` 配置主机内存缓存容量（GiB）。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

## 4. 启动推理服务

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1" markdown>

### 4.1 单机部署（W4A8，TP8）

在**容器内**执行：

=== "Connector v1"

    ```bash
    export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-w4a8
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    nic_name="<NIC_NAME>"
    local_ip="<LOCAL_IP>"

    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_INTRA_ROCE_ENABLE=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --data-parallel-size 1 \
        --tensor-parallel-size 8 \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 32 \
        --async-scheduling \
        --block-size 128 \
        --enable-prefix-caching \
        --trust-remote-code \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.9 \
        --quantization ascend \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},
            "enable_cpu_binding":true,
            "enable_flashcomm1":true,
            "enable_shared_expert_dp":true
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

=== "Connector v2"

    ```bash
    export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-w4a8
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export HCCL_OP_EXPANSION_MODE=AIV
    export TASK_QUEUE_ENABLE=1
    export OMP_NUM_THREADS=10
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export VLLM_RPC_TIMEOUT=3600000
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --data-parallel-size 1 \
        --tensor-parallel-size 8 \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 131072 \
        --max-num-batched-tokens 8192 \
        --max-num-seqs 128 \
        --async-scheduling \
        --block-size 128 \
        --enable-prefix-caching \
        --trust-remote-code \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --model-loader-extra-config '{"enable_multithread_load":true,"num_threads":128}' \
        --gpu-memory-utilization 0.9 \
        --quantization ascend \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
        --additional-config '{
            "ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false},
            "enable_cpu_binding":true,
            "enable_flashcomm1":true,
            "enable_shared_expert_dp":true
        }' \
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

### 4.2 单机混部（W4A8，TP2/PCP4）

在**容器内**执行：

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-w4a8
export NIC_NAME="<NIC_NAME>"
export LOCAL_IP="<A2_NODE_IP>"
export VLLM_HOST_IP="$LOCAL_IP"
export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export HCCL_BUFFSIZE=1024
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_INTRA_ROCE_ENABLE=1
export HCCL_OP_EXPANSION_MODE=AIV
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 2 \
    --prefill-context-parallel-size 4 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name dsv41 \
    --max-model-len 262144 \
    --max-num-batched-tokens 4096 \
    --max-num-seqs 16 \
    --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
    --trust-remote-code \
    --block-size 128 \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --safetensors-load-strategy lazy \
    --gpu-memory-utilization 0.92 \
    --quantization ascend \
    --swa-bounded-replay \
    --enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config '{
        "enable_cpu_binding":true,
        "enable_fused_mc2":1,
        "enable_flashcomm1":false,
        "enable_shared_expert_dp":true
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

### 4.3 两机混部（W8A8，DP2/TP8）

**Node 0** - 在容器内执行：

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-w8a8
export NODE0_IP="<NODE0_IP>"
export NODE1_IP="<NODE1_IP>"
export NIC_NAME="<NIC_NAME>"
export VLLM_DP_MASTER_PORT=13399
export VLLM_HOST_IP="$NODE0_IP"
export HCCL_IF_IP="$NODE0_IP"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_CONNECT_TIMEOUT=1200
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --data-parallel-address "$NODE0_IP" \
    --data-parallel-rpc-port 13399 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --host 0.0.0.0 \
    --port 7000 \
    --served-model-name ds \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --block-size 256 \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --gpu-memory-utilization 0.9 \
    --max-model-len 65536 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 4 \
    --enforce-eager \
    --no-enable-prefix-caching \
    --trust-remote-code \
    --safetensors-load-strategy lazy \
    --quantization ascend \
    --engram-config '{"cpu_offload":true,"embedding_across_dp":false,"dp_shared_memory":false}' \
    --additional-config '{"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":false,"enable_static_kernel":false}}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

**Node 1** - 在容器内执行：

```bash
export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-w8a8
export NODE0_IP="<NODE0_IP>"
export NODE1_IP="<NODE1_IP>"
export NIC_NAME="<NIC_NAME>"
export VLLM_DP_MASTER_PORT=13399
export VLLM_HOST_IP="$NODE1_IP"
export HCCL_IF_IP="$NODE1_IP"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export VLLM_USE_V2_MODEL_RUNNER=0
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export HCCL_CONNECT_TIMEOUT=1200
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --headless \
    --data-parallel-start-rank 1 \
    --data-parallel-address "$NODE0_IP" \
    --data-parallel-rpc-port 13399 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --host 0.0.0.0 \
    --port 7000 \
    --served-model-name ds \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --block-size 256 \
    --tokenizer-mode deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --gpu-memory-utilization 0.9 \
    --max-model-len 65536 \
    --max-num-batched-tokens 8192 \
    --max-num-seqs 4 \
    --enforce-eager \
    --no-enable-prefix-caching \
    --trust-remote-code \
    --safetensors-load-strategy lazy \
    --quantization ascend \
    --engram-config '{"cpu_offload":true,"embedding_across_dp":false,"dp_shared_memory":false}' \
    --additional-config '{"enable_cpu_binding":true,"ascend_compilation_config":{"enable_npugraph_ex":false,"enable_static_kernel":false}}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

采用两台 Atlas 800 A2 节点的 1P1D PD 分离部署：Prefill 节点运行 W4A8（DP2/TP1/PCP4/EP8）并通过 `MultiConnector` 挂载 UCM，Decode 节点运行 W4A8（DP8/TP1/EP8）。

### 4.1 Prefill 节点（W4A8，DP2/PCP4 + UCM）

在 **Prefill 容器内**，将以下按 rank 拉起的模板脚本保存为 `run_dp_template.sh`（由 `launch_online_dp.py` 按每个 DP rank 传参调用）：

=== "Connector v1"

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail
    unset https_proxy
    unset http_proxy
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"

    NIC_NAME="<NIC_NAME>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    MODEL_PATH="/data/weights/DeepSeek-V4.1-Flash-1214-w4a8"

    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH="/data/ucm/log"
    export UC_LOGGER_LEVEL=info

    export no_proxy="127.0.0.1,localhost,<PREFILL_NODE_IP>,<DECODE_NODE_IP>"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size ${9:-1} \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 16 \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
        --trust-remote-code \
        --block-size 128 \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.97 \
        --kv-cache-memory-bytes 4900000000 \
        --quantization ascend \
        --enforce-eager \
        --swa-bounded-replay \
        --enable-prefix-caching \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "enable_cpu_binding":true,
            "enable_flashcomm1":false,
            "enable_shared_expert_dp":true
        }' \
        --kv-transfer-config '{
            "kv_connector":"MultiConnector",
            "kv_role":"kv_producer",
            "kv_connector_extra_config":{
                "connectors":[
                    {
                        "kv_connector":"MooncakeConnectorV2",
                        "kv_role":"kv_producer",
                        "kv_port":"30000",
                        "kv_connector_extra_config":{
                            "pull_transfer_mode":"batch"
                        }
                    },
                    {
                        "kv_connector":"UCMConnector",
                        "kv_role":"kv_both",
                        "kv_connector_module_path":"ucm.integration.vllm.ucm_connector",
                        "kv_connector_extra_config":{
                            "UCM_CONFIG_FILE":"/workspace/ucm_config_prefill.yaml"
                        }
                    }
                ]
            }
        }'
    ```

=== "Connector v2"

    ```bash
    #!/usr/bin/env bash
    set -euo pipefail
    unset https_proxy
    unset http_proxy
    export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"

    NIC_NAME="<NIC_NAME>"
    LOCAL_IP="<PREFILL_NODE_IP>"
    MODEL_PATH="/data/weights/DeepSeek-V4.1-Flash-1214-w4a8"

    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH="/data/ucm/log"
    export UC_LOGGER_LEVEL=info

    export no_proxy="127.0.0.1,localhost,<PREFILL_NODE_IP>,<DECODE_NODE_IP>"
    export HCCL_IF_IP="$LOCAL_IP"
    export GLOO_SOCKET_IFNAME="$NIC_NAME"
    export TP_SOCKET_IFNAME="$NIC_NAME"
    export HCCL_SOCKET_IFNAME="$NIC_NAME"
    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_INTRA_ROCE_ENABLE=1
    export HCCL_OP_EXPANSION_MODE="AIV"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_RT_VISIBLE_DEVICES=$1

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port $2 \
        --data-parallel-size $3 \
        --data-parallel-rank $4 \
        --data-parallel-address $5 \
        --data-parallel-rpc-port $6 \
        --tensor-parallel-size $7 \
        --prefill-context-parallel-size $8 \
        --pipeline-parallel-size ${9:-1} \
        --enable-expert-parallel \
        --seed 1024 \
        --served-model-name dsv41 \
        --max-model-len 1048576 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 16 \
        --speculative-config '{"num_speculative_tokens":5,"method":"dspark"}' \
        --trust-remote-code \
        --block-size 128 \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --gpu-memory-utilization 0.97 \
        --kv-cache-memory-bytes 4900000000 \
        --quantization ascend \
        --enforce-eager \
        --swa-bounded-replay \
        --enable-prefix-caching \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "enable_cpu_binding":true,
            "enable_flashcomm1":false,
            "enable_shared_expert_dp":true
        }' \
        --kv-transfer-config '{
            "kv_connector":"MultiConnector",
            "kv_role":"kv_producer",
            "kv_load_failure_policy":"fail",
            "kv_connector_extra_config":{
                "connectors":[
                    {
                        "kv_connector":"MooncakeConnectorV2",
                        "kv_role":"kv_producer",
                        "kv_port":"30000",
                        "kv_connector_extra_config":{
                            "pull_transfer_mode":"batch"
                        }
                    },
                    {
                        "kv_connector":"UCMConnector",
                        "kv_role":"kv_both",
                        "kv_connector_module_path":"ucm.integration.vllm.v2.ucm_connector",
                        "kv_load_failure_policy":"fail",
                        "kv_connector_extra_config":{
                            "UCM_CONFIG_FILE":"/workspace/ucm_config_prefill_v2.yaml"
                        }
                    }
                ]
            }
        }'
    ```

在包含 `run_dp_template.sh` 与 `launch_online_dp.py` 的目录下拉起两个 Prefill DP rank（API 端口 `7100`–`7101`）：

```bash
PREFILL_NODE_IP="<PREFILL_NODE_IP>"

python launch_online_dp.py \
    --dp-size 2 \
    --tp-size 1 \
    --pcp-size 4 \
    --dp-size-local 2 \
    --dp-rank-start 0 \
    --dp-address "$PREFILL_NODE_IP" \
    --dp-rpc-port 12321 \
    --vllm-start-port 7100
```

### 4.2 Decode 节点（W4A8，DP8）

在 **Decode 容器内**，将以下模板脚本保存为 `run_dp_template.sh`：

```bash
#!/usr/bin/env bash
set -euo pipefail
unset https_proxy
unset http_proxy
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/usr/local/lib/"

NIC_NAME="<NIC_NAME>"
LOCAL_IP="<DECODE_NODE_IP>"
MODEL_PATH="/data/weights/DeepSeek-V4.1-Flash-1214-w4a8"

export no_proxy="127.0.0.1,localhost,<PREFILL_NODE_IP>,<DECODE_NODE_IP>"
export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=36000
export HCCL_BUFFSIZE=1800
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_INTRA_ROCE_ENABLE=1
export HCCL_OP_EXPANSION_MODE="AIV"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_RT_VISIBLE_DEVICES=$1

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port $2 \
    --data-parallel-size $3 \
    --data-parallel-rank $4 \
    --data-parallel-address $5 \
    --data-parallel-rpc-port $6 \
    --tensor-parallel-size $7 \
    --prefill-context-parallel-size $8 \
    --pipeline-parallel-size ${9:-1} \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name dsv41 \
    --max-model-len 1048576 \
    --max-num-batched-tokens 512 \
    --max-num-seqs 72 \
    --async-scheduling \
    --block-size 128 \
    --no-enable-prefix-caching \
    --no-swa-bounded-replay \
    --trust-remote-code \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --safetensors-load-strategy lazy \
    --gpu-memory-utilization 0.97 \
    --kv-cache-memory-bytes 4600000000 \
    --quantization ascend \
    --speculative-config '{"num_speculative_tokens":5,"method":"dspark","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
    --kv-transfer-config '{
        "kv_connector":"MooncakeConnectorV2",
        "kv_role":"kv_consumer",
        "kv_port":"30100",
        "kv_connector_extra_config":{
            "pull_transfer_mode":"batch"
        }
    }' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
    --additional-config '{
        "ascend_compilation_config":{
            "enable_npugraph_ex":true,
            "enable_static_kernel":false
        },
        "enable_cpu_binding":true,
        "enable_flashcomm1":false,
        "multistream_overlap_shared_expert":true,
        "recompute_scheduler_enable":true
    }'
```

拉起全部 8 个 Decode DP rank（API 端口 `7100`–`7107`）：

```bash
DECODE_NODE_IP="<DECODE_NODE_IP>"

python launch_online_dp.py \
    --dp-size 8 \
    --tp-size 1 \
    --pcp-size 1 \
    --dp-size-local 8 \
    --dp-rank-start 0 \
    --dp-address "$DECODE_NODE_IP" \
    --dp-rpc-port 12321 \
    --vllm-start-port 7100
```

### 4.3 启动代理

待所有 Prefill 与 Decode 节点就绪后，启动负载均衡代理（例如在 Prefill 容器内执行）：

```bash
PREFILL_NODE_IP="<PREFILL_NODE_IP>"
DECODE_NODE_IP="<DECODE_NODE_IP>"

cd "/vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1"

python3 load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 2999 \
    --prefiller-hosts "$PREFILL_NODE_IP" "$PREFILL_NODE_IP" \
    --prefiller-ports 7100 7101 \
    --decoder-hosts "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" "$DECODE_NODE_IP" \
    --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
```

| 字段 | 作用 |
| --- | --- |
| `kv_connector: MultiConnector` | 仅 Prefill 侧使用，串联 `MooncakeConnectorV2` 与 `UCMConnector`。 |
| 子连接器 `MooncakeConnectorV2`（`kv_producer`，`kv_port: 30000`） | 以 `batch` pull 模式将 KV Cache 从 Prefill 传输至 Decode。 |
| 子连接器 `UCMConnector`（`kv_both` + `UCM_CONFIG_FILE`） | Prefill 侧外部 KV 缓存：Connector v1 使用 `ucm.integration.vllm.ucm_connector` 与 `/workspace/ucm_config_prefill.yaml`，Connector v2 使用 `ucm.integration.vllm.v2.ucm_connector` 与 `/workspace/ucm_config_prefill_v2.yaml`。 |
| Decode 侧 `MooncakeConnectorV2`（`kv_consumer`，`kv_port: 30100`） | 仅接收来自 Prefill 的 KV 传输，不加载 UCM。 |

</div>

<div class="ucm-variant" data-device="a3" markdown>

服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)。

在**容器内**执行：

=== "Connector v1"

    ```bash
    export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-w4a8
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export HCCL_OP_EXPANSION_MODE="AIV"

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --max-model-len 150000 \
        --max-num-batched-tokens 8192 \
        --served-model-name dsv41 \
        --gpu-memory-utilization 0.9 \
        --max-num-seqs 32 \
        --data-parallel-size 4 \
        --tensor-parallel-size 4 \
        --enable-expert-parallel \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --quantization ascend \
        --block-size 128 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
        --async-scheduling \
        --no-swa-bounded-replay \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "ascend_compilation_config":{
                "enable_npugraph_ex":true,
                "enable_static_kernel":false
            },
            "enable_cpu_binding":true,
            "enable_fused_mc2":1,
            "enable_flashcomm1":false,
            "enable_shared_expert_dp":true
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

=== "Connector v2"

    ```bash
    export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-w4a8
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_ENGINE_READY_TIMEOUT_S=36000
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export HCCL_BUFFSIZE=1024
    export HCCL_OP_EXPANSION_MODE="AIV"

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --max-model-len 150000 \
        --max-num-batched-tokens 8192 \
        --served-model-name dsv41 \
        --gpu-memory-utilization 0.9 \
        --max-num-seqs 32 \
        --data-parallel-size 4 \
        --tensor-parallel-size 4 \
        --enable-expert-parallel \
        --tokenizer-mode deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --safetensors-load-strategy lazy \
        --quantization ascend \
        --block-size 128 \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
        --async-scheduling \
        --no-swa-bounded-replay \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --additional-config '{
            "ascend_compilation_config":{
                "enable_npugraph_ex":true,
                "enable_static_kernel":false
            },
            "enable_cpu_binding":true,
            "enable_fused_mc2":1,
            "enable_flashcomm1":false,
            "enable_shared_expert_dp":true
        }' \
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

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)。

采用 1P1D PD 分离部署，两个 950DT 节点：Prefill 与 Decode 均为 DP8/TP1/EP8（每节点 8 个引擎进程，API 端口 7100-7107）。

**节点 P（Prefill）** - 在 Prefill 节点的容器内执行：

=== "Connector v1"

    ```bash
    set -e
    nic_name="<NIC_NAME>"
    local_ip="<PREFILL_NODE_IP>"
    model_path=/data/weights/DeepSeek-V4.1-Flash-1017

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$local_ip"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    for local_rank in 0 1 2 3 4 5 6 7; do
      export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
      vllm serve "$model_path" \
          --host 0.0.0.0 \
          --port "$((7100 + local_rank))" \
          --served-model-name dsv41 \
          --data-parallel-size 8 \
          --data-parallel-rank "$local_rank" \
          --data-parallel-address "$local_ip" \
          --data-parallel-rpc-port 12321 \
          --tensor-parallel-size 1 \
          --enable-expert-parallel \
          --enable-eplb \
          --eplb-config '{"window_size":100,"step_interval":200,"policy":"stair","num_redundant_experts":16,"communicator":"torch_gloo"}' \
          --max-model-len 1048576 \
          --max-num-batched-tokens 8192 \
          --max-num-seqs 16 \
          --gpu-memory-utilization 0.90 \
          --block-size 128 \
          --quantization deepseek_v4_fp8 \
          --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
          --tokenizer-mode deepseek_v41 \
          --tool-call-parser deepseek_v41 \
          --reasoning-parser deepseek_v41 \
          --enable-auto-tool-choice \
          --trust-remote-code \
          --renderer-num-workers 4 \
          --enable-prefix-caching \
          --swa-bounded-replay \
          --enforce-eager \
          --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
          --additional-config '{"multistream_engram_overlap":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":3}' \
          --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                  "connectors": [
                      {
                          "kv_connector": "MooncakeConnectorV2",
                          "kv_role": "kv_producer",
                          "kv_port": 26010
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
          }' &
      sleep 3
    done
    wait
    ```

=== "Connector v2"

    ```bash
    set -e
    nic_name="<NIC_NAME>"
    local_ip="<PREFILL_NODE_IP>"
    model_path=/data/weights/DeepSeek-V4.1-Flash-1017

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$local_ip"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    for local_rank in 0 1 2 3 4 5 6 7; do
      export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
      vllm serve "$model_path" \
          --host 0.0.0.0 \
          --port "$((7100 + local_rank))" \
          --served-model-name dsv41 \
          --data-parallel-size 8 \
          --data-parallel-rank "$local_rank" \
          --data-parallel-address "$local_ip" \
          --data-parallel-rpc-port 12321 \
          --tensor-parallel-size 1 \
          --enable-expert-parallel \
          --enable-eplb \
          --eplb-config '{"window_size":100,"step_interval":200,"policy":"stair","num_redundant_experts":16,"communicator":"torch_gloo"}' \
          --max-model-len 1048576 \
          --max-num-batched-tokens 8192 \
          --max-num-seqs 16 \
          --gpu-memory-utilization 0.90 \
          --block-size 128 \
          --quantization deepseek_v4_fp8 \
          --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
          --tokenizer-mode deepseek_v41 \
          --tool-call-parser deepseek_v41 \
          --reasoning-parser deepseek_v41 \
          --enable-auto-tool-choice \
          --trust-remote-code \
          --renderer-num-workers 4 \
          --enable-prefix-caching \
          --swa-bounded-replay \
          --enforce-eager \
          --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
          --additional-config '{"multistream_engram_overlap":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":3}' \
          --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_load_failure_policy": "fail",
              "kv_connector_extra_config": {
                  "connectors": [
                      {
                          "kv_connector": "MooncakeConnectorV2",
                          "kv_role": "kv_producer",
                          "kv_port": 26010
                      },
                      {
                          "kv_connector": "UCMConnector",
                          "kv_role": "kv_both",
                          "kv_connector_module_path": "ucm.integration.vllm.v2.ucm_connector",
                          "kv_load_failure_policy": "fail",
                          "kv_connector_extra_config": {
                              "UCM_CONFIG_FILE": "/workspace/ucm_config_v2.yaml"
                          }
                      }
                  ]
              }
          }' &
      sleep 3
    done
    wait
    ```

**节点 D（Decode）** - 在 Decode 节点的容器内执行：

```bash
set -e
nic_name="<NIC_NAME>"
local_ip="<DECODE_NODE_IP>"
model_path=/data/weights/DeepSeek-V4.1-Flash-1017

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

for local_rank in 0 1 2 3 4 5 6 7; do
  export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
  vllm serve "$model_path" \
      --host 0.0.0.0 \
      --port "$((7100 + local_rank))" \
      --served-model-name dsv41 \
      --data-parallel-size 8 \
      --data-parallel-rank "$local_rank" \
      --data-parallel-address "$local_ip" \
      --data-parallel-rpc-port 12321 \
      --tensor-parallel-size 1 \
      --enable-expert-parallel \
      --max-model-len 1048576 \
      --max-num-batched-tokens 1024 \
      --max-num-seqs 86 \
      --gpu-memory-utilization 0.92 \
      --block-size 128 \
      --quantization deepseek_v4_fp8 \
      --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
      --tokenizer-mode deepseek_v41 \
      --tool-call-parser deepseek_v41 \
      --reasoning-parser deepseek_v41 \
      --enable-auto-tool-choice \
      --trust-remote-code \
      --renderer-num-workers 4 \
      --enable-prefix-caching \
      --no-swa-bounded-replay \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":86}' \
      --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
      --additional-config '{"multistream_overlap_shared_expert":false,"enable_fused_mc2":3,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true}}' \
      --kv-transfer-config '{
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_consumer",
          "kv_port": 27010
      }' &
  sleep 3
done
wait
```

**PD 代理** - 待所有端点就绪后，启动负载均衡代理：

```bash
P_IP="<PREFILL_NODE_IP>"
D_IP="<DECODE_NODE_IP>"

python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 \
    --port 1999 \
    --workers 4 \
    --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
    --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 \
    --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
    --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联。请求统一走 `<PROXY_IP>:1999` 的代理。

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | Connector v1 使用 `ucm.integration.vllm.ucm_connector`，Connector v2 使用 `ucm.integration.vllm.v2.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`（v1）或 `/workspace/ucm_config_v2.yaml`（v2）。 |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.32.0rc1" markdown>

这是两个 950DT 节点上的 1P1D PD 分离部署。每个节点运行 DP8/TP1/EP8，共八个引擎进程（API 端口 7100-7107）。Prefill 节点通过 `MultiConnector` 组合 `MooncakeConnectorV2` 和 `UCMConnector`；Decode 节点只运行 Mooncake consumer，不读取 UCM 存储。两端都设置 `VLLM_USE_FASTOKENS=1`，并要求 `fastokens>=0.3.6`。

**Node P（Prefill）** - 在 Prefill 节点的容器内执行：

=== "Connector v1"

    ```bash
    set -e
    nic_name="<NIC_NAME>"
    local_ip="<PREFILL_NODE_IP>"
    model_path=/data/weights/DeepSeek-V4.1-Flash-1017

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$local_ip"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    for local_rank in 0 1 2 3 4 5 6 7; do
      export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
      vllm serve "$model_path" \
          --host 0.0.0.0 \
          --port "$((7100 + local_rank))" \
          --served-model-name dsv41 \
          --data-parallel-size 8 \
          --data-parallel-size-local 1 \
          --data-parallel-rank "$local_rank" \
          --data-parallel-address "$local_ip" \
          --data-parallel-rpc-port 12321 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --enable-expert-parallel \
          --enable-eplb \
          --eplb-config '{"window_size":100,"step_interval":200,"policy":"stair","num_redundant_experts":16,"communicator":"torch_gloo"}' \
          --max-model-len 1048576 \
          --max-num-batched-tokens 8192 \
          --max-num-seqs 16 \
          --gpu-memory-utilization 0.90 \
          --block-size 128 \
          --quantization deepseek_v4_fp8 \
          --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
          --tokenizer-mode deepseek_v41 \
          --tool-call-parser deepseek_v41 \
          --reasoning-parser deepseek_v41 \
          --enable-auto-tool-choice \
          --trust-remote-code \
          --renderer-num-workers 4 \
          --enable-prefix-caching \
          --swa-bounded-replay \
          --enforce-eager \
          --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
          --additional-config '{"multistream_engram_overlap":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":3}' \
          --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                  "connectors": [
                      {
                          "kv_connector": "MooncakeConnectorV2",
                          "kv_role": "kv_producer",
                          "kv_port": 26010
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
          }' &
      sleep 3
    done
    wait
    ```

=== "Connector v2"

    ```bash
    set -e
    nic_name="<NIC_NAME>"
    local_ip="<PREFILL_NODE_IP>"
    model_path=/data/weights/DeepSeek-V4.1-Flash-1017

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$local_ip"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    for local_rank in 0 1 2 3 4 5 6 7; do
      export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
      vllm serve "$model_path" \
          --host 0.0.0.0 \
          --port "$((7100 + local_rank))" \
          --served-model-name dsv41 \
          --data-parallel-size 8 \
          --data-parallel-size-local 1 \
          --data-parallel-rank "$local_rank" \
          --data-parallel-address "$local_ip" \
          --data-parallel-rpc-port 12321 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --enable-expert-parallel \
          --enable-eplb \
          --eplb-config '{"window_size":100,"step_interval":200,"policy":"stair","num_redundant_experts":16,"communicator":"torch_gloo"}' \
          --max-model-len 1048576 \
          --max-num-batched-tokens 8192 \
          --max-num-seqs 16 \
          --gpu-memory-utilization 0.90 \
          --block-size 128 \
          --quantization deepseek_v4_fp8 \
          --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
          --tokenizer-mode deepseek_v41 \
          --tool-call-parser deepseek_v41 \
          --reasoning-parser deepseek_v41 \
          --enable-auto-tool-choice \
          --trust-remote-code \
          --renderer-num-workers 4 \
          --enable-prefix-caching \
          --swa-bounded-replay \
          --enforce-eager \
          --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
          --additional-config '{"multistream_engram_overlap":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":3}' \
          --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_load_failure_policy": "fail",
              "kv_connector_extra_config": {
                  "connectors": [
                      {
                          "kv_connector": "MooncakeConnectorV2",
                          "kv_role": "kv_producer",
                          "kv_port": 26010
                      },
                      {
                          "kv_connector": "UCMConnector",
                          "kv_role": "kv_both",
                          "kv_connector_module_path": "ucm.integration.vllm.v2.ucm_connector",
                          "kv_load_failure_policy": "fail",
                          "kv_connector_extra_config": {
                              "UCM_CONFIG_FILE": "/workspace/ucm_config_v2.yaml"
                          }
                      }
                  ]
              }
          }' &
      sleep 3
    done
    wait
    ```

**Node D（Decode）** - 在 Decode 节点的容器内执行：

```bash
set -e
nic_name="<NIC_NAME>"
local_ip="<DECODE_NODE_IP>"
model_path=/data/weights/DeepSeek-V4.1-Flash-1017

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

for local_rank in 0 1 2 3 4 5 6 7; do
  export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
  vllm serve "$model_path" \
      --host 0.0.0.0 \
      --port "$((7100 + local_rank))" \
      --served-model-name dsv41 \
      --data-parallel-size 8 \
      --data-parallel-size-local 1 \
      --data-parallel-rank "$local_rank" \
      --data-parallel-address "$local_ip" \
      --data-parallel-rpc-port 12321 \
      --tensor-parallel-size 1 \
      --prefill-context-parallel-size 1 \
      --pipeline-parallel-size 1 \
      --enable-expert-parallel \
      --max-model-len 1048576 \
      --max-num-batched-tokens 1024 \
      --max-num-seqs 86 \
      --gpu-memory-utilization 0.92 \
      --block-size 128 \
      --quantization deepseek_v4_fp8 \
      --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
      --tokenizer-mode deepseek_v41 \
      --tool-call-parser deepseek_v41 \
      --reasoning-parser deepseek_v41 \
      --enable-auto-tool-choice \
      --trust-remote-code \
      --renderer-num-workers 4 \
      --enable-prefix-caching \
      --no-swa-bounded-replay \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":86}' \
      --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
      --additional-config '{"multistream_overlap_shared_expert":false,"enable_fused_mc2":3,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true}}' \
      --kv-transfer-config '{
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_consumer",
          "kv_port": 27010
      }' &
  sleep 3
done
wait
```

**PD proxy** - 等所有端点健康后启动 proxy：

```bash
P_IP="<PREFILL_NODE_IP>"
D_IP="<DECODE_NODE_IP>"

python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 \
    --port 1999 \
    --workers 4 \
    --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
    --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 \
    --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
    --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
```

Prefill 的 `--kv-transfer-config` 通过 `MultiConnector` 串联 `UCMConnector` 和 `MooncakeConnectorV2`。请求通过 `<PROXY_IP>:1999` 访问。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

### 4.1 单机部署

在单个 950DT 节点（8 卡）的容器内执行：

=== "Connector v1"

    ```bash
    export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017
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
    export HCCL_BUFFSIZE=1600
    export VLLM_USE_FASTOKENS=1

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --served-model-name dsv41 \
        --data-parallel-size 8 \
        --tensor-parallel-size 1 \
        --data-parallel-size-local 8 \
        --data-parallel-start-rank 0 \
        --data-parallel-address 127.0.0.1 \
        --data-parallel-rpc-port 12321 \
        --enable-expert-parallel \
        --max-model-len 131072 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 64 \
        --gpu-memory-utilization 0.90 \
        --block-size 128 \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --enforce-eager \
        --no-enable-prefix-caching \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
        --additional-config '{"enable_cpu_binding":true,"multistream_engram_overlap":false,"multistream_overlap_shared_expert":true,"multistream_dsv4_dsa_overlap":true}' \
        --data-parallel-multi-port-external-lb \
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
    export MODEL_PATH=/data/weights/DeepSeek-V4.1-Flash-1017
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
    export HCCL_BUFFSIZE=1600
    export VLLM_USE_FASTOKENS=1

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --served-model-name dsv41 \
        --data-parallel-size 8 \
        --tensor-parallel-size 1 \
        --data-parallel-size-local 8 \
        --data-parallel-start-rank 0 \
        --data-parallel-address 127.0.0.1 \
        --data-parallel-rpc-port 12321 \
        --enable-expert-parallel \
        --max-model-len 131072 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 64 \
        --gpu-memory-utilization 0.90 \
        --block-size 128 \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --enforce-eager \
        --no-enable-prefix-caching \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
        --additional-config '{"enable_cpu_binding":true,"multistream_engram_overlap":false,"multistream_overlap_shared_expert":true,"multistream_dsv4_dsa_overlap":true}' \
        --data-parallel-multi-port-external-lb \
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

### 4.2 1P1D PD 分离部署

这是两个 950DT 节点上的 1P1D PD 分离部署。每个节点运行 DP8/TP1/EP8，共八个引擎进程（API 端口 7100-7107）。Prefill 节点通过 `MultiConnector` 组合 `MooncakeConnectorV2` 和 `UCMConnector`；Decode 节点只运行 Mooncake consumer，不读取 UCM 存储。两端都设置 `VLLM_USE_FASTOKENS=1`，并要求 `fastokens>=0.3.6`。

**Node P（Prefill）** - 在 Prefill 节点的容器内执行：

=== "Connector v1"

    ```bash
    set -e
    nic_name="<NIC_NAME>"
    local_ip="<PREFILL_NODE_IP>"
    model_path=/data/weights/DeepSeek-V4.1-Flash-1017

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$local_ip"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    for local_rank in 0 1 2 3 4 5 6 7; do
      export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
      vllm serve "$model_path" \
          --host 0.0.0.0 \
          --port "$((7100 + local_rank))" \
          --served-model-name dsv41 \
          --data-parallel-size 8 \
          --data-parallel-size-local 1 \
          --data-parallel-rank "$local_rank" \
          --data-parallel-address "$local_ip" \
          --data-parallel-rpc-port 12321 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --enable-expert-parallel \
          --enable-eplb \
          --eplb-config '{"window_size":100,"step_interval":200,"policy":"stair","num_redundant_experts":16,"communicator":"torch_gloo"}' \
          --max-model-len 1048576 \
          --max-num-batched-tokens 8192 \
          --max-num-seqs 16 \
          --gpu-memory-utilization 0.90 \
          --block-size 128 \
          --quantization deepseek_v4_fp8 \
          --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
          --tokenizer-mode deepseek_v41 \
          --tool-call-parser deepseek_v41 \
          --reasoning-parser deepseek_v41 \
          --enable-auto-tool-choice \
          --trust-remote-code \
          --renderer-num-workers 4 \
          --enable-prefix-caching \
          --swa-bounded-replay \
          --enforce-eager \
          --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
          --additional-config '{"multistream_engram_overlap":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":3}' \
          --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_connector_extra_config": {
                  "connectors": [
                      {
                          "kv_connector": "MooncakeConnectorV2",
                          "kv_role": "kv_producer",
                          "kv_port": 26010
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
          }' &
      sleep 3
    done
    wait
    ```

=== "Connector v2"

    ```bash
    set -e
    nic_name="<NIC_NAME>"
    local_ip="<PREFILL_NODE_IP>"
    model_path=/data/weights/DeepSeek-V4.1-Flash-1017

    export VLLM_USE_V2_MODEL_RUNNER=1
    export VLLM_USE_FASTOKENS=1
    export VLLM_HOST_IP="$local_ip"
    export HCCL_IF_IP="$local_ip"
    export GLOO_SOCKET_IFNAME="$nic_name"
    export TP_SOCKET_IFNAME="$nic_name"
    export HCCL_SOCKET_IFNAME="$nic_name"
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1024
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=3600
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    for local_rank in 0 1 2 3 4 5 6 7; do
      export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
      vllm serve "$model_path" \
          --host 0.0.0.0 \
          --port "$((7100 + local_rank))" \
          --served-model-name dsv41 \
          --data-parallel-size 8 \
          --data-parallel-size-local 1 \
          --data-parallel-rank "$local_rank" \
          --data-parallel-address "$local_ip" \
          --data-parallel-rpc-port 12321 \
          --tensor-parallel-size 1 \
          --prefill-context-parallel-size 1 \
          --pipeline-parallel-size 1 \
          --enable-expert-parallel \
          --enable-eplb \
          --eplb-config '{"window_size":100,"step_interval":200,"policy":"stair","num_redundant_experts":16,"communicator":"torch_gloo"}' \
          --max-model-len 1048576 \
          --max-num-batched-tokens 8192 \
          --max-num-seqs 16 \
          --gpu-memory-utilization 0.90 \
          --block-size 128 \
          --quantization deepseek_v4_fp8 \
          --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
          --tokenizer-mode deepseek_v41 \
          --tool-call-parser deepseek_v41 \
          --reasoning-parser deepseek_v41 \
          --enable-auto-tool-choice \
          --trust-remote-code \
          --renderer-num-workers 4 \
          --enable-prefix-caching \
          --swa-bounded-replay \
          --enforce-eager \
          --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":true}' \
          --additional-config '{"multistream_engram_overlap":false,"multistream_overlap_shared_expert":false,"enable_fused_mc2":3}' \
          --kv-transfer-config '{
              "kv_connector": "MultiConnector",
              "kv_role": "kv_producer",
              "kv_load_failure_policy": "fail",
              "kv_connector_extra_config": {
                  "connectors": [
                      {
                          "kv_connector": "MooncakeConnectorV2",
                          "kv_role": "kv_producer",
                          "kv_port": 26010
                      },
                      {
                          "kv_connector": "UCMConnector",
                          "kv_role": "kv_both",
                          "kv_connector_module_path": "ucm.integration.vllm.v2.ucm_connector",
                          "kv_load_failure_policy": "fail",
                          "kv_connector_extra_config": {
                              "UCM_CONFIG_FILE": "/workspace/ucm_config_v2.yaml"
                          }
                      }
                  ]
              }
          }' &
      sleep 3
    done
    wait
    ```

**Node D（Decode）** - 在 Decode 节点的容器内执行：

```bash
set -e
nic_name="<NIC_NAME>"
local_ip="<DECODE_NODE_IP>"
model_path=/data/weights/DeepSeek-V4.1-Flash-1017

export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_USE_FASTOKENS=1
export VLLM_HOST_IP="$local_ip"
export HCCL_IF_IP="$local_ip"
export GLOO_SOCKET_IFNAME="$nic_name"
export TP_SOCKET_IFNAME="$nic_name"
export HCCL_SOCKET_IFNAME="$nic_name"
export HCCL_OP_EXPANSION_MODE=CCU_SCHED
export HCCL_CONNECT_TIMEOUT=1200
export HCCL_EXEC_TIMEOUT=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

for local_rank in 0 1 2 3 4 5 6 7; do
  export ASCEND_RT_VISIBLE_DEVICES="$local_rank"
  vllm serve "$model_path" \
      --host 0.0.0.0 \
      --port "$((7100 + local_rank))" \
      --served-model-name dsv41 \
      --data-parallel-size 8 \
      --data-parallel-size-local 1 \
      --data-parallel-rank "$local_rank" \
      --data-parallel-address "$local_ip" \
      --data-parallel-rpc-port 12321 \
      --tensor-parallel-size 1 \
      --prefill-context-parallel-size 1 \
      --pipeline-parallel-size 1 \
      --enable-expert-parallel \
      --max-model-len 1048576 \
      --max-num-batched-tokens 1024 \
      --max-num-seqs 86 \
      --gpu-memory-utilization 0.92 \
      --block-size 128 \
      --quantization deepseek_v4_fp8 \
      --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
      --tokenizer-mode deepseek_v41 \
      --tool-call-parser deepseek_v41 \
      --reasoning-parser deepseek_v41 \
      --enable-auto-tool-choice \
      --trust-remote-code \
      --renderer-num-workers 4 \
      --enable-prefix-caching \
      --no-swa-bounded-replay \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":86}' \
      --speculative-config '{"method":"dspark","num_speculative_tokens":5}' \
      --additional-config '{"multistream_overlap_shared_expert":false,"enable_fused_mc2":3,"combine_quant_mode":4,"scheduler_config":{"recompute_scheduler_enable":true}}' \
      --kv-transfer-config '{
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_consumer",
          "kv_port": 27010
      }' &
  sleep 3
done
wait
```

**PD proxy** - 等所有端点健康后启动 proxy：

```bash
P_IP="<PREFILL_NODE_IP>"
D_IP="<DECODE_NODE_IP>"

python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 \
    --port 1999 \
    --workers 4 \
    --prefiller-hosts "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" "$P_IP" \
    --prefiller-ports 7100 7101 7102 7103 7104 7105 7106 7107 \
    --decoder-hosts "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" "$D_IP" \
    --decoder-ports 7100 7101 7102 7103 7104 7105 7106 7107
```

Prefill 的 `--kv-transfer-config` 通过 `MultiConnector` 串联 `UCMConnector` 和 `MooncakeConnectorV2`。请求通过 `<PROXY_IP>:1999` 访问。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

在同一容器内执行以下命令。

=== "Connector v1"

    ```bash
    MODEL_PATH=/share/models/DeepSeek-V4.1-Flash-1214
    LOG_FILE="/workspace/vllm_dsv41_$(date +%Y%m%d_%H%M%S).log"

    export ENABLE_UCM_PATCH=1
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1600
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=2040
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 8000 \
        --served-model-name dsv41 \
        --data-parallel-size 8 \
        --tensor-parallel-size 1 \
        --enable-expert-parallel \
        --max-model-len 1048576 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 64 \
        --gpu-memory-utilization 0.90 \
        --block-size 128 \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}' \
        --additional-config '{
            "enable_cpu_binding": true,
            "multistream_engram_overlap": true,
            "multistream_overlap_shared_expert": true,
            "multistream_dsv4_dsa_overlap": true,
            "combine_quant_mode": 4
        }' \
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

=== "Connector v2"

    ```bash
    MODEL_PATH=/share/models/DeepSeek-V4.1-Flash-1214
    LOG_FILE="/workspace/vllm_dsv41_$(date +%Y%m%d_%H%M%S).log"

    export ENABLE_UCM_PATCH=1
    export VLLM_SERVER_DEV_MODE=1
    export VLLM_USE_V2_MODEL_RUNNER=1
    export HCCL_OP_EXPANSION_MODE=CCU_SCHED
    export HCCL_BUFFSIZE=1600
    export HCCL_CONNECT_TIMEOUT=1200
    export HCCL_EXEC_TIMEOUT=2040
    export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
    export OMP_PROC_BIND=false
    export OMP_NUM_THREADS=10
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 8000 \
        --served-model-name dsv41 \
        --data-parallel-size 8 \
        --tensor-parallel-size 1 \
        --enable-expert-parallel \
        --max-model-len 1048576 \
        --max-num-batched-tokens 4096 \
        --max-num-seqs 64 \
        --gpu-memory-utilization 0.90 \
        --block-size 128 \
        --quantization deepseek_v4_fp8 \
        --engram-config '{"cpu_offload":true,"dp_shared_memory":true}' \
        --tokenizer-mode deepseek_v41 \
        --tool-call-parser deepseek_v41 \
        --reasoning-parser deepseek_v41 \
        --enable-auto-tool-choice \
        --trust-remote-code \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --speculative-config '{"method":"dspark","num_speculative_tokens":5,"enforce_eager":false}' \
        --additional-config '{
            "enable_cpu_binding": true,
            "multistream_engram_overlap": true,
            "multistream_overlap_shared_expert": true,
            "multistream_dsv4_dsa_overlap": true,
            "combine_quant_mode": 4
        }' \
        --kv-transfer-config \
        '{
            "kv_connector": "UCMConnector",
            "kv_connector_module_path": "ucm.integration.vllm.v2.ucm_connector",
            "kv_role": "kv_both",
            "kv_load_failure_policy": "fail",
            "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE":"/workspace/ucm_config_v2.yaml"
            }
        }' \
        2>&1 | tee "$LOG_FILE"
    ```

</div>

<div class="ucm-variant" data-device="h100" markdown>

在**容器内**执行：

=== "Connector v1"

    ```bash
    export PLATFORM=cuda
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/DeepSeek-V4.1-Flash/log
    export UC_LOGGER_LEVEL=info
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
    export VLLM_ENGINE_READY_TIMEOUT_S=3600
    export VLLM_SERVER_DEV_MODE=1

    SPEC='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'
    KVT='{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.ucm_connector","kv_role":"kv_both","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"}}'

    vllm serve /mnt/model/DeepSeek-V4.1-Flash \
      --host 0.0.0.0 --port 9000 \
      --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
      --tokenizer-mode deepseek_v41 \
      --engram-config '{"cpu_offload":true}' \
      --max-num-batched-tokens 4096 \
      --max-num-seqs 32 \
      --gpu-memory-utilization 0.92 \
      --tensor-parallel-size 8 \
      --tool-call-parser deepseek_v41 \
      --enable-auto-tool-choice \
      --reasoning-parser deepseek_v41 \
      --mm-encoder-tp-mode data \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --speculative-config "$SPEC" \
      --kv-transfer-config "$KVT"
    ```

=== "Connector v2"

    ```bash
    export PLATFORM=cuda
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/DeepSeek-V4.1-Flash/log
    export UC_LOGGER_LEVEL=info
    export VLLM_USE_V2_MODEL_RUNNER=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False
    export VLLM_ENGINE_READY_TIMEOUT_S=3600
    export VLLM_SERVER_DEV_MODE=1

    SPEC='{"method":"dspark","num_speculative_tokens":5,"draft_sample_method":"probabilistic","rejection_sample_method":"block","enable_adaptive_verification":true}'
    KVT='{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.v2.ucm_connector","kv_role":"kv_both","kv_load_failure_policy":"fail","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_config_v2.yaml"}}'

    vllm serve /mnt/model/DeepSeek-V4.1-Flash \
      --host 0.0.0.0 --port 9000 \
      --served-model-name deepseek-ai/DeepSeek-V4.1-Flash \
      --tokenizer-mode deepseek_v41 \
      --engram-config '{"cpu_offload":true}' \
      --max-num-batched-tokens 4096 \
      --max-num-seqs 32 \
      --gpu-memory-utilization 0.92 \
      --tensor-parallel-size 8 \
      --tool-call-parser deepseek_v41 \
      --enable-auto-tool-choice \
      --reasoning-parser deepseek_v41 \
      --mm-encoder-tp-mode data \
      --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
      --speculative-config "$SPEC" \
      --kv-transfer-config "$KVT"
    ```

`--kv-transfer-config` 用于将 vLLM 接入 UCM，并指定上一步创建的配置文件：

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_module_path` | Connector v1 使用 `ucm.integration.vllm.ucm_connector`，Connector v2 使用 `ucm.integration.vllm.v2.ucm_connector`。 |
| `kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`（v1）或 `/workspace/ucm_config_v2.yaml`（v2）。 |

</div>

## 5. 调用 API

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1" markdown>

按你实际启动的部署方式选择 endpoint：4.1 使用端口 7800，4.2 使用 8000，4.3 使用 7000；4.1/4.2 使用模型名 `dsv41`，4.3 使用 `ds`。

```bash
export SERVICE_URL="http://<HOST_OR_PROXY>:<PORT>"

curl --fail "$SERVICE_URL/v1/models"

curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "dsv41",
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

预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

待 Prefill、Decode 与代理就绪后，打开**第二个宿主机终端**：

```bash
export SERVICE_URL="http://<PROXY_IP>:2999"

curl --fail "$SERVICE_URL/v1/models"

curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "dsv41",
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

预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a3" markdown>

服务就绪后，打开**第二个宿主机终端**：

```bash
curl --fail http://127.0.0.1:7800/health
curl --fail http://127.0.0.1:7800/v1/models

curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "dsv41",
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

预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

待 Prefill、Decode 与代理就绪后，在**第二个宿主机终端**执行：

```bash
export SERVICE_URL="http://<PROXY_IP>:1999"

curl --fail "$SERVICE_URL/v1/models"

curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "dsv41",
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

预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.32.0rc1" markdown>

服务就绪后，打开**第二个宿主机终端**：

```bash
export SERVICE_URL="http://<PROXY_IP>:1999"

curl --fail "$SERVICE_URL/v1/models"

curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "dsv41",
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

预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

服务就绪后，打开**第二个宿主机终端**。单机部署使用 `<NODE_IP>:7800`，1P1D PD 分离部署使用 `<PROXY_IP>:1999`：

```bash
export SERVICE_URL="http://<NODE_IP_OR_PROXY_IP>:<PORT>"

curl --fail "$SERVICE_URL/v1/models"

curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "dsv41",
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

预期返回 HTTP 200，模型列表包含 `dsv41`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

服务就绪后，在宿主机另开终端，检查服务状态并发送请求。

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "dsv41",
        "messages": [{"role": "user", "content": "Explain KV cache reuse."}],
        "max_completion_tokens": 1024,
        "temperature": 0
    }'
```

响应应包含 `choices`。按[验证外部缓存](../../../observability/verify-cache.md)检查 UCM 命中。

</div>

<div class="ucm-variant" data-device="h100" markdown>

服务就绪后，打开**第二个宿主机终端**：

```bash
curl --fail http://127.0.0.1:9000/health
curl --fail http://127.0.0.1:9000/v1/models

curl --fail-with-body http://127.0.0.1:9000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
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

预期返回 HTTP 200，模型列表包含 `deepseek-ai/DeepSeek-V4.1-Flash`，Chat Completions 响应包含 `choices` 字段。

</div>
