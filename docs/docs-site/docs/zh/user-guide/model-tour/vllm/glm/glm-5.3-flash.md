# GLM-5.3-Flash

!!! info "文档基线"
    - **UCM 版本**: `v0.11.0`
    - **推理引擎**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.30.0`, `0.32.0rc1`, `0.34.0rc1`, `0.35.0rc1`) · vLLM (`0.33.0`, `0.34.0`, `0.35.0`)</span>

## 概览

在下方选择目标硬件平台与推理引擎版本。在 Atlas 800 A2 上，`0.30.0`、`0.32.0rc1`、`0.34.0rc1` 与 `0.35.0rc1` 使用 `GLM-5.3-Flash-w8a8`（两节点 DP2/TP8）。

| 硬件平台 | 推理引擎镜像版本 | 权重 / 量化版本 |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1 / 0.35.0rc1` | [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) |
| A3 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1` | [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) |
| A5 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1 / 0.35.0rc1` | [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) |
| H100 | `vLLM 0.33.0 / 0.34.0 / 0.35.0` | `GLM-5.3-Flash` |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a2", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1", "0.35.0rc1"]}, {"device": "a3", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1"]}, {"device": "a5", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1", "0.35.0rc1"]}, {"device": "h100", "versions": ["0.33.0", "0.34.0", "0.35.0"]}]'></div>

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

<div class="ucm-variant" data-device="a3" data-version="0.30.0" markdown>

*待补充 — **A3 / vLLM-Ascend 0.30.0** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a3" data-version="0.32.0rc1" markdown>

*待补充 — **A3 / vLLM-Ascend 0.32.0rc1** 的支持特性与限制将在此补充。*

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

<div class="ucm-variant" data-device="a2" data-version="0.30.0" markdown>

官方教程：[vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.30.0 匹配的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行（2 个节点（4.1）/ 4 个节点（4.2））：

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
export CONTAINER_NAME=glm53flashw8a8-ucm-a2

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
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a2" data-version="0.32.0rc1" markdown>

官方教程：[vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.32.0rc1 匹配的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行（2 个节点（4.1）/ 4 个节点（4.2））：

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
export CONTAINER_NAME=glm53flashw8a8-ucm-a2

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
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a2" data-version="0.34.0rc1" markdown>

官方教程：[vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.34.0rc1 匹配的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行（2 个节点（4.1）/ 4 个节点（4.2））：

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
export CONTAINER_NAME=glm53flashw8a8-ucm-a2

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
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

官方教程：[vLLM-Ascend 0.35.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.35.0rc1 匹配的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行（2 个节点（4.1）/ 4 个节点（4.2））：

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
export CONTAINER_NAME=glm53flashw8a8-ucm-a2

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
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a3" data-version="0.30.0" markdown>

官方教程：[vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.30.0 匹配的 A3 **UCM 镜像**地址到 `IMAGE`。在每个节点的**宿主机**执行（1 个节点（4.1）/ 2 个节点（4.2））：

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<full A3 UCM image reference from Quickstart>'
export CONTAINER_NAME=glm53flash-ucm-a3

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
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a3" data-version="0.32.0rc1" markdown>

官方教程：[vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.32.0rc1 匹配的 A3 **UCM 镜像**地址到 `IMAGE`。在每个节点的**宿主机**执行（1 个节点（4.1）/ 2 个节点（4.2））：

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<full A3 UCM image reference from Quickstart>'
export CONTAINER_NAME=glm53flash-ucm-a3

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
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

官方教程：[vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制与 vLLM-Ascend 0.34.0rc1 匹配的 A3 **UCM 镜像**地址到 `IMAGE`。在每个节点的**宿主机**执行（1 个节点（4.1）/ 2 个节点（4.2））：

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<full A3 UCM image reference from Quickstart>'
export CONTAINER_NAME=glm53flash-ucm-a3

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
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8:ro" \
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

本教程使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) 并接入 UCM。

官方教程：[vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，将 `IMAGE` 设为基于 vLLM-Ascend v0.30.0 的 A5 UCM 镜像地址。

PD 混合部署（4.1）在一台宿主机上执行以下命令。PD 分离部署（4.2）在 Prefill 和 Decode 两台宿主机上分别执行以下命令。

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
export IMAGE='<A5 UCM image for vLLM-Ascend 0.30.0>'
export CONTAINER_NAME=glm53flash-ucm-a5

mkdir -p /data/ucm/cache /data/ucm/log
docker pull "$IMAGE"

docker run --rm -it \
    --name "$CONTAINER_NAME" \
    --network host \
    --shm-size=1g \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
    -v /etc/hixlep/:/etc/hixlep/ \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /lib/route.conf:/lib/route.conf \
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8-mxfp8:ro" \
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

本教程使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) 并接入 UCM。

官方教程：[vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，将 `IMAGE` 设为基于 vLLM-Ascend v0.32.0rc1 的 A5 UCM 镜像地址。

PD 混合部署（4.1）在一台宿主机上执行以下命令。PD 分离部署（4.2）在 Prefill 和 Decode 两台宿主机上分别执行以下命令。

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
export IMAGE='<A5 UCM image for vLLM-Ascend 0.32.0rc1>'
export CONTAINER_NAME=glm53flash-ucm-a5

mkdir -p /data/ucm/cache /data/ucm/log
docker pull "$IMAGE"

docker run --rm -it \
    --name "$CONTAINER_NAME" \
    --network host \
    --shm-size=1g \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
    -v /etc/hixlep/:/etc/hixlep/ \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /lib/route.conf:/lib/route.conf \
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8-mxfp8:ro" \
    -v /data/ucm:/data/ucm \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

本教程使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) 并接入 UCM。

官方教程：[vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，将 `IMAGE` 设为基于 vLLM-Ascend v0.34.0rc1 的 A5 UCM 镜像地址。

PD 混合部署（4.1）在一台宿主机上执行以下命令。PD 分离部署（4.2）在 Prefill 和 Decode 两台宿主机上分别执行以下命令。

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
export IMAGE='<A5 UCM image for vLLM-Ascend 0.34.0rc1>'
export CONTAINER_NAME=glm53flash-ucm-a5

mkdir -p /data/ucm/cache /data/ucm/log
docker pull "$IMAGE"

docker run --rm -it \
    --name "$CONTAINER_NAME" \
    --network host \
    --shm-size=1g \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
    -v /etc/hixlep/:/etc/hixlep/ \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /lib/route.conf:/lib/route.conf \
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8-mxfp8:ro" \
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

本教程使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) 并接入 UCM。

官方教程：[vLLM-Ascend 0.35.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/GLM5.3-Flash.html)

将 `MODEL_PATH` 设为本地模型目录，将 `IMAGE` 设为基于 vLLM-Ascend v0.35.0rc1 的 A5 UCM 镜像地址。

PD 混合部署（4.1）在一台宿主机上执行以下命令。PD 分离部署（4.2）在 Prefill 和 Decode 两台宿主机上分别执行以下命令。

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
export IMAGE='<A5 UCM image for vLLM-Ascend 0.35.0rc1>'
export CONTAINER_NAME=glm53flash-ucm-a5

mkdir -p /data/ucm/cache /data/ucm/log
docker pull "$IMAGE"

docker run --rm -it \
    --name "$CONTAINER_NAME" \
    --network host \
    --shm-size=1g \
    -e ASCEND_VISIBLE_DEVICES=0-7 \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
    -v /etc/hixlep/:/etc/hixlep/ \
    -v /usr/local/sbin:/usr/local/sbin \
    -v /lib/route.conf:/lib/route.conf \
    -v "$MODEL_PATH:/data/weights/GLM-5.3-Flash-w8a8-mxfp8:ro" \
    -v /data/ucm:/data/ucm \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

</div>

<div class="ucm-variant" data-device="h100" markdown>

本教程使用预构建 Docker 镜像，在 8 × NVIDIA H100 80GB 上通过 vLLM 部署 `GLM-5.3-Flash` 并接入 UCM。

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

```bash
export MODEL_PATH=/mnt/model/GLM-5.3-Flash
export IMAGE='<full CUDA UCM image reference from Quickstart>'
export CONTAINER_NAME=h100-ucm

mkdir -p /data/ucm/GLM-5.3-Flash/cache /data/ucm/GLM-5.3-Flash/log
docker pull "$IMAGE"

docker run --rm -it \
    --ulimit nofile=1048576:1048576 \
    --name "$CONTAINER_NAME" \
    --gpus '"device=0,1,2,3,4,5,6,7"' \
    --ipc=host \
    --network=host \
    -v "$MODEL_PATH:/mnt/model/GLM-5.3-Flash:ro" \
    -v /data/ucm:/data/ucm \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

## 3. 配置 UCM

<div class="ucm-variant" data-device="a3,a5" markdown>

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

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1,0.35.0rc1" markdown>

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

!!! note "按实际文件系统容量设置 `posix_capacity_gb`"
    `posix_capacity_gb` 既要能放入实际可用的 POSIX 文件系统，也要足以让 UCM 垃圾回收正常工作。示例中的 `10240` GiB 以具有相应可用空间为前提，请勿直接照搬到更小的磁盘。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

<div class="ucm-variant" data-device="h100" markdown>

在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

```bash
mkdir -p /data/ucm/GLM-5.3-Flash/cache /data/ucm/GLM-5.3-Flash/log

cat > /workspace/ucm_config_example.yaml <<'EOF'
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/data/ucm/GLM-5.3-Flash/cache"
      posix_capacity_gb: 10240
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 128
EOF
```

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/GLM-5.3-Flash/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 128` 限制并发传输任务数。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

## 4. 启动推理服务

<div class="ucm-variant" data-device="a2" data-version="0.30.0" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

两个 A2 节点跨节点 DP2（每节点 1 个 DP rank、节点内 TP8）。在**每个节点**的容器内执行；节点 1 以 `--data-parallel-start-rank 1` 无头启动。

节点 0（API 服务节点）：

```bash
# Obtain the current node IP and its network interface using ifconfig.
# Set nic_name to the network interface corresponding to local_ip on this node.
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"

# The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
node0_ip="<NODE0_IP>"

export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export VLLM_USE_V2_MODEL_RUNNER=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --max-model-len 133120 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --data-parallel-address $node0_ip \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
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

节点 1 以 `--data-parallel-start-rank 1` 无头启动：

```bash
# Obtain the current node IP and its network interface using ifconfig.
# Set nic_name to the network interface corresponding to local_ip on this node.
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"

# The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
node0_ip="<NODE0_IP>"

export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export VLLM_USE_V2_MODEL_RUNNER=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --headless \
    --max-model-len 133120 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --data-parallel-start-rank 1 \
    --data-parallel-address $node0_ip \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

### 4.2 PD 分离（PD Disaggregation）

四个 A2 节点：Prefill P0/P1（DP2/TP8）、Decode D0/D1（DP8/TP2）。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 公共模板** - 在 P0、P1 保存为 `run_p.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size>

: "${LOCAL_IP:?Set LOCAL_IP in the P0 or P1 wrapper}"
: "${NIC_NAME:?Set NIC_NAME in the P0 or P1 wrapper}"
: "${MODEL_PATH:?Set MODEL_PATH in the P0 or P1 wrapper}"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_V2_MODEL_RUNNER=0
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export ASCEND_RT_VISIBLE_DEVICES="$1"
export PYTHONHASHSEED=0
export VLLM_TORCH_PROFILER_DIR="./vllm_profile"
export VLLM_TORCH_PROFILER_WITH_STACK=1
export PYTHONPATH="/usr/local/python3.12.13/lib/python3.12/site-packages:${PYTHONPATH:-}"
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-size-local 1 \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --enforce-eager \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --speculative-config '{"num_speculative_tokens":5,"method":"deepseek_mtp","enforce_eager":true}' \
  --additional-config '{"mc2_comm_alg":"hierarchy","multistream_overlap_shared_expert":true,"enable_flashcomm1":true,"enable_shared_expert_dp":true}' \
  ${SERVER_ROLE_ARGS:-} \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "36000",
            "kv_connector_extra_config": {
              "use_ascend_direct": true,
              "prefill": {
                "dp_size": 2,
                "tp_size": 8
              },
              "decode": {
                "dp_size": 8,
                "tp_size": 2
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
  --prefix-cache-retention-interval None
```

**P0 wrapper** - 在 P0 保存为 `run_p0.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE0_IP>"
export NIC_NAME="<PREFILL_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--api-server-count 1"
exec bash ./run_p.sh "$@"
```

**P1 wrapper** - 在 P1 保存为 `run_p1.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE1_IP>"
export NIC_NAME="<PREFILL_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
exec bash ./run_p.sh "$@"
```

**启动两个 Prefill rank**：

```bash
# P0
python launch_online_dp.py \
  --template ./run_p0.sh \
  --dp-size 2 \
  --tp-size 8 \
  --dp-size-local 1 \
  --dp-rank-start 0 \
  --dp-address "<PREFILL_NODE0_IP>" \
  --dp-rpc-port 12321 \
  --vllm-start-port 9081

# P1
python launch_online_dp.py \
  --template ./run_p1.sh \
  --dp-size 2 \
  --tp-size 8 \
  --dp-size-local 1 \
  --dp-rank-start 1 \
  --dp-address "<PREFILL_NODE0_IP>" \
  --dp-rpc-port 12321 \
  --vllm-start-port 9082
```

**Decode 公共模板** - 在 D0、D1 保存为 `run_d.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_d.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size>

: "${LOCAL_IP:?Set LOCAL_IP in the D0 or D1 wrapper}"
: "${NIC_NAME:?Set NIC_NAME in the D0 or D1 wrapper}"
: "${MODEL_PATH:?Set MODEL_PATH in the D0 or D1 wrapper}"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export VLLM_SERVER_DEV_MODE=1
export VLLM_USE_V2_MODEL_RUNNER=0
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
# Reserve disjoint HCCL port ranges per DP rank so multiple engines on
# one node never share host/NPU socket ports.
export HCCL_HOST_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export HCCL_NPU_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export ASCEND_RT_VISIBLE_DEVICES="$1"
export PYTHONHASHSEED=0
export PYTHONPATH="/usr/local/python3.12.13/lib/python3.12/site-packages:${PYTHONPATH:-}"

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 60 \
  --max-num-batched-tokens 192 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.85 \
  --skip-mm-profiling \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --async-scheduling \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{"mc2_comm_alg": "hierarchy","multistream_overlap_shared_expert": true, "ascend_compilation_config": {"enable_static_kernel": true}}' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "1",
    "kv_port": "30100",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {"dp_size": 2, "tp_size": 8},
      "decode": {"dp_size": 8, "tp_size": 2}
    }
  }' \
  --prefix-cache-retention-interval None
```

**D0 wrapper** - 在 D0 保存为 `run_d0.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE0_IP>"
export NIC_NAME="<DECODE_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**D1 wrapper** - 在 D1 保存为 `run_d1.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE1_IP>"
export NIC_NAME="<DECODE_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**启动 Decode rank**：

```bash
# D0
python launch_online_dp.py \
  --template ./run_d0.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-size-local 4 \
  --dp-rank-start 0 \
  --dp-address "<DECODE_NODE0_IP>" \
  --vllm-start-port 9900

# D1
python launch_online_dp.py \
  --template ./run_d1.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-size-local 4 \
  --dp-rank-start 4 \
  --dp-address "<DECODE_NODE0_IP>" \
  --vllm-start-port 9900
```

**启动 Proxy** - 所有端点健康后执行：

```bash
#!/usr/bin/env bash

P0_IP="${P0_IP:-<PREFILL_NODE0_IP>}"
D0_IP="${D0_IP:-<DECODE_NODE0_IP>}"
D1_IP="${D1_IP:-<DECODE_NODE1_IP>}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8081 \
  --prefiller-hosts "$P0_IP" \
  --prefiller-ports 9081 \
  --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
  --decoder-ports 9900 9901 9902 9903 9900 9901 9902 9903
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8081` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a2" data-version="0.32.0rc1" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

两个 A2 节点跨节点 DP2（每节点 1 个 DP rank、节点内 TP8）。在**每个节点**的容器内执行；节点 1 以 `--data-parallel-start-rank 1` 无头启动。

节点 0（API 服务节点）：

```bash
# Obtain the current node IP and its network interface using ifconfig.
# Set nic_name to the network interface corresponding to local_ip on this node.
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"

# The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
node0_ip="<NODE0_IP>"

export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --max-model-len 133120 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --data-parallel-address $node0_ip \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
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

节点 1 以 `--data-parallel-start-rank 1` 无头启动：

```bash
# Obtain the current node IP and its network interface using ifconfig.
# Set nic_name to the network interface corresponding to local_ip on this node.
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"

# The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
node0_ip="<NODE0_IP>"

export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --headless \
    --max-model-len 133120 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --data-parallel-start-rank 1 \
    --data-parallel-address $node0_ip \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

### 4.2 PD 分离（PD Disaggregation）

四个 A2 节点：Prefill P0/P1（DP2/TP1/PCP8）、Decode D0/D1（DP8/TP2）。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 公共模板** - 在 P0、P1 保存为 `run_p.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size> <pcp_size>

: "${LOCAL_IP:?Set LOCAL_IP in the P0 or P1 wrapper}"
: "${NIC_NAME:?Set NIC_NAME in the P0 or P1 wrapper}"
: "${MODEL_PATH:?Set MODEL_PATH in the P0 or P1 wrapper}"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTHONHASHSEED=0
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

exec vllm serve "$MODEL_PATH" \
  --device-ids "$1" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-size-local 1 \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --prefill-context-parallel-size "$8" \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
  --additional-config '{
    "enable_flashcomm1": true,
    "enable_shared_expert_dp": true
  }' \
  ${SERVER_ROLE_ARGS:-} \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "36000",
            "kv_connector_extra_config": {
              "use_ascend_direct": true,
              "prefill": {
                "dp_size": 2,
                "tp_size": 1,
                "pcp_size": 8
              },
              "decode": {
                "dp_size": 8,
                "tp_size": 2,
                "pcp_size": 1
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
  --prefix-cache-retention-interval None
```

**P0 wrapper** - 在 P0 保存为 `run_p0.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE0_IP>"
export NIC_NAME="<PREFILL_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--api-server-count 1"
exec bash ./run_p.sh "$@"
```

**P1 wrapper** - 在 P1 保存为 `run_p1.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE1_IP>"
export NIC_NAME="<PREFILL_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
exec bash ./run_p.sh "$@"
```

**启动两个 Prefill rank**：

```bash
# P0
python launch_online_dp.py \
  --template ./run_p0.sh \
  --dp-size 2 \
  --tp-size 1 \
  --pcp-size 8 \
  --dp-size-local 1 \
  --dp-rank-start 0 \
  --dp-address "<PREFILL_NODE0_IP>" \
  --dp-rpc-port 12321 \
  --vllm-start-port 9081

# P1
python launch_online_dp.py \
  --template ./run_p1.sh \
  --dp-size 2 \
  --tp-size 1 \
  --pcp-size 8 \
  --dp-size-local 1 \
  --dp-rank-start 1 \
  --dp-address "<PREFILL_NODE0_IP>" \
  --dp-rpc-port 12321 \
  --vllm-start-port 9082
```

**Decode 公共模板** - 在 D0、D1 保存为 `run_d.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_d.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size> <pcp_size>

: "${LOCAL_IP:?Set LOCAL_IP in the D0 or D1 wrapper}"
: "${NIC_NAME:?Set NIC_NAME in the D0 or D1 wrapper}"
: "${MODEL_PATH:?Set MODEL_PATH in the D0 or D1 wrapper}"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
# Reserve disjoint HCCL port ranges per DP rank so multiple engines on
# one node never share host/NPU socket ports.
export HCCL_HOST_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export HCCL_NPU_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export PYTHONHASHSEED=0
export PYTHONPATH="/usr/local/python3.12.13/lib/python3.12/site-packages:${PYTHONPATH:-}"

exec vllm serve "$MODEL_PATH" \
  --device-ids "$1" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention_config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.92 \
  --async-scheduling \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{
    "enable_shared_expert_dp": true,
    "scheduler_config": {
      "recompute_scheduler_enable": true
    },
    "enable_flashcomm1": false,
    "ascend_compilation_config": {
      "enable_npugraph_ex": true,
      "enable_static_kernel": false,
      "enable_super_kernel": false
    }
  }' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "1",
    "kv_port": "30100",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
      "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
    }
  }' \
  --prefix-cache-retention-interval None
```

**D0 wrapper** - 在 D0 保存为 `run_d0.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE0_IP>"
export NIC_NAME="<DECODE_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**D1 wrapper** - 在 D1 保存为 `run_d1.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE1_IP>"
export NIC_NAME="<DECODE_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**启动 Decode rank**：

```bash
# D0
python launch_online_dp.py \
  --template ./run_d0.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-size-local 4 \
  --dp-rank-start 0 \
  --dp-address "<DECODE_NODE0_IP>" \
  --vllm-start-port 9900

# D1
python launch_online_dp.py \
  --template ./run_d1.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-size-local 4 \
  --dp-rank-start 4 \
  --dp-address "<DECODE_NODE0_IP>" \
  --vllm-start-port 9900
```

**启动 Proxy** - 所有端点健康后执行：

```bash
#!/usr/bin/env bash

P0_IP="${P0_IP:-<PREFILL_NODE0_IP>}"
D0_IP="${D0_IP:-<DECODE_NODE0_IP>}"
D1_IP="${D1_IP:-<DECODE_NODE1_IP>}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8081 \
  --prefiller-hosts "$P0_IP" \
  --prefiller-ports 9081 \
  --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
  --decoder-ports 9900 9901 9902 9903 9900 9901 9902 9903
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8081` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a2" data-version="0.34.0rc1" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

两个 A2 节点跨节点 DP2（每节点 1 个 DP rank、节点内 TP8）。在**每个节点**的容器内执行；节点 1 以 `--data-parallel-start-rank 1` 无头启动。

节点 0（API 服务节点）：

```bash
# Obtain the current node IP and its network interface using ifconfig.
# Set nic_name to the network interface corresponding to local_ip on this node.
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"

# The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
node0_ip="<NODE0_IP>"

export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --max-model-len 133120 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --data-parallel-address $node0_ip \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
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

节点 1 以 `--data-parallel-start-rank 1` 无头启动：

```bash
# Obtain the current node IP and its network interface using ifconfig.
# Set nic_name to the network interface corresponding to local_ip on this node.
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"

# The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
node0_ip="<NODE0_IP>"

export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --headless \
    --max-model-len 133120 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --data-parallel-start-rank 1 \
    --data-parallel-address $node0_ip \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

### 4.2 PD 分离（PD Disaggregation）

四个 A2 节点：Prefill P0/P1（DP2/TP1/PCP8）、Decode D0/D1（DP8/TP2）。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 公共模板** - 在 P0、P1 保存为 `run_p.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size>

: "${LOCAL_IP:?Set LOCAL_IP in the P0 or P1 wrapper}"
: "${NIC_NAME:?Set NIC_NAME in the P0 or P1 wrapper}"
: "${MODEL_PATH:?Set MODEL_PATH in the P0 or P1 wrapper}"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTHONHASHSEED=0
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

exec vllm serve "$MODEL_PATH" \
  --device-ids "$1" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-size-local 1 \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
  --additional-config '{
    "enable_flashcomm1": true,
    "enable_shared_expert_dp": true
  }' \
  ${SERVER_ROLE_ARGS:-} \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "36000",
            "kv_connector_extra_config": {
              "use_ascend_direct": true,
              "prefill": {
                "dp_size": 2,
                "tp_size": 1,
                "pcp_size": 8
              },
              "decode": {
                "dp_size": 8,
                "tp_size": 2,
                "pcp_size": 1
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
  --prefix-cache-retention-interval None
```

**P0 wrapper** - 在 P0 保存为 `run_p0.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE0_IP>"
export NIC_NAME="<PREFILL_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--api-server-count 1"
exec bash ./run_p.sh "$@"
```

**P1 wrapper** - 在 P1 保存为 `run_p1.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE1_IP>"
export NIC_NAME="<PREFILL_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
exec bash ./run_p.sh "$@"
```

**启动两个 Prefill rank**：

```bash
# P0
python3 launch_online_dp.py \
  --template ./run_p0.sh \
  --dp-size 2 \
  --tp-size 1 \
  --pcp-size 8 \
  --dp-size-local 1 \
  --dp-rank-start 0 \
  --dp-address "<PREFILL_NODE0_IP>" \
  --dp-rpc-port 12321 \
  --vllm-start-port 9081

# P1
python3 launch_online_dp.py \
  --template ./run_p1.sh \
  --dp-size 2 \
  --tp-size 1 \
  --pcp-size 8 \
  --dp-size-local 1 \
  --dp-rank-start 1 \
  --dp-address "<PREFILL_NODE0_IP>" \
  --dp-rpc-port 12321 \
  --vllm-start-port 9082
```

**Decode 公共模板** - 在 D0、D1 保存为 `run_d.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_d.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size>

: "${LOCAL_IP:?Set LOCAL_IP in the D0 or D1 wrapper}"
: "${NIC_NAME:?Set NIC_NAME in the D0 or D1 wrapper}"
: "${MODEL_PATH:?Set MODEL_PATH in the D0 or D1 wrapper}"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
# Reserve disjoint HCCL port ranges per DP rank so multiple engines on
# one node never share host/NPU socket ports.
export HCCL_HOST_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export HCCL_NPU_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export PYTHONHASHSEED=0
export PYTHONPATH="/usr/local/python3.12.13/lib/python3.12/site-packages:${PYTHONPATH:-}"

exec vllm serve "$MODEL_PATH" \
  --device-ids "$1" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.92 \
  --async-scheduling \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{
    "enable_shared_expert_dp": true,
    "scheduler_config": {
      "recompute_scheduler_enable": true
    },
    "enable_flashcomm1": false,
    "ascend_compilation_config": {
      "enable_npugraph_ex": true,
      "enable_static_kernel": false,
      "enable_super_kernel": false
    }
  }' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "1",
    "kv_port": "30100",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
      "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
    }
  }' \
  --prefix-cache-retention-interval None
```

**D0 wrapper** - 在 D0 保存为 `run_d0.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE0_IP>"
export NIC_NAME="<DECODE_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**D1 wrapper** - 在 D1 保存为 `run_d1.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE1_IP>"
export NIC_NAME="<DECODE_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**启动 Decode rank**：

```bash
# D0
python3 launch_online_dp.py \
  --template ./run_d0.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-size-local 4 \
  --dp-rank-start 0 \
  --dp-address "<DECODE_NODE0_IP>" \
  --vllm-start-port 9900

# D1
python3 launch_online_dp.py \
  --template ./run_d1.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-size-local 4 \
  --dp-rank-start 4 \
  --dp-address "<DECODE_NODE0_IP>" \
  --vllm-start-port 9900
```

**启动 Proxy** - 所有端点健康后执行：

```bash
#!/usr/bin/env bash

P0_IP="${P0_IP:-<PREFILL_NODE0_IP>}"
D0_IP="${D0_IP:-<DECODE_NODE0_IP>}"
D1_IP="${D1_IP:-<DECODE_NODE1_IP>}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8081 \
  --prefiller-hosts "$P0_IP" \
  --prefiller-ports 9081 \
  --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
  --decoder-ports 9900 9901 9902 9903 9900 9901 9902 9903
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8081` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

两个 A2 节点跨节点 DP2（每节点 1 个 DP rank、节点内 TP8）。在**每个节点**的容器内执行；节点 1 以 `--data-parallel-start-rank 1` 无头启动。

节点 0（API 服务节点）：

```bash
# Obtain the current node IP and its network interface using ifconfig.
# Set nic_name to the network interface corresponding to local_ip on this node.
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"

# The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
node0_ip="<NODE0_IP>"

export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --max-model-len 133120 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --data-parallel-address $node0_ip \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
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

节点 1 以 `--data-parallel-start-rank 1` 无头启动：

```bash
# Obtain the current node IP and its network interface using ifconfig.
# Set nic_name to the network interface corresponding to local_ip on this node.
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"

# The value of node0_ip must be consistent with the value of local_ip set in node0 (master node)
node0_ip="<NODE0_IP>"

export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export HCCL_IF_IP=$local_ip
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --headless \
    --max-model-len 133120 \
    --data-parallel-size 2 \
    --data-parallel-size-local 1 \
    --data-parallel-start-rank 1 \
    --data-parallel-address $node0_ip \
    --data-parallel-rpc-port 12321 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 32 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --limit-mm-per-prompt '{"image":1,"video":0}' \
    --gpu-memory-utilization 0.85 \
    --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[4,8,16,32,64,96,128]}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

### 4.2 PD 分离（PD Disaggregation）

四个 A2 节点：Prefill P0/P1（DP2/TP1/PCP8）、Decode D0/D1（DP8/TP2）。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 公共模板** - 在 P0、P1 保存为 `run_p.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size>

: "${LOCAL_IP:?Set LOCAL_IP in the P0 or P1 wrapper}"
: "${NIC_NAME:?Set NIC_NAME in the P0 or P1 wrapper}"
: "${MODEL_PATH:?Set MODEL_PATH in the P0 or P1 wrapper}"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTHONHASHSEED=0
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

exec vllm serve "$MODEL_PATH" \
  --device-ids "$1" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-size-local 1 \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 64 \
  --max-num-batched-tokens 4096 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.9 \
  --async-scheduling \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp","enforce_eager":true}' \
  --additional-config '{
    "enable_flashcomm1": true,
    "enable_shared_expert_dp": true
  }' \
  ${SERVER_ROLE_ARGS:-} \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "36000",
            "kv_connector_extra_config": {
              "use_ascend_direct": true,
              "prefill": {
                "dp_size": 2,
                "tp_size": 1,
                "pcp_size": 8
              },
              "decode": {
                "dp_size": 8,
                "tp_size": 2,
                "pcp_size": 1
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
  --prefix-cache-retention-interval None
```

**P0 wrapper** - 在 P0 保存为 `run_p0.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE0_IP>"
export NIC_NAME="<PREFILL_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--api-server-count 1"
exec bash ./run_p.sh "$@"
```

**P1 wrapper** - 在 P1 保存为 `run_p1.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE1_IP>"
export NIC_NAME="<PREFILL_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
exec bash ./run_p.sh "$@"
```

**启动两个 Prefill rank**：

```bash
# P0
python3 launch_online_dp.py \
  --template ./run_p0.sh \
  --dp-size 2 \
  --tp-size 1 \
  --pcp-size 8 \
  --dp-size-local 1 \
  --dp-rank-start 0 \
  --dp-address "<PREFILL_NODE0_IP>" \
  --dp-rpc-port 12321 \
  --vllm-start-port 9081

# P1
python3 launch_online_dp.py \
  --template ./run_p1.sh \
  --dp-size 2 \
  --tp-size 1 \
  --pcp-size 8 \
  --dp-size-local 1 \
  --dp-rank-start 1 \
  --dp-address "<PREFILL_NODE0_IP>" \
  --dp-rpc-port 12321 \
  --vllm-start-port 9082
```

**Decode 公共模板** - 在 D0、D1 保存为 `run_d.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_d.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size>

: "${LOCAL_IP:?Set LOCAL_IP in the D0 or D1 wrapper}"
: "${NIC_NAME:?Set NIC_NAME in the D0 or D1 wrapper}"
: "${MODEL_PATH:?Set MODEL_PATH in the D0 or D1 wrapper}"

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True,pin_memory_expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1200
export VLLM_RPC_TIMEOUT=3600000
export HCCL_INTRA_ROCE_ENABLE=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
# Reserve disjoint HCCL port ranges per DP rank so multiple engines on
# one node never share host/NPU socket ports.
export HCCL_HOST_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export HCCL_NPU_SOCKET_PORT_RANGE="$((60000 + $4 * 100))-$((60099 + $4 * 100))"
export PYTHONHASHSEED=0
export PYTHONPATH="/usr/local/python3.12.13/lib/python3.12/site-packages:${PYTHONPATH:-}"

exec vllm serve "$MODEL_PATH" \
  --device-ids "$1" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-model-len 1048576 \
  --max-num-seqs 40 \
  --max-num-batched-tokens 240 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --gpu-memory-utilization 0.92 \
  --async-scheduling \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{
    "enable_shared_expert_dp": true,
    "scheduler_config": {
      "recompute_scheduler_enable": true
    },
    "enable_flashcomm1": false,
    "ascend_compilation_config": {
      "enable_npugraph_ex": true,
      "enable_static_kernel": false,
      "enable_super_kernel": false
    }
  }' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "1",
    "kv_port": "30100",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {"dp_size": 2, "tp_size": 1, "pcp_size": 8},
      "decode": {"dp_size": 8, "tp_size": 2, "pcp_size": 1}
    }
  }' \
  --prefix-cache-retention-interval None
```

**D0 wrapper** - 在 D0 保存为 `run_d0.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE0_IP>"
export NIC_NAME="<DECODE_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**D1 wrapper** - 在 D1 保存为 `run_d1.sh`：

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE1_IP>"
export NIC_NAME="<DECODE_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**启动 Decode rank**：

```bash
# D0
python3 launch_online_dp.py \
  --template ./run_d0.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-size-local 4 \
  --dp-rank-start 0 \
  --dp-address "<DECODE_NODE0_IP>" \
  --vllm-start-port 9900

# D1
python3 launch_online_dp.py \
  --template ./run_d1.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-size-local 4 \
  --dp-rank-start 4 \
  --dp-address "<DECODE_NODE0_IP>" \
  --vllm-start-port 9900
```

**启动 Proxy** - 所有端点健康后执行：

```bash
#!/usr/bin/env bash

P0_IP="${P0_IP:-<PREFILL_NODE0_IP>}"
D0_IP="${D0_IP:-<DECODE_NODE0_IP>}"
D1_IP="${D1_IP:-<DECODE_NODE1_IP>}"

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8081 \
  --prefiller-hosts "$P0_IP" \
  --prefiller-ports 9081 \
  --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
  --decoder-ports 9900 9901 9902 9903 9900 9901 9902 9903
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8081` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a3" data-version="0.30.0" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

单个 A3 节点，TP16。在**容器内**执行。

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

export VLLM_USE_V2_MODEL_RUNNER=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=1024

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 7800 \
  --max-model-len 1048576 \
  --data-parallel-size 1 \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.92 \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert": true}' \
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

### 4.2 PD 分离（PD Disaggregation）

两个 A3 节点：Prefill DP2/TP8、Decode DP4/TP4。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 模板** - 在 Prefill 节点保存为 `run_p.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size>

# This A3 series supernode uses HCCS; its device RoCE ports are down.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'

LOCAL_IP="<PREFILL_NODE_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=0
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES="$1"
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 4096 \
  --trust-remote-code \
  --quantization ascend \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.92 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --kv-cache-dtype int8 \
  --prefix-cache-retention-interval None \
  --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}' \
  --additional-config '{
    "enable_flashcomm1": true,
    "enable_dsa_cp": true,
    "enable_prefill_mc2": true,
    "enable_fused_mc2": 1,
    "enable_shared_expert_dp": true,
    "multistream_overlap_shared_expert": false
  }' \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "36680"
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
```

**启动 Prefill 引擎**：

```bash
python launch_online_dp.py \
  --template ./run_p.sh \
  --dp-size 2 \
  --tp-size 8 \
  --dp-address "<PREFILL_NODE_IP>" \
  --vllm-start-port 9081
```

**Decode 模板** - 在 Decode 节点保存为 `run_d.sh`：

```bash
#!/usr/bin/env bash
# Usage is the same as run_p.sh.

# This A3 series supernode uses HCCS; its device RoCE ports are down.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'
export ASCEND_LOCAL_COMM_RES='{"version":"1.2"}'

LOCAL_IP="<DECODE_NODE_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=0
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES="$1"

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 32 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 192 \
  --trust-remote-code \
  --quantization ascend \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.92 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --kv-cache-dtype int8 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{
    "multistream_overlap_shared_expert": true,
    "recompute_scheduler_enable": true,
    "enable_shared_expert_dp": true,
    "enable_flashcomm1": true
  }' \
  --kv-transfer-config \
  '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "engine_id": "1", "kv_port": "36580"}'
```

**启动 Decode 引擎**：

```bash
python launch_online_dp.py \
  --template ./run_d.sh \
  --dp-size 4 \
  --tp-size 4 \
  --dp-address "<DECODE_NODE_IP>" \
  --vllm-start-port 9900
```

**启动 Proxy** - 所有端点健康后执行：

```bash
#!/usr/bin/env bash

P_IP="${P_IP:-<PREFILL_NODE_IP>}"
P_N=${P_N:-2}
P_PORT0=${P_PORT0:-9081}
D_IP="${D_IP:-<DECODE_NODE_IP>}"
D_N=${D_N:-4}
D_PORT0=${D_PORT0:-9900}

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8081 \
  --prefiller-hosts $(printf "$P_IP %.0s" $(seq 1 "$P_N")) \
  --prefiller-ports $(seq "$P_PORT0" $((P_PORT0 + P_N - 1))) \
  --decoder-hosts $(printf "$D_IP %.0s" $(seq 1 "$D_N")) \
  --decoder-ports $(seq "$D_PORT0" $((D_PORT0 + D_N - 1)))
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8081` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a3" data-version="0.32.0rc1" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

单个 A3 节点，TP16。在**容器内**执行。

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=1024

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 7800 \
  --max-model-len 1048576 \
  --data-parallel-size 1 \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --mamba-ssm-cache-dtype bfloat16 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.92 \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert": true}' \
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

### 4.2 PD 分离（PD Disaggregation）

两个 A3 节点：Prefill DP2/TP1/PCP8、Decode DP8/TP2。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 模板** - 在 Prefill 节点保存为 `run_p.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size> <pcp_size>

# This A3 series supernode uses HCCS; its device RoCE ports are down.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

LOCAL_IP="<PREFILL_NODE_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES="$1"
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --prefill-context-parallel-size "$8" \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config '{"window_size":3000,"step_interval":3000,"num_redundant_experts":0,"use_async":true,"policy":"stair","communicator":"hixl"}' \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 32 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --quantization ascend \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --prefix-cache-retention-interval None \
  --enforce-eager \
  --use-replayssm \
  --mamba-ssm-cache-dtype bfloat16 \
  --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{"enable_shared_expert_dp": true,"enable_fused_mc2":2}' \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "36680"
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
```

**启动 Prefill 引擎**：

```bash
python launch_online_dp.py \
  --template ./run_p.sh \
  --dp-size 2 \
  --tp-size 1 \
  --pcp-size 8 \
  --dp-address "<PREFILL_NODE_IP>" \
  --vllm-start-port 9081
```

**Decode 模板** - 在 Decode 节点保存为 `run_d.sh`：

```bash
#!/usr/bin/env bash
# Usage is the same as run_p.sh.

# This A3 series supernode uses HCCS; its device RoCE ports are down.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

LOCAL_IP="<DECODE_NODE_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

export HCCL_IF_IP="$LOCAL_IP"
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES="$1"

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 40 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 240 \
  --trust-remote-code \
  --quantization ascend \
  --limit-mm-per-prompt '{"image":1}' \
  --gpu-memory-utilization 0.92 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --kv-cache-dtype int8 \
  --attention-config.indexer_kv_dtype int8 \
  --use-replayssm \
  --mamba-ssm-cache-dtype bfloat16 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{
    "multistream_overlap_shared_expert": true,
    "scheduler_config": {"recompute_scheduler_enable": true},
    "enable_shared_expert_dp": true,
    "enable_flashcomm1": true
  }' \
  --kv-transfer-config \
  '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "engine_id": "1", "kv_port": "36580"}'
```

**启动 Decode 引擎**：

```bash
python launch_online_dp.py \
  --template ./run_d.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-address "<DECODE_NODE_IP>" \
  --vllm-start-port 9900
```

**启动 Proxy** - 所有端点健康后执行：

```bash
#!/usr/bin/env bash

P_IP="${P_IP:-<PREFILL_NODE_IP>}"
P_N=${P_N:-2}
P_PORT0=${P_PORT0:-9081}
D_IP="${D_IP:-<DECODE_NODE_IP>}"
D_N=${D_N:-8}
D_PORT0=${D_PORT0:-9900}

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8081 \
  --prefiller-hosts $(printf "$P_IP %.0s" $(seq 1 "$P_N")) \
  --prefiller-ports $(seq "$P_PORT0" $((P_PORT0 + P_N - 1))) \
  --decoder-hosts $(printf "$D_IP %.0s" $(seq 1 "$D_N")) \
  --decoder-ports $(seq "$D_PORT0" $((D_PORT0 + D_N - 1)))
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8081` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

单个 A3 节点，TP16。在**容器内**执行。

```bash
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=1024

MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 7800 \
  --max-model-len 1048576 \
  --data-parallel-size 1 \
  --tensor-parallel-size 16 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --quantization ascend \
  --kv-cache-dtype int8 \
  --mamba-ssm-cache-dtype bfloat16 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.92 \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"multistream_overlap_shared_expert": true}' \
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

### 4.2 PD 分离（PD Disaggregation）

两个 A3 节点：Prefill DP1/TP1/PCP16、Decode DP16/TP1。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 模板** - 在 Prefill 节点保存为 `run_p.sh`：

```bash
#!/usr/bin/env bash
# Usage: bash run_p.sh <visible_devices> <http_port> <dp_size> \
#   <dp_rank> <dp_address> <rpc_port> <tp_size>

# This A3 series supernode uses HCCS; its device RoCE ports are down.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

LOCAL_IP="<PREFILL_NODE_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

export HCCL_IF_IP="$LOCAL_IP"
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES="$1"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --api-server-count 1 \
  --prefill-context-parallel-size 16 \
  --enable-expert-parallel \
  --enable-eplb \
  --eplb-config '{"window_size":300,"step_interval":300,"num_redundant_experts":0,"use_async":true,"policy":"stair","communicator":"hixl"}' \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 64 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 16384 \
  --trust-remote-code \
  --quantization ascend \
  --limit-mm-per-prompt '{"image":7,"video":0}' \
  --gpu-memory-utilization 0.92 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --kv-cache-dtype int8 \
  --prefix-cache-retention-interval None \
  --enforce-eager \
  --use-replayssm \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{"enable_shared_expert_dp": true,"enable_fused_mc2":2}' \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "36680"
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
```

**启动 Prefill 引擎**：

```bash
python3 launch_online_dp.py \
  --template ./run_p.sh \
  --dp-size 1 \
  --tp-size 1 \
  --pcp-size 16 \
  --dp-address "<PREFILL_NODE_IP>" \
  --vllm-start-port 9081
```

**Decode 模板** - 在 Decode 节点保存为 `run_d.sh`：

```bash
#!/usr/bin/env bash
# Usage is the same as run_p.sh.

# This A3 series supernode uses HCCS; its device RoCE ports are down.
export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":["hccs:device"]}'

LOCAL_IP="<DECODE_NODE_IP>"
NIC_NAME="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8

export HCCL_IF_IP="$LOCAL_IP"
export VLLM_USE_FASTOKENS=1
export GLOO_SOCKET_IFNAME="$NIC_NAME"
export TP_SOCKET_IFNAME="$NIC_NAME"
export HCCL_SOCKET_IFNAME="$NIC_NAME"
export VLLM_HOST_IP="$LOCAL_IP"
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_OP_EXPANSION_MODE=AIV
export HCCL_BUFFSIZE=1024
export ASCEND_RT_VISIBLE_DEVICES="$1"
export PYTHONHASHSEED=0
export ACL_OP_INIT_MODE=1

exec vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size "$3" \
  --data-parallel-rank "$4" \
  --data-parallel-address "$5" \
  --data-parallel-rpc-port "$6" \
  --tensor-parallel-size "$7" \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --max-num-seqs 40 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 240 \
  --trust-remote-code \
  --quantization ascend \
  --limit-mm-per-prompt '{"image":7,"video":0}' \
  --gpu-memory-utilization 0.92 \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --kv-cache-dtype int8 \
  --use-replayssm \
  --enable-prefix-caching \
  --mamba-ssm-cache-dtype bfloat16 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": false}' \
  --additional-config '{
    "multistream_overlap_shared_expert": false,
    "scheduler_config": {"recompute_scheduler_enable": true},
    "enable_shared_expert_dp": true,
    "enable_flashcomm1": false,
    "enable_fused_mc2": 2,
    "finegrained_tp_config": {"qkv_iproj_tensor_parallel_size":8,"oproj_tensor_parallel_size":1},
    "ascend_compilation_config": {"enable_npugraph_ex":true,"enable_static_kernel":false,"enable_super_kernel":false}
  }' \
  --kv-transfer-config \
  '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_consumer", "engine_id": "1", "kv_port": "36580"}'
```

**启动 Decode 引擎**：

```bash
python3 launch_online_dp.py \
  --template ./run_d.sh \
  --dp-size 16 \
  --tp-size 1 \
  --dp-address "<DECODE_NODE_IP>" \
  --vllm-start-port 9900
```

**启动 Proxy** - 所有端点健康后执行：

```bash
#!/usr/bin/env bash

P_IP="${P_IP:-<PREFILL_NODE_IP>}"
P_N=${P_N:-1}
P_PORT0=${P_PORT0:-9081}
D_IP="${D_IP:-<DECODE_NODE_IP>}"
D_N=${D_N:-16}
D_PORT0=${D_PORT0:-9900}

unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
  --host 0.0.0.0 \
  --port 8081 \
  --prefiller-hosts $(printf "$P_IP %.0s" $(seq 1 "$P_N")) \
  --prefiller-ports $(seq "$P_PORT0" $((P_PORT0 + P_N - 1))) \
  --decoder-hosts $(printf "$D_IP %.0s" $(seq 1 "$D_N")) \
  --decoder-ports $(seq "$D_PORT0" $((D_PORT0 + D_N - 1)))
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8081` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

单个 950DT 节点，TP8。在**容器内**执行。

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

export VLLM_USE_V2_MODEL_RUNNER=0
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 7800 \
  --data-parallel-size 1 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --seed 1024 \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --served-model-name glm \
  --max-num-seqs 32 \
  --max-model-len 132096 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --gpu-memory-utilization 0.9 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [1,2,4,8,16,32,64,96,128]}' \
  --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

### 4.2 PD 分离（PD Disaggregation）

两个 950DT 节点，1P1D：Prefill DP1/TP8、Decode DP8/TP1。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 模板** - 在 Prefill 节点保存为 `run_dp_template.sh`：

```bash
#!/usr/bin/env bash

local_ip="<P0_IP>"
nic_name="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=3072
export HCCL_OP_EXPANSION_MODE="AIV"
export ASCEND_RT_VISIBLE_DEVICES=$1
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port $2 \
  --data-parallel-size $3 \
  --data-parallel-rank $4 \
  --data-parallel-address $5 \
  --data-parallel-rpc-port $6 \
  --tensor-parallel-size $7 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --kv-cache-dtype fp8 \
  --max-num-seqs 256 \
  --max-model-len 133120 \
  --max-num-batched-tokens 24576 \
  --trust-remote-code \
  --quantization ascend \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --gpu-memory-utilization 0.9 \
  --compilation-config '{"cudagraph_capture_sizes":[1, 2, 4, 8, 16, 32, 64, 128, 256, 512]}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
  --additional-config '{
    "enable_cpu_binding": true,
    "enable_flashcomm1": true,
    "enable_dsa_cp": true,
    "enable_fused_mc2": 0,
    "enable_shared_expert_dp": true,
    "multistream_overlap_shared_expert": true
  }' \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30100",
            "kv_connector_extra_config": {
              "prefill": {
                "dp_size": 1,
                "tp_size": 8
              },
              "decode": {
                "dp_size": 8,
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
  }'
```

**Decode 模板** - 在 Decode 节点保存为 `run_dp_template.sh`：

```bash
#!/usr/bin/env bash

local_ip="<D0_IP>"
nic_name="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE="AIV"
export ASCEND_RT_VISIBLE_DEVICES=$1

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port $2 \
  --data-parallel-size $3 \
  --data-parallel-rank $4 \
  --data-parallel-address $5 \
  --data-parallel-rpc-port $6 \
  --tensor-parallel-size $7 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --kv-cache-dtype fp8 \
  --max-num-seqs 30 \
  --max-model-len 133120 \
  --max-num-batched-tokens 120 \
  --trust-remote-code \
  --quantization ascend \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --gpu-memory-utilization 0.95 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
  --additional-config '{
    "enable_shared_expert_dp": true,
    "multistream_overlap_shared_expert": true,
    "recompute_scheduler_enable": true
  }' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "1",
    "kv_port": "30800",
    "kv_connector_extra_config": {
      "prefill": {"dp_size": 1, "tp_size": 8},
      "decode": {"dp_size": 8, "tp_size": 1}
    }
  }'
```

**启动引擎** - 先在 Prefill 节点执行，再在 Decode 节点执行：

```bash
P0_IP="<P0_IP>"
python launch_online_dp.py --template ./run_dp_template.sh \
    --dp-size 1 --tp-size 8 --dp-size-local 1 \
    --dp-rank-start 0 --dp-address "$P0_IP" --dp-rpc-port 12325 \
    --vllm-start-port 8000
```

```bash
D0_IP="<D0_IP>"
python launch_online_dp.py --template ./run_dp_template.sh \
    --dp-size 8 --tp-size 1 --dp-size-local 8 \
    --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 12325 \
    --vllm-start-port 8000
```

**启动 Proxy** - 所有端点健康后执行：

```bash
P0_IP="<P0_IP>"
D0_IP="<D0_IP>"

python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 8000 \
    --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
    --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
        "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
    --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8000` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.32.0rc1" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

单个 950DT 节点，TP8。在**容器内**执行。

```bash
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 7800 \
  --data-parallel-size 1 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --seed 1024 \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --served-model-name glm \
  --max-num-seqs 32 \
  --max-model-len 133120 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

### 4.2 PD 分离（PD Disaggregation）

两个 950DT 节点，1P1D：Prefill TP1/PCP8/DP1、Decode TP1/PCP1/DP8。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 模板** - 在 Prefill 节点保存为 `run_dp_template.sh`：

```bash
#!/usr/bin/env bash

local_ip="<P0_IP>"
nic_name="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=2048
export HCCL_OP_EXPANSION_MODE="AIV"
export ASCEND_RT_VISIBLE_DEVICES="$1"
export PYTHONHASHSEED=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
  --allowed-local-media-path / \
  --host 0.0.0.0 \
  --port $2 \
  --data-parallel-size $3 \
  --data-parallel-rank $4 \
  --data-parallel-address $5 \
  --data-parallel-rpc-port $6 \
  --tensor-parallel-size $7 \
  --prefill-context-parallel-size $8 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --max-num-seqs 128 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 32768 \
  --trust-remote-code \
  --quantization ascend \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"video": 0}' \
  --gpu-memory-utilization 0.95 \
  --enforce-eager \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
  --additional-config '{
    "enable_cpu_binding": true,
    "enable_flashcomm1": false,
    "enable_fused_mc2": 0,
    "enable_shared_expert_dp": false,
    "multistream_overlap_shared_expert": false
  }' \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30000",
            "kv_connector_extra_config": {
              "prefill": {
                "dp_size": 1,
                "tp_size": 1,
                "pcp_size": 8
              },
              "decode": {
                "dp_size": 8,
                "tp_size": 1,
                "pcp_size": 1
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
  }'
```

**Decode 模板** - 在 Decode 节点保存为 `run_dp_template.sh`：

```bash
#!/usr/bin/env bash

local_ip="<D0_IP>"
nic_name="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE="AIV"
export ASCEND_RT_VISIBLE_DEVICES="$1"
export PYTHONHASHSEED=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

vllm serve "$MODEL_PATH" \
  --allowed-local-media-path / \
  --host 0.0.0.0 \
  --port $2 \
  --data-parallel-size $3 \
  --data-parallel-rank $4 \
  --data-parallel-address $5 \
  --data-parallel-rpc-port $6 \
  --tensor-parallel-size $7 \
  --prefill-context-parallel-size $8 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --max-num-seqs 60 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 360 \
  --trust-remote-code \
  --quantization ascend \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"video": 0}' \
  --gpu-memory-utilization 0.95 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
  --additional-config '{
    "enable_fused_mc2": 2,
    "multistream_overlap_shared_expert": true,
    "scheduler_config": {"recompute_scheduler_enable": true},
    "ascend_compilation_config": {
      "enable_npugraph_ex": true,
      "enable_static_kernel": false,
      "enable_super_kernel": false
    }
  }' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "1",
    "kv_port": "30800",
    "kv_connector_extra_config": {
      "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
      "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1},
      "use_ascend_direct": true
    }
  }'
```

**启动引擎** - 先在 Prefill 节点执行，再在 Decode 节点执行：

```bash
P0_IP="<P0_IP>"
python launch_online_dp.py --template ./run_dp_template.sh \
    --dp-size 1 --tp-size 1 --pcp-size 8 --dp-size-local 1 \
    --dp-rank-start 0 --dp-address "$P0_IP" --dp-rpc-port 12325 \
    --vllm-start-port 8000
```

```bash
D0_IP="<D0_IP>"
python launch_online_dp.py --template ./run_dp_template.sh \
    --dp-size 8 --tp-size 1 --dp-size-local 8 \
    --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 12325 \
    --vllm-start-port 8000
```

**启动 Proxy** - 所有端点健康后执行：

```bash
P0_IP="<P0_IP>"
D0_IP="<D0_IP>"

python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 8000 \
    --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
    --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
        "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
    --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8000` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
| `kv_connector_extra_config.connectors[1].kv_connector` | 选择 `UCMConnector`。 |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | 指定 Connector 模块：`ucm.integration.vllm.ucm_connector`。 |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` 同时启用缓存加载和保存。 |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_config_example.yaml`。 |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1,0.35.0rc1" markdown>

以下命令均按该版本的官方 GLM-5.3-Flash 教程编写，UCM 只额外加入 `ENABLE_UCM_PATCH` 环境变量与 `--kv-transfer-config` 配置块。4.1 为非分离部署，4.2 为 PD 分离（UCM 只接在 Prefill 侧）。

### 4.1 PD 混合（Mixed Prefill/Decode）

单个 950DT 节点，TP8。在**容器内**执行。

```bash
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
export VLLM_USE_V2_MODEL_RUNNER=1
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=1024
export HCCL_OP_EXPANSION_MODE="AIV"

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 7800 \
  --data-parallel-size 1 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --seed 1024 \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --served-model-name glm \
  --max-num-seqs 32 \
  --max-model-len 133120 \
  --max-num-batched-tokens 8192 \
  --trust-remote-code \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --enable-auto-tool-choice \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
    --kv-transfer-config '{
        "kv_connector": "UCMConnector",
        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
          "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
        }
    }'
```

### 4.2 PD 分离（PD Disaggregation）

两个 950DT 节点，1P1D：Prefill TP1/PCP8/DP1、Decode TP1/PCP1/DP8。UCM 仅在 **Prefill** 模板里通过 `MultiConnector` 与 `MooncakeConnectorV2` 串联；Decode 模板、`launch_online_dp.py` 启动命令与 Proxy 与官方完全一致。

**Prefill 模板** - 在 Prefill 节点保存为 `run_dp_template.sh`：

```bash
#!/usr/bin/env bash

local_ip="<P0_IP>"
nic_name="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=3072
export HCCL_OP_EXPANSION_MODE="AIV"
export ASCEND_RT_VISIBLE_DEVICES="$1"
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port $2 \
  --data-parallel-size $3 \
  --data-parallel-rank $4 \
  --data-parallel-address $5 \
  --data-parallel-rpc-port $6 \
  --tensor-parallel-size $7 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --max-num-seqs 32 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 32768 \
  --trust-remote-code \
  --quantization ascend \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 7, "video": 0}' \
  --gpu-memory-utilization 0.95 \
  --enforce-eager \
  --use-replayssm \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
  --additional-config '{
    "enable_cpu_binding": true,
    "enable_flashcomm1": true,
    "enable_fused_mc2": 2,
    "enable_shared_expert_dp": true
  }' \
  --kv-transfer-config '{
      "kv_connector": "MultiConnector",
      "kv_role": "kv_producer",
      "engine_id": "0",
      "kv_connector_extra_config": {
        "connectors": [
          {
            "kv_connector": "MooncakeConnectorV2",
            "kv_role": "kv_producer",
            "engine_id": "0",
            "kv_port": "30100",
            "kv_connector_extra_config": {
              "prefill": {
                "dp_size": 1,
                "tp_size": 1,
                "pcp_size": 8
              },
              "decode": {
                "dp_size": 8,
                "tp_size": 1,
                "pcp_size": 1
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
  }'
```

**Decode 模板** - 在 Decode 节点保存为 `run_dp_template.sh`：

```bash
#!/usr/bin/env bash

local_ip="<D0_IP>"
nic_name="<NETWORK_INTERFACE>"
MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8

export VLLM_USE_V2_MODEL_RUNNER=1
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_BUFFSIZE=2048
export HCCL_OP_EXPANSION_MODE="AIV"
export ASCEND_RT_VISIBLE_DEVICES="$1"

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port $2 \
  --data-parallel-size $3 \
  --data-parallel-rank $4 \
  --data-parallel-address $5 \
  --data-parallel-rpc-port $6 \
  --tensor-parallel-size $7 \
  --prefill-context-parallel-size 1 \
  --enable-expert-parallel \
  --seed 1024 \
  --served-model-name glm \
  --safetensors-load-strategy prefetch \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --max-num-seqs 60 \
  --max-model-len 1048576 \
  --max-num-batched-tokens 360 \
  --trust-remote-code \
  --quantization ascend \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 7, "video": 0}' \
  --gpu-memory-utilization 0.95 \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --use-replayssm \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp"}' \
  --additional-config '{
    "enable_fused_mc2": 0,
    "multistream_overlap_shared_expert": true,
    "scheduler_config": {"recompute_scheduler_enable": true},
    "ascend_compilation_config": {
      "enable_npugraph_ex": true,
      "enable_static_kernel": false,
      "enable_super_kernel": false
    }
  }' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "1",
    "kv_port": "30800",
    "kv_connector_extra_config": {
      "prefill": {"dp_size": 1, "tp_size": 1, "pcp_size": 8},
      "decode": {"dp_size": 8, "tp_size": 1, "pcp_size": 1}
    }
  }'
```

**启动引擎** - 先在 Prefill 节点执行，再在 Decode 节点执行：

```bash
P0_IP="<P0_IP>"
python3 launch_online_dp.py --template ./run_dp_template.sh \
    --dp-size 1 --tp-size 1 --pcp-size 8 --dp-size-local 1 \
    --dp-rank-start 0 --dp-address "$P0_IP" --dp-rpc-port 12325 \
    --vllm-start-port 8000
```

```bash
D0_IP="<D0_IP>"
python3 launch_online_dp.py --template ./run_dp_template.sh \
    --dp-size 8 --tp-size 1 --dp-size-local 8 \
    --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 12325 \
    --vllm-start-port 8000
```

**启动 Proxy** - 所有端点健康后执行：

```bash
P0_IP="<P0_IP>"
D0_IP="<D0_IP>"

python3 /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 8000 \
    --prefiller-hosts "$P0_IP" --prefiller-ports 8000 \
    --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
        "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
    --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007
```

Prefill 侧通过 `MultiConnector` 将 `UCMConnector` 与 `MooncakeConnectorV2` 串联，Decode 侧不感知 UCM。4.2 的请求统一走 `<PROXY_IP>:8000` 的代理。

| 字段 | 作用 |
| --- | --- |
| `kv_connector` | Prefill 侧选择 `MultiConnector`；Decode 侧保持 `MooncakeConnectorV2`。 |
| `kv_connector_extra_config.connectors[0]` | 官方 `MooncakeConnectorV2` 生产者条目，保持不变。 |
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
export UCM_LOG_PATH=/data/ucm/GLM-5.3-Flash/log
export UC_LOGGER_LEVEL=info
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_SERVER_DEV_MODE=1

KVT='{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.ucm_connector","kv_role":"kv_both","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"}}'

vllm serve /mnt/model/GLM-5.3-Flash \
  --host 0.0.0.0 --port 9000 \
  --served-model-name zai-org/GLM-5.3-Flash \
  --tensor-parallel-size 8 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --no-enable-flashinfer-autotune \
  --limit-mm-per-prompt '{"image": 0, "video": 0}' \
  --language-model-only \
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

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1,0.35.0rc1" markdown>

服务就绪后，在**第二个宿主机终端**执行。4.1 用节点 API（`<NODE_IP>:7800`），4.2 用 Proxy（`<PROXY_IP>:8081`）：

```bash
# 4.1: <NODE_IP>:7800    4.2: <PROXY_IP>:8081
export SERVICE_URL="http://<HOST>:<PORT>"

curl --fail "$SERVICE_URL/v1/models"

curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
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

返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a3" markdown>

服务就绪后，在**第二个宿主机终端**执行。4.1 用节点 API（`<NODE_IP>:7800`），4.2 用 Proxy（`<PROXY_IP>:8081`）：

```bash
# 4.1: <NODE_IP>:7800    4.2: <PROXY_IP>:8081
export SERVICE_URL="http://<HOST>:<PORT>"

curl --fail "$SERVICE_URL/v1/models"

curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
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

返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a5" markdown>

服务就绪后，在**第二个宿主机终端**执行。4.1 用节点 API（`<NODE_IP>:7800`），4.2 用 Proxy（`<PROXY_IP>:8000`）：

```bash
# 4.1: <NODE_IP>:7800    4.2: <PROXY_IP>:8000
export SERVICE_URL="http://<HOST>:<PORT>"

curl --fail "$SERVICE_URL/v1/models"

curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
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

返回 HTTP 200，模型列表包含 `glm`，且响应中带有 `choices` 字段。

</div>

<div class="ucm-variant" data-device="h100" markdown>

服务就绪后，打开**第二个宿主机终端**：

```bash
curl --fail http://127.0.0.1:9000/health
curl --fail http://127.0.0.1:9000/v1/models

curl --fail-with-body http://127.0.0.1:9000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "zai-org/GLM-5.3-Flash",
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

预期返回 HTTP 200，模型列表包含 `zai-org/GLM-5.3-Flash`，Chat Completions 响应包含 `choices` 字段。

</div>
