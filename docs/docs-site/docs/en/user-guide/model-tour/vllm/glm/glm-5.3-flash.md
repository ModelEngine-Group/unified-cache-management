# GLM-5.3-Flash

!!! info "Document Baseline"
    - **UCM Version**: `v0.11.0`
    - **Inference Engine**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.30.0`, `0.32.0rc1`, `0.34.0rc1`, `0.35.0rc1`) · vLLM (`0.33.0`, `0.34.0`, `0.35.0`)</span>

## Overview

Select your target hardware and inference engine version below. On Atlas 800 A2, `0.30.0`, `0.32.0rc1`, `0.34.0rc1`, and `0.35.0rc1` deploy `GLM-5.3-Flash-w8a8` across two nodes (DP2/TP8).

| Hardware | Engine Image Version | Checkpoint / Quantization |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1 / 0.35.0rc1` | [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) |
| A3 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1` | [GLM-5.3-Flash-w8a8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8) |
| A5 | `vLLM-Ascend 0.30.0 / 0.32.0rc1 / 0.34.0rc1 / 0.35.0rc1` | [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) |
| H100 | `vLLM 0.33.0 / 0.34.0 / 0.35.0` | `GLM-5.3-Flash` |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a2", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1", "0.35.0rc1"]}, {"device": "a3", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1"]}, {"device": "a5", "versions": ["0.30.0", "0.32.0rc1", "0.34.0rc1", "0.35.0rc1"]}, {"device": "h100", "versions": ["0.33.0", "0.34.0", "0.35.0"]}]'></div>

## 1. Supported Features & Restrictions

<div class="ucm-variant" data-device="a2" data-version="0.30.0" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.30.0** will be documented here.*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.32.0rc1" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.32.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

*TBD — Supported features and restrictions for **A2 / vLLM-Ascend 0.35.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a3" data-version="0.30.0" markdown>

*TBD — Supported features and restrictions for **A3 / vLLM-Ascend 0.30.0** will be documented here.*

</div>

<div class="ucm-variant" data-device="a3" data-version="0.32.0rc1" markdown>

*TBD — Supported features and restrictions for **A3 / vLLM-Ascend 0.32.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A3 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

*TBD — Supported features and restrictions for **A5 / vLLM-Ascend 0.30.0** will be documented here.*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.32.0rc1" markdown>

*TBD — Supported features and restrictions for **A5 / vLLM-Ascend 0.32.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

*TBD — Supported features and restrictions for **A5 / vLLM-Ascend 0.34.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

*TBD — Supported features and restrictions for **A5 / vLLM-Ascend 0.35.0rc1** will be documented here.*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.33.0" markdown>

*TBD — Supported features and restrictions for **H100 / vLLM 0.33.0** will be documented here.*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.34.0" markdown>

*TBD — Supported features and restrictions for **H100 / vLLM 0.34.0** will be documented here.*

</div>

<div class="ucm-variant" data-device="h100" data-version="0.35.0" markdown>

*TBD — Supported features and restrictions for **H100 / vLLM 0.35.0** will be documented here.*

</div>

## 2. Start the Docker Container

<div class="ucm-variant" data-device="a2" data-version="0.30.0" markdown>

Official tutorial: [vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and copy the A2-compatible **UCM image** reference for vLLM-Ascend 0.30.0 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node** (2 nodes for 4.1, 4 nodes for 4.2):

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<full A2 UCM image reference from Quickstart>'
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

Official tutorial: [vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and copy the A2-compatible **UCM image** reference for vLLM-Ascend 0.32.0rc1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node** (2 nodes for 4.1, 4 nodes for 4.2):

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<full A2 UCM image reference from Quickstart>'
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

Official tutorial: [vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and copy the A2-compatible **UCM image** reference for vLLM-Ascend 0.34.0rc1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node** (2 nodes for 4.1, 4 nodes for 4.2):

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<full A2 UCM image reference from Quickstart>'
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

Official tutorial: [vLLM-Ascend 0.35.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and copy the A2-compatible **UCM image** reference for vLLM-Ascend 0.35.0rc1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node** (2 nodes for 4.1, 4 nodes for 4.2):

```bash
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export IMAGE='<full A2 UCM image reference from Quickstart>'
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

Official tutorial: [vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and copy the A3-compatible **UCM image** reference for vLLM-Ascend 0.30.0 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host** of every node (1 node for 4.1, 2 nodes for 4.2):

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

Official tutorial: [vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and copy the A3-compatible **UCM image** reference for vLLM-Ascend 0.32.0rc1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host** of every node (1 node for 4.1, 2 nodes for 4.2):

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

Official tutorial: [vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and copy the A3-compatible **UCM image** reference for vLLM-Ascend 0.34.0rc1 from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on the **host** of every node (1 node for 4.1, 2 nodes for 4.2):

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

Deploy [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

Official tutorial: [vLLM-Ascend 0.30.0 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and `IMAGE` to the A5 UCM image reference for vLLM-Ascend v0.30.0.

For mixed Prefill/Decode (4.1), run the following commands on one host. For PD disaggregation (4.2), run them on both the Prefill and Decode hosts.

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

This command requires [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime) on the host. It reads `ASCEND_VISIBLE_DEVICES`, mounts the driver and binds the selected devices to the container, so no `/dev/davinci*` device is mapped manually.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.32.0rc1" markdown>

Deploy [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

Official tutorial: [vLLM-Ascend 0.32.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and `IMAGE` to the A5 UCM image reference for vLLM-Ascend v0.32.0rc1.

For mixed Prefill/Decode (4.1), run the following commands on one host. For PD disaggregation (4.2), run them on both the Prefill and Decode hosts.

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

This command requires [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime) on the host. It reads `ASCEND_VISIBLE_DEVICES`, mounts the driver and binds the selected devices to the container, so no `/dev/davinci*` device is mapped manually.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

Deploy [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

Official tutorial: [vLLM-Ascend 0.34.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and `IMAGE` to the A5 UCM image reference for vLLM-Ascend v0.34.0rc1.

For mixed Prefill/Decode (4.1), run the following commands on one host. For PD disaggregation (4.2), run them on both the Prefill and Decode hosts.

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

This command requires [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime) on the host. It reads `ASCEND_VISIBLE_DEVICES`, mounts the driver and binds the selected devices to the container, so no `/dev/davinci*` device is mapped manually.

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

Deploy [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) with UCM on vLLM-Ascend using a prebuilt Docker image on Ascend 950DT.

Official tutorial: [vLLM-Ascend 0.35.0rc1 GLM-5.3-Flash](https://docs.vllm.ai/projects/ascend/en/v0.35.0rc/tutorials/models/GLM5.3-Flash.html)

Set `MODEL_PATH` to the local model directory and `IMAGE` to the A5 UCM image reference for vLLM-Ascend v0.35.0rc1.

For mixed Prefill/Decode (4.1), run the following commands on one host. For PD disaggregation (4.2), run them on both the Prefill and Decode hosts.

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

This command requires [Ascend Docker Runtime](https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html#installation-ascend-docker-runtime) on the host. It reads `ASCEND_VISIBLE_DEVICES`, mounts the driver and binds the selected devices to the container, so no `/dev/davinci*` device is mapped manually.

</div>

<div class="ucm-variant" data-device="h100" markdown>

Deploy `GLM-5.3-Flash` with UCM on vLLM using a prebuilt Docker image on 8 × NVIDIA H100 80GB.

Set `MODEL_PATH` to the local model directory and copy a CUDA **UCM image** reference supporting this model and H100 from [Quickstart](../../../quick_start/index.md#vllm) into `IMAGE`. Run on the **host**:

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

## 3. Configure UCM

<div class="ucm-variant" data-device="a3,a5" markdown>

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

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1,0.35.0rc1" markdown>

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

!!! note "Size `posix_capacity_gb` to your actual filesystem"
    `posix_capacity_gb` must fit inside the available POSIX filesystem while remaining large enough for UCM garbage collection. The example value `10240` GiB assumes that much actual usable space—do not copy it verbatim onto a smaller disk.

For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

</div>

<div class="ucm-variant" data-device="h100" markdown>

Run **inside the container** to create `/workspace/ucm_config_example.yaml`:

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

- `Cache|Posix` transfers KV data through host memory and persists it under `/data/ucm/GLM-5.3-Flash/cache`.
- `posix_capacity_gb: 10240` sets the UCM-visible filesystem capacity in GiB; garbage collection starts when estimated KV cache usage reaches about 70% of it.
- `posix_io_engine: "psync"` selects synchronous I/O; `posix_data_trans_concurrency: 128` limits concurrent Posix transfer tasks.

For parameter definitions, see [Configuration Parameters](../../../../reference/config-parameters.md).

</div>

## 4. Launch the Service

<div class="ucm-variant" data-device="a2" data-version="0.30.0" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Two A2 nodes with DP2 across the nodes (one DP rank per node, TP8 inside each node). Run **inside the container** on **every node**; node 1 starts headless with `--data-parallel-start-rank 1`.

Node 0 (API server):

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

Node 1 starts headless with `--data-parallel-start-rank 1`:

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

### 4.2 PD Disaggregation

Four A2 nodes: Prefill P0/P1 (DP2/TP8) and Decode D0/D1 (DP8/TP2). UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Common Prefill template** - save as `run_p.sh` on P0 and P1:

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

**P0 wrapper** - save as `run_p0.sh` on P0:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE0_IP>"
export NIC_NAME="<PREFILL_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--api-server-count 1"
exec bash ./run_p.sh "$@"
```

**P1 wrapper** - save as `run_p1.sh` on P1:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE1_IP>"
export NIC_NAME="<PREFILL_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
exec bash ./run_p.sh "$@"
```

**Start the two Prefill ranks**:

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

**Common Decode template** - save as `run_d.sh` on D0 and D1:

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

**D0 wrapper** - save as `run_d0.sh` on D0:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE0_IP>"
export NIC_NAME="<DECODE_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**D1 wrapper** - save as `run_d1.sh` on D1:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE1_IP>"
export NIC_NAME="<DECODE_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**Start the Decode ranks**:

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

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8081`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a2" data-version="0.32.0rc1" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Two A2 nodes with DP2 across the nodes (one DP rank per node, TP8 inside each node). Run **inside the container** on **every node**; node 1 starts headless with `--data-parallel-start-rank 1`.

Node 0 (API server):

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

Node 1 starts headless with `--data-parallel-start-rank 1`:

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

### 4.2 PD Disaggregation

Four A2 nodes: Prefill P0/P1 (DP2/TP1/PCP8) and Decode D0/D1 (DP8/TP2). UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Common Prefill template** - save as `run_p.sh` on P0 and P1:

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

**P0 wrapper** - save as `run_p0.sh` on P0:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE0_IP>"
export NIC_NAME="<PREFILL_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--api-server-count 1"
exec bash ./run_p.sh "$@"
```

**P1 wrapper** - save as `run_p1.sh` on P1:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE1_IP>"
export NIC_NAME="<PREFILL_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
exec bash ./run_p.sh "$@"
```

**Start the two Prefill ranks**:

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

**Common Decode template** - save as `run_d.sh` on D0 and D1:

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

**D0 wrapper** - save as `run_d0.sh` on D0:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE0_IP>"
export NIC_NAME="<DECODE_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**D1 wrapper** - save as `run_d1.sh` on D1:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE1_IP>"
export NIC_NAME="<DECODE_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**Start the Decode ranks**:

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

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8081`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a2" data-version="0.34.0rc1" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Two A2 nodes with DP2 across the nodes (one DP rank per node, TP8 inside each node). Run **inside the container** on **every node**; node 1 starts headless with `--data-parallel-start-rank 1`.

Node 0 (API server):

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

Node 1 starts headless with `--data-parallel-start-rank 1`:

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

### 4.2 PD Disaggregation

Four A2 nodes: Prefill P0/P1 (DP2/TP1/PCP8) and Decode D0/D1 (DP8/TP2). UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Common Prefill template** - save as `run_p.sh` on P0 and P1:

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

**P0 wrapper** - save as `run_p0.sh` on P0:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE0_IP>"
export NIC_NAME="<PREFILL_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--api-server-count 1"
exec bash ./run_p.sh "$@"
```

**P1 wrapper** - save as `run_p1.sh` on P1:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE1_IP>"
export NIC_NAME="<PREFILL_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
exec bash ./run_p.sh "$@"
```

**Start the two Prefill ranks**:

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

**Common Decode template** - save as `run_d.sh` on D0 and D1:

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

**D0 wrapper** - save as `run_d0.sh` on D0:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE0_IP>"
export NIC_NAME="<DECODE_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**D1 wrapper** - save as `run_d1.sh` on D1:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE1_IP>"
export NIC_NAME="<DECODE_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**Start the Decode ranks**:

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

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8081`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a2" data-version="0.35.0rc1" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Two A2 nodes with DP2 across the nodes (one DP rank per node, TP8 inside each node). Run **inside the container** on **every node**; node 1 starts headless with `--data-parallel-start-rank 1`.

Node 0 (API server):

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

Node 1 starts headless with `--data-parallel-start-rank 1`:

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

### 4.2 PD Disaggregation

Four A2 nodes: Prefill P0/P1 (DP2/TP1/PCP8) and Decode D0/D1 (DP8/TP2). UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Common Prefill template** - save as `run_p.sh` on P0 and P1:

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

**P0 wrapper** - save as `run_p0.sh` on P0:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE0_IP>"
export NIC_NAME="<PREFILL_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--api-server-count 1"
exec bash ./run_p.sh "$@"
```

**P1 wrapper** - save as `run_p1.sh` on P1:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<PREFILL_NODE1_IP>"
export NIC_NAME="<PREFILL_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
export SERVER_ROLE_ARGS="--headless --data-parallel-start-rank 1"
exec bash ./run_p.sh "$@"
```

**Start the two Prefill ranks**:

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

**Common Decode template** - save as `run_d.sh` on D0 and D1:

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

**D0 wrapper** - save as `run_d0.sh` on D0:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE0_IP>"
export NIC_NAME="<DECODE_NODE0_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**D1 wrapper** - save as `run_d1.sh` on D1:

```bash
#!/usr/bin/env bash
export LOCAL_IP="<DECODE_NODE1_IP>"
export NIC_NAME="<DECODE_NODE1_NIC>"
export MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8
exec bash ./run_d.sh "$@"
```

**Start the Decode ranks**:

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

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8081`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a3" data-version="0.30.0" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Single A3 node with TP16. Run **inside the container**.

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

### 4.2 PD Disaggregation

Two A3 nodes: Prefill DP2/TP8 and Decode DP4/TP4. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Prefill template** - save as `run_p.sh` on the Prefill node:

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

**Start the Prefill engine**:

```bash
python launch_online_dp.py \
  --template ./run_p.sh \
  --dp-size 2 \
  --tp-size 8 \
  --dp-address "<PREFILL_NODE_IP>" \
  --vllm-start-port 9081
```

**Decode template** - save as `run_d.sh` on the Decode node:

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

**Start the Decode engines**:

```bash
python launch_online_dp.py \
  --template ./run_d.sh \
  --dp-size 4 \
  --tp-size 4 \
  --dp-address "<DECODE_NODE_IP>" \
  --vllm-start-port 9900
```

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8081`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a3" data-version="0.32.0rc1" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Single A3 node with TP16. Run **inside the container**.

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

### 4.2 PD Disaggregation

Two A3 nodes: Prefill DP2/TP1/PCP8 and Decode DP8/TP2. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Prefill template** - save as `run_p.sh` on the Prefill node:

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

**Start the Prefill engine**:

```bash
python launch_online_dp.py \
  --template ./run_p.sh \
  --dp-size 2 \
  --tp-size 1 \
  --pcp-size 8 \
  --dp-address "<PREFILL_NODE_IP>" \
  --vllm-start-port 9081
```

**Decode template** - save as `run_d.sh` on the Decode node:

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

**Start the Decode engines**:

```bash
python launch_online_dp.py \
  --template ./run_d.sh \
  --dp-size 8 \
  --tp-size 2 \
  --dp-address "<DECODE_NODE_IP>" \
  --vllm-start-port 9900
```

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8081`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a3" data-version="0.34.0rc1" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Single A3 node with TP16. Run **inside the container**.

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

### 4.2 PD Disaggregation

Two A3 nodes: Prefill DP1/TP1/PCP16 and Decode DP16/TP1. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Prefill template** - save as `run_p.sh` on the Prefill node:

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

**Start the Prefill engine**:

```bash
python3 launch_online_dp.py \
  --template ./run_p.sh \
  --dp-size 1 \
  --tp-size 1 \
  --pcp-size 16 \
  --dp-address "<PREFILL_NODE_IP>" \
  --vllm-start-port 9081
```

**Decode template** - save as `run_d.sh` on the Decode node:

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

**Start the Decode engines**:

```bash
python3 launch_online_dp.py \
  --template ./run_d.sh \
  --dp-size 16 \
  --tp-size 1 \
  --dp-address "<DECODE_NODE_IP>" \
  --vllm-start-port 9900
```

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8081`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Single 950DT node with TP8. Run **inside the container**.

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

### 4.2 PD Disaggregation

Two 950DT nodes, 1P1D: Prefill DP1/TP8 and Decode DP8/TP1. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Prefill template** - save as `run_dp_template.sh` on the Prefill node:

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

**Decode template** - save as `run_dp_template.sh` on the Decode node:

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

**Start the engines** - run on the Prefill node, then on the Decode node:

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

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8000`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.32.0rc1" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Single 950DT node with TP8. Run **inside the container**.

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

### 4.2 PD Disaggregation

Two 950DT nodes, 1P1D: Prefill TP1/PCP8/DP1 and Decode TP1/PCP1/DP8. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Prefill template** - save as `run_dp_template.sh` on the Prefill node:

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

**Decode template** - save as `run_dp_template.sh` on the Decode node:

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

**Start the engines** - run on the Prefill node, then on the Decode node:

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

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8000`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1,0.35.0rc1" markdown>

The commands below follow the official GLM-5.3-Flash tutorial of that version; UCM only adds the `ENABLE_UCM_PATCH` variables and the `--kv-transfer-config` block. 4.1 is the non-disaggregated deployment, 4.2 is PD disaggregation with UCM chained on the Prefill side only.

### 4.1 Mixed Prefill/Decode

Single 950DT node with TP8. Run **inside the container**.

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

### 4.2 PD Disaggregation

Two 950DT nodes, 1P1D: Prefill TP1/PCP8/DP1 and Decode TP1/PCP1/DP8. UCM is chained into `MultiConnector` next to `MooncakeConnectorV2` on the **Prefill** template only; the Decode template, the `launch_online_dp.py` calls and the proxy stay exactly as the official ones.

**Prefill template** - save as `run_dp_template.sh` on the Prefill node:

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

**Decode template** - save as `run_dp_template.sh` on the Decode node:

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

**Start the engines** - run on the Prefill node, then on the Decode node:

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

**Start the proxy** - once every endpoint is healthy:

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

The Prefill `kv-transfer-config` chains `UCMConnector` with `MooncakeConnectorV2` through `MultiConnector`; the Decode side stays unaware of UCM. In 4.2 requests go through the proxy at `<PROXY_IP>:8000`.

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `MultiConnector` on Prefill; Decode keeps `MooncakeConnectorV2`. |
| `kv_connector_extra_config.connectors[0]` | The official `MooncakeConnectorV2` producer entry, unchanged. |
| `kv_connector_extra_config.connectors[1].kv_connector` | Selects `UCMConnector`. |
| `kv_connector_extra_config.connectors[1].kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_connector_extra_config.connectors[1].kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.connectors[1].kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

<div class="ucm-variant" data-device="h100" markdown>

Run **inside the container**:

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

`--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

| Field | Purpose |
| --- | --- |
| `kv_connector` | Selects `UCMConnector`. |
| `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
| `kv_role` | `kv_both` enables both cache loading and saving. |
| `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

</div>

## 5. Call the API

<div class="ucm-variant" data-device="a2" data-version="0.30.0,0.32.0rc1,0.34.0rc1,0.35.0rc1" markdown>

Once the service is ready, open a **second host terminal**. For 4.1 use the node API (`<NODE_IP>:7800`); for 4.2 use the proxy (`<PROXY_IP>:8081`):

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

Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

</div>

<div class="ucm-variant" data-device="a3" markdown>

Once the service is ready, open a **second host terminal**. For 4.1 use the node API (`<NODE_IP>:7800`); for 4.2 use the proxy (`<PROXY_IP>:8081`):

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

Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

</div>

<div class="ucm-variant" data-device="a5" markdown>

Once the service is ready, open a **second host terminal**. For 4.1 use the node API (`<NODE_IP>:7800`); for 4.2 use the proxy (`<PROXY_IP>:8000`):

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

Expect HTTP 200, `glm` in the model list, and a chat completion response containing the `choices` field.

</div>

<div class="ucm-variant" data-device="h100" markdown>

Once the service is ready, open a **second host terminal**:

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

Expect HTTP 200, `zai-org/GLM-5.3-Flash` in the model list, and a chat completion response containing the `choices` field.

</div>
