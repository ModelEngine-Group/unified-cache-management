# GLM-5.3

!!! info "文档基线"
    - **UCM 版本**: `v0.11.0`
    - **推理引擎**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`0.32.0rc1`, `0.34.0rc1`, `0.30.0`, `0.35.0rc1`) · vLLM (`0.33.0`, `0.34.0`, `0.35.0`)</span>

## 概览

| 硬件平台 | 推理引擎镜像版本 | 权重 / 量化版本 |
| --- | --- | --- |
| A2 | `vLLM-Ascend 0.32.0rc1 / 0.34.0rc1` | [GLM-5.3-w8a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8) |
| A5 | `vLLM-Ascend 0.30.0 / 0.34.0rc1` | `GLM-5.3-W8A8C8-mxfp8` |
| A5 | `vLLM-Ascend 0.35.0rc1` | `GLM-5.3-w4a4c8-mxfp4` |
| H100 | `vLLM 0.33.0 / 0.34.0 / 0.35.0` | `GLM-5.3-W4A8` |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a2", "versions": ["0.32.0rc1", "0.34.0rc1"]}, {"device": "a5", "versions": ["0.30.0", "0.34.0rc1", "0.35.0rc1"]}, {"device": "h100", "versions": ["0.33.0", "0.34.0", "0.35.0"]}]'></div>

## 1. 支持特性与限制

<div class="ucm-variant" data-device="a2" data-version="0.32.0rc1" markdown>

*待补充 — **A2 / vLLM-Ascend 0.32.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a2" data-version="0.34.0rc1" markdown>

*待补充 — **A2 / vLLM-Ascend 0.34.0rc1** 的支持特性与限制将在此补充。*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

- **上下文长度**：1M 长上下文场景（`--max_model_len 1048576`）PD 分离部署（Prefill 为 TP1/PP2/DP1，Decode 为 TP1/DP16）。
- *更多 **A5 / vLLM-Ascend 0.30.0** 支持特性与限制待补充。*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

- **上下文长度**：上下文长度小于 1M 的 2P1D PD 分离部署（`GLM-5.3-W8A8C8-mxfp8`）。
- *更多 **A5 / vLLM-Ascend 0.34.0rc1** 支持特性与限制待补充。*

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

- **部署形态**：单机 8 卡 TP8 + EP（`GLM-5.3-w4a4c8-mxfp4`）。
- *更多 **A5 / vLLM-Ascend 0.35.0rc1** 支持特性与限制待补充。*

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

本节在 Atlas 800 A2 上通过 vLLM-Ascend 部署 [GLM-5.3-w8a8c8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-w8a8c8) 并接入 UCM。按[官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html)，该权重需四个 A2 节点以 DP4（每节点 1 个 DP rank、节点内 TP8）部署，以下步骤在**每个节点**执行。

将 `MODEL_PATH` 设为本地模型目录，并从[快速开始](../../../quick_start/index.md#vllm-ascend)复制支持该模型的 A2 兼容 **UCM 镜像**引用填入 `IMAGE`。在**每个节点**的宿主机执行：

```bash
export MODEL_PATH=/data/weights/GLM-5.3-w8a8c8
export IMAGE='<A2 UCM 镜像完整引用，来自快速开始>'
export CONTAINER_NAME=glm53w8a8c8-ucm-a2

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
    -v "$MODEL_PATH:/data/weights/GLM-5.3-w8a8c8:ro" \
    -v /data/ucm:/data/ucm \
    -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

在 Ascend A5 上部署 `GLM-5.3-W8A8C8-mxfp8`（PD 分离，1M 长上下文版本）。

使用 vLLM-Ascend 0.30 官方 A5 镜像，在每个节点启动容器（多节点环境逐节点执行，参考 [vLLM-Ascend 官方教程 Installation](https://docs.vllm.ai/projects/ascend/en/v0.30.0/tutorials/models/GLM5.2.html#4-installation)）：

```bash
export IMAGE=quay.io/ascend/vllm-ascend:v0.30.0.post2-a5
export NAME=vllm-ascend

docker run --rm \
--name $NAME \
--net=host \
--shm-size=1g \
--device /dev/davinci0 \
--device /dev/davinci1 \
--device /dev/davinci2 \
--device /dev/davinci3 \
--device /dev/davinci4 \
--device /dev/davinci5 \
--device /dev/davinci6 \
--device /dev/davinci7 \
--device /dev/davinci_manager \
--device /dev/hisi_hdc \
--device /dev/ummu \
--device /dev/uburma \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /etc/ascend_install.info:/etc/ascend_install.info \
-v /etc/hccl_rootinfo.json:/etc/hccl_rootinfo.json \
-v /etc/hixlep/:/etc/hixlep/ \
-v /root/.cache:/root/.cache \
-v /usr/local/sbin:/usr/local/sbin \
-v /usr/local/dcmi:/usr/local/dcmi \
-v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
-v /usr/bin/urma_admin:/usr/bin/urma_admin \
-v /lib/route.conf:/lib/route.conf \
-itd $IMAGE bash
```

Prefill 侧引擎运行 `UCMConnector`，需要带 UCM 的镜像与配置挂载：从[快速开始](../../../quick_start/index.md#vllm-ascend)选择基于 vLLM-Ascend 0.30 的 UCM 镜像替换 `$IMAGE`（或在官方镜像内安装 UCM），并额外挂载 `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` 与 `pd.yaml` 中 `storage_backends` 指向的共享存储目录。Decode 侧不感知 UCM，可直接使用官方镜像。

### 2.1 拓扑

2P1D：两个独立 Prefill 实例 + 一个 Decode 组。每个 Prefill 实例为 PP2 × TP1 × PCP8，跨两个八卡节点——P0/P1 构成第一个实例，P2/P3 构成第二个；P0、P2 暴露 Prefill API，P1、P3 以 `--headless` 运行。Decode 为 DP16 × TP1，跨 D0/D1 两节点，每节点 8 个本地 rank（全局 rank 0–15）。Prefill 使用 1 个 MTP token；Decode 使用 5 个 MTP token、360 token 批预算、每 rank 60 序列。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

在 Ascend A5 上部署 `GLM-5.3-W8A8C8-mxfp8`（PD 分离，上下文长度小于 1M）。

基于 **vLLM-Ascend 0.34rc**，部署 GLM5.2 的 Context Below 1M 场景（`--max-model-len 135000`）。布局、脚本与参数对照 [vLLM-Ascend GLM5.2 官方教程](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#51-context-below-1m)的 2P1D 拓扑。

Context Below 1M 场景使用 vLLM-Ascend 0.34rc 官方 A5 镜像，在每个节点启动容器（参考 [vLLM-Ascend 官方教程 Installation](https://docs.vllm.ai/projects/ascend/en/v0.34.0rc/tutorials/models/GLM5.2.html#4-installation)）。命令依赖宿主机安装的 **Ascend Docker Runtime**（读取 `ASCEND_VISIBLE_DEVICES`，未安装时容器内看不到 NPU）：

```bash
export IMAGE=quay.io/ascend/vllm-ascend:v0.34.0rc1-a5
export NAME=vllm-ascend

docker run --rm \
-e ASCEND_VISIBLE_DEVICES=0-7 \
--name $NAME \
--net=host \
--shm-size=1g \
-v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
-v /etc/hixlep/:/etc/hixlep/ \
-v /root/.cache:/root/.cache \
-v /usr/local/sbin:/usr/local/sbin \
-v /lib/route.conf:/lib/route.conf \
-itd $IMAGE bash
```

Prefill 侧引擎运行 `UCMConnector`，需要带 UCM 的镜像与配置挂载：从[快速开始](../../../quick_start/index.md#vllm-ascend)选择基于 vLLM-Ascend 0.34rc 的 UCM 镜像替换 `$IMAGE`（或在官方镜像内安装 UCM），并额外挂载 `-v /etc/ucm/pd.yaml:/etc/ucm/pd.yaml:ro` 与 `pd.yaml` 中 `storage_backends` 指向的共享存储目录。Decode 侧不感知 UCM，可直接使用官方镜像。

### 2.1 拓扑

2P1D：两个独立 Prefill 实例 + 一个 Decode 组。每个 Prefill 实例为 PP2 × TP1 × PCP8，跨两个八卡节点——P0/P1 构成第一个实例，P2/P3 构成第二个；P0、P2 暴露 Prefill API，P1、P3 以 `--headless` 运行。Decode 为 DP16 × TP1，跨 D0/D1 两节点，每节点 8 个本地 rank（全局 rank 0–15）。Prefill 使用 1 个 MTP token；Decode 使用 5 个 MTP token、360 token 批预算、每 rank 60 序列。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

在单机 8 卡 Ascend A5（950PR 或 950DT）上部署 `GLM-5.3-w4a4c8-mxfp4`，采用 TP8 + EP。服务名为 `glm`。

在安装了 Ascend Docker Runtime 的宿主机上，将 `MODEL_PATH` 设为本地权重目录，将 `IMAGE` 替换为包含 UCM 和 vLLM-Ascend v0.35.0rc1 的 A5 镜像地址。

```bash
export MODEL_PATH=/data/weights/GLM-5.3-w4a4c8-mxfp4
export IMAGE='<A5 UCM image with vLLM-Ascend v0.35.0rc1>'
export CONTAINER_NAME=a5-glm-5-3-w4a4c8-mxfp4-v0350rc1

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
    -v "$MODEL_PATH:/share/models/GLM-5.3-w4a4c8-mxfp4:ro" \
    -v /data/ucm:/data/ucm \
    -e ENABLE_UCM_PATCH=1 \
    -e UCM_LOG_PATH=/data/ucm/log \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

<div class="ucm-variant" data-device="h100" markdown>

本教程使用预构建 Docker 镜像，在 8 × NVIDIA H100 80GB 上通过 vLLM 0.35.0 部署 `GLM-5.3-W4A8` 并接入 UCM。

将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

```bash
export MODEL_PATH=/mnt/model/GLM-5.3-W4A8
export IMAGE='<full CUDA UCM image reference from Quickstart>'
export CONTAINER_NAME=h100-ucm

mkdir -p /data/ucm/GLM-5.3-W4A8/cache /data/ucm/GLM-5.3-W4A8/log
docker pull "$IMAGE"

docker run --rm -it \
    --ulimit nofile=1048576:1048576 \
    --name "$CONTAINER_NAME" \
    --gpus '"device=0,1,2,3,4,5,6,7"' \
    --ipc=host \
    --network=host \
    -v "$MODEL_PATH:/mnt/model/GLM-5.3-W4A8:ro" \
    -v /data/ucm:/data/ucm \
    --workdir /workspace \
    --entrypoint /bin/bash \
    "$IMAGE"
```

</div>

## 3. 配置 UCM

<div class="ucm-variant" data-device="a2" markdown>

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

<div class="ucm-variant" data-device="a5" data-version="0.30.0,0.34.0rc1" markdown>

在**每个 Prefill 节点**的引擎环境保存为 `/etc/ucm/pd.yaml`；Decode 节点不需要此文件。`storage_backends` 指向 Prefill 实例间共享的文件系统——P0–P3 挂同一存储时，任一 Prefill 实例都能复用其他实例写入的前缀块：

```yaml
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/data/ucm/kv-shared"
      posix_capacity_gb: 20480
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 32
use_layerwise: false
```

- `use_layerwise: false` 采用**异步整存取**：KV 以整张量为单位异步加载与保存，而非 layerwise 的逐层搬运。
- `posix_capacity_gb: 20480` 设置共享 L3 容量预算；`psync` 引擎搭配 `posix_data_trans_concurrency: 32` 控制读并发。
- 本方案中 Decode 不读取 UCM 存储，无需 UCM 配置与 `UCM_CONFIG_FILE`。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

在容器内创建配置文件，按缓存盘可用空间调整 `posix_capacity_gb`。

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

</div>

<div class="ucm-variant" data-device="h100" markdown>

在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

```bash
mkdir -p /data/ucm/GLM-5.3-W4A8/cache /data/ucm/GLM-5.3-W4A8/log

cat > /workspace/ucm_config_example.yaml <<'EOF'
ucm_connectors:
  - ucm_connector_name: "UcmPipelineStore"
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: "/data/ucm/GLM-5.3-W4A8/cache"
      posix_capacity_gb: 10240
      posix_io_engine: "psync"
      posix_data_trans_concurrency: 128
EOF
```

- `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/GLM-5.3-W4A8/cache`。
- `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
- `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 128` 限制并发传输任务数。

参数定义见[配置参数](../../../../reference/config-parameters.md)。

</div>

## 4. 启动推理服务

<div class="ucm-variant" data-device="a2" markdown>

服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/GLM5.2.html)。

在**每个节点**的容器内执行：

```bash
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"
node0_ip="<NODE0_IP>"

export MODEL_PATH=/data/weights/GLM-5.3-w8a8c8

export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export VLLM_RPC_TIMEOUT=360000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=120
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ACL_OP_INIT_MODE=1
export CPU_AFFINITY_CONF=1
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \

    --max-model-len 135000 \
    --data-parallel-size 4 \
    --data-parallel-size-local 1 \

    --data-parallel-address "${node0_ip}" \
    --data-parallel-rpc-port 12980 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --reasoning-parser glm47 \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 128 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --gpu-memory-utilization 0.92 \
    --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
    --kv-cache-dtype int8 \
    --attention_config.indexer_kv_dtype int8 \
    --additional-config '{
        "scheduler_config": {"enable_balance_scheduling": true},
        "ascend_compilation_config": {"fuse_muls_add": true},
        "multistream_overlap_shared_expert": true,
        "enable_flashcomm1": true
    }' \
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

Nodes 1-3 additionally start headless with `--data-parallel-start-rank` set to 1, 2 and 3:

```bash
nic_name="<NIC_NAME>"
local_ip="<LOCAL_IP>"
node0_ip="<NODE0_IP>"
# node1: dp_start_rank=1, node2: dp_start_rank=2, node3: dp_start_rank=3
dp_start_rank=1

export MODEL_PATH=/data/weights/GLM-5.3-w8a8c8

export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export VLLM_RPC_TIMEOUT=360000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=120
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export ACL_OP_INIT_MODE=1
export CPU_AFFINITY_CONF=1
export VLLM_ENGINE_READY_TIMEOUT_S=1200
export VLLM_USE_V2_MODEL_RUNNER=1
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/log
export UC_LOGGER_LEVEL=info

vllm serve "$MODEL_PATH" \
    --host 0.0.0.0 \
    --port 7800 \
    --headless \
    --max-model-len 135000 \
    --data-parallel-size 4 \
    --data-parallel-size-local 1 \
    --data-parallel-start-rank ${dp_start_rank} \
    --data-parallel-address "${node0_ip}" \
    --data-parallel-rpc-port 12980 \
    --tensor-parallel-size 8 \
    --enable-expert-parallel \
    --seed 1024 \
    --served-model-name glm \
    --reasoning-parser glm47 \
    --safetensors-load-strategy prefetch \
    --max-num-seqs 128 \
    --max-num-batched-tokens 8192 \
    --trust-remote-code \
    --quantization ascend \
    --gpu-memory-utilization 0.92 \
    --speculative-config '{"num_speculative_tokens": 3, "method": "deepseek_mtp", "enforce_eager": true}' \
    --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
    --kv-cache-dtype int8 \
    --attention_config.indexer_kv_dtype int8 \
    --additional-config '{
        "scheduler_config": {"enable_balance_scheduling": true},
        "ascend_compilation_config": {"fuse_muls_add": true},
        "multistream_overlap_shared_expert": true,
        "enable_flashcomm1": true
    }' \
    --enable-prefix-caching \
    --async-scheduling \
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

<div class="ucm-variant" data-device="a5" data-version="0.30.0" markdown>

### 4.1 Prefill 模板

```bash
# 清除代理环境变量
unset ftp_proxy FTP_PROXY
unset https_proxy HTTPS_PROXY
unset http_proxy HTTP_PROXY
source /root/.bashrc
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
unset ftp_proxy
unset https_proxy
unset http_proxy
unset HCCL_INTRA_ROCE_ENABLE

# 自动获取配置（按节点实际网卡与 IP 填写，或由部署脚本自动获取）
nic_name="<网卡名>"
local_ip="<本机 IP>"

# 以下环境变量无需修改
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export VLLM_HOST_IP=$local_ip

export HCCL_ALGO=level0:fullmesh

export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_BUFFSIZE=1200

export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TASK_QUEUE_ENABLE=1

export ENABLE_UCM_PATCH=1

export VLLM_PP_LAYER_PARTITION="42,36"
export VLLM_USE_FASTOKENS=1

# 缓存禁用
export VLLM_DISABLE_COMPILE_CACHE=1

export VLLM_USE_V2_MODEL_RUNNER=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

vllm serve /data/weights/GLM-5.3 \
  --host 0.0.0.0 \
  --port $2 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --pipeline-parallel-size 2 \
  --distributed-executor-backend mp \
  --master-addr $local_ip \
  --master-port 7060 \
  --nnodes 2 \
  --node-rank 0 \
  --max_model_len 1048576 \
  --max-num-batched-tokens 32768 \
  --served-model-name glm \
  --gpu-memory-utilization 0.9 \
  --max-num-seqs 64 \
  --trust-remote-code \
  --enforce-eager \
  --quantization ascend \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --async-scheduling \
  --enable-prefix-caching \
  --speculative-config '{"num_speculative_tokens": 1,"method": "deepseek_mtp", "enforce_eager":true}' \
  --kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "engine_id": "<dp_rank>",
    "kv_connector_extra_config": {
      "connectors": [
        {
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_producer",
          "kv_port": "30000",
          "kv_connector_extra_config": {
            "use_ascend_direct": true,
            "prefill": { "dp_size": 2, "tp_size": 8 },
            "decode": { "dp_size": 2, "tp_size": 8 }
          }
        },
        {
          "kv_connector": "UCMConnector",
          "kv_role": "kv_both",
          "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
          "kv_connector_extra_config": { "UCM_CONFIG_FILE": "/etc/ucm/pd.yaml" }
        }
      ]
    }
  }' \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --additional_config '{"enable_kvpp": true,"enable_cpu_binding": "True", "multistream_overlap_shared_expert": "True", "recompute_scheduler_enable": "True", "enable_dsa_cp": true, "enable_flashcomm1": true, "enable_fused_mc2": 2}'
```

PP rank 1 节点执行相同命令，将 `--node-rank` 改为 `1`、`--master-addr` 指向 rank 0 节点的 IP，并追加 `--headless`；第二个 Prefill 实例把 MultiConnector 的 `engine_id` 换成 `"1"`。

### 4.2 Decode 模板

```bash
source /root/.bashrc
export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

unset ftp_proxy
unset https_proxy
unset http_proxy
unset HCCL_INTRA_ROCE_ENABLE

# 自动获取配置（按节点实际网卡与 IP 填写，或由部署脚本自动获取）
nic_name="<网卡名>"
local_ip="<本机 IP>"

# 以下环境变量无需修改
export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name
export VLLM_HOST_IP=$local_ip

export HCCL_ALGO=level0:fullmesh

export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=1800
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_BUFFSIZE=900

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export TASK_QUEUE_ENABLE=1

# export DYNAMIC_EPLB="true"
# export EXPERT_MAP_RECORD="true"

export ASCEND_RT_VISIBLE_DEVICES=$1
export VLLM_USE_FASTOKENS=1

# 缓存禁用
export VLLM_DISABLE_COMPILE_CACHE=1

export VLLM_USE_V2_MODEL_RUNNER=0
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

vllm serve /data/weights/GLM-5.3 \
  --host 0.0.0.0 \
  --port $2 \
  --data-parallel-size $3 \
  --data-parallel-rank $4 \
  --data-parallel-address $5 \
  --data-parallel-rpc-port $6 \
  --tensor-parallel-size $7 \
  --max_model_len 1048576 \
  --max-num-batched-tokens 192 \
  --served-model-name glm \
  --gpu-memory-utilization 0.90 \
  --enable-expert-parallel \
  --prefill-context-parallel-size 1 \
  --decode-context-parallel-size 8 \
  --cp-kv-cache-interleave-size 128 \
  --max-num-seqs 32 \
  --trust-remote-code \
  --quantization ascend \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm45 \
  --async-scheduling \
  --no-enable-prefix-caching \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5,"method": "deepseek_mtp", "enforce_eager":true}' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "kv_port": "30300",
    "engine_id": "3",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {
        "dp_size": 1,
        "tp_size": 8,
        "pp_size": 2,
        "pp_layer_partition": "42,36"
      },
      "decode": {
        "dp_size": 2,
        "tp_size": 8
      }
    }
  }' \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --additional-config '{"enable_cpu_binding": "True","ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false, "enable_super_kernel": false}, "recompute_scheduler_enable": "True", "multistream_overlap_shared_expert": "True", "enable_mlapo": true}'
```

启动顺序：先拉起各 Prefill PP rank 与 Decode 实例（`launch_online_dp.py` 以 `$1`–`$7` 位置参数批量启动），再由负载代理注册各实例端点，最后以 `glm` 为模型名发送冒烟请求验证。

### 4.3 启动引擎

在各节点导出节点相关的 `MODEL_PATH`、`LOCAL_IP`、`NIC_NAME` 与共享的 `D0_IP`；Prefill 模板内设置 `PP_MASTER_IP`（P0/P1 用 P0 的 IP，P2/P3 用 P2 的 IP）。每个命令在对应节点独立终端执行：先启动两个 Prefill 实例的全部 4 个 PP rank 与两个 Decode 节点，再等待 API 就绪。

```bash
# Prefill 节点 0/1/2/3（各自终端，按节点放置对应模板）
bash run_dp_template.sh
```

```bash
# Decode 节点 0（全局 rank 0–7）
python launch_online_dp.py --dp-size 16 --tp-size 1 --dp-size-local 8 \
    --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 16600 --vllm-start-port 8000

# Decode 节点 1（全局 rank 8–15）
python launch_online_dp.py --dp-size 16 --tp-size 1 --dp-size-local 8 \
    --dp-rank-start 8 --dp-address "$D0_IP" --dp-rpc-port 16600 --vllm-start-port 8000
```

### 4.4 启动代理

所有 API 就绪后，在独立代理节点（vLLM-Ascend 容器内）启动负载代理。只注册 P0、P2 两个 Prefill 端点——P1、P3 为 headless，不得注册为 API 端点；Decode 需注册全部 16 个端点（每节点端口 8000–8007）：

```bash
P0_IP="<P0_IP>"
P2_IP="<P2_IP>"
D0_IP="<D0_IP>"
D1_IP="<D1_IP>"

python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 8000 \
    --prefiller-hosts "$P0_IP" "$P2_IP" --prefiller-ports 8000 8000 \
    --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
        "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
        "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
        "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
    --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007 \
        8000 8001 8002 8003 8004 8005 8006 8007
```

使用 `glm` 作为模型名向代理发送冒烟请求：

```bash
curl --fail http://127.0.0.1:8000/v1/chat/completions \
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

### 4.5 KV 路径说明

| 字段 | 作用 |
| --- | --- |
| `kv_connector: MultiConnector` | 仅 Prefill 侧：组合多个子 connector。 |
| 子项 `MooncakeConnectorV2`（`kv_producer`，`kv_port: 29100`） | 把当前请求的 KV 经 `use_ascend_direct` 直连发给 Decode，声明 prefill/decode 拓扑。 |
| 子项 `UCMConnector`（`kv_both` + `UCM_CONFIG_FILE`） | Prefill 侧外部缓存：加载并保存可复用的前缀块。 |
| Decode 侧 `MooncakeConnectorV2`（`kv_consumer`，`kv_port: 29200`） | 只接收 KV 传输，不加载 UCM YAML，不感知 UCM。 |

与官方教程的差异仅在 Prefill 的 `--kv-transfer-config`：外层换成 `MultiConnector`，在原 `MooncakeConnectorV2` 生产者子项之外追加 `UCMConnector` 子项；Decode 侧配置与官方完全一致。Mooncake 的 `kv_port`、`engine_id`、`use_ascend_direct` 与拓扑声明块全部保留。UCM 缓存为 best-effort 前缀复用，不参与请求级 P→D 交接；复用效果验证见[传输连接器与 UCM 组合](../../../capabilities/pd-disaggregation/distributed.md)。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.34.0rc1" markdown>

### 4.1 准备脚本

在每个 Decode 节点准备 `launch_online_dp.py`。它向 `run_dp_template.sh` 传递 7 个位置参数：`$1` 可见设备、`$2` API 端口、`$3` 全局 DP size、`$4` 全局 DP rank、`$5` DP master IP、`$6` DP RPC 端口、`$7` TP size。与模板放在同一目录启动，不要无参调用模板。

```python
import argparse
import multiprocessing
import subprocess
import sys

def run_command(args, local_rank):
    dp_rank = args.dp_rank_start + local_rank
    devices = ",".join(str(i) for i in range(
        local_rank * args.tp_size, (local_rank + 1) * args.tp_size))
    subprocess.run([
        "bash", args.script, devices, str(args.vllm_start_port + local_rank),
        str(args.dp_size), str(dp_rank), args.dp_address,
        str(args.dp_rpc_port), str(args.tp_size),
    ], check=True)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dp-size", type=int, required=True)
    parser.add_argument("--tp-size", type=int, required=True)
    parser.add_argument("--dp-size-local", type=int, required=True)
    parser.add_argument("--dp-rank-start", type=int, required=True)
    parser.add_argument("--dp-address", required=True)
    parser.add_argument("--dp-rpc-port", type=int, default=16600)
    parser.add_argument("--vllm-start-port", type=int, default=8000)
    parser.add_argument("--script", default="./run_dp_template.sh")
    args = parser.parse_args()
    if min(args.dp_size, args.tp_size, args.dp_size_local) <= 0:
        parser.error("Parallel sizes must be positive")
    if args.dp_rank_start < 0 or args.dp_rank_start + args.dp_size_local > args.dp_size:
        parser.error("Local ranks must be within the global DP group")
    if args.dp_size_local * args.tp_size > 8:
        parser.error("此配置每节点暴露八个设备")
    processes = []
    for local_rank in range(args.dp_size_local):
        process = multiprocessing.Process(target=run_command, args=(args, local_rank))
        processes.append(process)
        process.start()
    for process in processes:
        process.join()
    return 1 if any(process.exitcode != 0 for process in processes) else 0

if __name__ == "__main__":
    sys.exit(main())
```

#### 4.1.1 Prefill 模板

两份模板分别用于 PP rank 0（部署在 P0/P2，对外提供 API）与 PP rank 1（部署在 P1/P3，以 `--headless` 启动）：

```bash
#!/usr/bin/env bash

: "${MODEL_PATH:?Set the checkpoint path on every node}"
: "${LOCAL_IP:?Set this node address}"
: "${NIC_NAME:?Set the matching network interface}"
local_ip="$LOCAL_IP"
nic_name="$NIC_NAME"
# P0/P1 使用 <P0_IP>；P2/P3 使用 <P2_IP>。
PP_MASTER_IP="<P0_IP>"

unset ftp_proxy FTP_PROXY
unset https_proxy HTTPS_PROXY
unset http_proxy HTTP_PROXY

export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
unset HCCL_INTRA_ROCE_ENABLE

export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name

export HCCL_ALGO=level0:fullmesh

export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_BUFFSIZE=1200

export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TASK_QUEUE_ENABLE=1

export ENABLE_UCM_PATCH=1

LOG_DIR="${LOG_DIR:-$PWD/logs}"
mkdir -p "$LOG_DIR"
export ASCEND_PROCESS_LOG_PATH="$LOG_DIR"

export VLLM_PP_LAYER_PARTITION="42,36"
export VLLM_USE_FASTOKENS=1

export VLLM_DISABLE_COMPILE_CACHE=1

export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export VLLM_KV_CACHE_LAYOUT=HND

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --pipeline-parallel-size 2 \
  --distributed-executor-backend mp \
  --master-addr "$PP_MASTER_IP" \
  --master-port 7060 \
  --nnodes 2 \
  --node-rank 0 \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --served-model-name glm \
  --gpu-memory-utilization 0.95 \
  --max-num-seqs 500 \
  --trust-remote-code \
  --enforce-eager \
  --quantization ascend \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --async-scheduling \
  --enable-prefix-caching \
  --speculative-config '{"num_speculative_tokens": 1,"method": "deepseek_mtp", "enforce_eager":true}' \
  --kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "engine_id": "0",
    "kv_connector_extra_config": {
      "connectors": [
        {
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_producer",
          "kv_port": "29100",
          "kv_connector_extra_config": {
            "use_ascend_direct": true,
            "prefill": {
              "dp_size": 1,
              "tp_size": 1,
              "pcp_size": 8,
              "pp_size": 2,
              "pp_layer_partition": "42,36"
            },
            "decode": {
              "dp_size": 16,
              "tp_size": 1
            }
          }
        },
        {
          "kv_connector": "UCMConnector",
          "kv_role": "kv_both",
          "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
          "kv_connector_extra_config": {
            "UCM_CONFIG_FILE": "/etc/ucm/pd.yaml"
          }
        }
      ]
    }
  }' \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true, "enable_fused_mc2": 2, "multistream_overlap_shared_expert": false, "enable_shared_expert_dp": true}'
```

与 PP rank 0 模板相比有三处差异：`--node-rank 1`、`--kv-transfer-config` 中 `engine_id` 为 `"1"`、结尾追加 `--headless`，其余逐行相同：

```bash
#!/usr/bin/env bash

: "${MODEL_PATH:?Set the checkpoint path on every node}"
: "${LOCAL_IP:?Set this node address}"
: "${NIC_NAME:?Set the matching network interface}"
local_ip="$LOCAL_IP"
nic_name="$NIC_NAME"
# P0/P1 使用 <P0_IP>；P2/P3 使用 <P2_IP>。
PP_MASTER_IP="<P0_IP>"

unset ftp_proxy FTP_PROXY
unset https_proxy HTTPS_PROXY
unset http_proxy HTTP_PROXY

export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
unset HCCL_INTRA_ROCE_ENABLE

export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name

export HCCL_ALGO=level0:fullmesh

export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_BUFFSIZE=1200

export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TASK_QUEUE_ENABLE=1

export ENABLE_UCM_PATCH=1

LOG_DIR="${LOG_DIR:-$PWD/logs}"
mkdir -p "$LOG_DIR"
export ASCEND_PROCESS_LOG_PATH="$LOG_DIR"

export VLLM_PP_LAYER_PARTITION="42,36"
export VLLM_USE_FASTOKENS=1

export VLLM_DISABLE_COMPILE_CACHE=1

export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export VLLM_KV_CACHE_LAYOUT=HND

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --prefill-context-parallel-size 8 \
  --enable-expert-parallel \
  --pipeline-parallel-size 2 \
  --distributed-executor-backend mp \
  --master-addr "$PP_MASTER_IP" \
  --master-port 7060 \
  --nnodes 2 \
  --node-rank 1 \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --served-model-name glm \
  --gpu-memory-utilization 0.95 \
  --max-num-seqs 500 \
  --trust-remote-code \
  --enforce-eager \
  --quantization ascend \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --async-scheduling \
  --enable-prefix-caching \
  --speculative-config '{"num_speculative_tokens": 1,"method": "deepseek_mtp", "enforce_eager":true}' \
  --kv-transfer-config '{
    "kv_connector": "MultiConnector",
    "kv_role": "kv_producer",
    "engine_id": "1",
    "kv_connector_extra_config": {
      "connectors": [
        {
          "kv_connector": "MooncakeConnectorV2",
          "kv_role": "kv_producer",
          "kv_port": "29100",
          "kv_connector_extra_config": {
            "use_ascend_direct": true,
            "prefill": {
              "dp_size": 1,
              "tp_size": 1,
              "pcp_size": 8,
              "pp_size": 2,
              "pp_layer_partition": "42,36"
            },
            "decode": {
              "dp_size": 16,
              "tp_size": 1
            }
          }
        },
        {
          "kv_connector": "UCMConnector",
          "kv_role": "kv_both",
          "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
          "kv_connector_extra_config": {
            "UCM_CONFIG_FILE": "/etc/ucm/pd.yaml"
          }
        }
      ]
    }
  }' \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --additional-config '{"enable_cpu_binding": true, "enable_flashcomm1": true, "enable_fused_mc2": 2, "multistream_overlap_shared_expert": false, "enable_shared_expert_dp": true}' \
  --headless
```

#### 4.1.2 Decode 模板

```bash
#!/usr/bin/env bash

: "${MODEL_PATH:?Set the checkpoint path on every node}"
: "${LOCAL_IP:?Set this node address}"
: "${NIC_NAME:?Set the matching network interface}"
local_ip="$LOCAL_IP"
nic_name="$NIC_NAME"

export PROMETHEUS_MULTIPROC_DIR=/dev/shm/vllm_metrics && mkdir -p $PROMETHEUS_MULTIPROC_DIR
export HCCL_DFS_CONFIG="task_exception:off,inconsistent_check:off"
export VLLM_ASCEND_DP_ALLREDUCE_ON_NPU=1

unset ftp_proxy
unset https_proxy
unset http_proxy
unset HCCL_INTRA_ROCE_ENABLE

export HCCL_IF_IP=$local_ip
export GLOO_SOCKET_IFNAME=$nic_name
export TP_SOCKET_IFNAME=$nic_name
export HCCL_SOCKET_IFNAME=$nic_name

export HCCL_ALGO=level0:fullmesh

export VLLM_RPC_TIMEOUT=3600000
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=30000
export HCCL_EXEC_TIMEOUT=3600
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_BUFFSIZE=1800

export OMP_PROC_BIND=false
export OMP_NUM_THREADS=10
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

export TASK_QUEUE_ENABLE=1

LOG_DIR="${LOG_DIR:-$PWD/logs}"
mkdir -p "$LOG_DIR"
export ASCEND_PROCESS_LOG_PATH="$LOG_DIR"

export ASCEND_RT_VISIBLE_DEVICES=$1
export VLLM_USE_FASTOKENS=1

export VLLM_DISABLE_COMPILE_CACHE=1

export VLLM_USE_V2_MODEL_RUNNER=1
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'

export VLLM_KV_CACHE_LAYOUT=HND

vllm serve "$MODEL_PATH" \
  --host 0.0.0.0 \
  --port "$2" \
  --data-parallel-size $3 \
  --data-parallel-rank $4 \
  --data-parallel-address $5 \
  --data-parallel-rpc-port $6 \
  --tensor-parallel-size $7 \
  --max-model-len 135000 \
  --max-num-batched-tokens 360 \
  --served-model-name glm \
  --gpu-memory-utilization 0.95 \
  --enable-expert-parallel \
  --max-num-seqs 60 \
  --trust-remote-code \
  --quantization ascend \
  --enable-auto-tool-choice \
  --tool-call-parser glm47 \
  --reasoning-parser glm47 \
  --async-scheduling \
  --enable-prefix-caching \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --speculative-config '{"num_speculative_tokens": 5, "method": "deepseek_mtp", "enforce_eager": true}' \
  --kv-transfer-config '{
    "kv_connector": "MooncakeConnectorV2",
    "kv_role": "kv_consumer",
    "engine_id": "2",
    "kv_port": "29200",
    "kv_connector_extra_config": {
      "use_ascend_direct": true,
      "prefill": {
        "dp_size": 1,
        "pp_size": 2,
        "pp_layer_partition": "42,36",
        "pcp_size": 8,
        "tp_size": 1
      },
      "decode": {
        "tp_size": 1,
        "dp_size": 16
      }
    }
  }' \
  --kv-cache-dtype fp8 \
  --attention_config.indexer_kv_dtype fp8 \
  --additional-config '{"weight_nz_mode": 1, "enable_cpu_binding": true,"ascend_compilation_config":{"enable_npugraph_ex":true,"enable_static_kernel":false, "enable_super_kernel": false}, "scheduler_config": {"recompute_scheduler_enable": true}, "multistream_overlap_shared_expert": true,"finegrained_tp_config": {"lmhead_tensor_parallel_size":8}, "enable_mlapo": true, "enable_shared_expert_dp": true}'
```

### 4.2 启动引擎

在各节点导出节点相关的 `MODEL_PATH`、`LOCAL_IP`、`NIC_NAME` 与共享的 `D0_IP`；Prefill 模板内设置 `PP_MASTER_IP`（P0/P1 用 P0 的 IP，P2/P3 用 P2 的 IP）。每个命令在对应节点独立终端执行：先启动两个 Prefill 实例的全部 4 个 PP rank 与两个 Decode 节点，再等待 API 就绪。

```bash
# Prefill 节点 0/1/2/3（各自终端，按节点放置对应模板）
bash run_dp_template.sh
```

```bash
# Decode 节点 0（全局 rank 0–7）
python launch_online_dp.py --dp-size 16 --tp-size 1 --dp-size-local 8 \
    --dp-rank-start 0 --dp-address "$D0_IP" --dp-rpc-port 16600 --vllm-start-port 8000

# Decode 节点 1（全局 rank 8–15）
python launch_online_dp.py --dp-size 16 --tp-size 1 --dp-size-local 8 \
    --dp-rank-start 8 --dp-address "$D0_IP" --dp-rpc-port 16600 --vllm-start-port 8000
```

### 4.3 启动代理

所有 API 就绪后，在独立代理节点（vLLM-Ascend 容器内）启动负载代理。只注册 P0、P2 两个 Prefill 端点——P1、P3 为 headless，不得注册为 API 端点；Decode 需注册全部 16 个端点（每节点端口 8000–8007）：

```bash
P0_IP="<P0_IP>"
P2_IP="<P2_IP>"
D0_IP="<D0_IP>"
D1_IP="<D1_IP>"

python /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py \
    --host 0.0.0.0 --port 8000 \
    --prefiller-hosts "$P0_IP" "$P2_IP" --prefiller-ports 8000 8000 \
    --decoder-hosts "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
        "$D0_IP" "$D0_IP" "$D0_IP" "$D0_IP" \
        "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
        "$D1_IP" "$D1_IP" "$D1_IP" "$D1_IP" \
    --decoder-ports 8000 8001 8002 8003 8004 8005 8006 8007 \
        8000 8001 8002 8003 8004 8005 8006 8007
```

使用 `glm` 作为模型名向代理发送冒烟请求：

```bash
curl --fail http://127.0.0.1:8000/v1/chat/completions \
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

### 4.4 KV 路径说明

| 字段 | 作用 |
| --- | --- |
| `kv_connector: MultiConnector` | 仅 Prefill 侧：组合多个子 connector。 |
| 子项 `MooncakeConnectorV2`（`kv_producer`，`kv_port: 29100`） | 把当前请求的 KV 经 `use_ascend_direct` 直连发给 Decode，声明 prefill/decode 拓扑。 |
| 子项 `UCMConnector`（`kv_both` + `UCM_CONFIG_FILE`） | Prefill 侧外部缓存：加载并保存可复用的前缀块。 |
| Decode 侧 `MooncakeConnectorV2`（`kv_consumer`，`kv_port: 29200`） | 只接收 KV 传输，不加载 UCM YAML，不感知 UCM。 |

与官方教程的差异仅在 Prefill 的 `--kv-transfer-config`：外层换成 `MultiConnector`，在原 `MooncakeConnectorV2` 生产者子项之外追加 `UCMConnector` 子项；Decode 侧配置与官方完全一致。Mooncake 的 `kv_port`、`engine_id`、`use_ascend_direct` 与拓扑声明块全部保留。UCM 缓存为 best-effort 前缀复用，不参与请求级 P→D 交接；复用效果验证见[传输连接器与 UCM 组合](../../../capabilities/pd-disaggregation/distributed.md)。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

在同一容器内执行以下命令。

```bash
LOG_FILE="/workspace/vllm_glm53_$(date +%Y%m%d_%H%M%S).log"

export ENABLE_UCM_PATCH=1
export VLLM_SERVER_DEV_MODE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TASK_QUEUE_ENABLE=1
export VLLM_ASCEND_ENABLE_FLASHCOMM1=1
export VLLM_ASCEND_ENABLE_PREFETCH_MLP=1

vllm serve /share/models/GLM-5.3-w4a4c8-mxfp4 \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name glm \
  --trust-remote-code \
  --tokenizer-mode auto \
  --quantization ascend \
  --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"fp8"}' \
  --gpu-memory-utilization 0.9 \
  --enable-prefix-caching \
  --max-model-len 135000 \
  --max-num-batched-tokens 16384 \
  --max-num-seqs 20 \
  --api-server-count 1 \
  --additional-config '{"enable_flashcomm1":true,"enable_cpu_binding":true,"multistream_overlap_shared_expert":true}' \
  --enable-expert-parallel \
  --tensor-parallel-size 8 \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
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

</div>

<div class="ucm-variant" data-device="h100" markdown>

在**容器内**执行：

```bash
export PLATFORM=cuda
export ENABLE_UCM_PATCH=1
export UCM_LOG_PATH=/data/ucm/GLM-5.3-W4A8/log
export UC_LOGGER_LEVEL=info
export VLLM_DEEP_GEMM_WARMUP=skip
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_SERVER_DEV_MODE=1

SPEC='{"method":"mtp","num_speculative_tokens":5}'
KVT='{"kv_connector":"UCMConnector","kv_connector_module_path":"ucm.integration.vllm.ucm_connector","kv_role":"kv_both","kv_connector_extra_config":{"UCM_CONFIG_FILE":"/workspace/ucm_config_example.yaml"}}'

vllm serve /mnt/model/GLM-5.3-W4A8 \
  --host 0.0.0.0 --port 9000 \
  --served-model-name zai-org/GLM-5.3 \
  --tensor-parallel-size 8 \
  --enable-expert-parallel \
  --trust-remote-code \
  --max-model-len 262144 \
  --max-num-seqs 4 \
  --gpu-memory-utilization 0.92 \
  --kv-cache-dtype fp8_ds_mla \
  --tool-call-parser glm47 \
  --enable-auto-tool-choice \
  --reasoning-parser glm47 \
  --no-enable-flashinfer-autotune \
  --speculative-config "$SPEC" \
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

<div class="ucm-variant" data-device="a2" markdown>

服务就绪后，打开**第二个宿主机终端**：

```bash
curl --fail http://127.0.0.1:7800/health
curl --fail http://127.0.0.1:7800/v1/models

curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions     -H 'Content-Type: application/json'     -d '{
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

预期返回 HTTP 200，模型列表包含 `glm`，Chat Completions 响应包含 `choices` 字段。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.30.0,0.34.0rc1" markdown>

代理与 Prefill/Decode 引擎就绪后，向代理端点发送健康检查与推理请求进行验证：

```bash
curl --fail http://<PROXY_IP>:8000/health
curl --fail http://<PROXY_IP>:8000/v1/models

curl --fail-with-body http://<PROXY_IP>:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "glm",
        "messages": [
            {
                "role": "user",
                "content": "请简述大模型推理中 KV Cache 的作用。"
            }
        ],
        "max_completion_tokens": 1024,
        "temperature": 0
    }'
```

预期返回 HTTP 200 及包含 `choices` 的响应结果。

</div>

<div class="ucm-variant" data-device="a5" data-version="0.35.0rc1" markdown>

服务就绪后，在宿主机另开终端，检查服务状态并发送请求。

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail-with-body http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{
        "model": "glm",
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
        "model": "zai-org/GLM-5.3",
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

预期返回 HTTP 200，模型列表包含 `zai-org/GLM-5.3`，Chat Completions 响应包含 `choices` 字段。

</div>
