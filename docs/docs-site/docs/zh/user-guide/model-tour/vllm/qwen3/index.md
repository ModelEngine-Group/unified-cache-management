# Qwen 系列模型

=== "A2"

    本教程使用预构建 Docker 镜像，在 Atlas 800 A2 上通过 vLLM-Ascend 部署 [Qwen3.8-27B-w8a8](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8) 并接入 UCM。

    ## 1. 启动 Docker 容器

    将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制 A2 兼容的 **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

    ```bash
    export MODEL_PATH=/data/weights/Qwen3.8-27B-w8a8
    export IMAGE='<full A2 UCM image reference from Quickstart>'
    export CONTAINER_NAME=qwen38-ucm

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
        -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
        -v "$MODEL_PATH:/data/weights/Qwen3.8-27B-w8a8:ro" \
        -v /data/ucm:/data/ucm \
        -e ASCEND_RT_VISIBLE_DEVICES=0,1 \
        -e ENABLE_UCM_PATCH=1 \
        -e UCM_LOG_PATH=/data/ucm/log \
        --workdir /workspace \
        --entrypoint /bin/bash \
        "$IMAGE"
    ```

    ## 2. 配置 UCM

    在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

    ```bash
    cat > /workspace/ucm_config_example.yaml <<'YAML'
    ucm_connectors:
      - ucm_connector_name: "UcmPipelineStore"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          storage_backends: "/data/ucm/cache"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
          posix_data_trans_concurrency: 32
    YAML
    ```

    - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
    - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。
    - Qwen3.8 使用混合注意力布局。UCM 恢复前缀时需要同时恢复注意力 KV 和对应的循环状态。请保持混合 KV Cache 管理器开启，并在下方启动命令中设置 `--mamba-cache-mode align`。

    参数定义和默认值见[配置参数](../../../../reference/config-parameters.md)。

    ## 3. 启动在线服务

    服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3.8-27B.html)。

    在**容器内**执行：

    ```bash
    export MODEL_PATH=/data/weights/Qwen3.8-27B-w8a8
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export HCCL_BUFFSIZE=512
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --quantization ascend \
        --served-model-name qwen3.8 \
        --max-num-seqs 32 \
        --max-model-len 131072 \
        --max-num-batched-tokens 16384 \
        --trust-remote-code \
        --enable-prefix-caching \
        --block-size 128 \
        --mamba-cache-mode align \
        --gpu-memory-utilization 0.85 \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_cpu_binding":true}' \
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

    ## 4. 调用 API

    服务就绪后，打开**第二个宿主机终端**：

    ```bash
    curl --fail http://127.0.0.1:7800/health
    curl --fail http://127.0.0.1:7800/v1/models

    curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{
            "model": "qwen3.8",
            "messages": [
                {
                    "role": "user",
                    "content": "Explain the role of KV cache in large language model inference."
                }
            ],
            "max_completion_tokens": 512,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false}
        }'
    ```

    预期返回 HTTP 200，模型列表包含 `qwen3.8`，生成文本位于 `choices[0].message.content`。

=== "A3"

    本教程使用预构建 Docker 镜像，在 Atlas 800I A3 上通过 vLLM-Ascend 部署 [Qwen3.8-27B-w8a8](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8) 并接入 UCM。

    <h2>1. 启动 Docker 容器</h2>

    将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm-ascend)复制 A3 兼容的 **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

    ```bash
    export MODEL_PATH=/data/weights/Qwen3.8-27B-w8a8
    export IMAGE='<full A3 UCM image reference from Quickstart>'
    export CONTAINER_NAME=qwen38-ucm-a3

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
        -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
        -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
        -v "$MODEL_PATH:/data/weights/Qwen3.8-27B-w8a8:ro" \
        -v /data/ucm:/data/ucm \
        -e ASCEND_RT_VISIBLE_DEVICES=0,1 \
        -e ENABLE_UCM_PATCH=1 \
        -e UCM_LOG_PATH=/data/ucm/log \
        --workdir /workspace \
        --entrypoint /bin/bash \
        "$IMAGE"
    ```

    <h2>2. 配置 UCM</h2>

    在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

    ```bash
    cat > /workspace/ucm_config_example.yaml <<'YAML'
    ucm_connectors:
      - ucm_connector_name: "UcmPipelineStore"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          storage_backends: "/data/ucm/cache"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
          posix_data_trans_concurrency: 32
    YAML
    ```

    - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
    - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。
    - Qwen3.8 使用混合注意力布局。UCM 恢复前缀时需要同时恢复注意力 KV 和对应的循环状态。请保持混合 KV Cache 管理器开启，并在下方启动命令中设置 `--mamba-cache-mode align`。

    参数定义和默认值见[配置参数](../../../../reference/config-parameters.md)。

    <h2>3. 启动在线服务</h2>

    服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3.8-27B.html)。

    在**容器内**执行：

    ```bash
    export MODEL_PATH=/data/weights/Qwen3.8-27B-w8a8
    export ASCEND_RT_VISIBLE_DEVICES=0,1
    export HCCL_BUFFSIZE=512
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --quantization ascend \
        --served-model-name qwen3.8 \
        --max-num-seqs 32 \
        --max-model-len 131072 \
        --max-num-batched-tokens 16384 \
        --trust-remote-code \
        --enable-prefix-caching \
        --block-size 128 \
        --mamba-cache-mode align \
        --gpu-memory-utilization 0.85 \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_cpu_binding":true}' \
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

    <h2>4. 调用 API</h2>

    服务就绪后，打开**第二个宿主机终端**：

    ```bash
    curl --fail http://127.0.0.1:7800/health
    curl --fail http://127.0.0.1:7800/v1/models

    curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{
            "model": "qwen3.8",
            "messages": [
                {
                    "role": "user",
                    "content": "Explain the role of KV cache in large language model inference."
                }
            ],
            "max_completion_tokens": 512,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false}
        }'
    ```

    预期返回 HTTP 200，模型列表包含 `qwen3.8`，生成文本位于 `choices[0].message.content`。

=== "A5"

    本教程使用预构建 Docker 镜像，在 Ascend 950DT 上通过 vLLM-Ascend 部署 [Qwen3.8-27B-w8a8c8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/Qwen3.8-27B-w8a8c8-mxfp8) 并接入 UCM。

    <h2>1. 启动 Docker 容器</h2>

    将 `MODEL_PATH` 设为本地模型目录。[快速开始](../../../quick_start/index.md#vllm-ascend)的选择器不列出 A5，因此 `IMAGE` 直接使用 UCM v0.11.0rc1 发布的 A5 **UCM 镜像**，在**宿主机**执行：

    ```bash
    export MODEL_PATH=/data/weights/Qwen3.8-27B-w8a8c8-mxfp8
    export IMAGE=docker.io/unifiedcachemanager/vllm-ascend:v0.30.0-a5-ucm-0.11.0rc1
    export CONTAINER_NAME=qwen38-ucm-a5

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
        -v "$MODEL_PATH:/data/weights/Qwen3.8-27B-w8a8c8-mxfp8:ro" \
        -v /data/ucm:/data/ucm \
        -e ENABLE_UCM_PATCH=1 \
        -e UCM_LOG_PATH=/data/ucm/log \
        --workdir /workspace \
        --entrypoint /bin/bash \
        "$IMAGE"
    ```

    该命令要求**宿主机**已安装 [Ascend Docker Runtime](https://docs.vllm.ai/projects/vllm-ascend-cn/zh-cn/latest/getting_started/installation.html#installation-ascend-docker-runtime)。它会读取 `ASCEND_VISIBLE_DEVICES`，挂载驱动并将选中的设备绑定到容器，因此无需手动映射 `/dev/davinci*` 设备。

    <h2>2. 配置 UCM</h2>

    在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

    ```bash
    cat > /workspace/ucm_config_example.yaml <<'YAML'
    ucm_connectors:
      - ucm_connector_name: "UcmPipelineStore"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          storage_backends: "/data/ucm/cache"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
          posix_data_trans_concurrency: 32
    YAML
    ```

    - `posix_capacity_gb: 10240` 设置 UCM 可使用的文件系统容量（GiB），预计 KV 缓存用量达到约 70% 时开始垃圾回收。
    - `posix_io_engine: "psync"` 使用同步 I/O 引擎，`posix_data_trans_concurrency: 32` 限制并发传输任务数。
    - Qwen3.8 使用混合注意力布局。UCM 恢复前缀时需要同时恢复注意力 KV 和对应的循环状态。请保持混合 KV Cache 管理器开启，并在下方启动命令中设置 `--mamba-cache-mode align`。

    参数定义与默认值见[配置参数](../../../../reference/config-parameters.md)。

    <h2>3. 启动在线服务</h2>

    服务参数参考 [vLLM-Ascend 官方指南](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3.8-27B.html)。

    在**容器内**执行：

    ```bash
    export MODEL_PATH=/data/weights/Qwen3.8-27B-w8a8c8-mxfp8
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log
    export UC_LOGGER_LEVEL=info

    export HCCL_BUFFSIZE=512
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --data-parallel-size 1 \
        --tensor-parallel-size 1 \
        --quantization ascend \
        --kv-cache-dtype mxfp8 \
        --served-model-name qwen3.8 \
        --max-num-seqs 32 \
        --max-model-len 262144 \
        --max-num-batched-tokens 16384 \
        --trust-remote-code \
        --enable-prefix-caching \
        --mamba-cache-mode align \
        --gpu-memory-utilization 0.85 \
        --enable-auto-tool-choice \
        --tool-call-parser qwen3_coder \
        --reasoning-parser qwen3 \
        --speculative-config '{"method":"qwen3_5_mtp","num_speculative_tokens":3}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
        --additional-config '{"enable_cpu_binding":true,"enable_flashcomm1":true}' \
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

    <h2>4. 调用 API</h2>

    服务就绪后，打开**第二个宿主机终端**：

    ```bash
    curl --fail http://127.0.0.1:7800/health
    curl --fail http://127.0.0.1:7800/v1/models

    curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{
            "model": "qwen3.8",
            "messages": [
                {
                    "role": "user",
                    "content": "Explain the role of KV cache in large language model inference."
                }
            ],
            "max_completion_tokens": 512,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false}
        }'
    ```

    预期返回 HTTP 200，模型列表包含 `qwen3.8`，生成文本位于 `choices[0].message.content`。

=== "H100"

    本教程使用预构建 Docker 镜像，在 NVIDIA H100 上通过 vLLM 部署 `Qwen3.8-27B` 并接入 UCM。

    <h2>1. 启动 Docker 容器</h2>

    将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#vllm)复制支持该模型和 H100 的 CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

    ```bash
    export MODEL_PATH=/data/weights/Qwen3.8-27B
    export IMAGE='<full CUDA UCM image reference from Quickstart>'
    export CONTAINER_NAME=qwen38-ucm-h100

    mkdir -p /data/ucm/cache /data/ucm/log
    docker pull "$IMAGE"

    docker run --rm -it \
        --name "$CONTAINER_NAME" \
        --gpus '"device=0,1,2,3,4,5,6,7"' \
        --ipc=host \
        --network=host \
        -v "$MODEL_PATH:/data/weights/Qwen3.8-27B:ro" \
        -v /data/ucm:/data/ucm \
        --workdir /workspace \
        --entrypoint /bin/bash \
        "$IMAGE"
    ```

    <h2>2. 配置 UCM</h2>

    在**容器内**执行，创建 `/workspace/ucm_config_example.yaml`：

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

    <h2>3. 启动在线服务</h2>

    在**容器内**执行：

    ```bash
    export MODEL_PATH=/data/weights/Qwen3.8-27B
    export ENABLE_UCM_PATCH=1
    export UCM_LOG_PATH=/data/ucm/log

    vllm serve "$MODEL_PATH" \
        --host 0.0.0.0 \
        --port 7800 \
        --data-parallel-size 1 \
        --tensor-parallel-size 2 \
        --dtype bfloat16 \
        --served-model-name qwen3.8 \
        --max-num-seqs 32 \
        --max-model-len 131072 \
        --max-num-batched-tokens 16384 \
        --trust-remote-code \
        --enable-prefix-caching \
        --block-size 128 \
        --mamba-cache-mode align \
        --gpu-memory-utilization 0.85 \
        --language-model-only \
        --reasoning-parser qwen3 \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"enforce_eager":true}' \
        --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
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

    <h2>4. 调用 API</h2>

    服务就绪后，打开**第二个宿主机终端**：

    ```bash
    curl --fail http://127.0.0.1:7800/health
    curl --fail http://127.0.0.1:7800/v1/models

    curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d '{
            "model": "qwen3.8",
            "messages": [
                {
                    "role": "user",
                    "content": "Explain the role of KV cache in large language model inference."
                }
            ],
            "max_completion_tokens": 512,
            "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": false}
        }'
    ```

    预期返回 HTTP 200，模型列表包含 `qwen3.8`，生成文本位于 `choices[0].message.content`。
