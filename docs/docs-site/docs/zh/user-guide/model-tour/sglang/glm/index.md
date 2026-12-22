# GLM 模型家族

=== "H100"

    === "GLM-5.3-W4A8"

        <span id="h100-glm-5-3"></span>

        本教程使用预构建 Docker 镜像，在 8 × NVIDIA H100 80GB 上通过 SGLang 部署 `GLM-5.3-W4A8` 并接入 UCM。

        启动参数参考 [GPUStack GLM-5.3-W4A8](https://huggingface.co/gpustack/GLM-5.3-W4A8#sglang)。模型卡使用 8 × H20-3e 和 SGLang dev 验证了权重加载与推理。本页的 H100 + UCM 示例尚未经过实机验证。

        <h3>1. 启动 Docker 容器</h3>

        保留权重仓库根目录中的 `sitecustomize.py`。启动命令将该目录加入 `PYTHONPATH`，使各个 worker 在加载权重时转换 FP8 缩放参数名。

        将 `MODEL_PATH` 设为本地模型目录，从[快速开始](../../../quick_start/index.md#sglang-image)复制支持该模型和 H100 的 SGLang CUDA **UCM 镜像**地址到 `IMAGE`，在**宿主机**执行：

        ```bash
        export MODEL_PATH=/mnt/model/GLM-5.3-W4A8
        export IMAGE='<full CUDA UCM image reference from Quickstart>'
        export CONTAINER_NAME=h100-ucm

        mkdir -p /data/ucm/cache /data/ucm/GLM-5.3-W4A8/log
        docker pull "$IMAGE"

        docker run --rm -it \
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

        <h3>2. 配置 UCM</h3>

        选择与第 3 步相同的接入方式，在**容器内**创建对应的配置文件。

        === "HiCache"

            <span id="h100-glm-5-3-config-hicache"></span>

            ```bash
            mkdir -p /data/ucm/cache /data/ucm/GLM-5.3-W4A8/log

            cat > /workspace/ucm_hicache.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UcmPipelineStore"
                ucm_connector_config:
                  store_pipeline: "Posix"
                  storage_backends: "/data/ucm/cache"
                  posix_io_engine: "psync"
            EOF
            ```

            - `Posix` 将 KV 缓存持久化到 `/data/ucm/cache`。
            - `posix_io_engine: "psync"` 使用同步 I/O 引擎。

        === "Linker"

            <span id="h100-glm-5-3-config-linker"></span>

            ```bash
            mkdir -p /data/ucm/cache /data/ucm/GLM-5.3-W4A8/log

            cat > /workspace/ucm_linker.yaml <<'EOF'
            ucm_connectors:
              - ucm_connector_name: "UcmPipelineStore"
                ucm_connector_config:
                  store_pipeline: "Cache|Posix"
                  storage_backends: "/data/ucm/cache"
                  posix_io_engine: "psync"
            EOF
            ```

            - `Cache|Posix` 通过主机内存传输 KV 数据，并将其持久化到 `/data/ucm/cache`。
            - `posix_io_engine: "psync"` 使用同步 I/O 引擎。

        参数定义见[配置参数](../../../../reference/config-parameters.md)。

        <h3>3. 启动在线服务</h3>

        选择一种接入方式，在**容器内**执行：

        === "HiCache"

            <span id="h100-glm-5-3-hicache"></span>

            ```bash
            export UCM_LOG_PATH=/data/ucm/GLM-5.3-W4A8/log
            export UC_LOGGER_LEVEL=info

            export PYTHONPATH="/mnt/model/GLM-5.3-W4A8${PYTHONPATH:+:$PYTHONPATH}"

            python3 -m sglang.launch_server \
              --model-path /mnt/model/GLM-5.3-W4A8 \
              --served-model-name zai-org/GLM-5.3 \
              --tp-size 8 \
              --trust-remote-code \
              --mem-fraction-static 0.85 \
              --reasoning-parser glm45 \
              --tool-call-parser glm47 \
              --context-length 300000 \
              --kv-cache-dtype fp8_e4m3 \
              --cuda-graph-max-bs 32 \
              --speculative-algorithm EAGLE \
              --speculative-num-steps 5 \
              --speculative-eagle-topk 1 \
              --speculative-num-draft-tokens 6 \
              --host 0.0.0.0 \
              --port 7800 \
              --enable-hierarchical-cache \
              --hicache-ratio 2.0 \
              --hicache-mem-layout page_first \
              --hicache-write-policy write_through \
              --hicache-storage-backend dynamic \
              --hicache-storage-prefetch-policy wait_complete \
              --hicache-storage-backend-extra-config '{
                "backend_name": "unifiedcache",
                "module_path": "ucm.integration.sglang.unifiedcache_store",
                "class_name": "UnifiedCacheStore",
                "interface_v1": 1,
                "kv_connector_extra_config": {"UCM_CONFIG_FILE": "/workspace/ucm_hicache.yaml"}
              }'
            ```

            `--hicache-ratio 2.0` 将主机 KV 缓存池容量设为设备端 KV 缓存池容量的两倍。请根据可用主机内存调整该值。若使用 `--hicache-size` 指定每个 rank 的容量（GB），则以该值为准。详见 [SGLang HiCache 容量配置](https://docs.sglang.io/docs/advanced_features/hicache_design#related-parameters)。

            `--hicache-storage-backend-extra-config` 用于将 HiCache 接入 UCM，并指定上一步创建的配置文件：

            | 字段 | 作用 |
            | --- | --- |
            | `module_path` | 指定 UCM 存储适配器模块。 |
            | `interface_v1` | 设为 `1`，配合 `page_first` 内存布局使用。 |
            | `kv_connector_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_hicache.yaml`。 |

        === "Linker"

            <span id="h100-glm-5-3-linker"></span>

            ```bash
            export UCM_LOG_PATH=/data/ucm/GLM-5.3-W4A8/log
            export UC_LOGGER_LEVEL=info

            export PYTHONPATH="/mnt/model/GLM-5.3-W4A8${PYTHONPATH:+:$PYTHONPATH}"

            python3 -m sglang.launch_server \
              --model-path /mnt/model/GLM-5.3-W4A8 \
              --served-model-name zai-org/GLM-5.3 \
              --tp-size 8 \
              --trust-remote-code \
              --mem-fraction-static 0.85 \
              --reasoning-parser glm45 \
              --tool-call-parser glm47 \
              --context-length 300000 \
              --kv-cache-dtype fp8_e4m3 \
              --cuda-graph-max-bs 32 \
              --speculative-algorithm EAGLE \
              --speculative-num-steps 5 \
              --speculative-eagle-topk 1 \
              --speculative-num-draft-tokens 6 \
              --host 0.0.0.0 \
              --port 7800 \
              --enable-unified-cache-external-linker \
              --unified-cache-external-linker-backend dynamic \
              --unified-cache-external-linker-config '{
                "linker": "UcmDirectLinker",
                "linker_module_path": "ucm.integration.sglang.ucm_direct_linker",
                "linker_extra_config": {"UCM_CONFIG_FILE": "/workspace/ucm_linker.yaml"}
              }'
            ```

            `--unified-cache-external-linker-config` 用于将 Linker 接入 UCM，并指定上一步创建的配置文件：

            | 字段 | 作用 |
            | --- | --- |
            | `linker` | 选择 `UcmDirectLinker`。 |
            | `linker_module_path` | 指定 Linker 模块。 |
            | `linker_extra_config.UCM_CONFIG_FILE` | 指向 `/workspace/ucm_linker.yaml`。 |

        <h3>4. 调用 API</h3>

        服务就绪后，打开**第二个宿主机终端**：

        ```bash
        curl --fail http://127.0.0.1:7800/health
        curl --fail http://127.0.0.1:7800/v1/models

        curl --fail-with-body http://127.0.0.1:7800/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "zai-org/GLM-5.3",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_tokens": 1024,
                "temperature": 0
            }'
        ```

        预期返回 HTTP 200，模型列表包含 `zai-org/GLM-5.3`，Chat Completions 响应包含 `choices` 字段。

        如需验证缓存复用，请将上述请求的输入替换为覆盖多个缓存页 的固定长文本并重新发送。等待缓存写入完成后，保留宿主机缓存目录，按相同配置重启服务并重放请求。检查服务日志，确认 HiCache 从外部存储预取了数据，或 Linker 命中并加载了缓存块。
