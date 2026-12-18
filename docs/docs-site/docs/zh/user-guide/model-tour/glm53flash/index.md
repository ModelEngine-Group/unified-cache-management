# GLM-5.3-Flash 双机 1P1D 部署

=== "A5"

    本教程在两台 A5 950DT 服务器（每台 8 张 NPU）上，通过 vLLM-Ascend 0.30.0 部署 [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8)。**1P1D** 指一台 Prefill 节点（P）和一台 Decode 节点（D）。客户端统一访问 P 上的代理（端口 `8080`）。

    | 节点 | 并行配置 | 服务端口 | KV 缓存处理 |
    | --- | --- | --- | --- |
    | P · Prefill | DP1 / TP8 | `8000` | 用 UCM 加载和保存前缀，通过 Mooncake 发送 KV |
    | D · Decode | DP8 / TP1 | `8000–8007` | 通过 Mooncake 接收 KV，每个 rank 使用一张卡 |

    ## 1. 启动 Docker 容器

    在**两台宿主机**上准备相同的模型权重和支持 `MooncakeConnectorV2` 的 A5 镜像。按[快速开始](../../quick_start/index.md#vllm-ascend)选择镜像，将完整地址填入 `IMAGE`。确认两机的 HCCL 和 Mooncake 通信正常。

    在两台宿主机的 Bash 中分别执行以下命令。将 `P_IP`、`D_IP` 替换为两台机器的实际通信地址，两端填写相同的地址对。`NIC` 填本机对应的网卡名，`MODEL_PATH` 填本机权重目录。

    ```bash
    export P_IP=192.0.2.10
    export D_IP=192.0.2.11
    export NIC=eth0
    MODEL_PATH=/data/weights/GLM-5.3-Flash-w8a8-mxfp8
    IMAGE='<vLLM-Ascend 0.30.0 image for A5>'

    mkdir -p /data/ucm
    docker run --rm -it --name glm53flash \
        --network host --shm-size=512g \
        -e P_IP -e D_IP -e NIC \
        --device=/dev/davinci{0..7} \
        --device=/dev/davinci_manager --device=/dev/hisi_hdc \
        --device=/dev/ummu --device=/dev/uburma \
        -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
        -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
        -v /usr/local/dcmi:/usr/local/dcmi:ro \
        -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
        -v /usr/bin/urma_admin:/usr/bin/urma_admin:ro \
        -v "$MODEL_PATH:/workspace/model:ro" \
        -v /data/ucm:/workspace/storage \
        --workdir /workspace --entrypoint /bin/bash "$IMAGE"
    ```

    ## 2. 设置两端的公共参数

    在**两个容器内**各执行一次。后续步骤沿用当前 Bash 会话中的 `common_args` 数组。P 继续执行第 3 步，D 跳到第 4 步。

    ```bash
    export GLOO_SOCKET_IFNAME="$NIC" TP_SOCKET_IFNAME="$NIC" HCCL_SOCKET_IFNAME="$NIC"
    export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
    export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
    export HCCL_OP_EXPANSION_MODE=AIV

    common_args=(
        --host 0.0.0.0 --served-model-name glm
        --enable-expert-parallel --seed 1024
        --safetensors-load-strategy prefetch --trust-remote-code
        --quantization ascend --kv-cache-dtype fp8 --max-model-len 133120
        --tool-call-parser glm47 --enable-auto-tool-choice --reasoning-parser glm47
        --limit-mm-per-prompt '{"image":1,"video":0}'
        --speculative-config '{"num_speculative_tokens":3,"method":"deepseek_mtp"}'
    )
    ```

    ## 3. 在 P 节点配置 UCM 并启动 Prefill

    如果使用标准引擎镜像，先在 **P 容器**内按[安装说明](../../quick_start/index.md#vllm-ascend-wheel)安装匹配 A5 和 vLLM-Ascend 0.30.0 的 UCM。使用已包含 UCM 的镜像可跳过安装。

    创建 `/workspace/ucm.yaml`。`Cache|Posix` 将缓存写入 P 宿主机的 `/data/ucm/glm53flash`，D 无需挂载 P 的缓存目录。请按实际磁盘预算调整 `posix_capacity_gb`，示例值为 10240 GiB。

    ```bash
    mkdir -p /workspace/storage/glm53flash
    cat > /workspace/ucm.yaml <<'EOF'
    ucm_connectors:
      - ucm_connector_name: "UcmPipelineStore"
        ucm_connector_config:
          store_pipeline: "Cache|Posix"
          storage_backends: "/workspace/storage/glm53flash"
          posix_capacity_gb: 10240
          posix_io_engine: "psync"
          posix_data_trans_concurrency: 32
    EOF
    ```

    在同一终端启动 Prefill。`MultiConnector` 组合了两个连接器。`MooncakeConnectorV2` 负责将当前请求的 KV 传给 D，`UCMConnector` 使用 `kv_both` 读写外部缓存。

    ```bash
    export VLLM_HOST_IP="$P_IP" HCCL_IF_IP="$P_IP" HCCL_BUFFSIZE=3072
    export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
    export ENABLE_UCM_PATCH=1

    vllm serve /workspace/model "${common_args[@]}" \
        --port 8000 --data-parallel-size 1 --tensor-parallel-size 8 \
        --enable-prefix-caching --gpu-memory-utilization 0.9 \
        --max-num-seqs 256 --max-num-batched-tokens 24576 \
        --compilation-config '{"cudagraph_capture_sizes":[1,2,4,8,16,32,64,128,256,512]}' \
        --additional-config '{
            "enable_cpu_binding": true, "enable_flashcomm1": true,
            "enable_dsa_cp": true, "enable_fused_mc2": 1,
            "enable_shared_expert_dp": true, "multistream_overlap_shared_expert": true
        }' \
        --kv-transfer-config '{
            "kv_connector": "MultiConnector", "kv_role": "kv_producer", "engine_id": "0",
            "kv_connector_extra_config": {
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_producer", "kv_port": 30100,
                        "kv_connector_extra_config": {
                            "prefill": {"dp_size": 1, "tp_size": 8},
                            "decode": {"dp_size": 8, "tp_size": 1}
                        }
                    },
                    {
                        "kv_connector": "UCMConnector", "kv_role": "kv_both",
                        "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                        "kv_connector_extra_config": {"UCM_CONFIG_FILE": "/workspace/ucm.yaml"}
                    }
                ]
            }
        }'
    ```

    ## 4. 在 D 节点启动 Decode

    在 **D 容器**内启动 8 个 rank。每个 rank 绑定同编号的 NPU，监听 `8000 + rank`，共用 DP RPC 端口 `12321`。D 只启用 Mooncake 接收端，关闭前缀缓存。

    ```bash
    export VLLM_HOST_IP="$D_IP" HCCL_IF_IP="$D_IP" HCCL_BUFFSIZE=1024
    export ENABLE_UCM_PATCH=0

    for rank in {0..7}; do
        ASCEND_RT_VISIBLE_DEVICES="$rank" vllm serve /workspace/model "${common_args[@]}" \
            --port "$((8000 + rank))" --data-parallel-rank "$rank" \
            --data-parallel-size 8 --tensor-parallel-size 1 \
            --data-parallel-address "$D_IP" --data-parallel-rpc-port 12321 \
            --no-enable-prefix-caching --gpu-memory-utilization 0.95 \
            --max-num-seqs 40 --max-num-batched-tokens 160 \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --additional-config '{
                "enable_shared_expert_dp": true, "multistream_overlap_shared_expert": true,
                "recompute_scheduler_enable": true,
                "ascend_compilation_config": {"enable_npugraph_ex": true, "enable_static_kernel": true}
            }' \
            --kv-transfer-config '{
                "kv_connector": "MooncakeConnectorV2",
                "kv_role": "kv_consumer", "kv_port": 30800,
                "kv_connector_extra_config": {
                    "prefill": {"dp_size": 1, "tp_size": 8},
                    "decode": {"dp_size": 8, "tp_size": 1}
                }
            }' > "decode-$rank.log" 2>&1 &
    done
    wait
    ```

    保留两个服务终端。若某个 Decode 端口未就绪，在 D 容器内查看对应的 `/workspace/decode-<rank>.log`。

    ## 5. 在 P 节点启动代理

    在 **P 宿主机**新开终端，进入正在运行的容器。

    ```bash
    docker exec -it glm53flash bash
    ```

    在容器内检查 1 个 Prefill 和 8 个 Decode 端口，等全部返回 HTTP 200 后再启动代理。

    ```bash
    curl -fsS "http://$P_IP:8000/health"
    for port in {8000..8007}; do
        curl -fsS "http://$D_IP:$port/health" || echo "Decode $port unavailable"
    done
    ```

    在同一终端运行 vLLM-Ascend 的示例代理。若镜像未包含示例，请先将对应版本的 [代理脚本](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py) 放到下面的目录。`decoder_hosts` 中的 8 个地址都指向同一台 D，依次对应端口 `8000–8007`。

    ```bash
    cd /vllm-workspace/vllm-ascend/examples/disaggregated_prefill_v1
    decoder_hosts=()
    for rank in {0..7}; do
        decoder_hosts+=("$D_IP")
    done

    python3 load_balance_proxy_server_example.py \
        --host "$P_IP" --port 8080 \
        --prefiller-hosts "$P_IP" --prefiller-ports 8000 \
        --decoder-hosts "${decoder_hosts[@]}" --decoder-ports {8000..8007}
    ```

    ## 6. 通过代理调用 API

    在**新的客户端终端**中将 `P_IP` 换成第 1 步的 P 节点地址，再执行以下命令。

    ```bash
    P_IP=192.0.2.10
    curl --fail "http://$P_IP:8080/healthcheck"
    curl --fail-with-body "http://$P_IP:8080/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{
            "model": "glm",
            "messages": [{"role": "user", "content": "How does KV cache speed up inference?"}],
            "max_tokens": 512,
            "temperature": 0
        }'
    ```

    `/healthcheck` 应返回 `prefill_instances: 1` 和 `decode_instances: 8`。聊天请求应返回 HTTP 200，响应中包含 `choices`。若要确认 UCM 复用了外部缓存，请按[验证外部缓存](../../observability/verify-cache.md)重放长前缀请求，检查 P 侧的命中和加载记录。
