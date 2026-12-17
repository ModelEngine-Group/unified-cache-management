# GLM-5.3-Flash on two nodes (1P1D)

=== "A5"

    Deploy [GLM-5.3-Flash-w8a8-mxfp8](https://www.modelscope.cn/models/Eco-Tech/GLM-5.3-Flash-w8a8-mxfp8) with vLLM-Ascend 0.30.0 on two A5 950DT servers with eight NPUs each. **1P1D** means one Prefill node (P) and one Decode node (D). Clients send requests to the proxy on port `8080` on P.

    | Node | Parallelism | API ports | KV cache handling |
    | --- | --- | --- | --- |
    | P · Prefill | DP1 / TP8 | `8000` | Load and save prefixes with UCM and send KV through Mooncake |
    | D · Decode | DP8 / TP1 | `8000–8007` | Receive KV through Mooncake with one NPU per rank |

    ## 1. Start the Docker containers

    Use the same weights and A5 image with `MooncakeConnectorV2` support on **both hosts**. Select an image in [Quickstart](../../quick_start/index.md#vllm-ascend) and set `IMAGE` to its full reference. Verify HCCL and Mooncake connectivity between the nodes.

    Run the following commands in Bash on each host. Replace `P_IP` and `D_IP` with the same pair of addresses on both hosts. Set `NIC` to the local interface for that address and `MODEL_PATH` to the local weights directory.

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

    ## 2. Set common parameters

    Run this block once **inside each container**. Keep the same Bash sessions open to reuse the `common_args` array. Continue with step 3 on P and skip to step 4 on D.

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

    ## 3. Configure UCM and start Prefill on P

    If you chose a standard engine image, follow the [installation instructions](../../quick_start/index.md#vllm-ascend-wheel) in the **P container** to install UCM for A5 and vLLM-Ascend 0.30.0. Skip installation if the image already includes UCM.

    Create `/workspace/ucm.yaml`. `Cache|Posix` writes to `/data/ucm/glm53flash` on P. D does not need access to this directory. Adjust `posix_capacity_gb` to your disk budget. The example uses 10240 GiB.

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

    Start Prefill in the same terminal. `MultiConnector` combines two connectors. `MooncakeConnectorV2` sends the current request's KV to D. `UCMConnector` uses `kv_both` to read and write the external cache.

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

    ## 4. Start Decode on D

    Start eight ranks in the **D container**. Each rank uses the NPU with the same index and listens on `8000 + rank`. All ranks share DP RPC port `12321`. D runs only the Mooncake consumer with prefix caching disabled.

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

    Leave both services running. If a Decode endpoint fails to start, check `/workspace/decode-<rank>.log` in the D container.

    ## 5. Start the proxy on P

    Open another terminal on the **P host** and enter the running container.

    ```bash
    docker exec -it glm53flash bash
    ```

    Check the Prefill endpoint and all eight Decode endpoints from the container. Wait for all nine to return HTTP 200 before starting the proxy.

    ```bash
    curl -fsS "http://$P_IP:8000/health"
    for port in {8000..8007}; do
        curl -fsS "http://$D_IP:$port/health" || echo "Decode $port unavailable"
    done
    ```

    Run the vLLM-Ascend example proxy in the same terminal. If the image omits the examples, place the matching [proxy script](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/examples/disaggregated_prefill_v1/load_balance_proxy_server_example.py) in the directory below first. All eight entries in `decoder_hosts` refer to the same D node, one for each port from `8000` to `8007`.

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

    ## 6. Call the API through the proxy

    In a **new client terminal**, replace `P_IP` with the Prefill address from step 1 and run the following commands.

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

    Expect `prefill_instances: 1` and `decode_instances: 8` from `/healthcheck`. The chat request should return HTTP 200 with a `choices` field. To verify external cache reuse, [replay a long prefix](../../observability/verify-cache.md) and check for UCM hits and completed loads on P.
