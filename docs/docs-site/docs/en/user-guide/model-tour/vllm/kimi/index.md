# Kimi

Moonshot AI Kimi model tutorials currently published by vLLM Ascend.

The [support matrix](../../../support-matrix/index.md) lists Kimi-K3 and Kimi-K3.1-Pro on A5 950DT,
with vLLM-Ascend 0.34.0rc1. This page covers exactly those combinations. An official engine tutorial establishes engine usage; it does not
independently verify UCM external-cache behavior for that model.

=== "A5 950DT"

    === "Kimi-K3"

        Deploy `Kimi-K3` with UCM on vLLM-Ascend using a prebuilt Docker image on 950DT products. The validated mixed deployment spans four nodes with eight devices per node (DP4/TP8). Kimi K3 requires Model Runner V2, so keep `VLLM_USE_V2_MODEL_RUNNER=1` on every node.

        ## 1. Start the Docker container

        Set `MODEL_PATH` to the local model directory and copy a 950DT-compatible **UCM image** reference from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node**:

        ```bash
        export MODEL_PATH=/data/weights/Kimi-K3
        export IMAGE='<full 950DT UCM image reference from Quickstart>'
        export CONTAINER_NAME=kimik3-ucm-950dt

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
            -v "$MODEL_PATH:/data/weights/Kimi-K3:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        ## 2. Configure UCM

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

        ## 3. Launch the service

        For serving parameters, refer to the [official vLLM-Ascend guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Kimi-K3.html). Start Node 0 first, then the worker nodes.

        **Node 0**

        ```bash
        # Values that must be adapted to the target environment.
        export MODEL_PATH=<YOUR_MODEL_PATH>
        export LOCAL_IP=<NODE0_LOCAL_IP>
        export NIC_NAME=<NODE0_NIC_NAME>
        export PORT=<SERVICE_PORT>
        export RPC_PORT=<DP_RPC_PORT>
        export DRAFT_MODEL_PATH=<YOUR_DRAFT_MODEL_PATH>

        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_BUFFSIZE=800
        export HCCL_IF_IP=$LOCAL_IP
        export HCCL_SOCKET_IFNAME=$NIC_NAME
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export GLOO_SOCKET_IFNAME=$NIC_NAME
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":7,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":true}' \
          "$DRAFT_MODEL_PATH"
        )"

        vllm serve $MODEL_PATH \
            --served-model-name kimi-k3 \
            --port $PORT \
            --allowed-local-media-path / \
            --trust-remote-code \
            --tensor-parallel-size 8 \
            --data-parallel-size 4 \
            --data-parallel-size-local 1 \
            --data-parallel-address $LOCAL_IP \
            --data-parallel-rpc-port $RPC_PORT \
            --enable-prefix-caching \
            --enable-expert-parallel \
            --max-num-seqs 16 \
            --max-model-len 131072 \
            --max-num-batched-tokens 24576 \
            --gpu-memory-utilization 0.9 \
            --speculative-config "$SPECULATIVE_CONFIG" \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --mm-processor-cache-gb 0 \
            --additional-config '{"enable_cpu_binding":true, "enable_flashcomm1":true}' \
            --mm-encoder-tp-mode data \
            --limit-mm-per-prompt '{"vision_chunk": 2}' \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'
        ```

        **Nodes 1-3**

        Set `LOCAL_IP` and `NIC_NAME` to the current node, `NODE0_IP` to Node 0, and `DP_START_RANK` to `1`, `2`, or `3`.

        ```bash
        export MODEL_PATH=<YOUR_MODEL_PATH>
        export LOCAL_IP=<WORKER_LOCAL_IP>
        export NODE0_IP=<NODE0_LOCAL_IP>
        export NIC_NAME=<WORKER_NIC_NAME>
        export PORT=<SERVICE_PORT>
        export RPC_PORT=<DP_RPC_PORT>
        export DP_START_RANK=<1_OR_2_OR_3>
        export DRAFT_MODEL_PATH=<YOUR_DRAFT_MODEL_PATH>

        export VLLM_USE_V2_MODEL_RUNNER=1
        export HCCL_BUFFSIZE=800
        export HCCL_IF_IP=$LOCAL_IP
        export HCCL_SOCKET_IFNAME=$NIC_NAME
        export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
        export GLOO_SOCKET_IFNAME=$NIC_NAME
        export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
        export ENABLE_UCM_PATCH=1
        export UCM_LOG_PATH=/data/ucm/log

        SPECULATIVE_CONFIG="$(
          printf \
          '{"method":"dspark","model":"%s","num_speculative_tokens":7,"draft_tensor_parallel_size":8,"draft_sample_method":"greedy","enforce_eager":true}' \
          "$DRAFT_MODEL_PATH"
        )"

        vllm serve $MODEL_PATH \
            --headless \
            --served-model-name kimi-k3 \
            --port $PORT \
            --allowed-local-media-path / \
            --trust-remote-code \
            --tensor-parallel-size 8 \
            --data-parallel-size 4 \
            --data-parallel-size-local 1 \
            --data-parallel-start-rank $DP_START_RANK \
            --data-parallel-address $NODE0_IP \
            --data-parallel-rpc-port $RPC_PORT \
            --enable-prefix-caching \
            --enable-expert-parallel \
            --max-num-seqs 16 \
            --max-model-len 131072 \
            --max-num-batched-tokens 24576 \
            --gpu-memory-utilization 0.9 \
            --speculative-config "$SPECULATIVE_CONFIG" \
            --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
            --mm-processor-cache-gb 0 \
            --additional-config '{"enable_cpu_binding":true, "enable_flashcomm1":true}' \
            --mm-encoder-tp-mode data \
            --limit-mm-per-prompt '{"vision_chunk": 2}' \
            --enable-auto-tool-choice \
            --reasoning-parser kimi_k3 \
            --tool-call-parser kimi_k3 \
            --tokenizer-mode kimi_k3 \
            --kv-transfer-config '{
                "kv_connector": "UCMConnector",
                "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
                "kv_role": "kv_both",
                "kv_connector_extra_config": {
                    "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
                }
            }'
        ```

        `--kv-transfer-config` connects vLLM to UCM and specifies the configuration file created above:

        | Field | Purpose |
        | --- | --- |
        | `kv_connector` | Selects `UCMConnector`. |
        | `kv_connector_module_path` | Specifies the connector module: `ucm.integration.vllm.ucm_connector`. |
        | `kv_role` | `kv_both` enables both cache loading and saving. |
        | `kv_connector_extra_config.UCM_CONFIG_FILE` | Points to `/workspace/ucm_config_example.yaml`. |

        ## 4. Call the API

        Once all four DP ranks are ready, open a **second host terminal** and send the request to the Node 0 API endpoint:

        ```bash
        curl --fail http://<NODE0_LOCAL_IP>:<SERVICE_PORT>/v1/models

        curl --fail-with-body http://<NODE0_LOCAL_IP>:<SERVICE_PORT>/v1/chat/completions \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "kimi-k3",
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

        Expect HTTP 200 and a chat completion response containing the `choices` field. Nodes 1 through 3 are headless workers and do not accept HTTP requests directly.

    === "Kimi-K3.1-Pro"

        Deploy `Kimi-K3.1-Pro` with UCM on vLLM-Ascend using a prebuilt Docker image on 950DT products. Kimi K3.1 Pro runs as a PD-disaggregated cluster: one four-node Prefill instance and one four-node Decode instance.

        ## 1. Start the Docker container

        Set `MODEL_PATH` to the local model directory and copy a 950DT-compatible **UCM image** reference from [Quickstart](../../../quick_start/index.md#vllm-ascend) into `IMAGE`. Run on **every node**:

        ```bash
        export MODEL_PATH=/data/weights/Kimi-K3.1-Pro-w4a8-mxfp
        export IMAGE='<full 950DT UCM image reference from Quickstart>'
        export CONTAINER_NAME=kimik31pro-ucm-950dt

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
            -v "$MODEL_PATH:/data/weights/Kimi-K3.1-Pro-w4a8-mxfp:ro" \
            -v /data/ucm:/data/ucm \
            -e ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
            -e ENABLE_UCM_PATCH=1 \
            -e UCM_LOG_PATH=/data/ucm/log \
            --workdir /workspace \
            --entrypoint /bin/bash \
            "$IMAGE"
        ```

        ## 2. Configure UCM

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

        ## 3. Launch the service

        The [official guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Kimi-K3.1-Pro.html) provides one Prefill template and one Decode template, each using `MooncakeConnectorV2`. Keep those templates and add UCM to both:

        - Export `ENABLE_UCM_PATCH=1` and `UCM_LOG_PATH=/data/ucm/log` on every Prefill and Decode node.
        - Set the outer `kv_connector` to `MultiConnector` and append the UCM connector to the `connectors` list, after the `MooncakeConnectorV2` entry:

        ```json
        {
          "kv_connector": "UCMConnector",
          "kv_role": "kv_both",
          "kv_connector_module_path": "ucm.integration.vllm.ucm_connector",
          "kv_connector_extra_config": {
            "UCM_CONFIG_FILE": "/workspace/ucm_config_example.yaml"
          }
        }
        ```

        The outer `kv_role` stays `kv_producer` on Prefill and `kv_consumer` on Decode. For the chaining pattern and the proxy, see [PD disaggregation](../../../capabilities/pd-disaggregation/index.md).

        ## 4. Call the API

        Once the Prefill and Decode engines and the proxy are ready, open a **second host terminal** and send the request to the proxy:

        ```bash
        export SERVICE_URL="http://<PROXY_IP>:<PROXY_PORT>"

        curl --fail "$SERVICE_URL/v1/models"

        curl --fail-with-body "$SERVICE_URL/v1/chat/completions" \
            -H 'Content-Type: application/json' \
            -d '{
                "model": "kimi-k3.1-pro",
                "messages": [
                    {
                        "role": "user",
                        "content": "Explain the role of KV cache in large language model inference."
                    }
                ],
                "max_tokens": 1024
            }'
        ```

        Expect HTTP 200 and a chat completion response containing the `choices` field.
