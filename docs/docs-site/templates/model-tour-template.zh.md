# <模型名称>

!!! info "文档基线"
    - **UCM 版本**: `<已实测验证的 UCM 版本，例如 v0.11.0>`
    - **推理引擎**: <span class="ucm-baseline-engines" data-ucm-baseline-engines>vLLM-Ascend (`<ver1>`, `<ver2>`) · vLLM (`<ver3>`)</span>

## 概览

<!-- 可选：用 1-2 句话补充跨硬件或跨版本的总体说明。不要在下方第 1–5 节正文中写“请选择对应页签”等引导语。 -->

| 硬件平台 | 推理引擎镜像版本 | 权重 / 量化版本 |
| --- | --- | --- |
| A2 | `vLLM-Ascend <ver1> / <ver2>` | [<模型量化权重名>](<modelscope-or-hf-url>) |
| H100 | `vLLM <ver3>` | [<模型名称>](<huggingface-or-modelscope-url>) |

<div class="ucm-model-selector" data-ucm-model-selector data-catalog='[{"device": "a2", "versions": ["<ver1>", "<ver2>"]}, {"device": "h100", "versions": ["<ver3>"]}]'></div>

## 1. 支持特性与限制

<div class="ucm-variant" data-device="a2" data-version="<ver1>,<ver2>" markdown>

<!-- 填写该硬件与引擎版本下支持的特性（如 Prefix Cache、PD 分离、MTP、并行策略等）与已知限制，暂缺时可留简短待补充占位。 -->

</div>

<div class="ucm-variant" data-device="h100" data-version="<ver3>" markdown>

<!-- 填写该硬件与引擎版本下支持的特性与已知限制，暂缺时可留简短待补充占位。 -->

</div>

## 2. 启动 Docker 容器

<!-- 同一（硬件、引擎版本）下优先共用同一套容器启动命令；仅当 PD 分离等场景的挂载、环境变量或启动方式确实存在差异时，才在此处区分。 -->

<div class="ucm-variant" data-device="a2" markdown>

<!-- 填写宿主机镜像选择说明（链接 ../../../quick_start/index.md）与 Docker 容器启动命令。 -->

</div>

<div class="ucm-variant" data-device="h100" markdown>

<!-- 填写 H100 宿主机 Docker 容器启动命令。 -->

</div>

## 3. 配置 UCM

<!-- 同一（硬件、引擎版本）下优先共用同一套 UCM 配置；仅当存在真实配置差异（如 Connector v1/v2、HiCache/Linker 或 PD 专用配置）时使用局部 === Tab 或小节区分。
     参数定义请链接 ../../../../reference/config-parameters.md。 -->

<!-- 在此填写容器内生成 UCM 配置文件的命令及关键参数说明。 -->

## 4. 启动推理服务

<!-- 使用 ### 4.1 / ### 4.2 子标题区分不同部署形态（如混合部署与 PD 分离）。
     如有接入方式或配置变体切换需求，可在步骤内使用局部 === Tab。 -->

<div class="ucm-variant" data-device="a2" data-version="<ver1>,<ver2>" markdown>

### 4.1 混合部署（Mixed Prefill/Decode）

<!-- 可选附上游官方指南链接 + 混部/单机服务拉起命令。 -->

### 4.2 PD 分离（PD Disaggregation）

<!-- 如已验证 PD 分离，在此填写 Prefill、Decode 与代理启动命令。 -->

</div>

<div class="ucm-variant" data-device="h100" data-version="<ver3>" markdown>

<!-- 填写 H100 服务拉起命令。 -->

</div>

## 5. 调用 API

<!-- 填写健康检查、模型列表查询与推理请求验证命令及预期结果。
     如不同硬件/版本的端口或模型名存在差异，仅对差异部分使用 .ucm-variant 包裹。 -->
