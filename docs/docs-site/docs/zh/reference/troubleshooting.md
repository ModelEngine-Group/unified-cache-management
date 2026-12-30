# 故障排查

## 交互式诊断 {#diagnosis}

选择现象，按检查结果继续。请替换命令中的占位符、路径、端口和时间。已有错误码可查[错误码参考](error-codes.md)。

<div id="ucm-diagnosis" markdown="1">

<nav hidden aria-label="诊断导航">
  <a href="#diag-start">← 上一步</a>
  <span></span>
  <a href="#diag-start">重新选择</a>
</nav>

<div id="diag-start" markdown="1">

**遇到了什么问题？**

- [UCM 预检不通过](#diag-precheck)
- [推理服务无法启动](#diag-startup)
- [推理过程中报错或崩溃](#diag-crash)
- [推理输出乱码](#diag-output)
- [存储带宽或时延不达标](#diag-storage)
- [接入 UCM 后性能下降](#diag-performance)
- [其他问题或暂时无法判断](#diag-other)

</div>

<div id="diag-precheck" markdown="1">

**预检 · 找出失败项**

在部署 UCM 的宿主机运行[环境预检](../toolkit/user/precheck.md)并且逐项检查。

```bash
ucm-toolkit run precheck
```

查看结果中是否有`WARN` 和 `FAIL` 的测试项目，核对配置修复后重跑。

- [有失败项，或要处理警告](#diag-environment)
- [环境通过，继续验证存储](#diag-storage)
- [环境通过，服务仍无法启动](#diag-startup)
- [预检已通过，验证服务](#diag-success)

</div>

<div id="diag-environment" markdown="1">

**预检 · 按失败项修正并重跑**

参考文档[环境预检](../toolkit/user/precheck.md)核对操作系统、内核和加速器驱动。

```bash
cat /etc/os-release
uname -a
df -h /dev/shm
lscpu | grep 'CPU(s)'
arch
free -h
# for cuda
npu-smi info
# for cann
nvidia-smi
```

修正后重跑相同检查，对比两份报告。原来有带宽警告时还需单独复测带宽。

```bash
ucm-toolkit run precheck --skip-bandwidth --json > precheck-after.json
cat precheck-after.json
```

下一步

- [仍有失败项，整理两份报告](#diag-report)
- [环境已通过，复测存储](#diag-storage)
- [环境已通过，验证服务](#diag-success)

</div>

<div id="diag-startup" markdown="1">

**服务启动 · 定位异常**

在日志中查找异常，多进程日志中先看首个失败的 worker，后续退出消息可能只是连带现象。

```bash
grep -niE 'failed|failure|error|traceback' <日志文件>
```

必要时启动 DEBUG 日志，可参考[日志调试](#ucm-logs)。

下一步

- [ValueError 提示 Set posix_capacity_gb](#diag-capacity)
- [配置路径、connector、管线或 -50000](#diag-config)
- [内存不足、存储错误或超时](#diag-runtime)
- [没有明确错误，先做环境预检](#diag-precheck)
- [已检查环境，仍无法定位](#diag-report)

</div>

<div id="diag-capacity" markdown="1">

**启动校验 · 显式填写 Posix 容量**

```text
ValueError: Set posix_capacity_gb in ucm_connector_config ...
```

当前 vLLM UCM Connector 检查 `ucm_connectors[0]`。当此项为 `UcmPipelineStore` 且管线为 `Cache|Posix` 或 `Posix` 时，省略 `posix_capacity_gb`、留空或写成 `null`、`""` 都会使初始化失败。这里没有自动推算的容量默认值。

在服务容器内用 `df -h /mnt/ucm-cache` 核对实际挂载和配额。修改 `UCM_CONFIG_FILE` 指向的 YAML，将字段放在 `storage_backends` 同级。假设可分给 UCM 的总预算为10T，配置片段如下。

```yaml
ucm_connectors:
  - ucm_connector_name: UcmPipelineStore
    ucm_connector_config:
      store_pipeline: "Cache|Posix"
      storage_backends: /mnt/ucm-cache
      posix_capacity_gb: 10240
```

- 多实例共享后端，推荐配置同样的 posix_capacity_gb。创建文件系统时设置容量超过给每个子目录预设容量 posix_capacity_gb 之和。
- 默认 KV 缓存用量达到预算的 70% 时开始回收，示例约为7T。仅在另有清理机制时考虑显式填写数值 `0`，它会关闭容量回收，缓存仍会写入。

修改参数后重启服务并核对日志中的配置是否生效。

下一步

- [初始化成功，验证缓存读写](#diag-success)
- [仍在加载错误的配置](#diag-config)
- [仍然失败，整理日志和配置](#diag-report)

</div>

<div id="diag-config" markdown="1">

**配置加载 · 核对服务实际读取的 YAML**

在服务容器内检查 `kv_connector_extra_config.UCM_CONFIG_FILE` 指向的文件，核对挂载路径、读权限、YAML 语法及字段类型。以下示例只检查语法。

```bash
python -c "import yaml; yaml.safe_load(open('/workspace/ucm.yaml'))"
```

按[配置问题](#ucm-config)核对参数。

下一步

- [出现 Set posix_capacity_gb](#diag-capacity)
- [恢复正常](#diag-success)
- [仍然失败](#diag-report)

</div>

<div id="diag-crash" markdown="1">

**运行崩溃 · 按时间对齐服务和系统日志**

记录崩溃时间、时区、节点、worker 和请求 ID。取故障前后各几分钟的日志，确保覆盖第一条异常和完整堆栈。

```bash
docker logs --since "2026-12-11T14:25:00+08:00" --until "2026-12-11T14:35:00+08:00" <容器名> > crash.log 2>&1
grep -niE 'failed|failure|error|traceback|exception|abort|core' crash.log
```

在宿主机检查对应时间段的内核事件，确认进程是否被 OOM Killer 终止。比对进程和显存占用，昇腾用 `npu-smi info`，CUDA 用 `nvidia-smi`。

```bash
dmesg -T | grep -iE 'npu|ascend|nvrm|oom|out of memory|killed process|error' | tail -50
```

- [出现 UCM 错误码、KV 读写失败或 OOM](#diag-runtime)
- [出现驱动或设备异常，核对环境](#diag-environment)
- [原因不明，整理崩溃现场](#diag-report)

</div>

<div id="diag-runtime" markdown="1">

**运行错误 · 根据错误码选择检查项**

- `-50001` 或系统 OOM 先查主机可用内存、容器限制和各实例的 Cache 预算。设备显存不足时另查模型和引擎的显存占用。
- `-50002`、`-50009` 或 `dump kv cache failed` 先查挂载、权限、空间和[存储健康状态](../user-guide/observability/health-metrics.md)。`-50010` 还要比对 I/O 时延与负载。
- 详细处理见[运行时问题](#ucm-runtime)、[文件描述符耗尽](#open-file-limit)和[错误码参考](error-codes.md)。

一些相关查询命令如下
```bash
free -h
df -h /dev/shm /mnt/ucm-cache
findmnt -T /mnt/ucm-cache
ls -ld /mnt/ucm-cache
```

- [存储链路异常](#diag-storage)
- [修正后已恢复](#diag-success)
- [仍然失败](#diag-report)

</div>

<div id="diag-output" markdown="1">

**推理乱码 · 是否是 UCM 缓存的问题**

首先查看[版本发布说明](https://github.com/ModelEngine-Group/unified-cache-management/releases)，核对模型、引擎版本和已知约束。

对照实验，固定模型版本、分词器、提示词和采样参数，保留同一份请求参数`request.json`。发送请求后观测缓存是在外存命中或在HBM命中，`hit hbm` 表示引擎显存命中，`hit external` 表示外部缓存命中。

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' -d @request.json
```

查询命中情况。
```bash
grep -E 'request_id.*hit' <日志文件> | tail -50
```

启动对照服务，移除 UCM 接入参数`--kv-transfer-config`，关闭引擎前缀缓存`--no-enable-prefix-caching`，保留其余启动参数。分别向原服务和对照服务发送同一请求。

```bash
vllm serve <模型名> --no-enable-prefix-caching
```

```bash
curl -s http://127.0.0.1:8001/v1/chat/completions -H 'Content-Type: application/json' -d @request.json
```

也可以通过监控指标查看从缓存命中的token数量。
```bash
curl -s 'http://127.0.0.1:8000/metrics' | grep -E 'prefix_cache_hits_total|external_prefix_cache_hits_total'
```

- [关闭缓存后正常，继续区分 HBM 和外部缓存](#diag-isolate)
- [无缓存时仍乱码，检查模型和解码](#diag-decoding)
- [暂时无法复现](#diag-report)

</div>

<div id="diag-isolate" markdown="1">

**推理乱码 · 单独验证引擎前缀缓存**

保持不接入 UCM，仅打开引擎前缀缓存，再重复发送原请求。

```bash
vllm serve <模型名> --enable-prefix-caching
```

若仅原服务在外部命中时异常，优先保留两组对照输出、请求 ID 和命中日志，上报研发定位问题。仅 HBM 命中时也异常，则继续检查引擎和模型。

- [按版本约束调整后恢复](#diag-success)
- [只在外部命中时异常，提交对照结果](#diag-report)
- [继续核对模型与请求](#diag-decoding)

</div>

<div id="diag-decoding" markdown="1">

**推理乱码 · 对照模型、解码参数和停止条件**

检查权重精度、分词器、请求参数是否与当前模型版本配套。保留原提示词，逐项变更 `temperature`、`top_p`、`top_k` 和各项惩罚参数到模型推荐值。


- [输出已恢复](#diag-success)
- [仍乱码，整理请求与输出](#diag-report)

</div>

<div id="diag-storage" markdown="1">

**存储基线 · 区分带宽不足、抖动和高时延**

在同一挂载点下创建有充足空间的独立测试目录。带宽测试会产生真实读写。固定块大小、并发和读写比例。预检可测带宽，时延从 vdbench 等工具测试。

```bash
ucm-toolkit run precheck --mount-path /mnt/ucm-cache-test --json
```

使用 vdbench 时先确认 Java 和参数文件，仅对测试目录施压。

创建vdbench的配置文件`test.conf`填入以下内容：
```bash
messagescan=no
fsd=fsd1,anchor=<file_path>,openflags=o_direct,depth=1,width=4096,files=1,size=8M
fwd=fwd1,fsd=fsd1,operation=write,fileio=random,fileselect=random,xfersize=180k,threads=256
rd=rd1,fwd=fwd1,elapsed=180,interval=1,depth=1,format=yes,fwdrate=max
```
修改配置文件，执行以下测试项进行多次不同的测试。
1. 修改 operation=write 为 read 和 write，分别测试读写速率。
2. 修改 xfersize=64k 为 64k、180k 和 1M，分别测试不同IO大小的带宽性能。
3. 修改完成后，执行测试

```bash
./vdbench -f test.conf
```

示例目标为带宽 ≥ 10 GB/s、时延 ≤ 0.5ms、波动 ≤ 10%。按现场目标和相同的波动统计口径判断。

<fieldset id="diag-measures" hidden>
<legend>按实测值判断（选填）</legend>
<label>带宽（GB/s）<input type="number" name="bandwidth" min="0" step="any" placeholder="实测值"></label>
<label>时延（ms）<input type="number" name="latency" min="0" step="any" placeholder="实测值"></label>
<label>波动（%）<input type="number" name="jitter" min="0" step="any" placeholder="实测值"></label>
<label>最低带宽<input type="number" name="minBandwidth" min="0" step="any" value="10" required></label>
<label>最高时延<input type="number" name="maxLatency" min="0" step="any" value="0.5" required></label>
<label>最大波动<input type="number" name="maxJitter" min="0" step="any" value="10" required></label>
<output aria-live="polite"></output>
</fieldset>

- [间歇跌到零或波动过大](#diag-flow)
- [带宽持续偏低，检查网络和挂载](#diag-mount)
- [无法挂载或持续无流量](#diag-link)
- [带宽达标但时延过高](#diag-latency)
- [存储达标，继续分析推理性能](#diag-load)
- [存储达标，验证服务](#diag-success)

</div>

<div id="diag-flow" markdown="1">

**流量抖动 · 核对端到端流控**

对照同一份网络规划逐端核对。下列数值仅适用于采用该方案的部署，修改前由网络和存储管理员确认设备支持及优先级映射。

| 位置 | 检查项 |
| --- | --- |
| RDMA 存储端 | 示例 MTU 大于 4200，推荐 5500。核对 DSCP 和 DFC 3 |
| DataTurbo 存储端 | 示例 MTU 5500、PFC 优先级 4。核对 DSCP 和逻辑端口优先级 |
| 每台主机 | 核对 MTU、DSCP 映射、PFC 和 ETS。检查是否误开全局流控或对所有优先级开启 PFC |
| 交换机 | 核对 DSCP、DFC、ETS 和规划中的 ECN 设置，确保各端映射一致 |

测试前后比较 pause、丢包和错误计数。持续增长时检查拥塞和链路速率。`mlnx_qos` 适用于配套的 Mellanox / NVIDIA 网卡。

```bash
ip link show <网卡名>
mlnx_qos -i <网卡名>
ethtool -a <网卡名>
ethtool -S <网卡名> | grep -iE 'pause|discard|error'
```

- [调整后复测](#diag-retest)
- [端口或链路异常](#diag-link)

</div>

<div id="diag-mount" markdown="1">

**带宽不足 · 先测网络，再查挂载**

RDMA 环境先测裸网络。服务端先运行第一条，客户端用本机设备、GID 和服务端存储网卡 IP 运行第二条。100GE 链路可用 80–90 Gbps 作参考，按实际链路和负载判断。

```bash
ib_write_bw -d <RDMA设备名> -x <GID编号> -F --report_gbits
```

```bash
ib_write_bw -d <RDMA设备名> -x <GID编号> -F --report_gbits <服务端IP>
```

裸网络正常时核对客户端配置。

```bash
findmnt -T /mnt/ucm-cache-test
cat /etc/os-release
uname -r
```

- **NFS over RDMA** 核对挂载选项和内核对 `nconnect` 的支持。采用 8 连接方案时检查是否为 `nconnect=8`。部分 KylinOS 版本上限可能为 2，按实际支持值复测。
- **DataTurbo** 在客户端 `/opt` 下对应版本的管理工具中查看有效链路数。若规划为 6 条，检查有无缺失或离线链路。
- **其他存储** 按后端要求核对并发、吞吐配额和实际挂载路径。

**根据检查结果继续**

- [链路中断或裸网络明显偏低](#diag-link)
- [链路存在抖动](#diag-flow)
- [挂载和链路已核对，复测](#diag-retest)

</div>

<div id="diag-link" markdown="1">

**链路异常 · 检查端口、物理连接和驱动**

在主机查看 `Link detected`、协商速率和驱动版本，比较测试前后的 CRC、物理层错误及断链计数。

```bash
ethtool <网卡名>
ethtool -i <网卡名>
ethtool -S <网卡名> | grep -iE 'crc|align|phy|link_down'
```

若端口断开或错误持续增长，请现场人员核对光模块指示灯、线缆和交换机端口，或在存储 iBMC 的「系统管理 → 网络连接配置」查看端口状态。设备缺失或驱动不匹配时先恢复网卡驱动。

- [已恢复连接，重新测试](#diag-retest)
- [仍不通，整理端口和驱动信息](#diag-report)

</div>

<div id="diag-latency" markdown="1">

**时延偏高 · 检查排队和同步写入**

对齐测试时段，查看客户端和存储端的 I/O 队列、设备等待时间、并发负载及同步写入设置。对网络文件系统还要查服务端指标。对照相同读写比例和时延分位数，避免用平均值对比 P99。

```bash
iostat -xz 1 5
findmnt -T /mnt/ucm-cache-test
```

若高时延只在共享负载下出现，先隔离其他作业后重测。保留业务所需的写入一致性保证。

- [重新测试](#diag-retest)
- [仍偏高，整理时延和负载数据](#diag-report)

</div>

<div id="diag-retest" markdown="1">

**存储复测 · 比较调整前后的结果**

使用原测试目录、参数文件和并发度重复测试，保留两次报告。带宽、时延、波动均满足业务目标后再评估推理性能。

- [回到基线，录入新结果](#diag-storage)
- [达标，继续分析推理性能](#diag-load)
- [达标，验证服务](#diag-success)
- [仍不达标，整理测试报告](#diag-report)

</div>

<div id="diag-performance" markdown="1">

**性能下降 · 确认环境和存储基线**

先确认宿主机预检通过，缓存挂载点在相同负载下达到业务带宽和时延目标。缺少基线时先补测。

```bash
ucm-toolkit run precheck
```

记录性能下降的开始时间、请求量和首 token 时延（TTFT）。

- [预检存在失败项](#diag-precheck)
- [存储联通性测试](#diag-storage)
- [两项均通过](#diag-load)

</div>

<div id="diag-load" markdown="1">

**性能下降 · 对齐日志、请求量和排队时间**

先找下降时段的日志是否有报错。

```bash
grep -niE 'failed|failure|error|traceback' <日志文件> | head -100
```

无异常时按[接入指标监控](../user-guide/observability/metrics.md)配置 Prometheus 和 Grafana，确认抓取目标为 `UP`。发送请求后检查 `/metrics`，在同一模型和实例范围内对比前后两个窗口。判断是否持续积压、实际推理并发、性能下降是否来自排队、输入输出负载变化。

```bash
curl -s http://127.0.0.1:8000/metrics | grep -E '^vllm:(num_requests_|request_queue_time|prompt_tokens|generation_tokens)' | head -20
```

监控指标的解释参考[指标清单](../user-guide/observability/metrics-reference.md)。

- [出现运行错误，按时间查日志](#diag-crash)
- [请求激增或持续排队，降低负载后复测](#diag-compare)
- [负载平稳，检查缓存可复用性](#diag-reuse)

</div>

<div id="diag-reuse" markdown="1">

**性能下降 · 检查输入长度、命中和公共前缀**

UCM 出效果建议长上下文、高命中率，一般推荐平均输入长度 80k+、外部命中率 70%+。请用业务运行时的监控指标判断，实际客户的业务场景是否是适合 UCM 的使用场景。

在 Grafana 的 vLLM 总览中查看输入长度分布和命中趋势。下列 PromQL 分别估算一小时内平均输入 token 数，以及 UCM 命中 token 占 Connector 查询 token 的比例。确认分母大于零，并按同一服务过滤。指标缺失时先查[指标清单](../user-guide/observability/metrics-reference.md)。

外部缓存命中率计算
```promql
sum(increase(vllm:external_prefix_cache_hits_total[$__range]))
/
sum(increase(vllm:prefix_cache_queries_total[$__range]))
```

所选时间段平均输入长度
```promql
sum(increase(vllm:request_prompt_tokens_sum[$__range]))
/
sum(increase(vllm:request_prompt_tokens_count[$__range]))
```

检查同一请求的 `hit hbm` 和 `hit external`。HBM 已覆盖的前缀会减少外部复用机会。若两者都低，需判断是否是用户使用场景不适合使用 UCM。

- [外部命中始终为零](#diag-miss)
- [输入偏短或公共前缀少，对照复测](#diag-compare)
- [输入和命中符合预期，检查服务参数](#diag-compare)

</div>

<div id="diag-miss" markdown="1">

**外部缓存未命中 · 隔离 HBM 影响**

按[外部缓存验证](../user-guide/observability/verify-cache.md)发送含多个完整块的提示词。确认写入成功，保留缓存目录，重启测试引擎清空 HBM 后重放相同请求。

```bash
grep -E 'total_blocks_num|hit hbm|hit external|dump kv cache failed' <日志文件> | tail -50
```

- [出现读写错误](#diag-runtime)
- [恢复命中，复测性能](#diag-compare)
- [仍未命中，整理两次请求日志](#diag-report)

</div>

<div id="diag-compare" markdown="1">

**性能复测 · 控制变量并对比结果**

记录启动参数，按[配置参数](config-parameters.md)核对容量和超时。固定输入集、并发、缓存预热状态和测试时长，每次只调整一项。比较接入 UCM 前后及调整前后的 TTFT、吞吐、排队和命中情况。共享启动参数前请移除凭据。


- [负载平稳后继续核对命中](#diag-reuse)
- [达到预期](#diag-success)
- [仍然劣化，整理对照数据](#diag-report)

</div>

<div id="diag-other" markdown="1">

**其他问题 · 建立可复现的基线**

先做主机环境预检，再在独立测试目录验证存储带宽。都通过时，记录问题发生时间、时区、影响范围、预期和实际结果，以及最短复现步骤。

```bash
ucm-toolkit run precheck
```

- [预检失败](#diag-precheck)
- [需要测存储或带宽不达标](#diag-storage)
- [问题发生时有错误日志](#diag-crash)
- [环境和存储正常，整理复现步骤](#diag-report)

</div>

<div id="diag-success" markdown="1">

**验证恢复 · 重放原请求**

用原启动命令和同一组请求复测，确认原始报错消失、输出符合预期。涉及缓存时按[外部缓存验证](../user-guide/observability/verify-cache.md)确认写入和后续命中。记录生效的改动和前后指标，再恢复日常日志级别。

- [复测仍有问题，整理诊断记录](#diag-report)
- [排查其他现象并清空记录](#diag-start)

</div>

<div id="diag-report" markdown="1">

**仍未解决 · 准备复现材料**

1. 记录发生时间和时区、影响范围、模型、UCM 和引擎版本、设备及并行方式。
2. 写出最短复现步骤、预期和实际结果、已尝试的调整及复测结论。
3. 保留首个异常前后的日志和完整堆栈。按问题补充预检前后报告、挂载与流控信息、vdbench 报告、对照请求或指标截图。

向维护者反馈前，移除账号、凭据、内部地址和敏感请求内容。

- [重新选择现象并清空记录](#diag-start)

</div>

<div class="diag-record" hidden>
  <label for="diag-notes">排查备注（选填）</label>
  <textarea id="diag-notes" rows="2" autocomplete="off" placeholder="记录时间、报错、已做的调整和复测结果，请先脱敏"></textarea>
  <button type="button">复制诊断记录</button>
  <span role="status"></span>
  <textarea hidden readonly rows="5" aria-label="待复制的诊断记录"></textarea>
  <small>记录包含排查路径、测量值和备注。仅保留在当前页面，重新选择现象或刷新会清空。</small>
</div>

</div>

## 快速查阅

| 现象 | 检查入口 |
| --- | --- |
| 安装或初始化失败 | [安装与构建](#ucm-install)或[配置问题](#ucm-config) |
| 服务可用但没有缓存复用 | [外部缓存验证](../user-guide/observability/verify-cache.md) |
| 存储操作被阻止 | [存储健康检查](../user-guide/observability/health-metrics.md) |
| 只有错误码 | [错误码参考](error-codes.md) |

## 常见问题

### 安装与构建 {#ucm-install}

#### 未设置 `PLATFORM` 环境变量

**日志**：

```
WARNING: PLATFORM environment variable is not set!
Please set PLATFORM to one of: cuda, ascend, ascend-a3, musa, maca
```

**原因**：构建 UCM 时需要指定 `PLATFORM`；未设置时默认为仅用于 CI 测试的 `simu` 模拟模式。

**处理方法**：

```bash
export PLATFORM=cuda       # For CUDA
export PLATFORM=ascend     # For Ascend A2
export PLATFORM=ascend-a3  # For Ascend A3
pip install -v -e . --no-build-isolation
```

#### 构建出现 CMake 错误

**原因**：缺少构建依赖，如 `cmake`、`gcc`，或 CUDA toolkit 不在搜索路径中。

**处理方法**：

1. 用 `cmake --version` 确认已安装 `cmake >= 3.18`。
2. 用 `nvcc --version` 确认 CUDA toolkit 可用。
3. 昇腾平台确认 CANN toolkit 已正确安装。

#### `pip install` 构建 Wheel 失败

**原因**：C++ 扩展需要完整的编译环境。使用 `--no-build-isolation` 时，当前环境仍必须具备所需构建工具。

**处理方法**：从[安装](../user-guide/quick_start/index.md)选择已发布的运行时镜像，或包含对应 backend extra 的 Wheel。

---

### 配置问题 {#ucm-config}

#### 启动时提示 `Set posix_capacity_gb`

vLLM 使用 `UcmPipelineStore` 的 `Cache|Posix` 或 `Posix` 管线时，需在 `ucm_connector_config` 下显式填写容量。省略或留空会触发启动校验。参见[容量配置示例和复测步骤](#diag-capacity)。

#### 错误码 -50000（InvalidParam）

**典型日志**：

```
invalid param ... InvalidParam(...)
```

**常见原因**：

- YAML 语法错误。
- 缺少必填参数。
- 参数类型错误，例如应为整数却提供字符串。

**处理方法**：

1. 用 `python -c "import yaml; yaml.safe_load(open('your_config.yaml'))"` 检查 YAML 语法。
2. 根据 [Pipeline Store](../developer-guide/cache-configuration/pipeline.md) 核对参数名。
3. 确保 `storage_backends` 是有效且非空的路径字符串。

#### 找不到 `UCM_CONFIG_FILE`

**日志**：

```
UCM config file not found: <path>
```

**原因**：`kv_connector_extra_config` 中的配置路径错误，或文件不存在。

**处理方法**：确认容器或服务进程能够访问该文件。使用 Docker 时，需要将文件挂载或复制到容器内。

#### 不支持的 connector 类型

**日志**：

```
Unsupported connector type: <name>
```

**原因**：`ucm_connector_name` 未注册。

**处理方法**：使用受支持的 connector 名称 `UcmPipelineStore`。

#### 未知 Store 管线

**日志**：

```
unknown store pipeline: <name>
```

**原因**：`store_pipeline` 未在 PipelineStore 注册表中注册。

**处理方法**：使用已注册管线，如 `"Cache|Posix"`、`"Cache|Ds3fs"` 或 `"Cache|Compress|Posix"`。完整注册表见 `ucm/store/pipeline/connector.py`。

---

### 运行时问题 {#ucm-runtime}

#### 错误码 -50001（OutOfMemory）

**常见原因**：

- Cache2 计算出的本机容量超出可用主机内存。
- 同节点多个 DP 实例分别分配 CacheStore buffer。
- MLA 模型需要更多共享内存。

**处理方法**：

1. 用 `free -h` 检查主机内存。
2. 用 `df -h /dev/shm` 检查共享内存。
3. 按本机 worker 数和主机可用内存调整 `cache_rank_capacity_gb`。
4. 按本机实际使用的 worker 数计算容量。KV 和 EC 的预算需要相加。

#### Cache2 主机内存注册失败

出现 `memfd host register failed` 时，查看设备号、内存段所属 rank、字节数和运行时错误码。
每个 worker 都需要注册自己的内存段（`local`）和同一域内其他 worker 的内存段（`peer`）。
可以尝试调小对应连接器的 `cache_rank_capacity_gb` 并重启服务。
如果仍然失败，请根据错误码排查设备运行时日志。

#### 错误码 -50002（OsApiError）

**常见原因**：

- `storage_backends` 目录不存在。
- 存储目录权限不足。
- 磁盘 I/O 或文件系统故障。

**处理方法**：

1. 用 `ls <storage_backends_path>` 确认路径存在。
2. 用 `touch <storage_backends_path>/test_file && rm <storage_backends_path>/test_file` 检查写入和删除权限。
3. 对 NFS，用 `mount | grep <path>` 检查挂载。
4. 用 `dmesg | tail` 或 `journalctl -xe` 检查系统日志。

#### 错误码 -50009（NoSpace）

**常见原因**：

- `storage_backends` 所在磁盘已满。
- `posix_capacity_gb` 超出实际磁盘容量。
- 未启用 GC，或回收速度不足。

**处理方法**：

1. 用 `df -h <storage_backends_path>` 检查空间。
2. 将 `posix_capacity_gb` 设为 UCM 可使用的最大文件系统容量，单位为 GiB。远端文件系统建议专供 UCM KV cache 使用，并按其可用总容量填写。
3. 确认回收阈值。容量设为正数时，默认在 KV cache 估算用量达到配置容量的 70% 时开始回收。

#### 错误码 -50010（Timeout）

**常见原因**：

- 网络或存储带宽异常，如 NFS 挂载性能下降。
- CPU 或 I/O 负载过高。
- `timeout_ms` 对当前工作负载过小。

**处理方法**：

1. 检查存储延迟、I/O 错误和 UCM 任务耗时。需要压测时，使用专门的测试目录及已批准的存储负载。
2. 用 `top` 或 `htop` 检查系统负载。
3. 网络 NFS 场景用 `ping` 和 `iperf` 检查网络。
4. 实测操作确实需要更长时限时，在 `ucm_connector_config` 内调整 `timeout_ms`（默认 30000 毫秒）；YAML 根节点的同名参数不会设置 Store I/O 超时。
5. 对 NFS，先结合客户端、服务端日志和存储部署要求检查挂载参数，再决定是否更改缓存或一致性设置。

---

### vLLM 集成问题

#### 前缀缓存没有命中

**日志**：

```
request_id: xxx, total_blocks_num: N, hit hbm: 0, hit external: 0
```

**原因**：首次请求没有可复用的外部块。后续请求还要求先前写入成功、token 前缀和模型标识匹配、提示词包含足够多的完整块，并使用相同缓存块布局。

**处理方法**：

1. 核对 `UCM_CONFIG_FILE` 路径及启动日志中的生效 Store 配置。
2. 确认写入完成，保留存储并重启引擎，再发送完全相同的多块提示词。参见[外部缓存验证](../user-guide/quick_start/index.md#vllm-verify-the-service-and-external-cache)。
3. 分别检查 UCM 命中 token、load 活动和原生 HBM 缓存命中；原生前缀缓存与外部 UCM 复用是不同路径。

#### `Unsupported device platform for UCMDirectConnector`

**原因**：当前平台既不是 CUDA，也不是昇腾 NPU。

**处理方法**：此错误描述的是当前选用的 vLLM direct connector 路径。应选择与设备匹配的 connector 和引擎，不能据此认为所有 UCM 组件都仅支持这两个平台。核对[支持矩阵](../user-guide/support-matrix/index.md)及所选构建。

#### KV dump/load 错误

**典型日志**：

```
dump kv cache failed. <error>
wait for dump kv cache failed. <error>
submit dump task failed. <error>
```

**原因**：Store 后端（Posix/NFS）在 KV cache 传输中遇到 I/O 错误。

**处理方法**：

1. 检查存储空间、权限和网络等后端健康状态。
2. 设置 `UC_LOGGER_LEVEL=debug` 查看传输日志：
   ```
   [UC][D] Cache task(...) dispatching.
   [UC][D] Posix task(...) dispatching.
   ```
3. 按[错误码参考](error-codes.md)定位具体错误。

#### 运行时开关返回 404、409 或 503，或关闭后没有效果

1. **404** — `/v1/ucm/runtime_mode` 路由未挂载。确认设置了 `ENABLE_UCM_PATCH=1`，且 vLLM API Server 版式受支持（vLLM ≤0.27 或 ≥0.30）；检查 API Server 日志中的 `Failed to install UCM runtime mode HTTP API`。
2. **409 / `supported: false`** — 当前内部 connector 不支持该开关（`use_lite`、inference duration monitor 或 `UCMPDConnector` 占位连接器）。请使用受支持的 `UCMConnector` 路径（direct、layer-wise、CP/PCP/DCP、mock、FAWA、HLA），详见[运行时开关](../user-guide/observability/runtime-mode.md)。
3. **503** — engine client 或 EngineCore utility RPC 不可用、失败或超过 10 秒超时。确认 EngineCore 仍在运行，并检查 API Server 日志。
4. **`mode: "disabled"` 但仍能看到 UCM 工作** — disabled 只绕过新的 `get_num_new_matched_tokens()` lookup。在途 load/dump、切换前已进入调度的请求的 dump，以及按配置启用的 Store 健康探针和 GC 都会继续。请用新请求验证；hybrid/外部 LB 的 DP 需要对每个 API Server 调用同一接口，并查看各 `engines[].dp_rank`。各 EngineCore 不一致时顶层 `mode` 为 `null`。
5. **重启后模式回到 `enabled`** — 符合预期：开关只在内存中，启动状态来自 `runtime_mode`。重启后请重新发送 `POST {"enabled": false}`。

#### 文件描述符耗尽 {#open-file-limit}

如果 Posix Store 日志出现 `Failed(24) to do open on block(...)` 或 `Too many open files`，Linux 的错误码 `24`（`EMFILE`）表示报错进程已达到打开文件描述符的软限制。

对于 Docker 部署，在每个节点的 `docker run` 命令中加入 `--ulimit nofile=1048576:1048576`。先在运行 Docker 的 Linux 宿主机上用以下任一方式查看 `fs.nr_open`，确认它至少为 `1048576`。参见 [vLLM (CUDA) 快速开始](../user-guide/quick_start/index.md#vllm)。

```bash
# 将上限读入变量并打印
nofile_max=$(cat /proc/sys/fs/nr_open)
printf '%s\n' "$nofile_max"

# 也可以直接查询该值
sysctl -n fs.nr_open
```

如果当前值低于 `1048576`，由宿主机管理员执行以下命令临时调高。

```bash
sudo sysctl -w fs.nr_open=1048576
```

在使用 systemd 的宿主机上，如需重启后继续生效，可在 `/etc/sysctl.d/99-ucm-nofile.conf` 中保存 `fs.nr_open = 1048576`。

用更新后的 `docker run` 命令重新创建容器。在容器内查看服务进程的 `/proc/<PID>/limits`，确认 `Max open files` 一行的软、硬限制。负载需要更高的值时，可按需提高 `--ulimit` 的数值，硬限制仍受宿主机 `fs.nr_open` 约束。

---

### 日志调试 {#ucm-logs}

查看详细 UCM 传输日志时，设置：

```bash
export UC_LOGGER_LEVEL=debug
```

日志记录任务 ID、操作类型、数据大小和耗时：

```
[UC][D] Cache task({task_id},{operation},{subtask_number},{size}) dispatching. [PID,TID]
[UC][D] Cache task({task_id},{operation},{subtask_number},{size}) finished, cost {time}ms. [PID,TID]
[UC][D] Posix task({task_id},{operation},{subtask_number},{size}) dispatching. [PID,TID]
[UC][D] Posix task({task_id},{operation},{subtask_number},{size}) finished, cost {time}ms. [PID,TID]
```

| 字段 | 含义 |
| --- | --- |
| `task_id` | Store 任务唯一标识 |
| `operation` | Cache Store 的 `DUMP`（设备→主机）或 `LOAD`（主机→设备）；Posix Store 的 `Cache2Backend`（写入存储）或 `Backend2Cache`（从存储加载） |
| `subtask_number` | 本次操作的子任务数量 |
| `size` | 传输的数据总字节数 |
| `cost` | 执行耗时，单位为毫秒 |

自定义日志目录：

```bash
export UCM_LOG_PATH=my_log_dir
```

默认日志位于启动 vLLM 服务时所在目录下的 `log` 子目录。
