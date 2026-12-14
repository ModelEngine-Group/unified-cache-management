# KV Cache 元数据导出与 Dump 文件检查

`ucm-toolkit run kv-cache-check` 用 Connector 导出的布局 JSON 检查已完成的 Posix KV block，定位 NaN、Inf 和全零区域。适用于 `Cache|Posix` 和 `Posix` 流水线。

| Connector | 检查范围 |
| --- | --- |
| HMA（`UCMFAWAConnector`） | FA 和 WA 分别使用对应 JSON，检查可解码区域。 |
| `UCMDirectConnector` | 支持整块和逐层两种模式，通过实际写盘列检查可解码区域。 |
| HLA（`UCMHybridLinearAttentionConnector`） | 导出布局供诊断。离线检查需要额外的 key 到 group 的映射。 |

## 1. 安装检查器

复用已有 NumPy 的 vLLM 或 vLLM-Ascend 环境时，在仓库根目录直接安装。

```bash
pip install ./toolkit
```

Toolkit 不自动安装 NumPy。在干净的 Python 3.9+ 环境中，可以一起安装 Toolkit 和 NumPy。

```bash
python3 -m venv .venv-kv-check
source .venv-kv-check/bin/activate
python -m pip install ./toolkit numpy
```

安装后运行 `ucm-toolkit doctor kv-cache-check` 检查 NumPy，或运行 `ucm-toolkit run kv-cache-check --help` 查看用法。

## 2. 获取服务端的 metadata

默认开启布局导出。如需关闭，在 UCM YAML 根级（与 `ucm_connectors` 同级）添加以下配置并重启服务。

```yaml
enable_kv_cache_metadata: false
```

直接传入 `kv_connector_extra_config` 时，在该对象中设置同名布尔字段。关闭后不创建或更新布局 JSON，已有文件保留，KV Load 和 Dump 照常执行。删除该字段或将其改为 `true` 可恢复导出。

开启导出时，`Cache|Posix` 或 `Posix` Store 初始化成功后，由 DP rank 0 内每个 PP stage 的代表 worker（TP rank 0、PCP rank 0）自动在每个实际 backend 发布带版本号的布局 JSON。文件位于 `<backend>/.ucm_kv_metadata/kv-cache-<label>-<digest>.json`，服务日志会输出实际路径。

无 PP 时每个 Store 在每个 backend 写一份。PP 有几个 stage，各 stage 就分别为自己的 Store 导出一份。FA 和 WA 各自导出。每次先写同目录下独立的临时文件，再原子替换正式文件。文件名摘要包含 Connector 的实际哈希命名空间、PP stage 和写盘布局，不包含进程地址。相同配置和布局重启后沿用文件名。升级后请以新日志中的路径为准，旧文件不会自动清理。导出出错时记录 warning，服务继续启动。某个 backend 写失败时仍会尝试其他 backend。这个目录在 Posix 数据 GC 的扫描范围之外。

选择和 Dump 对应的 JSON。FAWA 的 FA 与 WA 分开选，PP 场景选择对应 stage 的 JSON。同一命令使用一份 metadata，扫描多个目录或文件时，它们应使用相同的模型、量化、并行和 Store 布局。

## 3. 扫描 backend、分片或单个 block

把下面的路径和摘要换成实际值。可以通过日志或列出 `.ucm_kv_metadata/` 找到文件名。

```bash
KV_BACKEND=/cache/fawa_fa
ls -1 "$KV_BACKEND/.ucm_kv_metadata/"
KV_META_JSON="$KV_BACKEND/.ucm_kv_metadata/kv-cache-FA-REPLACE_WITH_DIGEST.json"

# 扫描整个 backend。
ucm-toolkit run kv-cache-check --metadata "$KV_META_JSON" --jobs 4 "$KV_BACKEND"

# 只扫描一个分片或一个正式 block。以下示例使用 3 位十六进制分片。
ucm-toolkit run kv-cache-check --metadata "$KV_META_JSON" "$KV_BACKEND/abc"
ucm-toolkit run kv-cache-check --metadata "$KV_META_JSON" \
  "$KV_BACKEND/abc/abc0123456789abcdef0123456789abc"
```

目录模式按 JSON 的 `data_dir_shard_bytes` 查找 `data/` 或十六进制分片。正式 block 的文件名由 32 个小写十六进制字符组成，分片名与 block key 前缀一致。扫描跳过 `.tmp`、metadata、健康探针和符号链接。直接传入 `.tmp` 会报告错误，即使同一条命令还指定了目录。

扫描前，检查器一次性校验字节序、文件覆盖范围、区域偏移和 dtype。所有线程复用同一份检查计划。

`--jobs` 默认 4。每个线程一次处理一个文件。校验文件大小后，线程一次读完整个 block，NumPy 按偏移直接查看同一份数据。对较大的浮点区域，每批在内存中处理最多 262,144 个元素，以限制临时数组大小，期间无需再次读文件。任务及待消费结果合计最多 `2 × jobs` 个。检查器按任务完成顺序处理结果、输出异常并补入下一项。单个文件读取失败会计入汇总，其余文件继续扫描。

并发读取 4 个 10 MiB 的 block 时，文件缓冲区合计约 40 MiB。进程还需要 Python、NumPy 和当前检查区域的临时数组所占的内存。文件较大或内存有限时，可降低 `--jobs`。

## 4. 读懂输出

每个异常文件输出一行 JSON。目录模式还输出一行 `type: summary`，汇总文件数、跳过的临时文件、异常计数和未解码字节。单独检查一个正常 block 时，标准输出为空。

| `status` | 含义 |
| --- | --- |
| `no_nan_in_typed_regions` | 检查范围内没有 NaN、Inf 或全零区域，且没有未解码字节 |
| `nan_found` / `inf_found` | 检查范围内有 NaN / Inf |
| `all_zero_found` | 至少一个已解码区域全零，或纯 opaque 记录的整个 payload 字节全零 |
| `incomplete` | 存在尚未解码的字节 |
| `invalid_size` | 文件大小与 JSON 描述不符 |
| `error` | 文件读取、metadata 校验、流水线或检查期间文件变化等错误 |

`issues` 包含组件、dtype、文件字节偏移，以及首个 NaN 或 Inf 的位置。即使同一个文件同时出现多类异常，各自的计数也会保留。浮点正零和负零都计为零。UCMDirect 的异常额外标注 `shard_index`。空槽和 I/O 对齐字节不计入全零检查。

至少扫描一个正式 block 且全部正常时退出码为 0。发现异常、覆盖不完整、有扫描错误或无正式 block 时退出码为 1。命令参数错误或缺少 NumPy 时退出码为 2。

## Metadata 如何描述 block

- `schema_version` 和 `byte_order` 指定 JSON 版本及 block 的字节序。
- `store` 记录 backend、分片目录宽度和 I/O 布局。UCMDirect 以 `record_size_bytes` 校验整个文件。逐层模式下各 shard 在同一个文件中，每个 shard 的起点为 `shard_index × shard_size_bytes`。旧版逐层 JSON 只描述单个 shard，升级后需要重新导出。
- `segments` 按写盘顺序记录每段的文件偏移和长度。段内的 `regions` 带 dtype、层名和组件。区域的实际文件字节偏移为 segment 的 `file_offset_bytes` 加 region 的 `offset_bytes`。
- FAWA 用 `store.payload_size_bytes` 记录文件尾部 I/O 对齐之前的总长度。旧 JSON 缺少该字段时，只能按 4 KiB 对齐推断尾部，无法识别对齐后文件大小不变的末段缺失。建议重新导出。
- 纯 opaque 页内有空隙时，`payload_ranges` 记录段内有效字节的左闭右开区间。旧 JSON 无法定位空隙时，检查器报告 `incomplete`，跳过整条记录的全零判定。
- `opaque_bytes` 和 `padding_bytes` 分别记录未解码数据和对齐空间。使用实际导出的 JSON 解释 block，有限数值的正确性需要与 Dump 前的源 KV 或可信回读结果比较。

## 旧版分块读取基准

提交 `a70dce7c` 已在 Linux aarch64、Python 3.9.9、NumPy 2.0.2 和本地 ext4 上验证独立安装。合成样本覆盖 NaN/Inf 计数、全零、错误大小、临时文件、空目录及跨 1 MiB 读块的首个异常偏移。

在 16,384 个合成 BF16 block（8.31 GiB）的测试中，`--jobs 16` 的中位吞吐为 **1,105.6 MiB/s**，约为观测峰值的 **98%**，峰值 RSS 为 **67.8 MiB**。以上数据来自旧版分块读取实现。当前版本整文件读取，请按实际 block 大小和存储环境重新测量吞吐与峰值内存。

## 源码与测试

- [Connector metadata 导出](../../../../ucm/integration/vllm/kv_cache_metadata.py)
- [Toolkit 离线检查](checker.py)
- [Connector 专项测试](../../../../test/suites/Unit/test_kv_cache_metadata.py)
- [Toolkit 专项测试](../../../tests/test_kv_cache_check.py)
