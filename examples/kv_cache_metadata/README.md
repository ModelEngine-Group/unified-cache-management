# KV Cache 元数据导出与 Dump 文件检查

`ucm-toolkit run kv-cache-check` 用 Connector 导出的布局 JSON 检查已完成的 Posix KV block，定位 NaN、Inf 和全零区域。支持 `UCMFAWAConnector`、`UCMDirectConnector` 和 `UCMHybridLinearAttentionConnector` 的 `Cache|Posix` 与纯 `Posix` 流水线。

## 1. 安装检查器

在仓库根目录运行。检查端只需要 Python 3.9+、Toolkit 和 NumPy，可以在独立环境检查从服务端拷出的 JSON 和 block 文件。

```bash
python3 -m venv .venv-kv-check
source .venv-kv-check/bin/activate
python -m pip install './toolkit[kv-cache-check]'
ucm-toolkit doctor kv-cache-check
ucm-toolkit run kv-cache-check --help
```

包含此命令的已发布版本可用 `python -m pip install 'ucm-toolkit[kv-cache-check]'` 安装。已有 Toolkit wheel 时，可用 `python -m pip install './ucm_toolkit-<version>-py3-none-any.whl[kv-cache-check]'` 安装，替换为实际 wheel 文件名。

## 2. 在服务端导出 metadata

用包含此功能的 Connector 启动服务，并把环境变量传给每个 worker。已经有与待检查 Dump 配套的 JSON 时，可以直接使用。

```bash
export UCM_KV_CACHE_METADATA=1
# 继续执行原来的服务启动命令。
```

Store 初始化后，每个 worker 在所属 Store 的每个实际 backend 下原子写入 `<backend>/.ucm_kv_metadata/kv-cache-<label>-<digest>.json`。服务日志会输出实际路径，导出目录与 Posix 数据分片并列，位于数据 GC 的扫描范围之外。

选择和 Dump 对应的 JSON。FAWA 的 FA 与 WA 分开选，UCMDirect 的 PP 场景选对应 stage 的 backend。同一命令使用一份 metadata，扫描多个目录或文件时，它们应使用相同的模型、量化、并行和 Store 布局。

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

目录模式按 JSON 的 `data_dir_shard_bytes` 查找 `data/` 或十六进制分片。正式 block 的文件名由 32 个小写十六进制字符组成，分片名与 block key 前缀一致。扫描跳过 `.tmp`、metadata、健康探针和符号链接。直接传入 `.tmp` 会报告错误。

`--jobs` 默认 4。每个 worker 一次打开一个文件，每次最多读 1 MiB，按原 dtype 批量判断。任务及待消费结果合计最多 `2 × jobs` 个。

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

`issues` 包含组件、dtype、文件字节偏移，以及首个 NaN 或 Inf 的位置。即使同一个文件同时出现多类异常，各自的计数也会保留。浮点正零和负零都计为零。UCMDirect 和 HLA 目前导出 opaque 数据段，可检查整个 payload 是否为零字节，尾部 I/O 对齐字节不计入该检查。

至少扫描一个正式 block 且全部正常时退出码为 0。发现异常、覆盖不完整、有扫描错误或无正式 block 时退出码为 1。命令参数错误或缺少 NumPy 时退出码为 2。

## Metadata 如何描述 block

- `schema_version` 和 `byte_order` 指定 JSON 版本及 block 的字节序。
- `store` 记录 backend、分片目录宽度和 I/O 布局。逐层模式下检查器以 `shard_size_bytes` 为记录大小，整块模式下使用 `block_size_bytes`。
- `segments` 按写盘顺序记录每段的文件偏移和长度。段内的 `regions` 带 dtype、层名和组件。区域的实际文件字节偏移为 segment 的 `file_offset_bytes` 加 region 的 `offset_bytes`。
- `opaque_bytes` 和 `padding_bytes` 分别记录未解码数据和对齐空间。使用实际导出的 JSON 解释 block，有限数值的正确性需要与 Dump 前的源 KV 或可信回读结果比较。

## 远端验证与并发参考

提交 `a70dce7c` 已在 Linux aarch64、Python 3.9.9、NumPy 2.0.2 和本地 ext4 上验证独立安装。合成样本覆盖 NaN/Inf 计数、全零、错误大小、临时文件、空目录及跨 1 MiB 读块的首个异常偏移。

在 16,384 个合成 BF16 block（8.31 GiB）的测试中，`--jobs 16` 的中位吞吐为 **1,105.6 MiB/s**，约为观测峰值的 **98%**，峰值 RSS 为 **67.8 MiB**。更高并发没有稳定收益。相近的本地 ext4 环境可从 16 开始对比，网络文件系统的并发需要在实际挂载点测量。

## 源码与测试

- [Connector metadata 导出](../../ucm/integration/vllm/kv_cache_metadata.py)
- [Toolkit 离线检查](../../toolkit/ucm_toolkit/tools/kv_cache_check/checker.py)
- [Connector 专项测试](../../test/suites/Unit/test_kv_cache_metadata.py)
- [Toolkit 专项测试](../../toolkit/tests/test_kv_cache_check.py)
