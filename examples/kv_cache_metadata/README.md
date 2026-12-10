# KV Cache 元数据导出与 Dump 文件检查

`UCMFAWAConnector`、`UCMDirectConnector` 和 `UCMHybridLinearAttentionConnector` 可以在 Store 初始化后导出 KV cache 布局。离线检查器按布局校验已完成的 Posix Dump，并定位已解码区域的 NaN、Inf 和全零。

三类 Connector 的 Cache|Posix 文件/shard 布局、padding 和 dtype 见 [layouts/README.md](layouts/README.md)。

## 随服务启动导出

将下面的环境变量传给每个 worker。

```bash
export UCM_KV_CACHE_METADATA=1
```

每个 worker 在所属 Store 的每个实际 `storage_backends` 根目录下写一份带 `schema_version` 的 JSON，路径为 `<backend>/.ucm_kv_metadata/kv-cache-<label>-<digest>.json`。FAWA 使用各自的 FA/WA backend，UCMDirect 的 PP 场景使用该 stage 的 backend。目录与数据分片并列，Posix 数据 GC 不扫描此目录。

同一运行配置重启时沿用原文件名。JSON 在同一目录写临时文件，再原子替换正式文件。某个 backend 导出失败时记录 warning，仍会尝试其他 backend。当前导出与检查支持 `Cache|Posix` 和 `Posix`。未开启环境变量时不导出。

## JSON 记录的内容

| 字段 | 含义 |
| --- | --- |
| `schema_version` | metadata 格式版本 |
| `model`、`model_dtype` | 运行时模型名称和 dtype |
| `cache_dtype`、`indexer_kv_dtype` | 运行时 KV、indexer 配置 |
| `packages` | 本地可查询到的 UCM、vLLM、vLLM-Ascend、PyTorch 包版本 |
| `runtime` | engine ID、rank、DP rank、TP/PCP/DCP/PP 大小及 PP rank |
| `byte_order` | 生成文件的平台字节序 |
| `store` | Store label、pipeline、backend 路径、分片目录宽度、layerwise 和 Store 尺寸 |
| `groups[].specs` | 原生逐层 KV spec 的 dtype、block、scale、量化等字段 |
| `groups[].registered_views` | 注册视图的 dtype、shape、字节 stride、storage offset 和观测地址 |
| `segments` | 与 Store `tensor_size_list` 一致的写盘顺序、每段文件偏移和长度 |
| `segments[].regions` | 可以按 dtype 检查的子范围，附层名和组件编号 |
| `opaque_bytes`、`padding_bytes` | 未解码字节数与视图之外的 padding 字节数 |
| `excluded_group_ids` | 本次布局中跳过持久化的原生 group ID |

`stride_bytes`、`file_offset_bytes`、`size_bytes` 等字段均以字节计。`regions[].offset_bytes` 相对于所属 segment，实际文件偏移为两者之和。观测地址用于追溯启动时的布局，离线检查直接使用文件偏移。

V4 可同时包含 BF16 Attention KV、INT8 indexer、FP16 scale、FP32 state。V4.1 可将 MLA、indexer 和 scale 放在同一物理页，传输时只保留一个页 owner。本工具保留同一 group 的原始 typed aliases，从页内定位浮点组件。实际格式以当前服务导出的 JSON 为准。

## Store 大小字段

`store` 只保留三个尺寸字段，避免和 Store 已有的 `shard_size` / `block_size` 重复。

| 字段 | 含义 |
| --- | --- |
| `layerwise` | `true`：一个 key 只放一层/一个 group 的一个 shard；`false`：一个 key 放完整记录 |
| `shard_size_bytes` | Store `shard_size`：一个 shard 的大小，已包含 I/O 对齐 |
| `block_size_bytes` | Store `block_size`：完整记录的大小；逐层模式下等于 `shard_size × shard 数`，整块模式下等于 `shard_size` |

检查器按下面的规则推导文件账本，不再重复导出：

```text
record_size = layerwise ? shard_size : block_size
payload_size = sum(segments[].size_bytes)
trailing_padding = record_size - payload_size
```

所以 `record_size_bytes`、`payload_size_bytes`、`trailing_padding_bytes` 不是单独字段；它们由 `layerwise`、`shard_size_bytes`、`block_size_bytes` 和 `segments` 算出来。

## 检查 Dump 文件

在独立环境安装 Toolkit 的 `kv-cache-check` extra 即可运行。选择与数据对应的模型、量化配置、worker 和 Store 的 JSON。以下从仓库根目录安装本分支的 Toolkit。

```bash
python -m pip install './toolkit[kv-cache-check]'
KV_BACKEND=/cache/fawa_fa
KV_META_JSON="$KV_BACKEND/.ucm_kv_metadata/kv-cache-FA-3f9c1a7e5b2d4c60.json"

ucm-toolkit run kv-cache-check \
  --metadata "$KV_META_JSON" \
  --jobs 4 \
  "$KV_BACKEND"
```

可传入同一布局的多个 backend 根目录、单个数据分片目录或正式 block 文件。目录扫描按 metadata 的 `data_dir_shard_bytes` 选取 `data/` 或十六进制分片目录，只检查文件名由 32 个小写十六进制字符组成的普通文件。分片名需匹配 block key 的前缀。目录模式跳过未完成的 `.tmp`，也跳过 sidecar、探针和目录中的符号链接。

`--jobs` 默认 4。每个 worker 一次检查一个文件，每次最多读取 1 MiB，按原 dtype 的位编码成批判断。扫描流式枚举目录，最多保留 `2 × jobs` 个已提交任务及其结果。大目录只输出异常记录和最终汇总。

## 结果解读

| `status` | 含义 |
| --- | --- |
| `no_nan_in_typed_regions` | 已描述范围中没有发现 NaN、Inf 或全零区域，且没有未解码字节 |
| `nan_found` | 发现 NaN |
| `inf_found` | 发现 Inf，且本次未发现 NaN |
| `all_zero_found` | 至少一个已解码区域全零，或无 typed region 的记录 payload 字节全部为零 |
| `invalid_size` | 实际文件大小与元数据不符 |
| `incomplete` | 已描述浮点范围没有发现 NaN/Inf，同时存在尚未解码的字节 |
| `error` | 文件读取、元数据校验、pipeline 或检查期间文件变化等错误 |

异常记录包含 NaN、Inf、全零区域数量、字节覆盖及 `issues`。每个异常区域附带 group、组件、dtype 和文件字节偏移。浮点的正零和负零均计为零；整数区域按零字节检查。对于没有 typed region 的记录（例如当前 UCMDirect / HLA），整段 payload 可报告 `all_zero_payload`，不把单个 opaque 列当成数值区域。payload 检查排除记录尾部 I/O 对齐字节。

状态优先级从高到低为 NaN、Inf、全零、覆盖不完整。同一文件的计数和 `issues` 仍保留各类异常。目录汇总还包括已扫描文件数、跳过的 `.tmp`、全零区域数、全零 payload 文件数和目录访问错误数。至少检查一个文件且所有记录均正常时退出码为 0，异常、覆盖不完整、目录错误或无文件时退出码为 1。

对于尚无解码规则的量化布局，`opaque_bytes` 指出未覆盖的范围。有限 KV 值的正确性可通过与 Dump 前的源 KV 或可信回读结果比对验证。

## 验证记录

在本地 CPU 环境使用真实 PyTorch tensor views 和合成文件验证了以下场景。

- V4 的 BF16、INT8、FP16 混合分段及异常偏移。
- V4.1 共页 owner、indexer scale、storage offset 与 padding。
- K/scale/full aliases、WA 部分尾窗口及多 block 展开。
- 启动导出开关、原子 JSON 写入、命令行及退出码。
- BF16、FP16、FP32、FP64 和五种 FP8 编码在读取分块边界处的 NaN/Inf 检查。
- 未解码字节、文件大小错误及元数据范围校验。

Connector 测试用真实 CPU tensor 验证导出的布局。Toolkit 测试用合成文件覆盖分片扫描、异常后继续扫描、各类型的 NaN/Inf 检查和队列上限。

```bash
python -m pytest --noconftest -q \
  test/suites/Unit/test_kv_cache_metadata.py toolkit/tests/test_kv_cache_check.py
```

相关回归共 77 项通过，另有 44 个 subtests 通过。1 项依赖完整 vLLM 环境而跳过。既有 `test_fa_only_prefix_can_be_found_and_saved_without_a_window_store` 的三个子用例因 fixture 缺少 `dump_owner_size` 失败，已在基线 `d2a7efa550d72a0067f01b729f2faada3f74cffe` 复现，回归通过计数排除了该用例。

验证范围为 CPU tensor 布局、合成文件读回及启动导出调用。真实 V4/V4.1 服务启动、设备执行和生产 Store 生成的文件仍待运行验证。

## 源码入口

- [元数据导出](../../ucm/integration/vllm/kv_cache_metadata.py)
- [Toolkit 离线检查](../../toolkit/ucm_toolkit/tools/kv_cache_check/checker.py)
- [FAWA 初始化接入](../../ucm/integration/vllm/hma_connector.py)
- [专项测试](../../test/suites/Unit/test_kv_cache_metadata.py)
