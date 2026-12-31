<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# kv-test 命令行工具

[English](../../en/guide/kv-test.md) · [KVClient 使用指南](kv-client-user-guide-zn.md)

## 构建与环境

本页介绍独立的 [kv-test 工具源代码](../../../kv_test/)。KVClient 构建不会生成 `kv-test`。
如需直接验证客户端接口，请使用 [kvclient_roundtrip](../../../examples/roundtrip.cc)
和 [CTest 测试集](../../../tests/README-zn.md)。

下文命令需要另外安装的 CLI 和匹配的工具配置。将 `KV_TEST_CONFIG` 指向该配置文件。
工具使用自己的运行时代理、键编码、负载生成器和输出选项。部分工具配置只由 CLI 消费。
写入、删除和性能测试应在专用测试命名空间执行。

## 命令格式

```bash
kv-test <command> [options]
kv-test <command> --help
kv-test --help
kv-test --version
```

`--configpath <path>` 为本次执行指定配置文件。省略时使用 `KV_TEST_CONFIG`。除 `--help` 和 `--version` 外，未通过这两种方式指定配置会导致命令失败。

### 命名约定

- CLI 命令和长选项使用 kebab-case，如 `batch-store`、`power-cycle`、`--batch-size`、`--read-ratio`。
- 配置键使用点分隔的 snake_case，如 `bench.read_ratio`、`limits.memory_max_bytes`、`transport.asu_ids`。
- 底层解析器可能保留兼容拼写，但工具帮助、文档、示例和生成的配置统一使用上述规范形式。

| 命令 | 当前行为 |
| --- | --- |
| `connect` | 初始化客户端后退出 |
| `config check` | 加载配置，验证工具的固定行为约束，打印选定配置后退出 |
| `version` | 打印 `kv-test version <value>`，版本值来自 `version.ini` |
| `store` | 每个条目调用一次 StoreAsync，等待结果后再提交下一条 |
| `retrieve` | 每个条目调用一次 LoadAsync，等待结果后再提交下一条 |
| `delete` | 通过一次客户端调用删除全部选中 key |
| `exist` | 执行逐 key 查询并打印存在性汇总 |
| `batch-store` | 通过一次客户端调用保存全部选中条目 |
| `batch-retrieve` | 通过一次客户端调用读取全部选中条目 |
| `power-cycle prepare` | 与 `batch-store` 等写入命令使用相同执行通路 |
| `power-cycle verify` | 使用读取通路，并始终执行数据一致性检查 |
| `bench` | 按固定间隔异步提交 `store`、`retrieve`、`batch-store`、`batch-retrieve` 或 `mix` 性能测试 |

## 通用选项

支持 `--option value` 和 `--option=value` 两种格式。

| 选项 | 说明 |
| --- | --- |
| `--configpath <path>` | 本次配置文件，覆盖 `KV_TEST_CONFIG` |
| `--help`、`-h` | 打印通用或命令专用帮助 |
| `--version` | 打印版本，不接受位置参数 |
| `--check` | 在支持的命令中启用一致性检查 |
| `--timeout <ms>` | 覆盖本次执行的 `wait_timeout_ms` |
| `--output <path>` | 覆盖 `output.path` |
| `--progress` | `bench` 每个测量秒输出一行进度 |

## Key 选择

每个命令最多使用一种 key 选择方式。工具将文本 key 补零后使用 `CacheKey::FromBytes()` 编码。
包含前缀和十进制下标在内的完整 key 最长为 8 字节，且不能编码为全零。这种编码跳过字符串哈希和引擎字符串解析。

| 选择方式 | 说明 |
| --- | --- |
| `--key <key>` | 选择一个 key |
| `--keys <k1,k2,...>` | 逗号分隔的 key，不允许空项 |
| `--keys-file <path>` | 从文件读取逗号或换行分隔的 key，不允许空项 |
| `--count <n>` | 从 0 开始生成 `n` 个 `<kv.key_prefix><index>` |
| `--prefix <p> --key-start <n> --key-end <n>` | 在闭区间 `[key-start, key-end]` 生成 `<prefix><index>` |

`--prefix`、`--key-start`、`--key-end` 必须一起提供，且起点不大于终点。按数量生成时必须配置 `kv.key_prefix`。需要 value 的命令还必须配置 `kv.value_size`。

## 数据生成

普通命令根据 key、seed 和 value 大小生成确定性数据。`delete` 和 `exist` 只使用 key，不分配 value 缓冲区。

生成器使用 FNV-1a 风格的种子混合及 SplitMix64 字节生成算法，一致性摘要为 CRC64-ECMA 十六进制字符串。

### 性能测试数据

- `kv.key_prefix` 为空时，前缀默认为 `b`。
- value 字节使用 `(index + byteIndex + seed) & 0xFF` 填充。
- key 数量至少为 `concurrency * entries_per_operation * 16`。

## 负载配置

下列 `key=value` 配置控制 CLI。后端和连接选项以所安装的工具为准。
独立 KVClient 的主机配置不会自动设置这些负载参数。

| 字段 | 作用 |
| --- | --- |
| `kv.key_prefix` | 按数量生成 key 时的前缀 |
| `kv.seed` | 确定性数据生成种子 |
| `kv.value_size` | 普通命令的 value 大小 |
| `kv.count` | 按数量生成时的默认数量 |
| `limits.memory_max_bytes` | 工具持有的 value 总字节上限，默认 4 GiB。普通命令限制生成数据，bench 限制复用缓冲池 |
| `bench.io_size` | 单 key 数据大小，不得超过协议 24 位长度上限 `0xFFFFFF` |
| `bench.io_interval_us` | 异步 IO 提交间隔（微秒），必须大于 0 |
| `bench.concurrency` | 完成等待线程数及初始可复用缓冲槽数 |
| `bench.duration_sec` | 测量时长。未设置正数 `bench.io_count` 时必须大于 0 |
| `bench.warmup_sec` | 预热时长 |
| `bench.read_ratio` | bench mix 读比例 |
| `bench.write_ratio` | bench mix 写比例 |
| `bench.batch_size` | 每次批量操作的条目数 |
| `output.path` | 输出根目录，空值使用 `.` |
| `output.realtime_file_max_bytes` | 实时 CSV 文件的滚动大小阈值。 |

## 命令行为

`kv-test config check` 校验工具配置，无需创建客户端。`kv-test connect` 初始化客户端再退出。
只有使用网络存储后端时，后者才能用于验证网络连通性。

### 写入、读取与删除

`store` 和 `retrieve` 每次等一个条目完成后再提交下一项。`batch-store` 和 `batch-retrieve`
一次提交所有选中的条目。CLI 使用 `--batch-size` 控制性能测试批量。
使用 `--check` 可以比较实际与预期生成的数据，或验证删除后的键均已不存在。
`exist` 按键显示是否存在，或输出批量命中统计。

```bash
kv-test config check
kv-test connect
kv-test store --key hello --check
kv-test exist --key hello
kv-test retrieve --key hello --check
kv-test delete --key hello --check
```

跨进程校验需要持久化存储。KVClient 内存模拟后端在实例退出时释放数据，
上述独立命令无法通过该后端共享键值。

### power-cycle prepare 与 verify

```bash
kv-test power-cycle prepare --count 16 --value-size 4096
kv-test power-cycle verify --count 16 --value-size 4096
```

prepare 使用写入通路，在 output.path（或 `.`）保存 `power-cycle-metadata.conf`，记录 key 前缀、seed、value 大小和数量。

verify 使用读取通路，读取同一元数据文件，确认当前生成参数一致，并始终执行一致性检查，即使未指定 `--check`。

### bench

```bash
kv-test bench store --duration 10 --concurrency 1 --io-size 4096
kv-test bench retrieve --duration 10 --concurrency 1 --io-size 4096
kv-test bench --op batch-store --batch-size 16 --duration 10 --concurrency 1
kv-test bench --op batch-retrieve --batch-size 16 --duration 10 --concurrency 1
kv-test bench mix --read-ratio 70 --write-ratio 30 --duration 10 --concurrency 1
kv-test bench batch-store --duration 10 --progress
kv-test bench batch-store --count 17 --batch-size 16 --progress
```

操作可通过位置参数 `kv-test bench <op>` 或 `--op` / `--bench-op` 提供。

### 性能测试要求

- 操作必须通过位置参数、`--op` 或 `--bench-op` 提供，文件加载器不读取 bench.op。
- `bench.concurrency`、`bench.io_interval_us`、`bench.io_size` 必须大于 0。未设置正数 IO 数量时，`bench.duration_sec` 也必须大于 0。
- bench.io_size 不得超过 `0xFFFFFF`。
- 读写比例分别在 0–100 范围。
- mix 至少一种比例大于 0，且读写比例之和必须为 100。

bench 的 `--count` 表示测量条目数。正值覆盖时长模式，最后一个批次可小于 `--batch-size`。
文件中的 `bench.io_count` 使用同一模式。CLI `--duration` 清除文件中的数量设置。
CLI 同时指定两者时，正数 `--count` 优先。预热不计入测量数量。

当前 CLI 合并只应用非零数值，因此 `--warmup 0`、`--read-ratio 0` 等不会清除文件中的非零值。需要归零时应直接修改配置文件。

读取或混合性能测试前，应使用相同前缀和 IO 大小预先填充性能测试覆盖的 key 范围。普通命令与 bench 的 value 生成规则不同。

每隔 bench.io_interval_us 提交一个异步任务，不等待前一个完成。后台完成等待线程收集结果，最后一次提交后等待全部未完成任务结束。

缓冲池初始包含 `concurrency` 个可复用槽位。下一个间隔到达时，若所有槽位仍被占用，池会扩容并按时提交。任务完成后归还槽位。扩容受 `limits.memory_max_bytes` 限制。

`--progress` 每个测量秒打印一行进度，不反复刷新同一终端行。结束后仍输出最终汇总和报告。

## 输出

结果写入程序为每次操作创建报告目录。帮助、版本查询和 `config check` 跳过此步骤。

```text
<output.path or .>/
  index.html
  run-YYYYMMDD-HHMMSS/
    summary.txt
    summary.json
    report.html
```

性能测试采样写入 `bench-realtime-0.csv` 和 `latency.csv`。
一致性检查失败的记录写入 `consistency_errors.jsonl`。

下一个采样会超过 output.realtime_file_max_bytes 时，实时 CSV 滚动到新文件。

report.html 是单次运行的自包含报告，包含请求信息、状态、性能卡片、内嵌 SVG 带宽曲线、延迟表、一致性汇总及产物链接。每次执行后重新生成 index.html，列出同一 output.path 中所有 run-* 报告。

## 退出码

| 代码 | 含义 |
| --- | --- |
| 0 | 成功 |
| 1 | 参数无效、配置或结果写入错误 |
| 4 | 一致性检查失败 |

客户端错误转换为 `100 + static_cast<int>(kv::StatusCode)`，避免与工具层退出码重叠。
