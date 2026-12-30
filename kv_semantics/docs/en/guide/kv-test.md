<!-- Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved. -->

# kv-test command line tool

[中文](../../zh/guide/kv-test-zn.md) · [KVClient user guide](kv-client-user-guide.md)

## Build and environment

This reference describes the separate [kv-test source tree](../../../kv_test/).
The KVClient build does not produce `kv-test`. For a test that exercises the installed
client API directly, use [kvclient_roundtrip](../../../examples/roundtrip.cc) and the
[CTest suite](../../../tests/README.md).

Use the commands below only with a separately provisioned CLI and a compatible tool
configuration. Set `KV_TEST_CONFIG` to that configuration file. The tool has its own runtime
proxy, key encoding, workload generator and output settings. Its configuration includes
options that the standalone client does not consume. Commands that write, delete or run
benchmarks should use a dedicated test namespace.

## Command format

```bash
kv-test <command> [options]
kv-test <command> --help
kv-test --help
kv-test --version
```

`--configpath <path>` selects the config file for one run. If it is omitted,
`KV_TEST_CONFIG` is used. Commands other than `--help` and `--version` fail when
neither is set.

### Naming conventions

- CLI commands and long options use kebab-case, for example `batch-store`,
  `power-cycle`, `--batch-size`, and `--read-ratio`.
- Config keys use dot-separated snake_case, for example `bench.read_ratio`,
  `limits.memory_max_bytes`, and `transport.asu_ids`.
- Compatibility spellings may exist in lower-level parsers, but kv-test help,
  docs, examples, and generated configs should only use the canonical forms
  above.

### Supported commands

| Command | Current behavior |
| --- | --- |
| `connect` | Initializes the ASU client and exits. |
| `config check` | Loads config, validates fixed kv-test behavior constraints, prints selected config values, and exits. |
| `version` | Prints `kv-test version <value>`, where the value is read from `version.ini`. |
| `store` | Submits one `StoreAsync` call per selected entry and waits before submitting the next. |
| `retrieve` | Submits one `LoadAsync` call per selected entry and waits before submitting the next. |
| `delete` | Deletes all selected keys in one ASU client call. |
| `exist` | Runs a per-key ASU query and prints existence summary. |
| `batch-store` | Stores all selected entries in one ASU client call. |
| `batch-retrieve` | Retrieves all selected entries in one ASU client call. |
| `power-cycle prepare` | Same execution path as `batch-store`/store-like commands. |
| `power-cycle verify` | Same execution path as retrieve-like commands and always performs value consistency checking. |
| `bench` | Runs an asynchronous, interval-driven benchmark for `store`, `retrieve`, `batch-store`, `batch-retrieve`, or `mix`. |

## Common options

Options can use either `--option value` or `--option=value`.

| Option | Description |
| --- | --- |
| `--configpath <path>` | Config path for this run. Overrides `KV_TEST_CONFIG`. |
| `--help`, `-h` | Prints general or command-specific help. |
| `--version` | Prints tool version. Does not accept positional arguments. |
| `--check` | Enables consistency checking where supported. |
| `--timeout <ms>` | Overrides `wait_timeout_ms` for this run. |
| `--output <path>` | Overrides `output.path`. |
| `--progress` | For `bench`, prints one progress line per measured second. |

## Key selection

Each command accepts at most one key selector. The tool converts textual keys to eight-byte binary keys with zero
padding, using `CacheKey::FromBytes()`. Keys, including generated prefixes and
decimal indices, must fit in eight bytes and must not encode an all-zero key.
This encoding bypasses string hashing and engine-specific parsing.

| Selector | Description |
| --- | --- |
| `--key <key>` | Selects one key. |
| `--keys <k1,k2,...>` | Selects comma-separated keys. Empty items are rejected. |
| `--keys-file <path>` | Reads comma-separated and/or newline-separated keys from a file. Empty items are rejected. |
| `--count <n>` | Generates `n` keys as `<kv.key_prefix><index>`, starting at index `0`. |
| `--prefix <p> --key-start <n> --key-end <n>` | Generates keys in the closed interval `[key-start, key-end]` as `<prefix><index>`. |

`--prefix`, `--key-start`, and `--key-end` must be provided together.
`--key-start` must be less than or equal to `--key-end`.

When count-based generation is used, `kv.key_prefix` is required. For commands
that need values, `kv.value_size` is also required.

## Data generation

Normal commands generate deterministic values from the key, seed and value size.
`delete` and `exist` are key-only commands and do not generate value buffers.

The generator uses a FNV-1a-style seed mix and SplitMix64 byte generation.
Consistency digests are CRC64-ECMA hex strings.

### Benchmark data

- key prefix defaults to `b` when `kv.key_prefix` is empty
- value bytes are filled from `(index + byteIndex + seed) & 0xFF`
- key count is at least `concurrency * entries_per_operation * 16`

## Workload configuration

The following `key=value` settings control the CLI. Refer to your CLI installation for its
backend and connection options. A standalone KVClient host configuration alone does not set
the workload parameters.

| Field | Description |
| --- | --- |
| `kv.key_prefix` | Prefix for count-based key generation. |
| `kv.seed` | Seed for deterministic value generation. |
| `kv.value_size` | Value size for normal commands. |
| `kv.count` | Default count for count-based generation. |
| `limits.memory_max_bytes` | Maximum value payload bytes held by kv-test. For normal commands this limits generated value bytes. For `bench`, this limits the reusable buffer pool. Default is 4 GiB. |
| `bench.io_size` | Bench value size for one key. Must not exceed the protocol 24-bit length limit `0xFFFFFF`. |
| `bench.io_interval_us` | Interval between asynchronous I/O submissions in microseconds. Must be greater than zero. |
| `bench.concurrency` | Number of completion waiter threads and reusable benchmark buffer slots. |
| `bench.duration_sec` | Measured duration. Set a positive duration unless `bench.io_count` is positive. |
| `bench.warmup_sec` | Warmup duration. |
| `bench.read_ratio` | Read ratio used by `bench mix`. |
| `bench.write_ratio` | Write ratio used by `bench mix`. |
| `bench.batch_size` | Entries per batch operation. |
| `output.path` | Base output directory. Empty value uses `.`. |
| `output.realtime_file_max_bytes` | Size threshold for rotating the realtime CSV file. |

## Command behavior

`kv-test config check` validates tool settings without creating a client. `kv-test connect`
initializes the client and then shuts it down. The latter can test connectivity only with a
network-backed provider.

### Store, retrieve and delete

`store` and `retrieve` wait for each entry before submitting the next. `batch-store` and
`batch-retrieve` submit all selected entries at once. The CLI uses `--batch-size` to shape
benchmark batches. Use `--check` to compare data with the expected generated bytes or verify
that deleted keys are missing. `exist` reports per-key or aggregate existence.

```bash
kv-test config check
kv-test connect
kv-test store --key hello --check
kv-test exist --key hello
kv-test retrieve --key hello --check
kv-test delete --key hello --check
```

Cross-process checks need persistent storage. KVClient's in-memory provider releases its
contents at shutdown. These individual invocations cannot share its keys.

### power-cycle prepare and verify

```bash
kv-test power-cycle prepare --count 16 --value-size 4096
kv-test power-cycle verify --count 16 --value-size 4096
```

`power-cycle prepare` uses the same store-like path as `batch-store` and writes
`power-cycle-metadata.conf` under `output.path` or `.`. The metadata records
key prefix, seed, value size, and count.

`power-cycle verify` uses the retrieve-like path, reads the same metadata file,
checks that the current generation settings match it, and always performs
consistency checking even when `--check` is omitted.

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

### Benchmark requirements

- Supply the operation as `kv-test bench <op>`, `--op` or `--bench-op`. The file loader
  does not read a `bench.op` key.
- `bench.concurrency` must be greater than zero.
- `bench.io_interval_us` must be greater than zero.
- `bench.duration_sec` must be greater than zero unless a positive I/O count is set.
- `bench.io_size` must be greater than zero.
- `bench.io_size` must be less than or equal to `0xFFFFFF`.
- `read_ratio` and `write_ratio` must each be in `0..100`.
- For `mix`, at least one of `read_ratio` or `write_ratio` must be greater than
  zero.
- For `mix`, `read_ratio + write_ratio` must equal `100`.

For `bench`, `--count` sets the number of entries to measure.
A positive count overrides the duration. The last batch can be
smaller than `--batch-size`. File option `bench.io_count` selects the same mode.
`--duration` clears the file's count, and an explicit CLI `--count` takes
precedence if both CLI options are given. Warmup is excluded from the count.
The CLI applies only nonzero numeric overrides. Setting
`--warmup 0` or `--read-ratio 0` does not clear a nonzero file setting. Set those
values to zero in the file when needed.

Before retrieval or mixed benchmarks, populate the benchmark key range with
matching prefix and I/O size. Ordinary command values and benchmark values use
different generation rules.

The benchmark runner submits one asynchronous task every `bench.io_interval_us`.
Submission does not wait for the preceding task to complete. Completion waiters
collect results in the background, and the runner drains all outstanding tasks
after the final submission.

Bench starts with `concurrency` reusable buffer slots. If every slot is still in
flight when the next interval expires, the pool grows instead of delaying the
submission. Completed tasks return their slots to the pool. Pool growth remains
subject to `limits.memory_max_bytes`.

With `--progress`, bench prints one measured progress line per second instead
of rewriting a terminal line. The final summary and report output are still
written after the run.

## Output

The result writer creates a report directory for each operation. Help, version and
`config check` skip this step.

```text
<output.path or .>/
  index.html
  run-YYYYMMDD-HHMMSS/
    summary.txt
    summary.json
    report.html
```

Benchmark samples go to `bench-realtime-0.csv` and `latency.csv`.
The tool records consistency failures in `consistency_errors.jsonl`.

Realtime CSV files roll when the next sample would exceed
`output.realtime_file_max_bytes`.

`report.html` is a self-contained HTML report for one run. It contains request
metadata, status, benchmark cards, an inline SVG bandwidth curve, latency
tables, consistency summary, and artifact links.

`index.html` is regenerated after each run and lists all `run-*` reports under
the same `output.path`.

## Exit codes

| Code | Meaning |
| --- | --- |
| `0` | Success. |
| `1` | Invalid argument or config/result-writer error. |
| `4` | Consistency check failed. |

ASU client failures are converted to `100 + static_cast<int>(kv::StatusCode)`
so they do not overlap the kv-test layer's exit codes.
