"""Test the offline checker and its Toolkit entry point using plain bytes."""

import json
import struct
import sys
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit.cli import main
from ucm_toolkit.tools.kv_cache_check import adapter, checker


@pytest.fixture
def directory_scan(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    metadata_dir = tmp_path / ".ucm_kv_metadata"
    metadata_dir.mkdir()
    json_path = metadata_dir / "kv-cache-FA-test.json"
    metadata = {
        "schema_version": 1,
        "byte_order": "little",
        "store": {
            "label": "FA",
            "pipeline": "Posix",
            "storage_backends": [str(tmp_path)],
            "data_dir_shard_bytes": 0,
            "layerwise": False,
            "block_size_bytes": 4096,
        },
        "segments": [
            {
                "group_id": 0,
                "tail_block": 0,
                "file_offset_bytes": 0,
                "size_bytes": 16,
                "opaque_bytes": 0,
                "padding_bytes": 0,
                "regions": [
                    {
                        "offset_bytes": 0,
                        "size_bytes": 16,
                        "dtype": "torch.bfloat16",
                        "name": "test",
                        "component": "0",
                    }
                ],
            }
        ],
    }
    json_path.write_text(json.dumps(metadata))
    payload = struct.pack("<8H", *([0x3F80] * 8)) + bytes(4096 - 16)
    return json_path, root, payload


def test_cli_help_works_without_numpy_and_reports_install_command(monkeypatch, capsys):
    monkeypatch.setattr(adapter, "find_spec", lambda _name: None)
    assert main(["run", "kv-cache-check", "--help"]) == 0
    assert "ucm-toolkit run kv-cache-check" in capsys.readouterr().out

    assert main(["run", "kv-cache-check", "--metadata", "missing.json", "data"]) == 2
    assert "python -m pip install numpy" in capsys.readouterr().err
    assert main(["doctor", "kv-cache-check"]) == 1
    assert "python -m pip install numpy" in capsys.readouterr().out


@pytest.mark.parametrize(
    "changes,error",
    [
        ({"label": "HLA"}, "HLA metadata does not map block keys"),
        ({"label": "UCMDirect", "layerwise": True}, "Re-export layerwise metadata"),
    ],
)
def test_cli_rejects_metadata_before_enumerating_blocks(
    directory_scan, monkeypatch, capsys, changes, error
):
    json_path, root, _ = directory_scan
    metadata = json.loads(json_path.read_text())
    metadata["store"].update(changes)
    json_path.write_text(json.dumps(metadata))

    def unexpected_scan(*args):
        pytest.fail("unsupported metadata must be rejected before scanning")

    monkeypatch.setattr(checker, "_input_files", unexpected_scan)
    assert main(["run", "kv-cache-check", "--metadata", str(json_path), str(root)]) == 1
    rows = capsys.readouterr().out.splitlines()
    assert len(rows) == 1
    assert error in json.loads(rows[0])["error"]


@pytest.mark.parametrize("shard_width", [0, 3])
def test_cli_scans_only_committed_posix_block_files(
    directory_scan, shard_width, capsys
):
    json_path, root, payload = directory_scan
    backend = root.parent
    if shard_width:
        root = backend / "abc"
        root.mkdir()
        data = json.loads(json_path.read_text())
        data["store"]["data_dir_shard_bytes"] = shard_width
        json_path.write_text(json.dumps(data))
    key = "abc" + "1" * 29
    (root / key).write_bytes(payload)
    (root / ("abc" + "2" * 29)).write_bytes(payload)
    (root / f"{key}.tmp").write_bytes(b"unfinished")
    (root / f"{key}.health_probe").write_bytes(b"probe")
    (root / ("F" * 32)).write_bytes(b"invalid filename")
    (root / ("abc" + "3" * 29)).symlink_to(root / key)
    (backend / ("a" * 32)).write_bytes(b"outside shard")
    if shard_width:
        (root / ("b" * 32)).write_bytes(b"wrong shard")
    (json_path.parent / key).write_bytes(b"not block data")
    exit_code = main(
        ["run", "kv-cache-check", "--metadata", str(json_path), str(backend)]
    )
    output = capsys.readouterr()
    rows = [json.loads(line) for line in output.out.splitlines()]
    assert exit_code == 0, output.err
    assert len(rows) == 1
    assert rows[-1] == {
        "type": "summary",
        "scanned_files": 2,
        "skipped_tmp_files": 1,
        "nan_count": 0,
        "inf_count": 0,
        "all_zero_regions": 0,
        "all_zero_payload_files": 0,
        "opaque_bytes": 0,
        "directory_errors": 0,
        "jobs": 4,
        "statuses": {"no_nan_in_typed_regions": 2},
    }


def test_cli_accepts_files_and_multiple_directories_together(
    directory_scan, tmp_path, capsys
):
    json_path, root, payload = directory_scan
    explicit = tmp_path / ("f" * 32)
    explicit.write_bytes(payload)
    (root / ("a" * 32)).write_bytes(payload)
    another = tmp_path / "another-backend" / "data"
    another.mkdir(parents=True)
    (another / ("b" * 32)).write_bytes(payload)
    exit_code = main(
        [
            "run",
            "kv-cache-check",
            "--metadata",
            str(json_path),
            str(explicit),
            str(root),
            str(another),
        ]
    )
    output = capsys.readouterr()
    rows = [json.loads(line) for line in output.out.splitlines()]
    assert exit_code == 0, output.err
    assert len(rows) == 1
    assert rows[-1]["scanned_files"] == 3
    assert rows[-1]["statuses"] == {"no_nan_in_typed_regions": 3}


@pytest.mark.parametrize("status", ["nan_found", "invalid_size", "error"])
def test_cli_directory_continues_after_an_invalid_file(
    directory_scan, status, capsys, monkeypatch
):
    json_path, root, payload = directory_scan
    (root / ("a" * 32)).write_bytes(payload)
    bad_block = root / ("b" * 32)
    if status == "nan_found":
        bad_block.write_bytes(struct.pack("<H", 0x7FC0) + payload[2:])
    elif status == "invalid_size":
        bad_block.write_bytes(b"short")
    else:
        bad_block.write_bytes(payload)
        open_record = checker._open_record

        def remove_before_open(path, flags):
            if Path(path) == bad_block:
                bad_block.unlink()
            return open_record(path, flags)

        monkeypatch.setattr(checker, "_open_record", remove_before_open)

    (root / ("c" * 32)).write_bytes(payload)
    exit_code = main(["run", "kv-cache-check", "--metadata", str(json_path), str(root)])
    output = capsys.readouterr()
    rows = [json.loads(line) for line in output.out.splitlines()]
    assert exit_code == 1
    assert len(rows) == 2
    assert rows[0]["file"] == str(bad_block)
    assert rows[0]["status"] == status
    assert rows[-1]["scanned_files"] == 3
    assert rows[-1]["statuses"] == {"no_nan_in_typed_regions": 2, status: 1}
    assert rows[-1]["nan_count"] == int(status == "nan_found")


@pytest.mark.parametrize("tmp_only", [False, True])
def test_cli_directory_requires_at_least_one_checked_file(
    directory_scan, tmp_only, capsys
):
    json_path, root, _ = directory_scan
    if tmp_only:
        (root / ("0" * 32 + ".tmp")).write_bytes(b"unfinished")
    exit_code = main(["run", "kv-cache-check", "--metadata", str(json_path), str(root)])
    output = capsys.readouterr()
    summary = json.loads(output.out)
    assert exit_code == 1
    assert summary["scanned_files"] == 0
    assert summary["skipped_tmp_files"] == int(tmp_only)
    assert summary["statuses"] == {}


def test_cli_reports_directory_traversal_errors(directory_scan, monkeypatch, capsys):
    json_path, root, payload = directory_scan
    good = root / ("a" * 32)
    good.write_bytes(payload)
    scandir = checker.os.scandir

    def scan(path):
        if path == root:
            raise PermissionError(13, "Permission denied", str(path))
        return scandir(path)

    monkeypatch.setattr(checker.os, "scandir", scan)
    assert (
        main(
            [
                "run",
                "kv-cache-check",
                "--metadata",
                str(json_path),
                str(root),
                str(good),
            ]
        )
        == 1
    )
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 2
    assert rows[0]["status"] == "error"
    assert rows[-1]["directory_errors"] == 1
    assert rows[-1]["scanned_files"] == 1


@pytest.mark.parametrize("byte_order,prefix", [("little", "<"), ("big", ">")])
@pytest.mark.parametrize(
    "dtype,code,values,nans,infs",
    [
        ("torch.bfloat16", "H", [0, 0x7F80, 0xFF80, 0x7F81, 0xFFC0], 2, 2),
        ("torch.float16", "H", [0, 0x7C00, 0xFC00, 0x7C01, 0xFE00], 2, 2),
        (
            "torch.float32",
            "I",
            [0, 0x7F800000, 0xFF800000, 0x7F800001, 0xFFC00000],
            2,
            2,
        ),
        (
            "torch.float64",
            "Q",
            [0, 0x7FF0000000000000, 0xFFF0000000000000, 0x7FF0000000000001],
            1,
            2,
        ),
        ("torch.float8_e4m3fn", "B", [0, 0x7E, 0x7F, 0xFF], 2, 0),
        ("torch.float8_e5m2", "B", [0, 0x7C, 0xFC, 0x7D, 0xFF], 2, 2),
        ("torch.float8_e4m3fnuz", "B", [0, 0x7F, 0x80, 0xFF], 1, 0),
        ("torch.float8_e5m2fnuz", "B", [0, 0x7F, 0x80, 0xFF], 1, 0),
        ("torch.float8_e8m0fnu", "B", [0, 0x80, 0xFE, 0xFF], 1, 0),
    ],
)
def test_float_bit_patterns_at_large_offsets(
    tmp_path, dtype, code, values, nans, infs, byte_order, prefix
):
    payload = bytes(1 << 20) + b"".join(
        struct.pack(prefix + code, value) for value in values
    )
    size = len(payload)
    data = {
        "schema_version": 1,
        "byte_order": byte_order,
        "store": {
            "label": "FA",
            "pipeline": "Posix",
            "record_size_bytes": size,
            "payload_size_bytes": size,
            "trailing_padding_bytes": 0,
        },
        "segments": [
            {
                "group_id": 0,
                "tail_block": 0,
                "file_offset_bytes": 0,
                "size_bytes": size,
                "opaque_bytes": 0,
                "padding_bytes": 0,
                "regions": [
                    {
                        "offset_bytes": 0,
                        "size_bytes": size,
                        "dtype": dtype,
                        "name": "test",
                        "component": "0",
                    }
                ],
            }
        ],
    }
    path = tmp_path / ("b" * 32)
    path.write_bytes(payload)
    result = checker.inspect_file(data, path)
    assert (result["nan_count"], result["inf_count"]) == (nans, infs)
    assert result["status"] == "nan_found"
    assert result["issues"][0]["first_nan_byte"] >= 1 << 20
    assert result["all_zero_regions"] == 0


def test_ten_mib_record_is_read_once(directory_scan, monkeypatch):
    path, root, _ = directory_scan
    metadata = json.loads(path.read_text())
    size = 10 << 20
    metadata["store"]["block_size_bytes"] = size
    segment = metadata["segments"][0]
    first = segment["regions"][0]
    first["size_bytes"] = size // 2
    segment.update(size_bytes=size, padding_bytes=16)
    segment["regions"].extend(
        [
            dict(first, offset_bytes=size // 2, size_bytes=16, dtype="torch.int32"),
            dict(first, offset_bytes=size // 2 + 32, size_bytes=size // 2 - 32),
        ]
    )
    block = root / ("a" * 32)
    payload = bytearray(size)
    struct.pack_into("<H", payload, size // 2 - 2, 0x7F80)
    payload[size // 2 + 16 : size // 2 + 32] = b"\xff" * 16
    struct.pack_into("<H", payload, size - 2, 0x7FC0)
    block.write_bytes(payload)
    with block.open("rb") as source:
        reader = MagicMock(wraps=source)
        reader.__enter__.return_value = reader
        monkeypatch.setattr(
            checker, "open", lambda *args, **kwargs: reader, raising=False
        )
        result = checker.inspect_file(metadata, block)
        reader.read.assert_called_once_with(size)
        reader.seek.assert_not_called()
    assert (result["nan_count"], result["inf_count"], result["all_zero_regions"]) == (
        1,
        1,
        1,
    )
    inf, integer, nan = result["issues"]
    assert inf["first_inf_byte"] == size // 2 - 2
    assert integer["all_zero"] and integer["file_offset_bytes"] == size // 2
    assert nan["first_nan_byte"] == size - 2


def test_short_record_read_is_reported(directory_scan, monkeypatch):
    path, root, payload = directory_scan
    block = root / ("a" * 32)
    block.write_bytes(payload)
    with block.open("rb") as source:
        reader = MagicMock(wraps=source)
        reader.__enter__.return_value = reader
        reader.read.return_value = payload[:-1]
        monkeypatch.setattr(
            checker, "open", lambda *args, **kwargs: reader, raising=False
        )
        with pytest.raises(ValueError, match="Short read"):
            checker.inspect_file(json.loads(path.read_text()), block)


def test_bounded_results_reuses_slots_while_first_task_is_pending():
    limit = 4
    pending = 0

    class Result(Future):
        def result(self):
            nonlocal pending
            value = super().result(timeout=0)
            pending -= 1
            return value

    slow = Result()

    class Pool:
        def submit(self, callback, item, *_):
            nonlocal pending
            pending += 1
            assert pending <= limit

            if item == 0:
                return slow
            if item == limit:
                slow.set_result(0)

            future = Result()
            future.set_result(item)
            return future

    results = checker._bounded_results(Pool(), range(100), {}, limit)
    assert next(results) == 1
    assert not slow.done()
    assert sorted(results) == [0, *range(2, 100)]
    assert pending == 0


@pytest.mark.parametrize(
    "case",
    [
        "empty",
        "missing_shard",
        "byte_order",
        "dtype",
        "padding",
        "missing_tail",
        "bad_json",
    ],
)
def test_invalid_layout_fails_before_scan(directory_scan, monkeypatch, capsys, case):
    path, root, _ = directory_scan
    data = json.loads(path.read_text())
    segment = data["segments"][0]
    if case == "empty":
        data["segments"] = []
    elif case == "missing_shard":
        data["store"].update(
            label="UCMDirect",
            layerwise=True,
            record_size_bytes=4096,
            shard_size_bytes=2048,
        )
        segment.update(shard_index=0, size_bytes=2048, padding_bytes=2032)
    elif case == "byte_order":
        data["byte_order"] = "LE"
    elif case == "dtype":
        segment["regions"][0]["dtype"] = "torch.unknown"
    elif case == "padding":
        data["store"]["block_size_bytes"] = 8192
    elif case == "missing_tail":
        data["store"]["payload_size_bytes"] = 32
    path.write_text("{" if case == "bad_json" else json.dumps(data))
    monkeypatch.setattr(
        checker, "_input_files", lambda *_: pytest.fail("unexpected traversal")
    )
    assert checker.scan(path, [root], 1) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"


def test_plan_is_built_once_and_explicit_tmp_is_an_error(
    directory_scan, monkeypatch, capsys
):
    path, root, payload = directory_scan
    for i in range(5):
        (root / f"{i:032x}").write_bytes(payload)
    unfinished = root / ("a" * 32 + ".tmp")
    unfinished.write_bytes(b"partial")
    build = checker.build_check_plan
    calls = []

    def count_build(metadata):
        calls.append(metadata)
        return build(metadata)

    monkeypatch.setattr(checker, "build_check_plan", count_build)
    assert checker.scan(path, [root, unfinished], 4) == 1
    error, summary = map(json.loads, capsys.readouterr().out.splitlines())
    assert len(calls) == 1
    assert error["status"] == "error" and error["file"] == str(unfinished)
    assert summary["skipped_tmp_files"] == 1
    assert summary["statuses"] == {"no_nan_in_typed_regions": 5, "error": 1}


def test_opaque_check_ignores_ghost_slots_and_alignment(directory_scan):
    path, root, _ = directory_scan
    data = json.loads(path.read_text())
    data["store"].update(
        label="UCMDirect", layerwise=True, record_size_bytes=4096, shard_size_bytes=2048
    )
    data["segments"] = [
        dict(
            shard_index=i,
            file_offset_bytes=i * 2048 + start,
            size_bytes=size,
            opaque_bytes=payload,
            padding_bytes=size - payload,
            regions=[],
        )
        for i in range(2)
        for start, size, payload in [(0, 16, 0), (16, 16, 16), (32, 2016, 0)]
    ]
    block = root / ("b" * 32)
    shard = bytes([255]) * 16 + bytes(16) + bytes([255]) * 2016
    block.write_bytes(shard * 2)
    assert checker.inspect_file(data, block)["status"] == "all_zero_found"
    block.write_bytes(shard + shard[:16] + b"\x01" + shard[17:])
    assert checker.inspect_file(data, block)["status"] == "incomplete"
