"""Test the offline checker and its Toolkit entry point using plain bytes."""

import json
import struct
import sys
from pathlib import Path
from types import SimpleNamespace as NS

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


def test_cli_help_works_without_numpy_and_reports_missing_extra(monkeypatch, capsys):
    monkeypatch.setattr(adapter, "find_spec", lambda _name: None)
    assert main(["run", "kv-cache-check", "--help"]) == 0
    assert "ucm-toolkit run kv-cache-check" in capsys.readouterr().out

    assert main(["run", "kv-cache-check", "--metadata", "missing.json", "data"]) == 2
    assert "ucm-toolkit[kv-cache-check]" in capsys.readouterr().err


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


@pytest.mark.parametrize("status", ["nan_found", "invalid_size"])
def test_cli_directory_continues_after_an_invalid_file(directory_scan, status, capsys):
    json_path, root, payload = directory_scan
    (root / ("a" * 32)).write_bytes(payload)
    bad = struct.pack("<H", 0x7FC0) + payload[2:] if status == "nan_found" else b"short"
    (root / ("b" * 32)).write_bytes(bad)
    (root / ("c" * 32)).write_bytes(payload)
    exit_code = main(["run", "kv-cache-check", "--metadata", str(json_path), str(root)])
    output = capsys.readouterr()
    rows = [json.loads(line) for line in output.out.splitlines()]
    assert exit_code == 1
    assert len(rows) == 2
    assert rows[0]["file"] == str(root / ("b" * 32))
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
def test_float_bit_patterns_across_chunk_boundary(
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
    assert result["issues"][0]["first_nan_byte"] >= checker.CHUNK_BYTES
    assert result["all_zero_regions"] == 0


def test_bounded_results_keeps_only_the_configured_number_of_tasks_pending():
    submitted = 0

    class Pool:
        def submit(self, callback, item, *_):
            nonlocal submitted
            submitted += 1
            assert submitted <= 4

            def result():
                nonlocal submitted
                submitted -= 1
                return item

            return NS(result=result)

    assert list(checker._bounded_results(Pool(), range(100), {}, True, 4)) == list(
        range(100)
    )
    assert submitted == 0
