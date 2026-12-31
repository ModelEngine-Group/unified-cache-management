# SPDX-License-Identifier: MIT
"""Provision offline metadata-only snapshots for the models a case spec names.

Downloads only lightweight metadata files (config.json, quant_model_description.json,
tokenizer/processor configs, and custom modeling *.py files) -- never weight shards --
and writes a SHA256 manifest.json consumed by the model-check runs. Every model and
draft repository comes from the spec, so adding a model never touches this file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from uuid import uuid4

from .spec import SpecError, load_cases_spec

METADATA_ALLOW_PATTERNS = [
    "*.json",
    "*.py",
    "*.jinja",
    "*.model",
    "*.tiktoken",
    "merges.txt",
    "vocab.txt",
]

METADATA_IGNORE_PATTERNS = [
    "*.safetensors",
    "*.safetensors.index.json",
    "*.bin",
    "*.bin.index.json",
    "*.pt",
    "*.pth",
    "*.gguf",
    "*.onnx",
]


def _is_metadata_file(rel_path: str) -> bool:
    lower = rel_path.lower()
    if lower.endswith(
        (
            ".safetensors",
            ".safetensors.index.json",
            ".bin",
            ".bin.index.json",
            ".pt",
            ".pth",
            ".gguf",
            ".onnx",
        )
    ):
        return False
    return lower.endswith((".json", ".py", ".jinja", ".model", ".tiktoken")) or Path(
        lower
    ).name in ("merges.txt", "vocab.txt")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_via_modelscope_sdk(repo_id: str, target_dir: Path, revision: str) -> None:
    from modelscope.hub.snapshot_download import snapshot_download

    snapshot_download(
        model_id=repo_id,
        revision=revision,
        local_dir=str(target_dir),
        allow_patterns=METADATA_ALLOW_PATTERNS,
        ignore_patterns=METADATA_IGNORE_PATTERNS,
    )


def _download_via_http(repo_id: str, target_dir: Path, revision: str) -> None:
    api_url = (
        f"https://www.modelscope.cn/api/v1/models/{repo_id}/repo/files"
        f"?Revision={urllib.parse.quote(revision)}&Recursive=True"
    )
    req = urllib.request.Request(api_url, headers={"User-Agent": "ucm-model-check/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    files = (payload.get("Data") or {}).get("Files") or []
    downloaded = 0
    for entry in files:
        if entry.get("Type") != "blob":
            continue
        rel_path = entry.get("Path") or entry.get("Name") or ""
        if not rel_path or not _is_metadata_file(rel_path):
            continue
        encoded_path = urllib.parse.quote(rel_path, safe="/")
        file_url = (
            f"https://www.modelscope.cn/models/{repo_id}/resolve/"
            f"{urllib.parse.quote(revision)}/{encoded_path}"
        )
        dst = target_dir / rel_path
        dst.parent.mkdir(parents=True, exist_ok=True)
        file_req = urllib.request.Request(
            file_url, headers={"User-Agent": "ucm-model-check/1.0"}
        )
        with urllib.request.urlopen(file_req, timeout=60) as stream:
            dst.write_bytes(stream.read())
        downloaded += 1
    if downloaded == 0:
        raise RuntimeError(f"No metadata files downloaded from ModelScope {repo_id}")


def _is_provisioned(
    entry: dict[str, object] | None, repo_id: str, revision: str, model_dir: Path
) -> bool:
    """Whether the manifest entry still matches this repository and its files."""
    if (
        not entry
        or entry.get("repo_id") != repo_id
        or entry.get("revision") != revision
    ):
        return False
    files = entry.get("files_sha256") or {}
    if "config.json" not in files:
        return False
    for rel, digest in files.items():
        path = model_dir / rel
        if not path.is_file() or _sha256_file(path) != digest:
            return False
    return True


def fetch_one(
    model_id: str,
    repo_id: str,
    out_root: Path,
    *,
    platform: str,
    revision: str,
    use_http_only: bool,
) -> dict[str, object]:
    """Provision one model in a staging directory and swap it in when complete.

    A download that does not deliver config.json leaves the previous snapshot
    in place, so a reused --out never mixes one version's files into another's
    manifest.
    """
    final_dir = out_root / platform / model_id
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{model_id}-", dir=final_dir.parent))
    previous = None
    try:
        used_sdk = False
        if not use_http_only:
            try:
                _download_via_modelscope_sdk(repo_id, staging, revision)
                used_sdk = True
            except ImportError:
                used_sdk = False
        if not used_sdk:
            _download_via_http(repo_id, staging, revision)

        files_sha256: dict[str, str] = {}
        for file_path in sorted(staging.rglob("*")):
            if not file_path.is_file():
                continue
            rel = file_path.relative_to(staging).as_posix()
            if rel.startswith(".") or not _is_metadata_file(rel):
                continue
            files_sha256[rel] = _sha256_file(file_path)

        if "config.json" not in files_sha256:
            raise RuntimeError(f"{repo_id} did not provide config.json")

        if final_dir.exists():
            previous = final_dir.with_name(f".{model_id}-previous-{uuid4().hex[:8]}")
            final_dir.rename(previous)
        try:
            staging.rename(final_dir)
        except Exception:
            if previous is not None and previous.exists():
                previous.rename(final_dir)
            raise
        return {
            "path": str(final_dir.resolve()),
            "resolved_path": str(final_dir.resolve()),
            "source": "modelscope",
            "repo_id": repo_id,
            "revision": revision,
            "files_sha256": files_sha256,
        }
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        if previous is not None:
            shutil.rmtree(previous, ignore_errors=True)


_MODELSCOPE_PREFIXES = (
    "https://www.modelscope.cn/models/",
    "http://www.modelscope.cn/models/",
    "www.modelscope.cn/models/",
)


def _repo_id(value: str) -> str:
    """Accept a ModelScope repo id or a full model page URL."""
    text = value.strip().rstrip("/")
    for prefix in _MODELSCOPE_PREFIXES:
        if text.startswith(prefix):
            return text[len(prefix) :]
    return text


def _plan(spec) -> dict[tuple[str, str], tuple[str, str]]:
    """Map (platform, name) -> (repo, revision) for every model the spec needs."""
    plan: dict[tuple[str, str], tuple[str, str]] = {}

    def add(name: str, repo: str, revision: str) -> None:
        key = (spec.platform, name)
        entry = (_repo_id(repo), revision)
        if key in plan and plan[key] != entry:
            raise SpecError(
                f"{spec.path}: {spec.platform}/{name} maps to both "
                f"{plan[key]} and {entry}"
            )
        plan[key] = entry

    for case in spec.cases:
        add(case.model.name, case.model.repo, case.model.revision)
        draft = case.model.draft
        if draft:
            add(draft["name"], draft["repo"], draft["revision"])
    return plan


def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases", required=True, type=Path, help="YAML case spec to provision"
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="output root directory (holds <platform>/<model>/ and manifest.json)",
    )
    parser.add_argument(
        "--http-only",
        action="store_true",
        help="skip modelscope SDK and fetch via direct ModelScope HTTP API",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    spec = load_cases_spec(args.cases)
    plan = _plan(spec)
    missing = sorted(
        f"{platform}/{name}"
        for (platform, name), (repo, _) in plan.items()
        if not repo or repo.upper() == "TODO"
    )
    if missing:
        raise SystemExit(
            "These models have no repository configured (repo: TODO): "
            + ", ".join(missing)
        )
    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )

    failures: list[tuple[str, str]] = []
    for (platform, model_id), (repo_id, revision) in sorted(plan.items()):
        key = f"{platform}/{model_id}"
        if _is_provisioned(
            manifest.get(key), repo_id, revision, out_root / platform / model_id
        ):
            print(f"Up to date: {key}", flush=True)
            continue
        print(f"Fetching {key} <- {repo_id} ({revision})...", flush=True)
        try:
            manifest[f"{platform}/{model_id}"] = fetch_one(
                model_id,
                repo_id,
                out_root,
                platform=platform,
                revision=revision,
                use_http_only=args.http_only,
            )
            manifest_path.write_text(
                json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            print(
                f"  OK: {len(manifest[f'{platform}/{model_id}']['files_sha256'])} metadata files",
                flush=True,
            )
        except Exception as exc:
            failures.append((f"{platform}/{model_id}", f"{type(exc).__name__}: {exc}"))
            print(f"  FAIL: {platform}/{model_id} ({repo_id}): {exc}", flush=True)

    print(f"\nManifest written to: {manifest_path}", flush=True)
    if failures:
        summary = ", ".join(f"{m} ({err})" for m, err in failures)
        raise SystemExit(f"Some models failed to fetch: {summary}")


if __name__ == "__main__":
    main()
