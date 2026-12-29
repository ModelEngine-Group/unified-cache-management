# SPDX-License-Identifier: MIT
"""UCM Store settings shared by every supported vLLM version.

KVTransferConfig and the Store's own knobs are the same on every version; only
the engine arguments around them differ.
"""

from __future__ import annotations

from pathlib import Path

from ....spec import ModelCheckConfig

_POSIX_FLOOR_CAPACITY_GB = 10240


def storage_root(args: ModelCheckConfig, config: dict, store_root: Path) -> Path:
    """Resolve the storage root of one run.

    A storage_backends set in the spec names a directory that every run on
    the host shares, so each run gets its own subdirectory under it: a reused
    path would serve one run's blocks to the next and break the cold-start
    expectation. Without a configured path the run keeps its own temporary
    directory.
    """
    configured = config.get("storage_backends")
    if not configured:
        return store_root.resolve()
    scratch = args.scratch
    run_name = Path(str(scratch)).name if scratch else store_root.parent.name
    root = Path(str(configured)).expanduser() / run_name
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def build_kv_transfer_config(args: ModelCheckConfig, store_root: Path):
    from vllm.config import KVTransferConfig

    if args.ucm.connector == "v1":
        module_path = "ucm.integration.vllm.ucm_connector"
    elif args.ucm.connector == "v2":
        module_path = "ucm.integration.vllm.v2.ucm_connector"
    else:
        raise ValueError(f"Unsupported connector version: {args.ucm.connector}")

    if args.ucm.ucm_config:
        extra = {"UCM_CONFIG_FILE": str(args.ucm.ucm_config.resolve())}
    else:
        # The spec's ucm block is UCM's own kv_connector_extra_config; only the
        # pieces the run owns are filled in when the spec leaves them out.
        extra = dict(args.ucm.extra)
        if args.ucm.connector == "v1":
            connectors = extra.get("ucm_connectors")
            if not connectors:
                connectors = [
                    {
                        "ucm_connector_name": "UcmPipelineStore",
                        "ucm_connector_config": {},
                    }
                ]
                extra["ucm_connectors"] = connectors
            for entry in connectors:
                config = entry.setdefault("ucm_connector_config", {})
                config["storage_backends"] = str(storage_root(args, config, store_root))
                config.setdefault(
                    "store_pipeline", "Cache|Posix" if args.vllm.pp > 1 else "Cache"
                )
            extra.setdefault("enable_event_sync", args.kv_device != "cpu")
            extra.setdefault("load_tokens_threshold", 0)

    apply_posix_capacity(extra, store_root, args.vllm.pp)
    return KVTransferConfig(
        kv_connector="UCMConnector",
        kv_connector_module_path=module_path,
        kv_role="kv_both",
        kv_load_failure_policy="fail",
        kv_connector_extra_config=extra,
    )


def apply_posix_capacity(extra, store_root, pp_size):
    """Size the Posix stage so UCM can run its garbage collection.

    Cache2 refuses a Posix stage that cannot recycle anything, and its minimum
    grows with the Cache budget, so the free space alone is usually below what
    the generous Cache floor needs. A model-check run dumps a few GiB at most,
    so configure at least 10240 GiB and never go below the free space. A
    posix_capacity_gb set in the spec is left alone.
    """
    connectors = extra.get("ucm_connectors") if isinstance(extra, dict) else None
    if not connectors:
        return
    connector = connectors[0]
    if connector.get("ucm_connector_name") != "UcmPipelineStore":
        return
    config = connector.setdefault("ucm_connector_config", {})
    if "Posix" not in str(config.get("store_pipeline", "")):
        return
    import shutil

    if "posix_capacity_gb" in config:
        return
    root = Path(str(config.get("storage_backends") or store_root))
    root.mkdir(parents=True, exist_ok=True)
    free_gib = int(shutil.disk_usage(root).free // (1 << 30))
    floor_gib = _POSIX_FLOOR_CAPACITY_GB
    config["posix_capacity_gb"] = max(free_gib, floor_gib, max(int(pp_size), 1))
