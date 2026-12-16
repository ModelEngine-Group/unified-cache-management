"""MLA/GQA P/D disaggregation role resolution and compatibility guard."""

from __future__ import annotations

import atexit
import json
import os
import socket
import threading
import time
import uuid
import weakref
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Optional

from ucm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)

_PD_ROLES = ("kv_producer", "kv_consumer")
_COMPAT_DIR_NAME = ".ucm_pd_compat"
_MEMBER_PREFIX = "member."
_COMPAT_VERSION = 1
_DEFAULT_HEARTBEAT_INTERVAL_SEC = 7.0
_DEFAULT_STALE_THRESHOLD_SEC = 60.0
_DEFAULT_RECHECK_INTERVAL_SEC = 5.0
_UNSET = "<unset>"


def _as_positive_int(value: Any) -> Optional[int]:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def get_multi_connector_pd_context(vllm_config: "VllmConfig") -> dict[str, Any]:
    """Return optional outer MultiConnector PD metadata attached to kv_transfer_config."""
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    ctx = getattr(ktc, "_ucm_pd_context", None)
    return ctx if isinstance(ctx, Mapping) else {}


def resolve_pd_role(vllm_config: "VllmConfig") -> str:
    """Resolve effective P/D role ('kv_producer', 'kv_consumer', or 'kv_both').

    Prefers the connector's own kv_role when explicitly set to kv_producer or
    kv_consumer; otherwise inherits the enclosing MultiConnector's PD role.
    """
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    kv_role = getattr(ktc, "kv_role", None) or "kv_both"
    if kv_role in _PD_ROLES:
        return kv_role
    outer_role = get_multi_connector_pd_context(vllm_config).get("outer_kv_role")
    if outer_role in _PD_ROLES:
        return outer_role
    return kv_role


def _extract_side_parallel(config: Mapping[str, Any], side: str) -> dict[str, int]:
    """Extract TP/PP/PCP/DCP sizes for one P/D side ('prefill' or 'decode')."""
    result: dict[str, int] = {}
    nested = config.get(side)
    if isinstance(nested, Mapping):
        for axis in ("tp_size", "pp_size", "pcp_size", "dcp_size"):
            val = _as_positive_int(nested.get(axis))
            if val is not None:
                result[axis] = val
    for axis in ("tp_size", "pp_size", "pcp_size", "dcp_size"):
        val = _as_positive_int(config.get(f"{side}_{axis}"))
        if val is not None:
            result[axis] = val
    return result


def validate_pd_peer_topology(
    vllm_config: "VllmConfig",
    launch_config: Optional[Mapping[str, Any]],
    pd_role: str,
    raw_extra_config: Optional[Mapping[str, Any]] = None,
) -> None:
    """Fail fast when declared prefill/decode parallelism cannot share KV cache.

    GQA requires identical TP/PP/PCP/DCP across prefill and decode. MLA latent
    KV is replicated across TP, DP, EP, and pure-PCP (DCP=1) ranks, so MLA only
    requires matching PP, DCP, and PCP when DCP>1.
    """
    is_mla = bool(
        getattr(getattr(vllm_config, "model_config", None), "is_deepseek_mla", False)
    )
    parallel = vllm_config.parallel_config
    local_axes = {
        "tp_size": _as_positive_int(getattr(parallel, "tensor_parallel_size", 1)) or 1,
        "pp_size": _as_positive_int(getattr(parallel, "pipeline_parallel_size", 1))
        or 1,
        "pcp_size": _as_positive_int(
            getattr(parallel, "prefill_context_parallel_size", 1)
        )
        or 1,
        "dcp_size": _as_positive_int(
            getattr(parallel, "decode_context_parallel_size", 1)
        )
        or 1,
    }

    candidate_configs: list[Mapping[str, Any]] = []
    if isinstance(raw_extra_config, Mapping):
        candidate_configs.append(raw_extra_config)
    if isinstance(launch_config, Mapping) and launch_config is not raw_extra_config:
        candidate_configs.append(launch_config)
    ktc = getattr(vllm_config, "kv_transfer_config", None)
    extra = getattr(ktc, "kv_connector_extra_config", None)
    if (
        isinstance(extra, Mapping)
        and extra is not launch_config
        and extra is not raw_extra_config
    ):
        candidate_configs.append(extra)
    for peer_cfg in get_multi_connector_pd_context(vllm_config).get("peer_configs", ()):
        if isinstance(peer_cfg, Mapping):
            candidate_configs.append(peer_cfg)

    prefill_axes: dict[str, int] = {}
    decode_axes: dict[str, int] = {}
    for cfg in candidate_configs:
        prefill_axes.update(_extract_side_parallel(cfg, "prefill"))
        decode_axes.update(_extract_side_parallel(cfg, "decode"))

    if not prefill_axes and not decode_axes:
        return

    any_dcp_gt_1 = (
        local_axes["dcp_size"] > 1
        or (prefill_axes.get("dcp_size") or 1) > 1
        or (decode_axes.get("dcp_size") or 1) > 1
    )
    if is_mla:
        checked_axes = (
            ("pp_size", "pcp_size", "dcp_size")
            if any_dcp_gt_1
            else ("pp_size", "dcp_size")
        )
    else:
        checked_axes = ("tp_size", "pp_size", "pcp_size", "dcp_size")

    diffs: list[str] = []
    for axis in checked_axes:
        p_val = prefill_axes.get(axis)
        d_val = decode_axes.get(axis)
        if p_val is not None and d_val is not None and p_val != d_val:
            diffs.append(f"{axis}(prefill={p_val}, decode={d_val})")
            continue
        if pd_role == "kv_consumer" and p_val is not None and p_val != local_axes[axis]:
            diffs.append(f"{axis}(decode_local={local_axes[axis]}, prefill={p_val})")
        elif (
            pd_role == "kv_producer" and d_val is not None and d_val != local_axes[axis]
        ):
            diffs.append(f"{axis}(prefill_local={local_axes[axis]}, decode={d_val})")

    if diffs:
        req_desc = (
            "MLA P/D disaggregation requires identical PP and DCP (plus PCP when DCP>1)"
            if is_mla
            else "GQA P/D disaggregation requires identical TP/PP/PCP/DCP"
        )
        raise ValueError(
            f"Incompatible P/D launch configuration: {req_desc} between prefill "
            f"and decode so KV cache blocks can hit across nodes. Mismatches: "
            f"{', '.join(diffs)}."
        )


def build_pd_compat_signature(
    vllm_config: "VllmConfig",
    connector: Any,
    sparse_c8_flags: tuple[bool, bool],
) -> dict[str, Any]:
    """Build the launch signature that must match between P and D for cache hits."""
    parallel = vllm_config.parallel_config
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    speculative_config = getattr(vllm_config, "speculative_config", None)

    is_mla = bool(getattr(model_config, "is_deepseek_mla", False))
    pcp_size = int(getattr(parallel, "prefill_context_parallel_size", 1))
    dcp_size = int(getattr(parallel, "decode_context_parallel_size", 1))
    mla_pure_pcp_agnostic = is_mla and dcp_size == 1
    interleave = (
        int(getattr(parallel, "cp_kv_cache_interleave_size", 1))
        if (dcp_size > 1 or (pcp_size > 1 and not is_mla))
        else 1
    )
    spec_method = (
        str(getattr(speculative_config, "method", "") or "")
        if speculative_config is not None
        else ""
    )
    spec_tokens = (
        int(getattr(speculative_config, "num_speculative_tokens", 0) or 0)
        if speculative_config is not None
        else 0
    )
    hash_meta = ""
    request_hasher = getattr(connector, "request_hasher", None)
    if request_hasher is not None and hasattr(request_hasher, "meta_bytes"):
        hash_meta = request_hasher.meta_bytes.decode("utf-8", errors="replace")

    signature: dict[str, Any] = {
        "model_name": model_config.model.rstrip("/").split("/")[-1],
        "is_mla": is_mla,
        "use_layerwise": bool(getattr(connector, "use_layerwise", False)),
        "pp_size": int(parallel.pipeline_parallel_size),
        "pp_layer_partition": (
            os.getenv("VLLM_PP_LAYER_PARTITION", "")
            if int(parallel.pipeline_parallel_size) > 1
            else ""
        ),
        "dcp_size": dcp_size,
        "cp_kv_cache_interleave_size": interleave,
        "block_size": int(
            getattr(connector, "hash_block_size", cache_config.block_size)
        ),
        "cache_dtype": str(getattr(cache_config, "cache_dtype", "auto")),
        "dtype": str(model_config.dtype),
        "spec_method": spec_method,
        "spec_tokens": spec_tokens,
        "sfa_c8": bool(sparse_c8_flags[0]),
        "li_c8": bool(sparse_c8_flags[1]),
        "hash_meta": hash_meta,
    }
    if not is_mla:
        signature["tp_size"] = int(parallel.tensor_parallel_size)
    if not mla_pure_pcp_agnostic:
        signature["pcp_size"] = pcp_size
    return signature


def extract_storage_backend_roots(
    connector_configs: list[Mapping[str, Any]],
) -> list[str]:
    """Return raw shared filesystem backend roots prior to PP stage suffixing."""
    if not connector_configs:
        return []
    store_cfg = connector_configs[0].get("ucm_connector_config", {})
    if not isinstance(store_cfg, Mapping):
        return []
    raw_backends = store_cfg.get("storage_backends")
    if not raw_backends:
        return []
    if isinstance(raw_backends, str):
        if os.name == "nt":
            if ";" in raw_backends:
                roots = [
                    entry.strip() for entry in raw_backends.split(";") if entry.strip()
                ]
            elif len(raw_backends) >= 2 and raw_backends[1] == ":":
                roots = [raw_backends.strip()]
            else:
                roots = [
                    entry.strip() for entry in raw_backends.split(":") if entry.strip()
                ]
        else:
            roots = [
                entry.strip() for entry in raw_backends.split(":") if entry.strip()
            ]
    elif isinstance(raw_backends, (list, tuple)):
        roots = [str(entry).strip() for entry in raw_backends if str(entry).strip()]
    else:
        return []
    # Preserve order while deduplicating normalized paths.
    seen: set[str] = set()
    unique_roots: list[str] = []
    for root in roots:
        norm = os.path.normpath(root)
        if norm not in seen:
            seen.add(norm)
            unique_roots.append(norm)
    return unique_roots


def _diff_signatures(mine: Mapping[str, Any], peer: Mapping[str, Any]) -> list[str]:
    diffs: list[str] = []
    for key in sorted(set(mine) | set(peer)):
        my_val = mine.get(key, _UNSET)
        peer_val = peer.get(key, _UNSET)
        if my_val != peer_val:
            diffs.append(f"{key}(this={my_val!r}, peer={peer_val!r})")
    return diffs


def _is_local_pid_dead(peer_host: str, peer_pid: Any, local_host: str) -> bool:
    if peer_host != local_host:
        return False
    pid = _as_positive_int(peer_pid)
    if pid is None or pid == os.getpid():
        return False
    if os.name == "nt":
        # Windows maps signal 0 in os.kill() to CTRL_C_EVENT; query handle instead.
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            # ERROR_ACCESS_DENIED (5) means the process exists.
            return kernel32.GetLastError() != 5
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return exit_code.value != 259  # STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    except PermissionError:
        return False
    except OSError:
        return False
    return False


class PDCompatGuard:
    """Liveness-tracked cross-instance P/D compatibility guard on shared backends."""

    def __init__(
        self,
        backend_roots: list[str],
        kv_role: str,
        signature: dict[str, Any],
        *,
        heartbeat_interval_sec: float = _DEFAULT_HEARTBEAT_INTERVAL_SEC,
        stale_threshold_sec: float = _DEFAULT_STALE_THRESHOLD_SEC,
        recheck_interval_sec: float = _DEFAULT_RECHECK_INTERVAL_SEC,
    ) -> None:
        self._backend_roots = list(backend_roots)
        self._kv_role = kv_role
        self._signature = dict(signature)
        self._heartbeat_interval_sec = heartbeat_interval_sec
        self._stale_threshold_sec = stale_threshold_sec
        self._recheck_interval_sec = recheck_interval_sec

        self._hostname = socket.gethostname()
        self._pid = os.getpid()
        self._member_name = (
            f"{_MEMBER_PREFIX}{self._hostname}.{self._pid}.{uuid.uuid4().hex[:8]}.json"
        )
        self._member_paths: list[str] = []
        self._stop_event = threading.Event()
        self._heartbeat_thread: Optional[threading.Thread] = None
        self._last_verify_monotonic = 0.0
        self._started = False

    def _build_payload(self) -> str:
        return json.dumps(
            {
                "version": _COMPAT_VERSION,
                "kv_role": self._kv_role,
                "hostname": self._hostname,
                "pid": self._pid,
                "updated_at": time.time(),
                "signature": self._signature,
            },
            sort_keys=True,
        )

    def _write_member_file(self, member_path: str) -> None:
        compat_dir = os.path.dirname(member_path)
        os.makedirs(compat_dir, exist_ok=True)
        tmp_path = f"{member_path}.tmp.{uuid.uuid4().hex[:8]}"
        payload = self._build_payload()
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                fh.write(payload)
                fh.flush()
            os.replace(tmp_path, member_path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    def start(self) -> None:
        """Register this instance on existing backend roots and verify live peers."""
        active_paths: list[str] = []
        for root in self._backend_roots:
            if not os.path.isdir(root):
                continue
            member_path = os.path.join(root, _COMPAT_DIR_NAME, self._member_name)
            try:
                self._write_member_file(member_path)
            except OSError as e:
                logger.warning(
                    "Unable to write UCM P/D compatibility marker under %s: %s",
                    root,
                    e,
                )
                continue
            active_paths.append(member_path)

        self._member_paths = active_paths
        if not self._member_paths:
            return

        try:
            self.verify_peers()
        except Exception:
            self.stop()
            raise

        self._started = True
        self._start_heartbeat()
        weak_self = weakref.ref(self)

        def _cleanup_on_exit() -> None:
            guard = weak_self()
            if guard is not None:
                guard.stop()

        atexit.register(_cleanup_on_exit)

    def _start_heartbeat(self) -> None:
        if self._heartbeat_interval_sec <= 0:
            return
        weak_self = weakref.ref(self)

        def _run() -> None:
            while True:
                guard = weak_self()
                if guard is None or guard._stop_event.wait(
                    guard._heartbeat_interval_sec
                ):
                    return
                for member_path in list(guard._member_paths):
                    try:
                        guard._write_member_file(member_path)
                    except OSError:
                        pass

        thread = threading.Thread(
            target=_run,
            name="ucm-pd-compat-heartbeat",
            daemon=True,
        )
        thread.start()
        self._heartbeat_thread = thread

    def maybe_verify_peers(self) -> None:
        """Rate-limited peer check to catch simultaneous P/D startup races."""
        if not self._started or not self._member_paths:
            return
        now = time.monotonic()
        if now - self._last_verify_monotonic < self._recheck_interval_sec:
            return
        self.verify_peers()

    def verify_peers(self) -> None:
        """Raise ValueError if any live P/D peer has an incompatible signature."""
        self._last_verify_monotonic = time.monotonic()
        now = time.time()
        for member_path in self._member_paths:
            compat_dir = os.path.dirname(member_path)
            backend_root = os.path.dirname(compat_dir)
            try:
                entries = list(os.scandir(compat_dir))
            except OSError:
                continue

            for entry in entries:
                if (
                    entry.name == self._member_name
                    or not entry.name.startswith(_MEMBER_PREFIX)
                    or not entry.name.endswith(".json")
                ):
                    continue
                try:
                    with open(entry.path, encoding="utf-8") as fh:
                        peer = json.load(fh)
                except (OSError, ValueError):
                    continue
                if not isinstance(peer, Mapping):
                    continue

                updated_at = peer.get("updated_at")
                peer_host = str(peer.get("hostname", ""))
                peer_pid = peer.get("pid")
                is_stale = (
                    not isinstance(updated_at, (int, float))
                    or (now - float(updated_at)) >= self._stale_threshold_sec
                    or _is_local_pid_dead(peer_host, peer_pid, self._hostname)
                )
                if is_stale:
                    try:
                        os.unlink(entry.path)
                    except OSError:
                        pass
                    continue

                peer_role = str(peer.get("kv_role", "kv_both"))
                if self._kv_role not in _PD_ROLES and peer_role not in _PD_ROLES:
                    continue

                peer_sig = peer.get("signature")
                if not isinstance(peer_sig, Mapping):
                    continue
                diffs = _diff_signatures(self._signature, peer_sig)
                if diffs:
                    raise ValueError(
                        "Incompatible P/D launch configuration on shared UCM "
                        f"backend '{backend_root}': this instance "
                        f"({self._kv_role}) cannot share KV cache hits with "
                        f"live peer '{peer_host}:{peer_pid}' ({peer_role}). "
                        f"Mismatched fields: {', '.join(diffs)}. "
                        "P/D disaggregation requires compatible model, "
                        "parallelism (GQA: TP/PP/PCP/DCP; MLA: PP/DCP and PCP "
                        "when DCP>1), block_size, dtype, cache quantization, "
                        "speculative config, and connector layout."
                    )

    def stop(self) -> None:
        self._stop_event.set()
        self._started = False
        for member_path in self._member_paths:
            try:
                os.unlink(member_path)
            except OSError:
                pass
        self._member_paths = []
