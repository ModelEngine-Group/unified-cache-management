# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ast
import hashlib
import inspect
import logging
import pickle
import textwrap
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.v1.request import Request

try:
    from vllm.v1.core.kv_cache_utils import generate_block_hash_extra_keys
except ImportError:  # pragma: no cover - depends on the installed vLLM version
    generate_block_hash_extra_keys = None

try:
    from vllm.v1.core.kv_cache_utils import (
        generate_lookahead_block_hash_extra_keys,
    )
except ImportError:  # pragma: no cover - vLLM < 0.34 has no lookahead hashing
    generate_lookahead_block_hash_extra_keys = None

try:
    from ucm.logger import init_logger

    logger = init_logger(__name__)
except Exception:  # pragma: no cover - CPU-only tests without native ucmlogger
    logger = logging.getLogger(__name__)


class RequestHashError(RuntimeError):
    """Raised when UCM cannot safely hash all KV-affecting request semantics."""


def _request_has_extra_hash_semantics(request: "Request") -> bool:
    return bool(
        getattr(request, "mm_features", None)
        or getattr(request, "lora_request", None) is not None
        or getattr(request, "cache_salt", None)
        or getattr(request, "prompt_embeds", None) is not None
    )


def _validate_request_hash_semantics(
    request: "Request", num_hash_lookahead_tokens: int = 0
) -> None:
    if not _request_has_extra_hash_semantics(request):
        return
    helper = (
        generate_lookahead_block_hash_extra_keys
        if num_hash_lookahead_tokens
        else generate_block_hash_extra_keys
    )
    if helper is None:
        name = (
            "generate_lookahead_block_hash_extra_keys"
            if num_hash_lookahead_tokens
            else "generate_block_hash_extra_keys"
        )
        raise RequestHashError(
            f"The installed vLLM does not expose {name}(), "
            "but this request contains KV-affecting semantics beyond token IDs."
        )


def _generate_extra_keys_with_lookahead(
    request: "Request",
    start_token_idx: int,
    end_token_idx: int,
    start_mm_idx: int,
    num_hash_lookahead_tokens: int,
) -> tuple[tuple[Any, ...] | None, int]:
    """Include the drafter's lookahead tokens in both full and partial keys."""
    try:
        if not num_hash_lookahead_tokens:
            if generate_block_hash_extra_keys is None:
                return None, start_mm_idx
            return generate_block_hash_extra_keys(
                request, start_token_idx, end_token_idx, start_mm_idx
            )

        hash_end = end_token_idx + num_hash_lookahead_tokens
        extra_keys, mm_idx = None, start_mm_idx
        if generate_lookahead_block_hash_extra_keys is not None:
            extra_keys, mm_idx = generate_lookahead_block_hash_extra_keys(
                request, start_token_idx, end_token_idx, hash_end, start_mm_idx
            )
        return (extra_keys, *request.all_token_ids[end_token_idx:hash_end]), mm_idx
    except Exception as exc:
        raise RequestHashError(
            "Failed to generate vLLM block hash extra keys for UCM: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _collect_layout_classes() -> list[type]:
    """KVCacheLayout subclasses (recursive) plus the standalone HMA layout.
    The explicit imports pin the class set so scheduler and worker compute
    an identical digest.
    """
    import ucm.integration.vllm.hla_connector
    import ucm.integration.vllm.hma_connector as hma_module
    import ucm.integration.vllm.ucm_connector as ucm_module

    classes: set[type] = set()

    def walk(cls: type) -> None:
        classes.add(cls)
        for subclass in cls.__subclasses__():
            walk(subclass)

    walk(ucm_module.KVCacheLayout)
    classes.add(hma_module.KVCacheGroupLayout)
    return sorted(classes, key=lambda cls: f"{cls.__module__}.{cls.__qualname__}")


def _layout_source_digest() -> str:
    """Digest of the normalized source of all layout classes; any
    behavior-relevant layout change re-keys every block hash. Falls back
    to the installed package version when sources are unavailable."""
    try:
        digest = hashlib.sha256()
        for cls in _collect_layout_classes():
            source = inspect.getsource(cls)
            tree = ast.parse(textwrap.dedent(source))
            digest.update(f"{cls.__module__}.{cls.__qualname__}:".encode("utf-8"))
            digest.update(ast.dump(tree, include_attributes=False).encode("utf-8"))
        return digest.hexdigest()[:16]
    except OSError:
        # Sourceless deployment: fall back to per-version isolation.
        from importlib.metadata import PackageNotFoundError, version

        try:
            return version("uc-manager")
        except PackageNotFoundError:
            return "unknown"


class RequestHasher:
    """Generate stable identifiers using caller-provided namespace metadata."""

    # CPython releases the GIL for hashlib updates of 2048 bytes or more.
    _HASH_UPDATE_MAX_BYTES = 2047

    # Process-wide: `vllm_config.num_hash_lookahead_tokens` is fixed once the
    # engine is configured and every connector builds its hashers from that one
    # config, so a class default keeps the construction sites unchanged.
    num_hash_lookahead_tokens: int = 0

    @classmethod
    def configure(cls, num_hash_lookahead_tokens: int) -> None:
        """Bind the engine's hash lookahead for every hasher built afterwards."""
        cls.num_hash_lookahead_tokens = max(int(num_hash_lookahead_tokens), 0)

    def __init__(self, meta: str):
        self.meta_bytes = meta.encode("utf-8")
        # MD5 state after the fixed prefix; copy it before updating.
        self._meta_md5_state = hashlib.md5(self.meta_bytes)
        self.seed = self("UCM_HASH_SEED")

    def __call__(self, input_data) -> bytes:
        if isinstance(input_data, bytes):
            input_bytes = input_data
        else:
            input_bytes = pickle.dumps(input_data, protocol=pickle.HIGHEST_PROTOCOL)

        h = self._meta_md5_state.copy()
        chunk_size = self._HASH_UPDATE_MAX_BYTES
        if len(input_bytes) <= chunk_size:
            h.update(input_bytes)
        else:
            view = memoryview(input_bytes)
            for start in range(0, len(view), chunk_size):
                h.update(view[start : start + chunk_size])
        return h.digest()

    def compute_partial_block_hash_chain(
        self,
        request: "Request",
        parent_hash: bytes,
        block_start: int,
        end_token: int,
        match_unit: int,
    ) -> dict[int, bytes]:
        """Rebuild a target block's hash chain at match_unit granularity."""
        if match_unit <= 0 or block_start % match_unit != 0:
            raise ValueError(
                f"block_start={block_start} must align to match_unit={match_unit}."
            )
        if end_token < block_start or end_token % match_unit != 0:
            raise ValueError(
                f"end_token={end_token} must be aligned to match_unit={match_unit} "
                f"and no earlier than block_start={block_start}."
            )
        token_ids = request.all_token_ids
        lookahead = self.num_hash_lookahead_tokens
        if end_token > len(token_ids) - lookahead:
            raise ValueError(
                f"end_token={end_token} exceeds request length={len(token_ids)} "
                f"minus num_hash_lookahead_tokens={lookahead}."
            )
        _validate_request_hash_semantics(request, lookahead)

        parent = parent_hash
        curr_mm_idx = 0
        block_hashes: dict[int, bytes] = {}
        for start in range(block_start, end_token, match_unit):
            end = start + match_unit
            extra_keys, curr_mm_idx = _generate_extra_keys_with_lookahead(
                request, start, end, curr_mm_idx, lookahead
            )
            parent = self(
                (
                    b"UCM_PARTIAL_BLOCK_V1",
                    parent,
                    tuple(token_ids[start:end]),
                    extra_keys,
                )
            )
            block_hashes[end] = parent
        return block_hashes

    def make_request_block_hasher(
        self,
        block_size: int,
        initial_hash: bytes | None = None,
        num_hash_lookahead_tokens: int | None = None,
        cache_size: int = 0,
    ) -> Callable[["Request"], list[bytes]]:
        """Bind a reusable request hasher to one block size and chain root.

        When ``cache_size > 0``, caches ``(parent_hash, block_tokens[, extra_keys])``
        transitions in a bounded LRU map so repeated multi-turn prompts and
        shared prefixes skip redundant pickling and MD5 hashing.
        """
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}.")
        if cache_size < 0:
            raise ValueError(f"cache_size must be non-negative, got {cache_size}.")

        root = self.seed if initial_hash is None else initial_hash
        hot_cache: dict[tuple[Any, ...], bytes] | None = {} if cache_size > 0 else None
        cold_cache: dict[tuple[Any, ...], bytes] = {}
        gen_cap = max(1, (cache_size + 1) // 2) if cache_size > 0 else 0

        def hash_request(
            request: "Request",
            prev_block_hashes: list[bytes] | None = None,
        ) -> list[bytes]:
            """Hash the full blocks of a request.

            With ``prev_block_hashes``, continue that chain and return only
            the hashes of the full blocks after it.
            """
            nonlocal hot_cache, cold_cache
            lookahead = (
                self.num_hash_lookahead_tokens
                if num_hash_lookahead_tokens is None
                else num_hash_lookahead_tokens
            )
            _validate_request_hash_semantics(request, lookahead)
            token_ids = request.all_token_ids
            has_extra = bool(
                getattr(request, "mm_features", None)
                or getattr(request, "lora_request", None) is not None
                or getattr(request, "cache_salt", None)
                or getattr(request, "prompt_embeds", None) is not None
            )
            # A block's hash needs the tokens its drafter KV reads ahead, so the
            # last `lookahead` tokens cannot complete one.
            num_tokens = len(token_ids) - lookahead
            parent = root
            first_start = 0
            if prev_block_hashes:
                parent = prev_block_hashes[-1]
                first_start = len(prev_block_hashes) * block_size
            curr_mm_idx = 0
            block_hashes: list[bytes] = []

            for start in range(first_start, len(token_ids), block_size):
                end = start + block_size
                if end > num_tokens:
                    break

                if has_extra or lookahead:
                    extra_keys, curr_mm_idx = _generate_extra_keys_with_lookahead(
                        request,
                        start,
                        end,
                        curr_mm_idx,
                        lookahead,
                    )
                else:
                    extra_keys = None
                block_tokens = tuple(token_ids[start:end])
                if hot_cache is not None:
                    cache_key: tuple[Any, ...] | None = (
                        (parent, block_tokens)
                        if extra_keys is None
                        else (parent, block_tokens, extra_keys)
                    )
                    try:
                        cached = hot_cache.get(cache_key)
                        if cached is not None:
                            parent = cached
                            block_hashes.append(parent)
                            continue
                        cached = cold_cache.get(cache_key)
                    except TypeError:
                        cached = None
                        cache_key = None
                    if cached is None:
                        cached = self((parent, block_tokens, extra_keys))
                    if cache_key is not None:
                        if len(hot_cache) >= gen_cap:
                            cold_cache = hot_cache
                            hot_cache = {}
                        hot_cache[cache_key] = cached
                    parent = cached
                else:
                    parent = self((parent, block_tokens, extra_keys))
                block_hashes.append(parent)

            return block_hashes

        return hash_request


def build_prompt_hash_transfer_params(
    request: Any,
    block_hashes: Sequence[bytes],
    block_size: int,
    request_hasher: RequestHasher | None,
) -> dict[str, object] | None:
    """Export the last prompt block hash for PD remote decode handoff."""
    kv_params = getattr(request, "kv_transfer_params", None)
    if not isinstance(kv_params, dict) or not kv_params.get("do_remote_decode"):
        return None
    if block_size <= 0 or request_hasher is None:
        return None
    seed = getattr(request_hasher, "seed", None)
    if not isinstance(seed, (bytes, bytearray)) or not seed:
        return None
    if getattr(request_hasher, "num_hash_lookahead_tokens", 0) != 0:
        return None
    prompt_tokens = getattr(request, "num_prompt_tokens", None)
    if prompt_tokens is None:
        prompt_tokens = getattr(request, "num_tokens", 0)
    prompt_full_blocks = prompt_tokens // block_size
    if prompt_full_blocks == 0:
        return {
            "ucm_prompt_num_blocks": 0,
            "ucm_hash_block_size": block_size,
            "ucm_hash_seed": bytes(seed).hex(),
        }
    if prompt_full_blocks < 0 or len(block_hashes) < prompt_full_blocks:
        return None
    last_hash = block_hashes[prompt_full_blocks - 1]
    if not isinstance(last_hash, (bytes, bytearray)) or not last_hash:
        return None
    return {
        "ucm_prompt_last_hash": bytes(last_hash).hex(),
        "ucm_prompt_num_blocks": prompt_full_blocks,
        "ucm_hash_block_size": block_size,
        "ucm_hash_seed": bytes(seed).hex(),
    }


def resolve_peer_prompt_dump_blocks(
    request: Any,
    block_size: int,
    prompt_full_blocks: int,
) -> int:
    """Return how many prompt blocks P already dumped for a PD kv_consumer request.

    Stateful/compressed models (e.g. DeepSeek-V4.1 under MooncakeConnectorV2)
    truncate the last prompt token on P so D computes it. When the original
    prompt length is an exact multiple of ``block_size``, P dumps
    ``prompt_full_blocks - 1`` blocks and D must start dumping from that block
    instead of skipping it.
    """
    if block_size <= 0 or prompt_full_blocks <= 0:
        return max(0, prompt_full_blocks)
    kv_params = getattr(request, "kv_transfer_params", None)
    if not isinstance(kv_params, dict):
        return prompt_full_blocks
    if kv_params.get("ucm_hash_block_size") != block_size:
        return prompt_full_blocks
    peer_num_blocks = kv_params.get("ucm_prompt_num_blocks")
    if isinstance(peer_num_blocks, bool) or not isinstance(peer_num_blocks, int):
        return prompt_full_blocks
    if peer_num_blocks in (prompt_full_blocks, prompt_full_blocks - 1):
        return peer_num_blocks
    return prompt_full_blocks


def restore_prompt_hashes_from_transfer_params(
    request: Any,
    block_size: int,
    request_hasher: RequestHasher | None,
) -> list[bytes] | None:
    """Reconstruct a prompt-prefix hash list from P-side kv_transfer_params.

    Only the tail hash is needed to continue the decode block hash chain on D;
    earlier prompt slots are never dumped on D and stay empty placeholders.
    When P truncated the final prompt token (e.g. Mooncake stateful/compressed
    transfer on a block-aligned prompt), ``ucm_prompt_num_blocks`` is
    ``prompt_full_blocks - 1`` and the caller extends the missing final prompt
    block hash incrementally from the handed-off tail hash.
    """
    if block_size <= 0:
        return None
    prompt_tokens = getattr(request, "num_prompt_tokens", None)
    if prompt_tokens is None:
        prompt_tokens = getattr(request, "num_tokens", 0)
    prompt_full_blocks = prompt_tokens // block_size
    if prompt_full_blocks <= 0:
        return None

    fallback_reason: str | None = None
    last_hash: bytes | None = None
    handed_off_blocks = prompt_full_blocks
    seed = getattr(request_hasher, "seed", None) if request_hasher is not None else None
    lookahead = getattr(request_hasher, "num_hash_lookahead_tokens", 0)
    kv_params = getattr(request, "kv_transfer_params", None)
    if request_hasher is None or not isinstance(seed, (bytes, bytearray)) or not seed:
        fallback_reason = "local request_hasher or hash seed is unavailable"
    elif lookahead != 0:
        fallback_reason = f"num_hash_lookahead_tokens={lookahead} is non-zero"
    elif not isinstance(kv_params, dict):
        fallback_reason = (
            "kv_transfer_params missing ucm_prompt_last_hash "
            "(proxy may not forward custom fields or prefill skipped handoff)"
        )
    elif (
        kv_params.get("ucm_prompt_num_blocks") == 0
        and prompt_full_blocks == 1
        and kv_params.get("ucm_hash_block_size") == block_size
        and kv_params.get("ucm_hash_seed") == bytes(seed).hex()
        and "ucm_prompt_last_hash" not in kv_params
    ):
        # P truncated a single-block prompt to < block_size, so it had no full
        # block hash to export; fall back to hashing that 1 block without warning.
        return None
    elif "ucm_prompt_last_hash" not in kv_params:
        fallback_reason = (
            "kv_transfer_params missing ucm_prompt_last_hash "
            "(proxy may not forward custom fields or prefill skipped handoff)"
        )
    elif kv_params.get("ucm_hash_block_size") != block_size:
        peer_block_size = kv_params.get("ucm_hash_block_size")
        fallback_reason = (
            f"ucm_hash_block_size mismatch "
            f"(peer={peer_block_size!r}, local={block_size})"
        )
    else:
        local_seed_hex = bytes(seed).hex()
        peer_seed_hex = kv_params.get("ucm_hash_seed")
        peer_num_blocks = kv_params.get("ucm_prompt_num_blocks")
        raw_hex = kv_params.get("ucm_prompt_last_hash")
        valid_peer_blocks = (
            not isinstance(peer_num_blocks, bool)
            and isinstance(peer_num_blocks, int)
            and peer_num_blocks > 0
            and peer_num_blocks in (prompt_full_blocks, prompt_full_blocks - 1)
        )
        if peer_seed_hex != local_seed_hex:
            fallback_reason = (
                f"ucm_hash_seed mismatch "
                f"(peer={peer_seed_hex!r}, local={local_seed_hex!r})"
            )
        elif not valid_peer_blocks:
            fallback_reason = (
                f"ucm_prompt_num_blocks mismatch "
                f"(peer={peer_num_blocks!r}, local={prompt_full_blocks})"
            )
        elif not isinstance(raw_hex, str) or not raw_hex:
            fallback_reason = (
                "ucm_prompt_last_hash is missing or not a non-empty hex str"
            )
        else:
            try:
                decoded = bytes.fromhex(raw_hex)
            except ValueError:
                fallback_reason = "ucm_prompt_last_hash is not valid hex"
            else:
                if not decoded:
                    fallback_reason = "ucm_prompt_last_hash decoded to empty bytes"
                else:
                    last_hash = decoded
                    handed_off_blocks = peer_num_blocks

    if fallback_reason is not None or last_hash is None:
        warn_limit = getattr(logger, "warning_limit", logger.warning)
        warn_limit(
            "PD prompt hash handoff fell back to full re-hashing "
            "(request_id=%s, prompt_blocks=%d): %s",
            getattr(request, "request_id", None),
            prompt_full_blocks,
            fallback_reason,
        )
        return None
    return [b""] * (handed_off_blocks - 1) + [last_hash]


__all__ = [
    "RequestHashError",
    "RequestHasher",
    "build_prompt_hash_transfer_params",
    "resolve_peer_prompt_dump_blocks",
    "restore_prompt_hashes_from_transfer_params",
]
