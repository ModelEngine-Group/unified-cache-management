# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

import ast
import hashlib
import inspect
import pickle
import textwrap
from collections.abc import Callable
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


class RequestHashError(RuntimeError):
    """Raised when UCM cannot safely hash all KV-affecting request semantics."""


def _request_has_extra_hash_semantics(request: "Request") -> bool:
    return bool(
        getattr(request, "mm_features", None)
        or getattr(request, "lora_request", None) is not None
        or getattr(request, "cache_salt", None)
        or getattr(request, "prompt_embeds", None) is not None
    )


def _validate_request_hash_semantics(request: "Request") -> None:
    if generate_block_hash_extra_keys is None and _request_has_extra_hash_semantics(
        request
    ):
        raise RequestHashError(
            "The installed vLLM does not expose "
            "generate_block_hash_extra_keys(), but this request contains "
            "KV-affecting semantics beyond token IDs."
        )


def _generate_extra_keys(
    request: "Request",
    start_token_idx: int,
    end_token_idx: int,
    start_mm_idx: int,
) -> tuple[tuple[Any, ...] | None, int]:
    if generate_block_hash_extra_keys is None:
        return None, start_mm_idx

    try:
        return generate_block_hash_extra_keys(
            request,
            start_token_idx,
            end_token_idx,
            start_mm_idx,
        )
    except Exception as exc:
        raise RequestHashError(
            "Failed to generate vLLM block hash extra keys for UCM: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _generate_extra_keys_with_lookahead(
    request: "Request",
    start_token_idx: int,
    end_token_idx: int,
    start_mm_idx: int,
    num_hash_lookahead_tokens: int,
) -> tuple[tuple[Any, ...] | None, int]:
    """Extra keys for one block, covering the drafter's lookahead tokens.

    A block's hash only proves the drafter's KV at its last position once the
    tokens that position reads ahead are part of it, which is what lets vLLM
    reuse the trailing block instead of dropping it. Falls back to the plain
    block keys when lookahead hashing is off or the installed vLLM lacks it.
    """
    if (
        not num_hash_lookahead_tokens
        or generate_lookahead_block_hash_extra_keys is None
    ):
        return _generate_extra_keys(
            request, start_token_idx, end_token_idx, start_mm_idx
        )
    hash_end_token_idx = end_token_idx + num_hash_lookahead_tokens
    extra_keys, mm_idx = generate_lookahead_block_hash_extra_keys(
        request, start_token_idx, end_token_idx, hash_end_token_idx, start_mm_idx
    )
    return (
        (extra_keys, *request.all_token_ids[end_token_idx:hash_end_token_idx]),
        mm_idx,
    )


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
        self.seed = self("UCM_HASH_SEED")

    def __call__(self, input_data) -> bytes:
        if isinstance(input_data, bytes):
            input_bytes = input_data
        else:
            input_bytes = pickle.dumps(input_data, protocol=pickle.HIGHEST_PROTOCOL)

        h = hashlib.md5(self.meta_bytes + input_bytes)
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
        _validate_request_hash_semantics(request)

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
            _validate_request_hash_semantics(request)
            token_ids = request.all_token_ids
            has_extra = bool(
                getattr(request, "mm_features", None)
                or getattr(request, "lora_request", None) is not None
                or getattr(request, "cache_salt", None)
                or getattr(request, "prompt_embeds", None) is not None
            )
            lookahead = self.num_hash_lookahead_tokens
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


__all__ = ["RequestHashError", "RequestHasher"]
