# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Preserve checkpoint alignment during Ascend 0.30.0 chunked prefill."""

import inspect
from functools import wraps

from ucm.integration.vllm.patch.utils import patch_or_inject, when_imported
from ucm.logger import init_logger

try:
    from vllm.v1.kv_cache_interface import (
        get_mamba_prefill_checkpoint_position,
    )
except ImportError:  # lane without fine-grained mamba hits
    get_mamba_prefill_checkpoint_position = None

# 0.30/0.32 take only the three positional arguments.
_ACCEPTS_LOOKAHEAD = (
    get_mamba_prefill_checkpoint_position is not None
    and "num_hash_lookahead_tokens"
    in inspect.signature(get_mamba_prefill_checkpoint_position).parameters
)

logger = init_logger(__name__)


def _mamba_managers(scheduler):
    """The Mamba managers; only they carry the checkpoint drop bit."""
    coordinator = getattr(
        getattr(scheduler, "kv_cache_manager", None), "coordinator", None
    )
    managers = getattr(coordinator, "single_type_managers", ()) or ()
    return tuple(
        manager
        for manager in managers
        if hasattr(manager, "drop_eagle_checkpoint_block")
    )


def _mamba_managers_drop_eagle_checkpoint(scheduler) -> bool:
    """Match MambaManager's bit so the tail state is registered under its key."""
    return any(
        manager.drop_eagle_checkpoint_block for manager in _mamba_managers(scheduler)
    )


# 0.30 keys the prompt tail from each Mamba manager's own ``use_eagle`` bit;
# 0.32 reads the shared ``drop_eagle_checkpoint_block``. ``None`` detects once.
_LEGACY_TAIL_RULE = None


def _legacy_tail_rule() -> bool:
    """Whether MambaManager keys the prompt tail from its own ``use_eagle``."""
    global _LEGACY_TAIL_RULE
    if _LEGACY_TAIL_RULE is None:
        try:
            import vllm

            major, minor = (int(part) for part in vllm.__version__.split(".")[:2])
            _LEGACY_TAIL_RULE = (major, minor) < (0, 32)
        except Exception:
            _LEGACY_TAIL_RULE = False
    return _LEGACY_TAIL_RULE


def _legacy_tail_registration_boundary(scheduler, request, last_cache_position):
    """Boundary 0.30's MambaManager registers for this prompt, or ``None``.

    0.30 keys the tail from ``(P // U) * U`` and each manager's own
    ``use_eagle`` bit, so a stop anywhere else materializes nothing. Return it
    only when every Mamba manager agrees on it and UCM can key it.
    """
    unit = scheduler.hash_block_size
    eagle_bits = {
        bool(getattr(manager, "use_eagle", False))
        for manager in _mamba_managers(scheduler)
    }
    if len(eagle_bits) != 1:
        return None
    boundary = (request.num_prompt_tokens // unit) * unit
    if eagle_bits.pop():
        boundary = max(boundary - unit, 0)
    if not last_cache_position < boundary < request.num_prompt_tokens:
        return None
    lookahead = max(1, getattr(scheduler, "num_hash_lookahead_tokens", 0))
    keyable = (max(request.num_tokens - lookahead, 0) // unit) * unit
    return boundary if boundary <= keyable else None


def _whole_block_checkpoint_position(scheduler, num_tokens, block_size) -> int:
    """Last whole-block checkpoint boundary, without the EAGLE backoff."""
    if get_mamba_prefill_checkpoint_position is None:
        return num_tokens - num_tokens % block_size
    lookahead = (
        {
            "num_hash_lookahead_tokens": getattr(
                scheduler, "num_hash_lookahead_tokens", 0
            )
        }
        if _ACCEPTS_LOOKAHEAD
        else {}
    )
    return get_mamba_prefill_checkpoint_position(
        num_tokens, block_size, False, **lookahead
    )


def _mamba_tail_stop(scheduler, request, last_cache_position):
    """Hash-granularity stop the engine will register a tail state at."""
    if _legacy_tail_rule():
        return _legacy_tail_registration_boundary(
            scheduler, request, last_cache_position
        )
    if get_mamba_prefill_checkpoint_position is None:
        return None
    lookahead = (
        {
            "num_hash_lookahead_tokens": getattr(
                scheduler, "num_hash_lookahead_tokens", 0
            )
        }
        if _ACCEPTS_LOOKAHEAD
        else {}
    )
    tail_boundary = get_mamba_prefill_checkpoint_position(
        request.num_prompt_tokens,
        scheduler.hash_block_size,
        _mamba_managers_drop_eagle_checkpoint(scheduler),
        **lookahead,
    )
    if last_cache_position < tail_boundary < request.num_prompt_tokens:
        return tail_boundary
    return None


def _clip_to_partial_stops(
    scheduler, request, start, num_new_tokens, last_cache_position, block_size
):
    """Stop a kpool chunk at the next block boundary or the hash tail boundary."""
    end = start + num_new_tokens
    if start % block_size:
        next_block_boundary = (start // block_size + 1) * block_size
        if start < next_block_boundary < end:
            end = next_block_boundary
    tail_boundary = _mamba_tail_stop(scheduler, request, last_cache_position)
    if tail_boundary is not None and start < tail_boundary < end:
        end = tail_boundary
    return max(end - start, 0)


@when_imported("vllm_ascend.patch.platform.patch_mamba_block_aligned_split")
def patch_mamba_block_aligned_split(mod):
    # Patch after Ascend registers its wrapper on Scheduler, otherwise Ascend
    # would overwrite UCM's replacement during its own module import.
    original = mod._mamba_block_aligned_split
    if getattr(original, "_ucm_prefill_alignment_patched", False):
        return

    @wraps(original)
    def mamba_block_aligned_split(
        self,
        request,
        num_new_tokens,
        num_new_local_computed_tokens=0,
        num_external_computed_tokens=0,
    ):
        kv_transfer_config = self.vllm_config.kv_transfer_config
        # A computed prefix may just be an earlier chunk of a cold prefill.
        # Keep aligning while more than one real token remains, including replay
        # of a preempted request's output. Only preserve the consumer verifier
        # window once at most the final real token is left (or during decode).
        num_computed_tokens = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        remaining_tokens = (
            max(request.num_prompt_tokens, request.num_tokens) - num_computed_tokens
        )
        if (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_consumer
            and num_computed_tokens > 0
            and remaining_tokens <= 1
        ):
            request._ucm_eagle_backoff_suppressed = False
            return num_new_tokens

        # Pure PD prefill producer or standalone instance: suppress the EAGLE
        # one-block backoff (see the docstring). The sparse index-kpool
        # early-return path below must observe it too (it previously ran under
        # a temporary bit clear from the outer producer wrapper).
        if mod._get_sparse_index_kpool(self.vllm_config.model_config) is not None:
            num_computed_tokens = (
                request.num_computed_tokens
                + num_new_local_computed_tokens
                + num_external_computed_tokens
            )
            if num_computed_tokens < max(
                request.num_prompt_tokens,
                request.num_tokens - 1,
            ):
                block_size = self.block_size
                if getattr(self, "mamba_partial_cache_hit", False):
                    # Stop at F, not one block earlier: a partial hit has to
                    # reach the block that holds C.
                    last_cache_position = _whole_block_checkpoint_position(
                        self, request.num_tokens, block_size
                    )
                else:
                    last_cache_position = (
                        request.num_tokens - request.num_tokens % block_size
                    )
                    if self.use_eagle and not mod._skips_eagle_block_drop(
                        kv_transfer_config
                    ):
                        last_cache_position = max(last_cache_position - block_size, 0)
                scheduled_end = num_computed_tokens + num_new_tokens
                if scheduled_end < last_cache_position:
                    chunked_tokens = num_new_tokens // block_size * block_size
                    if chunked_tokens > 0:
                        num_new_tokens = chunked_tokens
                elif num_computed_tokens < last_cache_position < scheduled_end:
                    num_new_tokens = last_cache_position - num_computed_tokens
                # Fine-grained hits need a state page at the prompt's last
                # hash boundary, and a mid-block start must re-align.
                if getattr(self, "mamba_partial_cache_hit", False):
                    num_new_tokens = _clip_to_partial_stops(
                        self,
                        request,
                        num_computed_tokens,
                        num_new_tokens,
                        last_cache_position,
                        block_size,
                    )
            request._ucm_eagle_backoff_suppressed = False
            return num_new_tokens

        # Also suppress the backoff when this step carries no external load.
        # kv_both runs cold prefills too, and there the backoff moves the last
        # cacheable Mamba checkpoint one block back: state@tail_start is never
        # materialized, every hybrid hit is pinned one page short, and the block
        # a partial prefix hit probes lands one page before the producer's tail.
        # Only while fine-grained hits are on: otherwise the split keeps the
        # engine's own backoff. Residual exposure: the trailing block's draft KV
        # is reused without a lookahead-hash proof, which 0.30/0.32 cannot
        # provide - the same exposure Ascend already accepts for a
        # producer/standalone instance.
        _suppress_eagle_backoff = mod._skips_eagle_block_drop(
            kv_transfer_config
        ) or (
            num_external_computed_tokens == 0
            and getattr(self, "mamba_partial_cache_hit", False)
        )
        # MambaManager keys the tail with its own drop bit; align it per request.
        request._ucm_eagle_backoff_suppressed = _suppress_eagle_backoff
        if not _suppress_eagle_backoff:
            return mod._original_mamba_block_aligned_split(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        # vLLM 0.28.x and newer revisions use different names.  Some
        # transitional scheduler implementations expose both and different
        # wrapper layers consult different attributes, so clear every
        # attribute that exists and restore all of them after the call.
        drop_attrs = tuple(
            name
            for name in ("use_eagle", "use_eagle_block_drop")
            if hasattr(self, name)
        )
        original_drop_values = {name: getattr(self, name) for name in drop_attrs}
        for name in drop_attrs:
            setattr(self, name, False)
        try:
            return mod._original_mamba_block_aligned_split(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )
        finally:
            for name, value in original_drop_values.items():
                setattr(self, name, value)

    mamba_block_aligned_split._ucm_prefill_alignment_patched = True
    patch_or_inject(mod, "_mamba_block_aligned_split", mamba_block_aligned_split)
    patch_or_inject(
        mod.Scheduler, "_mamba_block_aligned_split", mamba_block_aligned_split
    )
