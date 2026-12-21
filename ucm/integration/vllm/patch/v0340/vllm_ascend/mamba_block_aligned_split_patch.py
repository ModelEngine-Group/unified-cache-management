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

"""Preserve checkpoint alignment during Ascend 0.34.0 chunked prefill."""

from functools import wraps

from ucm.integration.vllm.patch.utils import patch_or_inject, when_imported
from ucm.logger import init_logger

try:
    from vllm.v1.kv_cache_interface import (
        get_mamba_prefill_checkpoint_position,
    )
except ImportError:  # lane without fine-grained mamba hits
    get_mamba_prefill_checkpoint_position = None

logger = init_logger(__name__)


def _mamba_managers_drop_eagle_checkpoint(scheduler) -> bool:
    """Match MambaManager's bit so the tail state is registered under its key."""
    coordinator = getattr(
        getattr(scheduler, "kv_cache_manager", None), "coordinator", None
    )
    managers = getattr(coordinator, "single_type_managers", ()) or ()
    return any(
        getattr(manager, "drop_eagle_checkpoint_block", False) for manager in managers
    )


def _whole_block_checkpoint_position(scheduler, num_tokens, block_size) -> int:
    """Last whole-block checkpoint boundary, without the EAGLE backoff."""
    if get_mamba_prefill_checkpoint_position is None:
        return num_tokens - num_tokens % block_size
    return get_mamba_prefill_checkpoint_position(
        num_tokens,
        block_size,
        False,
        num_hash_lookahead_tokens=getattr(scheduler, "num_hash_lookahead_tokens", 0),
    )


def _clip_to_partial_stops(
    scheduler, request, start, num_new_tokens, last_cache_position, block_size
):
    """Stop a kpool chunk at the next block boundary or the hash tail boundary."""
    if get_mamba_prefill_checkpoint_position is None:
        return num_new_tokens
    end = start + num_new_tokens
    if start % block_size:
        next_block_boundary = (start // block_size + 1) * block_size
        if start < next_block_boundary < end:
            end = next_block_boundary
    tail_boundary = get_mamba_prefill_checkpoint_position(
        request.num_prompt_tokens,
        scheduler.hash_block_size,
        _mamba_managers_drop_eagle_checkpoint(scheduler),
        num_hash_lookahead_tokens=getattr(scheduler, "num_hash_lookahead_tokens", 0),
    )
    if last_cache_position < tail_boundary < request.num_prompt_tokens:
        if start < tail_boundary < end:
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
        # Non-kpool models keep Ascend's own split: consumer window, producer
        # backoff suppression and the upstream hash tail boundary.
        if mod._get_sparse_index_kpool(self.vllm_config.model_config) is None:
            return original(
                self,
                request,
                num_new_tokens,
                num_new_local_computed_tokens,
                num_external_computed_tokens,
            )

        # Ascend's kpool branch, plus the hash-granularity tail stop it lacks.
        kv_transfer_config = self.vllm_config.kv_transfer_config
        num_computed_tokens = (
            request.num_computed_tokens
            + num_new_local_computed_tokens
            + num_external_computed_tokens
        )
        remaining_tokens = max(request.num_tokens - num_computed_tokens, 0)
        if (
            kv_transfer_config is not None
            and kv_transfer_config.is_kv_consumer
            and num_computed_tokens > 0
            and num_new_tokens > remaining_tokens
        ):
            return num_new_tokens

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
                # Stop at the last whole-block boundary the read path can
                # actually use: one whose hash needs no lookahead tokens that do
                # not exist yet, and never at the prompt's last token (always
                # recomputed for logits). That is the same boundary the partial
                # branch stops at; stopping one block later would materialize a
                # state page no read can use and leave the one below it missing.
                last_cache_position = _whole_block_checkpoint_position(
                    self, request.num_tokens, block_size
                )
                # Back the split off only when the read path really drops the
                # trailing block. Lookahead hashes prove the boundary token, so
                # the scheduler clears ``use_eagle_block_drop`` and the
                # coordinator keeps that block (see kv_cache_coordinator_patch);
                # ``use_eagle`` alone still means "a drafter needs hidden states"
                # and would end the prefill one block short of what the read path
                # looks at. The mamba state groups then report no hit and the
                # hybrid hit collapses to 0.
                drop_active = getattr(self, "use_eagle_block_drop", self.use_eagle)
                if drop_active and not mod._skips_eagle_block_drop(kv_transfer_config):
                    last_cache_position = max(last_cache_position - block_size, 0)
            scheduled_end = num_computed_tokens + num_new_tokens
            if scheduled_end < last_cache_position:
                chunked_tokens = num_new_tokens // block_size * block_size
                if chunked_tokens > 0:
                    num_new_tokens = chunked_tokens
            elif num_computed_tokens < last_cache_position < scheduled_end:
                num_new_tokens = last_cache_position - num_computed_tokens

            # AscendStore replays whole verified prompt pages.
            if getattr(
                kv_transfer_config, "kv_role", None
            ) == "kv_both" and mod._using_kv_store(self.vllm_config):
                replay_boundary = (
                    max(request.num_prompt_tokens - 1, 0) // block_size * block_size
                )
                if (
                    num_computed_tokens
                    < replay_boundary
                    < num_computed_tokens + num_new_tokens
                ):
                    num_new_tokens = replay_boundary - num_computed_tokens

            if getattr(self, "mamba_partial_cache_hit", False):
                num_new_tokens = _clip_to_partial_stops(
                    self,
                    request,
                    num_computed_tokens,
                    num_new_tokens,
                    last_cache_position,
                    block_size,
                )
        return num_new_tokens

    mamba_block_aligned_split._ucm_prefill_alignment_patched = True
    patch_or_inject(mod, "_mamba_block_aligned_split", mamba_block_aligned_split)
    patch_or_inject(
        mod.Scheduler, "_mamba_block_aligned_split", mamba_block_aligned_split
    )
