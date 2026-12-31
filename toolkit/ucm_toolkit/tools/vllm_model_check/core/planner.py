# SPDX-License-Identifier: MIT
"""Synthetic workload planning and engine-neutral prefill assertions."""

from __future__ import annotations


def resolve_schedule_plan(
    *,
    requested_tokens: int,
    requested_batch: int,
    hit_alignment: int,
    prefix_percent: int,
    max_model_len: int,
    num_hash_lookahead_tokens: int = 0,
    drop_eagle_block: bool = False,
) -> tuple[int, int, int, int]:
    """Resolve effective tokens, batch, shared tokens and expected hit."""
    max_prompt_tokens = max_model_len - 16
    if max_prompt_tokens <= hit_alignment:
        raise ValueError(
            f"max_model_len={max_model_len} is too small for "
            f"hit_alignment={hit_alignment}"
        )
    effective_tokens = min(requested_tokens, max_prompt_tokens)
    effective_batch = min(requested_batch, max_model_len)
    shared_tokens = max(hit_alignment, effective_tokens * prefix_percent // 100)
    if shared_tokens >= effective_tokens:
        raise ValueError(
            f"prefix_percent={prefix_percent} leaves no suffix for the hot "
            f"request at {effective_tokens} tokens"
        )
    proof_limit = (
        shared_tokens
        if drop_eagle_block
        else shared_tokens - max(1, num_hash_lookahead_tokens)
    )
    expected_hit = max(proof_limit // hit_alignment * hit_alignment, 0)
    if drop_eagle_block:
        expected_hit = max(expected_hit - hit_alignment, 0)
    if expected_hit <= 0:
        raise ValueError(
            f"Prompt tokens={effective_tokens} too short for "
            f"hit_alignment={hit_alignment}; increase --tokens"
        )
    return effective_tokens, effective_batch, shared_tokens, expected_hit


def verify_prefill_steps(
    step_ends: list[int] | tuple[int, ...],
    *,
    total_tokens: int,
    batch_tokens: int,
    expected_hit: int,
    has_mamba_layers: bool,
    has_state_checkpoint: bool,
) -> None:
    if (
        not step_ends
        or step_ends[-1] != total_tokens
        or any(
            not 0 < end - start <= batch_tokens
            for start, end in zip([0, *step_ends], step_ends)
        )
    ):
        raise AssertionError(
            f"Cold prefill did not advance to {total_tokens} tokens in steps of "
            f"at most {batch_tokens}: {step_ends}"
        )
    if total_tokens > batch_tokens and len(step_ends) < 2:
        raise AssertionError("Expected multi-step chunked prefill")
    if has_mamba_layers and not has_state_checkpoint:
        raise AssertionError(
            f"Cold prefill missed checkpoint {expected_hit}: the engine handed off "
            f"no reusable Mamba state at the expected hit boundary (step ends: "
            f"{step_ends}). It only registers one at the prompt-tail checkpoint, "
            f"so use --prefix-at-replay-boundary or a --prefix-percent that "
            f"lands on that boundary."
        )
