# SPDX-License-Identifier: MIT
"""Build vLLM 0.35 models on meta without materializing weights."""

from __future__ import annotations

import os
from unittest.mock import patch

from ...common.meta_model import make_model as _make_model


def make_model(vllm_config, *, allow_kpool_host_stub: bool = False):
    """Build the meta model, keeping 0.35's draft embedding check non-fatal.

    vLLM 0.35 shares the target input embedding with an MTP drafter and fails
    the build when the last pipeline stage has no embedding to share. The
    model check never runs a forward, so the drafter's own meta embedding is
    enough for KV geometry; tolerate the miss instead of failing the case.
    """
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    original = eagle_utils.maybe_share_target_embed

    def maybe_share_target_embed(draft_model, draft_inner, target_inner):
        try:
            return original(draft_model, draft_inner, target_inner)
        except RuntimeError as exc:
            if "needs the target input embedding" not in str(exc):
                raise
            print(
                f"[rank {os.environ.get('RANK', '?')}] Note: {exc}; keeping "
                "the drafter's own meta embedding",
                flush=True,
            )
            return None

    with patch.object(
        eagle_utils, "maybe_share_target_embed", maybe_share_target_embed
    ):
        return _make_model(vllm_config, allow_kpool_host_stub=allow_kpool_host_stub)
