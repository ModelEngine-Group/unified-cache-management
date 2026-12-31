"""Empty segments in the ReRoPE decode kernel."""

import pytest


@pytest.mark.stage(0)
@pytest.mark.platform("gpu")
@pytest.mark.parametrize("length", [32, 288])
def test_empty_and_masked_segments(length):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA and Triton")

    from ucm.sparse.rerope.triton_unified_attention_rerope import (
        unified_attention_rerope,
    )

    # The first row has no keys. In the second, the window masks the
    # earlier blocks. A zero in the running or cross-segment maximum
    # would underflow all valid weights (score -128). With 288 keys the
    # final segment itself starts with a masked block.
    blocks = length // 16
    q = torch.full((2, 1, 64), 4.0, dtype=torch.float16, device="cuda")
    k = q.new_full((blocks, 16, 1, 64), -4.0)
    v = torch.ones_like(k)
    out = torch.full_like(q, torch.nan)
    unified_attention_rerope(
        q=q,
        k=k,
        q2=q,
        k2=k,
        v=v,
        out=out,
        cu_seqlens_q=torch.arange(3, dtype=torch.int32, device="cuda"),
        max_seqlen_q=1,
        seqused_k=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
        max_seqlen_k=length,
        softmax_scale=0.125,
        causal=True,
        rerope_window=16,
        window_size=(15, 0),
        block_table=torch.arange(blocks, dtype=torch.int32, device="cuda").repeat(2, 1),
        softcap=0.0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
    )
    torch.testing.assert_close(out[0], torch.zeros_like(out[0]))
    torch.testing.assert_close(out[1], torch.ones_like(out[1]))
