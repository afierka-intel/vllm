# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flint's XPU Triton kernels (`vllm/models/flint/xpu/ops`) against fp32 torch
references at Flint's shapes, including the tensor-parallel shards of the
dense MLP and the attention heads: RMSNorm, fused add-RMSNorm, SiLU-and-mul,
and the fused q/k RMSNorm + NeoX RoPE + paged KV-cache write."""

import pytest
import torch

from tests.models.flint.xpu.utils import (
    DEVICE,
    EPS,
    HEAD_DIM,
    HIDDEN,
    NUM_HEADS,
    NUM_KV_HEADS,
    assert_bf16_ulp,
    assert_rope_close,
    ref_fused_add_rms_norm,
    ref_qk_norm_rope,
    ref_rms_norm,
    ref_silu_and_mul,
    requires_xpu,
    rope_cos_sin,
)
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.models.flint.xpu.ops.norm import (
    fused_add_rms_norm,
    rms_norm,
    silu_and_mul,
)
from vllm.models.flint.xpu.ops.qk_norm_rope import qk_norm_rope_cache

pytestmark = requires_xpu

TOKENS = [1, 7, 300]
# Dense MLP (6144) and shared expert (1024) widths per TP rank, TP 1/2/4/8.
SILU_WIDTHS = [6144, 3072, 1536, 768, 1024, 512, 256, 128]


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("hidden", [HIDDEN, HEAD_DIM])
def test_rms_norm(tokens, hidden):
    torch.manual_seed(0)
    # A row stride wider than the row, as for a slice of a fused output.
    x = torch.randn(tokens, hidden + 64, device=DEVICE).bfloat16()[:, :hidden]
    w = (1.0 + 0.1 * torch.randn(hidden, device=DEVICE)).bfloat16()
    assert_bf16_ulp(rms_norm(x, w, EPS), ref_rms_norm(x, w))


@pytest.mark.parametrize("tokens", TOKENS)
def test_fused_add_rms_norm(tokens):
    """In place: `residual` becomes `bf16(x + residual)` and `x` the norm of
    the unrounded sum."""
    torch.manual_seed(1)
    x = torch.randn(tokens, HIDDEN, device=DEVICE).bfloat16()
    residual = (4.0 * torch.randn(tokens, HIDDEN, device=DEVICE)).bfloat16()
    w = (1.0 + 0.1 * torch.randn(HIDDEN, device=DEVICE)).bfloat16()
    ref_out, ref_res = ref_fused_add_rms_norm(x, residual, w)
    out, res = fused_add_rms_norm(x, residual, w, EPS)
    assert out.data_ptr() == x.data_ptr() and res.data_ptr() == residual.data_ptr()
    torch.testing.assert_close(res, ref_res, atol=0, rtol=0)
    assert_bf16_ulp(out, ref_out)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("width", SILU_WIDTHS)
def test_silu_and_mul(tokens, width):
    """Every TP shard width, including those that are not a multiple of the
    1024-column block (1536, 768: the source kernel's assert)."""
    torch.manual_seed(2)
    x = (2.0 * torch.randn(tokens, 2 * width, device=DEVICE)).bfloat16()
    assert_bf16_ulp(silu_and_mul(x), ref_silu_and_mul(x))


def test_rope_table_layout(default_vllm_config):
    """The kernel reads `get_rope`'s fp32 table as `[cos | sin]` per position
    (NeoX, rotary_dim == head_dim)."""
    rope = get_rope(
        HEAD_DIM,
        max_position=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        dtype=torch.float32,
    )
    assert rope.is_neox_style and rope.rotary_dim == HEAD_DIM
    table = rope.cos_sin_cache
    assert table.dtype == torch.float32
    torch.testing.assert_close(table.cpu(), rope_cos_sin(4096), atol=1e-6, rtol=0)


def _kv_cache(num_blocks, num_kv_heads, block_size):
    """A FLASH_ATTN cache `[blocks, kv_heads, block_size, 2 * D]` (NaN-filled)
    and its `[blocks, block_size, kv_heads, D]` k / v views."""
    cache = torch.full(
        (num_blocks, num_kv_heads, block_size, 2 * HEAD_DIM),
        float("nan"),
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    k, v = cache.transpose(1, 2).split(HEAD_DIM, dim=-1)
    return cache, k, v


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("tp", [1, 4, 8])
@pytest.mark.parametrize("rope", [True, False])
@pytest.mark.parametrize("use_td", [None, False])
def test_qk_norm_rope_cache(tokens, tp, rope, use_td):
    """q: per-head norm (+ RoPE); k: the same, also written back into `qkv`;
    v unchanged. k / v land in the cache at their slots; slots of padding
    tokens (-1) and unused cache rows are untouched. Tuned launch, default
    path (descriptors on XPU) and forced pointer path."""
    torch.manual_seed(3)
    hq = NUM_HEADS // tp
    hkv = max(1, NUM_KV_HEADS // tp)
    block_size = 64
    width = (hq + 2 * hkv) * HEAD_DIM
    qkv = (3.0 * torch.randn(tokens, width + 128, device=DEVICE)).bfloat16()
    qkv = qkv[:, :width]
    qkv_in = qkv.clone()
    positions = torch.randint(0, 4000, (tokens,), device=DEVICE)
    q_w = (1.0 + 0.1 * torch.randn(HEAD_DIM, device=DEVICE)).bfloat16()
    k_w = (1.0 + 0.1 * torch.randn(HEAD_DIM, device=DEVICE)).bfloat16()
    cos_sin = rope_cos_sin(4096).to(DEVICE) if rope else None
    num_blocks = (tokens + block_size - 1) // block_size + 2
    slots = torch.randperm(num_blocks * block_size, device=DEVICE)[:tokens]
    slots[-1] = -1
    cache, k_cache, v_cache = _kv_cache(num_blocks, hkv, block_size)

    q = qk_norm_rope_cache(
        qkv, positions, q_w, k_w, EPS, cos_sin, k_cache, v_cache, slots,
        hq, hkv, HEAD_DIM, use_td=use_td,
    )  # fmt: skip

    q_in, k_in, v_in = qkv_in.view(tokens, -1, HEAD_DIM).split([hq, hkv, hkv], 1)
    ref_q = ref_qk_norm_rope(q_in, q_w, positions, cos_sin)
    ref_k = ref_qk_norm_rope(k_in, k_w, positions, cos_sin)
    k_out = qkv.view(tokens, -1, HEAD_DIM)[:, hq : hq + hkv]
    pairs = (
        (q.view(tokens, hq, HEAD_DIM), ref_q, q_in, q_w),
        (k_out, ref_k, k_in, k_w),
    )
    for actual, expected, x_in, w in pairs:
        if rope:
            assert_rope_close(actual, expected, x_in, w)
        else:
            assert_bf16_ulp(actual, expected)
    torch.testing.assert_close(
        qkv.view(tokens, -1, HEAD_DIM)[:, hq + hkv :], v_in, atol=0, rtol=0
    )
    torch.testing.assert_close(
        qkv.view(tokens, -1, HEAD_DIM)[:, :hq], q_in, atol=0, rtol=0
    )

    real = slots >= 0
    s = slots[real]
    blocks, offs = s // block_size, s % block_size
    torch.testing.assert_close(k_cache[blocks, offs], k_out[real], atol=0, rtol=0)
    torch.testing.assert_close(v_cache[blocks, offs], v_in[real], atol=0, rtol=0)
    written = torch.zeros(num_blocks * block_size, dtype=torch.bool, device=DEVICE)
    written[s] = True
    untouched = cache.transpose(1, 2).reshape(num_blocks * block_size, -1)[~written]
    assert untouched.isnan().all()


def test_qk_norm_rope_without_cache():
    """Memory profiling runs the kernel before the cache exists: no write."""
    torch.manual_seed(4)
    qkv = torch.randn(5, (NUM_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM, device=DEVICE)
    qkv = qkv.bfloat16()
    w = torch.ones(HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    positions = torch.arange(5, device=DEVICE)
    q = qk_norm_rope_cache(
        qkv, positions, w, w, EPS, None, None, None, None,
        NUM_HEADS, NUM_KV_HEADS, HEAD_DIM,
    )  # fmt: skip
    q_in = qkv.view(5, -1, HEAD_DIM)[:, :NUM_HEADS]
    assert_bf16_ulp(q.view(5, NUM_HEADS, HEAD_DIM), ref_rms_norm(q_in, w))


# Tensor-descriptor path (`USE_TD`) vs pointer path. At one tile both compute
# the same values in the same order, so the outputs are bit-identical; the
# tuned launches (either path, any tile) match the references above.


def _norm_inputs(tokens, residual):
    torch.manual_seed(5)
    x = torch.randn(tokens, HIDDEN + 64, device=DEVICE).bfloat16()[:, :HIDDEN]
    if residual:
        x = x.contiguous()
    res = (4.0 * torch.randn(tokens, HIDDEN, device=DEVICE)).bfloat16()
    w = (1.0 + 0.1 * torch.randn(HIDDEN, device=DEVICE)).bfloat16()
    return x, res if residual else None, w


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("residual", [False, True])
def test_rms_norm_td_matches_pointer(tokens, residual):
    from vllm.models.flint.xpu.ops.norm import _launch_norm

    outs = []
    for use_td in (False, True):
        x, res, w = _norm_inputs(tokens, residual)
        out = x if residual else torch.empty_like(x)
        _launch_norm(x, res, w, EPS, out, tuned=False, use_td=use_td)
        outs.append((out, res))
    torch.testing.assert_close(outs[1][0], outs[0][0], atol=0, rtol=0)
    if residual:
        torch.testing.assert_close(outs[1][1], outs[0][1], atol=0, rtol=0)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("use_td", [False, True])
def test_rms_norm_tuned(tokens, residual, use_td):
    """Either path through the autotuner (in place for the residual add)."""
    from vllm.models.flint.xpu.ops.norm import _launch_norm

    x, res, w = _norm_inputs(tokens, residual)
    if residual:
        ref_out, ref_res = ref_fused_add_rms_norm(x, res, w)
    else:
        ref_out = ref_rms_norm(x, w)
    out = x if residual else torch.empty_like(x)
    _launch_norm(x, res, w, EPS, out, tuned=True, use_td=use_td)
    assert_bf16_ulp(out, ref_out)
    if residual:
        torch.testing.assert_close(res, ref_res, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("width", [6144, 1536, 768, 128])
@pytest.mark.parametrize("tuned", [False, True])
def test_silu_and_mul_td_matches_pointer(tokens, width, tuned):
    """Fixed launch: bit-identical paths; tuned: each path vs the reference."""
    torch.manual_seed(6)
    x = (2.0 * torch.randn(tokens, 2 * width, device=DEVICE)).bfloat16()
    pointer = silu_and_mul(x, tuned=tuned, use_td=False)
    td = silu_and_mul(x, tuned=tuned, use_td=True)
    if tuned:
        assert_bf16_ulp(td, ref_silu_and_mul(x))
        assert_bf16_ulp(pointer, ref_silu_and_mul(x))
    else:
        torch.testing.assert_close(td, pointer, atol=0, rtol=0)


@pytest.mark.parametrize("tokens", TOKENS)
@pytest.mark.parametrize("rope", [True, False])
def test_qk_norm_rope_cache_td_matches_pointer(tokens, rope):
    """q, the in-place k in `qkv` and the cache: bit-identical paths at the
    fixed tile."""
    hq, hkv, block_size = NUM_HEADS, NUM_KV_HEADS, 64
    width = (hq + 2 * hkv) * HEAD_DIM
    num_blocks = (tokens + block_size - 1) // block_size + 2
    torch.manual_seed(7)
    qkv0 = (3.0 * torch.randn(tokens, width + 128, device=DEVICE)).bfloat16()
    positions = torch.randint(0, 4000, (tokens,), device=DEVICE)
    w = (1.0 + 0.1 * torch.randn(2, HEAD_DIM, device=DEVICE)).bfloat16()
    cos_sin = rope_cos_sin(4096).to(DEVICE) if rope else None
    slots = torch.randperm(num_blocks * block_size, device=DEVICE)[:tokens]
    results = []
    for use_td in (False, True):
        qkv = qkv0.clone()[:, :width]
        cache, k_cache, v_cache = _kv_cache(num_blocks, hkv, block_size)
        q = qk_norm_rope_cache(
            qkv, positions, w[0], w[1], EPS, cos_sin, k_cache, v_cache, slots,
            hq, hkv, HEAD_DIM, tuned=False, use_td=use_td,
        )  # fmt: skip
        results.append((q, qkv, cache))
    for a, b in zip(results[1], results[0]):
        torch.testing.assert_close(a, b, atol=0, rtol=0, equal_nan=True)
