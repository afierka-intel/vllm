# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU copy of `vllm/models/flint/ops/qk_norm_rope.py` (upstream `607c592b7a`,
file last changed in `9b9bd049a7`): fused per-head q/k RMSNorm + NeoX RoPE +
paged KV-cache write.

Numerics follow the source: RMSNorm computes
`bf16(x * rsqrt(mean(x^2) + eps) * w)` in fp32, RoPE computes
`x * cos - y * sin` in fp32 from the fp32 cos/sin cache and rounds to bf16,
and K/V are stored unchanged in the bf16 cache.

Adapted for XPU:

- The PDL hook (`tl.extra.cuda.gdc_launch_dependents`, used by the source
  only ahead of its CUDA decode-attention kernel) is dropped.
- The cache layout is the one the XPU FLASH_ATTN backend allocates and writes
  in `FlashAttentionImpl.do_kv_cache_update`: `[num_blocks, block_size, Hkv,
  D]` views of the `(B, H, N, 2D)` cache.
- A tensor-descriptor path (`USE_TD`) loads the head tiles from `qkv` and
  stores q and the normalized k through descriptors; the cache scatter and
  the cos/sin gather stay pointer accesses (rows indexed per token). The token
  tile and warps are autotuned (`platform.py`); the fixed launch (16 tokens, 4
  warps, the source's configuration) is the first config.
"""

import functools

import torch

from vllm.triton_utils import tl, triton

from .platform import token_bucket, use_kernel_autotune, use_kernel_td

_BLOCK_T = 16


# No integer specialization: one compiled variant per (RoPE, path, tile).
@triton.jit(do_not_specialize=["num_tokens", "num_slots", "t_bucket"])
def _qk_norm_rope_cache_kernel(
    qkv_ptr,
    qkv_stride,
    q_out_ptr,
    positions_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_sin_ptr,
    cos_sin_stride,
    slot_mapping_ptr,
    num_tokens,
    num_slots,
    k_cache_ptr,
    v_cache_ptr,
    stride_block,
    stride_slot,
    stride_head,
    block_size,
    eps,
    t_bucket,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    APPLY_ROPE: tl.constexpr,
    USE_TD: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """Tokens `[pid0 * BLOCK_T, pid0 * BLOCK_T + BLOCK_T)` of head `pid1`
    (q heads, then k, then v). `t_bucket` only keys the autotuning."""
    head = tl.program_id(1)
    half: tl.constexpr = HEAD_DIM // 2
    WIDTH: tl.constexpr = (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM
    t0 = tl.program_id(0) * BLOCK_T
    tokens = t0 + tl.arange(0, BLOCK_T)
    offs = tl.arange(0, half)[None, :]
    t_mask = (tokens < num_tokens)[:, None]
    tok64 = tokens.to(tl.int64)[:, None]
    row = qkv_ptr + tok64 * qkv_stride + head * HEAD_DIM
    col = head * HEAD_DIM
    if USE_TD:
        qkv_desc = tl.make_tensor_descriptor(
            qkv_ptr,
            shape=[num_tokens, WIDTH],
            strides=[qkv_stride, 1],
            block_shape=[BLOCK_T, half],
        )
        x1 = qkv_desc.load([t0, col]).to(tl.float32)
        x2 = qkv_desc.load([t0, col + half]).to(tl.float32)
    else:
        x1 = tl.load(row + offs, mask=t_mask, other=0.0).to(tl.float32)
        x2 = tl.load(row + half + offs, mask=t_mask, other=0.0).to(tl.float32)

    is_q = head < NUM_Q_HEADS
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    w_ptr = tl.where(is_q, q_weight_ptr, k_weight_ptr)
    w1 = tl.load(w_ptr + offs).to(tl.float32)
    w2 = tl.load(w_ptr + half + offs).to(tl.float32)
    var = (tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)) / HEAD_DIM
    rs = tl.math.rsqrt(var + eps)[:, None]
    n1 = (x1 * rs * w1).to(tl.bfloat16).to(tl.float32)
    n2 = (x2 * rs * w2).to(tl.bfloat16).to(tl.float32)
    if APPLY_ROPE:
        pos = tl.load(positions_ptr + tokens, mask=tokens < num_tokens, other=0)
        cs = cos_sin_ptr + pos.to(tl.int64)[:, None] * cos_sin_stride
        cos = tl.load(cs + offs, mask=t_mask, other=0.0).to(tl.float32)
        sin = tl.load(cs + half + offs, mask=t_mask, other=0.0).to(tl.float32)
        r1 = n1 * cos - n2 * sin
        r2 = n2 * cos + n1 * sin
        n1 = r1
        n2 = r2
    o1 = tl.where(is_v, x1, n1).to(tl.bfloat16)
    o2 = tl.where(is_v, x2, n2).to(tl.bfloat16)

    if USE_TD:
        if is_q:
            q_desc = tl.make_tensor_descriptor(
                q_out_ptr,
                shape=[num_tokens, NUM_Q_HEADS * HEAD_DIM],
                strides=[NUM_Q_HEADS * HEAD_DIM, 1],
                block_shape=[BLOCK_T, half],
            )
            q_desc.store([t0, col], o1)
            q_desc.store([t0, col + half], o2)
        if is_k:
            # Keep the normalized key in qkv as well; attention may read it.
            qkv_desc.store([t0, col], o1)
            qkv_desc.store([t0, col + half], o2)
    else:
        out = q_out_ptr + (tok64 * NUM_Q_HEADS + head) * HEAD_DIM
        tl.store(out + offs, o1, mask=t_mask & is_q)
        tl.store(out + half + offs, o2, mask=t_mask & is_q)
        # Keep the normalized key in qkv as well; attention may read it.
        tl.store(row + offs, o1, mask=t_mask & is_k)
        tl.store(row + half + offs, o2, mask=t_mask & is_k)

    slot = tl.load(slot_mapping_ptr + tokens, mask=tokens < num_slots, other=-1)
    slot = slot.to(tl.int64)[:, None]
    kv_head = head - NUM_Q_HEADS - tl.where(is_v, NUM_KV_HEADS, 0)
    dst = (
        (slot // block_size) * stride_block
        + (slot % block_size) * stride_slot
        + kv_head * stride_head
    )
    k_mask = (slot >= 0) & is_k
    v_mask = (slot >= 0) & is_v
    tl.store(k_cache_ptr + dst + offs, o1, mask=k_mask)
    tl.store(k_cache_ptr + dst + half + offs, o2, mask=k_mask)
    tl.store(v_cache_ptr + dst + offs, o1, mask=v_mask)
    tl.store(v_cache_ptr + dst + half + offs, o2, mask=v_mask)


# (BLOCK_T, num_warps); the first is the fixed launch.
_QK_TILES = ((16, 4), (8, 2), (8, 4), (16, 8), (32, 4), (32, 8), (64, 8))


def _prune_qk_tiles(configs, named_args, **kwargs):
    """Token tiles above 16 only for buckets that fill them."""
    args = {**named_args, **kwargs}
    limit = max(16, args["t_bucket"])
    return [c for c in configs if c.kwargs["BLOCK_T"] <= limit]


@functools.cache
def _qk_norm_rope_cache_tuned():
    return triton.autotune(
        configs=[
            triton.Config({"BLOCK_T": t}, num_warps=w, num_stages=2)
            for t, w in _QK_TILES
        ],
        key=[
            "NUM_Q_HEADS",
            "NUM_KV_HEADS",
            "HEAD_DIM",
            "APPLY_ROPE",
            "USE_TD",
            "t_bucket",
        ],
        prune_configs_by={"early_config_prune": _prune_qk_tiles},
        # k is normalized in place; the cache writes and q are idempotent.
        restore_value=["qkv_ptr"],
    )(_qk_norm_rope_cache_kernel)


def qk_norm_rope_cache(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    cos_sin_cache: torch.Tensor | None,
    k_cache: torch.Tensor | None,
    v_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor | None,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    tuned: bool | None = None,
    use_td: bool | None = None,
) -> torch.Tensor:
    """Normalize and rotate q/k from `qkv` and write k/v into the cache.

    Args:
        qkv: [T, (Hq + 2 * Hkv) * D] bf16; k is normalized in place.
        positions: [T] token positions.
        q_weight: [D] q RMSNorm weight.
        k_weight: [D] k RMSNorm weight.
        eps: RMSNorm epsilon.
        cos_sin_cache: [max_pos, D] fp32 (cos | sin), or None for no RoPE.
        k_cache: [num_blocks, block_size, Hkv, D] view (any strides with a
            contiguous last dim), or None to skip the cache write.
        v_cache: Same shape and strides as `k_cache`.
        slot_mapping: [<= T] int64; negative slots are skipped.
        num_q_heads: Hq.
        num_kv_heads: Hkv.
        head_dim: D.
        tuned: Override the autotuned / fixed launch choice (tests only).
        use_td: Override the descriptor / pointer path choice (tests only).

    Returns:
        q: [T, Hq * D] bf16.

    """
    num_tokens = qkv.shape[0]
    q = torch.empty(
        (num_tokens, num_q_heads * head_dim), dtype=qkv.dtype, device=qkv.device
    )
    if num_tokens == 0:
        return q
    if k_cache is not None and v_cache is not None and slot_mapping is not None:
        assert k_cache.stride() == v_cache.stride() and k_cache.stride(-1) == 1
        strides = k_cache.stride()[:3]
        block_size = k_cache.shape[1]
        num_slots = slot_mapping.shape[0]
    else:
        k_cache = v_cache = slot_mapping = qkv
        strides = (0, 0, 0)
        block_size = 1
        num_slots = 0
    heads = num_q_heads + 2 * num_kv_heads
    tuned = use_kernel_autotune() if tuned is None else tuned
    if use_td is None:
        use_td = tuned and use_kernel_td(qkv, q)
    args = (
        qkv,
        qkv.stride(0),
        q,
        positions,
        q_weight,
        k_weight,
        qkv if cos_sin_cache is None else cos_sin_cache,
        0 if cos_sin_cache is None else cos_sin_cache.stride(0),
        slot_mapping,
        num_tokens,
        num_slots,
        k_cache,
        v_cache,
        *strides,
        block_size,
        eps,
        token_bucket(num_tokens),
    )
    meta = dict(
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        APPLY_ROPE=cos_sin_cache is not None,
        USE_TD=use_td,
    )
    if tuned:

        def grid(c):
            return (triton.cdiv(num_tokens, c["BLOCK_T"]), heads)

        _qk_norm_rope_cache_tuned()[grid](*args, **meta)
    else:
        grid_fixed = (triton.cdiv(num_tokens, _BLOCK_T), heads)
        _qk_norm_rope_cache_kernel[grid_fixed](
            *args, **meta, BLOCK_T=_BLOCK_T, num_warps=4, num_stages=2
        )
    return q
