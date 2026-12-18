# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp QSA sparse attention and cache updates."""

import math

import torch

from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonWarmupTensor,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import nvfp4_kv_cache_full_dim

from .qsa_indexer import (
    qsa_selected_tokens,
    qsa_selection_count,
    qsa_selection_width,
)


@triton.jit
def _maybe_dequant(tile):
    if tile.dtype == tl.float8e4nv:
        return tile.to(tl.bfloat16)
    else:
        return tile


@triton.jit
def _e2m1_to_f32(code):
    """E2M1 code (bit 3 = sign) to fp32, built from the IEEE bits.

    Magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6}.
    """
    # The 3 magnitude bits (exponent, mantissa) go straight into the fp32
    # exponent/mantissa field; the subnormal
    # code 1 (0.5) falls out of the fp32 subnormal range after the final multiply by
    # 2^126.
    bits = ((code & 7) << 22) | ((code & 8) << 28)
    return bits.to(tl.float32, bitcast=True) * 8.507059173023462e37


@triton.jit
def _e4m3fn_to_f32(scale_bytes):
    """E4M3FN byte to fp32, built from the IEEE bits.

    Same values as a `float8e4nv` bitcast, including NaN for 0x7F/0xFF (the
    store kernel writes 0x7F for a group with a non-finite input).
    """
    byte = scale_bytes.to(tl.int32)
    exponent = (byte >> 3) & 0xF
    mantissa = byte & 7
    normal = (((exponent + 120) << 23) | (mantissa << 20)).to(tl.float32, bitcast=True)
    value = tl.where(exponent == 0, mantissa.to(tl.float32) * 0.001953125, normal)
    value = tl.where((byte & 0x7F) == 0x7F, float("nan"), value)
    return tl.where((byte & 0x80) != 0, -value, value)


@triton.jit
def _nvfp4_rows(rows, valid, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr):
    """Dequantize BLOCK_N NVFP4 cache rows to a `[BLOCK_N, HEAD_DIM]` fp32 tile.

    Matches `ops/qsa_nvfp4._store_qat_row`: element 2j is the low nibble of
    data byte j, 2j+1 the high nibble, times the E4M3 scale of its group of
    16. Each data byte and scale byte is loaded once. Every product is exact
    in bf16 (<= 6 significant bits).
    """
    packed = tl.load(
        rows[:, None] + tl.arange(0, HEAD_DIM // 2)[None, :],
        mask=valid[:, None],
        other=0,
    ).to(tl.int32)
    scales = _e4m3fn_to_f32(
        tl.load(
            rows[:, None] + HEAD_DIM // 2 + tl.arange(0, HEAD_DIM // 16)[None, :],
            mask=valid[:, None],
            other=0,
        )
    )
    scales = tl.reshape(
        tl.broadcast_to(scales[:, :, None], (BLOCK_N, HEAD_DIM // 16, 8)),
        (BLOCK_N, HEAD_DIM // 2),
    )
    low = _e2m1_to_f32(packed & 0xF) * scales
    high = _e2m1_to_f32(packed >> 4) * scales
    return tl.reshape(tl.join(low, high), (BLOCK_N, HEAD_DIM))


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_or_counts_ptr", "token_to_req_ptr"],
)
def _qsa_sparse_paged_gqa_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_or_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_counts,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PHYSICAL_BLOCK_STRIDE: tl.constexpr,
    IS_NVFP4: tl.constexpr = False,
    NVFP4_SPLIT_DIMS: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    if PHYSICAL_BLOCK_STRIDE:
        valid_count = tl.load(positions_or_counts_ptr + row * stride_counts)
    else:
        position = tl.load(positions_or_counts_ptr + row * stride_counts)
        valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    head_offsets = tl.arange(0, BLOCK_M)
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE

    query = tl.load(
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=head_offsets[:, None] < GROUP_SIZE,
        other=0.0,
    )
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    if NVFP4_SPLIT_DIMS:
        # NVFP4 byte j holds dims 2j (low nibble) and 2j+1 (high nibble). The
        # loop works on the even and odd dims separately, so packed rows are
        # decoded in their stored order and interleaved once after the loop.
        half_offsets = tl.arange(0, HEAD_DIM // 2)
        query_even = tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + 2 * half_offsets[None, :],
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0.0,
        )
        query_odd = tl.load(
            q_ptr
            + row * stride_q_row
            + (first_head + head_offsets[:, None]) * stride_q_head
            + 2 * half_offsets[None, :]
            + 1,
            mask=head_offsets[:, None] < GROUP_SIZE,
            other=0.0,
        )
        accumulator_even = tl.zeros((BLOCK_M, HEAD_DIM // 2), dtype=tl.float32)
        accumulator_odd = tl.zeros((BLOCK_M, HEAD_DIM // 2), dtype=tl.float32)
    else:
        accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    # softmax_scale is the host-side attention scale (1/sqrt(head_dim), with the
    # fp8 K dequant scale already pre-multiplied in); convert to log2 units once
    # here for the exp2-based online softmax.
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        if PHYSICAL_BLOCK_STRIDE:
            selected_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
        else:
            selected_token = qsa_selected_tokens(
                indices_ptr + row * stride_indices_row,
                position,
                columns,
                BLOCK_TOPK,
                COMPRESS_RATIO,
            )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        if PHYSICAL_BLOCK_STRIDE:
            # HiSparse encodes rows using the backing block stride, including padding.
            physical_page = safe_token // PHYSICAL_BLOCK_STRIDE
            page_offset = safe_token % PHYSICAL_BLOCK_STRIDE
            valid &= page_offset < PAGE_SIZE
        else:
            selected_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid &= selected_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        # physical_page * block stride can overflow int32 for large caches.
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        if IS_NVFP4:
            # uint8 rows: HEAD_DIM // 2 packed E2M1 bytes, then HEAD_DIM // 16
            # E4M3 scales; dequantized exactly to the BF16 query dtype.
            k_rows = (
                k_cache_ptr
                + safe_page * stride_k_block
                + page_offset * stride_k_token
                + kv_head * stride_k_head
            )
            v_rows = (
                v_cache_ptr
                + safe_page * stride_v_block
                + page_offset * stride_v_token
                + kv_head * stride_v_head
            )
        if NVFP4_SPLIT_DIMS:
            # Each data byte is loaded once; a scale byte is read by the 8
            # bytes of its group (same address, cache hits).
            k_packed = tl.load(
                k_rows[None, :] + half_offsets[:, None],
                mask=valid[None, :],
                other=0,
            ).to(tl.int32)
            k_scales = _e4m3fn_to_f32(
                tl.load(
                    k_rows[None, :] + HEAD_DIM // 2 + (half_offsets // 8)[:, None],
                    mask=valid[None, :],
                    other=0,
                )
            )
            v_packed = tl.load(
                v_rows[:, None] + half_offsets[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            v_scales = _e4m3fn_to_f32(
                tl.load(
                    v_rows[:, None] + HEAD_DIM // 2 + (half_offsets // 8)[None, :],
                    mask=valid[:, None],
                    other=0,
                )
            )
            keys_even = (_e2m1_to_f32(k_packed & 0xF) * k_scales).to(query.dtype)
            keys_odd = (_e2m1_to_f32(k_packed >> 4) * k_scales).to(query.dtype)
            values_even = (_e2m1_to_f32(v_packed & 0xF) * v_scales).to(query.dtype)
            values_odd = (_e2m1_to_f32(v_packed >> 4) * v_scales).to(query.dtype)
            scores = tl.dot(query_odd, keys_odd, acc=tl.dot(query_even, keys_even))
        elif IS_NVFP4:
            keys = tl.trans(_nvfp4_rows(k_rows, valid, HEAD_DIM, BLOCK_N)).to(
                query.dtype
            )
            values = _nvfp4_rows(v_rows, valid, HEAD_DIM, BLOCK_N).to(query.dtype)
            scores = tl.dot(query, keys)
        else:
            keys = tl.load(
                k_cache_ptr
                + safe_page[None, :] * stride_k_block
                + page_offset[None, :] * stride_k_token
                + kv_head * stride_k_head
                + dim_offsets[:, None],
                mask=valid[None, :],
                other=0.0,
            )
            values = tl.load(
                v_cache_ptr
                + safe_page[:, None] * stride_v_block
                + page_offset[:, None] * stride_v_token
                + kv_head * stride_v_head
                + dim_offsets[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            values = _maybe_dequant(values)
            scores = tl.dot(query, keys)
        # Scaling scores avoids re-quantizing a scaled query to BF16; for fp8
        # caches the K dequant scale is already folded into softmax_scale on the
        # host.
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        if NVFP4_SPLIT_DIMS:
            accumulator_even = tl.dot(
                probabilities.to(query.dtype),
                values_even,
                acc=accumulator_even * alpha[:, None],
            )
            accumulator_odd = tl.dot(
                probabilities.to(query.dtype),
                values_odd,
                acc=accumulator_odd * alpha[:, None],
            )
        else:
            accumulator = tl.dot(
                probabilities.to(values.dtype),
                values,
                acc=accumulator * alpha[:, None],
            )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    if NVFP4_SPLIT_DIMS:
        accumulator = tl.reshape(
            tl.join(accumulator_even, accumulator_odd), (BLOCK_M, HEAD_DIM)
        )
    has_values = normalizer > 0
    # Fold the fp8 V dequant scale (output_scale, 1.0 for bf16) into a per-row
    # reciprocal normalizer, so the output is a per-row multiply rather than a
    # HEAD_DIM-wide scale. The split-K LSE below keeps the unscaled normalizer,
    # so the merge stays correct.
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None],
        accumulator * inv_normalizer[:, None],
        0.0,
    )
    output_mask = head_offsets[:, None] < GROUP_SIZE
    if NUM_SPLITS == 1:
        # Preserve the unfused path's BF16 attention-output rounding before
        # applying the gate in FP32.
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
    else:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=head_offsets < GROUP_SIZE,
        )
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_or_counts_ptr", "token_to_req_ptr"],
)
def _qsa_sparse_paged_gqa_splitk_lane_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_or_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_counts,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PHYSICAL_BLOCK_STRIDE: tl.constexpr,
    IS_NVFP4: tl.constexpr = False,
    NVFP4_SPLIT_DIMS: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
    HD_SPLIT: tl.constexpr = 2,
) -> None:
    # v4: lanes = tokens.  K is read as 16 chunks of 16 head dims (two [BLOCK_N, 8]
    # loads joined, so each lane
    # owns one token's 16 contiguous dims == one DPAS B column).  V is read as a
    # [BLOCK_N, HALF/8, 8] tile and
    # permuted so lane == output column.  Q chunks use the same d-permutation and are
    # hoisted out of the loop.
    row = tl.program_id(0)
    kv_head = tl.program_id(1) // HD_SPLIT
    hd = tl.program_id(1) % HD_SPLIT
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    if PHYSICAL_BLOCK_STRIDE:
        valid_count = tl.load(positions_or_counts_ptr + row * stride_counts)
    else:
        position = tl.load(positions_or_counts_ptr + row * stride_counts)
        valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    HALF: tl.constexpr = HEAD_DIM // HD_SPLIT
    PART: tl.constexpr = HALF // 1
    LANES: tl.constexpr = PART // 8
    head_offsets = tl.arange(0, BLOCK_M)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[:, None] < GROUP_SIZE
    q_rows = (
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
    )
    jj = tl.arange(0, 16)
    j8 = tl.arange(0, 8)
    lane_idx = tl.arange(0, LANES)
    qperm = (jj % 2) * 8 + (jj // 2)
    q0 = tl.load(q_rows + (0 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q1 = tl.load(q_rows + (1 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q2 = tl.load(q_rows + (2 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q3 = tl.load(q_rows + (3 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q4 = tl.load(q_rows + (4 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q5 = tl.load(q_rows + (5 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q6 = tl.load(q_rows + (6 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q7 = tl.load(q_rows + (7 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q8 = tl.load(q_rows + (8 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q9 = tl.load(q_rows + (9 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q10 = tl.load(q_rows + (10 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q11 = tl.load(q_rows + (11 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q12 = tl.load(q_rows + (12 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q13 = tl.load(q_rows + (13 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q14 = tl.load(q_rows + (14 * 16 + qperm)[None, :], mask=head_mask, other=0.0)
    q15 = tl.load(q_rows + (15 * 16 + qperm)[None, :], mask=head_mask, other=0.0)

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, PART), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        if PHYSICAL_BLOCK_STRIDE:
            selected_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
        else:
            selected_token = qsa_selected_tokens(
                indices_ptr + row * stride_indices_row,
                position,
                columns,
                BLOCK_TOPK,
                COMPRESS_RATIO,
            )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        if PHYSICAL_BLOCK_STRIDE:
            physical_page = safe_token // PHYSICAL_BLOCK_STRIDE
            page_offset = safe_token % PHYSICAL_BLOCK_STRIDE
            valid &= page_offset < PAGE_SIZE
        else:
            selected_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid &= selected_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_rows = (
            k_cache_ptr
            + safe_page * stride_k_block
            + page_offset * stride_k_token
            + kv_head * stride_k_head
        )
        scores = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        ka = tl.load(
            k_rows[:, None] + 0 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 0 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q0, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 1 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 1 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q1, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 2 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 2 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q2, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 3 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 3 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q3, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 4 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 4 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q4, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 5 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 5 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q5, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 6 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 6 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q6, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 7 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 7 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q7, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 8 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 8 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q8, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 9 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 9 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q9, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 10 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 10 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q10, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 11 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 11 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q11, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 12 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 12 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q12, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 13 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 13 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q13, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 14 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 14 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q14, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        ka = tl.load(
            k_rows[:, None] + 15 * 16 + j8[None, :], mask=valid[:, None], other=0.0
        )
        kb = tl.load(
            k_rows[:, None] + 15 * 16 + 8 + j8[None, :], mask=valid[:, None], other=0.0
        )
        scores = tl.dot(
            q15, tl.trans(tl.reshape(tl.join(ka, kb), (BLOCK_N, 16))), acc=scores
        )
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        p_bf = probabilities.to(
            v_cache_ptr.dtype.element_ty
            if v_cache_ptr.dtype.element_ty != tl.float8e4nv
            else tl.bfloat16
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max
        v_rows = (
            v_cache_ptr
            + safe_page * stride_v_block
            + page_offset * stride_v_token
            + kv_head * stride_v_head
            + hd * HALF
        )
        values3 = tl.load(
            v_rows[:, None, None]
            + (0 * PART + lane_idx[None, :, None] * 8 + j8[None, None, :]),
            mask=valid[:, None, None],
            other=0.0,
        )
        values = _maybe_dequant(
            tl.reshape(tl.permute(values3, (0, 2, 1)), (BLOCK_N, PART))
        )
        acc0 = tl.dot(p_bf, values, acc=acc0 * alpha[:, None])

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    output_mask = head_offsets[:, None] < GROUP_SIZE
    out0 = tl.reshape(
        tl.permute(tl.reshape(acc0, (BLOCK_M, 8, LANES)), (0, 2, 1)), (BLOCK_M, PART)
    )
    dims0 = hd * HALF + 0 * PART + tl.arange(0, PART)
    norm0 = tl.where(has_values[:, None], out0 * inv_normalizer[:, None], 0.0)
    if NUM_SPLITS == 1:
        n0 = norm0.to(output_ptr.dtype.element_ty)
        gate0 = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dims0[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dims0[None, :],
            n0.to(tl.float32) * tl.sigmoid(gate0),
            mask=output_mask,
        )
    else:
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dims0[None, :],
            norm0,
            mask=output_mask,
        )
    if NUM_SPLITS > 1:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=(head_offsets < GROUP_SIZE) & (hd == 0),
        )


@triton.jit
def _e4m3_pat(u8):
    x = u8.to(tl.int16)
    return (((x & 0x7F) << 7) | ((x & 0x80) << 8)).to(tl.float16, bitcast=True)


@triton.jit
def _e4m3_pat_sx(u8):
    # sign-extend the byte: bits 15..8 hold copies of the sign; (x << 7) & 0xBF80 keeps
    # sign at bit 15, e/m at 13..7
    x = u8.to(tl.int8, bitcast=True).to(tl.int16)
    return ((x << 7) & -16512).to(tl.float16, bitcast=True)


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_or_counts_ptr", "token_to_req_ptr"],
)
def _qsa_sparse_paged_gqa_splitk_lane_fp8_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_or_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_counts,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PHYSICAL_BLOCK_STRIDE: tl.constexpr,
    IS_NVFP4: tl.constexpr = False,
    NVFP4_SPLIT_DIMS: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
    HD_SPLIT: tl.constexpr = 2,
) -> None:
    # v4: lanes = tokens.  K is read as 16 chunks of 16 head dims (two [BLOCK_N, 8]
    # loads joined, so each lane
    # owns one token's 16 contiguous dims == one DPAS B column).  V is read as a
    # [BLOCK_N, HALF/8, 8] tile and
    # permuted so lane == output column.  Q chunks use the same d-permutation and are
    # hoisted out of the loop.
    row = tl.program_id(0)
    kv_head = tl.program_id(1) // HD_SPLIT
    hd = tl.program_id(1) % HD_SPLIT
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    if PHYSICAL_BLOCK_STRIDE:
        valid_count = tl.load(positions_or_counts_ptr + row * stride_counts)
    else:
        position = tl.load(positions_or_counts_ptr + row * stride_counts)
        valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    HALF: tl.constexpr = HEAD_DIM // HD_SPLIT
    PART: tl.constexpr = HALF // 1
    LANES: tl.constexpr = PART // 8
    head_offsets = tl.arange(0, BLOCK_M)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[:, None] < GROUP_SIZE
    q_rows = (
        q_ptr.to(tl.pointer_type(tl.uint8))
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
    )
    jj = tl.arange(0, 16)
    j8 = tl.arange(0, 8)
    i4 = tl.arange(0, 4)
    lane_idx = tl.arange(0, LANES)
    qperm = (jj // 4) * 4 + ((jj % 4) // 2) + (jj % 2) * 2
    q0 = _e4m3_pat_sx(
        tl.load(q_rows + (0 * 16 + qperm)[None, :], mask=head_mask, other=0)
    )
    q1 = _e4m3_pat_sx(
        tl.load(q_rows + (1 * 16 + qperm)[None, :], mask=head_mask, other=0)
    )
    q2 = _e4m3_pat_sx(
        tl.load(q_rows + (2 * 16 + qperm)[None, :], mask=head_mask, other=0)
    )
    q3 = _e4m3_pat_sx(
        tl.load(q_rows + (3 * 16 + qperm)[None, :], mask=head_mask, other=0)
    )
    q4 = _e4m3_pat_sx(
        tl.load(q_rows + (4 * 16 + qperm)[None, :], mask=head_mask, other=0)
    )
    q5 = _e4m3_pat_sx(
        tl.load(q_rows + (5 * 16 + qperm)[None, :], mask=head_mask, other=0)
    )
    q6 = _e4m3_pat_sx(
        tl.load(q_rows + (6 * 16 + qperm)[None, :], mask=head_mask, other=0)
    )
    q7 = _e4m3_pat_sx(
        tl.load(q_rows + (7 * 16 + qperm)[None, :], mask=head_mask, other=0)
    )
    q8 = _e4m3_pat_sx(
        tl.load(q_rows + (8 * 16 + qperm)[None, :], mask=head_mask, other=0)
    )

    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, PART), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634 * 65536.0

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        if PHYSICAL_BLOCK_STRIDE:
            selected_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
        else:
            selected_token = qsa_selected_tokens(
                indices_ptr + row * stride_indices_row,
                position,
                columns,
                BLOCK_TOPK,
                COMPRESS_RATIO,
            )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        if PHYSICAL_BLOCK_STRIDE:
            physical_page = safe_token // PHYSICAL_BLOCK_STRIDE
            page_offset = safe_token % PHYSICAL_BLOCK_STRIDE
            valid &= page_offset < PAGE_SIZE
        else:
            selected_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid &= selected_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_rows = (
            k_cache_ptr.to(tl.pointer_type(tl.uint8))
            + safe_page * stride_k_block
            + page_offset * stride_k_token
            + kv_head * stride_k_head
        )
        k_rows32 = (
            (k_rows // 4).to(tl.pointer_type(tl.int32))
            if False
            else (
                k_cache_ptr.to(tl.pointer_type(tl.int32))
                + (
                    safe_page * stride_k_block
                    + page_offset * stride_k_token
                    + kv_head * stride_k_head
                )
                // 4
            )
        )
        scores = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        w = tl.load(
            k_rows32[:, None] + 0 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q0, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        w = tl.load(
            k_rows32[:, None] + 1 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q1, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        w = tl.load(
            k_rows32[:, None] + 2 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q2, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        w = tl.load(
            k_rows32[:, None] + 3 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q3, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        w = tl.load(
            k_rows32[:, None] + 4 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q4, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        w = tl.load(
            k_rows32[:, None] + 5 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q5, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        w = tl.load(
            k_rows32[:, None] + 6 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q6, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        w = tl.load(
            k_rows32[:, None] + 7 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q7, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        w = tl.load(
            k_rows32[:, None] + 8 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q8, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        q9 = _e4m3_pat_sx(
            tl.load(
                q_rows + ((9 * 16 + qperm) ^ (tile >> 30))[None, :],
                mask=head_mask,
                other=0,
            )
        )
        w = tl.load(
            k_rows32[:, None] + 9 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q9, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        q10 = _e4m3_pat_sx(
            tl.load(
                q_rows + ((10 * 16 + qperm) ^ (tile >> 30))[None, :],
                mask=head_mask,
                other=0,
            )
        )
        w = tl.load(
            k_rows32[:, None] + 10 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q10, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        q11 = _e4m3_pat_sx(
            tl.load(
                q_rows + ((11 * 16 + qperm) ^ (tile >> 30))[None, :],
                mask=head_mask,
                other=0,
            )
        )
        w = tl.load(
            k_rows32[:, None] + 11 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q11, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        q12 = _e4m3_pat_sx(
            tl.load(
                q_rows + ((12 * 16 + qperm) ^ (tile >> 30))[None, :],
                mask=head_mask,
                other=0,
            )
        )
        w = tl.load(
            k_rows32[:, None] + 12 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q12, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        q13 = _e4m3_pat_sx(
            tl.load(
                q_rows + ((13 * 16 + qperm) ^ (tile >> 30))[None, :],
                mask=head_mask,
                other=0,
            )
        )
        w = tl.load(
            k_rows32[:, None] + 13 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q13, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        q14 = _e4m3_pat_sx(
            tl.load(
                q_rows + ((14 * 16 + qperm) ^ (tile >> 30))[None, :],
                mask=head_mask,
                other=0,
            )
        )
        w = tl.load(
            k_rows32[:, None] + 14 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q14, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        q15 = _e4m3_pat_sx(
            tl.load(
                q_rows + ((15 * 16 + qperm) ^ (tile >> 30))[None, :],
                mask=head_mask,
                other=0,
            )
        )
        w = tl.load(
            k_rows32[:, None] + 15 * 4 + i4[None, :], mask=valid[:, None], other=0
        )
        ev = ((w << 7) & 0x3F803F80) | ((w << 8) & -2147450880)
        od = ((w >> 1) & 0x3F803F80) | (w & -2147450880)
        kk = tl.reshape(
            tl.permute(
                tl.join(
                    tl.join(ev.to(tl.int16), (ev >> 16).to(tl.int16)),
                    tl.join(od.to(tl.int16), (od >> 16).to(tl.int16)),
                ),
                (0, 1, 3, 2),
            ),
            (BLOCK_N, 16),
        )
        scores = tl.dot(q15, tl.trans(kk).to(tl.float16, bitcast=True), acc=scores)
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        p_bf = probabilities.to(tl.float16)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max
        v_rows = (
            v_cache_ptr.to(tl.pointer_type(tl.uint8))
            + safe_page * stride_v_block
            + page_offset * stride_v_token
            + kv_head * stride_v_head
            + hd * HALF
        )
        values3 = tl.load(
            v_rows[:, None, None]
            + (0 * PART + lane_idx[None, :, None] * 8 + j8[None, None, :]),
            mask=valid[:, None, None],
            other=0,
        )
        values = tl.reshape(
            tl.permute(_e4m3_pat_sx(values3), (0, 2, 1)), (BLOCK_N, PART)
        )
        acc0 = tl.dot(p_bf, values, acc=acc0 * alpha[:, None])

    has_values = normalizer > 0
    inv_normalizer = (output_scale * 256.0) / tl.maximum(normalizer, 1.0e-20)
    output_mask = head_offsets[:, None] < GROUP_SIZE
    out0 = tl.reshape(
        tl.permute(tl.reshape(acc0, (BLOCK_M, 8, LANES)), (0, 2, 1)), (BLOCK_M, PART)
    )
    dims0 = hd * HALF + 0 * PART + tl.arange(0, PART)
    norm0 = tl.where(has_values[:, None], out0 * inv_normalizer[:, None], 0.0)
    if NUM_SPLITS == 1:
        n0 = norm0.to(output_ptr.dtype.element_ty)
        gate0 = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dims0[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dims0[None, :],
            n0.to(tl.float32) * tl.sigmoid(gate0),
            mask=output_mask,
        )
    else:
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dims0[None, :],
            norm0,
            mask=output_mask,
        )
    if NUM_SPLITS > 1:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=(head_offsets < GROUP_SIZE) & (hd == 0),
        )


@triton.jit
def _e4m3_scale_f32(u8):
    """E4M3FN scale byte -> fp32: 4 integer ops + 1 multiply, exact; the 0x7F/0xFF NaN
    codes stay NaN."""
    x = u8.to(tl.int32)
    bits = ((x & 0x7F) << 20) | ((x & 0x80) << 24)
    value = bits.to(tl.float32, bitcast=True) * 1.329227995784916e36
    return tl.where((x & 0x7F) == 0x7F, float("nan"), value)


@triton.jit
def _e2m1_fac_bf16(code, factor):
    """E2M1 code times a per-lane factor (= E4M3 scale * 2^110, folds the 2^126 exponent
    fix) -> bf16 = value * scale * 2^-16."""
    bits = ((code & 7) << 22) | ((code & 8) << 28)
    return (bits.to(tl.float32, bitcast=True) * factor).to(tl.bfloat16)


@triton.jit
def _e2m1_scaled_bf16(code, scale):
    """E2M1 code (bit 3 = sign) times an fp32 scale -> bf16 (exact: <= 6 significant
    bits)."""
    bits = ((code & 7) << 22) | ((code & 8) << 28)
    return ((bits.to(tl.float32, bitcast=True) * 8.507059173023462e37) * scale).to(
        tl.bfloat16
    )


@triton.jit(
    do_not_specialize=["num_rows", "num_requests", "num_cache_blocks"],
    do_not_specialize_on_alignment=["positions_or_counts_ptr", "token_to_req_ptr"],
)
def _qsa_sparse_paged_gqa_splitk_lane_nvfp4_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    indices_ptr,
    positions_or_counts_ptr,
    block_table_ptr,
    token_to_req_ptr,
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    softmax_scale,
    output_scale,
    output_gate_ptr,
    stride_q_row,
    stride_q_head,
    stride_k_block,
    stride_k_token,
    stride_k_head,
    stride_v_block,
    stride_v_token,
    stride_v_head,
    stride_indices_row,
    stride_counts,
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    TOPK: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    NUM_TILES: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PHYSICAL_BLOCK_STRIDE: tl.constexpr,
    IS_NVFP4: tl.constexpr = False,
    NVFP4_SPLIT_DIMS: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
    HD_SPLIT: tl.constexpr = 2,
    K_CHUNKS_PER_ITER: tl.constexpr = 2,
) -> None:
    # NVFP4 lanes = tokens.  K chunk c (16 head dims) is 8 packed bytes + one E4M3 scale
    # byte per lane (lane = token);
    # low/high nibbles are decoded to bf16 pairs (2j, 2j+1) and joined, which is exactly
    # the DPAS B operand order.
    # V is read like the bf16 lane kernel (lane = 8 consecutive output columns = 4
    # packed bytes + 1 scale byte).
    row = tl.program_id(0)
    kv_head = tl.program_id(1) // HD_SPLIT
    hd = tl.program_id(1) % HD_SPLIT
    split_id = tl.program_id(2)
    request = tl.load(token_to_req_ptr + row)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    if PHYSICAL_BLOCK_STRIDE:
        valid_count = tl.load(positions_or_counts_ptr + row * stride_counts)
    else:
        position = tl.load(positions_or_counts_ptr + row * stride_counts)
        valid_count = qsa_selection_count(position, BLOCK_TOPK, COMPRESS_RATIO)

    HALF: tl.constexpr = HEAD_DIM // HD_SPLIT
    PART: tl.constexpr = HALF
    LANES: tl.constexpr = PART // 8
    PACKED: tl.constexpr = HEAD_DIM // 2
    head_offsets = tl.arange(0, BLOCK_M)
    column_offsets = tl.arange(0, BLOCK_N)
    first_head = kv_head * GROUP_SIZE
    head_mask = head_offsets[:, None] < GROUP_SIZE
    q_rows = (
        q_ptr
        + row * stride_q_row
        + (first_head + head_offsets[:, None]) * stride_q_head
    )
    jj = tl.arange(0, 16)
    j8 = tl.arange(0, 8)
    j4 = tl.arange(0, 4)
    lane_idx = tl.arange(0, LANES)
    qperm = (jj % 8) * 2 + jj // 8
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc0 = tl.zeros((BLOCK_M, PART), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634

    tile_end = tl.minimum(NUM_TILES, tl.cdiv(tl.minimum(valid_count, TOPK), BLOCK_N))

    for tile in range(split_id, tile_end, NUM_SPLITS):
        columns = tile * BLOCK_N + column_offsets
        if PHYSICAL_BLOCK_STRIDE:
            selected_token = tl.load(
                indices_ptr + row * stride_indices_row + columns,
                mask=columns < TOPK,
                other=-1,
            )
        else:
            selected_token = qsa_selected_tokens(
                indices_ptr + row * stride_indices_row,
                position,
                columns,
                BLOCK_TOPK,
                COMPRESS_RATIO,
            )
        safe_token = tl.maximum(selected_token, 0)
        valid = (request >= 0) & (request < num_requests) & (selected_token >= 0)
        if PHYSICAL_BLOCK_STRIDE:
            physical_page = safe_token // PHYSICAL_BLOCK_STRIDE
            page_offset = safe_token % PHYSICAL_BLOCK_STRIDE
            valid &= page_offset < PAGE_SIZE
        else:
            selected_page = safe_token // PAGE_SIZE
            page_offset = safe_token % PAGE_SIZE
            valid &= selected_page < PAGE_TABLE_WIDTH
            physical_page = tl.load(
                block_table_ptr
                + safe_request * stride_table_req
                + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
                mask=valid,
                other=-1,
            )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
        k_rows = (
            k_cache_ptr
            + safe_page * stride_k_block
            + page_offset * stride_k_token
            + kv_head * stride_k_head
        )
        scores = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        # K is consumed in 16 chunks of 16 head dims; a runtime loop over groups of
        # K_CHUNKS_PER_ITER unrolled chunks
        # bounds the live ranges (a fully unrolled body lets the scheduler hoist every
        # chunk's decode: 301 spills on triton main).
        for cc in range(16 // K_CHUNKS_PER_ITER):
            for c in tl.static_range(K_CHUNKS_PER_ITER):
                chunk = cc * K_CHUNKS_PER_ITER + c
                k_bytes = tl.load(
                    k_rows[None, :] + (chunk * 8 + j8)[:, None],
                    mask=valid[None, :],
                    other=0,
                ).to(tl.int32)
                k_scale = _e4m3_scale_f32(
                    tl.load(k_rows + PACKED + chunk, mask=valid, other=0)
                )[None, :]
                k_chunk = tl.reshape(
                    tl.trans(
                        tl.join(
                            _e2m1_scaled_bf16(k_bytes & 15, k_scale),
                            _e2m1_scaled_bf16(k_bytes >> 4, k_scale),
                        ),
                        (2, 0, 1),
                    ),
                    (16, BLOCK_N),
                )
                q_chunk = tl.load(
                    q_rows + (chunk * 16 + qperm)[None, :], mask=head_mask, other=0.0
                )
                scores = tl.dot(q_chunk, k_chunk, acc=scores)
        scores *= score_scale
        scores = tl.where(valid[None, :], scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(
            valid[None, :], tl.math.exp2(scores - next_max[:, None]), 0.0
        )
        p_bf = probabilities.to(tl.bfloat16)
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max
        v_rows = (
            v_cache_ptr
            + safe_page * stride_v_block
            + page_offset * stride_v_token
            + kv_head * stride_v_head
        )
        vb = tl.load(
            v_rows[:, None, None]
            + (hd * (HALF // 2) + lane_idx[None, :, None] * 4 + j4[None, None, :]),
            mask=valid[:, None, None],
            other=0,
        ).to(tl.int32)
        vs = _e4m3_scale_f32(
            tl.load(
                v_rows[:, None] + (PACKED + hd * (HALF // 16) + lane_idx[None, :] // 2),
                mask=valid[:, None],
                other=0,
            )
        )[:, :, None]
        values3 = tl.reshape(
            tl.join(_e2m1_scaled_bf16(vb & 15, vs), _e2m1_scaled_bf16(vb >> 4, vs)),
            (BLOCK_N, LANES, 8),
        )
        values = tl.reshape(tl.permute(values3, (0, 2, 1)), (BLOCK_N, PART))
        acc0 = tl.dot(p_bf, values, acc=acc0 * alpha[:, None])

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    output_mask = head_offsets[:, None] < GROUP_SIZE
    out0 = tl.reshape(
        tl.permute(tl.reshape(acc0, (BLOCK_M, 8, LANES)), (0, 2, 1)), (BLOCK_M, PART)
    )
    dims0 = hd * HALF + 0 * PART + tl.arange(0, PART)
    norm0 = tl.where(has_values[:, None], out0 * inv_normalizer[:, None], 0.0)
    if NUM_SPLITS == 1:
        n0 = norm0.to(output_ptr.dtype.element_ty)
        gate0 = tl.load(
            output_gate_ptr
            + row * stride_output_gate_row
            + (first_head + head_offsets[:, None]) * stride_output_gate_head
            + dims0[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            output_ptr
            + row * stride_output_row
            + (first_head + head_offsets[:, None]) * stride_output_head
            + dims0[None, :],
            n0.to(tl.float32) * tl.sigmoid(gate0),
            mask=output_mask,
        )
    else:
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_output_ptr
            + (partial_row * NUM_QUERY_HEADS + first_head + head_offsets[:, None])
            * HEAD_DIM
            + dims0[None, :],
            norm0,
            mask=output_mask,
        )
    if NUM_SPLITS > 1:
        partial_lse = tl.where(
            has_values,
            max_value + tl.math.log2(tl.maximum(normalizer, 1.0e-20)),
            -float("inf"),
        )
        partial_row = (split_id * num_rows + row).to(tl.int64)
        tl.store(
            partial_lse_ptr + partial_row * NUM_QUERY_HEADS + first_head + head_offsets,
            partial_lse,
            mask=(head_offsets < GROUP_SIZE) & (hd == 0),
        )


@triton.jit(do_not_specialize=["num_rows"])
def _qsa_merge_splitk_kernel(
    partial_output_ptr,
    partial_lse_ptr,
    output_ptr,
    output_gate_ptr,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    row = tl.program_id(0)
    head = tl.program_id(1)
    split_offsets = tl.arange(0, BLOCK_SPLITS)
    dim_offsets = tl.arange(0, HEAD_DIM)
    split_mask = split_offsets < NUM_SPLITS
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    split_rows = split_offsets.to(tl.int64) * num_rows + row
    lse = tl.load(
        partial_lse_ptr + split_rows * NUM_QUERY_HEADS + head,
        mask=split_mask,
        other=-float("inf"),
    )
    lse_max = tl.max(lse, axis=0)
    has_values = lse_max > -float("inf")
    shifted = tl.where(split_mask & has_values, lse - lse_max, -float("inf"))
    weights = tl.math.exp2(shifted)
    denominator = tl.sum(weights, axis=0)
    partial_output = tl.load(
        partial_output_ptr
        + (split_rows[:, None] * NUM_QUERY_HEADS + head) * HEAD_DIM
        + dim_offsets[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    merged = tl.sum(partial_output * weights[:, None], axis=0)
    merged = tl.where(denominator > 0, merged / denominator, 0.0)
    # Preserve the unfused path's BF16 attention-output rounding before
    # applying the gate in FP32.
    merged = merged.to(output_ptr.dtype.element_ty)
    output_gate = tl.load(
        output_gate_ptr
        + row * stride_output_gate_row
        + head * stride_output_gate_head
        + dim_offsets
    ).to(tl.float32)
    merged = merged.to(tl.float32) * tl.sigmoid(output_gate)
    tl.store(
        output_ptr + row * stride_output_row + head * stride_output_head + dim_offsets,
        merged,
    )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _store_qsa_rows_kernel(
    cache_ptr,
    slots_ptr,
    rows_ptr,
    stride_cache_block,
    stride_cache_token,
    stride_cache_dim,
    stride_rows_row,
    stride_rows_dim,
    num_rows,
    num_blocks,
    PAGE_SIZE: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    slot = tl.load(slots_ptr + row)
    valid = (row < num_rows) & (slot >= 0) & (slot < num_blocks * PAGE_SIZE)
    block = tl.maximum(slot, 0) // PAGE_SIZE
    token = tl.maximum(slot, 0) % PAGE_SIZE
    values = tl.load(
        rows_ptr + row * stride_rows_row + dims * stride_rows_dim,
        mask=valid & (dims < WIDTH),
        other=0,
    )
    tl.store(
        cache_ptr
        + block * stride_cache_block
        + token * stride_cache_token
        + dims * stride_cache_dim,
        values,
        mask=valid & (dims < WIDTH),
    )


@triton.jit
def _compress_qsa_groups_kernel(
    raw_keys_ptr,  # this step's raw key rows, straight from activations
    raw_positions_ptr,  # this step's per-token positions
    compressor_state_cache_ptr,  # per-request ring of previous raw keys
    rope_cache_ptr,  # packed RoPE position tail of the ring
    compressor_state_table_ptr,
    token_to_req_ptr,
    query_start_loc_ptr,
    logical_positions_ptr,
    compressed_slots_ptr,
    pooled_ptr,
    first_positions_ptr,
    stride_raw_row,
    stride_raw_dim,
    stride_raw_positions_row,
    stride_raw_positions_dim,
    stride_compressor_state_block,
    stride_compressor_state_token,
    stride_compressor_state_dim,
    stride_rope_block,
    stride_rope_token,
    stride_rope_dim,
    stride_compressor_state_table_req,
    stride_pooled_row,
    stride_pooled_dim,
    stride_positions_row,
    stride_positions_dim,
    num_rows,
    num_compressor_state_blocks,
    num_requests,
    COMPRESSOR_STATE_SIZE: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    LOAD_ROPE_POSITIONS: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    dims = tl.arange(0, BLOCK_D)
    request = tl.load(token_to_req_ptr + row)
    end_position = tl.load(logical_positions_ptr + row)
    compressed_slot = tl.load(compressed_slots_ptr + row)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)
    query_row_start = tl.load(
        query_start_loc_ptr + safe_request, mask=valid_request, other=0
    )
    query_row_end = tl.load(
        query_start_loc_ptr + safe_request + 1, mask=valid_request, other=0
    )
    chunk_start_position = end_position - (row - query_row_start)
    compressor_state_block = tl.load(
        compressor_state_table_ptr + safe_request * stride_compressor_state_table_req,
        mask=valid_request,
        other=-1,
    )
    valid_compressor_state_block = (compressor_state_block > 0) & (
        compressor_state_block < num_compressor_state_blocks
    )
    valid_row = (
        (row < num_rows)
        & valid_request
        & (row >= query_row_start)
        & (row < query_row_end)
        & (end_position >= COMPRESS_RATIO - 1)
        & (compressed_slot >= 0)
    )
    accumulator = tl.zeros((BLOCK_D,), dtype=tl.float32)

    # A group can span the compressor-state ring (older members) and this
    # step's raw rows (members at positions >= chunk_start_position).
    for group_offset in tl.range(0, COMPRESS_RATIO):
        position = end_position - (COMPRESS_RATIO - 1 - group_offset)
        use_raw = position >= chunk_start_position
        raw_row = query_row_start + position - chunk_start_position
        raw_values = tl.load(
            raw_keys_ptr + raw_row * stride_raw_row + dims * stride_raw_dim,
            mask=valid_row
            & use_raw
            & (raw_row >= query_row_start)
            & (raw_row < query_row_end)
            & (raw_row < num_rows)
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        compressor_state_values = tl.load(
            compressor_state_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64)
            * stride_compressor_state_block
            + (position % COMPRESSOR_STATE_SIZE) * stride_compressor_state_token
            + dims * stride_compressor_state_dim,
            mask=valid_row
            & ~use_raw
            & valid_compressor_state_block
            & (dims < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        accumulator += tl.where(use_raw, raw_values, compressor_state_values)

    tl.store(
        pooled_ptr + row * stride_pooled_row + dims * stride_pooled_dim,
        accumulator / COMPRESS_RATIO,
        mask=(row < num_rows) & (dims < HEAD_DIM),
    )

    position_dims = tl.arange(0, 4)
    first_position = end_position - COMPRESS_RATIO + 1
    if LOAD_ROPE_POSITIONS:
        first_from_raw = first_position >= chunk_start_position
        raw_first_row = query_row_start + first_position - chunk_start_position
        raw_position_values = tl.load(
            raw_positions_ptr
            + raw_first_row * stride_raw_positions_row
            + position_dims * stride_raw_positions_dim,
            mask=valid_row
            & first_from_raw
            & (raw_first_row >= query_row_start)
            & (raw_first_row < query_row_end)
            & (raw_first_row < num_rows)
            & (position_dims < 3),
            other=0,
        )
        compressor_state_position_values = tl.load(
            rope_cache_ptr
            + tl.maximum(compressor_state_block, 0).to(tl.int64) * stride_rope_block
            + (first_position % COMPRESSOR_STATE_SIZE) * stride_rope_token
            + position_dims * stride_rope_dim,
            mask=valid_row
            & ~first_from_raw
            & valid_compressor_state_block
            & (position_dims < 3),
            other=0,
        )
        position_values = tl.where(
            first_from_raw,
            raw_position_values,
            compressor_state_position_values,
        )
    else:
        position_values = tl.where(valid_row, first_position, 0)
    tl.store(
        first_positions_ptr
        + row * stride_positions_row
        + position_dims * stride_positions_dim,
        position_values,
        mask=(row < num_rows) & (position_dims < 3),
    )


# Launch config tuned on Arc Pro B60/B70 at Qwen4-35B-A3B shapes. Per cache
# dtype: num_warps for BLOCK_M <= 4 and > 4, the target number of query rows
# (rows x KV heads x BLOCK_M) times splits, and the max splits.
_XPU_BLOCK_N = 8
_XPU_LAUNCH = {
    "bf16": (2, 2, 4096, 64),
    "fp8": (2, 4, 4096, 64),
    "nvfp4": (2, 4, 2048, 64),
}


def _cache_kind(cache_dtype: torch.dtype) -> str:
    if cache_dtype == torch.uint8:
        return "nvfp4"
    if cache_dtype == torch.float8_e4m3fn:
        return "fp8"
    return "bf16"


def _select_config(
    num_rows: int,
    num_kv_heads: int,
    block_m: int,
    num_columns: int,
    cache_kind: str = "bf16",
) -> tuple[int, int, int, int]:
    """Select (block_n, num_warps, num_tiles, num_splits) for the kernel.

    num_splits is the power of two nearest target / (num_rows * num_kv_heads *
    block_m), clamped to [8, max splits] and to the number of BLOCK_N tiles.
    """
    warps_small_m, warps, target, max_splits = _XPU_LAUNCH[cache_kind]
    splits = 2 ** round(math.log2(target / (num_rows * num_kv_heads * block_m)))
    num_tiles = triton.cdiv(num_columns, _XPU_BLOCK_N)
    num_splits = min(max(splits, 8), max_splits, num_tiles)
    num_warps = warps if block_m > 4 else warps_small_m
    return _XPU_BLOCK_N, num_warps, num_tiles, num_splits


def qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    k_scale: float | None = None,
    v_scale: float | None = None,
    output_gate: torch.Tensor,
    positions: torch.Tensor | None = None,
    compress_ratio: int = 0,
    valid_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run sparse GQA directly over paged BF16, FP8-e4m3 or NVFP4 K/V caches.

    Q and K/V have matching BF16 or FP8-e4m3 dtypes. V is converted to BF16
    for the PV dot. An NVFP4 cache is uint8 with
    `nvfp4_kv_cache_full_dim(head_dim)` bytes per row (packed E2M1 data, then
    one E4M3 scale per 16 values, written by `qsa_nvfp4.qsa_store_nvfp4_cache`);
    it takes BF16 Q and no per-tensor scales.
    k_scale/v_scale are the layer's per-tensor dequant scales
    as host floats (e.g. layer._k_scale_float/_v_scale_float): k_scale is
    pre-multiplied into the softmax scale and v_scale becomes the kernel's
    output scale, so the kernel needs no device scale buffers.

    By default (`valid_counts is None`), `indices` holds `[rows, block_topk]`
    compressed block IDs (-1 padded, valid entries first) and `positions`
    holds each row's query position; the kernels attend those blocks' tokens
    plus the open group's causal tail (see qsa_indexer.qsa_selected_tokens).
    With `valid_counts`, `indices` instead holds
    `[rows, selection_width]` resolved physical rows of the supplied cache
    view, which split-K reads without the block table.
    """
    if q.ndim != 3 or k_cache.ndim != 4 or v_cache.shape != k_cache.shape:
        raise ValueError("QSA sparse attention received invalid Q/K/V shapes")
    if indices.ndim != 2 or indices.shape[0] != q.shape[0]:
        raise ValueError("QSA indices must have one row per query")
    if token_to_req.shape != (q.shape[0],) or block_table.ndim != 2:
        raise ValueError("QSA sparse attention metadata has invalid shapes")
    if not all(k_cache.shape[:3]) or not all(block_table.shape):
        raise ValueError("QSA sparse attention cache and block table must be nonempty")
    if valid_counts is None:
        if indices.shape[1] < 1:
            raise ValueError("QSA block IDs must have at least one column")
        if (
            positions is None
            or positions.shape != (q.shape[0],)
            or positions.dtype != torch.int64
        ):
            raise ValueError("QSA positions must be one int64 entry per query")
        if compress_ratio <= 0:
            raise ValueError("QSA block-ID attention requires compress_ratio > 0")
        assert q.device == positions.device and positions.stride(0) == 1
    elif valid_counts.shape != (q.shape[0],) or valid_counts.dtype != torch.int32:
        raise ValueError("QSA valid counts must be one int32 count per query")
    is_nvfp4 = k_cache.dtype == torch.uint8
    cache_dim = nvfp4_kv_cache_full_dim(q.shape[2]) if is_nvfp4 else q.shape[2]
    if k_cache.shape[3] != cache_dim or q.shape[1] % k_cache.shape[2]:
        raise ValueError("QSA sparse attention requires valid grouped-query heads")
    head_dim = q.shape[2]
    assert head_dim >= 16 and (head_dim & (head_dim - 1)) == 0
    assert k_cache.dtype == v_cache.dtype
    is_fp8 = k_cache.dtype == torch.float8_e4m3fn
    if is_nvfp4:
        assert q.dtype == torch.bfloat16
        assert k_scale is None and v_scale is None
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
    elif is_fp8:
        assert q.dtype == k_cache.dtype
        assert k_scale is not None and v_scale is not None
        # Host pre-multiply: fold the K dequant scale into the attention scale
        # and pass V's dequant scale as the kernel's output scale.
        softmax_scale = (head_dim**-0.5) * float(k_scale)
        output_scale = float(v_scale)
    else:
        assert q.dtype == k_cache.dtype == torch.bfloat16
        softmax_scale = head_dim**-0.5
        output_scale = 1.0
    assert indices.dtype == block_table.dtype == torch.int32
    assert token_to_req.dtype == torch.int32
    assert q.device == k_cache.device == v_cache.device
    assert q.device == indices.device == block_table.device
    assert q.device == token_to_req.device
    assert q.stride(2) == k_cache.stride(3) == v_cache.stride(3) == 1
    assert indices.stride(1) == block_table.stride(1) == 1
    assert token_to_req.stride(0) == 1

    if out is None:
        out = torch.empty(q.shape, dtype=torch.bfloat16, device=q.device)
    if out.shape != q.shape:
        raise ValueError("QSA sparse output must match its query")
    assert out.dtype == torch.bfloat16 and out.device == q.device
    assert out.stride(2) == 1
    assert output_gate.is_contiguous()
    output_gate_view = output_gate.view_as(q)
    if not q.shape[0]:
        return out

    return _qsa_sparse_paged_splitk(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        token_to_req,
        out,
        output_gate_view,
        softmax_scale,
        output_scale,
        positions=positions,
        compress_ratio=compress_ratio,
        valid_counts=valid_counts,
    )


# Lane-per-token DPAS kernel: one warp per program, K/V gathered with lanes = tokens so
# the
# DPAS B operand needs no SLM transpose.  HD_SPLIT programs per (row, kv head, split)
# each own HEAD_DIM/HD_SPLIT
# output columns (QK is recomputed in each).  Tuned on B60 for head_dim 256, group size
# <= 8.
_LANE_HD_SPLIT = 2
_LANE_BLOCK_N = 16
# Number of one-warp programs to keep in flight: rows * kv_heads * HD_SPLIT * splits.
# One wave of the hardware
# threads at 256 GRF (Arc Pro B60: 160 EU x 4 threads = 640) was best for 1..256 decode
# rows on TP1/TP2/TP4;
# fewer programs underfill the GPU, more cost merge traffic and a second wave.  The
# target probably scales with
# the EU count (not measured on B70).
_LANE_TARGET_PROGRAMS = 512
_LANE_MAX_SPLITS = 128
# fp8 KV: the e4m3 values are converted with integer bit operations (the part has no fp8
# hardware convert); the
# NaN codes 0x7F/0xFF decode to +-480 (a real KV cache never stores NaN).  Set False to
# use the shipped kernel and
# its NaN semantics.
_LANE_FP8 = True
# Rows from which the fp8 lane kernel is used (shipped kernel below).  Set from
# measurements, see the series README.
_LANE_FP8_MIN_ROWS = 1
# NVFP4 KV lane kernel.  At 1 decode row the shipped kernel is ~10% faster, so the lane
# kernel starts at 2 rows.
_LANE_NVFP4 = True
_LANE_NVFP4_MIN_ROWS = 2
# Pin grf_mode="256" on the shipped (non-lane) split-K launch, see _xpu_grf_kwargs.  Off
# by default.
_XPU_PIN_GRF = False


def _lane_config(
    num_rows: int, num_kv_heads: int, num_columns: int
) -> tuple[int, int, int, int]:
    """(block_n, hd_split, num_splits, num_warps) of the lane kernel.

    num_splits = _LANE_TARGET_PROGRAMS / (rows * kv_heads * HD_SPLIT) rounded to a power
    of two, in [1, 128].
    One split writes the output directly (no merge kernel, no fp32 partial workspace);
    this is the best choice
    from about 256 rows (decode) up to full prefill chunks.
    """
    want = _LANE_TARGET_PROGRAMS / (num_rows * num_kv_heads * _LANE_HD_SPLIT)
    num_splits = 1 if want <= 1.0 else 2 ** round(math.log2(want))
    num_tiles = triton.cdiv(num_columns, _LANE_BLOCK_N)
    return (
        _LANE_BLOCK_N,
        _LANE_HD_SPLIT,
        min(num_splits, _LANE_MAX_SPLITS, num_tiles),
        1,
    )


def _merge_num_warps(num_splits: int) -> int:
    """Merge kernel warps: 2 warps spill 170 / 457 fp32 slots at 64 / 128 splits (device
    time 2x-4x worse)."""
    if num_splits >= 128:
        return 16
    return 8 if num_splits >= 32 else 2


def _fp8_lane_aligned(k_cache):
    # the fp8 lane kernel reads K as int32 words (4 fp8 per word): base pointer and
    # block/token/head strides must be multiples of 4 bytes
    return k_cache.data_ptr() % 4 == 0 and all(s % 4 == 0 for s in k_cache.stride()[:3])


def _use_lane_kernel(q, k_cache, group_size):
    if q.shape[2] != 256 or group_size > 8:
        return False
    if k_cache.dtype == torch.bfloat16:
        return True
    if k_cache.dtype == torch.uint8:
        return _LANE_NVFP4 and q.shape[0] >= _LANE_NVFP4_MIN_ROWS
    return (
        _LANE_FP8
        and k_cache.dtype == torch.float8_e4m3fn
        and q.shape[0] >= _LANE_FP8_MIN_ROWS
        and _fp8_lane_aligned(k_cache)
    )


def _xpu_grf_kwargs(is_nvfp4: bool, num_rows: int) -> dict:
    """grf_mode of the shipped (non-lane) split-K launch
    (intel-xpu-backend-for-triton#9190).

    Compilers that keep a spilling 128-GRF build below their rebuild threshold run
    few-row decode up to 2.3x
    slower than at 256 GRF when the L2 cache is warm (fp8 1 row 71.7 -> 30.7 us on
    main), but 1.4x faster at
    128 GRF when the cache is cold, so the sign depends on the cache state: with a cold
    L2 the pin costs fp8 1 row
    0.87-0.89x and NVFP4 1 row 0.79x (3.9.1 nightly / main).  Which case real decode
    looks like is not settled by
    microbenchmarks, so the pin is off by default: measure end to end before enabling
    it.  NVFP4 with many rows
    (>= 64) and prefill is faster at the compiler default.  Stock 3.9.0 already builds
    these kernels at 256 GRF, so
    the pin is a no-op there.
    """
    if not _XPU_PIN_GRF:
        return {}
    return {} if is_nvfp4 and num_rows > 16 else {"grf_mode": "256"}


def _qsa_sparse_paged_splitk(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    output_gate_view: torch.Tensor,
    softmax_scale: float,
    output_scale: float,
    *,
    positions: torch.Tensor | None,
    compress_ratio: int,
    valid_counts: torch.Tensor | None,
) -> torch.Tensor:
    """The split-K kernel (and merge) at _select_config's config."""
    group_size = q.shape[1] // k_cache.shape[2]
    block_m = triton.next_power_of_2(group_size)
    physical_indices = valid_counts is not None
    if valid_counts is None:
        assert positions is not None
        positions_or_counts = positions
        block_topk = indices.shape[1]
        selection_width = qsa_selection_width(block_topk, compress_ratio)
    else:
        positions_or_counts = valid_counts
        block_topk = 0
        selection_width = indices.shape[1]
    is_nvfp4 = k_cache.dtype == torch.uint8
    lane_path = _use_lane_kernel(q, k_cache, group_size)
    if lane_path:
        block_n, hd_split, num_splits, partial_warps = _lane_config(
            q.shape[0], k_cache.shape[2], selection_width
        )
        num_tiles = triton.cdiv(selection_width, block_n)
        block_m = 8
    else:
        block_n, partial_warps, num_tiles, num_splits = _select_config(
            q.shape[0],
            k_cache.shape[2],
            block_m,
            selection_width,
            _cache_kind(k_cache.dtype),
        )

    # Split=1 writes output directly and compiles out all workspace accesses.
    if num_splits == 1:
        partial_output = out
        partial_lse = out
    else:
        # FP32 partials preserve accuracy when merging independently normalized
        # splits.
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=q.device
        )
        partial_lse = torch.empty(
            (num_splits, q.shape[0], q.shape[1]),
            dtype=torch.float32,
            device=q.device,
        )

    # Only overlap when a merge kernel follows; single-pass has no consumer to chain.
    use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
    partial_grid = (q.shape[0], k_cache.shape[2], num_splits)
    kernel = _qsa_sparse_paged_gqa_splitk_kernel
    extra = {}
    if lane_path:
        if k_cache.dtype == torch.uint8:
            kernel = _qsa_sparse_paged_gqa_splitk_lane_nvfp4_kernel
        elif k_cache.dtype == torch.float8_e4m3fn:
            kernel = _qsa_sparse_paged_gqa_splitk_lane_fp8_kernel
        else:
            kernel = _qsa_sparse_paged_gqa_splitk_lane_kernel
        partial_grid = (q.shape[0], k_cache.shape[2] * hd_split, num_splits)
        extra = dict(HD_SPLIT=hd_split)
        extra["grf_mode"] = (
            "256"  # the lane kernels are 1-warp, large-GRF builds (128 GRF was slower)
        )
    else:
        extra = _xpu_grf_kwargs(is_nvfp4, q.shape[0])
    kernel[partial_grid](
        q,
        k_cache,
        v_cache,
        indices,
        positions_or_counts,
        block_table,
        token_to_req,
        partial_output,
        partial_lse,
        out,
        softmax_scale,
        output_scale,
        output_gate_view,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        indices.stride(0),
        positions_or_counts.stride(0),
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        k_cache.shape[0],
        block_table.shape[0],
        TOPK=selection_width,
        BLOCK_TOPK=block_topk,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        NUM_TILES=num_tiles,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        PHYSICAL_BLOCK_STRIDE=k_cache.stride(0) // k_cache.stride(1)
        if physical_indices
        else 0,
        IS_NVFP4=is_nvfp4,
        NVFP4_SPLIT_DIMS=is_nvfp4 and block_m <= 4,
        num_warps=partial_warps,
        num_stages=2,
        launch_pdl=use_pdl,
        **extra,
    )
    if num_splits == 1:
        return out

    _qsa_merge_splitk_kernel[(q.shape[0], q.shape[1])](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        q.shape[0],
        HEAD_DIM=q.shape[2],
        NUM_QUERY_HEADS=q.shape[1],
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=_merge_num_warps(num_splits)
        if lane_path
        else (8 if num_splits >= 64 else 2),
        num_stages=1,
        launch_pdl=use_pdl,
    )
    return out


def warmup_qsa_sparse_paged_attention(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    *,
    num_query_heads: int,
    block_topk: int,
    compress_ratio: int,
    physical_indices: bool = False,
    is_nvfp4: bool = False,
) -> tuple[tuple[int | str, ...], ...]:
    """Warm the sparse attention split-K and merge kernels."""
    selection_width = qsa_selection_width(block_topk, compress_ratio)
    cache_dim = kv_cache.shape[-1] // 2
    key_cache, value_cache = kv_cache.transpose(1, 2).split(cache_dim, dim=-1)
    if is_nvfp4:
        # Inverse of nvfp4_kv_cache_full_dim (D/2 + D/16 bytes per row).
        head_dim, q_dtype = cache_dim * 16 // 9, torch.bfloat16
        cache_dtype = torch.uint8
    else:
        cache_dtype = (
            torch.float8_e4m3fn if kv_cache.dtype == torch.uint8 else key_cache.dtype
        )
        head_dim, q_dtype = cache_dim, cache_dtype
    cache_kind = _cache_kind(cache_dtype)
    num_kv_heads = key_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    block_m = triton.next_power_of_2(group_size)

    # Every config the dispatch can pick for this group size.  The lane kernels serve
    # every row count from
    # `lane_min_rows` up (see _use_lane_kernel); the shipped kernel serves the rest, and
    # everything when the lane
    # path does not apply (other head sizes, groups above 8, misaligned fp8 caches).
    lane_min_rows = None
    if head_dim == 256 and group_size <= 8:
        if cache_dtype == torch.bfloat16:
            lane_min_rows = 1
        elif (
            cache_dtype == torch.float8_e4m3fn
            and _LANE_FP8
            and _fp8_lane_aligned(key_cache)
        ):
            lane_min_rows = _LANE_FP8_MIN_ROWS
        elif cache_dtype == torch.uint8 and _LANE_NVFP4:
            lane_min_rows = _LANE_NVFP4_MIN_ROWS
    shipped_rows = range(1, 8193) if lane_min_rows is None else range(1, lane_min_rows)
    profiles = {
        (
            _select_config(
                num_rows, num_kv_heads, block_m, selection_width, cache_kind
            ),
            tuple(sorted(_xpu_grf_kwargs(is_nvfp4, num_rows).items())),
        )
        for num_rows in shipped_rows
    }
    lane_profiles = (
        set()
        if lane_min_rows is None
        else {
            _lane_config(num_rows, num_kv_heads, selection_width)
            for num_rows in range(lane_min_rows, 8193)
        }
    )

    # Preserve stride specialization. Batch and cache-pool sizes are runtime
    # bounds, so do_not_specialize lets warmup cover their different values.
    num_rows = 16
    num_requests = 16
    q_ptr = TritonWarmupTensor(q_dtype, shape=(num_rows, num_query_heads, head_dim))
    k_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(key_cache.shape),
        strides=tuple(key_cache.stride()),
    )
    v_cache_ptr = TritonWarmupTensor(
        cache_dtype,
        shape=tuple(value_cache.shape),
        strides=tuple(value_cache.stride()),
    )
    if physical_indices:
        indices_width = selection_width
        indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, indices_width))
        counts_or_positions_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows,))
    else:
        indices_width = block_topk
        indices_ptr = TritonWarmupTensor(torch.int32, shape=(num_rows, block_topk))
        counts_or_positions_ptr = TritonWarmupTensor(torch.int64, shape=(num_rows,))
    counts_stride = 1
    block_table_ptr = TritonWarmupTensor(
        block_table.dtype,
        shape=tuple(block_table.shape),
        strides=tuple(block_table.stride()),
    )
    token_to_req_ptr = TritonWarmupTensor(torch.int32)
    output_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    # The output gate is mandatory at runtime; warm the gated specialization.
    output_gate_ptr = TritonWarmupTensor(
        torch.bfloat16, shape=(num_rows, num_query_heads, head_dim)
    )
    head_stride = head_dim
    row_stride = num_query_heads * head_dim
    num_cache_blocks = kv_cache.shape[0]

    warmed: list[tuple[int | str, ...]] = []

    def warm_one(
        kernel,
        block_n,
        warps,
        num_tiles,
        num_splits,
        kernel_block_m,
        kernel_heads,
        merge_warps,
        extra,
    ):
        if num_splits == 1:
            partial_output_ptr = output_ptr
            partial_lse_ptr = output_ptr
        else:
            partial_output_ptr = TritonWarmupTensor(
                torch.float32,
                shape=(num_splits, num_rows, num_query_heads, head_dim),
            )
            partial_lse_ptr = TritonWarmupTensor(
                torch.float32, shape=(num_splits, num_rows, num_query_heads)
            )
        use_pdl = num_splits > 1 and current_platform.is_arch_support_pdl()
        kernel.warmup(
            q_ptr,
            k_cache_ptr,
            v_cache_ptr,
            indices_ptr,
            counts_or_positions_ptr,
            block_table_ptr,
            token_to_req_ptr,
            partial_output_ptr,
            partial_lse_ptr,
            output_ptr,
            1.0,
            1.0,
            output_gate_ptr,
            row_stride,
            head_stride,
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            indices_width,
            counts_stride,
            block_table.stride(0),
            row_stride,
            head_stride,
            row_stride,
            head_stride,
            num_rows,
            num_cache_blocks,
            num_requests,
            TOPK=selection_width,
            BLOCK_TOPK=0 if physical_indices else block_topk,
            COMPRESS_RATIO=0 if physical_indices else compress_ratio,
            PAGE_SIZE=key_cache.shape[1],
            PAGE_TABLE_WIDTH=block_table.shape[1],
            GROUP_SIZE=group_size,
            HEAD_DIM=head_dim,
            NUM_QUERY_HEADS=num_query_heads,
            NUM_SPLITS=num_splits,
            NUM_TILES=num_tiles,
            BLOCK_M=kernel_block_m,
            BLOCK_N=block_n,
            PHYSICAL_BLOCK_STRIDE=key_cache.stride(0) // key_cache.stride(1)
            if physical_indices
            else 0,
            IS_NVFP4=is_nvfp4,
            NVFP4_SPLIT_DIMS=is_nvfp4 and kernel_block_m <= 4,
            num_warps=warps,
            num_stages=2,
            launch_pdl=use_pdl,
            grid=(num_rows, kernel_heads, num_splits),
            **extra,
        )
        if num_splits > 1:
            _qsa_merge_splitk_kernel.warmup(
                partial_output_ptr,
                partial_lse_ptr,
                output_ptr,
                output_gate_ptr,
                row_stride,
                head_stride,
                row_stride,
                head_stride,
                num_rows,
                HEAD_DIM=head_dim,
                NUM_QUERY_HEADS=num_query_heads,
                NUM_SPLITS=num_splits,
                BLOCK_SPLITS=triton.next_power_of_2(num_splits),
                num_warps=merge_warps,
                num_stages=1,
                launch_pdl=use_pdl,
                grid=(num_rows, num_query_heads),
            )

    for (block_n, warps, num_tiles, num_splits), grf in sorted(profiles):
        warm_one(
            _qsa_sparse_paged_gqa_splitk_kernel,
            block_n,
            warps,
            num_tiles,
            num_splits,
            block_m,
            num_kv_heads,
            8 if num_splits >= 64 else 2,
            dict(grf),
        )
        warmed.append((block_n, num_splits, warps))
    if lane_profiles:
        lane_kernel = (
            _qsa_sparse_paged_gqa_splitk_lane_nvfp4_kernel
            if is_nvfp4
            else _qsa_sparse_paged_gqa_splitk_lane_fp8_kernel
            if cache_dtype == torch.float8_e4m3fn
            else _qsa_sparse_paged_gqa_splitk_lane_kernel
        )
        for block_n, hd_split, num_splits, warps in sorted(lane_profiles):
            warm_one(
                lane_kernel,
                block_n,
                warps,
                triton.cdiv(selection_width, block_n),
                num_splits,
                8,
                num_kv_heads * hd_split,
                _merge_num_warps(num_splits),
                dict(HD_SPLIT=hd_split, grf_mode="256"),
            )
            warmed.append(("lane", block_n, num_splits, hd_split))
    return tuple(warmed)


def qsa_store_cache_rows(
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """Store fixed-width rows in a QSA cache without boolean indexing."""
    if not cache.is_xpu or not HAS_TRITON:
        raise RuntimeError("QSA XPU cache stores require Triton")
    if cache.ndim != 4 or cache.shape[2] != 1:
        raise ValueError("QSA cache must be [pages, page_size, 1, width]")
    if not all(cache.shape):
        raise ValueError("QSA cache dimensions must be nonzero")
    if rows.ndim == 3:
        if rows.shape[1] != 1:
            raise ValueError("QSA cache rows must have one head")
        rows = rows[:, 0]
    if rows.shape != (slot_mapping.numel(), cache.shape[3]):
        raise ValueError("QSA cache rows and slots have incompatible shapes")
    if not rows.shape[0]:
        return
    _store_qsa_rows_kernel[(rows.shape[0],)](
        cache,
        slot_mapping,
        rows,
        cache.stride(0),
        cache.stride(1),
        cache.stride(3),
        rows.stride(0),
        rows.stride(1),
        rows.shape[0],
        cache.shape[0],
        PAGE_SIZE=cache.shape[1],
        WIDTH=cache.shape[3],
        BLOCK_D=triton.next_power_of_2(cache.shape[3]),
        # 1 row per program, <= 256 elements: 1 warp is 2x faster than 4 (Arc Pro B60,
        # bit-identical)
        num_warps=1,
    )


def qsa_compress_groups_with_ratio(
    raw_keys: torch.Tensor,  # this step's raw key rows [rows, 1, head_size]
    raw_positions: torch.Tensor,  # this step's positions [rows, 1, 3] int64
    compressor_state_cache: torch.Tensor,
    compressor_state_block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    query_start_loc: torch.Tensor,
    logical_positions: torch.Tensor,
    compressed_slots: torch.Tensor,
    compress_ratio: int,
    rope_cache: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool completed groups from the compressor-state ring and raw token rows."""
    if not raw_keys.is_xpu or not HAS_TRITON:
        raise RuntimeError("QSA XPU compression requires Triton")
    rows = token_to_req.numel()
    if compress_ratio <= 0:
        raise ValueError("QSA compression ratio must be positive")
    if raw_keys.ndim != 3 or raw_keys.shape[:2] != (rows, 1):
        raise ValueError("QSA raw keys must be [rows, 1, head_size]")
    if raw_positions.shape != (rows, 1, 3) or raw_positions.dtype != torch.int64:
        raise ValueError("QSA raw positions must be [rows, 1, 3] int64")
    if logical_positions.shape != (rows,) or compressed_slots.shape != (rows,):
        raise ValueError("QSA compression metadata must match token rows")
    if compressor_state_cache.ndim != 4 or compressor_state_cache.shape[2] != 1:
        raise ValueError("QSA compressor-state cache has an invalid shape")
    if (
        # The ring is wider than one group so speculative rows cannot alias
        # onto the committed keys of the group still being collected.
        compressor_state_cache.shape[1] < compress_ratio
        or compressor_state_cache.shape[3] != raw_keys.shape[2]
        or compressor_state_cache.dtype != raw_keys.dtype
    ):
        raise ValueError(
            "QSA compressor-state cache does not match the compression layout"
        )
    if (
        compressor_state_block_table.ndim != 2
        or compressor_state_block_table.shape[1] < 1
    ):
        raise ValueError(
            "QSA compressor-state block table must contain one block per request"
        )
    if query_start_loc.ndim != 1 or query_start_loc.shape[0] < 2:
        raise ValueError("QSA query starts must contain a terminal offset")
    num_requests = query_start_loc.shape[0] - 1
    if compressor_state_block_table.shape[0] < num_requests:
        raise ValueError("QSA compressor-state block table has too few request rows")
    if rope_cache is not None and (
        rope_cache.ndim != 4
        or rope_cache.shape[:3] != compressor_state_cache.shape[:3]
        or rope_cache.shape[3] != 3
        or rope_cache.dtype != torch.int64
    ):
        raise ValueError("QSA packed position view has an invalid shape or dtype")
    if rows and (
        not all(compressor_state_cache.shape)
        or not all(compressor_state_block_table.shape)
    ):
        raise ValueError("QSA compressor-state cache and block table must be nonempty")
    pooled = torch.empty(
        (rows, 1, raw_keys.shape[2]),
        dtype=raw_keys.dtype,
        device=raw_keys.device,
    )
    first_positions = torch.empty((rows, 3), dtype=torch.int64, device=raw_keys.device)
    if not rows:
        return pooled, first_positions
    if rope_cache is None:
        rope_cache = compressor_state_cache
        load_rope_positions = False
    else:
        load_rope_positions = True
    _compress_qsa_groups_kernel[(rows,)](
        raw_keys,
        raw_positions,
        compressor_state_cache,
        rope_cache,
        compressor_state_block_table,
        token_to_req,
        query_start_loc,
        logical_positions,
        compressed_slots,
        pooled,
        first_positions,
        raw_keys.stride(0),
        raw_keys.stride(2),
        raw_positions.stride(0),
        raw_positions.stride(2),
        compressor_state_cache.stride(0),
        compressor_state_cache.stride(1),
        compressor_state_cache.stride(3),
        rope_cache.stride(0),
        rope_cache.stride(1),
        rope_cache.stride(3),
        compressor_state_block_table.stride(0),
        pooled.stride(0),
        pooled.stride(2),
        first_positions.stride(0),
        first_positions.stride(1),
        rows,
        compressor_state_cache.shape[0],
        num_requests,
        COMPRESSOR_STATE_SIZE=compressor_state_cache.shape[1],
        COMPRESS_RATIO=compress_ratio,
        HEAD_DIM=raw_keys.shape[2],
        LOAD_ROPE_POSITIONS=load_rope_positions,
        BLOCK_D=triton.next_power_of_2(raw_keys.shape[2]),
        num_warps=4,
    )
    return pooled, first_positions


__all__ = [
    "qsa_compress_groups_with_ratio",
    "qsa_sparse_paged_attention",
    "qsa_store_cache_rows",
    "warmup_qsa_sparse_paged_attention",
]
