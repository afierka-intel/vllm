# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA sparse prefill attention over per-tile unions of selected blocks.

Consecutive prefill rows of one request select mostly the same compressed
blocks. Rows are grouped into tiles of ROWS_PER_TILE consecutive positions;
each tile gathers the union of its rows' blocks (plus their open groups) once
and masks the scores per row, instead of gathering every row's selection
separately. Partials are merged by the split-K merge kernel of `qsa.py`.
"""

import torch

from vllm.triton_utils import tl, triton

from .qsa import _maybe_dequant, _qsa_merge_splitk_kernel

# Selection bits of row r are bit r, open-group bits bit TAIL_SHIFT + r.
_TAIL_SHIFT = 16


@triton.jit(do_not_specialize=["num_union_blocks"])
def _qsa_union_mark_kernel(
    indices_ptr,
    positions_ptr,
    tile_of_row_ptr,
    tile_row0_ptr,
    bits_ptr,
    stride_indices_row,
    num_union_blocks,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
    COMPRESS_RATIO: tl.constexpr,
    TAIL_SHIFT: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    tile = tl.load(tile_of_row_ptr + row)
    bit = tl.load(tile_row0_ptr + tile)
    bit = row - bit
    seq_len = tl.maximum(tl.load(positions_ptr + row).to(tl.int32) + 1, 0)
    visible = seq_len // COMPRESS_RATIO
    count = tl.minimum(visible, BLOCK_TOPK)
    offsets = tl.arange(0, BLOCK_K)
    blocks = tl.load(
        indices_ptr + row * stride_indices_row + offsets,
        mask=offsets < count,
        other=-1,
    )
    tile_bits = bits_ptr + tile.to(tl.int64) * num_union_blocks
    tl.atomic_or(
        tile_bits + blocks,
        tl.full((BLOCK_K,), 1, tl.int32) << bit,
        mask=(blocks >= 0) & (blocks < num_union_blocks),
        sem="relaxed",
    )
    has_tail = (seq_len % COMPRESS_RATIO > 0) & (visible < num_union_blocks)
    tl.atomic_or(
        tile_bits + visible, 1 << (TAIL_SHIFT + bit), mask=has_tail, sem="relaxed"
    )


@triton.jit(do_not_specialize=["num_union_blocks"])
def _qsa_union_compact_kernel(
    bits_ptr,
    union_blocks_ptr,
    union_bits_ptr,
    union_count_ptr,
    num_union_blocks,
    CHUNK: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    base = tile.to(tl.int64) * num_union_blocks
    count = 0
    for start in range(0, num_union_blocks, CHUNK):
        blocks = start + tl.arange(0, CHUNK)
        bits = tl.load(
            bits_ptr + base + blocks, mask=blocks < num_union_blocks, other=0
        )
        present = (bits != 0).to(tl.int32)
        slots = count + tl.cumsum(present, axis=0) - 1
        tl.store(union_blocks_ptr + base + slots, blocks, mask=present != 0)
        tl.store(union_bits_ptr + base + slots, bits, mask=present != 0)
        count += tl.sum(present, axis=0)
    tl.store(union_count_ptr + tile, count)


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "num_requests",
        "num_cache_blocks",
        "num_union_blocks",
    ]
)
def _qsa_union_splitk_kernel(
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    positions_ptr,
    block_table_ptr,
    token_to_req_ptr,
    tile_row0_ptr,
    tile_rows_ptr,
    union_blocks_ptr,
    union_bits_ptr,
    union_count_ptr,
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
    stride_table_req,
    stride_output_row,
    stride_output_head,
    stride_output_gate_row,
    stride_output_gate_head,
    num_rows,
    num_cache_blocks,
    num_requests,
    num_union_blocks,
    COMPRESS_RATIO: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    NUM_QUERY_HEADS: tl.constexpr,
    NUM_SPLITS: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_N: tl.constexpr,
    TAIL_SHIFT: tl.constexpr,
) -> None:
    tile = tl.program_id(0)
    kv_head = tl.program_id(1)
    split_id = tl.program_id(2)
    tile_rows = tl.load(tile_rows_ptr + tile)
    if tile_rows == 0:
        return
    row0 = tl.load(tile_row0_ptr + tile)
    request = tl.load(token_to_req_ptr + row0)
    valid_request = (request >= 0) & (request < num_requests)
    safe_request = tl.minimum(tl.maximum(request, 0), num_requests - 1)

    BLOCK_M: tl.constexpr = ROWS_PER_TILE * BLOCK_G
    m_offsets = tl.arange(0, BLOCK_M)
    tile_row = m_offsets // BLOCK_G
    head = m_offsets % BLOCK_G
    m_valid = (tile_row < tile_rows) & (head < GROUP_SIZE)
    rows = row0 + tl.minimum(tile_row, tile_rows - 1)
    first_head = kv_head * GROUP_SIZE
    dim_offsets = tl.arange(0, HEAD_DIM)
    column_offsets = tl.arange(0, BLOCK_N)

    tail_count = tl.maximum(tl.load(positions_ptr + rows).to(tl.int32) + 1, 0)
    tail_count = tail_count % COMPRESS_RATIO
    query = tl.load(
        q_ptr
        + rows[:, None] * stride_q_row
        + (first_head + head[:, None]) * stride_q_head
        + dim_offsets[None, :],
        mask=m_valid[:, None],
        other=0.0,
    )
    max_value = tl.full((BLOCK_M,), -1.0e20, dtype=tl.float32)
    normalizer = tl.zeros((BLOCK_M,), dtype=tl.float32)
    accumulator = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    score_scale = softmax_scale * 1.4426950408889634

    union_base = tile.to(tl.int64) * num_union_blocks
    union_count = tl.load(union_count_ptr + tile)
    num_tiles = tl.cdiv(union_count * COMPRESS_RATIO, BLOCK_N)
    for column_tile in range(split_id, num_tiles, NUM_SPLITS):
        columns = column_tile * BLOCK_N + column_offsets
        union_slot = columns // COMPRESS_RATIO
        in_union = union_slot < union_count
        block = tl.load(union_blocks_ptr + union_base + union_slot, mask=in_union)
        bits = tl.load(union_bits_ptr + union_base + union_slot, mask=in_union)
        group_offset = columns % COMPRESS_RATIO
        token = block * COMPRESS_RATIO + group_offset
        selected_page = token // PAGE_SIZE
        page_offset = token % PAGE_SIZE
        valid = in_union & valid_request & (selected_page < PAGE_TABLE_WIDTH)
        physical_page = tl.load(
            block_table_ptr
            + safe_request * stride_table_req
            + tl.minimum(selected_page, PAGE_TABLE_WIDTH - 1),
            mask=valid,
            other=-1,
        )
        valid &= (physical_page >= 0) & (physical_page < num_cache_blocks)
        safe_page = tl.maximum(physical_page, 0).to(tl.int64)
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
        scores = tl.dot(query, keys) * score_scale
        selected = (bits[None, :] >> tile_row[:, None]) & 1
        tail = (bits[None, :] >> (TAIL_SHIFT + tile_row[:, None])) & 1
        attend = (selected != 0) | (
            (tail != 0) & (group_offset[None, :] < tail_count[:, None])
        )
        attend &= valid[None, :] & m_valid[:, None]
        scores = tl.where(attend, scores, -1.0e20)
        next_max = tl.maximum(max_value, tl.max(scores, axis=1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.where(attend, tl.math.exp2(scores - next_max[:, None]), 0.0)
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, acc=accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, axis=1)
        max_value = next_max

    has_values = normalizer > 0
    inv_normalizer = output_scale / tl.maximum(normalizer, 1.0e-20)
    normalized_output = tl.where(
        has_values[:, None], accumulator * inv_normalizer[:, None], 0.0
    )
    output_mask = m_valid[:, None]
    if NUM_SPLITS == 1:
        normalized_output = normalized_output.to(output_ptr.dtype.element_ty)
        output_gate = tl.load(
            output_gate_ptr
            + rows[:, None] * stride_output_gate_row
            + (first_head + head[:, None]) * stride_output_gate_head
            + dim_offsets[None, :],
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        normalized_output = normalized_output.to(tl.float32) * tl.sigmoid(output_gate)
        tl.store(
            output_ptr
            + rows[:, None] * stride_output_row
            + (first_head + head[:, None]) * stride_output_head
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
        partial_rows = (split_id * num_rows + rows).to(tl.int64)
        partial_heads = partial_rows * NUM_QUERY_HEADS + first_head + head
        tl.store(
            partial_output_ptr
            + partial_heads[:, None] * HEAD_DIM
            + dim_offsets[None, :],
            normalized_output,
            mask=output_mask,
        )
        tl.store(partial_lse_ptr + partial_heads, partial_lse, mask=m_valid)


def _union_tiles(
    positions: torch.Tensor,
    token_to_req: torch.Tensor,
    rows_per_tile: int,
    max_tiles: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Tile of each row and each tile's first row and row count.

    A tile is a run of rows of one request whose positions share
    `position // rows_per_tile`; unused tiles have no rows.
    """
    num_rows = positions.shape[0]
    key = token_to_req.to(torch.int64) * (1 << 40) + positions // rows_per_tile
    starts = torch.ones(num_rows, dtype=torch.int32, device=positions.device)
    starts[1:] = key[1:] != key[:-1]
    tile_of_row = (starts.cumsum(0, dtype=torch.int32) - 1).clamp_(max=max_tiles - 1)
    row_ids = torch.arange(num_rows, dtype=torch.int32, device=positions.device)
    tile_row0 = torch.full(
        (max_tiles,), num_rows, dtype=torch.int32, device=positions.device
    ).scatter_reduce_(0, tile_of_row.long(), row_ids, "amin")
    tile_rows = torch.zeros(
        max_tiles, dtype=torch.int32, device=positions.device
    ).scatter_add_(0, tile_of_row.long(), torch.ones_like(row_ids))
    return tile_of_row, tile_row0, tile_rows


def qsa_sparse_paged_union(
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
    positions: torch.Tensor,
    compress_ratio: int,
    rows_per_tile: int = 4,
    block_n: int = 16,
    num_warps: int = 8,
    num_splits: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Block-ID QSA attention (BF16/FP8 cache) over per-tile block unions.

    Rows of a request must have consecutive positions (prefill chunks). The
    default launch config was measured on Arc Pro B70 at Qwen4 TP2 heads.
    """
    assert 1 <= rows_per_tile <= _TAIL_SHIFT
    num_rows, num_query_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[2]
    group_size = num_query_heads // num_kv_heads
    page_size = k_cache.shape[1]
    num_union_blocks = triton.cdiv(block_table.shape[1] * page_size, compress_ratio)
    max_tiles = min(
        num_rows, triton.cdiv(num_rows, rows_per_tile) + 2 * (block_table.shape[0] + 1)
    )
    device = q.device
    tile_of_row, tile_row0, tile_rows = _union_tiles(
        positions, token_to_req, rows_per_tile, max_tiles
    )
    bits = torch.zeros((max_tiles, num_union_blocks), dtype=torch.int32, device=device)
    block_topk = indices.shape[1]
    _qsa_union_mark_kernel[(num_rows,)](
        indices,
        positions,
        tile_of_row,
        tile_row0,
        bits,
        indices.stride(0),
        num_union_blocks,
        BLOCK_TOPK=block_topk,
        BLOCK_K=triton.next_power_of_2(block_topk),
        COMPRESS_RATIO=compress_ratio,
        TAIL_SHIFT=_TAIL_SHIFT,
        num_warps=4,
    )
    union_blocks = torch.empty_like(bits)
    union_bits = torch.empty_like(bits)
    union_count = torch.empty(max_tiles, dtype=torch.int32, device=device)
    _qsa_union_compact_kernel[(max_tiles,)](
        bits,
        union_blocks,
        union_bits,
        union_count,
        num_union_blocks,
        CHUNK=1024,
        num_warps=4,
    )

    if num_splits == 1:
        partial_output = partial_lse = out
    else:
        partial_output = torch.empty(
            (num_splits, *q.shape), dtype=torch.float32, device=device
        )
        partial_lse = torch.empty(
            (num_splits, num_rows, num_query_heads), dtype=torch.float32, device=device
        )
    _qsa_union_splitk_kernel[(max_tiles, num_kv_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        positions,
        block_table,
        token_to_req,
        tile_row0,
        tile_rows,
        union_blocks,
        union_bits,
        union_count,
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
        block_table.stride(0),
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        num_rows,
        k_cache.shape[0],
        block_table.shape[0],
        num_union_blocks,
        COMPRESS_RATIO=compress_ratio,
        PAGE_SIZE=page_size,
        PAGE_TABLE_WIDTH=block_table.shape[1],
        GROUP_SIZE=group_size,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_query_heads,
        NUM_SPLITS=num_splits,
        ROWS_PER_TILE=rows_per_tile,
        BLOCK_G=triton.next_power_of_2(group_size),
        BLOCK_N=block_n,
        TAIL_SHIFT=_TAIL_SHIFT,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if num_splits == 1:
        return out
    _qsa_merge_splitk_kernel[(num_rows, num_query_heads)](
        partial_output,
        partial_lse,
        out,
        output_gate_view,
        out.stride(0),
        out.stride(1),
        output_gate_view.stride(0),
        output_gate_view.stride(1),
        num_rows,
        HEAD_DIM=head_dim,
        NUM_QUERY_HEADS=num_query_heads,
        NUM_SPLITS=num_splits,
        BLOCK_SPLITS=triton.next_power_of_2(num_splits),
        num_warps=2,
        num_stages=1,
    )
    return out
