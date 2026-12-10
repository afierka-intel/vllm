# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The XPU QSA union-tile prefill kernel matches the dense reference and the
split-K kernel."""

import pytest
import torch

from tests.models.qwen4_exp.test_qsa_xpu import (
    _COMPRESS_RATIO,
    _HEAD_DIM,
    FP8,
    PAGES,
    _attention_metadata,
    _qsa_sparse_paged_attention_reference,
)
from vllm.models.qwen4_exp.xpu.ops import qsa as qsa_ops
from vllm.models.qwen4_exp.xpu.ops import qsa_union
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu() or not HAS_TRITON,
    reason="XPU QSA kernels require XPU and Triton",
)

DEVICE = "xpu"
# Prefill selections dumped from Qwen4 serving (prototype only).


def _union(
    q,
    k_cache,
    v_cache,
    block_ids,
    block_table,
    token_to_req,
    positions,
    output_gate,
    k_scale,
    v_scale,
    rows_per_tile,
    num_splits,
):
    out = torch.full(q.shape, torch.nan, device=DEVICE, dtype=torch.bfloat16)
    qsa_union.qsa_sparse_paged_union(
        q,
        k_cache,
        v_cache,
        block_ids,
        block_table,
        token_to_req,
        out,
        output_gate,
        _HEAD_DIM**-0.5 * k_scale,
        v_scale,
        positions=positions,
        compress_ratio=_COMPRESS_RATIO,
        rows_per_tile=rows_per_tile,
        num_splits=num_splits,
    )
    return out


def _shipped(
    q,
    k_cache,
    v_cache,
    block_ids,
    block_table,
    token_to_req,
    positions,
    output_gate,
    scales,
    prefill=False,
):
    out = torch.full(q.shape, torch.nan, device=DEVICE, dtype=torch.bfloat16)
    qsa_ops.qsa_sparse_paged_attention(
        q,
        k_cache,
        v_cache,
        block_ids,
        block_table,
        token_to_req,
        out=out,
        output_gate=output_gate,
        positions=positions,
        compress_ratio=_COMPRESS_RATIO,
        prefill=prefill,
        **scales,
    )
    return out


@pytest.mark.parametrize("rows_per_tile", [4, 8])
@pytest.mark.parametrize("num_splits", [1, 4])
@pytest.mark.parametrize(
    ("num_rows", "num_query_heads", "num_kv_heads", "num_requests", "kv"),
    [
        (300, 8, 1, 3, "bf16"),
        (200, 16, 2, 5, "bf16"),
        (200, 8, 1, 4, "fp8"),
    ],
)
def test_qsa_union_matches_reference(
    num_rows,
    num_query_heads,
    num_kv_heads,
    num_requests,
    kv,
    rows_per_tile,
    num_splits,
) -> None:
    """Multi-request prefill rows (tiles straddle requests and open groups,
    short requests select every visible block) match the dense reference."""
    torch.manual_seed(3)
    page_size = PAGES["bf16_tp2"]
    block_table, token_to_req, block_ids, positions, logical = _attention_metadata(
        num_rows, num_requests, page_size
    )
    q = torch.randn(
        num_rows, num_query_heads, _HEAD_DIM, device=DEVICE, dtype=torch.bfloat16
    )
    output_gate = torch.randn_like(q)
    kv_cache = torch.randn(
        block_table.numel(),
        page_size,
        num_kv_heads,
        2 * _HEAD_DIM,
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    k_cache, v_cache = kv_cache.split(_HEAD_DIM, dim=-1)
    k_scale, v_scale = (0.5, 2.0) if kv == "fp8" else (1.0, 1.0)
    if kv == "fp8":
        q = q.to(FP8)
        k_cache = (k_cache / k_scale).to(FP8)
        v_cache = (v_cache / v_scale).to(FP8)
    actual = _union(
        q,
        k_cache,
        v_cache,
        block_ids,
        block_table,
        token_to_req,
        positions,
        output_gate,
        k_scale,
        v_scale,
        rows_per_tile,
        num_splits,
    )
    expected = _qsa_sparse_paged_attention_reference(
        q,
        k_cache,
        v_cache,
        logical,
        block_table,
        token_to_req,
        _HEAD_DIM**-0.5,
        k_scale=k_scale,
        v_scale=v_scale,
    ) * torch.sigmoid(output_gate)
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    scales = dict(k_scale=k_scale, v_scale=v_scale) if kv == "fp8" else {}
    shipped = _shipped(
        q,
        k_cache,
        v_cache,
        block_ids,
        block_table,
        token_to_req,
        positions,
        output_gate,
        scales,
    )
    torch.testing.assert_close(actual, shipped, rtol=2e-2, atol=2e-2)
