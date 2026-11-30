# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Torch references, the platform gate and the tiny config of the Flint XPU
tests. The references are kept here rather than imported from the CUDA tests
in `tests/models/flint/`, whose modules skip themselves off SM100."""

import json
from typing import Any

import pytest
import torch

from vllm.platforms import current_platform

DEVICE = "xpu"

requires_xpu = pytest.mark.skipif(not current_platform.is_xpu(), reason="Flint XPU")

# Real Flint dimensions (RecursiveSI/flint config.json).
HIDDEN = 2048
HEAD_DIM = 128
NUM_HEADS = 32
NUM_KV_HEADS = 4
EPS = 1e-6
ROPE_THETA = 10000.0

# Six layers cover every Flint layer type: dense + full/NoPE (0, 1),
# MoE + sliding/RoPE (2-4), MoE + full/NoPE (5). The window is shorter than
# the test prompts, so sliding layers drop keys.
TINY_CONFIG: dict[str, Any] = {
    "architectures": ["FlintForCausalLM"],
    "model_type": "flint",
    "torch_dtype": "bfloat16",
    "vocab_size": 1024,
    "hidden_size": 512,
    "intermediate_size": 768,
    "num_hidden_layers": 6,
    "num_attention_heads": 8,
    "num_key_value_heads": 2,
    "head_dim": HEAD_DIM,
    "max_position_embeddings": 4096,
    "rms_norm_eps": EPS,
    "rope_theta": ROPE_THETA,
    "sliding_window": 33,
    "use_sliding_window": True,
    "layer_types": [
        "full_attention",
        "full_attention",
        "sliding_attention",
        "sliding_attention",
        "sliding_attention",
        "full_attention",
    ],
    "no_rope_layer_indices": [0, 1, 5],
    "mlp_only_layers": [0, 1],
    "num_experts": 16,
    "num_experts_per_tok": 6,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 128,
    "norm_topk_prob": True,
    "router_score_function": "sigmoid",
    "softmax_type": "learnable",
    "tie_word_embeddings": False,
    "bos_token_id": 1,
    "eos_token_id": 2,
    "pad_token_id": 0,
}


def write_config(path, config: dict[str, Any]) -> str:
    """Write `config` as the `config.json` of model directory `path`."""
    (path / "config.json").write_text(json.dumps(config))
    return str(path)


def assert_bf16_ulp(actual: torch.Tensor, expected: torch.Tensor, ulps: int = 1):
    """`actual` and `expected` (bf16) differ by at most `ulps` bf16 units in
    the last place: the kernels and the references round once, from fp32 values
    that differ only in the last fp32 bits (`rsqrt`, summation order)."""
    assert actual.dtype == expected.dtype == torch.bfloat16
    assert actual.shape == expected.shape
    a = actual.view(torch.int16).to(torch.int32)
    e = expected.view(torch.int16).to(torch.int32)
    # Order bf16 bit patterns monotonically (sign-magnitude -> two's complement).
    a = torch.where(a < 0, -32768 - a, a)
    e = torch.where(e < 0, -32768 - e, e)
    diff = (a - e).abs()
    assert int(diff.max()) <= ulps, (
        f"max {int(diff.max())} ulp, {int((diff > ulps).sum())} of {diff.numel()}"
    )


def ref_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """`bf16(x * rsqrt(mean(x^2) + eps) * w)` in fp32."""
    xf = x.float()
    rs = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (xf * rs * w.float()).bfloat16()


def ref_fused_add_rms_norm(x, residual, w, eps: float = EPS):
    """`(rms_norm(x + residual) from the unrounded sum, bf16(x + residual))`."""
    s = x.float() + residual.float()
    rs = torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + eps)
    return (s * rs * w.float()).bfloat16(), s.bfloat16()


def ref_silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    g, u = x[:, :d].float(), x[:, d:].float()
    return (g / (1.0 + torch.exp(-g)) * u).bfloat16()


def rope_cos_sin(max_pos: int, head_dim: int = HEAD_DIM) -> torch.Tensor:
    """[max_pos, D] fp32 `cos | sin` table of NeoX RoPE (theta 1e4), as
    `get_rope(..., dtype=torch.float32)` builds it."""
    inv_freq = 1.0 / (
        ROPE_THETA ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32), inv_freq)
    return torch.cat([freqs.cos(), freqs.sin()], dim=-1)


def ref_qk_norm_rope(x, w, positions, cos_sin, eps: float = EPS):
    """Per-head RMSNorm (rounded to bf16) then NeoX RoPE in fp32 from the fp32
    table, rounded to bf16. `x` [T, H, D]; no RoPE if `cos_sin` is None."""
    n = ref_rms_norm(x, w, eps).float()
    if cos_sin is None:
        return n.bfloat16()
    half = x.shape[-1] // 2
    cs = cos_sin[positions.long()]
    cos, sin = cs[:, None, :half], cs[:, None, half:]
    n1, n2 = n[..., :half], n[..., half:]
    return torch.cat([n1 * cos - n2 * sin, n2 * cos + n1 * sin], dim=-1).bfloat16()


def assert_rope_close(actual, expected, x, w, eps: float = EPS):
    """RoPE output vs `ref_qk_norm_rope`. The normalized inputs may differ by
    1 bf16 ulp (`rsqrt`, as `assert_bf16_ulp` allows for the norm), and RoPE
    mixes each element with its partner, so the bound scales with the pair's
    magnitude: `|a - e| <= 2^-7 * (|n1| + |n2|) + 2^-8 * |e|`."""
    n = ref_rms_norm(x, w, eps).float()
    half = x.shape[-1] // 2
    pair = n[..., :half].abs() + n[..., half:].abs()
    bound = 2.0**-7 * torch.cat([pair, pair], dim=-1) + 2.0**-8 * expected.float().abs()
    err = (actual.float() - expected.float()).abs()
    assert (err <= bound).all(), (
        f"{int((err > bound).sum())} of {err.numel()} elements, "
        f"max excess {float((err - bound).max()):.3e}"
    )
