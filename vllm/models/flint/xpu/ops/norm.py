# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU copy of `vllm/models/flint/ops/norm.py` (upstream `607c592b7a`, file
last changed in `9b9bd049a7`): Flint's RMSNorm, fused residual-add RMSNorm and
SiLU-and-mul.

Numerics are those of the source, everything in fp32 with one output
rounding:

- `rms_norm`: `bf16(x * rsqrt(mean(x^2) + eps) * w)`.
- `fused_add_rms_norm`: `s = x + residual` in fp32,
  `residual_out = bf16(s)`, `out = bf16(s * rsqrt(mean(s^2) + eps) * w)`
  from the unrounded `s`.
- `silu_and_mul`: `bf16(g / (1 + exp(-g)) * u)` (libdevice `exp`, IEEE
  division).

Adapted for XPU:

- `rsqrt` is `tl.math.rsqrt`; the source uses the PTX `rsqrt.approx.ftz.f32`,
  which Intel's Triton backend cannot compile.
- `silu_and_mul` masks the tail of the last column block, so any width runs.
  The source requires `d % min(d, 1024) == 0`, which the tensor-parallel
  shards of the dense MLP (6144 / 4 = 1536) violate; see
  https://github.com/vllm-project/vllm/pull/63986.
- Both kernels have a tensor-descriptor path (`USE_TD`, per RFC
  https://github.com/vllm-project/vllm/issues/42545) next to the pointer
  path, taken where `use_tensor_descriptor()` holds (on for XPU) and the
  operands can back a descriptor. Both paths compute the same values in the
  same order. The launch configuration is the source's (one row per program);
  wider row tiles measured slower on B60 and B70, so it is not tuned.
"""

import torch
from torch import nn

from vllm.triton_utils import tl, tldevice, triton

from .platform import use_kernel_td


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    n_rows,
    x_stride,
    eps,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    USE_TD: tl.constexpr,
):
    pid = tl.program_id(0)  # int32 descriptor coordinate
    row = pid.to(tl.int64)  # pointer offsets
    cols = tl.arange(0, BLOCK_H)
    mask = cols < H
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if USE_TD:
        # BLOCK_H == H (checked by the launcher): the row is one [1, H] tile,
        # reduced along axis 1 (no reshape, which would convert the layout).
        x_desc = tl.make_tensor_descriptor(
            x_ptr, shape=[n_rows, H], strides=[x_stride, 1], block_shape=[1, H]
        )
        out_desc = tl.make_tensor_descriptor(
            out_ptr, shape=[n_rows, H], strides=[H, 1], block_shape=[1, H]
        )
        s2 = x_desc.load([pid, 0]).to(tl.float32)
        if HAS_RESIDUAL:
            res_desc = tl.make_tensor_descriptor(
                res_ptr, shape=[n_rows, H], strides=[H, 1], block_shape=[1, H]
            )
            res_out_desc = tl.make_tensor_descriptor(
                res_out_ptr, shape=[n_rows, H], strides=[H, 1], block_shape=[1, H]
            )
            s2 += res_desc.load([pid, 0]).to(tl.float32)
            res_out_desc.store([pid, 0], s2.to(tl.bfloat16))
        rs2 = tl.math.rsqrt(tl.sum(s2 * s2, axis=1) / H + eps)[:, None]
        out_desc.store([pid, 0], (s2 * rs2 * w[None, :]).to(tl.bfloat16))
    else:
        s = tl.load(x_ptr + row * x_stride + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            s += tl.load(res_ptr + row * H + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(res_out_ptr + row * H + cols, s.to(tl.bfloat16), mask=mask)
        rs = tl.math.rsqrt(tl.sum(s * s, axis=0) / H + eps)
        tl.store(out_ptr + row * H + cols, (s * rs * w).to(tl.bfloat16), mask=mask)


def _launch_norm(x, residual, weight, eps, out, use_td: bool | None = None):
    """`use_td` overrides the path choice (tests only)."""
    m, h = x.shape
    assert x.dtype == torch.bfloat16 and x.stride(-1) == 1
    assert weight.shape == (h,)
    if m == 0:
        return
    block_h = triton.next_power_of_2(h)
    if use_td is None:
        use_td = use_kernel_td(x, residual, out)
    _rms_norm_kernel[(m,)](
        x,
        x if residual is None else residual,
        weight,
        out,
        residual,
        m,
        x.stride(0),
        eps,
        H=h,
        BLOCK_H=block_h,
        HAS_RESIDUAL=residual is not None,
        USE_TD=use_td and block_h == h,
        num_warps=4,
    )


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    _launch_norm(x, None, weight, eps, out)
    return out


def fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """In place: `residual = bf16(x + residual)`, `x = rms_norm(x +
    residual)`; returns `(x, residual)`."""
    assert residual.shape == x.shape and residual.is_contiguous()
    assert x.is_contiguous()
    _launch_norm(x, residual, weight, eps, x)
    return x, residual


@triton.jit(do_not_specialize=["n_rows"])
def _silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    x_stride,
    D: tl.constexpr,
    BD: tl.constexpr,
    USE_TD: tl.constexpr,
):
    pid = tl.program_id(0)  # int32 descriptor coordinate
    row = pid.to(tl.int64)  # pointer offsets
    col0 = tl.program_id(1) * BD
    if USE_TD:
        # Columns past D read 0 and are not stored.
        g_desc = tl.make_tensor_descriptor(
            x_ptr, shape=[n_rows, D], strides=[x_stride, 1], block_shape=[1, BD]
        )
        u_desc = tl.make_tensor_descriptor(
            x_ptr + D, shape=[n_rows, D], strides=[x_stride, 1], block_shape=[1, BD]
        )
        out_desc = tl.make_tensor_descriptor(
            out_ptr, shape=[n_rows, D], strides=[D, 1], block_shape=[1, BD]
        )
        g = g_desc.load([pid, col0]).to(tl.float32)
        u = u_desc.load([pid, col0]).to(tl.float32)
        silu = tl.math.div_rn(g, 1.0 + tldevice.exp(-g))
        out_desc.store([pid, col0], (silu * u).to(tl.bfloat16))
    else:
        offs = col0 + tl.arange(0, BD)
        mask = offs < D
        x_row = x_ptr + row * x_stride
        g = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(x_row + D + offs, mask=mask, other=0.0).to(tl.float32)
        silu = tl.math.div_rn(g, 1.0 + tldevice.exp(-g))
        tl.store(out_ptr + row * D + offs, (silu * u).to(tl.bfloat16), mask=mask)


def silu_and_mul(x: torch.Tensor, use_td: bool | None = None) -> torch.Tensor:
    """`silu(x[:, :D]) * x[:, D:]` for `x` [M, 2D]. `use_td` overrides the
    path choice (tests only)."""
    m, d2 = x.shape
    d = d2 // 2
    assert x.dtype == torch.bfloat16 and x.stride(-1) == 1 and d2 == 2 * d
    out = torch.empty(m, d, dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    if use_td is None:
        use_td = use_kernel_td(x[:, :d], x[:, d:], out)
    bd = min(triton.next_power_of_2(d), 1024)
    _silu_and_mul_kernel[(m, triton.cdiv(d, bd))](
        x, out, m, x.stride(0), D=d, BD=bd, USE_TD=use_td, num_warps=4
    )
    return out


class RMSNorm(nn.Module):
    """Holds a norm `weight`; `rms_norm(x)`, or with a residual
    `fused_add_rms_norm(x, residual)`."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return rms_norm(x, self.weight, self.variance_epsilon)
        return fused_add_rms_norm(x, residual, self.weight, self.variance_epsilon)
