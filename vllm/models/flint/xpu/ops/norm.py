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
- Both kernels process `BLOCK_M` rows per program and have a
  tensor-descriptor path (`USE_TD`) next to the pointer path, with the tile
  and warps autotuned (`platform.py`). The fixed launch (one row per program,
  the source's configuration) is the first config of each list.
"""

import functools

import torch
from torch import nn

from vllm.triton_utils import tl, tldevice, triton

from .platform import token_bucket, use_kernel_autotune, use_kernel_td


@triton.jit(do_not_specialize=["n_rows", "m_bucket"])
def _rms_norm_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    out_ptr,
    res_out_ptr,
    n_rows,
    x_stride,
    eps,
    m_bucket,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_RESIDUAL: tl.constexpr,
    USE_TD: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    """Rows `[pid * BLOCK_M, pid * BLOCK_M + BLOCK_M)`. `m_bucket` only keys
    the autotuning."""
    row0 = tl.program_id(0) * BLOCK_M
    cols = tl.arange(0, BLOCK_H)
    c_mask = cols < H
    w = tl.load(w_ptr + cols, mask=c_mask, other=0.0).to(tl.float32)[None, :]
    if USE_TD:
        # BLOCK_H == H (checked by the launcher): one descriptor tile per row
        # block; rows past `n_rows` read 0 and are not stored.
        x_desc = tl.make_tensor_descriptor(
            x_ptr, shape=[n_rows, H], strides=[x_stride, 1], block_shape=[BLOCK_M, H]
        )
        out_desc = tl.make_tensor_descriptor(
            out_ptr, shape=[n_rows, H], strides=[H, 1], block_shape=[BLOCK_M, H]
        )
        s = x_desc.load([row0, 0]).to(tl.float32)
        if HAS_RESIDUAL:
            res_desc = tl.make_tensor_descriptor(
                res_ptr, shape=[n_rows, H], strides=[H, 1], block_shape=[BLOCK_M, H]
            )
            res_out_desc = tl.make_tensor_descriptor(
                res_out_ptr,
                shape=[n_rows, H],
                strides=[H, 1],
                block_shape=[BLOCK_M, H],
            )
            s += res_desc.load([row0, 0]).to(tl.float32)
            res_out_desc.store([row0, 0], s.to(tl.bfloat16))
        rs = tl.math.rsqrt(tl.sum(s * s, axis=1) / H + eps)[:, None]
        out_desc.store([row0, 0], (s * rs * w).to(tl.bfloat16))
    else:
        rows = (row0 + tl.arange(0, BLOCK_M)).to(tl.int64)[:, None]
        mask = (rows < n_rows) & c_mask[None, :]
        offs = cols[None, :]
        s = tl.load(x_ptr + rows * x_stride + offs, mask=mask, other=0.0).to(tl.float32)
        if HAS_RESIDUAL:
            s += tl.load(res_ptr + rows * H + offs, mask=mask, other=0.0).to(tl.float32)
            tl.store(res_out_ptr + rows * H + offs, s.to(tl.bfloat16), mask=mask)
        rs = tl.math.rsqrt(tl.sum(s * s, axis=1) / H + eps)[:, None]
        tl.store(out_ptr + rows * H + offs, (s * rs * w).to(tl.bfloat16), mask=mask)


# (BLOCK_M, num_warps); the first is the fixed launch.
_NORM_TILES = ((1, 4), (1, 8), (2, 4), (4, 4), (4, 8), (8, 8), (16, 16))


def _prune_norm_tiles(configs, named_args, **kwargs):
    """Row tiles up to the (bucketed) token count."""
    args = {**named_args, **kwargs}
    return [c for c in configs if c.kwargs["BLOCK_M"] <= args["m_bucket"]] or configs[
        :1
    ]


@functools.cache
def _rms_norm_tuned():
    return triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": m}, num_warps=w, num_stages=2)
            for m, w in _NORM_TILES
        ],
        key=["H", "HAS_RESIDUAL", "USE_TD", "m_bucket"],
        prune_configs_by={"early_config_prune": _prune_norm_tiles},
        # The fused residual add runs in place on both inputs.
        restore_value=["x_ptr", "res_ptr"],
    )(_rms_norm_kernel)


def _launch_norm(
    x, residual, weight, eps, out, tuned: bool | None = None, use_td: bool | None = None
):
    """`tuned` / `use_td` override the launch choice (tests only): the
    autotuned or the fixed launch, the descriptor or the pointer path."""
    m, h = x.shape
    assert x.dtype == torch.bfloat16 and x.stride(-1) == 1
    assert weight.shape == (h,)
    if m == 0:
        return
    block_h = triton.next_power_of_2(h)
    tuned = use_kernel_autotune() if tuned is None else tuned
    args = (
        x,
        x if residual is None else residual,
        weight,
        out,
        residual,
        m,
        x.stride(0),
        eps,
        token_bucket(m),
    )
    meta = dict(H=h, BLOCK_H=block_h, HAS_RESIDUAL=residual is not None)
    if use_td is None:
        use_td = tuned and use_kernel_td(x, residual, out)
    use_td = use_td and block_h == h
    if tuned:

        def grid(c):
            return (triton.cdiv(m, c["BLOCK_M"]),)

        _rms_norm_tuned()[grid](*args, **meta, USE_TD=use_td)
    else:
        _rms_norm_kernel[(m,)](
            *args, **meta, USE_TD=use_td, BLOCK_M=1, num_warps=4, num_stages=2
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


@triton.jit(do_not_specialize=["n_rows", "m_bucket"])
def _silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    n_rows,
    x_stride,
    m_bucket,
    D: tl.constexpr,
    USE_TD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BD: tl.constexpr,
):
    """`[BLOCK_M, BD]` tile at rows `pid0 * BLOCK_M`, columns `pid1 * BD`."""
    row0 = tl.program_id(0) * BLOCK_M
    col0 = tl.program_id(1) * BD
    if USE_TD:
        g_desc = tl.make_tensor_descriptor(
            x_ptr, shape=[n_rows, D], strides=[x_stride, 1], block_shape=[BLOCK_M, BD]
        )
        u_desc = tl.make_tensor_descriptor(
            x_ptr + D,
            shape=[n_rows, D],
            strides=[x_stride, 1],
            block_shape=[BLOCK_M, BD],
        )
        out_desc = tl.make_tensor_descriptor(
            out_ptr, shape=[n_rows, D], strides=[D, 1], block_shape=[BLOCK_M, BD]
        )
        g = g_desc.load([row0, col0]).to(tl.float32)
        u = u_desc.load([row0, col0]).to(tl.float32)
        silu = tl.math.div_rn(g, 1.0 + tldevice.exp(-g))
        out_desc.store([row0, col0], (silu * u).to(tl.bfloat16))
    else:
        rows = (row0 + tl.arange(0, BLOCK_M)).to(tl.int64)[:, None]
        cols = (col0 + tl.arange(0, BD))[None, :]
        mask = (rows < n_rows) & (cols < D)
        x_row = x_ptr + rows * x_stride
        g = tl.load(x_row + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(x_row + D + cols, mask=mask, other=0.0).to(tl.float32)
        silu = tl.math.div_rn(g, 1.0 + tldevice.exp(-g))
        tl.store(out_ptr + rows * D + cols, (silu * u).to(tl.bfloat16), mask=mask)


# (BLOCK_M, BD, num_warps), widest column tile first: after pruning tiles
# wider than the row, the first is the fixed launch's `min(next_pow2(D), 1024)`.
_SILU_TILES = (
    (1, 1024, 4),
    (1, 512, 4),
    (1, 256, 4),
    (1, 128, 4),
    (4, 1024, 8),
    (4, 512, 4),
    (8, 512, 8),
    (8, 256, 4),
    (16, 256, 8),
    (16, 128, 4),
)


def _prune_silu_tiles(configs, named_args, **kwargs):
    """Column tiles up to the row width, row tiles up to the token bucket."""
    args = {**named_args, **kwargs}
    width = triton.next_power_of_2(args["D"])
    return [
        c
        for c in configs
        if c.kwargs["BD"] <= width and c.kwargs["BLOCK_M"] <= args["m_bucket"]
    ] or [c for c in configs if c.kwargs["BLOCK_M"] == 1][-1:]


@functools.cache
def _silu_and_mul_tuned():
    return triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": m, "BD": bd}, num_warps=w, num_stages=2)
            for m, bd, w in _SILU_TILES
        ],
        key=["D", "USE_TD", "m_bucket"],
        prune_configs_by={"early_config_prune": _prune_silu_tiles},
    )(_silu_and_mul_kernel)


def silu_and_mul(
    x: torch.Tensor, tuned: bool | None = None, use_td: bool | None = None
) -> torch.Tensor:
    """`silu(x[:, :D]) * x[:, D:]` for `x` [M, 2D]. `tuned` / `use_td`
    override the launch choice (tests only)."""
    m, d2 = x.shape
    d = d2 // 2
    assert x.dtype == torch.bfloat16 and x.stride(-1) == 1 and d2 == 2 * d
    out = torch.empty(m, d, dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    tuned = use_kernel_autotune() if tuned is None else tuned
    args = (x, out, m, x.stride(0), token_bucket(m))
    if use_td is None:
        use_td = tuned and use_kernel_td(x[:, :d], x[:, d:], out)
    if tuned:

        def grid(c):
            return (triton.cdiv(m, c["BLOCK_M"]), triton.cdiv(d, c["BD"]))

        _silu_and_mul_tuned()[grid](*args, D=d, USE_TD=use_td)
    else:
        bd = min(triton.next_power_of_2(d), 1024)
        _silu_and_mul_kernel[(m, triton.cdiv(d, bd))](
            *args, D=d, USE_TD=use_td, BLOCK_M=1, BD=bd, num_warps=4, num_stages=2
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
