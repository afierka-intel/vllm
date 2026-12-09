# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU copy of the fused HyperConnection down+inject Triton kernel."""

import pytest
import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.xpu.ops.hc import (
    hc_down_silu_triton,
    hc_silu,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu() or not HAS_TRITON,
    reason="XPU HC kernels require XPU and Triton",
)

HC = 4
# (hidden, rank): Qwen4-35B-A3B and a larger HC model.
SHAPES = [(2048, 256), (2560, 320)]


# Every BLOCK_M and split-K bucket of _hc_down_config up to HC_DOWN_MAX_M.
@pytest.mark.parametrize("hidden,rank", SHAPES)
@pytest.mark.parametrize("num_tokens", [1, 2, 3, 5, 8, 9, 16])
def test_hc_down_silu_triton(hidden: int, rank: int, num_tokens: int) -> None:
    gen = torch.Generator(device="xpu").manual_seed(num_tokens)
    kwargs = dict(dtype=torch.bfloat16, device="xpu", generator=gen)
    k = HC * hidden
    xn = torch.randn(num_tokens, k + 64, **kwargs)[:, :-64]
    w_down = torch.randn(rank + HC + 12, k, **kwargs) * k**-0.5
    w_down[rank + HC :] = float("nan")  # pad rows are never read

    lowrank, injection = hc_down_silu_triton(xn, w_down, rank, HC)

    # fp32 GEMM rounded to bf16, then SiLU: the Linear + hc_silu order.
    down = F.linear(xn.float(), w_down[: rank + HC].float()).bfloat16()
    torch.testing.assert_close(lowrank, hc_silu(down[:, :rank], HC))
    torch.testing.assert_close(injection, down[:, rank:])
