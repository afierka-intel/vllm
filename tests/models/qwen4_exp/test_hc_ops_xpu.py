# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the XPU Qwen4Exp hyper-connection kernels."""

from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from vllm.models.qwen4_exp.xpu.ops.hc import (
    grouped_gemma_rmsnorm,
    hc_combine,
    hc_combine_norm,
    hc_gate_mix,
    hc_silu,
    hc_up_gate_mix_triton,
)
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.torch_utils import set_random_seed

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu() or not HAS_TRITON,
    reason="XPU HC kernels require XPU and Triton",
)

DEVICE = "xpu"
HC = 4
EPS = 1e-6
NUM_TOKENS = [1, 17, 2048]


@dataclass(frozen=True)
class Shape:
    hidden: int
    lora_rank: int

    @property
    def hyper(self) -> int:
        return HC * self.hidden

    @property
    def down_n(self) -> int:
        # merged down+inject weight, 16-row padded
        return self.lora_rank + HC + (-(self.lora_rank + HC)) % 16


# (hidden_size, hc_lowrank) of Qwen4Exp and Qwen4MoE.
SHAPES = [Shape(2560, 320), Shape(2048, 256)]


@pytest.fixture(params=SHAPES, ids=lambda s: f"h{s.hidden}")
def shape(request: pytest.FixtureRequest) -> Shape:
    return request.param


def _norm_size(shape: Shape, per_branch: bool) -> int:
    # A [hidden] norm weight is shared by all streams; a [HC * hidden] one is per
    # branch (hc_per_branch_norm).
    return shape.hyper if per_branch else shape.hidden


def _randn(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, dtype=torch.bfloat16, device=DEVICE)


def _injection(shape: Shape, num_tokens: int) -> torch.Tensor:
    # A column slice of the merged down+inject output, as in the model.
    down = _randn(num_tokens, shape.down_n)
    return down[:, shape.lora_rank : shape.lora_rank + HC]


def _ref_grouped_gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    hidden = x.shape[-1] // HC
    grouped = x.float().unflatten(-1, (HC, hidden))
    variance = grouped.square().mean(-1, keepdim=True)
    normed = grouped * torch.rsqrt(variance + EPS)
    weight = weight.float().reshape(-1, hidden)
    return (normed * (1.0 + weight)).flatten(-2).to(torch.bfloat16)


def _ref_hc_combine(
    residual: torch.Tensor, block_output: torch.Tensor, injection: torch.Tensor
) -> torch.Tensor:
    injection_weight = 2.0 * torch.sigmoid(injection.float() / HC)
    expected = residual.float().unflatten(-1, (HC, block_output.shape[-1]))
    expected = expected + block_output.float().unsqueeze(
        -2
    ) * injection_weight.unsqueeze(-1)
    return expected.flatten(-2).to(torch.bfloat16)


@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_grouped_gemma_rmsnorm(shape: Shape, num_tokens: int, per_branch: bool) -> None:
    set_random_seed(0)
    x = _randn(num_tokens, shape.hyper)
    weight = _randn(_norm_size(shape, per_branch))

    actual = grouped_gemma_rmsnorm(x, weight, EPS, HC)

    torch.testing.assert_close(actual, _ref_grouped_gemma_rmsnorm(x, weight))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_silu(shape: Shape, num_tokens: int) -> None:
    # lowrank is a column slice of the merged down+inject output, as in the model.
    set_random_seed(0)
    lowrank = _randn(num_tokens, shape.down_n)[:, : shape.lora_rank]

    actual = hc_silu(lowrank, HC)

    expected = F.silu(lowrank.float() / HC).to(torch.bfloat16)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_gate_mix(shape: Shape, num_tokens: int) -> None:
    set_random_seed(0)
    x = _randn(num_tokens, shape.hyper)
    gate = _randn(num_tokens, shape.hyper)

    actual = hc_gate_mix(x, gate, HC)
    expected = (
        torch.sigmoid(gate.float().unflatten(-1, (HC, shape.hidden)))
        * x.float().unflatten(-1, (HC, shape.hidden))
    ).mean(-2)

    torch.testing.assert_close(actual, expected.to(torch.bfloat16))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_combine(shape: Shape, num_tokens: int) -> None:
    set_random_seed(0)
    block_output = _randn(num_tokens, shape.hidden)
    residual = _randn(num_tokens, shape.hyper)
    injection = _injection(shape, num_tokens)

    actual = hc_combine(residual, block_output, injection, HC)

    torch.testing.assert_close(
        actual, _ref_hc_combine(residual, block_output, injection)
    )


@pytest.mark.parametrize("per_branch", [False, True])
@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_combine_norm(shape: Shape, num_tokens: int, per_branch: bool) -> None:
    set_random_seed(0)
    block_output = _randn(num_tokens, shape.hidden)
    residual = _randn(num_tokens, shape.hyper)
    injection = _injection(shape, num_tokens)
    weight = _randn(_norm_size(shape, per_branch))

    actual, actual_norm = hc_combine_norm(
        residual, block_output, injection, weight, EPS, HC
    )

    expected = _ref_hc_combine(residual, block_output, injection)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        actual_norm, _ref_grouped_gemma_rmsnorm(expected, weight)
    )


def test_hc_combine_unit_injection(shape: Shape) -> None:
    set_random_seed(0)
    block_output = _randn(2, shape.hidden)
    residual = _randn(2, shape.hyper)

    actual = hc_combine(residual, block_output, None, HC)
    expected = residual.unflatten(-1, (HC, shape.hidden)) + block_output.unsqueeze(-2)

    assert torch.equal(actual, expected.flatten(-2))


@pytest.mark.parametrize("num_tokens", NUM_TOKENS)
def test_hc_combine_norm_unit_injection(shape: Shape, num_tokens: int) -> None:
    set_random_seed(0)
    embedding = _randn(num_tokens, shape.hidden)
    hidden = _randn(num_tokens, HC, shape.hidden)
    weight = _randn(shape.hyper)

    actual, actual_norm = hc_combine_norm(
        hidden.flatten(1), embedding, None, weight, EPS, HC
    )

    expected = (hidden + embedding.unsqueeze(1)).flatten(1)
    assert torch.equal(actual, expected)
    torch.testing.assert_close(
        actual_norm, grouped_gemma_rmsnorm(expected, weight, EPS, HC)
    )


# (hidden, rank, dtype): the models' shapes, and one the generic kernel also
# takes (rank 96 skips the shared-memory row padding).
@pytest.mark.parametrize("num_tokens", [1, 9, 17, 512, 1023, 1600, 4097])
@pytest.mark.parametrize(
    "hidden,rank,dtype",
    [
        (2560, 320, torch.bfloat16),
        (2048, 256, torch.bfloat16),
        (1024, 96, torch.float16),
    ],
)
def test_hc_up_gate_mix_triton(
    num_tokens: int, hidden: int, rank: int, dtype: torch.dtype
) -> None:
    set_random_seed(0)
    kwargs = dict(dtype=dtype, device=DEVICE)
    # lowrank is a column slice of the merged down+inject output, as in the model.
    lowrank = torch.randn(num_tokens, rank + 16, **kwargs)[:, :rank]
    xn = torch.randn(num_tokens, HC * hidden, **kwargs)
    w_up = torch.randn(HC * hidden, rank, **kwargs) * rank**-0.5

    actual = hc_up_gate_mix_triton(lowrank, xn, w_up)
    expected = hc_gate_mix(xn, F.linear(lowrank, w_up), HC)

    torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)


def test_hc_padding_shard_is_not_expected_from_checkpoints(dist_init) -> None:
    """Checkpoints carry only the down and block-inject rows, not the padding."""
    from vllm.models.qwen4_exp.common.hyperconnection import HyperConnectionConfig
    from vllm.models.qwen4_exp.xpu.hyperconnection import GatedResidual

    hc = GatedResidual(HyperConnectionConfig())
    assert hc.pad_size > 0
    linear = hc.input_mix_weight_down_block_inject
    with torch.no_grad():
        linear.weight.fill_(1.0)
    for shard_id, rows in ((0, hc.hc_lowrank), (1, hc.hc_count)):
        weight = torch.full((rows, hc.hyper_hidden_size), 2.0)
        weight.shard_id = shard_id
        set(linear.load_weights([("weight", weight)]))
    assert (linear.weight[: hc.hc_lowrank + hc.hc_count] == 2).all()
    assert not linear.weight[hc.hc_lowrank + hc.hc_count :].any()
    assert linear.pop_missing_shards() == []
