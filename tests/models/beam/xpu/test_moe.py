# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The NVFP4 W4A16 expert GEMM of Beam on XPU (`beam/xpu/nvfp4_moe.py`) and
the routed experts built on it (`beam/xpu/nvfp4.py`), at Beam's expert shapes
(hidden 5120, moe_intermediate 2560 per TP1 rank / 1280 per TP2 rank, 256
experts, top-8), against torch on the dequantized weights."""

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
    nvfp4_moe_quant_config,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
    NvFp4MoeBackend,
    make_nvfp4_moe_kernel,
)
from vllm.model_executor.layers.quantization.modelopt import (
    ModelOptNvFp4Config,
    ModelOptNvFp4FusedMoE,
)
from vllm.platforms import current_platform
from vllm.triton_utils import force_first_config

pytestmark = pytest.mark.skipif(not current_platform.is_xpu(), reason="Beam XPU")

DEVICE = "xpu"
HIDDEN = 5120
TOPK = 8
# e2m1 values of the 16 FP4 codes.
E2M1 = [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6]


def dequant_nvfp4(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """fp32 `[..., K]` of packed e2m1 `values` `[..., K / 2]` (low nibble
    first) times their e4m3 block `scales` `[..., K / 16]`."""
    lut = torch.tensor(E2M1, device=values.device)
    v = torch.stack([lut[(values & 0xF).long()], lut[(values >> 4).long()]], -1)
    return v.flatten(-2) * scales.float().repeat_interleave(16, -1)


def random_nvfp4(experts: int, n: int, k: int):
    """Packed e2m1 values `[E, N, K / 2]`, e4m3 block scales `[E, N, K / 16]`
    and per-expert fp32 global scales `[E]` (ModelOpt's `weight_scale_2`),
    for a GEMM output of about unit size on unit-variance activations."""
    values = torch.randint(
        0, 256, (experts, n, k // 2), dtype=torch.uint8, device=DEVICE
    )
    scales = torch.rand(experts, n, k // 16, device=DEVICE) + 0.5
    global_scale = (torch.rand(experts, device=DEVICE) + 0.5) / (3 * k**0.5)
    return values, scales.to(torch.float8_e4m3fn), global_scale


def _check_rows(out, ref, split):
    if split:
        # Exact bf16 weights: only the fp32 summation order differs.
        torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=2**-8)
    else:
        # Weights times the global scale, rounded to bf16 (2^-9 relative per
        # weight): the absolute error grows with the column's weights, so the
        # bound scales with each column's max |ref|.
        column = ref.abs().amax(0, keepdim=True).clamp_min(1.0)
        err = (out.float() - ref).abs()
        assert (err <= 1e-2 * column + 2e-2 * ref.abs()).all(), err.max()


# (N, K, rows of A per routed slot): the w13 (one A row per token) and w2 (one
# per slot) GEMMs of a TP1 and a TP2 rank.
BEAM_GEMMS = [
    (2 * 2560, HIDDEN, TOPK),
    (HIDDEN, 2560, 1),
    (2 * 1280, HIDDEN, TOPK),
    (HIDDEN, 1280, 1),
]


def _gemm_problem(n, k, tokens, a_div, experts=32):
    torch.manual_seed(0)
    values, scales, global_scale = random_nvfp4(experts, n, k)
    ids = torch.randint(0, experts - 2, (tokens, TOPK), dtype=torch.int32)
    ids[0, 0] = experts - 1  # one expert with a single row
    ids = ids.to(DEVICE)
    a = torch.randn(tokens * TOPK // a_div, k, device=DEVICE).bfloat16()
    return a, (values, scales, global_scale), ids


def _run_gemm(nvfp4_moe, a, weights, ids, a_div, tokens, use_td=None):
    values = weights[0]
    n, experts = values.shape[1], values.shape[0]
    config, split = nvfp4_moe.nvfp4_moe_config(
        tokens, TOPK, experts, experts, a.shape[1], nvfp4_moe.use_nvfp4_moe_td(values)
    )
    alignment = moe_align_block_size(ids, config["BLOCK_SIZE_M"], experts)[:3]
    out = torch.full(
        (a.shape[0], a_div, n), float("nan"), dtype=torch.bfloat16, device=DEVICE
    )
    nvfp4_moe.nvfp4_moe_w4a16(
        a, *weights, out, *alignment, a_div, config, split, use_td=use_td
    )
    return out.view(-1, n), split


@pytest.mark.parametrize("tokens", [1, 4, 64, 512])
@pytest.mark.parametrize("n,k,a_div", BEAM_GEMMS)
def test_expert_gemm_matches_dequantized_matmul(n, k, a_div, tokens):
    """The served launch (path and config from `nvfp4_moe_config`, autotuned
    tiles, descriptor loads where enabled) over 32 experts: up to 64 tokens
    (16 rows per expert) take the split-dots path, 512 (128 rows per expert)
    the default path."""
    from vllm.models.beam.xpu import nvfp4_moe

    a, weights, ids = _gemm_problem(n, k, tokens, a_div)
    out, split = _run_gemm(nvfp4_moe, a, weights, ids, a_div, tokens)
    assert split == (tokens <= 64)
    flat = ids.flatten()
    for expert in flat.unique().tolist():
        (rows,) = (flat == expert).nonzero(as_tuple=True)
        w = dequant_nvfp4(weights[0][expert], weights[1][expert]) * weights[2][expert]
        _check_rows(out[rows], a[rows // a_div].float() @ w.T, split)


@pytest.mark.skipif(
    not force_first_config.is_installed(),
    reason="compares two paths at one tile: needs VLLM_TRITON_FORCE_FIRST_CONFIG=1",
)
@pytest.mark.parametrize("tokens", [4, 512])
@pytest.mark.parametrize("n,k,a_div", BEAM_GEMMS[:2])
def test_descriptor_loads_match_pointer_loads_bitwise(n, k, a_div, tokens):
    """The tensor-descriptor weight loads give the pointer loads' bits at the
    same tile, on both paths."""
    from vllm.models.beam.xpu import nvfp4_moe

    a, weights, ids = _gemm_problem(n, k, tokens, a_div)
    assert nvfp4_moe.use_nvfp4_moe_td(weights[0], True)
    td, _ = _run_gemm(nvfp4_moe, a, weights, ids, a_div, tokens, use_td=True)
    ptr, _ = _run_gemm(nvfp4_moe, a, weights, ids, a_div, tokens, use_td=False)
    assert torch.equal(td.isnan(), ptr.isnan())
    assert torch.equal(td.nan_to_num(), ptr.nan_to_num())


def _moe_config(experts, inter, moe_backend="auto") -> FusedMoEConfig:
    return FusedMoEConfig(
        num_experts=experts,
        experts_per_token=TOPK,
        hidden_dim=HIDDEN,
        intermediate_size=inter,
        num_local_experts=experts,
        num_logical_experts=experts,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=MoEActivation.SILU,
        in_dtype=torch.bfloat16,
        device=DEVICE,
        routing_method=RoutingMethodType.Default,
        moe_backend=moe_backend,
    )


@pytest.mark.parametrize("tokens", [1, 3, 200])
@pytest.mark.parametrize("inter", [2560, 1280])
@pytest.mark.usefixtures("workspace_init")
def test_routed_experts_match_reference(inter, tokens):
    """`BeamXpuNvfp4Experts` in the modular kernel the ModelOpt method builds
    (`make_nvfp4_moe_kernel`, emulation weight handling): every token's
    routing-weighted sum of SiLU(gate) * up through its top-8 of 256 experts."""
    from vllm.models.beam.xpu.nvfp4 import BeamXpuNvfp4Experts

    torch.manual_seed(0)
    experts = 256
    w13, w13_scale, w13_gs = random_nvfp4(experts, 2 * inter, HIDDEN)
    w2, w2_scale, w2_gs = random_nvfp4(experts, HIDDEN, inter)
    x = torch.randn(tokens, HIDDEN, device=DEVICE).bfloat16()
    topk_ids = torch.stack(
        [torch.randperm(experts, device=DEVICE)[:TOPK] for _ in range(tokens)]
    ).to(torch.int32)
    topk_weights = torch.rand(tokens, TOPK, device=DEVICE).softmax(-1) * 2.5
    ones = torch.ones((), device=DEVICE)
    quant = nvfp4_moe_quant_config(
        g1_alphas=w13_gs,
        g2_alphas=w2_gs,
        a1_gscale=ones,
        a2_gscale=ones,
        w1_scale=w13_scale,
        w2_scale=w2_scale,
    )
    with set_current_vllm_config(VllmConfig()):
        kernel = make_nvfp4_moe_kernel(
            moe_quant_config=quant,
            moe_config=_moe_config(experts, inter),
            experts_cls=BeamXpuNvfp4Experts,
            backend=NvFp4MoeBackend.EMULATION,
        )
        out = kernel.apply(
            hidden_states=x,
            w1=w13,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=experts,
            expert_map=None,
            apply_router_weight_on_input=False,
        )
    # Per expert, its slots: bf16 GEMM outputs and SiLU * up, as the kernel
    # rounds them, then the routing-weighted fp32 sum per token.
    ref = torch.zeros(tokens, HIDDEN, device=DEVICE)
    flat_ids = topk_ids.flatten()
    for e in flat_ids.unique().tolist():
        (slots,) = (flat_ids == e).nonzero(as_tuple=True)
        rows = slots // TOPK
        w1 = dequant_nvfp4(w13[e], w13_scale[e]) * w13_gs[e]
        gate, up = (x[rows].float() @ w1.T).bfloat16().float().chunk(2, -1)
        h = (torch.nn.functional.silu(gate) * up).bfloat16().float()
        w = dequant_nvfp4(w2[e], w2_scale[e]) * w2_gs[e]
        down = (h @ w.T) * topk_weights.flatten()[slots, None]
        ref.index_add_(0, rows, down)
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel < 1e-2, rel


def test_non_beam_modelopt_nvfp4_moe_fails_loud():
    """ModelOpt NVFP4 MoE outside Beam has no automatic XPU backend: the MoE
    method raises at construction with a message naming the opt-in."""
    config = ModelOptNvFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        kv_cache_quant_algo=None,
        exclude_modules=[],
    )
    with pytest.raises(NotImplementedError, match="--moe-backend emulation"):
        ModelOptNvFp4FusedMoE(config, _moe_config(256, 2560))
