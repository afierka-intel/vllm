# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flint on XPU at model level: the platform dispatch and its import
isolation, the configurations XPU rejects, and a tiny random-weight engine
covering every layer type (dense/MoE x full-NoPE/sliding-RoPE) through the
paged KV cache."""

import json
import subprocess
import sys

import pytest
import torch

from tests.models.flint.xpu.utils import (
    TINY_CONFIG,
    random_checkpoint,
    ref_prompt_logprobs,
    requires_xpu,
    write_config,
)
from vllm import SamplingParams

pytestmark = requires_xpu

_ISOLATION_PROBE = """
import json, sys
import vllm.models.flint.xpu.model
from vllm.models import flint

cls = flint.FlintForCausalLM
print("PROBE=" + json.dumps({"module": cls.__module__, "modules": sorted(sys.modules)}))
"""
_FORBIDDEN_MODULES = (
    "vllm.models.flint.model",
    "vllm.models.flint.ops",
    "vllm.v1.attention.backends.flashinfer",
    "flashinfer",
    "gguf",
)


def test_xpu_dispatch_imports_no_cuda_code():
    """On XPU the package export resolves to `xpu/model.py`, and importing it
    (in a fresh interpreter) loads neither the CUDA model and kernels nor
    FlashInfer or `gguf`."""
    result = subprocess.run(
        [sys.executable, "-c", _ISOLATION_PROBE],
        capture_output=True,
        text=True,
        check=True,
    )
    line = next(x for x in result.stdout.splitlines() if x.startswith("PROBE="))
    probe = json.loads(line.removeprefix("PROBE="))
    assert probe["module"] == "vllm.models.flint.xpu.model"
    loaded = [
        name
        for name in probe["modules"]
        if any(name == m or name.startswith(m + ".") for m in _FORBIDDEN_MODULES)
    ]
    assert not loaded, loaded


def _engine_kwargs(**kwargs):
    return {
        "load_format": "dummy",
        "skip_tokenizer_init": True,
        "dtype": "bfloat16",
        "max_model_len": 1024,
        "max_num_seqs": 4,
        "max_num_batched_tokens": 256,
        "enable_chunked_prefill": True,
        "enable_prefix_caching": False,
        "enforce_eager": True,
        "gpu_memory_utilization": 0.1,
        **kwargs,
    }


@pytest.mark.parametrize(
    "dtype,cache,match",
    [
        ("float16", {}, "--dtype bfloat16"),
        ("bfloat16", {"cache_dtype": "fp8"}, "bfloat16 KV cache"),
        ("bfloat16", {"block_size": 24}, "multiple of 16"),
    ],
)
def test_unsupported_configs_fail_loudly(tmp_path, dtype, cache, match):
    """Configurations the fused cache write or the BF16-only model cannot
    serve are rejected when the model is built, with the reason."""
    from vllm.config import CacheConfig, ModelConfig, VllmConfig
    from vllm.models.flint.xpu.model import _check_supported

    config = VllmConfig(
        model_config=ModelConfig(
            model=write_config(tmp_path, TINY_CONFIG),
            skip_tokenizer_init=True,
            dtype=dtype,
            max_model_len=1024,
        ),
        cache_config=CacheConfig(**cache),
    )
    with pytest.raises(ValueError, match=match):
        _check_supported(config)


def test_tiny_model_generates(vllm_runner, tmp_path):
    """Six layers of every type load with dummy weights and decode a chunked
    298-token prompt (longer than the 33-token window) next to a short one."""
    prompts = [list(range(2, 300)), [5, 5, 5]]
    with vllm_runner(write_config(tmp_path, TINY_CONFIG), **_engine_kwargs()) as vllm:
        outputs = vllm.llm.generate(
            [{"prompt_token_ids": p} for p in prompts],
            SamplingParams(max_tokens=24, temperature=0, ignore_eos=True),
        )
    for output in outputs:
        token_ids = output.outputs[0].token_ids
        assert len(token_ids) == 24
        assert all(0 <= t < TINY_CONFIG["vocab_size"] for t in token_ids)


def test_tiny_model_decode_matches_prefill(vllm_runner, tmp_path):
    """Greedy decode steps, which read the paged KV cache the fused kernel
    wrote at earlier steps, give the tokens and logprobs of one prefill over
    the same sequence."""
    prompt = list(range(2, 202))
    params = dict(temperature=0, logprobs=0, ignore_eos=True)
    with vllm_runner(write_config(tmp_path, TINY_CONFIG), **_engine_kwargs()) as vllm:
        decoded = vllm.llm.generate(
            [{"prompt_token_ids": prompt}], SamplingParams(max_tokens=16, **params)
        )[0].outputs[0]
        full = vllm.llm.generate(
            [{"prompt_token_ids": prompt + list(decoded.token_ids)}],
            SamplingParams(max_tokens=1, prompt_logprobs=0, **params),
        )[0]
    prompt_lps = full.prompt_logprobs[len(prompt) :]
    for step, (token, lps) in enumerate(zip(decoded.token_ids, prompt_lps)):
        # The decoded token is the prefill's greedy pick too.
        assert lps[token].rank == 1, step
        decode_lp = decoded.logprobs[step][token].logprob
        assert abs(decode_lp - lps[token].logprob) < 0.05, step


def test_tiny_model_matches_torch_reference(vllm_runner, tmp_path):
    """Seeded random weights (a distinct learned sink per head), every layer
    type, a prompt longer than the sliding window: vLLM's prompt logprobs
    match an fp32 torch reference written from the architecture."""
    prompt = [(7 * t + 3) % TINY_CONFIG["vocab_size"] for t in range(100)]
    model = random_checkpoint(tmp_path, TINY_CONFIG)
    kwargs = _engine_kwargs(load_format="auto")
    with vllm_runner(model, **kwargs) as vllm:
        out = vllm.llm.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=0),
        )[0]
    got = torch.tensor(
        [out.prompt_logprobs[t + 1][prompt[t + 1]].logprob for t in range(99)]
    )
    ref = ref_prompt_logprobs(tmp_path, TINY_CONFIG, prompt)
    err = (got - ref).abs()
    # bf16 activations (rounded residual stream, projections) vs fp32 through
    # six layers: mean 0.023, max 0.15 measured on B70. Sinks read with the
    # wrong dtype (each head getting another head's sink) give a mean of 0.31.
    assert err.mean() < 0.05 and err.max() < 0.25, (err.mean(), err.max())
