# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""End-to-end Qwen4 MoE on XPU: a 4-layer FP8 model with dummy weights."""

import pytest
from transformers import PreTrainedConfig

from tests.models.registry import HF_EXAMPLE_MODELS
from tests.models.utils import check_logprobs_close
from vllm.platforms import current_platform
from vllm.v1.metrics.reader import Counter

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Qwen4 XPU model path requires XPU"
)

REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"


def _truncate(hf_config: PreTrainedConfig) -> PreTrainedConfig:
    """Keep layers 0-3 of the checkpoint: three GDN layers (layer 2 with PLE)
    and one QSA layer, plus the MTP layer. A smaller n-gram vocabulary keeps
    the pinned PLE table small."""
    text_config = hf_config.get_text_config()
    # vLLM also calls this on a bare probe config to read its model_type.
    if layer_types := getattr(text_config, "layer_types", None):
        text_config.update(
            {
                "num_hidden_layers": 4,
                "layer_types": layer_types[:4],
                "ngram_vocab_size_base": 100_000,
            }
        )
    return hf_config


# The long prompt exceeds the QSA token budget (indexer_budget=2048), so the
# indexer selects a sparse subset of the context.
PROMPTS = [
    "The capital of France is",
    "Count: " + " ".join(str(i) for i in range(700)),
]
MAX_TOKENS = 16
NUM_LOGPROBS = 5


@pytest.mark.parametrize("kv_cache_dtype", ["auto", "nvfp4"])
def test_qwen4_moe_xpu_generation(vllm_runner, kv_cache_dtype: str) -> None:
    """Batched decoding matches single-request decoding, and MTP speculative
    decoding drafts tokens and reproduces the target model's greedy output."""
    model_info = HF_EXAMPLE_MODELS.get_hf_info("Qwen4MoeForConditionalGeneration")
    model_info.check_available_online(on_fail="skip")
    model_info.check_transformers_version(on_fail="skip")
    kwargs = dict(
        revision=REVISION,
        load_format="dummy",
        hf_overrides=_truncate,
        trust_remote_code=model_info.trust_remote_code,
        language_model_only=True,
        kv_cache_dtype=kv_cache_dtype,
        max_model_len=4096,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    model = model_info.extras["fp8"]

    with vllm_runner(model, **kwargs) as llm:
        batched = llm.generate_greedy_logprobs(PROMPTS, MAX_TOKENS, NUM_LOGPROBS)
        single = [
            llm.generate_greedy_logprobs([prompt], MAX_TOKENS, NUM_LOGPROBS)[0]
            for prompt in PROMPTS
        ]
    with vllm_runner(
        model,
        speculative_config={"method": "mtp", "num_speculative_tokens": 2},
        disable_log_stats=False,
        **kwargs,
    ) as llm:
        spec = llm.generate_greedy_logprobs(PROMPTS, MAX_TOKENS, NUM_LOGPROBS)
        metrics = {m.name: m for m in llm.llm.get_metrics()}

    check_logprobs_close(
        outputs_0_lst=batched, outputs_1_lst=single, name_0="batched", name_1="single"
    )
    check_logprobs_close(
        outputs_0_lst=batched, outputs_1_lst=spec, name_0="target", name_1="mtp"
    )
    num_drafts = metrics["vllm:spec_decode_num_drafts"]
    assert isinstance(num_drafts, Counter)
    assert num_drafts.value > 0
