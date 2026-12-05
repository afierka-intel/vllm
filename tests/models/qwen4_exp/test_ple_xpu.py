# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU Qwen4Exp PLE: n-gram id kernel, pinned-host UVA lookup, table placement."""

from itertools import accumulate

import pytest
import torch
from transformers import Qwen4ExpTextConfig

from tests.models.qwen4_exp.test_ple import (
    _NGRAM_EOS_TOKEN_ID,
    _ngram_hash_params,
    _reference_ngram_ids,
)
from tests.utils import (
    init_test_distributed_environment,
    spawn_new_process_for_each_test,
)
from vllm.config import EngramConfig, VllmConfig, set_current_vllm_config
from vllm.models.qwen4_exp.common.ops.ple import ple_ngram_ids
from vllm.models.qwen4_exp.xpu.ngram_embedding import Qwen4ExpNGramEmbedding
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu() or not HAS_TRITON,
    reason="XPU PLE requires XPU and Triton",
)

DEVICE = "xpu:0"


@pytest.mark.parametrize(
    ("query_lens", "eos_offsets", "contexts", "first_token_id"),
    [
        ([1], [], [[11, 12]], 20),
        ([3], [1], [[11]], 20),
        ([4, 4], [0, 7], [[11, 12], [13, 14]], 20),
        ([4, 0, 3], [], [[11, 12], [13, 14], [15, 16]], 20),
        (
            [3, 2, 0, 0],
            [],
            [
                [11, 12],
                [13, 14],
                [_NGRAM_EOS_TOKEN_ID, _NGRAM_EOS_TOKEN_ID],
                [_NGRAM_EOS_TOKEN_ID, _NGRAM_EOS_TOKEN_ID],
            ],
            20,
        ),
        (
            [1, 33, 2],
            [5, 32],
            [[_NGRAM_EOS_TOKEN_ID, 11], [12, 13], [14, _NGRAM_EOS_TOKEN_ID]],
            20,
        ),
        (
            [5, 12, 16, 1, 16, 17],
            [10, 40],
            [[11, 12], [13, 14], [15, 16], [17, 18], [19, 20], [21, 22]],
            20,
        ),
        ([5, 3], [3], [[11, 12, 13], [14, 15, 16]], 20),
        (
            [4, 0, 3],
            [],
            [[200_000, 200_001], [250_000, 250_001], [300_000, 300_001]],
            350_000,
        ),
        ([3], [], [[1_000_000_000, 1_000_000_001]], 1_000_000_002),
    ],
    ids=[
        "single-token",
        "bigram-only",
        "power-of-two",
        "empty-request",
        "trailing-padded-requests",
        "three-requests",
        "six-requests",
        "four-gram",
        "int64-overflow",
        "large-int32-ids",
    ],
)
def test_fused_ngram_ids_correctness(
    query_lens: list[int],
    eos_offsets: list[int],
    contexts: list[list[int]],
    first_token_id: int,
) -> None:
    device = torch.device(DEVICE)
    query_start_loc = torch.tensor(
        [0, *accumulate(query_lens)], dtype=torch.int32, device=device
    )
    input_ids = torch.arange(
        first_token_id,
        first_token_id + sum(query_lens),
        dtype=torch.int32,
        device=device,
    )
    if eos_offsets:
        input_ids[eos_offsets] = _NGRAM_EOS_TOKEN_ID
    ngram_context = torch.tensor(contexts, dtype=torch.int32, device=device)
    params = _ngram_hash_params(device, ngram_context.shape[1])

    expected = _reference_ngram_ids(input_ids, query_start_loc, ngram_context, **params)
    actual = ple_ngram_ids(input_ids, query_start_loc, ngram_context, **params)

    assert torch.equal(actual, expected)
    offsets = params["ngram_heads_offsets"]
    sizes = params["ngram_heads_vocab_sizes"]
    assert torch.all((actual >= offsets) & (actual < offsets + sizes))


def _build_ngram_embedding(
    *,
    cpu_offload: bool,
    ple_embedding_dtype: str | None = None,
    device: str = DEVICE,
) -> Qwen4ExpNGramEmbedding:
    vllm_config = VllmConfig()
    vllm_config.engram_config = EngramConfig(cpu_offload=cpu_offload)
    config = Qwen4ExpTextConfig(
        ngram_size=3,
        heads_per_ngram=1,
        ngram_vocab_size_base=5,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        ple_embed_dim=6,
        ple_embedding_dtype=ple_embedding_dtype,
        eos_token_id=0,
        vocab_size=64,
    )
    with set_current_vllm_config(vllm_config), torch.device(device):
        return Qwen4ExpNGramEmbedding(
            config,
            embedding_dim=config.ple_embed_dim,
            ple_dense_layer_id=0,
            data_parallel_rank=0,
            max_total_tokens=4,
            prefix="test.ple_embedding",
            params_dtype=torch.bfloat16,
        )


@pytest.mark.parametrize(
    ("query_lens", "contexts"),
    [([3, 1], [[5, 6], [0, 7]]), ([1, 0, 2], [[1, 2], [3, 4], [0, 0]])],
    ids=["two-requests", "empty-request"],
)
def test_compute_ngram_ids_triton_matches_cpu_path(
    dist_init: None, query_lens: list[int], contexts: list[list[int]]
) -> None:
    """Device inputs take the Triton kernel, CPU inputs the torch path."""
    module = _build_ngram_embedding(cpu_offload=False)
    cpu_module = _build_ngram_embedding(cpu_offload=False, device="cpu")
    query_start_loc = torch.tensor([0, *accumulate(query_lens)], dtype=torch.int32)
    input_ids = torch.tensor([9, 0, 11, 12][: sum(query_lens)], dtype=torch.int32)
    ngram_context = torch.tensor(contexts, dtype=torch.int32)

    expected = cpu_module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
    actual = module.compute_ngram_ids(
        input_ids.to(DEVICE), query_start_loc.to(DEVICE), ngram_context.to(DEVICE)
    )

    assert torch.equal(actual.cpu(), expected)


@pytest.mark.parametrize(
    "ple_embedding_dtype", [None, "float8_e4m3fn"], ids=["bf16", "fp8"]
)
@pytest.mark.parametrize("cpu_offload", [True, False], ids=["pinned_host", "device"])
def test_ngram_embedding_returns_loaded_rows(
    dist_init: None, cpu_offload: bool, ple_embedding_dtype: str | None
) -> None:
    """Engram cpu_offload keeps the table in pinned host memory, read through
    UVA; both placements return the checkpoint rows of the hashed n-grams."""
    module = _build_ngram_embedding(
        cpu_offload=cpu_offload, ple_embedding_dtype=ple_embedding_dtype
    )
    weight = module.ngram_embedding.weight
    assert weight.is_pinned() is cpu_offload
    assert weight.device.type == ("cpu" if cpu_offload else "xpu")

    torch.manual_seed(0)
    rows = module.ngram_embedding.org_vocab_size
    table = torch.randn(rows, module.head_dim).to(weight.dtype)
    shard_rows = -(-rows // module.split_ngram_parts)
    module.load_weights(
        (f"ngram_embedding.shard_{i}.weight", shard)
        for i, shard in enumerate(table.split(shard_rows))
    )
    query_start_loc = torch.tensor([0, 3, 4], dtype=torch.int32, device=DEVICE)
    input_ids = torch.tensor([9, 0, 11, 12], dtype=torch.int32, device=DEVICE)
    ngram_context = torch.tensor([[5, 6], [0, 7]], dtype=torch.int32, device=DEVICE)
    hidden_states = torch.zeros(4, module.embedding_dim, device=DEVICE)

    output = module(hidden_states, input_ids, query_start_loc, ngram_context)

    ngram_ids = module.compute_ngram_ids(input_ids, query_start_loc, ngram_context)
    expected = table[ngram_ids.cpu()].flatten(-2)
    assert output.dtype == weight.dtype
    assert torch.equal(output.cpu().view(torch.uint8), expected.view(torch.uint8))


@spawn_new_process_for_each_test
def _build_pinned_table_and_read_allocator_settings(expected: str) -> None:
    init_test_distributed_environment(1, 1, 0, str(get_open_port()), local_rank=0)
    module = _build_ngram_embedding(cpu_offload=True)
    assert module.ngram_embedding.weight.is_pinned()
    assert torch._C._accelerator_getAllocatorSettings() == expected


@pytest.mark.parametrize(
    "user_setting",
    [None, "pinned_max_round_threshold_mb:4096"],
    ids=["default", "user_configured"],
)
def test_pinned_table_disables_large_pinned_rounding(
    monkeypatch: pytest.MonkeyPatch, user_setting: str | None
) -> None:
    """The host allocator rounds pinned blocks up to a power of two (a 19 GiB
    table becomes a 32 GiB request); the pinned table sets an exact-size
    threshold for the process unless the user configured one. Runs in a fresh
    process because the setting is process-wide."""
    if user_setting is None:
        monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
        expected = "pinned_max_round_threshold_mb:1024"
    else:
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", user_setting)
        expected = user_setting
    _build_pinned_table_and_read_allocator_settings(expected)
