# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""XPU QSA owner.

XPU copy of `nvidia/qsa.py`. Decode and prefill rows both run the Triton
split-K sparse paged attention.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import ClassVar, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config_or_none
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
)
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.triton_utils import triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    kv_cache_dtype_str_to_dtype,
    nvfp4_kv_cache_full_dim,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImplBase,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    SparseCacheRole,
    get_kv_quant_mode,
    is_quantized_kv_cache,
)

from ..common.qsa_indexer import QSAIndexerMetadata, qsa_kv_cache_dtype
from . import model
from .ops.qsa import _select_config, qsa_sparse_paged_attention
from .ops.qsa_indexer import _TOPK_WORKSPACE_BYTES, qsa_selection_width
from .ops.qsa_nvfp4 import qsa_store_nvfp4_cache
from .qsa_indexer import QSAIndexer


class Qwen4ExpQSAQKVIndexerLinear(MergedColumnParallelLinear):
    """Pack sharded Q/gate, K, V and replicated indexer Q/K in one GEMM."""

    def __init__(
        self,
        qkv_proj: QKVParallelLinear,
        index_size: int,
        quant_config: QuantizationConfig | None,
    ) -> None:
        self.num_kv_head_replicas = qkv_proj.num_kv_head_replicas
        super().__init__(
            input_size=qkv_proj.input_size,
            output_sizes=[*qkv_proj.output_sizes, index_size * qkv_proj.tp_size],
            bias=False,
            params_dtype=qkv_proj.params_dtype,
            quant_config=quant_config,
            prefix=qkv_proj.prefix,
        )

    def _load_shard(
        self,
        loader: Callable[..., None],
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | tuple[int, ...] | None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id == 3:
            shard_rank = 0
        elif loaded_shard_id in (1, 2):
            shard_rank = tp_rank // self.num_kv_head_replicas
        else:
            shard_rank = tp_rank
        self.tp_rank = shard_rank
        if param_tp_rank is not None:
            param.tp_rank = shard_rank
        try:
            loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(super().weight_loader, param, loaded_weight, loaded_shard_id)

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(
            super().weight_loader_v2, param, loaded_weight, loaded_shard_id
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        def remap_shards():
            for name, weight in weights:
                shard_id = getattr(weight, "shard_id", None)
                if isinstance(shard_id, str):
                    weight = weight.detach()
                    weight.shard_id = {"q": 0, "k": 1, "v": 2}[shard_id]
                yield name, weight

        return super().load_weights(remap_shards())


@dataclass
class Qwen4ExpQSAXpuMetadata(AttentionMetadata):
    num_actual_tokens: int
    max_query_len: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    # Decode requests lead the batch.
    num_decodes: int
    num_decode_tokens: int


class _QSAAttentionAutotuneWarmup(VllmJitKernel[tuple]):
    """Autotune the split-K QSA kernel at every (rows bucket, splits) config.

    triton.autotune needs timed launches, so each key runs the layer's own
    attention over its bound KV cache instead of compiling from shapes.
    """

    def __init__(self) -> None:
        super().__init__()
        self._launches: dict[tuple, tuple] = {}

    def get_warmup_keys(
        self,
        layer: Qwen4ExpQSAAttention,
        block_table_width: int,
        max_num_tokens: int,
        max_model_len: int,
    ) -> list[tuple]:
        kv_cache = layer.kv_cache
        if not kv_cache.numel():
            return []
        width = qsa_selection_width(layer.block_topk, layer.indexer.compress_ratio)
        keys = []
        for num_rows in range(1, max_num_tokens + 1):
            for prefill in (False, True):
                key = (
                    kv_cache.dtype,
                    tuple(kv_cache.shape[1:]),
                    layer.num_heads,
                    block_table_width,
                    triton.next_power_of_2(min(num_rows, 4096)),
                    _select_config(num_rows, layer.num_kv_heads, prefill, width)[2],
                )
                if key not in self._launches:
                    self._launches[key] = (
                        layer,
                        block_table_width,
                        num_rows,
                        prefill,
                        max_model_len,
                    )
                    keys.append(key)
        return keys

    def compile(self, compile_key: tuple) -> None:
        layer, width, num_rows, prefill, max_model_len = self._launches[compile_key]
        kv_cache = layer.kv_cache
        device = kv_cache.device
        shape = (num_rows, layer.num_heads, layer.head_dim)
        query = torch.randn(shape, device=device).to(layer.q_dtype)
        gate = torch.randn(shape, device=device, dtype=torch.bfloat16)
        indices = torch.arange(layer.block_topk, dtype=torch.int32, device=device)
        block_table = torch.arange(width, dtype=torch.int32, device=device)
        layer.impl.attend(
            layer,
            query,
            kv_cache,
            indices.expand(num_rows, -1).contiguous(),
            (block_table % kv_cache.shape[0]).view(1, -1),
            torch.zeros(num_rows, dtype=torch.int32, device=device),
            prefill,
            torch.empty(shape, device=device, dtype=torch.bfloat16),
            gate,
            positions=torch.full(
                (num_rows,), max_model_len - 1, dtype=torch.int64, device=device
            ),
        )
        self._compiled_cache[compile_key] = None


_QSA_ATTENTION_WARMUP = _QSAAttentionAutotuneWarmup()


class Qwen4ExpQSAXpuMetadataBuilder(AttentionMetadataBuilder[Qwen4ExpQSAXpuMetadata]):
    """Order decodes first; decode and prefill rows use their own tile configs."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table = True
    supports_draft_decode_metadata_update = True
    requires_block_table_width = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        *,
        block_table_width: int,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        _QSA_ATTENTION_WARMUP.register_warmup(
            vllm_config.compilation_config.static_forward_context[layer_names[0]],
            block_table_width,
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.model_config.max_model_len,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpQSAXpuMetadata:
        cm = common_attn_metadata
        num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
            cm, decode_threshold=self.reorder_batch_threshold or 1
        )
        return Qwen4ExpQSAXpuMetadata(
            num_actual_tokens=cm.num_actual_tokens,
            max_query_len=cm.max_query_len,
            block_table=cm.block_table_tensor,
            slot_mapping=cm.slot_mapping,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
        )

    def update_block_table(
        self,
        metadata: Qwen4ExpQSAXpuMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> Qwen4ExpQSAXpuMetadata:
        return replace(metadata, block_table=blk_table, slot_mapping=slot_mapping)

    def update_draft_decode_metadata(self, metadata: Qwen4ExpQSAXpuMetadata) -> None:
        """Decode batch bounds stay fixed and addresses reference runner buffers."""


class Qwen4ExpQSABackend(AttentionBackend):
    """Full-attention backend used by the merged QSA owner."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    # fp8/fp8_e4m3: e4m3 bytes in a uint8 cache, written by reshape_and_cache
    # with the layer's per-tensor scales and dequantized on load inside the QSA
    # Triton kernel. nvfp4: packed E2M1 + E4M3 block scales in a uint8 cache,
    # written by the QSA NVFP4 store and dequantized in the same kernel.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ]

    # The owner writes K/V before calling the sparse attention implementation.
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # QSA consumes manager pages directly and does not use FA4 paged attention.
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAImpl]:
        return Qwen4ExpQSAImpl

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        return Qwen4ExpQSAXpuMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


class Qwen4ExpQSAImpl(AttentionImplBase[Qwen4ExpQSAXpuMetadata]):
    """Run paged sparse GQA with the QSA Triton kernel."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
    ) -> None:
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support decode context parallelism"
            )
        if kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3", "nvfp4"):
            raise NotImplementedError(
                "Qwen4Exp QSA on XPU requires a BF16, FP8-e4m3 or NVFP4 main KV cache"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.is_nvfp4 = kv_cache_dtype == "nvfp4"
        if self.is_nvfp4 and head_size != 256:
            raise NotImplementedError("QSA NVFP4 requires head_dim=256")
        self.cache_head_size = (
            nvfp4_kv_cache_full_dim(head_size) if self.is_nvfp4 else head_size
        )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Scatter K/V using the same layout and scales as the fused writer."""
        key_cache, value_cache = kv_cache.transpose(1, 2).split(
            self.cache_head_size, dim=-1
        )
        if self.is_nvfp4:
            qsa_store_nvfp4_cache(key_cache, slot_mapping, key)
            qsa_store_nvfp4_cache(value_cache, slot_mapping, value)
            return
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            # The XPU cache op takes "auto" for an unquantized cache.
            self.kv_cache_dtype
            if is_quantized_kv_cache(self.kv_cache_dtype)
            else "auto",
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSAXpuMetadata,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output_gate: torch.Tensor,
        block_indices: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Run sparse attention over the owner's indexer-selected K/V rows."""
        num_tokens = attn_metadata.num_actual_tokens
        # No zero fill: the kernel writes every actual row (empty selections
        # included), and padding rows only feed row-wise ops, never sampled
        # outputs — same contract as the other attention backends.
        if num_tokens == 0:
            return output
        # Decode rows lead the batch and take the decode tile configs.
        num_decode_tokens = attn_metadata.num_decode_tokens
        for rows, prefill in (
            (slice(0, num_decode_tokens), False),
            (slice(num_decode_tokens, num_tokens), True),
        ):
            self.attend(
                layer,
                query[rows],
                kv_cache,
                block_indices[rows],
                attn_metadata.block_table,
                token_to_req[rows],
                prefill,
                output[rows],
                output_gate[rows],
                positions=positions[rows],
            )
        return output

    def attend(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        selected_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output: torch.Tensor,
        output_gate: torch.Tensor,
        positions: torch.Tensor | None = None,
    ) -> None:
        if query.shape[0] == 0:
            return
        key_cache, value_cache = kv_cache.transpose(1, 2).split(
            self.cache_head_size, dim=-1
        )
        k_scale = v_scale = None
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            # The cache is allocated as uint8; reinterpret the e4m3 bytes (same
            # itemsize, so shape and strides are preserved).
            key_cache = key_cache.view(torch.float8_e4m3fn)
            value_cache = value_cache.view(torch.float8_e4m3fn)
            k_scale = layer._k_scale_float
            v_scale = layer._v_scale_float
        if query.dtype != layer.q_dtype or key_cache.dtype not in (
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16 Q and K/V, FP8-e4m3 Q and K/V, "
                "or BF16 Q and NVFP4 K/V"
            )
        qsa_sparse_paged_attention(
            query,
            key_cache,
            value_cache,
            selected_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            output,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
            positions=positions,
            compress_ratio=layer.indexer.compress_ratio,
        )


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA indexer branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        topk_indices_buffer: torch.Tensor,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")
        if cache_config.cache_dtype == "nvfp4":
            architecture = model_config.architecture
            speculative_config = vllm_config.speculative_config
            if (
                architecture == "Qwen4ExpMTP"
                and speculative_config is not None
                and speculative_config.target_model_config is not None
            ):
                architecture = speculative_config.target_model_config.architecture
            if architecture != "Qwen4MoeForConditionalGeneration":
                raise NotImplementedError(
                    "QSA QAT NVFP4 KV cache requires Qwen4MoeForConditionalGeneration"
                )
        if cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
            "nvfp4",
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA on XPU requires a BF16, FP8-e4m3 or NVFP4 main KV cache"
            )
        if vllm_config.attention_config.hisparse_config is not None:
            raise NotImplementedError("Qwen4Exp QSA on XPU does not support HiSparse")
        if getattr(quant_config, "kv_cache_scheme", None) is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        # Decode/verify batches have at most 1 + num_spec query tokens per
        # request; use_prefill_config (max_query_len > this) steers the
        # config table. Shorter batches take the decode profile — harmless,
        # the difference is tile-shape tuning, not correctness.
        self._max_decode_query_len = 1 + vllm_config.num_speculative_tokens
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor(vllm_config),
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        # Read by Qwen3NextAttention._project_qkv_gate; the fused QK-norm/RoPE/gate
        # kernel is not validated for this model on XPU, so the eager path runs.
        self.use_fused_qk_norm_rope_gate = False

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        # uint8 storage must hold e4m3 or nvfp4 bytes (not, e.g., fp8_e5m2).
        if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.uint8) or (
            self.kv_cache_torch_dtype == torch.uint8
            and self.kv_cache_dtype not in ("fp8", "fp8_e4m3", "nvfp4")
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16, FP8-e4m3, or NVFP4 (uint8) cache storage"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        self.attn_backend = Qwen4ExpQSABackend
        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            self.kv_cache_dtype,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        self.block_topk = self.indexer.token_topk // self.indexer.compress_ratio
        # An FP8 cache takes FP8 Q with unit scale; BF16 and NVFP4 keep BF16 Q.
        self.q_dtype = (
            torch.float8_e4m3fn
            if self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            else torch.bfloat16
        )
        # Without a quant config here (BF16, or ModelOpt FP4, which keeps
        # attention in BF16) the fused layer is unquantized. Otherwise the
        # indexer shares the q/k/v GEMM only if it uses the same quant method.
        fused_quant_config = model.without_modelopt_fp4(quant_config)
        projection_method = type(self.qkv_proj.quant_method)
        self.fuse_indexer_projection = vllm_config.lora_config is None and (
            fused_quant_config is None
            or projection_method is type(self.indexer.index_qk_proj.quant_method)
        )
        if self.fuse_indexer_projection:
            self.index_qk_size = self.indexer.index_qk_proj.output_size
            self.qkv_proj = Qwen4ExpQSAQKVIndexerLinear(
                self.qkv_proj,
                self.index_qk_size,
                fused_quant_config,
            )
            del self.indexer.index_qk_proj

        # Shared across QSA layers (and with the MTP draft): each row's
        # selected compressed block IDs.
        self.topk_indices_buffer = topk_indices_buffer
        # MTP draft layers only: the query position each top-k row was selected
        # at, so skip_topk steps reuse step 0's open-group tail with its blocks.
        # None elsewhere: attention reads the batch's logical positions.
        self.topk_positions_buffer: torch.Tensor | None = None

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def process_weights_after_loading(self) -> None:
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = None
        if self.fuse_indexer_projection:
            mapper = WeightsMapper(
                orig_to_new_stacked={
                    "indexer.index_qk_proj.": ("qkv_proj.", 3),
                }
            )
        return AutoWeightsLoader(self).load_weights(weights, mapper=mapper)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=self.indexer.output_width,
            is_index_group_leader=True,
            # NVFP4 rows are packed data + scales per head: 2 * (D/2 + D/16) bytes.
            state_content_bytes=(
                2 * self.impl.cache_head_size if self.impl.is_nvfp4 else None
            ),
        )
        return FullAttentionManager.layer_config(spec)

    @eager_break_during_capture
    def _run_qsa(
        self,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
        output_gate: torch.Tensor,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            # Profiling/dummy run: the indexer allocates its selection scratch
            # on demand, so touch its peak here for the memory profiler (as
            # sparse_attn_indexer does): the prefill logits budget or the
            # worst-case decode logits [decode tokens, compressed columns],
            # plus the top-k workspace.
            logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
            cfg = get_current_vllm_config_or_none()
            if cfg is not None:
                spec = cfg.speculative_config
                num_spec = spec.num_speculative_tokens if spec is not None else 0
                decode_tokens = min(
                    cfg.scheduler_config.max_num_seqs * (num_spec + 1),
                    cfg.scheduler_config.max_num_batched_tokens,
                )
                block_size = cfg.cache_config.block_size
                columns = cdiv(cfg.model_config.max_model_len, block_size) * cdiv(
                    block_size, self.indexer.compress_ratio
                )
                logits_bytes = max(logits_bytes, decode_tokens * columns * 4)
            _ = torch.empty(
                logits_bytes + _TOPK_WORKSPACE_BYTES,
                dtype=torch.uint8,
                device=output.device,
            )
            output.zero_()
            return
        main_metadata = cast(Qwen4ExpQSAXpuMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        indexer_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        main_kv_cache = self.kv_cache
        slot_mapping = main_metadata.slot_mapping
        selected = self.indexer(
            projected_qk,
            positions,
            self.topk_indices_buffer[:num_tokens],
        )
        if selected.shape != (num_tokens, self.indexer.block_topk):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        positions_buffer = self.topk_positions_buffer
        if positions_buffer is None:
            selected_positions = indexer_metadata.logical_positions[:num_tokens]
        else:
            if not self.indexer.skip_topk:
                positions_buffer[:num_tokens].copy_(
                    indexer_metadata.logical_positions[:num_tokens]
                )
            selected_positions = positions_buffer[:num_tokens]
        num_rows = slot_mapping.shape[0]
        self.impl.do_kv_cache_update(
            self, key[:num_rows], value[:num_rows], main_kv_cache, slot_mapping
        )
        if query.dtype != self.q_dtype:
            query = query[:num_tokens].to(self.q_dtype)
        self.impl.forward(
            self,
            query,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=indexer_metadata.token_to_req,
            use_prefill_config=main_metadata.max_query_len > self._max_decode_query_len,
            output_gate=output_gate,
            block_indices=selected,
            positions=selected_positions,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        if self.fuse_indexer_projection:
            qkv, projected_qk = qkv.split(
                [2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1
            )
        else:
            projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        assert gate is not None
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
        self._run_qsa(
            projected_qk,
            positions,
            query,
            key,
            value,
            attn_output,
            gate,
        )
        flat_output = attn_output.view(num_tokens, -1)
        output, _ = self.o_proj(flat_output)
        return output


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSABackend",
    "Qwen4ExpQSAImpl",
]
