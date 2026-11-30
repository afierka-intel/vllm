# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side switches and tuning helpers of the Flint XPU Triton kernels.

Every kernel has a fixed pointer launch and an autotuned launch (RFC
https://github.com/vllm-project/vllm/issues/42545). The autotuned launch
takes the kernel's tensor-descriptor path where `use_tensor_descriptor()`
holds (`VLLM_TRITON_USE_TD`; unset = on for XPU) and the operands can back a
descriptor. The first config of every tuned list is the fixed launch config,
so `VLLM_TRITON_FORCE_FIRST_CONFIG=1` runs the fixed configs without timing.

First use of a tuning key (shape class, path and token bucket) compiles and
times each config that survives pruning, about a second per key for these
row kernels; the picks persist on disk (`TRITON_CACHE_AUTOTUNING=1`, set by
vLLM).
"""

import functools

# Token-count buckets of the tuning keys: the best rows-per-program tile
# changes with the token count, timing every count would retune per batch.
_TOKEN_BUCKETS = (1, 4, 16, 64, 256, 1024, 4096)


@functools.cache
def use_kernel_autotune() -> bool:
    """Whether the kernels take their autotuned launches: always, unless
    `VLLM_BATCH_INVARIANT` is set. A timing-based pick can differ from run to
    run, so that mode runs the fixed pointer launches."""
    from vllm import envs

    return not envs.VLLM_BATCH_INVARIANT


def use_kernel_td(*tensors) -> bool:
    """Whether a tuned launch takes its tensor-descriptor path for these
    operands (`None` entries are ignored)."""
    from vllm.triton_utils import tensor_descriptor_compatible, use_tensor_descriptor

    return (
        use_kernel_autotune()
        and use_tensor_descriptor()
        and tensor_descriptor_compatible(*tensors)
    )


def token_bucket(tokens: int) -> int:
    """Smallest bucket holding `tokens` (the largest bucket above it)."""
    return next((b for b in _TOKEN_BUCKETS if tokens <= b), _TOKEN_BUCKETS[-1] * 4)
