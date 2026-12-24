#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#

"""Configuration and cache allocation hooks for the Ascend quantized KV backend."""

from dataclasses import replace
from typing import TYPE_CHECKING, TypeGuard

import torch
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import AttentionSpec, FullAttentionSpec, KVCacheSpec, MambaSpec, get_kv_quant_mode

from vllm_ascend import envs
from vllm_ascend.attention.quantized_kv_cache import (
    FP8_E4M3,
    INT4_PER_TOKEN_HEAD,
    INT8_PER_TOKEN_HEAD,
    QuantizedKVCache,
    view_quantized_kv_cache,
)
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_ascend.ascend_config import AscendConfig


SUPPORTED_DEVICES = (AscendDeviceType.A2, AscendDeviceType.A3)


def uses_quantized_kv_backend(cache_dtype: str | None, use_mla: bool) -> bool:
    return cache_dtype == INT8_PER_TOKEN_HEAD or (
        cache_dtype in (INT4_PER_TOKEN_HEAD, FP8_E4M3) and not use_mla and get_ascend_device_type() in SUPPORTED_DEVICES
    )


def validate_quantized_kv_config(vllm_config: "VllmConfig", ascend_config: "AscendConfig") -> None:
    cache_config = vllm_config.cache_config
    cache_dtype = cache_config.cache_dtype
    model_config = vllm_config.model_config
    parallel_config = vllm_config.parallel_config
    if get_ascend_device_type() not in SUPPORTED_DEVICES:
        raise ValueError(f"Ascend {cache_dtype} is supported on Atlas A2 (910B) and A3 (910C).")
    if not model_config.enforce_eager or cache_config.enable_prefix_caching:
        raise ValueError(f"Ascend {cache_dtype} requires --enforce-eager --no-enable-prefix-caching.")
    if (
        vllm_config.use_v2_model_runner
        or ascend_config.xlite_graph_config.enabled
        or vllm_config.speculative_config is not None
        or vllm_config.kv_transfer_config is not None
        or cache_config.kv_offloading_size is not None
        or envs.VLLM_ASCEND_ENABLE_AGENT_HINT
    ):
        raise ValueError(
            f"Ascend {cache_dtype} requires model runner V1 and local KV, "
            "with xLite, speculative decoding and Feilian Agent Hint disabled."
        )
    if (
        parallel_config.tensor_parallel_size != 1
        or parallel_config.pipeline_parallel_size != 1
        or parallel_config.data_parallel_size != 1
        or parallel_config.prefill_context_parallel_size != 1
        or parallel_config.decode_context_parallel_size != 1
    ):
        raise ValueError(f"Ascend {cache_dtype} currently requires a single NPU.")
    if (
        model_config.use_mla
        or model_config.runner_type != "generate"
        or model_config.dtype not in (torch.bfloat16, torch.float16)
        or model_config.quantization is not None
        or model_config.is_mm_prefix_lm
        or cache_config.kv_cache_dtype_skip_layers
        or vllm_config.attention_config.backend not in (None, AttentionBackendEnum.CUSTOM)
        or vllm_config.attention_config.use_non_causal
    ):
        raise ValueError(
            f"Ascend {cache_dtype} requires an unquantized BF16/FP16 model with standard causal decoder attention."
        )
    if cache_dtype == FP8_E4M3 and cache_config.calculate_kv_scales:
        raise ValueError(f"Ascend {cache_dtype} requires --calculate-kv-scales disabled.")


def is_quantized_kv_spec(spec: KVCacheSpec, cache_dtype: str) -> TypeGuard[FullAttentionSpec]:
    return isinstance(spec, FullAttentionSpec) and spec.kv_quant_mode == get_kv_quant_mode(cache_dtype)


def configure_quantized_kv_specs(
    kv_cache_spec: dict[str, KVCacheSpec],
    attn_layer_names: set[str],
    cache_dtype: str,
) -> dict[str, KVCacheSpec]:
    attn_specs = [kv_cache_spec[layer_name] for layer_name in attn_layer_names]
    if not attn_specs or any(
        not is_quantized_kv_spec(spec, cache_dtype)
        or spec.dtype != STR_DTYPE_TO_TORCH_DTYPE[cache_dtype]
        or spec.head_size != spec.head_size_v
        or spec.head_size > 256
        or (cache_dtype == INT4_PER_TOKEN_HEAD and spec.head_size % 2 != 0)
        or spec.sliding_window is not None
        or spec.attention_chunk_size is not None
        or spec.non_causal
        for spec in attn_specs
    ):
        raise ValueError(f"Ascend {cache_dtype} requires standard full decoder attention (head size <= 256).")

    mamba_specs = [spec for spec in kv_cache_spec.values() if isinstance(spec, MambaSpec)]
    if mamba_specs:
        # The hybrid allocator gives attention and GDN the same raw buffer.
        # Budget disjoint contiguous regions: GDN at the start, quantized KV at the end.
        mamba_bytes = max(spec.page_size_bytes for spec in mamba_specs)
        kv_bytes = max(spec.page_size_bytes for spec in attn_specs)
        hybrid_page_size = round_up(mamba_bytes + kv_bytes, torch.float32.itemsize)
        kv_cache_spec = {name: replace(spec, page_size_padded=hybrid_page_size) for name, spec in kv_cache_spec.items()}
    return kv_cache_spec


def reshape_quantized_kv_cache(
    raw: torch.Tensor,
    spec: AttentionSpec,
    kernel_block_size: int,
    min_num_blocks: int,
    cache_dtype: str,
) -> QuantizedKVCache:
    page_size = spec.page_size_bytes
    num_blocks = raw.numel() // page_size
    assert num_blocks >= min_num_blocks
    blocks_per_page = spec.block_size // kernel_block_size
    return view_quantized_kv_cache(
        raw,
        page_size,
        (num_blocks * blocks_per_page, kernel_block_size, spec.num_kv_heads, spec.head_size),
        cache_dtype,
    )
