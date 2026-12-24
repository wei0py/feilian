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

"""Byte-backed KV storage for eager Ascend decoder attention."""

from itertools import accumulate

import torch

INT8_PER_TOKEN_HEAD = "int8_per_token_head"
INT4_PER_TOKEN_HEAD = "int4_per_token_head"
FP8_E4M3 = "fp8_e4m3"
QUANTIZED_KV_DTYPES = (INT8_PER_TOKEN_HEAD, INT4_PER_TOKEN_HEAD, FP8_E4M3)
INT8_MAX = torch.iinfo(torch.int8).max
INT4_MAX = 7
INT4_MASK = 0xF
INT4_BITS = 4
E4M3_MAX = 448.0
E4M3_MIN_NORMAL_EXPONENT = -6
E4M3_MANTISSA_BITS = 3
E4M3_EXPONENT_BIAS = 7
E4M3_SIGN_BIT = 0x80
E4M3_NAN = 0x7F
FP32_EXPONENT_BIAS = 127
FP32_MANTISSA_BITS = 23
MIN_KV_SCALE = 1e-6

QuantizedKVCache = tuple[torch.Tensor, ...]


def view_quantized_kv_cache(
    raw: torch.Tensor,
    page_size: int,
    shape: tuple[int, int, int, int],
    cache_dtype: str,
) -> QuantizedKVCache:
    """Take contiguous K/V and optional FP32 scale views from the end of the allocation."""
    num_blocks, block_size, num_heads, head_size = shape
    num_slots = num_blocks * block_size * num_heads
    if cache_dtype == INT4_PER_TOKEN_HEAD:
        assert head_size % 2 == 0
        head_size //= 2
    data_bytes = num_slots * head_size
    has_slot_scales = cache_dtype != FP8_E4M3
    scale_bytes = num_slots * torch.float32.itemsize if has_slot_scales else 0
    kv_bytes = 2 * (data_bytes + scale_bytes)
    assert raw.numel() % page_size == 0 and kv_bytes <= raw.numel()
    payload = raw[raw.numel() - kv_bytes :]
    storage_shape = (*shape[:-1], head_size)
    key = payload[:data_bytes].view(storage_shape)
    value = payload[data_bytes : 2 * data_bytes].view(storage_shape)
    if not has_slot_scales:
        return key, value
    key_scale, value_scale = payload[2 * data_bytes :].view(torch.float32).view(2, *shape[:-1]).unbind()
    return key, value, key_scale, value_scale


def _encode_e4m3(values: torch.Tensor) -> torch.Tensor:
    """Encode E4M3FN bytes with FP32 arithmetic and round-to-nearest-even."""
    is_nan = values.isnan()
    magnitude = values.abs().clamp_max_(E4M3_MAX).masked_fill_(is_nan, 0.0)
    exponent = (magnitude.view(torch.int32) >> FP32_MANTISSA_BITS) - FP32_EXPONENT_BIAS
    exponent.clamp_min_(E4M3_MIN_NORMAL_EXPONENT)
    # Normal steps are 2**(exponent - 3). Use the minimum normal step for subnormals.
    step = ((exponent + FP32_EXPONENT_BIAS - E4M3_MANTISSA_BITS) << FP32_MANTISSA_BITS).view(torch.float32)
    mantissa = (magnitude / step).round_().int()
    code = ((exponent + E4M3_EXPONENT_BIAS - 1) << E4M3_MANTISSA_BITS) + mantissa
    code.masked_fill_(is_nan, E4M3_NAN)
    # Signed byte storage lets both index_copy_ and index_select use the INT8 path.
    return (code - (values.view(torch.int32) < 0).int() * E4M3_SIGN_BIT).to(torch.int8)


def _decode_e4m3(data: torch.Tensor) -> torch.Tensor:
    code = data.int() & E4M3_NAN
    exponent = code >> E4M3_MANTISSA_BITS
    hidden_bit = 1 << E4M3_MANTISSA_BITS
    significand = (code & (hidden_bit - 1)) + (exponent != 0).int() * hidden_bit
    step = (
        (exponent.clamp_min(1) + FP32_EXPONENT_BIAS - E4M3_EXPONENT_BIAS - E4M3_MANTISSA_BITS) << FP32_MANTISSA_BITS
    ).view(torch.float32)
    magnitude = (significand.float() * step).masked_fill_(code == E4M3_NAN, float("nan"))
    return torch.where(data < 0, -magnitude, magnitude)


def _pack_int4(quantized: torch.Tensor) -> torch.Tensor:
    low = quantized[..., 0::2] & INT4_MASK
    high = quantized[..., 1::2] * (1 << INT4_BITS)
    return (low + high).to(torch.int8)


def _unpack_int4(data: torch.Tensor) -> torch.Tensor:
    packed = data.int()
    low = packed & INT4_MASK
    low = torch.where(low > INT4_MAX, low - (1 << INT4_BITS), low)
    high = packed >> INT4_BITS
    return torch.stack((low, high), dim=-1).flatten(-2)


def write_quantized_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: QuantizedKVCache,
    slot_mapping: torch.Tensor,
    cache_dtype: str,
    fp8_scales: tuple[float, float] = (1.0, 1.0),
) -> None:
    """Encode each K/V stream and write it to its physical slots."""
    valid = slot_mapping >= 0
    slots = slot_mapping[valid].to(torch.long)
    for index, source in enumerate((key, value)):
        tokens = source[valid].float()
        if cache_dtype == FP8_E4M3:
            quantized = _encode_e4m3(tokens / fp8_scales[index])
        else:
            limit = INT4_MAX if cache_dtype == INT4_PER_TOKEN_HEAD else INT8_MAX
            scales = (tokens.abs().amax(dim=-1) / limit).clamp_min_(MIN_KV_SCALE)
            rounded = (tokens / scales.unsqueeze(-1)).round_().clamp_(-limit, limit)
            quantized = _pack_int4(rounded.int()) if cache_dtype == INT4_PER_TOKEN_HEAD else rounded.to(torch.int8)
            cache[index + 2].flatten(0, 1).index_copy_(0, slots, scales)
        cache[index].flatten(0, 1).index_copy_(0, slots, quantized)


def read_quantized_kv_cache(
    cache: QuantizedKVCache,
    block_tables: torch.Tensor,
    seq_lens: list[int],
    dtype: torch.dtype,
    cache_dtype: str,
    fp8_scales: tuple[float, float] = (1.0, 1.0),
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Gather active physical slots and dequantize to packed TND K/V."""
    block_size = cache[0].shape[1]
    positions = torch.arange(max(seq_lens), device=block_tables.device, dtype=torch.long)
    block_offsets = positions // block_size
    token_offsets = positions % block_size
    slots = torch.cat(
        [
            table.index_select(0, block_offsets[:length]).to(torch.long) * block_size + token_offsets[:length]
            for table, length in zip(block_tables, seq_lens)
        ]
    )

    def dequantize(index: int) -> torch.Tensor:
        quantized = cache[index].flatten(0, 1).index_select(0, slots)
        if cache_dtype == FP8_E4M3:
            return (_decode_e4m3(quantized) * fp8_scales[index]).to(dtype)
        if cache_dtype == INT4_PER_TOKEN_HEAD:
            quantized = _unpack_int4(quantized)
        scales = cache[index + 2].flatten(0, 1).index_select(0, slots)
        return (quantized.float() * scales.unsqueeze(-1)).to(dtype)

    return dequantize(0), dequantize(1), list(accumulate(seq_lens))
