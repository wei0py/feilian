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

"""Eager INT8 KV storage for standard Ascend decoder attention."""

from itertools import accumulate

import torch

INT8_PER_TOKEN_HEAD = "int8_per_token_head"
INT8_MAX = torch.iinfo(torch.int8).max
MIN_KV_SCALE = 1e-6

Int8KVCache = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


def view_int8_kv_cache(
    raw: torch.Tensor,
    page_size: int,
    shape: tuple[int, int, int, int],
) -> Int8KVCache:
    """Take contiguous K, V and FP32 scale views from the end of the allocation."""
    num_blocks, block_size, num_heads, head_size = shape
    num_slots = num_blocks * block_size * num_heads
    data_bytes = num_slots * head_size
    scale_bytes = num_slots * torch.float32.itemsize
    kv_bytes = 2 * (data_bytes + scale_bytes)
    assert raw.numel() % page_size == 0 and kv_bytes <= raw.numel()
    payload = raw[-kv_bytes:]
    key = payload[:data_bytes].view(shape)
    value = payload[data_bytes : 2 * data_bytes].view(shape)
    key_scale, value_scale = payload[2 * data_bytes :].view(torch.float32).view(2, *shape[:-1]).unbind()
    return key, value, key_scale, value_scale


def write_int8_kv_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: Int8KVCache,
    slot_mapping: torch.Tensor,
) -> None:
    """Quantize each K/V head independently and write both payload and scale."""
    key_cache, value_cache, key_scale, value_scale = cache
    valid = slot_mapping >= 0
    slots = slot_mapping[valid].to(torch.long)
    for source, data_cache, scale_cache in (
        (key, key_cache, key_scale),
        (value, value_cache, value_scale),
    ):
        tokens = source[valid].float()
        scales = (tokens.abs().amax(dim=-1) / INT8_MAX).clamp_min_(MIN_KV_SCALE)
        quantized = (tokens / scales.unsqueeze(-1)).round_().clamp_(-INT8_MAX, INT8_MAX).to(torch.int8)
        data_cache.flatten(0, 1).index_copy_(0, slots, quantized)
        scale_cache.flatten(0, 1).index_copy_(0, slots, scales)


def read_int8_kv_cache(
    cache: Int8KVCache,
    block_tables: torch.Tensor,
    seq_lens: list[int],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Gather active physical slots and dequantize to packed TND K/V."""
    key_cache, value_cache, key_scale, value_scale = cache
    block_size = key_cache.shape[1]
    positions = torch.arange(max(seq_lens), device=block_tables.device, dtype=torch.long)
    block_offsets = positions // block_size
    token_offsets = positions % block_size
    slots = torch.cat(
        [
            table.index_select(0, block_offsets[:length]).to(torch.long) * block_size + token_offsets[:length]
            for table, length in zip(block_tables, seq_lens)
        ]
    )

    def dequantize(data: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        quantized = data.flatten(0, 1).index_select(0, slots)
        scales = scale.flatten(0, 1).index_select(0, slots)
        return (quantized.float() * scales.unsqueeze(-1)).to(dtype)

    return dequantize(key_cache, key_scale), dequantize(value_cache, value_scale), list(accumulate(seq_lens))
