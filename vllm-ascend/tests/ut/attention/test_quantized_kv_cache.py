# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheSpec, MambaSpec, get_kv_quant_mode

from vllm_ascend.attention.quantized_kv_cache import (
    FP8_E4M3,
    INT4_PER_TOKEN_HEAD,
    INT8_PER_TOKEN_HEAD,
    _decode_e4m3,
    _encode_e4m3,
    read_quantized_kv_cache,
    view_quantized_kv_cache,
    write_quantized_kv_cache,
)
from vllm_ascend.attention.quantized_kv_config import configure_quantized_kv_specs, reshape_quantized_kv_cache

NUM_BLOCKS = 4
BLOCK_SIZE = 2
NUM_HEADS = 2
HEAD_SIZE = 4
CACHE_LAYOUTS = [
    (INT8_PER_TOKEN_HEAD, HEAD_SIZE, 4),
    (INT4_PER_TOKEN_HEAD, HEAD_SIZE // 2, 4),
    (FP8_E4M3, HEAD_SIZE, 2),
]


@pytest.mark.parametrize("gdn_page_bytes", [0, 64])
@pytest.mark.parametrize("cache_dtype,stored_head_size,num_views", CACHE_LAYOUTS)
def test_quantized_kv_cache_views_use_budgeted_storage(cache_dtype, stored_head_size, num_views, gdn_page_bytes):
    attention = FullAttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=NUM_HEADS,
        head_size=HEAD_SIZE,
        dtype=STR_DTYPE_TO_TORCH_DTYPE[cache_dtype],
        kv_quant_mode=get_kv_quant_mode(cache_dtype),
    )
    specs: dict[str, KVCacheSpec] = {"attn": attention}
    if gdn_page_bytes:
        specs["gdn"] = MambaSpec(
            block_size=BLOCK_SIZE,
            shapes=((gdn_page_bytes // torch.float32.itemsize,),),
            dtypes=(torch.float32,),
        )
    specs = configure_quantized_kv_specs(specs, {"attn"}, cache_dtype)

    scale_bytes = torch.float32.itemsize if num_views == 4 else 0
    page_size = 2 * BLOCK_SIZE * NUM_HEADS * (stored_head_size + scale_bytes) + gdn_page_bytes
    assert all(spec.page_size_bytes == page_size for spec in specs.values())
    padded_attention = specs["attn"]
    assert isinstance(padded_attention, FullAttentionSpec)
    raw = torch.full((NUM_BLOCKS * padded_attention.page_size_bytes,), 21, dtype=torch.int8)
    cache = reshape_quantized_kv_cache(raw, padded_attention, BLOCK_SIZE, NUM_BLOCKS, cache_dtype)
    key, value = cache[:2]
    assert len(cache) == num_views
    assert key.dtype == value.dtype == torch.int8
    assert key.shape[-1] == value.shape[-1] == stored_head_size
    assert all(scale.dtype == torch.float32 for scale in cache[2:])
    for tensor in cache:
        assert tensor.is_contiguous()
        assert tensor.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
        tensor.zero_()

    gdn_bytes = gdn_page_bytes * NUM_BLOCKS
    assert torch.all(raw[:gdn_bytes] == 21)
    assert torch.all(raw[gdn_bytes:] == 0)


@pytest.mark.parametrize("cache_dtype,stored_head_size,num_views", CACHE_LAYOUTS)
def test_quantized_kv_prefill_and_decode_across_blocks(cache_dtype, stored_head_size, num_views):
    scale_bytes = torch.float32.itemsize if num_views == 4 else 0
    page_size = 2 * BLOCK_SIZE * NUM_HEADS * (stored_head_size + scale_bytes)
    raw = torch.zeros(NUM_BLOCKS * page_size, dtype=torch.int8)
    cache = view_quantized_kv_cache(raw, page_size, (NUM_BLOCKS, BLOCK_SIZE, NUM_HEADS, HEAD_SIZE), cache_dtype)
    key = torch.tensor(
        [
            [[0, 0, 0, 0], [-4, 2.25, 1, 4]],
            [[-3, 1, 0, 3], [-1, 0, 1, 1]],
            [[-2, 1, 0, 2], [-8, 3, 5, 8]],
            [[32, 32, 32, 32], [64, 64, 64, 64]],
        ],
        dtype=torch.bfloat16,
    )
    value = key.flip(-1) * 2
    fp8_scales = (0.25, 0.5) if cache_dtype == FP8_E4M3 else (1.0, 1.0)
    # Request 0 prefills physical block 2 and request 1 uses physical block 3.
    # A padding entry must never overwrite the final slot.
    write_quantized_kv_cache(key, value, cache, torch.tensor([4, 5, 6, -1]), cache_dtype, fp8_scales)
    assert not cache[0][-1, -1].any()
    if cache_dtype == INT4_PER_TOKEN_HEAD:
        # [-4, 2.25, 1, 4] quantizes to [-7, 4, 2, 7] in adjacent signed nibbles.
        assert cache[0][2, 0, 1].tolist() == [0x49, 0x72]
    elif cache_dtype == FP8_E4M3:
        expected = (key[0].float() / fp8_scales[0]).to(torch.float8_e4m3fn).view(torch.int8)
        torch.testing.assert_close(cache[0][2, 0], expected)
    else:
        assert cache[2][2, 0, 0] > 0

    # Request 0 decodes into physical block 1. Request 1 reuses its cache.
    write_quantized_kv_cache(key[3:], value[3:], cache, torch.tensor([2]), cache_dtype, fp8_scales)
    gathered_key, gathered_value, kv_ends = read_quantized_kv_cache(
        cache, torch.tensor([[2, 1], [3, -1]], dtype=torch.int32), [3, 1], torch.bfloat16, cache_dtype, fp8_scales
    )
    order = [0, 1, 3, 2]
    assert kv_ends == [3, 4]
    assert gathered_key.dtype == gathered_value.dtype == torch.bfloat16
    tolerance = {INT4_PER_TOKEN_HEAD: 0.6, INT8_PER_TOKEN_HEAD: 0.04, FP8_E4M3: 0.0}[cache_dtype]
    torch.testing.assert_close(gathered_key, key[order], atol=tolerance, rtol=0)
    torch.testing.assert_close(gathered_value, value[order], atol=2 * tolerance, rtol=0)


def test_e4m3_matches_torch_bytes_at_ties_subnormals_and_saturation():
    finite = torch.arange(127, dtype=torch.int8).view(torch.float8_e4m3fn).float()
    midpoints = (finite[:-1] + finite[1:]) / 2
    positive = torch.cat((finite, midpoints, torch.tensor([500.0, float("inf"), float("nan")])))
    values = torch.cat((positive, -positive))
    expected = values.clamp(-448, 448).to(torch.float8_e4m3fn)
    encoded = _encode_e4m3(values)
    torch.testing.assert_close(encoded, expected.view(torch.int8))
    torch.testing.assert_close(_decode_e4m3(encoded), expected.float(), rtol=0, atol=0, equal_nan=True)
