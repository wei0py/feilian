# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm_ascend.attention.int8_kv_cache import read_int8_kv_cache, view_int8_kv_cache, write_int8_kv_cache

NUM_BLOCKS = 4
BLOCK_SIZE = 2
NUM_HEADS = 2
HEAD_SIZE = 4
KV_PAGE_BYTES = 2 * BLOCK_SIZE * NUM_HEADS * (HEAD_SIZE + torch.float32.itemsize)


@pytest.mark.parametrize("gdn_page_bytes", [0, 64])
def test_int8_kv_cache_views_use_budgeted_storage(gdn_page_bytes):
    page_size = KV_PAGE_BYTES + gdn_page_bytes
    raw = torch.full((NUM_BLOCKS * page_size,), 21, dtype=torch.int8)
    key, value, key_scale, value_scale = view_int8_kv_cache(
        raw, page_size, (NUM_BLOCKS, BLOCK_SIZE, NUM_HEADS, HEAD_SIZE)
    )
    assert key.dtype == value.dtype == torch.int8
    assert key_scale.dtype == value_scale.dtype == torch.float32
    for tensor in (key, value, key_scale, value_scale):
        assert tensor.is_contiguous()
        assert tensor.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
        tensor.zero_()

    gdn_bytes = gdn_page_bytes * NUM_BLOCKS
    assert torch.all(raw[:gdn_bytes] == 21)
    assert torch.all(raw[gdn_bytes:] == 0)


def test_int8_kv_prefill_and_decode_across_blocks():
    raw = torch.zeros(NUM_BLOCKS * KV_PAGE_BYTES, dtype=torch.int8)
    cache = view_int8_kv_cache(raw, KV_PAGE_BYTES, (NUM_BLOCKS, BLOCK_SIZE, NUM_HEADS, HEAD_SIZE))
    key = torch.tensor(
        [
            [[0, 0, 0, 0], [-4, 2, 1, 4]],
            [[-3, 1, 0, 3], [-1, 0, 1, 1]],
            [[-2, 1, 0, 2], [-8, 3, 5, 8]],
            [[32, 32, 32, 32], [64, 64, 64, 64]],
        ],
        dtype=torch.bfloat16,
    )
    value = key.flip(-1) * 2
    # Request 0 prefills physical block 2 and request 1 uses physical block 3.
    # A padding entry must never overwrite the final slot.
    write_int8_kv_cache(key, value, cache, torch.tensor([4, 5, 6, -1]))
    assert not cache[0][-1, -1].any()
    assert cache[2][2, 0, 0] > 0

    # Request 0 decodes into physical block 1. Request 1 reuses its cache.
    write_int8_kv_cache(key[3:], value[3:], cache, torch.tensor([2]))
    gathered_key, gathered_value, kv_ends = read_int8_kv_cache(
        cache, torch.tensor([[2, 1], [3, -1]], dtype=torch.int32), [3, 1], torch.bfloat16
    )
    order = [0, 1, 3, 2]
    assert kv_ends == [3, 4]
    assert gathered_key.dtype == gathered_value.dtype == torch.bfloat16
    torch.testing.assert_close(gathered_key, key[order], atol=0.04, rtol=0)
    torch.testing.assert_close(gathered_value, value[order], atol=0.08, rtol=0)
