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

"""Eager Ascend attention with quantized KV storage and model-dtype FIA."""

import torch
import torch_npu
from vllm.logger import logger
from vllm.v1.attention.backend import AttentionLayer, AttentionType

from vllm_ascend.attention.attention_v1 import (
    AscendAttentionBackend,
    AscendAttentionBackendImpl,
    AscendMetadata,
)
from vllm_ascend.attention.quantized_kv_cache import (
    FP8_E4M3,
    QUANTIZED_KV_DTYPES,
    QuantizedKVCache,
    read_quantized_kv_cache,
    write_quantized_kv_cache,
)
from vllm_ascend.memcache_comm_fence import record_attention_compute_start


class AscendQuantizedKVBackend(AscendAttentionBackend):
    # Inherit CUSTOM as the vLLM enum name. The platform selects the class by path.
    supported_kv_cache_dtypes = list(QUANTIZED_KV_DTYPES)

    @staticmethod
    def get_impl_cls() -> type["AscendQuantizedKVImpl"]:
        return AscendQuantizedKVImpl


class AscendQuantizedKVImpl(AscendAttentionBackendImpl):
    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: QuantizedKVCache,
        attn_metadata: AscendMetadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.attn_type != AttentionType.DECODER:
            return super().forward(
                layer, query, key, value, kv_cache, attn_metadata, output, output_scale, output_block_scale
            )

        assert output is not None, "Output tensor must be provided."
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Ascend quantized KV does not support fused output quantization.")
        if attn_metadata is None:
            return output.zero_()

        metadata = attn_metadata
        cache = kv_cache
        num_tokens = metadata.num_actual_tokens
        if num_tokens == 0:
            return output.zero_()

        cache_dtype = self.kv_cache_dtype
        fp8_scales = (layer._k_scale_float, layer._v_scale_float)
        if cache_dtype != FP8_E4M3:
            assert fp8_scales == (1.0, 1.0)

        if key is not None and value is not None and self.kv_sharing_target_layer_name is None:
            write_quantized_kv_cache(
                key[:num_tokens], value[:num_tokens], cache, metadata.slot_mapping[:num_tokens], cache_dtype, fp8_scales
            )
            logger.info_once(
                "Ascend quantized KV write: format=%s, storage=%s/%s, bytes_per_head=%d, scales=%s",
                cache_dtype,
                cache[0].dtype,
                cache[1].dtype,
                cache[0].shape[-1],
                "per-tensor FP32" if cache_dtype == FP8_E4M3 else "per-token-head FP32",
            )

        record_attention_compute_start()
        query_ends = [end for end in metadata.actual_seq_lengths_q if end <= num_tokens]
        assert query_ends and query_ends[-1] == num_tokens
        key, value, kv_ends = read_quantized_kv_cache(
            cache,
            metadata.block_tables,
            metadata.seq_lens_list[: len(query_ends)],
            query.dtype,
            cache_dtype,
            fp8_scales,
        )
        attn_output, _ = torch_npu.npu_fused_infer_attention_score(
            query=query[:num_tokens].contiguous(),
            key=key,
            value=value,
            atten_mask=metadata.attn_mask,
            input_layout="TND",
            actual_seq_lengths=query_ends,
            actual_seq_lengths_kv=kv_ends,
            num_key_value_heads=self.num_kv_heads,
            num_heads=self.num_heads,
            scale=self.scale,
            sparse_mode=3,
        )
        output[:num_tokens] = attn_output.view(num_tokens, self.num_heads, self.head_size)
        output[num_tokens:].zero_()
        logger.info_once(
            "Ascend quantized KV read: format=%s, storage=%s/%s, state=%s, compute=%s",
            cache_dtype,
            cache[0].dtype,
            cache[1].dtype,
            metadata.attn_state.name,
            query.dtype,
        )
        return output
