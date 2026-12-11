import os
from dataclasses import replace
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import mlx.core as mx
import mlx.nn as nn

from ....kv_quant import (
    NVFP4_SCHEME,
    kv_quant_scheme_from_env,
    resolve_qsa_indexer_kv_dtype,
)
from ....models.qwen3_5.language import _create_qwen3_5_attention_mask
from ....models.qwen4_exp.language import (
    Qwen4ExpDecoderLayer,
    Qwen4ExpGatedResidual,
    Qwen4ExpRMSNorm,
)
from ....models.qwen4_exp.qsa_kv_cache import QSAKVCache, QSANVFP4KVCache
from ....models.switch_layers import move_expert_projection, split_expert_projection
from ..mtp_base import AutoregressiveMTPDraftModel
from .config import Qwen4ExpMTPConfig

MTP_PREFIXES = ("language_model.mtp.", "model.mtp.", "mtp.")
MTP_EXPERT_PROJECTIONS = {
    "layers.0.mlp.experts.gate_up_proj": (
        "layers.0.mlp.switch_mlp.gate_proj",
        "layers.0.mlp.switch_mlp.up_proj",
    ),
    "layers.0.mlp.experts.down_proj": ("layers.0.mlp.switch_mlp.down_proj",),
}


_MTP_NORM_HEADER = r"""
template <int Width>
inline void mtp_input_norm(
    const device bfloat* x, const device bfloat* weight, device bfloat* out,
    float eps, uint tid, uint lane, uint simd_group,
    threadgroup float* squares_by_group, threadgroup float& inverse
) {
    constexpr uint Reads = Width / 256;
    float values[Reads];
    float squares = 0.0f;
    #pragma unroll
    for (uint j = 0; j < Reads; ++j) {
        values[j] = float(x[tid * Reads + j]);
    }
    #pragma unroll
    for (uint j = 0; j < Reads; ++j) {
        squares += values[j] * values[j];
    }
    squares = simd_sum(squares);
    if (lane == 0) {
        squares_by_group[simd_group] = squares;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float total = simd_sum(lane < 8 ? squares_by_group[lane] : 0.0f);
        if (lane == 0) {
            inverse = metal::precise::rsqrt(total / Width + eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < Reads; ++j) {
        uint col = tid * Reads + j;
        float normalized = values[j] * inverse;
        out[col] = bfloat(normalized * (1.0f + float(weight[col])));
    }
}
"""

_MTP_NORM_SOURCE = r"""
    threadgroup float squares[8];
    threadgroup float inverse;
    uint token = threadgroup_position_in_grid.y;
    if (threadgroup_position_in_grid.z == 0) {
        mtp_input_norm<D>(
            embedding + token * D, embedding_norm, emb_out + token * D, embedding_eps,
            thread_position_in_threadgroup.x, thread_index_in_simdgroup,
            simdgroup_index_in_threadgroup, squares, inverse
        );
    } else {
        mtp_input_norm<4 * D>(
            hidden + token * 4 * D, hidden_norm, hid_out + token * 4 * D, hidden_eps,
            thread_position_in_threadgroup.x, thread_index_in_simdgroup,
            simdgroup_index_in_threadgroup, squares, inverse
        );
    }
"""

_MTP_PROJECT_HEADER = r"""
inline float4 mtp_project_load(const device bfloat* x, uint k, bool aligned) {
    // Metal custom kernels can receive row-contiguous slice views with
    // unaligned base offsets, including live FC weights.
    if (aligned) {
        return float4(reinterpret_cast<const device bfloat4*>(x)[k]);
    }
    using Packed = packed_vec<bfloat, 4>;
    return float4(bfloat4(reinterpret_cast<const device Packed*>(x)[k]));
}

struct MTPProjection {
    float embedding;
    float4 hidden;
};

template <uint D, uint Token>
[[clang::always_inline]] inline MTPProjection mtp_accumulate(
    MTPProjection sum, const device bfloat4* e, const device bfloat4* h,
    uint k, float4 embedding_weight, float4 hidden_weight
) {
    uint hid_col = Token * D + k;
    sum.embedding += dot(embedding_weight, float4(e[Token * D / 4 + k]));
    sum.hidden.x += dot(hidden_weight, float4(h[hid_col]));
    sum.hidden.y += dot(hidden_weight, float4(h[hid_col + D / 4]));
    sum.hidden.z += dot(hidden_weight, float4(h[hid_col + D / 2]));
    sum.hidden.w += dot(hidden_weight, float4(h[hid_col + 3 * D / 4]));
    return sum;
}

template <uint D>
[[clang::always_inline]] inline void mtp_project_store(
    device bfloat* out, uint lane, MTPProjection sum
) {
    bfloat embedding = bfloat(simd_sum(sum.embedding));
    bfloat h0 = bfloat(simd_sum(sum.hidden.x));
    bfloat h1 = bfloat(simd_sum(sum.hidden.y));
    bfloat h2 = bfloat(simd_sum(sum.hidden.z));
    bfloat h3 = bfloat(simd_sum(sum.hidden.w));
    if (lane == 0) {
        out[0] = bfloat(embedding + h0);
        out[D] = bfloat(embedding + h1);
        out[2 * D] = bfloat(embedding + h2);
        out[3 * D] = bfloat(embedding + h3);
    }
}
"""

_MTP_PROJECT_SOURCE = r"""
    uint row = threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    // The normalize kernel's outputs are freshly allocated and all token and
    // stream pitches are multiples of four BF16 elements.
    const device bfloat4* e = reinterpret_cast<const device bfloat4*>(embedding);
    const device bfloat4* h = reinterpret_cast<const device bfloat4*>(hidden);
    const device bfloat* we = embedding_weight + row * D;
    const device bfloat* wh = hidden_weight + row * D;
    const bool e_aligned = (reinterpret_cast<ulong>(we) & (alignof(bfloat4) - 1)) == 0;
    const bool h_aligned = (reinterpret_cast<ulong>(wh) & (alignof(bfloat4) - 1)) == 0;
    // Explicit per-token accumulators keep the FC weight load shared while
    // avoiding private arrays in the multi-token AIR variants.
    MTPProjection sum0 = {}, sum1 = {}, sum2 = {}, sum3 = {};
    for (uint k = lane; k < D / 4; k += 32) {
        float4 embedding_row = mtp_project_load(we, k, e_aligned);
        float4 weight = mtp_project_load(wh, k, h_aligned);
        sum0 = mtp_accumulate<D, 0>(sum0, e, h, k, embedding_row, weight);
        if constexpr (TOKENS > 1) sum1 = mtp_accumulate<D, 1>(sum1, e, h, k, embedding_row, weight);
        if constexpr (TOKENS > 2) sum2 = mtp_accumulate<D, 2>(sum2, e, h, k, embedding_row, weight);
        if constexpr (TOKENS > 3) sum3 = mtp_accumulate<D, 3>(sum3, e, h, k, embedding_row, weight);
    }
    mtp_project_store<D>(out + row, lane, sum0);
    if constexpr (TOKENS > 1) mtp_project_store<D>(out + row + 4 * D, lane, sum1);
    if constexpr (TOKENS > 2) mtp_project_store<D>(out + row + 8 * D, lane, sum2);
    if constexpr (TOKENS > 3) mtp_project_store<D>(out + row + 12 * D, lane, sum3);
"""


@lru_cache(maxsize=1)
def _mtp_input_kernels():
    return (
        mx.fast.metal_kernel(
            name="qwen4_mtp_input_norm",
            input_names=[
                "embedding", "hidden", "embedding_norm", "hidden_norm",
                "embedding_eps", "hidden_eps",
            ],
            output_names=["emb_out", "hid_out"],
            header=_MTP_NORM_HEADER,
            source=_MTP_NORM_SOURCE,
        ),
        mx.fast.metal_kernel(
            name="qwen4_mtp_project_inputs",
            input_names=["embedding", "hidden", "embedding_weight", "hidden_weight"],
            output_names=["out"],
            header=_MTP_PROJECT_HEADER,
            source=_MTP_PROJECT_SOURCE,
        ),
    )


@lru_cache(maxsize=1)
def _mtp_vectorized_gemv_available():
    # This is the GEMV geometry in Qwen4's MLX build. Older/upstream builds
    # can select a different reduction on the same device.
    return (
        hasattr(mx.fast, "gather_qmm_swiglu")
        and mx.device_info().get("architecture", "").endswith("_g17d")
    )


class Qwen4ExpMTPDraftModel(AutoregressiveMTPDraftModel):
    """Standalone runtime for Qwen4's native hyper-connection MTP head.

    The autoregressive draft lifecycle is shared with other MTP heads,
    while input fusion and the decoder block follow Qwen4's released tensors.
    """

    # Reuse the released next-token head autoregressively with the shared
    # adaptive policy, using three drafts as the runtime ceiling.
    default_runtime_block_size = 4
    adaptive_mtp_warmup_rounds = 8
    adaptive_mtp_probe_requested_size = False
    prefer_requested_block_size = False
    uses_target_shared_kv = False

    def __init__(self, config: Qwen4ExpMTPConfig):
        super().__init__(config)
        text_config = config.text_config
        if text_config is None:
            raise ValueError("Qwen4ExpMTPConfig.text_config must be set")

        self.args = text_config
        self._kv_quant_scheme = None
        self._qsa_indexer_kv_dtype = None
        self._target_qsa_cache_options = (None, None)
        hidden_size = text_config.hidden_size
        hc_hidden_size = text_config.hc_count * hidden_size
        self.pre_fc_norm_embedding = Qwen4ExpRMSNorm(
            hidden_size, eps=text_config.rms_norm_eps
        )
        # The released head applies one global RMS normalization across all
        # hyper-connection streams before projecting them independently.
        self.pre_fc_norm_hidden = Qwen4ExpRMSNorm(
            hc_hidden_size, eps=text_config.rms_norm_eps
        )
        self.fc_embedding = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc_hidden = nn.Linear(hidden_size, hidden_size, bias=False)

        layer_config = replace(
            text_config,
            num_hidden_layers=1,
            layer_types=["qwen_sparse_attention"],
            full_attention_interval=1,
            ple_layer_ids=[],
        )
        self.layers = [Qwen4ExpDecoderLayer(layer_config, layer_idx=0)]
        self.hyper_connection_mixer = Qwen4ExpGatedResidual(
            layer_config, use_combine=False
        )

    @property
    def quant_predicate(self):
        def predicate(path, _):
            return not path.endswith("mlp.gate")

        return predicate

    def validate_target_compatibility(self, target_model) -> None:
        target = getattr(target_model, "language_model", target_model)
        args = getattr(target, "args", None)
        model_type = getattr(args, "model_type", "")
        if not str(model_type).startswith("qwen4_exp") and model_type not in {
            "qwen4_moe",
            "qwen4_moe_text",
        }:
            raise ValueError(
                "Qwen4 MTP requires a Qwen4-Exp or Qwen4-MoE target model, got "
                f"model_type={model_type!r}."
            )
        if getattr(args, "hc_count", None) != self.args.hc_count:
            raise ValueError("Qwen4-Exp target and MTP hc_count do not match.")

    def configure_qsa_cache(self, kv_quant_scheme=None, qsa_indexer_kv_dtype=None):
        self._kv_quant_scheme = kv_quant_scheme
        self._qsa_indexer_kv_dtype = qsa_indexer_kv_dtype

    def bind(self, target_model):
        super().bind(target_model)
        target = getattr(target_model, "language_model", target_model)
        self._target_qsa_cache_options = (
            getattr(target, "_kv_quant_scheme", None),
            getattr(target, "_qsa_indexer_kv_dtype", None),
        )
        return self

    def make_cache(
        self, *, kv_quant_scheme=None, qsa_indexer_kv_dtype=None
    ) -> List[QSAKVCache | QSANVFP4KVCache]:
        target_scheme, target_dtype = self._target_qsa_cache_options
        scheme = (
            kv_quant_scheme
            or self._kv_quant_scheme
            or target_scheme
            or kv_quant_scheme_from_env()
        )
        indexer_dtype = resolve_qsa_indexer_kv_dtype(
            qsa_indexer_kv_dtype or self._qsa_indexer_kv_dtype or target_dtype
        )
        cache_type = QSANVFP4KVCache if scheme == NVFP4_SCHEME else QSAKVCache
        return [cache_type(indexer_kv_dtype=indexer_dtype) for _ in self.layers]

    def filter_batch(self, keep) -> None:
        """Filter packed main KV and every indexer plane with the same rows."""
        if not isinstance(keep, mx.array):
            keep = mx.array(keep, dtype=mx.int32)
        for cache in self._cache:
            cache.filter(keep)
        if self._seed_token is not None:
            self._seed_token = self._seed_token[keep]
        if self._seed_hidden is not None:
            self._seed_hidden = self._seed_hidden[keep]
        position = self._next_position
        if isinstance(position, mx.array) and position.ndim > 0 and position.size > 1:
            self._next_position = position[keep]

    def _target_hidden(self, hidden: mx.array) -> mx.array:
        expected = self.args.hc_count * self.args.hidden_size
        if hidden.ndim == 4:
            hidden = hidden.reshape(*hidden.shape[:-2], expected)
        if hidden.ndim != 3 or hidden.shape[-1] != expected:
            raise ValueError(
                "Qwen4-Exp MTP expects target hidden shape "
                "[batch, tokens, hc_count * hidden_size]."
            )
        return hidden

    def fuse_inputs(
        self,
        token_embed: mx.array,
        hidden: mx.array,
    ) -> mx.array:
        hidden = self._target_hidden(hidden)
        fused = self._fused_draft_inputs(token_embed, hidden)
        if fused is not None:
            return fused
        projected_embedding = self.fc_embedding(self.pre_fc_norm_embedding(token_embed))
        hidden_streams = self.pre_fc_norm_hidden(hidden).reshape(
            *hidden.shape[:-1], self.args.hc_count, self.args.hidden_size
        )
        projected_hidden = self.fc_hidden(hidden_streams)
        return (projected_embedding[..., None, :] + projected_hidden).reshape(
            hidden.shape
        )

    def _fused_draft_inputs(self, token_embed, hidden):
        width = self.args.hidden_size
        if (
            self.training
            or os.environ.get("QWEN4_MTP_FUSED_INPUTS", "1") != "1"
            or token_embed.ndim != 3
            or token_embed.shape[0] != 1
            or not 1 <= token_embed.shape[1] <= 4
            or token_embed.shape[2] != width
            or hidden.shape != (1, token_embed.shape[1], 4 * width)
            or self.args.hc_count != 4
            or not 1024 <= width <= 2048
            or width % 256
            or token_embed.dtype != mx.bfloat16
            or hidden.dtype != mx.bfloat16
            or mx.default_device() != mx.gpu
            or not mx.metal.is_available()
            or not _mtp_vectorized_gemv_available()
        ):
            return None
        linears = (self.fc_embedding, self.fc_hidden)
        if any(
            type(layer) is not nn.Linear
            or layer.training
            or "bias" in layer
            or layer.weight.shape != (width, width)
            or layer.weight.dtype != mx.bfloat16
            for layer in linears
        ):
            return None
        embedding_norm, hidden_norm = self.pre_fc_norm_embedding, self.pre_fc_norm_hidden
        if any(
            type(norm) is not Qwen4ExpRMSNorm
            or norm.training
            or norm.group_size is not None
            or norm.weight.dtype != mx.bfloat16
            or norm.weight.shape != (size,)
            for norm, size in ((embedding_norm, width), (hidden_norm, 4 * width))
        ):
            return None
        tokens = token_embed.shape[1]
        normalize, project = _mtp_input_kernels()
        normalized = normalize(
            inputs=[
                token_embed, hidden, embedding_norm.weight, hidden_norm.weight,
                embedding_norm.eps, hidden_norm.eps,
            ],
            template=[("D", width)],
            grid=(256, tokens, 2),
            threadgroup=(256, 1, 1),
            output_shapes=[token_embed.shape, hidden.shape],
            output_dtypes=[mx.bfloat16, mx.bfloat16],
        )
        # Use the vectorized GEMV's dot and reduction order for both inputs.
        # Two BF16-rounded projections are required before the residual add.
        return project(
            inputs=[*normalized, self.fc_embedding.weight, self.fc_hidden.weight],
            template=[("D", width), ("TOKENS", tokens)],
            grid=(width * 32, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[hidden.shape],
            output_dtypes=[mx.bfloat16],
        )[0]

    def _position_ids(self, length=1):
        if length == 1 and isinstance(self._next_position, int):
            return mx.array([[self._next_position]], dtype=mx.int32)
        return super()._position_ids(length)

    def _forward_verified_tokens(
        self, tokens, hidden, token_dtype, sampler, greedy, *, has_bonus
    ):
        # Replayed proposals extend the cache. Only a continuation bonus
        # needs the final HC mixer and the vocabulary projection.
        logits_hidden, draft_hidden = self._forward_tokens(
            tokens, hidden, token_dtype, output_length=int(has_bonus)
        )
        if has_bonus:
            self._set_seed_from_hidden(logits_hidden, sampler, greedy)
            self._seed_hidden = draft_hidden

    def _forward_hidden(
        self,
        token_embed: mx.array,
        hidden: mx.array,
        tokens: mx.array,
        cache: Optional[List[QSAKVCache | QSANVFP4KVCache]],
        *,
        output_length: Optional[int] = None,
    ) -> Tuple[Optional[mx.array], mx.array]:
        hidden = self.fuse_inputs(token_embed, hidden)
        layer_cache = cache[0] if cache is not None else None
        position_ids = self._position_ids(length=tokens.shape[1])
        mask = _create_qwen3_5_attention_mask(hidden, layer_cache)
        mixer = self.hyper_connection_mixer
        hidden, normed = self.layers[0]._forward_hc(
            hidden,
            tokens,
            mask,
            layer_cache,
            position_ids,
            None,
            next_norm=mixer.hc_norm if output_length != 0 else None,
        )
        if output_length == 0:
            return None, hidden
        if output_length is not None and output_length < tokens.shape[1]:
            hidden = hidden[:, -output_length:, ...]
            if normed is not None:
                normed = normed[:, -output_length:, ...]
        return mixer(hidden, normed=normed), hidden

    def sanitize(self, weights: Dict[str, mx.array]) -> Dict[str, mx.array]:
        stripped = {}
        for key, value in weights.items():
            for prefix in MTP_PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            stripped[key] = value

        for source, targets in MTP_EXPERT_PROJECTIONS.items():
            if len(targets) == 1:
                move_expert_projection(stripped, source, targets[0])
            else:
                split_expert_projection(stripped, source, targets)
        return stripped
