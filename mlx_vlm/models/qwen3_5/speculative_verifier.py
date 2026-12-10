import os
from functools import lru_cache
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from ...speculative.cache_state import start_speculative_cache
from ...speculative.ops.linear import (
    _can_target_verify_quantized_head,
    _target_verify_embedding_as_linear,
    _target_verify_linear,
    _target_verify_linears,
    _target_verify_quantized_argmax,
    _target_verify_quantized_linear,
)
from ..activations import swiglu
from ..base import (
    LanguageModelOutput,
    kv_sequence_length,
    scaled_dot_product_attention,
    slice_kv_sequence,
)
from ..quantized_verifier import pad_token_mask as _pad_token_mask_to_head
from .gated_delta import gated_delta_update


@lru_cache(maxsize=1)
def _mxfp8_moe_kernel():
    return mx.fast.metal_kernel(
        name="qwen3_5_mxfp8_gate_up",
        input_names=["x", "ids", "up_w", "up_s", "gate_w", "gate_s"],
        output_names=["up", "gate"],
        ensure_row_contiguous=False,
        header=r"""
        #include <metal_simdgroup>
        using namespace metal;

        inline float4 routed_unpack(uint word) {
            const ushort4 v = ushort4(as_type<uchar4>(word));
            const ushort4 mag = v & 127u;
            const ushort4 bits = (mag << 7) | (((mag + 1) >> 7) << 14) | ((v & 128u) << 8);
            return float4(as_type<half4>(bits)) * 256.0f;
        }

        struct RoutedWeight {
            const device uint* weight;
            const device uchar* scales;
            const constant int64_t* w_strides;
            const constant int64_t* s_strides;
        };

        // MLX keeps a pitched batch if its inner matrix is contiguous.
        // Otherwise it copies the matrix, making all dimensions contiguous.
        inline bool routed_matrix_is_coalesced(const constant int64_t* s,
                                               int columns, int rows, int experts) {
            return s[2] != 1 || s[1] != columns ||
                   experts == 1 || s[0] == int64_t(rows) * columns;
        }

        template <bool Coalesced>
        inline float routed_product(RoutedWeight w, int r, int k, uint lane, float4 a, float4 b) {
            auto codes = w.weight + r * w.w_strides[1] + (k / 4) * w.w_strides[2];
            auto scales = w.scales + r * w.s_strides[1] + (k / 32) * w.s_strides[2];
            constexpr uint scale_mask = Coalesced ? 7u : 3u;
            uint exp = 0;
            if (Coalesced && w.s_strides[2] == 1) {
                if (lane == 0)
                    exp = as_type<uint>(uchar4(*reinterpret_cast<const device packed_uchar4*>(scales)));
                exp = (simd_broadcast(exp, 0) >> (lane & 24u)) & 255u;
            } else {
                if ((lane & scale_mask) == 0) exp = *scales;
                exp = simd_shuffle(exp, ushort(lane & ~scale_mask));
            }
            float scale = as_type<float>((exp << 23) | (exp == 0 || exp == 255 ? 0x400000u : 0u));
            const float4 first = routed_unpack(codes[0]);
            if constexpr (Coalesced) {
                return scale * dot(first, a);
            }
            const float4 second = routed_unpack(codes[w.w_strides[2]]);
            float dot8 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) dot8 += a[j] * first[j];
            #pragma unroll
            for (int j = 0; j < 4; ++j) dot8 += b[j] * second[j];
            return scale * dot8;
        }

        template <typename T>
        inline float4 routed_load4(const device T* x, int k, int64_t stride) {
            if (stride == 1) {
                auto data = reinterpret_cast<const device packed_vec<T, 4>*>(x + k);
                return float4(vec<T, 4>(*data));
            }
            return float4(x[k * stride], x[(k + 1) * stride],
                          x[(k + 2) * stride], x[(k + 3) * stride]);
        }

        template <typename T, bool Coalesced, bool Up, bool Gate>
        inline void routed_project(const device T* x, int64_t stride, int K, uint lane,
                                   RoutedWeight up_w, RoutedWeight gate_w,
                                   device T* up, device T* gate) {
            constexpr int values = Coalesced ? 4 : 8;
            float up_acc[4] = {}, gate_acc[4] = {};
            for (int k = int(lane) * values; k < K; k += 32 * values) {
                float4 a = routed_load4(x, k, stride);
                float4 b = Coalesced ? float4(0) : routed_load4(x, k + 4, stride);
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if constexpr (Up) up_acc[r] += routed_product<Coalesced>(up_w, r, k, lane, a, b);
                    if constexpr (Gate) gate_acc[r] += routed_product<Coalesced>(gate_w, r, k, lane, a, b);
                }
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if constexpr (Up) {
                    float sum = simd_sum(up_acc[r]);
                    if (lane == 0) up[r] = T(sum);
                }
                if constexpr (Gate) {
                    float sum = simd_sum(gate_acc[r]);
                    if (lane == 0) gate[r] = T(sum);
                }
            }
        }
        """,
        source=r"""
        uint route = threadgroup_position_in_grid.z;
        uint token = route / ROUTES;
        uint expert = ids[token * ids_strides[0] + (route % ROUTES) * ids_strides[1]];
        uint row = (threadgroup_position_in_grid.x * 8 + simdgroup_index_in_threadgroup) * 4;
        uint lane = thread_index_in_simdgroup;
        const int K = x_shape[1], N = up_w_shape[1], E = up_w_shape[0];
        auto up_out = up + size_t(route) * N + row;
        auto gate_out = gate + size_t(route) * N + row;
        if (expert >= uint(E)) {
            if (lane == 0) for (int r = 0; r < 4; ++r) up_out[r] = gate_out[r] = T(0);
            return;
        }
        auto input = x + token * x_strides[0];
        RoutedWeight up_weight = {
            up_w + expert * up_w_strides[0] + row * up_w_strides[1],
            up_s + expert * up_s_strides[0] + row * up_s_strides[1], up_w_strides, up_s_strides};
        RoutedWeight gate_weight = {
            gate_w + expert * gate_w_strides[0] + row * gate_w_strides[1],
            gate_s + expert * gate_s_strides[0] + row * gate_s_strides[1], gate_w_strides, gate_s_strides};

        if constexpr (NATIVE_COALESCED) {
            bool x_ready = x_strides[1] != 1 ||
                ((x_shape[0] == 1 || x_strides[0] == K) &&
                 (reinterpret_cast<ulong>(x) & (4 * sizeof(T) - 1)) == 0);
            bool ids_ready = (ROUTES == 1 || ids_strides[1] == 1) &&
                (x_shape[0] == 1 || ids_strides[0] == ROUTES);
            bool up_ready = x_ready && ids_ready &&
                routed_matrix_is_coalesced(up_w_strides, K / 4, N, E) &&
                routed_matrix_is_coalesced(up_s_strides, K / 32, N, E);
            bool gate_ready = x_ready && ids_ready &&
                routed_matrix_is_coalesced(gate_w_strides, K / 4, N, E) &&
                routed_matrix_is_coalesced(gate_s_strides, K / 32, N, E);
            if (up_ready || gate_ready) {
                #define PROJECT(C, U, G) routed_project<T, C, U, G>( \
                    input, x_strides[1], K, lane, up_weight, gate_weight, up_out, gate_out)
                if (up_ready && gate_ready) {
                    PROJECT(true, true, true);
                } else if (up_ready) {
                    PROJECT(true, true, false);
                    PROJECT(false, false, true);
                } else {
                    PROJECT(false, true, false);
                    PROJECT(true, false, true);
                }
                #undef PROJECT
                return;
            }
        }
        routed_project<T, false, true, true>(
            input, x_strides[1], K, lane, up_weight, gate_weight, up_out, gate_out);
        """,
    )


@lru_cache(maxsize=1)
def _has_coalesced_mxfp8():
    info = mx.device_info() if hasattr(mx, "device_info") else mx.metal.device_info()
    return str(info.get("architecture", "")).endswith("17d")


def _mxfp8_gate_up(switch, x, ids):
    from ..masked_quantized import supports_paired_mxfp8_qmv

    up, gate = switch.up_proj, switch.gate_proj
    if (
        getattr(switch, "training", False)
        or not 0 < ids.size <= 128
        or x.dtype not in (mx.bfloat16, mx.float16)
        or not mx.metal.is_available()
        or mx.default_device() != mx.gpu
        or not all(supports_paired_mxfp8_qmv(layer) for layer in (up, gate))
        or up.weight.shape != gate.weight.shape
        or up.input_dims != x.shape[-1]
        or up.output_dims < 32
        or up.output_dims % 32 != 0
    ):
        return None

    output_shape = (*ids.shape, 1, up.output_dims)
    return _mxfp8_moe_kernel()(
        inputs=[x, ids.astype(mx.uint32), up.weight, up.scales, gate.weight, gate.scales],
        template=[
            ("T", x.dtype), ("ROUTES", ids.shape[-1]),
            ("NATIVE_COALESCED", ids.size <= 64 and _has_coalesced_mxfp8()),
        ],
        grid=(up.output_dims * 8, 1, ids.size),
        threadgroup=(256, 1, 1),
        output_shapes=[output_shape, output_shape],
        output_dtypes=[x.dtype, x.dtype],
    )


class Qwen3_5BatchInvariantForward:
    """Run Qwen3.5 rows with singleton-equivalent reductions."""

    def verify(self, language_model, inputs, *, cache=None, **kwargs):
        """Explicit speculative entry; ordinary invariant decode calls __call__."""
        transaction = start_speculative_cache(cache or [], inputs.shape[1])
        try:
            output = self(language_model, inputs, cache=cache, **kwargs)
            output.gdn_states = transaction
            return output
        except BaseException:
            transaction.abort()
            raise

    @staticmethod
    def _helpers():
        # Imported lazily because language.py owns the shared cache and ragged
        # attention utilities and imports this verifier at module load time.
        from . import language

        return language

    def _linear(self, linear, x: mx.array) -> mx.array:
        return _target_verify_linear(linear, x)

    def _linears(self, linears, x: mx.array):
        return _target_verify_linears(linears, x)

    def _embedding_as_linear(self, embedding, x: mx.array) -> mx.array:
        return _target_verify_embedding_as_linear(embedding, x)

    def quantized_linear(self, linear, x: mx.array) -> Optional[mx.array]:
        return _target_verify_quantized_linear(linear, x)

    def quantized_argmax(
        self,
        linear,
        x: mx.array,
        token_mask: Optional[mx.array] = None,
    ) -> Optional[mx.array]:
        return _target_verify_quantized_argmax(linear, x, token_mask=token_mask)

    def can_quantized_head(self, linear) -> bool:
        return _can_target_verify_quantized_head(linear)

    def pad_token_mask(self, token_mask: mx.array, n_size: int) -> mx.array:
        return _pad_token_mask_to_head(token_mask, n_size)

    def _attention(
        self,
        attention,
        x,
        mask,
        cache,
        position_ids,
        position_embeddings,
    ):
        batch, length, _ = x.shape
        q_proj_output, keys, values = self._linears(
            (attention.q_proj, attention.k_proj, attention.v_proj), x
        )
        queries, keys, values, gate, mask = attention._prepare_projected_qkv(
            q_proj_output,
            keys,
            values,
            cache,
            position_ids,
            position_embeddings,
            mask,
        )

        left_padded_decode = (
            mask == "left_padded_decode" if isinstance(mask, str) else False
        )
        if left_padded_decode:
            mask = None

        output = None
        if length > 1 or left_padded_decode:
            output = self._helpers()._qwen3_5_left_padded_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=attention.scale,
                mask=mask,
            )

        if output is None and length == 2:
            if isinstance(mask, str) and mask == "causal":
                key_length = kv_sequence_length(keys)
                prefix_length = key_length - length
                mask = (
                    mx.arange(key_length)[None, None, None, :]
                    < (prefix_length + mx.arange(length) + 1)[None, None, :, None]
                )
            output = scaled_dot_product_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=attention.scale,
                mask=mask,
            )
        elif output is None and length > 1:
            prefix_length = kv_sequence_length(keys) - length
            output = mx.concatenate(
                [
                    scaled_dot_product_attention(
                        queries[:, :, index : index + 1, :],
                        slice_kv_sequence(keys, prefix_length + index + 1),
                        slice_kv_sequence(values, prefix_length + index + 1),
                        cache=cache,
                        scale=attention.scale,
                        mask=(
                            mask[
                                ...,
                                index : index + 1,
                                : prefix_length + index + 1,
                            ]
                            if isinstance(mask, mx.array) and mask.ndim >= 4
                            else None
                        ),
                    )
                    for index in range(length)
                ],
                axis=2,
            )
        elif output is None:
            output = scaled_dot_product_attention(
                queries,
                keys,
                values,
                cache=cache,
                scale=attention.scale,
                mask=mask,
            )

        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self._linear(attention.o_proj, output * mx.sigmoid(gate))

    def _switch_glu(self, switch_mlp, x, indices):
        if x.ndim != 3 or not all(
            hasattr(switch_mlp, name)
            for name in ("up_proj", "gate_proj", "down_proj", "activation")
        ):
            return switch_mlp(x, indices)

        batch, length, width = x.shape
        top_k = indices.shape[-1]
        flat_x = x.reshape(batch * length, width)
        flat_indices = indices.reshape(batch * length, top_k)
        gate_up = None
        if length <= 4 and os.environ.get("QWEN4_FUSED_MOE_GATE_UP") == "1":
            gate_up = _mxfp8_gate_up(switch_mlp, flat_x, flat_indices)
        if gate_up is None:
            projected = mx.expand_dims(flat_x, (-2, -3))
            up = switch_mlp.up_proj(projected, flat_indices, sorted_indices=False)
            gate = switch_mlp.gate_proj(projected, flat_indices, sorted_indices=False)
        else:
            up, gate = gate_up
        output = switch_mlp.down_proj(
            switch_mlp.activation(up, gate),
            flat_indices,
            sorted_indices=False,
        )
        return output.squeeze(-2).reshape(batch, length, top_k, -1)

    def _feed_forward(self, feed_forward, x):
        if hasattr(feed_forward, "switch_mlp"):
            gates = mx.softmax(
                self._linear(feed_forward.gate, x),
                axis=-1,
                precise=True,
            )
            top_k = feed_forward.top_k
            indices = mx.argpartition(gates, kth=-top_k, axis=-1)[..., -top_k:]
            indices = mx.stop_gradient(indices)
            scores = mx.take_along_axis(gates, indices, axis=-1)
            if feed_forward.norm_topk_prob:
                scores = scores / scores.sum(axis=-1, keepdims=True)

            shared_output = self._feed_forward(feed_forward.shared_expert, x)
            shared_output = (
                mx.sigmoid(self._linear(feed_forward.shared_expert_gate, x))
                * shared_output
            )
            output = self._switch_glu(feed_forward.switch_mlp, x, indices)
            output = (output * scores[..., None]).sum(axis=-2)
            return output + shared_output

        if all(
            hasattr(feed_forward, name)
            for name in ("gate_proj", "up_proj", "down_proj")
        ):
            gate, up = self._linears((feed_forward.gate_proj, feed_forward.up_proj), x)
            return self._linear(feed_forward.down_proj, swiglu(gate, up))

        return feed_forward(x)

    @staticmethod
    def _normalize_gated_delta_qk(layer, q, k):
        del layer
        inv_scale = k.shape[-1] ** -0.5
        q = (inv_scale**2) * mx.fast.rms_norm(q, None, 1e-6)
        k = inv_scale * mx.fast.rms_norm(k, None, 1e-6)
        return q, k

    def _gated_delta(self, layer, inputs, mask, cache):
        helpers = self._helpers()
        batch, length, _ = inputs.shape
        mixed_qkv, z, b, a = self._linears(
            (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_b, layer.in_proj_a),
            inputs,
        )
        z = z.reshape(batch, length, -1, layer.head_v_dim)

        if cache is not None and cache[0] is not None:
            conv_state = cache[0]
            if conv_state.shape[0] != batch:
                conv_state = mx.zeros(
                    (batch, layer.conv_kernel_size - 1, layer.conv_dim),
                    dtype=inputs.dtype,
                )
        else:
            conv_state = mx.zeros(
                (batch, layer.conv_kernel_size - 1, layer.conv_dim),
                dtype=inputs.dtype,
            )

        if mask is not None:
            if mask.shape[0] != batch:
                mask = None
            else:
                mixed_qkv = mx.where(mask[..., None], mixed_qkv, 0)
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        if cache is not None:
            cache.update_window(
                0, conv_input, layer.conv_kernel_size - 1, lengths=cache.lengths
            )

        conv_output = nn.silu(layer.conv1d(conv_input))
        q, k, v = [
            value.reshape(batch, length, heads, width)
            for value, heads, width in zip(
                mx.split(conv_output, [layer.key_dim, 2 * layer.key_dim], -1),
                [layer.num_k_heads, layer.num_k_heads, layer.num_v_heads],
                [layer.head_k_dim, layer.head_k_dim, layer.head_v_dim],
            )
        ]

        q, k = self._normalize_gated_delta_qk(layer, q, k)

        output, _ = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            mask=mask,
            use_kernel=not layer.training,
            cache=cache,
        )

        if cache is not None:
            if hasattr(cache, "advance"):
                cache.advance(length)
                helpers._qwen3_5_advance_lengths_info(cache, length)

        output = layer.norm(output, z)
        return self._linear(layer.out_proj, output.reshape(batch, length, -1))

    def _layer(
        self,
        layer,
        hidden,
        mask,
        cache,
        position_ids,
        position_embeddings,
    ):
        normed = layer.input_layernorm(hidden)
        if layer.is_linear:
            residual = self._gated_delta(
                layer.linear_attn,
                normed,
                mask,
                cache,
            )
        else:
            residual = self._attention(
                layer.self_attn,
                normed,
                mask,
                cache,
                position_ids,
                position_embeddings,
            )
        hidden = hidden + residual
        return hidden + self._feed_forward(
            layer.mlp,
            layer.post_attention_layernorm(hidden),
        )

    def _model(
        self,
        model,
        inputs,
        cache,
        inputs_embeds,
        position_ids,
        capture_layer_ids,
        hidden_sink,
    ):
        helpers = self._helpers()
        hidden = model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        if cache is None:
            cache = [None] * len(model.layers)

        fa_mask = helpers._create_qwen3_5_attention_mask(hidden, cache[model.fa_idx])
        ssm_mask = helpers._create_qwen3_5_ssm_mask(hidden, cache[model.ssm_idx])
        decode_left_padding = (
            getattr(cache[model.fa_idx], "_qwen3_5_decode_left_padding", None)
            if isinstance(fa_mask, str) and fa_mask == "left_padded_decode"
            else None
        )
        helpers._set_qwen3_5_decode_left_padding(
            cache, model.layers, decode_left_padding
        )

        position_embeddings = None
        if position_ids is not None:
            for layer in model.layers:
                if not layer.is_linear:
                    if not layer.self_attn.rotary_emb.fused_apply:
                        position_embeddings = layer.self_attn.rotary_emb(
                            hidden, position_ids
                        )
                    break

        capture_set = set(capture_layer_ids) if capture_layer_ids else set()
        for index, (layer, layer_cache) in enumerate(zip(model.layers, cache)):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            hidden = self._layer(
                layer,
                hidden,
                layer_mask,
                layer_cache,
                position_ids,
                position_embeddings,
            )
            if hidden_sink is not None and index in capture_set:
                hidden_sink.append(hidden)

        return model.norm(hidden)

    def __call__(
        self,
        language_model,
        inputs,
        *,
        cache: Any = None,
        inputs_embeds: Optional[mx.array] = None,
        position_ids: Optional[mx.array] = None,
        capture_layer_ids: Optional[list[int]] = None,
        return_hidden: bool = False,
        return_shared_kv: bool = False,
        skip_logits: bool = False,
    ) -> LanguageModelOutput:
        hidden_sink: list[mx.array] | None = (
            [] if capture_layer_ids is not None else None
        )
        hidden = self._model(
            language_model.model,
            inputs,
            cache,
            inputs_embeds,
            position_ids,
            capture_layer_ids,
            hidden_sink,
        )
        if return_hidden:
            if hidden_sink is None:
                hidden_sink = []
            hidden_sink.append(hidden)

        if skip_logits:
            logits = None
        elif language_model.args.tie_word_embeddings:
            logits = self._embedding_as_linear(
                language_model.model.embed_tokens, hidden
            )
        else:
            logits = self._linear(language_model.lm_head, hidden)

        return LanguageModelOutput(
            logits=logits,
            hidden_states=hidden_sink,
            shared_kv_states={} if return_shared_kv else None,
        )


Qwen3_5ExactSpeculativeVerifier = Qwen3_5BatchInvariantForward


__all__ = ["Qwen3_5BatchInvariantForward", "Qwen3_5ExactSpeculativeVerifier"]
