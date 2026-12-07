"""Qwen4 inference fusions with the checkpoint's original dtype boundaries."""

import os
from functools import lru_cache, partial

import mlx.core as mx
import mlx.nn as nn

from ..activations import swiglu
from ..quantized_verifier import singleton_quantized_linear
from ..qwen3_5.gated_delta import _compute_g_beta, gated_delta_update_prepared
from ..qwen3_5.language import _qwen3_5_advance_lengths_info
from .gdn_replay import VERIFY_TOKENS, replay_window


def async_eval_stride():
    """Submit verifier layers in groups. Zero leaves submission to the caller."""
    return max(0, int(os.environ.get("QWEN4_ASYNC_EVAL_STRIDE", "8")))


def _metal_inference(x, training):
    return (
        not training
        and x.size > 0
        and x.dtype in (mx.bfloat16, mx.float16, mx.float32)
        and mx.default_device() == mx.gpu
        and mx.metal.is_available()
    )


_METAL_MATH = r"""
#include <metal_simdgroup>
using namespace metal;

template <typename T>
inline T qwen4_sigmoid(T x) {
    auto y = 1 / (1 + metal::precise::exp(metal::abs(x)));
    return (x < 0) ? y : 1 - y;
}

template <typename T>
inline T qwen4_softplus(T x) {
    if (metal::isnan(x)) {
        return x;
    }
    if (metal::isinf(x)) {
        return x > T(0) ? x : T(0);
    }
    return metal::max(x, T(0)) + log1p(metal::exp(-metal::abs(x)));
}
"""


@lru_cache(maxsize=1)
def _rms_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_rms",
        input_names=["x", "weight", "gate", "eps"],
        output_names=["out"],
        header=_METAL_MATH,
        source=r"""
        uint group = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint simd_group = simdgroup_index_in_threadgroup;
        size_t base = size_t(group) * WIDTH;
        uint weight_base = CENTERED ? (group % GROUPS) * WIDTH : 0;

        float values[READS];
        float squares = 0.0f;
        for (uint j = 0; j < READS; ++j) {
            uint col = tid * READS + j;
            values[j] = (col < WIDTH) ? float(x[base + col]) : 0.0f;
            squares += values[j] * values[j];
        }
        squares = simd_sum(squares);

        // MLX's native gated RMSNorm uses four consecutive elements per lane.
        // Keep its second SIMD reduction, including for the one-SIMD case.
        threadgroup float sums[32];
        threadgroup float inverse;
        if (lane == 0) {
            sums[simd_group] = squares;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group == 0) {
            float total = simd_sum(lane < SIMDS ? sums[lane] : 0.0f);
            if (lane == 0) {
                inverse = metal::precise::rsqrt(total / WIDTH + eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < READS; ++j) {
            uint col = tid * READS + j;
            if (col < WIDTH) {
                float normalized = values[j] * inverse;
                if (CENTERED) {
                    // Gemma keeps both the normalization and (1 + w) in fp32.
                    normalized *= 1.0f + float(weight[weight_base + col]);
                } else {
                    // mx.fast.rms_norm first rounds x * inv_rms, then x * weight.
                    normalized = float(NormT(normalized) * NormT(weight[col]));
                    float z = float(gate[base + col]);
                    float activation = qwen4_sigmoid(z);
                    normalized *= SIGMOID ? activation : z * activation;
                }
                out[base + col] = X(normalized);
            }
        }
        """,
    )


def _metal_rms(x, weight, eps, width, *, gate=None, sigmoid=False):
    centered = gate is None
    norm_dtype = x.dtype if centered else mx.result_type(x, weight)
    simds = min(8, (width + 127) // 128)
    threads = 32 * simds
    reads = (width + threads - 1) // threads if centered else 4
    return _rms_kernel()(
        inputs=[x, weight, x if centered else gate, eps],
        template=[
            ("WIDTH", width),
            ("GROUPS", x.shape[-1] // width),
            ("READS", reads),
            ("SIMDS", simds),
            ("X", x.dtype),
            ("NormT", norm_dtype),
            ("CENTERED", centered),
            ("SIGMOID", sigmoid),
        ],
        grid=(threads, x.size // width, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


@lru_cache(maxsize=None)
def _centered_rms_reference(group_size, eps):
    @mx.compile
    def apply(x, weight):
        y = x.astype(mx.float32)
        if group_size is not None:
            y = y.reshape(*y.shape[:-1], -1, group_size)
            weight = weight.reshape(-1, group_size)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + eps)
        return (y * (1 + weight.astype(mx.float32))).reshape(x.shape).astype(x.dtype)

    return apply


def centered_rms_norm(module, x):
    width = module.group_size or x.shape[-1]
    if _metal_inference(x, module.training):
        return _metal_rms(x, module.weight, module.eps, width)
    return _centered_rms_reference(module.group_size, module.eps)(x, module.weight)


@lru_cache(maxsize=2)
def _rms_gate_reference(sigmoid):
    @partial(mx.compile, shapeless=True)
    def apply(normalized, gate):
        gate = gate.astype(mx.float32)
        activation = mx.sigmoid(gate) if sigmoid else nn.silu(gate)
        return normalized.astype(mx.float32) * activation

    return apply


def gated_rms_norm(module, x, gate):
    sigmoid = module.activation == "sigmoid"
    if (
        _metal_inference(x, module.training)
        and x.shape == gate.shape
        and x.shape[-1] == 128
    ):
        return _metal_rms(x, module.weight, module.eps, 128, gate=gate, sigmoid=sigmoid)
    normalized = mx.fast.rms_norm(x, module.weight, module.eps)
    return _rms_gate_reference(sigmoid)(normalized, gate).astype(x.dtype)


@lru_cache(maxsize=None)
def hyper_pointwise(hc_count, hidden_size):
    @partial(mx.compile, shapeless=True)
    def activate(projected):
        return nn.silu(projected / hc_count)

    @mx.compile
    def mix_streams(projected, normed):
        streams = normed.reshape(*normed.shape[:-1], hc_count, hidden_size)
        mix = mx.sigmoid(projected).reshape(streams.shape)
        return mx.mean(mix * streams, axis=-2)

    @partial(mx.compile, shapeless=True)
    def injection_gate(projected):
        return 2 * mx.sigmoid(projected / hc_count)

    return activate, mix_streams, injection_gate


@mx.compile
def inject(branch, hyper_input, injection_weights):
    injection = branch[..., None, :] * injection_weights[..., None]
    return hyper_input + injection.reshape(hyper_input.shape)


def hyper_connection(module, hyper_input, linears=None):
    activate, mix_streams, injection_gate = hyper_pointwise(
        module.hc_count, module.hidden_size
    )
    normed = module.hc_norm(hyper_input)
    if "block_inject_weight" not in module:
        linears = linears or _apply_linears
        down = linears((module.input_mix_weight_down,), normed)[0]
        up = linears((module.input_mix_weight_up,), activate(down))[0]
        return mix_streams(up, normed)
    if linears is None:
        down = module.input_mix_weight_down(normed)
        gate = _decode_equivalent_quantized(module.block_inject_weight, normed)
        linears = _apply_linears
    else:
        down, gate = linears(
            (module.input_mix_weight_down, module.block_inject_weight), normed
        )
    up = linears((module.input_mix_weight_up,), activate(down))[0]
    return mix_streams(up, normed), hyper_input, injection_gate(gate)


def _apply_linears(linears, x):
    return tuple(linear(x) for linear in linears)


def _decode_equivalent_quantized(linear, x):
    if x.ndim == 3 and x.shape[1] > 1:
        result = singleton_quantized_linear(linear, x)
        if result is not None:
            return result
    return linear(x)


@lru_cache(maxsize=1)
def _gdn_prepare_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_gdn_prepare",
        input_names=["conv", "weight", "a", "b", "a_log", "dt_bias", "length"],
        output_names=["q", "k", "v", "g", "beta"],
        header=_METAL_MATH,
        source=r"""
        constexpr uint QK = 16 * 128;
        constexpr uint V = 32 * 128;
        constexpr uint CHANNELS = 2 * QK + V;
        uint lane = thread_index_in_simdgroup;
        uint head = thread_position_in_grid.x / 32;
        size_t token = thread_position_in_grid.y;
        size_t input_token = token + (token / length) * 3;
        uint col = head * 128 + lane;
        float squares = 0.0f;
        T prepared[4];
        for (uint i = 0; i < 4; ++i) {
            uint channel = col + i * 32;
            float sum = 0.0f;
            for (uint tap = 0; tap < 4; ++tap) {
                sum += float(conv[(input_token + tap) * CHANNELS + channel]) *
                       float(weight[channel * 4 + tap]);
            }
            T rounded = T(sum);
            prepared[i] = rounded * qwen4_sigmoid(rounded);
            if (head < 32) {
                squares += float(T(prepared[i] * prepared[i]));
            }
        }
        if (head < 32) {
            // L2 epsilon is added to the sum of squares, in activation dtype.
            T inv = metal::precise::rsqrt(T(simd_sum(squares)) + T(1e-6f));
            for (uint i = 0; i < 4; ++i) {
                size_t index = token * QK + (col % QK) + i * 32;
                T normed = prepared[i] * inv;
                if (head < 16) {
                    q[index] = normed * T(0.08838834764831845f);
                } else {
                    k[index] = normed;
                }
            }
        } else {
            for (uint i = 0; i < 4; ++i) {
                v[token * V + col - 2 * QK + i * 32] = prepared[i];
            }
        }

        // Reuse the 32 lanes of the first head for gate preparation.
        if (head == 0) {
            size_t index = token * 32 + lane;
            GateT dt = GateT(a[index]) + GateT(dt_bias[lane]);
            float log_decay = -metal::precise::exp(float(a_log[lane])) *
                              float(qwen4_softplus(dt));
            g[index] = metal::precise::exp(log_decay);
            beta[index] = float(qwen4_sigmoid(b[index]));
        }
        """,
    )


@mx.compile
def _prepare_gdn_reference(conv_output, a, b, a_log, dt_bias):
    batch, length, _ = conv_output.shape
    q, k, v = mx.split(nn.silu(conv_output), [2048, 4096], axis=-1)
    q = q.reshape(batch, length, 16, 128)
    k = k.reshape(q.shape)
    q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
    k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
    g, beta = _compute_g_beta(a_log, a, b, dt_bias)
    return q * 128**-0.5, k, v.reshape(batch, length, 32, 128), g, beta


def prepare_gdn(conv_input, conv, a, b, a_log, dt_bias, *, training=False):
    batch, length, _ = a.shape
    if (
        _metal_inference(conv_input, training)
        and conv.weight.shape == (8192, 4, 1)
        and conv.weight.dtype == conv_input.dtype
    ):
        qk_shape = (batch, length, 16, 128)
        return _gdn_prepare_kernel()(
            inputs=[conv_input, conv.weight, a, b, a_log, dt_bias, length],
            template=[
                ("T", conv_input.dtype),
                ("GateT", mx.result_type(a, dt_bias)),
            ],
            grid=(64 * 32, batch * length, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[
                qk_shape, qk_shape, (batch, length, 32, 128), a.shape, b.shape
            ],
            output_dtypes=[conv_input.dtype] * 3 + [mx.float32] * 2,
        )
    return _prepare_gdn_reference(conv(conv_input), a, b, a_log, dt_bias)


def gated_delta_forward(layer, inputs, mask=None, cache=None, linears=None):
    batch, length, _ = inputs.shape
    if linears is None:
        qkv = layer.in_proj_qkv(inputs)
        z = layer.in_proj_z(inputs)
        b, a = layer._project_gates(inputs)
        linears = _apply_linears
    else:
        qkv, z, a, b = linears(
            (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_a, layer.in_proj_b),
            inputs,
        )
    conv_state = cache[0] if cache is not None else None
    if conv_state is None or conv_state.shape[0] != batch:
        conv_state = mx.zeros(
            (batch, layer.conv_kernel_size - 1, layer.conv_dim), dtype=inputs.dtype
        )
    if mask is not None:
        if mask.shape[0] == batch:
            qkv = mx.where(mask[..., None], qkv, 0)
        else:
            mask = None
    conv_input = mx.concatenate((conv_state, qkv), axis=1)
    if cache is not None:
        cache.update_window(
            0, conv_input, layer.conv_kernel_size - 1, lengths=cache.lengths
        )
    head_shape = (layer.num_k_heads, layer.head_k_dim, layer.num_v_heads, layer.head_v_dim)
    if head_shape == (16, 128, 32, 128):
        q, k, v, g, beta = prepare_gdn(
            conv_input,
            layer.conv1d,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            training=layer.training,
        )
    else:
        conv_output = nn.silu(layer.conv1d(conv_input))
        q, k, v = mx.split(conv_output, (layer.key_dim, 2 * layer.key_dim), axis=-1)
        q = q.reshape(batch, length, layer.num_k_heads, layer.head_k_dim)
        k = k.reshape(q.shape)
        v = v.reshape(batch, length, layer.num_v_heads, layer.head_v_dim)
        q, k = layer._normalize_qk(q, k)
        g, beta = _compute_g_beta(layer.A_log, a, b, layer.dt_bias)
    output = None
    if (
        cache is not None
        and not layer.training
        and length == cache.history_capacity == VERIFY_TOKENS
    ):
        output = cache.update_gdn_replay(q, k, v, g, beta, mask, replay_window())
    if output is None:
        output, _ = gated_delta_update_prepared(
            q, k, v, g, beta, mask=mask, cache=cache, use_kernel=not layer.training
        )
    if cache is not None and hasattr(cache, "advance"):
        cache.advance(length)
        _qwen3_5_advance_lengths_info(cache, length)
    output = layer.norm(output, z.reshape(output.shape))
    return linears((layer.out_proj,), output.reshape(batch, length, -1))[0]


@lru_cache(maxsize=None)
def moe_route(top_k, renormalize):
    @mx.compile
    def route(logits):
        scores = mx.softmax(logits, axis=-1, precise=True)
        indices = mx.stop_gradient(mx.argpartition(scores, kth=-top_k)[..., -top_k:])
        scores = mx.take_along_axis(scores, indices, axis=-1)
        if renormalize:
            scores = scores / scores.sum(axis=-1, keepdims=True)
        return indices, scores

    return route


@partial(mx.compile, shapeless=True)
def moe_epilogue(routed, scores, shared, gate):
    return (routed * scores[..., None]).sum(axis=-2) + mx.sigmoid(gate) * shared


def sparse_moe_forward(module, x, linears=None, switch_glu=None):
    if linears is None:
        logits = module.gate(x)
        gate = _decode_equivalent_quantized(module.shared_expert_gate, x)
        linears = _apply_linears
    else:
        logits, gate = linears((module.gate, module.shared_expert_gate), x)
    indices, scores = moe_route(module.top_k, module.norm_topk_prob)(logits)
    expert = module.shared_expert
    values = linears((expert.gate_proj, expert.up_proj), x)
    shared = linears((expert.down_proj,), swiglu(*values))[0]
    if switch_glu is None:
        routed = module.switch_mlp(x, indices)
    else:
        routed = switch_glu(module.switch_mlp, x, indices)
    return moe_epilogue(routed, scores, shared, gate)
