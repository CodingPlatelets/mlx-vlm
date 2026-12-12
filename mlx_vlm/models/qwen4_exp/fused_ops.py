"""Qwen4 inference fusions with the checkpoint's original dtype boundaries."""

import os
from ctypes import addressof, c_char
from functools import lru_cache, partial
from itertools import accumulate

import mlx.core as mx
import mlx.nn as nn

from ..activations import swiglu
from ..exact_speculative_verify import exact_speculative_verify_weights
from ..linear import DECODE_BLOCK_SIZE
from ..quantized_verifier import singleton_quantized_linear
from ..qwen3_5.gated_delta import _compute_g_beta, gated_delta_update_prepared
from ..qwen3_5.language import _qwen3_5_advance_lengths_info
from ..switch_layers import QuantizedSwitchLinear, SwiGLU, SwitchGLU, _inverse_permutation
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


@lru_cache(maxsize=3)
def _rms_kernel(residual=None):
    if residual == "inject":
        load_values = r"""
        if constexpr (READS % 4 == 0 && WIDTH % 4 == 0) {
            #pragma clang fp contract(off)
            using Packed = packed_vec<X, 4>;
            const X factor = mix[group];
            const size_t branch_base = size_t(group / GROUPS) * WIDTH;
            #pragma unroll
            for (uint j = 0; j < READS; j += 4) {
                uint col = tid * READS + j;
                vec<X, 4> value(0);
                if (col < WIDTH) {
                    const auto src = vec<X, 4>(*reinterpret_cast<const device Packed*>(branch + branch_base + col));
                    const auto residual = vec<X, 4>(*reinterpret_cast<const device Packed*>(x + base + col));
                    #pragma unroll
                    for (uint n = 0; n < 4; ++n) value[n] = X(residual[n] + X(src[n] * factor));
                    *reinterpret_cast<device Packed*>(hidden + base + col) = Packed(value);
                }
                #pragma unroll
                for (uint n = 0; n < 4; ++n) values[j + n] = float(value[n]);
            }
        } else {
            #pragma clang fp contract(off)
            #pragma unroll
            for (uint j = 0; j < READS; ++j) {
                uint col = tid * READS + j;
                values[j] = 0.0f;
                if (col < WIDTH) {
                    X product = X(branch[(group / GROUPS) * WIDTH + col] * mix[group]);
                    X value = X(x[base + col] + product);
                    hidden[base + col] = value;
                    values[j] = float(value);
                }
            }
        }
        """
    elif residual == "add":
        load_values = r"""
        #pragma unroll
        for (uint j = 0; j < READS; ++j) {
            uint col = tid * READS + j;
            values[j] = 0.0f;
            if (col < WIDTH) {
                X value = X(x[base + col] + branch[base + col]);
                hidden[base + col] = value;
                values[j] = float(value);
            }
        }
        """
    else:
        load_values = r"""
        if constexpr (READS % 4 == 0 && WIDTH % 4 == 0) {
            #pragma unroll
            for (uint j = 0; j < READS; j += 4) {
                uint col = tid * READS + j;
                vec<X, 4> packed(0);
                if (col < WIDTH) {
                    auto src = reinterpret_cast<const device packed_vec<X, 4>*>(x + base + col);
                    packed = vec<X, 4>(*src);
                }
                #pragma unroll
                for (uint n = 0; n < 4; ++n) values[j + n] = float(packed[n]);
            }
        } else {
            #pragma unroll
            for (uint j = 0; j < READS; ++j) {
                uint col = tid * READS + j;
                values[j] = (col < WIDTH) ? float(x[base + col]) : 0.0f;
            }
        }
        """
    return mx.fast.metal_kernel(
        name="qwen4_rms" if residual is None else f"qwen4_rms_{residual}",
        input_names=["x", "weight", "gate", "eps"]
        + (["branch", "mix"] if residual else []),
        output_names=["out", "hidden"] if residual else ["out"],
        header=_METAL_MATH,
        source=r"""
        uint group = threadgroup_position_in_grid.y;
        uint tid = thread_position_in_threadgroup.x;
        uint lane = thread_index_in_simdgroup;
        uint simd_group = simdgroup_index_in_threadgroup;
        size_t base = size_t(group) * WIDTH;

        float values[READS];
        float squares = 0.0f;
        using Out = conditional_t<STATS, float, X>;
        LOAD_VALUES
        #pragma unroll
        for (uint j = 0; j < READS; ++j) {
            squares += values[j] * values[j];
        }
        squares = simd_sum(squares);

        // MLX's native gated RMSNorm uses four consecutive elements per lane.
        // Keep its second SIMD reduction, including for the one-SIMD case.
        threadgroup float sums[32];
        threadgroup float shared_inverse[1];
        float inverse = 0.0f;
        if constexpr (SIMDS == 1) {
            float total = simd_sum(lane == 0 ? squares : 0.0f);
            inverse = metal::precise::rsqrt(total / WIDTH + eps);
            if constexpr (STATS) {
                if (lane == 0) out[group] = Out(inverse);
            }
        } else {
            if (lane == 0) {
                sums[simd_group] = squares;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_group == 0) {
                float total = simd_sum(lane < SIMDS ? sums[lane] : 0.0f);
                if (lane == 0) {
                    float value = metal::precise::rsqrt(total / WIDTH + eps);
                    if constexpr (STATS) out[group] = Out(value);
                    else shared_inverse[0] = value;
                }
            }
            if constexpr (!STATS) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                inverse = shared_inverse[0];
            }
        }

        if constexpr (!STATS) {
            const uint weight_base = CENTERED ? (group % GROUPS) * WIDTH : 0;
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
        }
        """.replace("LOAD_VALUES", load_values),
    )


def _metal_rms(x, weight, eps, width, *, gate=None, sigmoid=False, residual=None, stats=False):
    centered = gate is None
    norm_dtype = x.dtype if centered else mx.result_type(x, weight)
    simds = min(8, (width + 127) // 128)
    threads = 32 * simds
    reads = (width + threads - 1) // threads if centered else 4
    kind, operands = residual if residual else (None, ())
    stat_shape = (*x.shape[:-1], x.shape[-1] // width)
    outputs = _rms_kernel(kind)(
        inputs=[x, weight, x if centered else gate, eps, *operands],
        template=[
            ("WIDTH", width),
            ("GROUPS", x.shape[-1] // width),
            ("READS", reads),
            ("SIMDS", simds),
            ("X", x.dtype),
            ("NormT", norm_dtype),
            ("CENTERED", centered),
            ("SIGMOID", sigmoid),
            ("STATS", stats),
        ],
        grid=(threads, x.size // width, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[stat_shape if stats else x.shape] + ([x.shape] if kind else []),
        output_dtypes=[mx.float32 if stats else x.dtype] + ([x.dtype] if kind else []),
    )
    return (outputs[1], outputs[0]) if kind else outputs[0]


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


_HC_MATERIALIZED_NORM_TOKENS = 4


def _hc_defer_norm(hidden, width):
    return (
        hidden.ndim == 3
        and hidden.shape[-1] == 8192
        and width == 2048
        and hidden.dtype in (mx.bfloat16, mx.float16)
        # Decode projections can reuse the rounded norm from the residual
        # kernel across all output tiles, including in batched verification.
        and hidden.shape[1] > _HC_MATERIALIZED_NORM_TOKENS
        and (hidden.shape[1] <= 32 or _hc_nax_available())
    )


def inject_and_norm(branch, hidden, weights, norm=None, *, defer_norm=False):
    """Return the cast residual and optionally its norm or four inverse RMS values."""
    if (
        norm is not None
        and _metal_inference(hidden, norm.training)
        and norm.group_size == branch.shape[-1]
        and hidden.shape == (*branch.shape[:-1], 4 * branch.shape[-1])
        and weights.shape == (*branch.shape[:-1], 4)
        and hidden.dtype == branch.dtype == weights.dtype
    ):
        return _metal_rms(
            hidden, norm.weight, norm.eps, norm.group_size,
            residual=("inject", (branch, weights)),
            stats=defer_norm and _hc_defer_norm(hidden, norm.group_size),
        )
    return inject(branch, hidden, weights), None


def add_and_norm(hidden, ple, norm, *, defer_norm=False):
    if (
        _metal_inference(hidden, norm.training)
        and hidden.shape == ple.shape
        and hidden.dtype == ple.dtype
    ):
        return _metal_rms(
            hidden, norm.weight, norm.eps, norm.group_size or hidden.shape[-1],
            residual=("add", (ple, hidden)),
            stats=defer_norm and _hc_defer_norm(hidden, norm.group_size),
        )
    return hidden + ple, None


@lru_cache(maxsize=1)
def _index_pool_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_index_pool_rms",
        input_names=["keys", "starts", "weight", "eps"],
        output_names=["out"],
        ensure_row_contiguous=False,
        header=_METAL_MATH,
        source=r"""
        const uint lane = thread_index_in_simdgroup;
        const uint block = threadgroup_position_in_grid.y;
        const uint batch = threadgroup_position_in_grid.z;
        const int start = RAGGED
            ? starts[batch * starts_strides[0] + block * starts_strides[1]]
            : int(block * 4);
        float4 pooled(0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int token = min(start + i, keys_shape[1] - 1);
            const size_t base = size_t(batch) * keys_strides[0] + size_t(token) * keys_strides[1];
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                pooled[j] += float(keys[base + (lane * 4 + j) * keys_strides[2]]);
            }
        }
        float squares = 0;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            pooled[j] = float(T(pooled[j] * 0.25f));
            squares += pooled[j] * pooled[j];
        }
        squares = simd_sum(squares);
        const float sum = simd_sum(lane == 0 ? squares : 0.0f);
        const float inv = metal::precise::rsqrt(sum / 128.0f + eps);
        const size_t base = (size_t(batch) * threadgroups_per_grid.y + block) * 128;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const uint col = lane * 4 + j;
            float normed = pooled[j] * inv;
            out[base + col] = T(normed * (1.0f + float(weight[col * weight_strides[0]])));
        }
        """,
    )


def index_pool_and_norm(norm, keys, starts, blocks, ratio, *, training=False):
    if (
        ratio != 4
        or keys.shape[-1] != 128
        or not _metal_inference(keys, training or norm.training)
    ):
        return None
    batch = keys.shape[0]
    ragged = starts is not None
    if not ragged:
        starts = mx.array([[0]], dtype=mx.int32)
    return _index_pool_kernel()(
        inputs=[keys, starts, norm.weight, norm.eps],
        template=[("T", keys.dtype), ("RAGGED", ragged)],
        grid=(32, blocks, batch),
        threadgroup=(32, 1, 1),
        output_shapes=[(batch, blocks, 128)],
        output_dtypes=[keys.dtype],
    )[0]


@lru_cache(maxsize=4)
def _hyper_finish_kernel(injection, *, vectorized=False):
    source = r"""
    #pragma clang fp contract(off)
    uint d = thread_position_in_grid.x;
    size_t row = thread_position_in_grid.y;
    size_t base = row * 4 * D + d;
    T mixed = T(0);
    #pragma unroll
    for (uint hc = 0; hc < 4; ++hc) {
        size_t index = base + hc * D;
        T product = T(qwen4_sigmoid(projected[index]) * normed[index]);
        mixed = T(product + mixed);
    }
    out[row * D + d] = T(mixed * T(0.25f));
    """
    if vectorized:
        source = r"""
        #pragma clang fp contract(off)
        const uint d = thread_position_in_grid.x * 4;
        const size_t row = thread_position_in_grid.y;
        using Packed = packed_vec<T, 4>;
        vec<T, 4> mixed(0);
        #pragma unroll
        for (uint h = 0; h < 4; ++h) {
            const size_t index = (row * 4 + h) * D + d;
            const auto up = vec<T, 4>(*reinterpret_cast<const device Packed*>(projected + index));
            const auto x = vec<T, 4>(*reinterpret_cast<const device Packed*>(normed + index));
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                T product = T(qwen4_sigmoid(up[i]) * x[i]);
                mixed[i] = T(product + mixed[i]);
            }
        }
        *reinterpret_cast<device Packed*>(out + row * D + d) = Packed(mixed * T(0.25f));
        """
    if injection:
        source += r"""
        if (d < 4) {
            #pragma unroll
            for (uint i = 0; i < GATES_PER_THREAD; ++i) {
                size_t index = row * 4 + d + i;
                T reduced_gate = T(gate[index] * T(0.25f));
                inject_weights[index] = T(T(2) * qwen4_sigmoid(reduced_gate));
            }
        }
        """.replace("GATES_PER_THREAD", "4" if vectorized else "1")
    return mx.fast.metal_kernel(
        name=f"qwen4_hyper_finish_{int(injection)}{'_vec4' if vectorized else ''}",
        input_names=["projected", "normed", *(["gate"] if injection else [])],
        output_names=["out", *(["inject_weights"] if injection else [])],
        header=_METAL_MATH,
        source=source,
    )


def _hyper_finish(module, projected, normed, gate, mix_streams, injection_gate):
    width = module.hidden_size
    if (
        module.hc_count == 4
        and width >= 4
        and _metal_inference(normed, getattr(module, "training", False))
        and normed.shape[-1] == 4 * width
        and projected.shape == normed.shape
        and projected.dtype == normed.dtype
        and (gate is None or (gate.shape == (*normed.shape[:-1], 4) and gate.dtype == normed.dtype))
    ):
        injection = gate is not None
        return _hyper_finish_kernel(injection)(
            inputs=[projected, normed, *([gate] if injection else [])],
            template=[("T", normed.dtype), ("D", width)],
            grid=(width, normed.size // (4 * width), 1),
            threadgroup=(min(width, 128), 1, 1),
            output_shapes=[(*normed.shape[:-1], width), *([gate.shape] if injection else [])],
            output_dtypes=[normed.dtype] * (1 + injection),
        )
    mixed = mix_streams(projected, normed)
    return (mixed,) if gate is None else (mixed, injection_gate(gate))


def _dense_weights(linears, x):
    if not all(type(linear) is nn.Linear and "bias" not in linear for linear in linears):
        return None
    weights = tuple(linear.weight for linear in linears)
    if all(w.ndim == 2 and w.dtype == x.dtype and w.shape[1] == x.shape[-1] for w in weights):
        return weights
    return None


_HC_UP_HEADER = _METAL_MATH + r"""
template <typename T, typename W>
inline T qwen4_hc_norm(T x, W weight, float inverse) {
    return T((float(x) * inverse) * (1.0f + float(weight)));
}

template <typename T>
inline T qwen4_hc_activate(T x) {
    T z = T(x * T(0.25f));
    return T(z * qwen4_sigmoid(z));
}

template <typename T>
inline T qwen4_hc_product(float acc, T normed) {
    return T(qwen4_sigmoid(T(acc)) * normed);
}

template <typename T>
inline T qwen4_hc_gate(T x) {
    return T(T(2) * qwen4_sigmoid(T(x * T(0.25f))));
}
"""


@lru_cache(maxsize=2)
def _hc_prefill_activation_kernel(inject_gate):
    source = r"""
    const size_t tile = thread_position_in_grid.x;
    const size_t row = tile / (K / 4);
    const uint col = (tile % (K / 4)) * 4;
    using Packed = packed_vec<T, 4>;
    const auto values = vec<T, 4>(*reinterpret_cast<const device Packed*>(down + row * I + col));
    vec<T, 4> activated;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) activated[i] = qwen4_hc_activate(values[i]);
    *reinterpret_cast<device Packed*>(act + tile * 4) = Packed(activated);
    """
    if inject_gate:
        source += r"""
        if (col == 0) {
            const auto gate = vec<T, 4>(*reinterpret_cast<const device Packed*>(down + row * I + K));
            vec<T, 4> weights;
            #pragma unroll
            for (uint i = 0; i < 4; ++i) weights[i] = qwen4_hc_gate(gate[i]);
            *reinterpret_cast<device Packed*>(inject_weights + row * 4) = Packed(weights);
        }
        """
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_prefill_activation_{int(inject_gate)}",
        input_names=["down"],
        output_names=["act", *(["inject_weights"] if inject_gate else [])],
        header=_HC_UP_HEADER,
        source=source,
    )


def _hc_prefill_up(down, up_weight, normed, *, inject_gate):
    rank = up_weight.shape[1]
    rows = down.shape[0] * down.shape[1]
    shapes = [(*down.shape[:-1], rank)]
    if inject_gate:
        shapes.append((*down.shape[:-1], 4))
    act, *injection = _hc_prefill_activation_kernel(inject_gate)(
        inputs=[down],
        template=[("T", down.dtype), ("I", down.shape[-1]), ("K", rank)],
        grid=(rows * rank // 4, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=shapes,
        output_dtypes=[down.dtype] * len(shapes),
    )
    # Let Steel choose the native GEMM tile. Finish four adjacent features per
    # thread, preserving the scalar epilogue's product and sum rounding.
    projected = act @ up_weight.T
    width = up_weight.shape[0] // 4
    (mixed,) = _hyper_finish_kernel(False, vectorized=True)(
        inputs=[projected, normed],
        template=[("T", normed.dtype), ("D", width)],
        grid=(width // 4, rows, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*normed.shape[:-1], width)],
        output_dtypes=[normed.dtype],
    )
    return (mixed, *injection)


@lru_cache(maxsize=2)
def _hc_down_kernel(inject_gate):
    source = r"""
    constexpr uint width = 8192, block_k = 1024;
    const uint output = threadgroup_position_in_grid.x;
    const uint first_row = threadgroup_position_in_grid.y * ROWS;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint col0 = (simd * 32 + lane) * 4;
    const uint tokens = uint(hidden_shape[0]) * uint(hidden_shape[1]);
    const device T* weight = DOWN_WEIGHT;
    float accum[ROWS] = {};
    #pragma clang loop unroll(disable)
    for (uint base = 0; base < width; base += block_k) {
        const uint k = base + col0;
        const auto w = vec<T, 4>(*reinterpret_cast<const device packed_vec<T, 4>*>(weight + k));
        float4 scale(0);
        if constexpr (STATS) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) scale[j] = 1.0f + float(norm_weight[k + j]);
        }
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            const uint row = first_row + r;
            if (row < tokens) {
                const auto x = vec<T, 4>(*reinterpret_cast<const device packed_vec<T, 4>*>(
                    hidden + size_t(row) * width + k));
                const float inv = STATS ? float(inverse[row * 4 + base / 2048]) : 0.0f;
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    T value = x[j];
                    if constexpr (STATS) value = T((float(value) * inv) * scale[j]);
                    accum[r] += float(w[j]) * float(value);
                }
            }
        }
    }
    threadgroup float partials[8 * ROWS];
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        #pragma unroll
        for (ushort step = 16; step >= 1; step >>= 1) {
            accum[r] += simd_shuffle_down(accum[r], step);
        }
        if (lane == 0) partials[simd * ROWS + r] = accum[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd != 0 || lane != 0) return;
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        const uint row = first_row + r;
        if (row < tokens) {
            #pragma unroll
            for (uint s = 1; s < 8; ++s) accum[r] += partials[s * ROWS + r];
            WRITE_OUTPUT
        }
    }
    """
    source = source.replace(
        "DOWN_WEIGHT",
        "output < K ? down + size_t(output) * width : gate + size_t(output - K) * width"
        if inject_gate else "down + size_t(output) * width",
    ).replace(
        "WRITE_OUTPUT",
        ("if (output >= K) weights[row * 4 + output - K] = qwen4_hc_gate(T(accum[r])); else "
         if inject_gate else "") +
        "act[size_t(row) * K + output] = qwen4_hc_activate(T(accum[r]));",
    )
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_down_simd_{int(inject_gate)}",
        input_names=["hidden", "norm_weight", "inverse", "down"] + (["gate"] if inject_gate else []),
        output_names=["act", "weights"] if inject_gate else ["act"],
        header=_HC_UP_HEADER,
        source=source,
    )


_HC_UP_SIMD = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y * ROWS;
    const uint d = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint tokens = uint(act_shape[0]) * uint(act_shape[1]);
    alignas(8) threadgroup T activation[ROWS * K];
    for (uint i = tid; i < ROWS * K; i += 128) {
        const uint r = row + i / K;
        activation[i] = r < tokens ? act[size_t(r) * K + i % K] : T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

"""

_HC_UP_SIMD_PROJECT = r"""
    // Match the singleton GEMV's four consecutive K values per lane and
    // its shuffle order. Each weight vector is reused for the active rows.
    float4 dot0(0.0f), dot1(0.0f), dot2(0.0f), dot3(0.0f);
    #pragma unroll
    for (uint base = 0; base < K; base += 128) {
        const uint k = base + lane * 4;
        if (k >= K) continue;
        using Packed = packed_vec<T, 4>;
        const auto a = reinterpret_cast<threadgroup Packed*>(activation + k);
        const float4 a0 = float4(vec<T, 4>(a[0]));
        const float4 a1 = ROWS > 1 ? float4(vec<T, 4>(a[K / 4])) : float4(0.0f);
        const float4 a2 = ROWS > 2 ? float4(vec<T, 4>(a[2 * K / 4])) : float4(0.0f);
        const float4 a3 = ROWS > 3 ? float4(vec<T, 4>(a[3 * K / 4])) : float4(0.0f);
        const auto w = reinterpret_cast<const device Packed*>(up + size_t(d) * K + k);
        const float4 w0 = float4(vec<T, 4>(w[0]));
        const float4 w1 = float4(vec<T, 4>(w[D * K / 4]));
        const float4 w2 = float4(vec<T, 4>(w[2 * D * K / 4]));
        const float4 w3 = float4(vec<T, 4>(w[3 * D * K / 4]));
        #pragma unroll
        for (uint n = 0; n < 4; ++n) {
            const float4 row_values(a0[n], a1[n], a2[n], a3[n]);
            dot0 += w0[n] * row_values;
            dot1 += w1[n] * row_values;
            dot2 += w2[n] * row_values;
            dot3 += w3[n] * row_values;
        }
    }
    #pragma unroll
    for (ushort step = 16; step >= 1; step >>= 1) {
        dot0 += simd_shuffle_down(dot0, step);
        dot1 += simd_shuffle_down(dot1, step);
        dot2 += simd_shuffle_down(dot2, step);
        dot3 += simd_shuffle_down(dot3, step);
    }
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        if (lane == 0 && row + r < tokens) {
            const float4 dots(dot0[r], dot1[r], dot2[r], dot3[r]);
            T mixed = T(0);
            #pragma unroll
            for (uint h = 0; h < 4; ++h) {
                size_t index = (size_t(row + r) * 4 + h) * D + d;
                T value = hidden[index];
                if constexpr (STATS) {
                    value = qwen4_hc_norm(value, norm_weight[h * D + d], inverse[(row + r) * 4 + h]);
                }
                T product = qwen4_hc_product(dots[h], value);
                mixed = T(product + mixed);
            }
            out[size_t(row + r) * D + d] = T(mixed * T(0.25f));
        }
    }
"""


@lru_cache(maxsize=1)
def _hc_up_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_hc_up_simd",
        input_names=["act", "up", "hidden", "norm_weight", "inverse"],
        output_names=["out"],
        header=_HC_UP_HEADER,
        source=_HC_UP_SIMD + _HC_UP_SIMD_PROJECT,
    )


_HC_NAX_HEADER = _HC_UP_HEADER + r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <typename T>
inline vec<T, 8> qwen4_hc_load8(const device T* p) {
    using Wide = vec<T, 8>;
    if ((reinterpret_cast<ulong>(p) & (alignof(Wide) - 1)) == 0) {
        return *reinterpret_cast<const device Wide*>(p);
    }
    using Packed = packed_vec<T, 4>;
    const auto halves = reinterpret_cast<const device Packed*>(p);
    return Wide(vec<T, 4>(halves[0]), vec<T, 4>(halves[1]));
}
"""

_HC_NAX_ACCUMULATOR = r"""
    constexpr auto desc = matmul2d_descriptor(
        32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    auto a0 = a.template slice<32, 32>(0, 0);
    auto b0 = b.template slice<32, 32>(0, 0);
    using A = remove_addrspace_t<decltype(a0)>;
    using B = remove_addrspace_t<decltype(b0)>;
    matmul2d<desc, execution_simdgroup> mma;
    auto acc = mma.template get_destination_cooperative_tensor<A, B, float>();
    #pragma unroll
    for (ushort i = 0; i < 32; ++i) acc[i] = 0.0f;
"""


@lru_cache(maxsize=2)
def _hc_norm_down_nax_kernel(inject_gate):
    source = r"""
    constexpr uint rows = 64, cols = 128, depth = 64, pitch = depth + 8;
    constexpr uint width = 8192, threads = 256, packs = depth / 8;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint r0 = threadgroup_position_in_grid.y * rows;
    const uint c0 = threadgroup_position_in_grid.x * cols;
    const uint r_simd = (sg / 4) * 32, c_simd = (sg % 4) * 32;
    const uint tokens = uint(hidden_shape[0]) * uint(hidden_shape[1]);
    const uint inner = (tid % packs) * 8;
    using Pack = vec<T, 8>;
    alignas(16) threadgroup T a_tile[rows * pitch], b_tile[cols * pitch];
    auto a = tensor(a_tile + r_simd * pitch, extents<int, depth, 32>{}, array<int, 2>{1, pitch});
    auto b = tensor(b_tile + c_simd * pitch, extents<int, depth, 32>{}, array<int, 2>{1, pitch});
    INITIALIZE_ACCUMULATOR
    auto a1 = a.template slice<32, 32>(32, 0);
    auto b1 = b.template slice<32, 32>(32, 0);
    GATE_SETUP
    #pragma clang loop unroll(disable)
    for (uint k = 0; k < width; k += depth) {
        const uint feature = k + inner;
        GATE_LOAD
        #pragma unroll
        for (uint slot = 0; slot < rows * packs / threads; ++slot) {
            const uint outer = (tid + slot * threads) / packs;
            const uint row = r0 + outer;
            Pack av(0);
            if (row < tokens) {
                av = qwen4_hc_load8(hidden + size_t(row) * width + feature);
                if constexpr (STATS) {
                    const float inv = inverse[row * 4 + k / 2048];
                    #pragma unroll
                    for (uint j = 0; j < 8; ++j) {
                        av[j] = qwen4_hc_norm(av[j], norm_weight[feature + j], inv);
                    }
                }
            }
            GATE_ACCUMULATE
            *reinterpret_cast<threadgroup Pack*>(a_tile + outer * pitch + inner) = av;
        }
        #pragma unroll
        for (uint slot = 0; slot < cols * packs / threads; ++slot) {
            const uint i = tid + slot * threads;
            const uint outer = i / packs, col = c0 + outer;
            Pack bv(0);
            if (K % cols == 0 || col < K) {
                bv = qwen4_hc_load8(down + size_t(col) * width + feature);
            }
            *reinterpret_cast<threadgroup Pack*>(b_tile + outer * pitch + inner) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma.run(a0, b0, acc);
        mma.run(a1, b1, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (ushort i = 0; i < 32; ++i) {
        const auto xy = acc.get_multidimensional_index(i);
        const uint row = r0 + r_simd + xy[1], col = c0 + c_simd + xy[0];
        if (row < tokens && (K % cols == 0 || col < K)) {
            act[size_t(row) * K + col] = qwen4_hc_activate(T(acc[i]));
        }
    }
    GATE_STORE
    """
    # The four injection projections share the normalized A vectors in tile
    # zero. Eight consecutive SIMD lanes stage one row and reduce its gate dots.
    gate_source = {
        "GATE_SETUP": "float4 gate_first(0.0f), gate_second(0.0f);",
        "GATE_LOAD": r"""
        Pack g0, g1, g2, g3;
        if (c0 == 0) {
            g0 = qwen4_hc_load8(gate + feature);
            g1 = qwen4_hc_load8(gate + width + feature);
            g2 = qwen4_hc_load8(gate + 2 * width + feature);
            g3 = qwen4_hc_load8(gate + 3 * width + feature);
        }
        """,
        "GATE_ACCUMULATE": r"""
        if (c0 == 0) {
            float4 dots = slot == 0 ? gate_first : gate_second;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) dots += float(av[j]) * float4(g0[j], g1[j], g2[j], g3[j]);
            if (slot == 0) gate_first = dots;
            else gate_second = dots;
        }
        """,
        "GATE_STORE": r"""
        if (c0 == 0) {
            #pragma unroll
            for (uint slot = 0; slot < rows * packs / threads; ++slot) {
                const uint row = r0 + (tid + slot * threads) / packs;
                float4 dots = slot == 0 ? gate_first : gate_second;
                #pragma unroll
                for (ushort step = 4; step >= 1; step >>= 1) {
                    dots += simd_shuffle_down(dots, step);
                }
                if (inner == 0 && row < tokens) {
                    #pragma unroll
                    for (uint h = 0; h < 4; ++h) {
                        weights[size_t(row) * 4 + h] = qwen4_hc_gate(T(dots[h]));
                    }
                }
            }
        }
        """,
    }
    source = source.replace("INITIALIZE_ACCUMULATOR", _HC_NAX_ACCUMULATOR)
    for placeholder, section in gate_source.items():
        source = source.replace(placeholder, section if inject_gate else "")
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_norm_down_nax_{int(inject_gate)}",
        input_names=["hidden", "norm_weight", "inverse", "down"] + (["gate"] if inject_gate else []),
        output_names=["act", "weights"] if inject_gate else ["act"],
        header=_HC_NAX_HEADER,
        source=source,
    )


@lru_cache(maxsize=1)
def _hc_up_mix_nax_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_hc_up_mix_nax",
        input_names=["act", "up", "hidden", "norm_weight", "inverse"],
        output_names=["out"],
        header=_HC_NAX_HEADER,
        source=r"""
    constexpr uint rows = 32, cols = 64, depth = 32, pitch = depth + 8;
    constexpr uint width = 2048, threads = 256, streams = 4;
    const uint tid = thread_position_in_threadgroup.x;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint h = sg / 2, c_simd = (sg % 2) * 32;
    const uint r0 = threadgroup_position_in_grid.y * rows;
    const uint c0 = threadgroup_position_in_grid.x * cols;
    const uint tokens = uint(act_shape[0]) * uint(act_shape[1]);
    using Pack = vec<T, 8>;
    alignas(16) threadgroup T a_tile[rows * pitch], b_tile[streams * cols * pitch];
    auto a = tensor(a_tile, extents<int, depth, rows>{}, array<int, 2>{1, pitch});
    auto b = tensor(b_tile + (h * cols + c_simd) * pitch,
                    extents<int, depth, 32>{}, array<int, 2>{1, pitch});
    INITIALIZE_ACCUMULATOR
    // Stage A once per depth step and let the four pairs of SIMD groups
    // compute the four streams concurrently.
    #pragma clang loop unroll(disable)
    for (uint k = 0; k < K; k += depth) {
        if (tid < rows * (depth / 8)) {
            const uint outer = tid / (depth / 8), inner = (tid % (depth / 8)) * 8;
            const uint row = r0 + outer;
            const Pack av = row < tokens
                ? qwen4_hc_load8(act + size_t(row) * K + k + inner)
                : Pack(0);
            *reinterpret_cast<threadgroup Pack*>(a_tile + outer * pitch + inner) = av;
        }
        #pragma unroll
        for (uint slot = 0; slot < streams * cols * (depth / 8) / threads; ++slot) {
            const uint i = tid + slot * threads;
            const uint outer = i / (depth / 8), inner = (i % (depth / 8)) * 8;
            const uint feature = (outer / cols) * width + c0 + outer % cols;
            const Pack bv = qwen4_hc_load8(up + size_t(feature) * K + k + inner);
            *reinterpret_cast<threadgroup Pack*>(b_tile + outer * pitch + inner) = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma.run(a0, b0, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // B staging is dead after the final MMA barrier. Reuse it to exchange
    // rounded products without an intermediate dispatch or allocation.
    #pragma unroll
    for (ushort i = 0; i < 32; ++i) {
        const auto xy = acc.get_multidimensional_index(i);
        const uint row = r0 + xy[1], col = c_simd + xy[0];
        if (row < tokens) {
            const uint feature = h * width + c0 + col;
            T value = hidden[size_t(row) * streams * width + feature];
            if constexpr (STATS) {
                value = qwen4_hc_norm(value, norm_weight[feature], inverse[row * streams + h]);
            }
            b_tile[(h * rows + xy[1]) * cols + col] = qwen4_hc_product(acc[i], value);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint slot = 0; slot < rows * cols / threads; ++slot) {
        const uint i = tid + slot * threads;
        const uint row = r0 + i / cols, col = c0 + i % cols;
        if (row < tokens) {
            T sum = T(0);
            #pragma unroll
            for (uint stream = 0; stream < streams; ++stream) {
                sum = T(b_tile[stream * rows * cols + i] + sum);
            }
            out[size_t(row) * width + col] = T(sum * T(0.25f));
        }
    }
    """.replace("INITIALIZE_ACCUMULATOR", _HC_NAX_ACCUMULATOR),
    )


def _hc_nax_available():
    return getattr(mx.metal, "is_nax_available", lambda: False)()


def _hc_nax_projections(hidden, norm_weight, inverse, weights, up, template):
    tokens = hidden.size // 8192
    rank = up.shape[1]
    inject_gate = len(weights) == 2
    act, *injection = _hc_norm_down_nax_kernel(inject_gate)(
        inputs=[hidden, norm_weight, inverse, *weights],
        template=template,
        grid=(256 * ((rank + 127) // 128), (tokens + 63) // 64, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*hidden.shape[:-1], rank)] + ([(*hidden.shape[:-1], 4)] if inject_gate else []),
        output_dtypes=[hidden.dtype] * len(weights),
    )
    (mixed,) = _hc_up_mix_nax_kernel()(
        inputs=[act, up, hidden, norm_weight, inverse],
        template=template,
        grid=(256 * (2048 // 64), (tokens + 31) // 32, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*hidden.shape[:-1], 2048)],
        output_dtypes=[hidden.dtype],
    )
    return (mixed, *injection)


def _fused_hc_projections(module, hidden, normed, *, verify):
    if (
        module.hc_count != 4
        or module.hidden_size != 2048
        or hidden.ndim != 3
        or hidden.shape[-1] != 8192
        or hidden.dtype not in (mx.bfloat16, mx.float16)
        or not _metal_inference(hidden, module.training)
        or (normed is not None and normed.shape == hidden.shape and normed.dtype != hidden.dtype)
    ):
        return None
    # The verifier's dense projection must use the decode reduction, even
    # when its caller supplies a longer block.
    prefill = hidden.shape[1] > 32 and not verify
    inject_gate = "block_inject_weight" in module
    down_linears = (module.input_mix_weight_down,)
    if inject_gate:
        down_linears += (module.block_inject_weight,)
    weights = _dense_weights(down_linears, hidden)
    if weights is None:
        return None
    rank = weights[0].shape[0]
    if rank not in (256, 320) or (inject_gate and weights[1].shape[0] != 4):
        return None
    up = module.input_mix_weight_up
    if (
        type(up) is not nn.Linear
        or "bias" in up
        or up.weight.shape != (8192, rank)
        or up.weight.dtype != hidden.dtype
    ):
        return None
    nax = prefill and _hc_nax_available()
    norm = module.hc_norm
    if prefill and not nax:
        if normed is None or normed.shape != hidden.shape:
            normed = norm(hidden)
        down = normed @ weights[0].T
        if inject_gate:
            down = mx.concatenate((down, normed @ weights[1].T), axis=-1)
        return _hc_prefill_up(down, up.weight, normed, inject_gate=inject_gate)
    if normed is None:
        if norm.group_size == 2048:
            normed = _metal_rms(
                hidden, norm.weight, norm.eps, 2048,
                stats=hidden.shape[1] > _HC_MATERIALIZED_NORM_TOKENS,
            )
        else:
            normed = norm(hidden)
    stats = normed.shape != hidden.shape
    values = hidden if stats else normed
    tokens = values.size // 8192
    template = [("T", values.dtype), ("K", rank), ("STATS", stats)]
    if nax:
        return _hc_nax_projections(values, norm.weight, normed, weights, up.weight, template)

    rows = min(tokens, 4)
    row_tiles = (tokens + rows - 1) // rows
    template = [*template, ("ROWS", rows)]
    act, *injection = _hc_down_kernel(inject_gate)(
        inputs=[values, norm.weight, normed, *weights],
        template=template,
        grid=(256 * (rank + 4 * inject_gate), row_tiles, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(*values.shape[:-1], rank)] + ([(*values.shape[:-1], 4)] if inject_gate else []),
        output_dtypes=[values.dtype] * len(weights),
    )
    (mixed,) = _hc_up_kernel()(
        inputs=[act, up.weight, values, norm.weight, normed],
        template=[*template, ("D", 2048)],
        grid=(128 * (2048 // 4), row_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(*values.shape[:-1], 2048)],
        output_dtypes=[values.dtype],
    )
    return (mixed, *injection)


def hyper_connection(module, hyper_input, linears=None, *, normed=None, verify=False):
    # Only the ordinary path and Qwen4's built-in verifier can select the
    # custom projection. Other projection callbacks retain their own behavior.
    if linears is None or verify:
        fused = _fused_hc_projections(module, hyper_input, normed, verify=verify)
        if fused is not None:
            return fused[0] if len(fused) == 1 else (fused[0], hyper_input, fused[1])
    if normed is None or normed.shape != hyper_input.shape:
        normed = module.hc_norm(hyper_input)
    return _hyper_connection_reference(module, hyper_input, normed, linears)


def _hyper_connection_reference(module, hyper_input, normed, linears):
    activate, mix_streams, injection_gate = hyper_pointwise(
        module.hc_count, module.hidden_size
    )
    if "block_inject_weight" not in module:
        linears = linears or _apply_linears
        down = linears((module.input_mix_weight_down,), normed)[0]
        up = linears((module.input_mix_weight_up,), activate(down))[0]
        return _hyper_finish(module, up, normed, None, mix_streams, injection_gate)[0]
    if linears is None:
        down = module.input_mix_weight_down(normed)
        gate = _decode_equivalent_quantized(module.block_inject_weight, normed)
        linears = _apply_linears
    else:
        down, gate = linears(
            (module.input_mix_weight_down, module.block_inject_weight), normed
        )
    up = linears((module.input_mix_weight_up,), activate(down))[0]
    mixed, injection = _hyper_finish(module, up, normed, gate, mix_streams, injection_gate)
    return mixed, hyper_input, injection


def _apply_linears(linears, x):
    return tuple(linear(x) for linear in linears)


def _weight_buffer_address(weight):
    # MLX preserves the Python wrapper across slice assignments. Its buffer
    # protocol exposes the current view offset without reading any elements.
    with memoryview(weight) as view:
        if view.c_contiguous and not view.readonly:
            return addressof(c_char.from_buffer(view))
    return None


def _project_coinputs(module, linears, x, *, decode_only=False):
    """Run a packed projection for short decode or large prefill.

    The original checkpoint keys keep contiguous row views into one weight
    allocation. Check their backing storage even when using live decode weights.
    """
    cached = getattr(module, "_packed_coinput", None)
    if cached is not None:
        weights = _dense_weights(linears, cached[1])
        try:
            reuse = (
                weights is not None
                and len(cached[0]) == len(weights)
                and all(view is weight for view, weight in zip(cached[0], weights))
                and all(
                    _weight_buffer_address(weight) == address
                    for weight, address in zip(weights, cached[3])
                )
            )
        except (RuntimeError, ValueError) as err:
            if "eval an array during function transformations" not in str(err):
                raise
            reuse = False
        if not reuse:
            object.__delattr__(module, "_packed_coinput")
            cached = None

    if (
        x.ndim != 3
        or x.dtype != mx.bfloat16
        or x.shape[-1] <= 64
        or (x.shape[1] > VERIFY_TOKENS and (decode_only or x.shape[1] <= 16))
        or not _metal_inference(x, module.training)
    ):
        return None
    if cached is None:
        weights = _dense_weights(linears, x)
    if not weights or weights[0].shape[1] != x.shape[-1]:
        return None
    if x.shape[1] <= VERIFY_TOKENS:
        # The verifier already shares the launch and keeps each projection's
        # singleton reduction tree. It can use the live descriptors directly.
        return exact_speculative_verify_weights(weights, x)

    try:
        if cached is not None:
            _, packed, offsets, _ = cached
        else:
            offsets = tuple(accumulate(w.shape[0] for w in weights))[:-1]
            packed = mx.concatenate(weights, axis=0)
            views = tuple(mx.split(packed, offsets, axis=0))
            # Materialize the views once so unchanged prefill parameters can
            # be checked without submitting any GPU work.
            mx.eval(packed, *views)
            base = _weight_buffer_address(packed)
            if base is None or any(
                linear.weight is not weight for linear, weight in zip(linears, weights)
            ):
                return None
            row_bytes = packed.shape[1] * packed.itemsize
            addresses = tuple(base + offset * row_bytes for offset in (0, *offsets))
            for linear, view in zip(linears, views):
                linear.weight = view
            object.__setattr__(module, "_packed_coinput", (views, packed, offsets, addresses))
    except (RuntimeError, ValueError) as err:
        if "eval an array during function transformations" not in str(err):
            raise
        return None

    projected = x @ packed.T
    return tuple(mx.split(projected, offsets, axis=-1))


def _decode_equivalent_quantized(linear, x):
    if x.ndim == 3 and x.shape[1] > 1:
        result = singleton_quantized_linear(linear, x)
        if result is not None:
            return result
    return linear(x)


@lru_cache(maxsize=None)
def _gdn_prepare_kernel(update_state, record_window, ragged):
    return mx.fast.metal_kernel(
        name=f"qwen4_gdn_prepare_{int(update_state)}{int(record_window)}{int(ragged)}",
        input_names=["state", "qkv", "weight", "a", "b", "a_log", "dt_bias", "length"]
        + (["row_lengths"] if ragged else []),
        output_names=["q", "k", "v", "g", "beta"]
        + (["new_conv_state"] if update_state else [])
        + (["window"] if record_window else []),
        ensure_row_contiguous=False,
        header=_METAL_MATH + r"""
        template <typename T>
        inline vec<T, 4> qwen4_gdn_load4(const device T* p, int64_t stride) {
            using Vec = vec<T, 4>;
            if (stride == 1) {
                if ((reinterpret_cast<ulong>(p) & (alignof(Vec) - 1)) == 0) {
                    return *reinterpret_cast<const device Vec*>(p);
                }
                return Vec(*reinterpret_cast<const device packed_vec<T, 4>*>(p));
            }
            return Vec(p[0], p[stride], p[2 * stride], p[3 * stride]);
        }
        """,
        source=r"""
        constexpr uint QK = 16 * 128;
        constexpr uint V = 32 * 128;
        uint lane = thread_index_in_simdgroup;
        uint head = thread_position_in_grid.x / 32;
        size_t token = thread_position_in_grid.y;
        int64_t batch = token / length;
        uint time = token % length;
        uint col = head * 128 + lane * 4;
        using Packed = packed_vec<T, 4>;
        WINDOW_SETUP
        auto w = weight + col * weight_strides[0];
        float4 taps0 = float4(qwen4_gdn_load4(w, weight_strides[1]));
        float4 taps1 = float4(qwen4_gdn_load4(w + weight_strides[0], weight_strides[1]));
        float4 taps2 = float4(qwen4_gdn_load4(w + 2 * weight_strides[0], weight_strides[1]));
        float4 taps3 = float4(qwen4_gdn_load4(w + 3 * weight_strides[0], weight_strides[1]));
        float4 sum(0.0f);
        #pragma unroll
        for (uint tap = 0; tap < 4; ++tap) {
            uint t = time + tap;
            vec<T, 4> x = t < 3
                ? qwen4_gdn_load4(state + batch * state_strides[0] + t * state_strides[1] + col * state_strides[2], state_strides[2])
                : qwen4_gdn_load4(qkv + batch * qkv_strides[0] + (t - 3) * qkv_strides[1] + col * qkv_strides[2], qkv_strides[2]);
            sum += float4(x) * float4(taps0[tap], taps1[tap], taps2[tap], taps3[tap]);
            WINDOW_WRITE
        }
        vec<T, 4> prepared;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            T rounded = T(sum[c]);
            prepared[c] = T(rounded * qwen4_sigmoid(rounded));
        }
        if (head < 32) {
            // L2 epsilon is added to the sum of squares, in activation dtype.
            float squares = 0.0f;
            #pragma unroll
            for (uint c = 0; c < 4; ++c) {
                squares += float(T(prepared[c] * prepared[c]));
            }
            T inv = metal::precise::rsqrt(T(simd_sum(squares)) + T(1e-6f));
            size_t index = token * QK + col % QK;
            prepared *= inv;
            if (head < 16) {
                *reinterpret_cast<device Packed*>(q + index) = Packed(prepared * T(0.08838834764831845f));
            } else {
                *reinterpret_cast<device Packed*>(k + index) = Packed(prepared);
            }
        } else {
            *reinterpret_cast<device Packed*>(v + token * V + col - 2 * QK) = Packed(prepared);
        }

        // Reuse the 32 lanes of the first head for gate preparation.
        if (head == 0) {
            size_t index = token * 32 + lane;
            auto av = a[batch * a_strides[0] + time * a_strides[1] + lane * a_strides[2]];
            auto bv = b[batch * b_strides[0] + time * b_strides[1] + lane * b_strides[2]];
            GateT dt = GateT(av) + GateT(dt_bias[lane * dt_bias_strides[0]]);
            float log_decay = -metal::precise::exp(float(a_log[lane * a_log_strides[0]])) *
                              float(qwen4_softplus(dt));
            g[index] = metal::precise::exp(log_decay);
            beta[index] = float(qwen4_sigmoid(bv));
        }
        """.replace(
            "WINDOW_SETUP",
            (r"""
            uint end = uint(clamp(int64_t(row_lengths[batch * row_lengths_strides[0]]),
                                  int64_t(0), int64_t(length)));
            bool write_state = time == min(end, uint(length - 1));
            """ if ragged else r"""
            uint end = length;
            bool write_state = time + 1 == end;
            """) if update_state else "",
        ).replace(
            "WINDOW_WRITE",
            (r"""
            if (write_state && t >= end && t < end + 3) {
                size_t dst = (batch * 3 + t - end) * 8192 + col;
                *reinterpret_cast<device Packed*>(new_conv_state + dst) = Packed(x);
            }
            """ if update_state else "") + (r"""
            // The first window contributes its three history samples, and
            // each convolution contributes its current QKV sample.
            if (tap == 3 || time == 0) {
                size_t dst = (batch * (length + 3) + t) * 8192 + col;
                *reinterpret_cast<device Packed*>(window + dst) = Packed(x);
            }
            """ if record_window else ""),
        ),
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


def prepare_gdn(conv_state, conv, a, b, a_log, dt_bias, *, qkv=None, training=False, cache=None):
    """Prepare the GDN inputs and optionally advance its causal convolution cache."""
    batch, length, _ = a.shape
    if qkv is None:
        conv_input = conv_state
        conv_state, qkv = mx.split(conv_input, (conv.weight.shape[1] - 1,), axis=1)
    else:
        conv_input = None
    if (
        _metal_inference(qkv, training)
        and conv.weight.shape == (8192, 4, 1)
        and conv_state.shape == (batch, 3, 8192)
        and qkv.shape == (batch, length, 8192)
        and conv_state.dtype == conv.weight.dtype == qkv.dtype
        and a.shape == b.shape == (batch, length, 32)
    ):
        qk_shape = (batch, length, 16, 128)
        lengths = cache.lengths if cache is not None else None
        record_window = cache is not None and cache.is_speculating
        outputs = _gdn_prepare_kernel(cache is not None, record_window, lengths is not None)(
            inputs=[conv_state, qkv, conv.weight, a, b, a_log, dt_bias, length]
            + ([lengths] if lengths is not None else []),
            template=[
                ("T", qkv.dtype),
                ("GateT", mx.result_type(a, dt_bias)),
            ],
            grid=(64 * 32, batch * length, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[
                qk_shape, qk_shape, (batch, length, 32, 128), a.shape, b.shape
            ] + ([conv_state.shape] if cache is not None else [])
            + ([(batch, length + 3, 8192)] if record_window else []),
            output_dtypes=[qkv.dtype] * 3 + [mx.float32] * 2
            + [qkv.dtype] * (int(cache is not None) + int(record_window)),
        )
        if cache is not None:
            new_state = outputs[5]
            if record_window:
                cache.record_speculative_window(
                    0, outputs[6], 3, final_state=new_state if lengths is None else None
                )
            cache[0] = new_state
        return outputs[:5]
    if cache is not None:
        _update_gdn_conv_state(cache, conv_state, qkv)
    if conv_input is None:
        conv_input = mx.concatenate((conv_state, qkv), axis=1)
    return _prepare_gdn_reference(conv(conv_input), a, b, a_log, dt_bias)


def _update_gdn_conv_state(cache, conv_state, qkv):
    width, length = conv_state.shape[1], qkv.shape[1]
    lengths = cache.lengths
    if cache.history_capacity or length == 0 or width == 0:
        # The speculative cache keeps small causal windows for partial commits.
        cache.update_window(
            0, mx.concatenate((conv_state, qkv), axis=1), width, lengths=lengths
        )
        return
    if lengths is None:
        if length >= width:
            state = qkv[:, length - width:]
        else:
            state = mx.concatenate((conv_state[:, length:], qkv), axis=1)
        cache[0] = mx.contiguous(state)
        return
    positions = (mx.clip(lengths, 0, length)[:, None] + mx.arange(width))[..., None]
    from_state = mx.take_along_axis(conv_state, mx.minimum(positions, width - 1), axis=1)
    from_qkv = mx.take_along_axis(qkv, mx.maximum(positions - width, 0), axis=1)
    cache[0] = mx.where(positions < width, from_state, from_qkv)


def gated_delta_forward(layer, inputs, mask=None, cache=None, linears=None):
    batch, length, _ = inputs.shape
    projections = (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_a, layer.in_proj_b)
    packed = _project_coinputs(layer, projections, inputs, decode_only=linears is not None)
    if packed is not None:
        qkv, z, a, b = packed
    elif linears is None:
        qkv = layer.in_proj_qkv(inputs)
        z = layer.in_proj_z(inputs)
        b, a = layer._project_gates(inputs)
    else:
        qkv, z, a, b = linears(projections, inputs)
    if linears is None:
        linears = _apply_linears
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
    head_shape = (layer.num_k_heads, layer.head_k_dim, layer.num_v_heads, layer.head_v_dim)
    if head_shape == (16, 128, 32, 128):
        q, k, v, g, beta = prepare_gdn(
            conv_state,
            layer.conv1d,
            a,
            b,
            layer.A_log,
            layer.dt_bias,
            qkv=qkv,
            training=layer.training,
            cache=cache,
        )
    else:
        if cache is not None:
            _update_gdn_conv_state(cache, conv_state, qkv)
        conv_input = mx.concatenate((conv_state, qkv), axis=1)
        conv_output = nn.silu(layer.conv1d(conv_input))
        q, k, v = mx.split(conv_output, (layer.key_dim, 2 * layer.key_dim), axis=-1)
        q = q.reshape(batch, length, layer.num_k_heads, layer.head_k_dim)
        k = k.reshape(q.shape)
        v = v.reshape(batch, length, layer.num_v_heads, layer.head_v_dim)
        q, k = layer._normalize_qk(q, k)
        g, beta = _compute_g_beta(layer.A_log, a, b, layer.dt_bias)
    output = None
    z = z.reshape(v.shape)
    if (
        cache is not None
        and not layer.training
        and 1 <= length <= VERIFY_TOKENS
        and length == cache.history_capacity
    ):
        output = cache.update_gdn_replay(
            q, k, v, g, beta, mask, replay_window(), gate_norm=(z, layer.norm)
        )
    if output is None:
        output, _ = gated_delta_update_prepared(
            q, k, v, g, beta, mask=mask, cache=cache, use_kernel=not layer.training
        )
        output = layer.norm(output, z)
    if cache is not None and hasattr(cache, "advance"):
        cache.advance(length)
        _qwen3_5_advance_lengths_info(cache, length)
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


@partial(mx.compile, shapeless=True)
def _add_shared_expert(weighted, shared, gate):
    return weighted + mx.sigmoid(gate) * shared


@lru_cache(maxsize=3)
def _moe_unsort_weighted_sum_kernel(sorted_rows=True, add_shared=False):
    inputs = ["rows", "scores"]
    if sorted_rows:
        inputs.append("inv_order")
    if add_shared:
        inputs.extend(("shared", "gate"))
    index_expr = "inv_order[first + k]" if sorted_rows else "first + k"
    accum_expr = (
        "acc = fma(values, float4(scale), acc);"
        if sorted_rows else "acc += float4(vec<OutT, 4>(values * scale));"
    )
    shared_source = r"""
        const auto src = reinterpret_cast<const device Out*>(shared + token * WIDTH + col);
        const OutT factor = qwen4_sigmoid(gate[token]);
        const vec<OutT, 4> weighted_shared = vec<OutT, 4>(vec<OutT, 4>(*src) * factor);
        result += weighted_shared;
    """ if add_shared else ""
    name = "qwen4_moe_unsort_weighted_sum" if sorted_rows else "qwen4_moe_weighted_sum"
    return mx.fast.metal_kernel(
        name=f"{name}_shared" if add_shared else name,
        input_names=inputs,
        output_names=["out"],
        header=_METAL_MATH + r"""
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        """,
        source=f"""
        const size_t token = thread_position_in_grid.y;
        const uint col = thread_position_in_grid.x * 4;
        const size_t first = token * ROUTES;
        using Packed = packed_vec<T, 4>;
        float4 acc(0.0f);
        #pragma unroll
        for (uint k = 0; k < ROUTES; ++k) {{
            const size_t row = {index_expr};
            const auto src = reinterpret_cast<const device Packed*>(rows + row * WIDTH + col);
            const float4 values = float4(vec<T, 4>(*src));
            const float scale = float(scores[first + k]);
            {accum_expr}
        }}
        using Out = packed_vec<OutT, 4>;
        vec<OutT, 4> result = vec<OutT, 4>(acc);
        {shared_source}
        *reinterpret_cast<device Out*>(out + token * WIDTH + col) = Out(result);
        """,
    )


def _metal_moe_epilogue(rows, scores, shared, gate, *, inv_order=None):
    width, routes = rows.shape[-1], scores.shape[-1]
    dtype = mx.result_type(rows, scores)
    output_shape = (*scores.shape[:-1], width)
    if (
        routes != 8
        or width % 4 != 0
        or not _metal_inference(rows, False)
        or dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or (
            shared is not None
            and (
                shared.size < 8
                or shared.shape != output_shape
                or gate.shape != (*scores.shape[:-1], 1)
                or shared.dtype != dtype
                or gate.dtype != dtype
            )
        )
    ):
        return None
    inputs = [rows, scores]
    if inv_order is not None:
        if inv_order.dtype not in (mx.int32, mx.uint32):
            return None
        inputs.append(inv_order)
    if shared is not None:
        inputs.extend((shared, gate))
    return _moe_unsort_weighted_sum_kernel(inv_order is not None, shared is not None)(
        inputs=inputs,
        template=[("T", rows.dtype), ("OutT", dtype), ("ROUTES", routes), ("WIDTH", width)],
        grid=(width // 4, scores.size // routes, 1),
        threadgroup=(min(width // 4, 128), 1, 1),
        output_shapes=[output_shape],
        output_dtypes=[dtype],
    )[0]


def _decode_moe_epilogue(routed, scores, shared, gate):
    result = _metal_moe_epilogue(routed, scores, shared, gate)
    return moe_epilogue(routed, scores, shared, gate) if result is None else result


def fused_moe_unsort_weighted_sum(y_sorted, inv_order, routing_weights, shared=None, gate=None):
    """Reduce sorted expert rows using a valid inverse route permutation."""
    if (
        y_sorted.ndim != 2
        or routing_weights.ndim < 2
        or y_sorted.shape[0] != routing_weights.size
        or inv_order.size != routing_weights.size
    ):
        raise ValueError("Expected one sorted row and inverse index per routing weight")
    if (shared is None) != (gate is None):
        raise ValueError("Expected both shared expert output and its gate")
    result = _metal_moe_epilogue(y_sorted, routing_weights, shared, gate, inv_order=inv_order)
    if result is not None:
        return result
    dtype = mx.result_type(y_sorted, routing_weights)
    routed = y_sorted[inv_order.reshape(routing_weights.shape)].astype(mx.float32)
    weighted = (routed * routing_weights.astype(mx.float32)[..., None]).sum(axis=-2).astype(dtype)
    return weighted if shared is None else _add_shared_expert(weighted, shared, gate)


def _sorted_prefill_experts(switch, x, indices, scores, shared, gate_logits):
    if (
        type(switch) is not SwitchGLU
        or x.ndim != 3
        or x.shape[1] <= DECODE_BLOCK_SIZE
        or x.shape[-1] % 4 != 0
        or x.dtype not in (mx.bfloat16, mx.float16)
        or indices.shape[-1] != 8
        or indices.size < 64
        or not _metal_inference(x, switch.training)
    ):
        return None
    gate, up = switch.gate_proj, switch.up_proj
    # Leave partitioned experts on SwitchGLU's existing dispatch policy.
    if getattr(gate, "num_experts", None) != switch.num_experts:
        return None
    flat_indices = indices.flatten()
    order = mx.argsort(flat_indices)
    sorted_indices = flat_indices[order]
    inverse = _inverse_permutation(order)
    x_flat = x.reshape(-1, 1, x.shape[-1])
    perm = order // indices.shape[-1]
    fused_swiglu = getattr(mx.fast, "gather_qmm_swiglu", None)
    if (
        callable(fused_swiglu)
        and type(switch.activation) is SwiGLU
        and type(gate) is type(up) is QuantizedSwitchLinear
        and gate.mode == up.mode == "mxfp8"
        and gate.group_size == up.group_size
        and gate.bits == up.bits
        and gate.get("biases") is None
        and up.get("biases") is None
        and "bias" not in gate
        and "bias" not in up
        and os.environ.get("MLX_MXFP8_FUSED_SWIGLU", "1") != "0"
    ):
        activated = fused_swiglu(
            x_flat, gate.weight, gate.scales, up.weight, up.scales,
            lhs_indices=perm, rhs_indices=sorted_indices, sorted_indices=True,
            group_size=gate.group_size, bits=gate.bits, mode=gate.mode,
        )
    else:
        sorted_x = x_flat[perm]
        activated = switch.activation(
            up(sorted_x, sorted_indices, sorted_indices=True),
            gate(sorted_x, sorted_indices, sorted_indices=True),
        )
    sorted_rows = switch.down_proj(activated, sorted_indices, sorted_indices=True).squeeze(-2)
    return fused_moe_unsort_weighted_sum(sorted_rows, inverse, scores, shared, gate_logits)


def sparse_moe_forward(module, x, linears=None, switch_glu=None):
    ordinary_forward = linears is None and switch_glu is None
    expert = module.shared_expert
    router = (module.gate, module.shared_expert_gate)
    shared_projections = (expert.gate_proj, expert.up_proj)
    packed = _project_coinputs(
        module, router + shared_projections, x, decode_only=linears is not None
    )
    if packed is not None:
        logits, gate, *values = packed
    else:
        if linears is None:
            logits = module.gate(x)
            gate = _decode_equivalent_quantized(module.shared_expert_gate, x)
        else:
            logits, gate = linears(router, x)
        values = (linears or _apply_linears)(shared_projections, x)
    indices, scores = moe_route(module.top_k, module.norm_topk_prob)(logits)
    shared = (linears or _apply_linears)((expert.down_proj,), swiglu(*values))[0]
    if ordinary_forward and not module.training:
        output = _sorted_prefill_experts(module.switch_mlp, x, indices, scores, shared, gate)
        if output is not None:
            return output
    if switch_glu is None:
        routed = module.switch_mlp(x, indices)
    else:
        routed = switch_glu(module.switch_mlp, x, indices)
    if x.ndim == 3 and x.shape[1] <= VERIFY_TOKENS and not module.training:
        return _decode_moe_epilogue(routed, scores, shared, gate)
    return moe_epilogue(routed, scores, shared, gate)
