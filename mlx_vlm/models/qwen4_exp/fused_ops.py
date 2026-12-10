"""Qwen4 inference fusions with the checkpoint's original dtype boundaries."""

import os
from functools import lru_cache, partial
from io import StringIO

import mlx.core as mx
import mlx.nn as nn

from ..activations import swiglu
from ..exact_speculative_verify import exact_speculative_verify_weight
from ..linear import DECODE_BLOCK_SIZE
from ..quantized_verifier import singleton_quantized_linear
from ..qwen3_5.gated_delta import _compute_g_beta, gated_delta_update_prepared
from ..qwen3_5.language import _qwen3_5_advance_lengths_info
from ..switch_layers import QuantizedSwitchLinear, SwiGLU, SwitchGLU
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
    read_residual = {
        "inject": r"""
        #pragma clang fp contract(off)
        X product = X(branch[(group / GROUPS) * WIDTH + col] * mix[group]);
        X value = X(x[base + col] + product);
        """,
        "add": "X value = X(x[base + col] + branch[base + col]);",
    }.get(residual)
    if read_residual is not None:
        load_values = r"""
        #pragma unroll
        for (uint j = 0; j < READS; ++j) {
            uint col = tid * READS + j;
            values[j] = 0.0f;
            if (col < WIDTH) {
                READ_RESIDUAL
                hidden[base + col] = value;
                values[j] = float(value);
            }
        }
        """.replace("READ_RESIDUAL", read_residual)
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
        uint weight_base = CENTERED ? (group % GROUPS) * WIDTH : 0;

        float values[READS];
        float squares = 0.0f;
        LOAD_VALUES
        #pragma unroll
        for (uint j = 0; j < READS; ++j) {
            squares += values[j] * values[j];
        }
        squares = simd_sum(squares);

        // MLX's native gated RMSNorm uses four consecutive elements per lane.
        // Keep its second SIMD reduction, including for the one-SIMD case.
        threadgroup float sums[32];
        threadgroup float shared_inverse;
        float inverse;
        if constexpr (SIMDS == 1) {
            float total = simd_sum(lane == 0 ? squares : 0.0f);
            inverse = metal::precise::rsqrt(total / WIDTH + eps);
        } else {
            if (lane == 0) {
                sums[simd_group] = squares;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (simd_group == 0) {
                float total = simd_sum(lane < SIMDS ? sums[lane] : 0.0f);
                if (lane == 0) {
                    shared_inverse = metal::precise::rsqrt(total / WIDTH + eps);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            inverse = shared_inverse;
        }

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
        """.replace("LOAD_VALUES", load_values),
    )


def _metal_rms(x, weight, eps, width, *, gate=None, sigmoid=False, residual=None):
    centered = gate is None
    norm_dtype = x.dtype if centered else mx.result_type(x, weight)
    simds = min(8, (width + 127) // 128)
    threads = 32 * simds
    reads = (width + threads - 1) // threads if centered else 4
    kind, operands = residual if residual else (None, ())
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
        ],
        grid=(threads, x.size // width, 1),
        threadgroup=(threads, 1, 1),
        output_shapes=[x.shape] * (2 if kind else 1),
        output_dtypes=[x.dtype] * (2 if kind else 1),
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


def inject_and_norm(branch, hidden, weights, norm=None):
    """Return the cast residual and, when eligible, the next HC's RMSNorm."""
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
        )
    return inject(branch, hidden, weights), None


def add_and_norm(hidden, ple, norm):
    if (
        _metal_inference(hidden, norm.training)
        and hidden.shape == ple.shape
        and hidden.dtype == ple.dtype
    ):
        return _metal_rms(
            hidden, norm.weight, norm.eps, norm.group_size or hidden.shape[-1],
            residual=("add", (ple, hidden)),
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


def _same_weight_node(weight, snapshot):
    # A no-op reshape holds the prior graph node even after weight[...] rebinding.
    # The graph exporter names aliases once, using the last name, without evaluating.
    graph = StringIO()
    mx.export_to_dot(graph, source_weight=weight, saved_weight=snapshot)
    nodes = graph.getvalue()
    return '"saved_weight"' in nodes and '"source_weight"' not in nodes


def _packed_weight(module, weights, *, pad=0):
    # MLX Module tracks tuples of arrays assigned through __setattr__.
    # Keep the cache outside the parameter tree and retain the source handles
    # to detect load_weights/update swapping an array.
    cached = getattr(module, "_packed_input_weight", None)
    if cached is not None and cached[0] == pad and len(weights) == len(cached[1]):
        _, sources, snapshots, packed = cached
        if all(
            current is source and _same_weight_node(current, snapshot)
            for current, source, snapshot in zip(weights, sources, snapshots)
        ):
            return packed
    snapshots = tuple(mx.reshape(w, w.shape) for w in weights)
    parts = snapshots
    if pad:
        parts += (mx.zeros((pad, weights[0].shape[1]), dtype=weights[0].dtype),)
    packed = mx.concatenate(parts, axis=0)
    object.__setattr__(module, "_packed_input_weight", (pad, weights, snapshots, packed))
    return packed


_HC_UP_HEADER = _METAL_MATH + r"""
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


_HC_UP_SIMD = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint row = threadgroup_position_in_grid.y * ROWS;
    const uint d = threadgroup_position_in_grid.x * 4 + simdgroup_index_in_threadgroup;
    const uint tokens = uint(down_shape[0]) * uint(down_shape[1]);
    threadgroup T activation[ROWS * K];
    for (uint i = tid; i < ROWS * K; i += 128) {
        const uint r = row + i / K;
        activation[i] = r < tokens ? qwen4_hc_activate(down[size_t(r) * I + i % K]) : T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Match the singleton GEMV's four consecutive K values per lane and
    // its shuffle order. Each weight vector is reused for the active rows.
    float acc[ROWS][4] = {};
    #pragma unroll
    for (uint k = lane * 4; k < K; k += 128) {
        float4 a[ROWS];
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            a[r] = float4(vec<T, 4>(*reinterpret_cast<threadgroup packed_vec<T, 4>*>(
                activation + r * K + k)));
        }
        #pragma unroll
        for (uint h = 0; h < 4; ++h) {
            auto ptr = up + size_t(h * D + d) * K + k;
            float4 w = float4(vec<T, 4>(*reinterpret_cast<const device packed_vec<T, 4>*>(ptr)));
            #pragma unroll
            for (uint r = 0; r < ROWS; ++r) {
                #pragma unroll
                for (uint n = 0; n < 4; ++n) acc[r][h] += w[n] * a[r][n];
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) {
        T mixed = T(0);
        #pragma unroll
        for (uint h = 0; h < 4; ++h) {
            float dot = acc[r][h];
            #pragma unroll
            for (ushort step = 16; step >= 1; step >>= 1) {
                dot += simd_shuffle_down(dot, step);
            }
            if (lane == 0 && row + r < tokens) {
                size_t index = (size_t(row + r) * 4 + h) * D + d;
                T product = qwen4_hc_product(dot, normed[index]);
                mixed = T(product + mixed);
            }
        }
        if (lane == 0 && row + r < tokens) {
            out[size_t(row + r) * D + d] = T(mixed * T(0.25f));
        }
    }
"""


@lru_cache(maxsize=2)
def _hc_up_kernel(inject_gate):
    source = _HC_UP_SIMD
    if inject_gate:
        source += r"""
        if (d == 0 && tid < ROWS * 4 && row + tid / 4 < tokens) {
            size_t r = row + tid / 4;
            uint h = tid % 4;
            weights[r * 4 + h] = qwen4_hc_gate(down[r * I + K + h]);
        }
        """
    return mx.fast.metal_kernel(
        name=f"qwen4_hc_up_simd_{int(inject_gate)}",
        input_names=["down", "up", "normed"],
        output_names=["out", *(["weights"] if inject_gate else [])],
        header=_HC_UP_HEADER,
        source=source,
    )


def _fused_hc_projections(module, normed, *, verify):
    if (
        module.hc_count != 4
        or module.hidden_size != 2048
        or normed.ndim != 3
        or normed.shape[-1] != 8192
        or normed.dtype not in (mx.bfloat16, mx.float16)
        or not _metal_inference(normed, module.training)
    ):
        return None
    # The verifier's dense projection must use the decode reduction, even
    # when its caller supplies a longer block.
    prefill = normed.shape[1] > 32 and not verify
    inject_gate = "block_inject_weight" in module
    down_linears = (module.input_mix_weight_down,)
    if inject_gate:
        down_linears += (module.block_inject_weight,)
    weights = _dense_weights(down_linears, normed)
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
        or up.weight.dtype != normed.dtype
    ):
        return None
    # Align the prefill GEMM's output to 32 columns. The SIMD path uses the same
    # eight-way split-K reduction for rank, gates, and the packed width.
    down_weight = _packed_weight(module, weights, pad=28) if inject_gate else weights[0]
    if prefill:
        return _hc_prefill_up(
            normed @ down_weight.T, up.weight, normed, inject_gate=inject_gate
        )
    if inject_gate:
        down_weight = down_weight[:rank + 4]
    down = exact_speculative_verify_weight(down_weight, normed)
    if down is None:
        return None
    tokens = normed.shape[0] * normed.shape[1]
    rows = min(tokens, 4)
    row_tiles = (tokens + rows - 1) // rows
    column_tiles = module.hidden_size // 4
    output_shapes = [(*normed.shape[:-1], module.hidden_size)]
    if inject_gate:
        output_shapes.append((*normed.shape[:-1], 4))
    return _hc_up_kernel(inject_gate)(
        inputs=[down, up.weight, normed],
        template=[
            ("T", normed.dtype), ("D", module.hidden_size), ("K", rank),
            ("I", down.shape[-1]), ("ROWS", rows),
        ],
        grid=(128 * column_tiles, row_tiles, 1),
        threadgroup=(128, 1, 1),
        output_shapes=output_shapes,
        output_dtypes=[normed.dtype] * len(output_shapes),
    )


def hyper_connection(module, hyper_input, linears=None, *, normed=None, verify=False):
    if normed is None:
        normed = module.hc_norm(hyper_input)
    # Only the ordinary path and Qwen4's built-in verifier can select the
    # custom projection. Other projection callbacks retain their own behavior.
    if linears is None or verify:
        fused = _fused_hc_projections(module, normed, verify=verify)
        if fused is not None:
            return fused[0] if len(fused) == 1 else (fused[0], hyper_input, fused[1])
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


def _packed_gdn_inputs(layer, linears, inputs):
    if (
        os.environ.get("QWEN4_PACK_GDN_WEIGHTS") != "1"
        or inputs.shape[1] <= 16
        or not _metal_inference(inputs, layer.training)
    ):
        return None
    weights = _dense_weights(linears, inputs)
    if weights is None or any(w.shape[0] % 32 for w in weights):
        return None
    packed = inputs @ _packed_weight(layer, weights).T
    qkv, z, a, _ = (w.shape[0] for w in weights)
    return mx.split(packed, (qkv, qkv + z, qkv + z + a), axis=-1)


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
    projections = (layer.in_proj_qkv, layer.in_proj_z, layer.in_proj_a, layer.in_proj_b)
    if linears is None:
        packed = _packed_gdn_inputs(layer, projections, inputs)
        if packed is None:
            qkv = layer.in_proj_qkv(inputs)
            z = layer.in_proj_z(inputs)
            b, a = layer._project_gates(inputs)
        else:
            qkv, z, a, b = packed
        linears = _apply_linears
    else:
        qkv, z, a, b = linears(projections, inputs)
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


@partial(mx.compile, shapeless=True)
def _add_shared_expert(weighted, shared, gate):
    return weighted + mx.sigmoid(gate) * shared


@lru_cache(maxsize=1)
def _moe_unsort_weighted_sum_kernel():
    return mx.fast.metal_kernel(
        name="qwen4_moe_unsort_weighted_sum",
        input_names=["sorted_rows", "inv_order", "scores"],
        output_names=["out"],
        header="#include <metal_stdlib>\nusing namespace metal;",
        source=r"""
        const size_t token = thread_position_in_grid.y;
        const uint col = thread_position_in_grid.x * 4;
        const size_t first = token * ROUTES;
        using Packed = packed_vec<T, 4>;
        float4 acc(0.0f);
        #pragma unroll
        for (uint k = 0; k < ROUTES; ++k) {
            const size_t row = inv_order[first + k];
            const auto src = reinterpret_cast<const device Packed*>(sorted_rows + row * WIDTH + col);
            acc = fma(float4(vec<T, 4>(*src)), float4(float(scores[first + k])), acc);
        }
        using Out = packed_vec<OutT, 4>;
        *reinterpret_cast<device Out*>(out + token * WIDTH + col) = Out(vec<OutT, 4>(acc));
        """,
    )


def fused_moe_unsort_weighted_sum(y_sorted, inv_order, routing_weights):
    """Reduce sorted expert rows using a valid inverse route permutation."""
    if (
        y_sorted.ndim != 2
        or routing_weights.ndim < 2
        or y_sorted.shape[0] != routing_weights.size
        or inv_order.size != routing_weights.size
    ):
        raise ValueError("Expected one sorted row and inverse index per routing weight")
    width = y_sorted.shape[-1]
    routes = routing_weights.shape[-1]
    dtype = mx.result_type(y_sorted, routing_weights)
    output_shape = (*routing_weights.shape[:-1], width)
    if (
        routes == 8
        and width % 4 == 0
        and inv_order.dtype in (mx.int32, mx.uint32)
        and dtype in (mx.bfloat16, mx.float16, mx.float32)
        and _metal_inference(y_sorted, False)
    ):
        return _moe_unsort_weighted_sum_kernel()(
            inputs=[y_sorted, inv_order, routing_weights],
            template=[("T", y_sorted.dtype), ("OutT", dtype), ("ROUTES", routes), ("WIDTH", width)],
            grid=(width // 4, routing_weights.size // routes, 1),
            threadgroup=(min(width // 4, 128), 1, 1),
            output_shapes=[output_shape],
            output_dtypes=[dtype],
        )[0]
    routed = y_sorted[inv_order.reshape(routing_weights.shape)].astype(mx.float32)
    return (routed * routing_weights.astype(mx.float32)[..., None]).sum(axis=-2).astype(dtype)


def _sorted_prefill_experts(switch, x, indices, scores):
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
    inverse = mx.argsort(order)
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
    return fused_moe_unsort_weighted_sum(sorted_rows, inverse, scores)


def sparse_moe_forward(module, x, linears=None, switch_glu=None):
    ordinary_forward = linears is None and switch_glu is None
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
    if ordinary_forward and not module.training:
        weighted = _sorted_prefill_experts(module.switch_mlp, x, indices, scores)
        if weighted is not None:
            return _add_shared_expert(weighted, shared, gate)
    if switch_glu is None:
        routed = module.switch_mlp(x, indices)
    else:
        routed = switch_glu(module.switch_mlp, x, indices)
    return moe_epilogue(routed, scores, shared, gate)
