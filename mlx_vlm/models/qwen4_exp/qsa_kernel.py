"""Strided, GQA-head-shared Metal kernels for Qwen Sparse Attention."""

from enum import Enum
from functools import lru_cache, partial

import mlx.core as mx

from ..base import scaled_dot_product_attention

_INDEX_SCORE_BUDGET_BYTES = 128 << 20
_NVFP4_PREFILL_SCRATCH_BYTES = 64 << 20
_NVFP4_PREFILL_MIN_QUERIES = 16
_NVFP4_PREFILL_WIDE_MAX_BLOCKS = 8064  # 32-bit membership plus histogram in 32 KiB.
_NVFP4_PREFILL_DIRECT_MAX_BLOCKS = 16384
_NVFP4_PREFILL_FULL_UNPACK_ROWS = 131072  # Real B * HKV * KV rows, plus one pad per sequence.


class QSAExecutionPlan(str, Enum):
    """Concrete attention implementation selected for one QSA invocation."""

    INDEXED_SPARSE_PREFILL = "indexed_sparse_prefill"
    DENSE_DECODE = "dense_decode"
    DENSE_MASKED = "dense_masked"
    DENSE_SHORT_CONTEXT = "dense_short_context"
    DENSE_UNSUPPORTED = "dense_unsupported"


_ATTENTION_HEADER = r"""
#include <metal_simdgroup_matrix>
using namespace metal;

inline long qsa_row(const constant int64_t* strides, int b, int h, int t) {
    return b * strides[0] + h * strides[1] + t * strides[2];
}

inline float qsa_e4m3(uchar code) {
    uint magnitude = uint(code) & 127u;
    uint exponent = magnitude >> 3;
    uint mantissa = magnitude & 7u;
    float value = exponent == 0 ? float(mantissa) * 0x1p-9f
                                : as_type<float>(((exponent + 120u) << 23) | (mantissa << 20));
    if (magnitude == 127u) return as_type<float>(0x7fc00000u);
    return code & 128u ? -value : value;
}

inline float qsa_e2m1(uint code) {
    // Eight magnitudes, encoded as twice their value, fit in one 32-bit LUT.
    float mag = 0.5f * float((0xc8643210u >> ((code & 7u) * 4u)) & 15u);
    return code & 8u ? -mag : mag;
}

template <typename P>
inline int qsa_key_position(
    int token, int complete, int selected, int block_size, int left, P blocks
) {
    if (token >= selected)
        return left + complete * block_size + (token - selected);
    if (complete * block_size == selected)
        return left + token;
    int block = blocks[token / block_size];
    return block < 0 || block >= complete ? -1
                                         : left + block * block_size + token % block_size;
}
"""

_ATTENTION_ROW = r"""
    const size_t row = threadgroup_position_in_grid.y;
    const int q_len = queries_shape[2];
    const int q = row % q_len;
    const int hkv = (row / q_len) % KV_HEADS;
    const int b = row / (size_t(q_len) * KV_HEADS);
    const int hq = hkv * GROUP;
    const int left = int(left_padding[b]);
    const int end = min(int(query_ends[size_t(b) * q_len + q]), keys_shape[2]);
    const int visible = max(0, end - left);
    const int complete = visible / BLOCK;
    const int selected = min(complete, TOPK) * BLOCK;
    const int tokens = selected + visible % BLOCK;
    auto blocks = block_indices + (size_t(b) * q_len + q) * TOPK;
    const float factor = scale[0];
"""

_FP4_ATTENTION_HEADER = _ATTENTION_HEADER + r"""
inline half qsa_e4m3_half(uchar code) {
    const ushort magnitude = ushort(code & 127u);
    const ushort normal = ushort((magnitude << 7) + 0x2000u);
    const ushort subnormal = as_type<ushort>(half(magnitude & 7u) * 0x1p-9h);
    const ushort finite = select(normal, subnormal, magnitude < 8);
    const ushort bits = select(finite, ushort(0x7e00u), magnitude == 127);
    return as_type<half>(ushort(bits | ((ushort(code) & 128u) << 8)));
}

inline half4 qsa_fp4_unpack4(uint four_codes, half scale) {
    // Spread four nibbles into four bytes, then synthesize each half's high
    // byte as a single word. E2M1 has zero in every half's low byte.
    four_codes &= 0xffffu;
    uint bytes = (four_codes | (four_codes << 8)) & 0x00ff00ffu;
    bytes = (bytes | (bytes << 4)) & 0x0f0f0f0fu;
    const uint sign_and_exp = (bytes & 0x0c0c0c0cu) << 4;
    const uint mantissa = (bytes & 0x02020202u) |
                          (bytes & ((bytes >> 1) | (bytes >> 2)) & 0x01010101u);
    const uint small_nonzero = (bytes | (bytes >> 1)) & ~(bytes >> 2) & 0x01010101u;
    const uint high_bytes = sign_and_exp | (mantissa << 1) | (small_nonzero * 0x38u);
    const ushort4 half_bits = ushort4(as_type<uchar4>(high_bytes)) << 8;
    // Every finite E2M1 x E4M3 product is exactly representable in FP16.
    return as_type<half4>(half_bits) * half4(scale);
}

"""

_FP8_ENCODE_HEADER = _FP4_ATTENTION_HEADER + r"""
inline uchar qsa_encode_e4m3(float value) {
    // Round to nearest even using the same conversion as MLX's fp8_e4m3.
    uint bits = as_type<uint>(value);
    const uint sign = (bits >> 24) & 128u;
    bits &= 0x7fffffffu;
    if (bits >= (543u << 21))
        return uchar(sign | (bits > 0x7f800000u ? 0x7fu : 0x7eu));
    if (bits < (121u << 23)) {
        constexpr uint shift = 141u << 23;
        return uchar(sign | (as_type<uint>(as_type<float>(bits) + as_type<float>(shift)) - shift));
    }
    const uint tie = (bits >> 20) & 1u;
    return uchar(sign | ((bits + (uint(7 - 127) << 23) + 0x7ffffu + tie) >> 20));
}
"""

_INDEX_POOL_FP8_HEADER = _FP8_ENCODE_HEADER
_INDEX_POOL_FP8_SOURCE = r"""
    const uint lane = thread_index_in_simdgroup;
    const uint block = threadgroup_position_in_grid.y;
    const uint batch = threadgroup_position_in_grid.z;
    const int start = left_padding[batch * left_padding_strides[0]]
        + 4 * (firsts[batch] + int(block));
    const int last = keys_shape[1] - 1;

    float4 pooled(0.0f);
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i) {
        const long base = batch * keys_strides[0] + min(start + i, last) * keys_strides[1];
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 4; ++j)
            pooled[j] += float(keys[base + (lane * 4 + j) * keys_strides[2]]);
    }

    // Match the existing pooled-key cast and the centered RMS reduction.
    float squares = 0.0f;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        pooled[j] = float(T(pooled[j] * 0.25f));
        squares += pooled[j] * pooled[j];
    }
    squares = simd_sum(squares);
    const float sum = simd_sum(lane == 0 ? squares : 0.0f);
    const float inv = precise::rsqrt(sum / 128.0f + eps);
    threadgroup T normed[128];
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uint d = lane * 4u + j;
        normed[d] = T((pooled[j] * inv) * (1.0f + float(weight[d * weight_strides[0]])));
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const size_t dst = (size_t(batch) * threadgroups_per_grid.y + block) * 128;
    const long pos_base = batch * positions_strides[1] + min(start, last) * positions_strides[2];
    constexpr int half_dim = ROTARY_DIM / 2;
    #pragma clang loop unroll(full)
    for (uint j = 0; j < 4; ++j) {
        const uint d = lane * 4u + j;
        T value = normed[d];
        if (d < ROTARY_DIM) {
            const uint frequency = d % half_dim;
            const int axis = MROPE ? selector[frequency * selector_strides[0]] : 0;
            const float angle = float(positions[pos_base + axis * positions_strides[0]])
                * inv_freq[frequency * inv_freq_strides[0]];
            const float c = metal::cos(angle), s = metal::sin(angle);
            const float a = float(value);
            if (d < half_dim)
                value = T(a * c - float(normed[d + half_dim]) * s);
            else
                value = T(a * c + float(normed[d - half_dim]) * s);
        }
        out[dst + d] = qsa_encode_e4m3(float(value));
    }
"""

_DECODE_HEADER = _FP4_ATTENTION_HEADER + r"""
struct qsa_octet {
    float4 lo, hi;
};

template <typename T, int CHUNK, typename P>
inline qsa_octet qsa_decode_vector(P ptr, long stride, bool aligned) {
    if constexpr (CHUNK == 8) {
        if (aligned) {
            const auto vector = *reinterpret_cast<const device vec<T, 8>*>(ptr);
            return {float4(vector[0], vector[1], vector[2], vector[3]),
                    float4(vector[4], vector[5], vector[6], vector[7])};
        }
    }
    return {float4(float(ptr[0]), CHUNK > 1 ? float(ptr[stride]) : 0.0f,
                   CHUNK > 2 ? float(ptr[2 * stride]) : 0.0f,
                   CHUNK > 3 ? float(ptr[3 * stride]) : 0.0f),
            float4(CHUNK > 4 ? float(ptr[4 * stride]) : 0.0f,
                   CHUNK > 5 ? float(ptr[5 * stride]) : 0.0f,
                   CHUNK > 6 ? float(ptr[6 * stride]) : 0.0f,
                   CHUNK > 7 ? float(ptr[7 * stride]) : 0.0f)};
}

template <typename T, int CHUNK, bool PACKED, typename P, typename S>
inline float qsa_decode_score(
    P keys, S scales, long token_stride, long feature_stride, long scale_stride,
    long scale_group_stride, int lane, int pos, bool aligned, qsa_octet q, float factor
) {
    float product;
    if constexpr (PACKED) {
        const uint code = keys[pos * token_stride + lane * feature_stride];
        const half scale = qsa_e4m3_half(
            scales[pos * scale_stride + (lane >> 1) * scale_group_stride]);
        product = dot(q.lo, float4(qsa_fp4_unpack4(code, scale))) +
                  dot(q.hi, float4(qsa_fp4_unpack4(code >> 16, scale)));
    } else {
        const auto key = qsa_decode_vector<T, CHUNK>(
            keys + pos * token_stride + lane * CHUNK * feature_stride, feature_stride, aligned);
        product = dot(q.lo, key.lo) + dot(q.hi, key.hi);
    }
    return simd_sum(product) * factor;
}

template <typename T, int CHUNK, bool PACKED, typename P, typename S>
inline void qsa_decode_value(
    thread qsa_octet& acc, P values, S scales, long token_stride, long feature_stride,
    long scale_stride, long scale_group_stride, int lane, int pos, bool aligned, float weight
) {
    if constexpr (PACKED) {
        const uint code = values[pos * token_stride + lane * feature_stride];
        const half scale = qsa_e4m3_half(
            scales[pos * scale_stride + (lane >> 1) * scale_group_stride]);
        acc.lo = fma(float4(weight), float4(qsa_fp4_unpack4(code, scale)), acc.lo);
        acc.hi = fma(float4(weight), float4(qsa_fp4_unpack4(code >> 16, scale)), acc.hi);
    } else {
        const auto value = qsa_decode_vector<T, CHUNK>(
            values + pos * token_stride + lane * CHUNK * feature_stride, feature_stride, aligned);
        acc.lo = fma(float4(weight), value.lo, acc.lo);
        acc.hi = fma(float4(weight), value.hi, acc.hi);
    }
}
"""

_DECODE_SOURCE = _ATTENTION_ROW + r"""
    const int split = int(threadgroup_position_in_grid.x);
    const int head = int(simdgroup_index_in_threadgroup);
    if (head >= GROUP) return;
    const int lane = int(thread_index_in_simdgroup);
    constexpr int chunk = D / 32;
    const int d = lane * chunk;
    const auto q_ptr = queries + qsa_row(queries_strides, b, hq + head, q)
                       + d * queries_strides[3];
    const auto k_ptr = keys + qsa_row(keys_strides, b, hkv, 0);
    const auto v_ptr = values + qsa_row(values_strides, b, hkv, 0);
    const auto ks_ptr = k_scales + qsa_row(k_scales_strides, b, hkv, 0);
    const auto vs_ptr = v_scales + qsa_row(v_scales_strides, b, hkv, 0);
    const bool q_vector = chunk == 8 && queries_strides[3] == 1 &&
        (reinterpret_cast<ulong>(q_ptr) & 15ul) == 0;
    const bool k_vector = chunk == 8 && !PACKED && keys_strides[3] == 1 &&
        (keys_strides[2] & 7l) == 0 && (reinterpret_cast<ulong>(k_ptr) & 15ul) == 0;
    const bool v_vector = chunk == 8 && !PACKED && values_strides[3] == 1 &&
        (values_strides[2] & 7l) == 0 && (reinterpret_cast<ulong>(v_ptr) & 15ul) == 0;

    qsa_octet acc = {float4(0), float4(0)};

    // Eight SIMD groups own eight heads. They traverse the same block range
    // independently, with coincident KV addresses served by the GPU caches.
    // Partition only by the row's visible token count, independent of q_len.
    float maximum = -INFINITY;
    float sum = 0.0f;
    const int block_count = (tokens + BLOCK - 1) / BLOCK;
    const uint budget = uint(clamp(block_count / BLOCKS_PER_SPLIT, 1, SPLITS));
    const int row_splits = 1 << (31 - clz(budget));
    const int first_block = int(size_t(split) * block_count / row_splits);
    const int stop_block = split < row_splits
        ? int(size_t(split + 1) * block_count / row_splits) : first_block;
    const auto qv = first_block < stop_block
        ? qsa_decode_vector<T, chunk>(q_ptr, queries_strides[3], q_vector) : acc;

    #define QSA_SCORE(i) qsa_decode_score<T, chunk, PACKED>(         k_ptr, ks_ptr, keys_strides[2], keys_strides[3], k_scales_strides[2],         k_scales_strides[3], lane, pos + (i), k_vector, qv, factor)
    #define QSA_VALUE(i, p) qsa_decode_value<T, chunk, PACKED>(         acc, v_ptr, vs_ptr, values_strides[2], values_strides[3], v_scales_strides[2],         v_scales_strides[3], lane, pos + (i), v_vector, p)

    for (int block = first_block; block < stop_block; ++block) {
        const int start = block * BLOCK;
        const int first = qsa_key_position(start, complete, selected, BLOCK, left, blocks);
        if (first < left || first >= end) continue;
        const int length = min(min(BLOCK, tokens - start), end - first);
        for (int offset = 0; offset < length; offset += 4) {
            const int pos = first + offset;
            const int n = min(4, length - offset);
            // Rescale the FP32 state once per four tokens. Keeping the tile
            // in a float4 also avoids addressable private arrays in AIR.
            const float4 logits = float4(QSA_SCORE(0),
                n > 1 ? QSA_SCORE(1) : -INFINITY,
                n > 2 ? QSA_SCORE(2) : -INFINITY,
                n > 3 ? QSA_SCORE(3) : -INFINITY);
            const float hi = max(maximum, max(max(logits.x, logits.y), max(logits.z, logits.w)));
            const float decay = hi == -INFINITY ? 1.0f : fast::exp(maximum - hi);
            const float4 p = hi == -INFINITY ? float4(0) : fast::exp(logits - float4(hi));
            maximum = hi;
            sum = fma(sum, decay, (p.x + p.y) + (p.z + p.w));
            acc.lo *= decay;
            acc.hi *= decay;
            QSA_VALUE(0, p.x);
            if (n > 1) QSA_VALUE(1, p.y);
            if (n > 2) QSA_VALUE(2, p.z);
            if (n > 3) QSA_VALUE(3, p.w);
        }
    }
    #undef QSA_SCORE
    #undef QSA_VALUE
"""

_DECODE_PARTIAL_OUTPUT = r"""
    const size_t slot = (row * GROUP + head) * SPLITS + split;
    if constexpr (chunk == 8) {
        *reinterpret_cast<device float4*>(partial + slot * D + d) = acc.lo;
        *reinterpret_cast<device float4*>(partial + slot * D + d + 4) = acc.hi;
    } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < chunk; ++j)
            partial[slot * D + d + j] = j < 4 ? acc.lo[j] : acc.hi[j - 4];
    }
    if (lane == 0) {
        stats[slot * 2] = maximum;
        stats[slot * 2 + 1] = sum;
    }
"""

_DECODE_DIRECT_OUTPUT = r"""
    const size_t index = ((size_t(b) * KV_HEADS * GROUP + hq + head) * q_len + q) * D + d;
    #pragma clang loop unroll(full)
    for (int j = 0; j < chunk; ++j) {
        const float value = j < 4 ? acc.lo[j] : acc.hi[j - 4];
        out[index + j] = T(sum > 0.0f ? value / sum : 0.0f);
    }
"""

_COMBINE_SOURCE = r"""
    const size_t row_head = threadgroup_position_in_grid.y;
    const int d = int(thread_position_in_grid.x);
    const int lane = int(thread_index_in_simdgroup);
    const size_t row = row_head / GROUP;
    const int q_len = queries_shape[2];
    const int q = row % q_len;
    const int h = (row / q_len) % KV_HEADS * GROUP + row_head % GROUP;
    const int b = row / (size_t(KV_HEADS) * q_len);
    const size_t split_base = row_head * SPLITS;
    const size_t index = ((size_t(b) * KV_HEADS * GROUP + h) * q_len + q) * D + d;
    const float local_m = lane < SPLITS ? stats[(split_base + lane) * 2] : -INFINITY;
    const float local_l = lane < SPLITS ? stats[(split_base + lane) * 2 + 1] : 0.0f;
    const float hi = simd_max(local_m);
    const float w = hi == -INFINITY ? 0.0f : fast::exp(local_m - hi);
    const float l = simd_sum(w * local_l);
    float lo = 0.0f, high = 0.0f;
    #pragma clang loop unroll(full)
    for (int split = 0; split < SPLITS; split += 2) {
        lo = fma(simd_shuffle(w, ushort(split)),
                 partial[(split_base + split) * D + d], lo);
        high = fma(simd_shuffle(w, ushort(split + 1)),
                   partial[(split_base + split + 1) * D + d], high);
    }
    out[index] = T(l > 0.0f ? (lo + high) / l : 0.0f);
"""


_PREFILL_HEADER = _ATTENTION_HEADER + r"""
template <typename T, int D, int TILE, int THREADS, bool PACKED, int PITCH, typename K, typename S>
inline void qsa_stage_tile(
    threadgroup T* tile, const threadgroup int* positions, int tid, int b, int h,
    K keys, const constant int64_t* strides,
    S scales, const constant int64_t* scale_strides
) {
    if constexpr (PACKED) {
        // D=256 gives one contiguous FP4 code word per SIMD lane and one
        // E4M3 scale per lane pair. Lanes share each loaded scale in registers.
        for (int i = tid; i < TILE * (D / 8); i += THREADS) {
            int pos = positions[i / (D / 8)];
            int w = i % (D / 8);
            uint code = 0;
            float scale = 0.0f;
            if (pos >= 0) {
                code = keys[qsa_row(strides, b, h, pos) + w * strides[3]];
                if ((w & 1) == 0)
                    scale = qsa_e4m3(scales[qsa_row(scale_strides, b, h, pos)
                                           + (w / 2) * scale_strides[3]]);
            }
            scale = simd_shuffle(scale, ushort(w & ~1));
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j)
                tile[(i / (D / 8)) * PITCH + w * 8 + j] = T(qsa_e2m1(code >> (4 * j)) * scale);
        }
    } else {
        using V8 = metal::vec<T, 8>;
        for (int i = tid; i < TILE * (D / 8); i += THREADS) {
            int r = i / (D / 8), d = (i % (D / 8)) * 8;
            int pos = positions[r];
            long base = qsa_row(strides, b, h, max(pos, 0));
            const device T* kv = keys + base + d;
            if (pos >= 0 && strides[3] == 1 && (reinterpret_cast<ulong>(kv) & 15ul) == 0) {
                *reinterpret_cast<threadgroup V8*>(tile + r * PITCH + d) =
                    *reinterpret_cast<const device V8*>(kv);
            } else {
                #pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j)
                    tile[r * PITCH + d + j] = pos < 0 ? T(0)
                        : T(keys[base + (d + j) * strides[3]]);
            }
        }
    }
}
"""

_PREFILL_SOURCE = _ATTENTION_ROW + r"""
    constexpr int TILE = 16, THREADS = 64, PITCH = D + 8;
    typedef simdgroup_matrix<T, 8, 8> input_tile;
    typedef simdgroup_matrix<float, 8, 8> accum_tile;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tid = sg * 32 + int(thread_index_in_simdgroup);
    threadgroup T qt[8 * D], prob[8 * TILE], residual[8 * TILE];
    // K, V, and the final FP32 output tile have disjoint lifetimes. Reuse
    // 8 KiB of shared storage so multiple groups can reside on one core.
    threadgroup union {
        metal::vec<T, 8> alignment;
        T kv[TILE * PITCH];
        float ct[8 * D];
    } scratch;
    threadgroup float scores[8 * TILE], m[8], z[8], decay[8];
    threadgroup int positions[TILE];
    constexpr int columns_per_group = D / (THREADS / 32) / 8;
    accum_tile accum[columns_per_group];
    #pragma clang loop unroll(full)
    for (int col = 0; col < columns_per_group; ++col)
        accum[col] = make_filled_simdgroup_matrix<float, 8>(0.0f);

    for (int i = tid; i < 8 * D; i += THREADS) {
        int head = i / D;
        qt[i] = T(queries[qsa_row(queries_strides, b, hq + head, q)
                          + (i % D) * queries_strides[3]]);
    }
    if (tid < 8) {
        m[tid] = -INFINITY;
        z[tid] = 0.0f;
    }

    for (int start = 0; start < tokens; start += TILE) {
        if (tid < TILE) {
            int token = start + tid;
            int p = token < tokens
                ? qsa_key_position(token, complete, selected, BLOCK, left, blocks) : -1;
            positions[tid] = p >= left && p < end ? p : -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qsa_stage_tile<T, D, TILE, THREADS, PACKED, PITCH>(
            scratch.kv, positions, tid, b, hkv, keys, keys_strides, k_scales, k_scales_strides);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        accum_tile qk = make_filled_simdgroup_matrix<float, 8>(0.0f);
        for (int d = 0; d < D; d += 8) {
            input_tile qfrag, kfrag;
            simdgroup_load(qfrag, qt + d, D);
            simdgroup_load(kfrag, scratch.kv + (sg * 8) * PITCH + d, PITCH, ulong2(0), true);
            simdgroup_multiply_accumulate(qk, qfrag, kfrag, qk);
        }
        simdgroup_store(qk, scores + sg * 8, TILE);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Four query heads per SIMD group, with eight lanes per query head.
        // SIMD shuffles reduce each independent row's max and denominator.
        int head = tid / 8;
        int sublane = tid % 8;
        float s0 = positions[sublane] < 0 ? -INFINITY : scores[head * TILE + sublane] * factor;
        float s1 = positions[sublane + 8] < 0 ? -INFINITY : scores[head * TILE + sublane + 8] * factor;
        float hi = max(s0, s1);
        hi = max(hi, simd_shuffle_xor(hi, 4));
        hi = max(hi, simd_shuffle_xor(hi, 2));
        hi = max(hi, simd_shuffle_xor(hi, 1));
        hi = max(hi, m[head]);
        float rescale = hi == -INFINITY ? 1.0f : fast::exp(m[head] - hi);
        float p0 = s0 == -INFINITY ? 0.0f : fast::exp(s0 - hi);
        float p1 = s1 == -INFINITY ? 0.0f : fast::exp(s1 - hi);
        prob[head * TILE + sublane] = T(p0);
        prob[head * TILE + sublane + 8] = T(p1);
        residual[head * TILE + sublane] = T(p0 - float(T(p0)));
        residual[head * TILE + sublane + 8] = T(p1 - float(T(p1)));
        float sum = p0 + p1;
        sum += simd_shuffle_xor(sum, 4);
        sum += simd_shuffle_xor(sum, 2);
        sum += simd_shuffle_xor(sum, 1);
        // All lanes must read the old max before its owning lane updates it.
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (sublane == 0) {
            decay[head] = rescale;
            z[head] = fma(z[head], rescale, sum);
            m[head] = hi;
        }
        qsa_stage_tile<T, D, TILE, THREADS, PACKED, PITCH>(
            scratch.kv, positions, tid, b, hkv, values, values_strides, v_scales, v_scales_strides);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Apple SIMD matrix ownership: two adjacent columns per lane.
        int lane = tid % 32;
        int acc_head = ((lane >> 4) * 4) + ((lane >> 1) & 3);
        float r = decay[acc_head];
        input_tile p0frag, p1frag, lo0frag, lo1frag;
        simdgroup_load(p0frag, prob, TILE);
        simdgroup_load(p1frag, prob + 8, TILE);
        simdgroup_load(lo0frag, residual, TILE);
        simdgroup_load(lo1frag, residual + 8, TILE);
        #pragma clang loop unroll(full)
        for (int c = 0; c < columns_per_group; ++c) {
            int column = (sg * columns_per_group + c) * 8;
            input_tile v0frag, v1frag;
            simdgroup_load(v0frag, scratch.kv + column, PITCH);
            simdgroup_load(v1frag, scratch.kv + 8 * PITCH + column, PITCH);
            accum[c].thread_elements()[0] *= r;
            accum[c].thread_elements()[1] *= r;
            simdgroup_multiply_accumulate(accum[c], p0frag, v0frag, accum[c]);
            simdgroup_multiply_accumulate(accum[c], p1frag, v1frag, accum[c]);
            simdgroup_multiply_accumulate(accum[c], lo0frag, v0frag, accum[c]);
            simdgroup_multiply_accumulate(accum[c], lo1frag, v1frag, accum[c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int c = 0; c < columns_per_group; ++c)
        simdgroup_store(accum[c], scratch.ct + (sg * columns_per_group + c) * 8, D);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < 8 * D; i += THREADS) {
        int head = i / D;
        out[((size_t(b) * KV_HEADS * 8 + hq + head) * q_len + q) * D + i % D] =
            T(z[head] > 0.0f ? scratch.ct[i] / z[head] : 0.0f);
    }
"""


_PAIR_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

template <typename P>
inline int qsa_pair_block(P blocks, int i, int complete, int topk) {
    if (complete <= topk || i == topk) return i == topk ? complete : i;
    return blocks[i];
}

template <typename P>
inline int qsa_pair_lower_bound(P blocks, int count, int complete, int topk,
                                int target, int hint) {
    if (hint < count && qsa_pair_block(blocks, hint, complete, topk) == target)
        return hint;
    int lo = 0, hi = count;
    while (lo < hi) {
        int middle = (lo + hi) / 2;
        int value = qsa_pair_block(blocks, middle, complete, topk);
        if (value < target) lo = middle + 1;
        else hi = middle;
    }
    return lo;
}
"""

_PAIR_SOURCE = r"""
    const int q_len = query_ends_shape[1];
    const int pairs = (q_len + 1) / 2;
    constexpr int WIDTH = 2 * (TOPK + 1);
    constexpr int CHUNKS = (WIDTH + 31) / 32;
    const size_t pair = threadgroup_position_in_grid.y;
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tid = int(thread_index_in_threadgroup);
    const int b = pair / pairs, q = (pair % pairs) * 2;
    const int left = left_padding[b];
    const int vis0 = max(0, query_ends[size_t(b) * q_len + q] - left);
    const int vis1 = q + 1 < q_len ? max(0, query_ends[size_t(b) * q_len + q + 1] - left) : 0;
    const int complete0 = vis0 / BLOCK, complete1 = vis1 / BLOCK;
    const int n0 = min(complete0, TOPK) + int(vis0 % BLOCK != 0);
    const int n1 = min(complete1, TOPK) + int(vis1 % BLOCK != 0);
    auto a = block_indices + (size_t(b) * q_len + q) * TOPK;
    auto c = a + (q + 1 < q_len ? TOPK : 0);
    auto dst = union_blocks + pair * WIDTH;

    // An unpruned pair has an implicit contiguous list. An empty row also
    // needs no merge, including the last row of an odd-sized chunk.
    if (n0 == 0 || n1 == 0 || (complete0 <= TOPK && complete1 <= TOPK)) {
        int count = max(n0, n1);
        for (int i = tid; i < count; i += 256) {
            int block = n0 == 0 ? qsa_pair_block(c, i, complete1, TOPK)
                      : n1 == 0 ? qsa_pair_block(a, i, complete0, TOPK) : i;
            dst[i] = int(uint(block) << 4) | int(i < n0) | (int(i < n1) << 1);
        }
        if (tid == 0) union_counts[pair] = count;
        return;
    }

    // The stable merge gives each input a unique rank. When a block occurs
    // twice, the first list owns both membership bits and the second leaves
    // a hole for the SIMD compaction pass.
    threadgroup int ranked[WIDTH], offsets[CHUNKS];
    threadgroup uint picks[CHUNKS];
    for (int i = tid; i < n0; i += 256) {
        int block = qsa_pair_block(a, i, complete0, TOPK);
        int pos = qsa_pair_lower_bound(c, n1, complete1, TOPK, block, i);
        bool both = pos < n1 && qsa_pair_block(c, pos, complete1, TOPK) == block;
        ranked[i + pos] = int(uint(block) << 4) | (both ? 3 : 1);
    }
    for (int i = tid; i < n1; i += 256) {
        int block = qsa_pair_block(c, i, complete1, TOPK);
        int pos = qsa_pair_lower_bound(a, n0, complete0, TOPK, block, i);
        bool both = pos < n0 && qsa_pair_block(a, pos, complete0, TOPK) == block;
        ranked[i + pos + int(both)] = both ? -1 : int(uint(block) << 4) | 2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int total = n0 + n1, chunks = (total + 31) / 32;
    for (int g = sg; g < chunks; g += 8) {
        int i = g * 32 + lane;
        uint picked = static_cast<simd_vote::vote_t>(simd_ballot(i < total && ranked[i] >= 0));
        if (lane == 0) picks[g] = picked;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
        int offset = 0;
        for (int base = 0; base < chunks; base += 32) {
            int g = base + lane;
            int count = g < chunks ? int(popcount(picks[g])) : 0;
            int prefix = simd_prefix_exclusive_sum(count);
            if (g < chunks) offsets[g] = offset + prefix;
            offset += simd_sum(count);
        }
        if (lane == 0) union_counts[pair] = offset;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lower = (1u << lane) - 1u;
    for (int g = sg; g < chunks; g += 8) {
        uint picked = picks[g];
        if ((picked >> lane) & 1u)
            dst[offsets[g] + int(popcount(picked & lower))] = ranked[g * 32 + lane];
    }
"""

_NAX_ATTENTION_HEADER = _FP4_ATTENTION_HEADER + r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <typename T>
inline vec<T, 4> qsa_nax_plain4(const device T* data, long base, int dim, long stride) {
    if (stride == 1) {
        using P4 = conditional_t<is_same_v<T, half>, metal::packed_half4, metal::packed_bfloat4>;
        return vec<T, 4>(*reinterpret_cast<const device P4*>(data + base + dim));
    }
    return vec<T, 4>(data[base + dim * stride], data[base + (dim + 1) * stride],
                     data[base + (dim + 2) * stride], data[base + (dim + 3) * stride]);
}
"""

_PREFILL_NAX_HEADER = _NAX_ATTENTION_HEADER + r"""
struct qsa_nax_column {
    int position, visible;
};

template <int BLOCK, bool COMPACT, typename I>
inline qsa_nax_column qsa_nax_position(
    I tags, int token, int tokens, int left, int key_length, int end0, int end1
) {
    if (token >= tokens) return {-1, 0};
    int tag = tags[token / BLOCK];
    if constexpr (COMPACT) {
        // The remap stores each query's visible token count in the block.
        const int offset = token % BLOCK;
        const int visible = int(offset < (tag & 7)) | (int(offset < ((tag >> 3) & 7)) << 1);
        return {visible ? (tag >> 6) * BLOCK + offset : -1, visible};
    }
    int pos = left + (tag >> 4) * BLOCK + token % BLOCK;
    if (pos < left || pos >= key_length) return {-1, 0};
    int visible = (tag & 3) & (int(pos < end0) | (int(pos < end1) << 1));
    return {visible ? pos : -1, visible};
}

// Each worker owns a 16-feature scale group. The packed path reads each
// E4M3 scale and both of its code words once per selected token.
template <typename T, bool PACKED, bool VALUE, typename P, typename S>
inline bool qsa_nax_stage16(
    P data, const constant int64_t* strides, S scales, const constant int64_t* scale_strides,
    int b, int hkv, qsa_nax_column column, int d, threadgroup T* dst
) {
    using V4 = vec<T, 4>;
    auto staged = reinterpret_cast<threadgroup V4*>(dst);
    const int pos = column.position;
    if (pos < 0) {
        // Unused slots in the compact arena are never initialized.
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) staged[j] = V4(0);
        return false;
    }
    const long base = qsa_row(strides, b, hkv, pos);
    bool exceptional = false;
    if constexpr (PACKED) {
        uchar code = scales[qsa_row(scale_strides, b, hkv, pos) + (d / 16) * scale_strides[3]];
        // An invalid E4M3 scale makes all 16 values NaN. Move these rare
        // exclusive-column contributions out of the shared PV operand.
        exceptional = VALUE && (column.visible == 1 || column.visible == 2) &&
                      (code & 127u) == 127u;
        const half scale = qsa_e4m3_half(exceptional ? uchar(0) : code);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; j += 8) {
            const uint word = data[base + ((d + j) / 8) * strides[3]];
            staged[j / 4] = V4(qsa_fp4_unpack4(word, scale));
            staged[j / 4 + 1] = V4(qsa_fp4_unpack4(word >> 16, scale));
        }
    } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 16; j += 4) {
            V4 values = V4(qsa_nax_plain4(data, base, d + j, strides[3]));
            if constexpr (VALUE) {
                const bool4 finite = isfinite(float4(values));
                const bool4 keep = finite | bool4(column.visible == 3);
                exceptional |= !all(keep);
                values = select(V4(0), values, keep);
            }
            staged[j / 4] = values;
        }
    }
    return exceptional;
}

template <bool PACKED, typename P, typename S>
inline float qsa_nax_exception(
    P data, const constant int64_t* strides, S scales, const constant int64_t* scale_strides,
    int b, int hkv, int pos, int d
) {
    if constexpr (PACKED) {
        const uchar code = scales[qsa_row(scale_strides, b, hkv, pos) + (d / 16) * scale_strides[3]];
        return (code & 127u) == 127u ? as_type<float>(0x7fc00000u) : 0.0f;
    } else {
        const float value = float(data[qsa_row(strides, b, hkv, pos) + d * strides[3]]);
        return isfinite(value) ? 0.0f : value;
    }
}

template <typename T, typename PV, int D, int KV_HEADS, int BLOCK, bool PACKED, bool COMPACT,
          typename QP, typename KP, typename VP, typename KS, typename VS, typename I, typename E>
__attribute__((always_inline)) inline void qsa_nax_prefill(
    QP queries, const constant int64_t* query_strides,
    KP keys, const constant int64_t* key_strides,
    VP values, const constant int64_t* value_strides,
    KS k_scales, const constant int64_t* k_scale_strides,
    VS v_scales, const constant int64_t* v_scale_strides,
    I tags, E ends, device T* out,
    threadgroup float* scores, threadgroup PV* prob, threadgroup float* decay,
    threadgroup float* sums, threadgroup int* positions, threadgroup int* members,
    threadgroup T* kv_tile, threadgroup atomic_uint* exceptional_groups,
    int b, int hkv, int q, int q_len, int left, int key_length, int tokens,
    float scale, int sg, int tid
) {
    constexpr int ROWS = 16, TILE = 32, QK_COLS = 16, K_STEP = 32, THREADS = 256;
    constexpr int PITCH = TILE + 8, KV_PITCH = D + 8, LANES_PER_ROW = THREADS / ROWS;
    constexpr int PANELS = TILE / QK_COLS, DEPTH_SLICES = 8 / PANELS;
    constexpr int QK_RESULT = (ROWS * QK_COLS) / 32;
    constexpr int QK_OPERAND = (ROWS * K_STEP) / 32;
    constexpr int PV_RESULT = (ROWS * 32) / 32;
    constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_desc = matmul2d_descriptor(ROWS, QK_COLS, K_STEP, false, true, true, mode);
    constexpr auto pv_desc = matmul2d_descriptor(ROWS, 32, K_STEP, false, false, true, mode);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    const int n = (sg % PANELS) * QK_COLS;
    const int depth = (sg / PANELS) * (D / DEPTH_SLICES);
    const int depth_end = depth + D / DEPTH_SLICES;
    const int output_col = sg * 32;
    const int h0 = hkv * 8;
    const int head = tid / LANES_PER_ROW;
    const int sublane = tid % LANES_PER_ROW;
    const auto batch_ends = ends + size_t(b) * q_len;
    const int end0 = batch_ends[q];
    const int end1 = q + 1 < q_len ? batch_ends[q + 1] : left;
    const int row_bit = 1 << (head / 8);

    auto a = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto k = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
    auto s = qk_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(k)>, float>();
    auto p = pv_op.template get_left_input_cooperative_tensor<PV, PV, float>();
    auto v = pv_op.template get_right_input_cooperative_tensor<PV, PV, float>();
    auto output = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p)>, metal::remove_addrspace_t<decltype(v)>, float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < PV_RESULT; ++e) output[e] = 0.0f;

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    if (sublane == 0) sums[head] = 0.0f;

    for (int start = 0; start < tokens; start += TILE) {
        if (tid == 0) atomic_store_explicit(exceptional_groups, 0u, memory_order_relaxed);
        for (int i = tid; i < TILE * (D / 16); i += THREADS) {
            const int col = i / (D / 16), d = (i % (D / 16)) * 16;
            const auto column = qsa_nax_position<BLOCK, COMPACT>(
                tags, start + col, tokens, left, key_length, end0, end1);
            if (d == 0) {
                positions[col] = column.position;
                members[col] = column.visible;
            }
            qsa_nax_stage16<T, PACKED, false>(
                keys, key_strides, k_scales, k_scale_strides, b, hkv,
                column, d, kv_tile + col * KV_PITCH + d);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Split QK across two token panels and four depth slices. The
        // unpacked keys serve all 16 query rows without another global load.
        auto key_tile = tensor(kv_tile + n * KV_PITCH,
                               extents<int, D, QK_COLS>{}, array<int, 2>{1, KV_PITCH});
        #pragma clang loop unroll(full)
        for (ushort e = 0; e < QK_RESULT; ++e) s[e] = 0.0f;
        #pragma clang loop unroll(disable)
        for (int d = depth; d < depth_end; d += K_STEP) {
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < QK_OPERAND; e += 4) {
                auto coord = a.get_multidimensional_index(e);
                int h = coord[1], q_row = q + h / 8;
                auto data = q_row < q_len
                    ? qsa_nax_plain4(queries, qsa_row(query_strides, b, h0 + h % 8, q_row),
                                     d + coord[0], query_strides[3])
                    : vec<T, 4>(0);
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) a[e + j] = data[j];
            }
            k.load(key_tile.template slice<K_STEP, QK_COLS>(d, 0));
            qk_op.run(a, k, s);
        }
        auto dst = tensor(scores + (sg / PANELS) * ROWS * TILE + n,
                          extents<int, QK_COLS, ROWS>{}, array<int, 2>{1, TILE});
        s.store(dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // The same staging buffer now holds V. Each output SIMD group
        // handles 32 features, so exceptional tiles only slow their owners.
        auto value_storage = reinterpret_cast<threadgroup PV*>(kv_tile);
        uint exceptional = 0;
        for (int i = tid; i < TILE * (D / 16); i += THREADS) {
            const int col = i / (D / 16), d = (i % (D / 16)) * 16;
            const qsa_nax_column column{positions[col], members[col]};
            const bool nonfinite = qsa_nax_stage16<PV, PACKED, true>(
                values, value_strides, v_scales, v_scale_strides, b, hkv,
                column, d, value_storage + col * KV_PITCH + d);
            exceptional |= uint(nonfinite) << (d / 32);
        }
        if (exceptional) atomic_fetch_or_explicit(exceptional_groups, exceptional, memory_order_relaxed);

        float logits[TILE / LANES_PER_ROW];
        float high = row_max;
        #pragma clang loop unroll(full)
        for (int i = 0; i < TILE / LANES_PER_ROW; ++i) {
            int col = sublane + i * LANES_PER_ROW;
            float dot = scores[head * TILE + col];
            #pragma clang loop unroll(full)
            for (int part = 1; part < DEPTH_SLICES; ++part)
                dot += scores[(head + part * ROWS) * TILE + col];
            logits[i] = dot * scale;
            if (members[col] & row_bit)
                high = max(high, logits[i]);
        }
        #pragma clang loop unroll(full)
        for (ushort off = LANES_PER_ROW / 2; off > 0; off /= 2)
            high = max(high, simd_shuffle_xor(high, off));
        float rescale = high == -INFINITY ? 1.0f : fast::exp(row_max - high);
        float total = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < TILE / LANES_PER_ROW; ++i) {
            int col = sublane + i * LANES_PER_ROW;
            bool valid = (members[col] & row_bit) != 0;
            float score = logits[i];
            float weight = valid && score != -INFINITY ? fast::exp(score - high) : 0.0f;
            prob[head * PITCH + col] = PV(weight);
            total += weight;
        }
        #pragma clang loop unroll(full)
        for (ushort off = LANES_PER_ROW / 2; off > 0; off /= 2)
            total += simd_shuffle_xor(total, off);
        row_max = high;
        row_sum = fma(row_sum, rescale, total);
        if (sublane == 0) {
            decay[head] = rescale;
            sums[head] = row_sum;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (ushort e = 0; e < PV_RESULT; ++e)
            output[e] *= decay[output.get_multidimensional_index(e)[1]];
        auto probabilities = tensor(prob, extents<int, TILE, ROWS>{}, array<int, 2>{1, PITCH});
        auto value_tile = tensor(value_storage + output_col,
                                 extents<int, 32, TILE>{}, array<int, 2>{1, KV_PITCH});
        p.load(probabilities);
        v.load(value_tile);
        pv_op.run(p, v, output);

        const uint groups = (tid % 32 == 0)
            ? atomic_load_explicit(exceptional_groups, memory_order_relaxed) : 0u;
        if (simd_broadcast_first(groups) & (1u << sg)) {
            // A zero probability would multiply a masked NaN by zero.
            // Apply stripped non-finites only to the row that selected them.
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < PV_RESULT; ++e) {
                auto coord = output.get_multidimensional_index(e);
                const int h = coord[1], d = output_col + coord[0];
                const int query_bit = 1 << (h / 8);
                float result = output[e];
                for (int col = 0; col < TILE; ++col) {
                    if (members[col] == query_bit) {
                        const float value = qsa_nax_exception<PACKED>(
                            values, value_strides, v_scales, v_scale_strides, b, hkv, positions[col], d);
                        result = fma(float(prob[h * PITCH + col]), value, result);
                    }
                }
                output[e] = result;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tokens == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < PV_RESULT; ++e) {
        auto coord = output.get_multidimensional_index(e);
        int h = coord[1], q_row = q + h / 8;
        if (q_row < q_len) {
            const size_t index = ((size_t(b) * KV_HEADS * 8 + h0 + h % 8) * q_len + q_row) * D
                        + output_col + coord[0];
            out[index] = T(sums[h] > 0.0f ? output[e] / sums[h] : 0.0f);
        }
    }
}
"""

_PREFILL_NAX_ROW = r"""
    static_assert(GROUP == 8, "QSA NAX prefill requires eight heads per KV group");
    const int q_len = queries_shape[2];
    const int pairs = (q_len + 1) / 2;
    constexpr int PAIR_WIDTH = 2 * (TOPK + 1);
    const size_t row = threadgroup_position_in_grid.y;
    const int pair = row % pairs;
    const int hkv = (row / pairs) % KV_HEADS;
    const int b = row / (size_t(pairs) * KV_HEADS);
    const size_t pair_id = size_t(b) * pairs + pair;
    const int count = union_counts[pair_id];
    const size_t tag_offset = pair_id * PAIR_WIDTH;
    // NVFP4 products fit exactly in FP16. Short selections are sensitive to
    // rounding BF16 softmax weights before PV, so use FP16 operands there.
    using PV = conditional_t<HALF_PV, half, T>;
    threadgroup float scores[4 * 16 * 32], decay[16], sums[16];
    threadgroup PV prob[16 * 40];
    threadgroup int positions[32], members[32];
    alignas(16) threadgroup T kv_tile[32 * (D + 8)];
    threadgroup atomic_uint exceptional_groups;
"""

_PREFILL_NAX_SOURCE = _PREFILL_NAX_ROW + r"""
    qsa_nax_prefill<T, PV, D, KV_HEADS, BLOCK, PACKED, false>(
        queries, queries_strides, keys, keys_strides, values, values_strides,
        k_scales, k_scales_strides, v_scales, v_scales_strides,
        union_blocks + tag_offset, query_ends, out, scores, prob, decay, sums, positions, members,
        kv_tile, &exceptional_groups,
        b, hkv, pair * 2, q_len, left_padding[b], keys_shape[2], count * BLOCK,
        scale[0], int(simdgroup_index_in_threadgroup), int(thread_index_in_threadgroup));
"""

_PREFILL_COMPACT_OVERFLOW = r"""
    if (offsets[size_t(b + 1) * offsets_shape[1] - 1] > keys_shape[2] / BLOCK) {
        qsa_nax_prefill<T, PV, D, KV_HEADS, BLOCK, true, false>(
            queries, queries_strides, packed_keys, packed_keys_strides, packed_values,
            packed_values_strides, k_scales, k_scales_strides, v_scales, v_scales_strides,
            union_blocks + tag_offset, query_ends, out, scores, prob, decay, sums, positions, members,
            kv_tile, &exceptional_groups, b, hkv, pair * 2, q_len, left_padding[b],
            packed_keys_shape[2], count * BLOCK, scale[0], int(simdgroup_index_in_threadgroup),
            int(thread_index_in_threadgroup));
        return;
    }
"""

_PREFILL_COMPACT_RUN = r"""
    qsa_nax_prefill<T, PV, D, KV_HEADS, BLOCK, false, true>(
        queries, queries_strides, keys, keys_strides, values, values_strides,
        keys, keys_strides, values, values_strides,
        remapped_blocks + tag_offset, query_ends, out, scores, prob, decay, sums, positions, members,
        kv_tile, &exceptional_groups, b, hkv, pair * 2, q_len, left_padding[b],
        keys_shape[2], count * BLOCK, scale[0], int(simdgroup_index_in_threadgroup),
        int(thread_index_in_threadgroup));
"""

_PREFILL_WIDE_HEADER = _NAX_ATTENTION_HEADER + r"""
inline ushort2 qsa_d1_coord(uint lane) {
    const uint qid = lane >> 2;
    return ushort2(((qid & 2u) | (lane & 1u)) * 4u,
                   (qid & 4u) | ((lane >> 1) & 3u));
}

template <typename T>
inline vec<T, 8> qsa_d1_rows2(const device T* a, const device T* b) {
    using P4 = conditional_t<is_same_v<T, half>, packed_half4, packed_bfloat4>;
    return vec<T, 8>(vec<T, 4>(*reinterpret_cast<const device P4*>(a)),
                     vec<T, 4>(*reinterpret_cast<const device P4*>(b)));
}

template <typename T, bool TRANSPOSE>
using qsa_d1_op = matmul2d<matmul2d_descriptor(
    16, 32, 16, false, TRANSPOSE, true, matmul2d_descriptor::mode::multiply_accumulate),
    execution_simdgroup>;

template <typename T, typename Op, typename A, typename B, typename C>
__attribute__((always_inline)) inline void qsa_d1_mma(
    thread vec<float, 8>& s0, thread vec<float, 8>& s1,
    vec<T, 8> a, vec<T, 8> b0, vec<T, 8> b1,
    thread Op& op, thread A& x, thread B& y, thread C& z
) {
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < 8; ++e) {
        x[e] = a[e];
        y[e] = b0[e];
        y[e + 8] = b1[e];
        z[e] = s0[e];
        z[e + 8] = s1[e];
    }
    op.run(x, y, z);
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < 8; ++e) {
        s0[e] = z[e];
        s1[e] = z[e + 8];
    }
}
"""

_PREFILL_WIDE_SOURCE = r"""
    static_assert(D == 256 && GROUP == 8 && BLOCK == 4 && PACKED,
                  "Wide NAX expects 256-wide NVFP4 KV and four-token blocks");
    const uint q_len = queries_shape[2], groups = (q_len + 7) / 8;
    const uint tile = threadgroup_position_in_grid.y;
    const uint b = tile / groups, hkv = threadgroup_position_in_grid.z;
    const uint pad = keys_shape[2] - 1;
    if constexpr (CHECK_OVERFLOW) {
        if (offsets[b * offsets_shape[1] + offsets_shape[1] - 1] > int(pad / BLOCK))
            return;
    }
    constexpr int WN = 2, WM = 4, TDh = 8, TK = 2;
    const uint group = tile % groups;
    const size_t idx = size_t(b) * groups + group;
    const auto tags = plan_tags + idx * plan_tags_shape[1];
    const auto cuts = plan_cuts + idx * plan_cuts_shape[1];
    const int sg = int(simdgroup_index_in_threadgroup);
    const uint lane = thread_index_in_simdgroup;
    const int pair = sg / 2, d_group = sg % 2;
    const uint q = group * 8 + uint(pair) * 2;
    const uint left = COMPACT ? 0u : uint(max(0, left_padding[b]));
    const bool active = q < q_len;
    const float scale2 = scale[0] * 1.4426950408889634f;
    const ushort2 sc = qsa_d1_coord(lane);
    const short sm = sc.y, sn = sc.x;
    vec<T, 8> q_frags[TDh];
    #pragma clang loop unroll(full)
    for (short i = 0; i < 2; ++i) {
        const uint qq = q + uint(i);
        const long qbase = qq < q_len ? qsa_row(queries_strides, b, hkv * 8 + sm, qq) : 0;
        #pragma clang loop unroll(full)
        for (short id = 0; id < TDh; ++id) {
            const auto v = qq < q_len
                ? qsa_nax_plain4(queries, qbase, d_group * 128 + sn + id * 16, queries_strides[3])
                : vec<T, 4>(0);
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) q_frags[id][i * 4 + j] = v[j];
        }
    }
    vec<float, 8> o_frags[TDh];
    #pragma clang loop unroll(full)
    for (short id = 0; id < TDh; ++id) o_frags[id] = vec<float, 8>(0.0f);
    float2 high(-INFINITY), sum_score(0.0f);
    threadgroup float s_xchg[WM][WN][TK * 8 * 32];
    const uint base = (b * KV_HEADS + hkv) * (pad + 1);
    const device T* k_base = keys + size_t(base) * D + d_group * 128 + sn;
    const device T* v_base = values + size_t(base) * D + d_group * 128 + sn;
    const uint k_blk0 = uint(sm) >> 2, k_off0 = uint(sm) & 3u;
    const uint blk_s0 = uint(sn) >> 2, blk_s1 = 4u + (uint(sn) >> 2);

    qsa_d1_op<T, true> qk_op;
    auto ca = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto cb = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
    auto cc = qk_op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(ca)>, remove_addrspace_t<decltype(cb)>, float>();
    qsa_d1_op<T, false> pv_op;
    auto pa = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto pb = pv_op.template get_right_input_cooperative_tensor<T, T, float>();
    auto pc = pv_op.template get_destination_cooperative_tensor<
        remove_addrspace_t<decltype(pa)>, remove_addrspace_t<decltype(pb)>, float>();

    uint end = 0;
    for (uint mask = 1; mask <= 15; ++mask) {
        const uint begin = end;
        end = uint(cuts[mask - 1]);
        if (begin == end) continue;
        const bool compute = active && ((mask & (1u << pair)) != 0u);
        for (uint start = begin; start < end; start += 8u) {
            const uint blocks = min(8u, end - start);
            const auto selected = tags + start;
            vec<float, 8> s0(0.0f), s1(0.0f);
            uint4 off_k(pad * D);
            ushort vis_packed = 0;
            if (compute) {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; ++t) {
                    const uint bi = t * 2u + k_blk0;
                    const ulong tg = bi < blocks ? selected[bi] : 0ul;
                    const uint lim = uint(tg) & 0xffffffu;
                    const uint p = (bi < blocks && lim != 0u) ? (left + uint(tg >> 24) * 4u + k_off0) : pad;
                    off_k[t] = min(p, pad) * D;
                }
                const ulong tg0 = blk_s0 < blocks ? selected[blk_s0] : 0ul;
                const ulong tg1 = blk_s1 < blocks ? selected[blk_s1] : 0ul;
                vis_packed = ushort(((uint(tg0) >> (6 * pair)) & 7u)
                                  | (((uint(tg0) >> (6 * pair + 3)) & 7u) << 3)
                                  | (((uint(tg1) >> (6 * pair)) & 7u) << 6)
                                  | (((uint(tg1) >> (6 * pair + 3)) & 7u) << 9));
                #pragma clang loop unroll(full)
                for (short id = 0; id < 8; ++id) {
                    qsa_d1_mma(s0, s1, q_frags[id],
                               qsa_d1_rows2(k_base + off_k[0] + id * 16, k_base + off_k[1] + id * 16),
                               qsa_d1_rows2(k_base + off_k[2] + id * 16, k_base + off_k[3] + id * 16),
                               qk_op, ca, cb, cc);
                }
                threadgroup float* slot = s_xchg[pair][d_group] + lane * 16;
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; ++i) { slot[i] = s0[i]; slot[8 + i] = s1[i]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (compute) {
                const threadgroup float* peer = s_xchg[pair][1 - d_group] + lane * 16;
                #pragma clang loop unroll(full)
                for (short i = 0; i < 8; ++i) { s0[i] += peer[i]; s1[i] += peer[8 + i]; }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (compute) {
                const int vis0_r0 = vis_packed & 7, vis0_r1 = (vis_packed >> 3) & 7;
                const int vis1_r0 = (vis_packed >> 6) & 7, vis1_r1 = (vis_packed >> 9) & 7;
                float2 next = high;
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float v00 = j < vis0_r0 ? s0[j] * scale2 : -INFINITY;
                    const float v01 = j < vis0_r1 ? s0[4 + j] * scale2 : -INFINITY;
                    const float v10 = j < vis1_r0 ? s1[j] * scale2 : -INFINITY;
                    const float v11 = j < vis1_r1 ? s1[4 + j] * scale2 : -INFINITY;
                    s0[j] = v00; s0[4 + j] = v01; s1[j] = v10; s1[4 + j] = v11;
                    next[0] = max(next[0], max(v00, v10));
                    next[1] = max(next[1], max(v01, v11));
                }
                next = max(next, simd_shuffle_xor(next, ushort(1)));
                next = max(next, simd_shuffle_xor(next, ushort(8)));
                const float2 decay = select(float2(1.0f), fast::exp2(high - next), next > high);
                vec<T, 8> p0, p1;
                float2 z(0.0f);
                #pragma clang loop unroll(full)
                for (short j = 0; j < 4; ++j) {
                    const float w00 = s0[j] == -INFINITY ? 0.0f : fast::exp2(s0[j] - next[0]);
                    const float w01 = s0[4 + j] == -INFINITY ? 0.0f : fast::exp2(s0[4 + j] - next[1]);
                    const float w10 = s1[j] == -INFINITY ? 0.0f : fast::exp2(s1[j] - next[0]);
                    const float w11 = s1[4 + j] == -INFINITY ? 0.0f : fast::exp2(s1[4 + j] - next[1]);
                    p0[j] = T(w00); p0[4 + j] = T(w01); p1[j] = T(w10); p1[4 + j] = T(w11);
                    z[0] += w00 + w10;
                    z[1] += w01 + w11;
                }
                z += simd_shuffle_xor(z, ushort(1));
                z += simd_shuffle_xor(z, ushort(8));
                sum_score = fma(sum_score, decay, z);
                high = next;
                if (simd_any(any(decay != 1.0f))) {
                    #pragma clang loop unroll(full)
                    for (short id = 0; id < 8; ++id) {
                        #pragma clang loop unroll(full)
                        for (short j = 0; j < 4; ++j) {
                            o_frags[id][j] *= decay[0];
                            o_frags[id][4 + j] *= decay[1];
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (short id = 0; id < 8; id += 2) {
                    qsa_d1_mma(o_frags[id], o_frags[id + 1], p0,
                               qsa_d1_rows2(v_base + off_k[0] + id * 16, v_base + off_k[1] + id * 16),
                               qsa_d1_rows2(v_base + off_k[0] + (id + 1) * 16, v_base + off_k[1] + (id + 1) * 16),
                               pv_op, pa, pb, pc);
                    qsa_d1_mma(o_frags[id], o_frags[id + 1], p1,
                               qsa_d1_rows2(v_base + off_k[2] + id * 16, v_base + off_k[3] + id * 16),
                               qsa_d1_rows2(v_base + off_k[2] + (id + 1) * 16, v_base + off_k[3] + (id + 1) * 16),
                               pv_op, pa, pb, pc);
                }
            }
        }
    }

    if (active) {
        const float2 inv_sum = select(float2(0.0f), 1.0f / sum_score, sum_score > 0.0f);
        const uint h = hkv * 8 + uint(sm);
        device T* head_out = out + ((size_t(b) * KV_HEADS * 8 + h) * q_len + q) * D + d_group * 128 + sn;
        #pragma clang loop unroll(full)
        for (short id = 0; id < TDh; ++id) {
            #pragma clang loop unroll(full)
            for (short j = 0; j < 4; ++j) {
                head_out[id * 16 + j] = T(o_frags[id][j] * inv_sum[0]);
                if (q + 1 < q_len) head_out[D + id * 16 + j] = T(o_frags[id][4 + j] * inv_sum[1]);
            }
        }
    }
    if (has_nan[0] != 0 && active) {
        const device ushort* ng = nan_groups + base;
        uint2 poison(0);
        const uint end_p = uint(cuts[14]);
        for (uint i = lane; i < end_p; i += 32u) {
            const ulong tag = tags[i];
            const uint limits = (uint(tag) >> (pair * 6)) & 63u;
            const uint token = left + uint(tag >> 24) * 4u;
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 4; ++j) {
                if (j < max(limits & 7u, limits >> 3)) {
                    const uint bits = ng[token + j];
                    if (j < (limits & 7u)) poison.x |= bits;
                    if (j < (limits >> 3)) poison.y |= bits;
                }
            }
        }
        poison = uint2(simd_or(poison.x), simd_or(poison.y));
        const uint h = hkv * 8 + uint(sm);
        device T* head_out = out + ((size_t(b) * KV_HEADS * 8 + h) * q_len + q) * D + d_group * 128 + sn;
        const vec<T, 4> nan_v(T(as_type<float>(0x7fc00000u)));
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 8; ++d) {
            const uint feature = uint(d_group) * 128u + d * 16u + uint(sn);
            const uint bit = 1u << (feature / 16u);
            if (sum_score.x > 0.0f && (poison.x & bit))
                *reinterpret_cast<device vec<T, 4>*>(head_out + d * 16u) = nan_v;
            if (q + 1 < q_len && sum_score.y > 0.0f && (poison.y & bit))
                *reinterpret_cast<device vec<T, 4>*>(head_out + D + d * 16u) = nan_v;
        }
    }
"""

_PREFILL_WIDE_GATED_HEADER = _PREFILL_WIDE_HEADER + r"""
template <typename T, typename P>
inline T qsa_gate_output(
    T value, P gate, const constant int64_t* strides, uint b, uint h, uint q, uint d
) {
    const T x = gate[qsa_row(strides, b, h, q) + d * strides[3]];
    // MLX rounds the low-precision exponential and sigmoid before the product.
    T e;
    if constexpr (is_same_v<T, half>) e = precise::exp(abs(x));
    else e = T(precise::exp(abs(float(x))));
    const auto y = 1 / (1 + e);
    const T sigmoid = x < 0 ? y : 1 - y;
    return value * sigmoid;
}
"""

_PREFILL_WIDE_GATED_SOURCE = _PREFILL_WIDE_SOURCE.replace(
    "T(o_frags[id][j] * inv_sum[0])",
    "qsa_gate_output(T(o_frags[id][j] * inv_sum[0]), gate, gate_strides, "
    "b, h, q, d_group * 128 + sn + id * 16 + j)",
).replace(
    "T(o_frags[id][4 + j] * inv_sum[1])",
    "qsa_gate_output(T(o_frags[id][4 + j] * inv_sum[1]), gate, gate_strides, "
    "b, h, q + 1, d_group * 128 + sn + id * 16 + j)",
)


_NVFP4_MARK_HEADER = _PAIR_HEADER + r"""
template <int BLOCK, int TOPK, typename B, typename A>
inline void qsa_mark_blocks(B blocks, A bits, int i, int left, int end, int key_len, uint lane) {
    left = max(0, left);
    const int visible = max(0, end - left);
    const int complete = visible / BLOCK;
    const int count = min(complete, TOPK) + int(visible % BLOCK != 0);
    const int block = i < count ? qsa_pair_block(blocks, i, complete, TOPK) : -1;
    const bool active = block >= 0 && long(left) + long(block) * BLOCK < key_len;
    const int word = active ? block >> 5 : -1;
    const uint mask = active ? 1u << (block & 31) : 0u;
    // Window selections usually put a whole SIMD group in one or two words.
    // Combine those updates in registers before touching global atomics.
    const int first = simd_broadcast_first(word), last = simd_shuffle(word, ushort(31));
    if (simd_all(word == first || word == last)) {
        const uint low = simd_or(word == first ? mask : 0u);
        const uint high = simd_or(word == last ? mask : 0u);
        if (lane == 0) {
            if (first >= 0) atomic_fetch_or_explicit(bits + first, low, memory_order_relaxed);
            if (last >= 0 && last != first)
                atomic_fetch_or_explicit(bits + last, high, memory_order_relaxed);
        }
    } else if (active) {
        atomic_fetch_or_explicit(bits + word, mask, memory_order_relaxed);
    }
}
"""

_NVFP4_MARK_SOURCE = r"""
    const int q_len = query_ends_shape[1], key_len = packed_keys_shape[2];
    const int words = ((key_len + BLOCK - 1) / BLOCK + 31) / 32;
    const int shards = min(64, (q_len + 7) / 8);
    const size_t row = thread_position_in_grid.y;
    const int b = row / q_len, q = row % q_len;
    auto bits = reinterpret_cast<device atomic_uint*>(marks) + (size_t(b) * shards + (q / 8) % shards) * words;
    qsa_mark_blocks<BLOCK, TOPK>(block_indices + row * TOPK, bits, int(thread_position_in_grid.x),
                                left_padding[b], query_ends[row], key_len, thread_index_in_simdgroup);
"""

_NVFP4_MARK_LOCAL_SOURCE = r"""
    const int q_len = query_ends_shape[1], key_len = packed_keys_shape[2];
    const int words = ((key_len + BLOCK - 1) / BLOCK + 31) / 32;
    const int shards = min(256, (q_len + 7) / 8);
    const int b = threadgroup_position_in_grid.y, shard = threadgroup_position_in_grid.x;
    const int tid = int(thread_index_in_threadgroup), left = left_padding[b];
    const int begin = (long(shard) * q_len) / shards, end = (long(shard + 1) * q_len) / shards;
    constexpr int WIDTH = ((TOPK + 32) / 32) * 32;
    threadgroup atomic_uint bits[512];
    for (int i = tid; i < words; i += 256) atomic_store_explicit(bits + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Round the query lists to a SIMD width before assigning work so every
    // lane participating in the ballot belongs to the same query row.
    for (int i = tid; i < (end - begin) * WIDTH; i += 256) {
        const size_t row = size_t(b) * q_len + begin + i / WIDTH;
        qsa_mark_blocks<BLOCK, TOPK>(block_indices + row * TOPK, bits, i % WIDTH,
                                    left, query_ends[row], key_len, thread_index_in_simdgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto dst = marks + (size_t(b) * shards + shard) * words;
    for (int i = tid; i < words; i += 256) dst[i] = atomic_load_explicit(bits + i, memory_order_relaxed);
"""

_NVFP4_MASK_SOURCE = r"""
    const int shards = marks_shape[1], words = marks_shape[2];
    const int b = threadgroup_position_in_grid.y;
    const uint lane = thread_index_in_simdgroup, sg = simdgroup_index_in_threadgroup;
    const int word = threadgroup_position_in_grid.x * 32 + lane;
    threadgroup uint partial[8][32];
    uint mask = 0;
    if (word < words) {
        auto src = marks + size_t(b) * shards * words + word;
        for (int i = int(sg); i < shards; i += 8) mask |= src[size_t(i) * words];
    }
    partial[sg][lane] = mask;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && word < words) {
        #pragma clang loop unroll(full)
        for (int i = 1; i < 8; ++i) mask |= partial[i][lane];
        const size_t index = size_t(b) * words + word;
        masks[index] = mask;
        counts[index] = int(popcount(mask));
    }
"""

_NVFP4_COMPACT_HEADER = _FP4_ATTENTION_HEADER + r"""
inline int qsa_compact_id(uint mask, int prefix, int block) {
    return prefix - int(popcount(mask >> (block & 31)));
}

template <typename T, typename P>
inline void qsa_nvfp4_unpack_codes(P codes, long stride, half scale, device T* dst) {
    const uint2 words = stride == 1
        ? uint2(*reinterpret_cast<const device packed_uint2*>(codes))
        : uint2(codes[0], codes[stride]);
    auto out = reinterpret_cast<device vec<T, 4>*>(dst);
    out[0] = vec<T, 4>(qsa_fp4_unpack4(words[0], scale));
    out[1] = vec<T, 4>(qsa_fp4_unpack4(words[0] >> 16, scale));
    out[2] = vec<T, 4>(qsa_fp4_unpack4(words[1], scale));
    out[3] = vec<T, 4>(qsa_fp4_unpack4(words[1] >> 16, scale));
}

template <typename T, typename P, typename S>
inline void qsa_nvfp4_unpack_group(
    P codes, const constant int64_t* strides, S scales, const constant int64_t* scale_strides,
    int b, int h, int token, int group, device T* dst
) {
    const long base = qsa_row(strides, b, h, token) + group * 2 * strides[3];
    const half scale = qsa_e4m3_half(scales[qsa_row(scale_strides, b, h, token) + group * scale_strides[3]]);
    qsa_nvfp4_unpack_codes(codes + base, strides[3], scale, dst);
}
"""

_NVFP4_PADDED_DEQ_SOURCE = r"""
    const uint row = thread_position_in_grid.y, b = row / KV_HEADS, h = row % KV_HEADS;
    const uint key_len = packed_keys_shape[2];
    const uint dst_token = thread_position_in_grid.x / 16;
    const uint feature = thread_index_in_simdgroup & 15u;
    const uint pad = COMPACT ? uint(capacity_blocks[0]) * 4u : key_len;
    int token = dst_token;
    if constexpr (COMPACT) {
        const uint words = offsets_shape[1];
        const auto prefix = offsets + size_t(b) * words;
        const uint count = prefix[words - 1];
        const uint rank = dst_token / 4u;
        token = -1;
        if (rank < count && rank < uint(capacity_blocks[0]) && count <= uint(capacity_blocks[0])) {
            // Each SIMD group owns two tokens from the same compact block.
            // Find the source word by rank, then select the marked block.
            uint word = 0, nth = 0;
            if (thread_index_in_simdgroup == 0) {
                uint hi = words;
                while (word < hi) {
                    const uint mid = (word + hi) / 2;
                    if (uint(prefix[mid]) <= rank) word = mid + 1;
                    else hi = mid;
                }
                uint mask = masks[size_t(b) * words + word];
                nth = rank - (word == 0 ? 0 : uint(prefix[word - 1]));
                while (nth != 0) {
                    mask &= mask - 1;
                    --nth;
                }
                nth = word * 32u + ctz(mask);
            }
            const uint block = simd_broadcast_first(nth);
            token = max(0, left_padding[b]) + (block * 4u + dst_token % 4u);
        }
    }
    const size_t row_token = size_t(row) * (pad + 1) + dst_token;
    const size_t dst = row_token * 256 + feature * 16;
    uint poison = 0;
    if (dst_token < pad && token >= 0 && uint(token) < key_len) {
        qsa_nvfp4_unpack_group(packed_keys, packed_keys_strides, k_scales, k_scales_strides,
                              b, h, token, feature, keys + dst);
        const long base = qsa_row(packed_values_strides, b, h, token)
                        + feature * 2 * packed_values_strides[3];
        const long si = qsa_row(v_scales_strides, b, h, token) + feature * v_scales_strides[3];
        const uchar code = v_scales[si];
        const bool invalid = (code & 127u) == 127u;
        poison = invalid ? 1u << feature : 0;
        qsa_nvfp4_unpack_codes(packed_values + base, packed_values_strides[3],
                              qsa_e4m3_half(invalid ? uchar(0) : code), values + dst);
    } else if (dst_token == pad) {
        auto k = reinterpret_cast<device vec<T, 8>*>(keys + dst);
        auto v = reinterpret_cast<device vec<T, 8>*>(values + dst);
        k[0] = k[1] = v[0] = v[1] = vec<T, 8>(0);
    }
    // A 32-lane SIMD group owns two tokens. Keep their masks independent.
    poison |= simd_shuffle_xor(poison, ushort(1));
    poison |= simd_shuffle_xor(poison, ushort(2));
    poison |= simd_shuffle_xor(poison, ushort(4));
    poison |= simd_shuffle_xor(poison, ushort(8));
    if (feature == 0 && dst_token <= pad) nan_groups[row_token] = ushort(poison);
"""

_NVFP4_UNPACK_SOURCE = r"""
    const int row = thread_position_in_grid.y, b = row / KV_HEADS, h = row % KV_HEADS;
    const int words = offsets_shape[1], key_len = packed_keys_shape[2];
    const int capacity = capacity_blocks[0];
    const auto prefix = offsets + size_t(b) * words;
    if (CAN_OVERFLOW && prefix[words - 1] > capacity) return;
    const int i = thread_position_in_grid.x, block = i / (BLOCK * 16);
    const int lane = int(thread_index_in_simdgroup);
    const uint mask = masks[size_t(b) * words + (block >> 5)];
    if (!(mask & (1u << (block & 31)))) return;
    const int compact = qsa_compact_id(mask, prefix[block >> 5], block);
    const int offset = (i / 16) % BLOCK;
    const int token = left_padding[b] + block * BLOCK + offset;
    if (token >= key_len) return;
    const int feature = lane & 15;
    const size_t dst = ((size_t(row) * capacity + compact) * BLOCK + offset) * 256 + feature * 16;
    qsa_nvfp4_unpack_group(packed_keys, packed_keys_strides, k_scales, k_scales_strides,
                          b, h, token, feature, keys + dst);
    qsa_nvfp4_unpack_group(packed_values, packed_values_strides, v_scales, v_scales_strides,
                          b, h, token, feature, values + dst);
"""

_NVFP4_REMAP_SOURCE = r"""
    const int q_len = query_ends_shape[1], pairs = (q_len + 1) / 2;
    const int pair = thread_position_in_grid.y, b = pair / pairs, q = (pair % pairs) * 2;
    const int i = thread_position_in_grid.x, words = offsets_shape[1];
    const auto prefix = offsets + size_t(b) * words;
    if (CAN_OVERFLOW && prefix[words - 1] > capacity_blocks[0]) return;
    if (i >= union_counts[pair]) return;
    const size_t index = size_t(pair) * union_blocks_shape[1] + i;
    const int tag = union_blocks[index], block = tag >> 4;
    const int key_len = packed_keys_shape[2];
    const long absolute = long(left_padding[b]) + long(block) * BLOCK;
    if (block < 0 || absolute >= key_len) {
        remapped_blocks[index] = 0;
        return;
    }
    const int pos = int(absolute);
    const auto ends = query_ends + size_t(b) * q_len;
    const int n0 = tag & 1 ? clamp(min(ends[q], key_len) - pos, 0, BLOCK) : 0;
    const int n1 = (tag & 2) && q + 1 < q_len ? clamp(min(ends[q + 1], key_len) - pos, 0, BLOCK) : 0;
    if (n0 == 0 && n1 == 0) {
        remapped_blocks[index] = 0;
        return;
    }
    const uint mask = masks[size_t(b) * words + (block >> 5)];
    const int compact = qsa_compact_id(mask, prefix[block >> 5], block);
    remapped_blocks[index] = (compact << 6) | (n1 << 3) | n0;
"""


_NVFP4_WIDE_PLAN_HEADER = _NVFP4_COMPACT_HEADER + r"""
template <bool PACKED_MEMBERSHIP>
inline uint qsa_wide_plan_word(const threadgroup atomic_uint* membership, uint block) {
    if constexpr (PACKED_MEMBERSHIP) {
        const uint four = atomic_load_explicit(membership + (block >> 2), memory_order_relaxed);
        const uint rows = (four >> ((block & 3u) * 8u)) & 255u;
        const uint pairs = (rows | (rows >> 1)) & 0x55u;
        const uint mask = (pairs & 1u) | ((pairs >> 1) & 2u) |
                          ((pairs >> 2) & 4u) | ((pairs >> 3) & 8u);
        return (mask << 24) | rows;
    }
    return atomic_load_explicit(membership + block, memory_order_relaxed);
}

inline void qsa_wide_mark_row(threadgroup atomic_uint* membership, uint block, uint row) {
    atomic_fetch_or_explicit(membership + (block >> 2),
                              1u << ((block & 3u) * 8u + row), memory_order_relaxed);
}

inline uint qsa_wide_expand_rows(uint rows) {
    rows = (rows | (rows << 8)) & 0xf00fu;
    rows = (rows | (rows << 4)) & 0xc30c3u;
    return (rows | (rows << 2)) & 0x249249u;
}

template <bool PACKED_MEMBERSHIP>
inline uint qsa_wide_scatter_chunk(
    const threadgroup atomic_uint* membership, const threadgroup uint* tail_fields,
    device ulong* dst, uint offset, uint block, uint lower_lanes, uint bucket,
    uint domain, int physical, uint tail_min, uint tail_max
) {
    const uint word = block < domain ? qsa_wide_plan_word<PACKED_MEMBERSHIP>(membership, block) : 0u;
    const bool take = (word >> 24) == bucket;
    const uint picked = static_cast<simd_vote::vote_t>(simd_ballot(take));
    if (take) {
        uint limits = word & 0xffffffu;
        if constexpr (PACKED_MEMBERSHIP) {
            limits = qsa_wide_expand_rows(word & 255u) * uint(min(4, physical - 4 * int(block)));
            // Complete blocks have count four. Only the one causal tail
            // in each row can need a row-specific visibility count.
            if (block >= tail_min && block <= tail_max) {
                #pragma clang loop unroll(full)
                for (uint r = 0; r < 8; ++r) {
                    const uint tail = tail_fields[r];
                    if ((tail >> 3) == block)
                        limits = (limits & ~(7u << (r * 3))) | ((tail & 7u) << (r * 3));
                }
            }
        }
        dst[offset + popcount(picked & lower_lanes)] = (ulong(block) << 24) | limits;
    }
    return offset + popcount(picked);
}
"""


_NVFP4_WIDE_BUCKETS = r"""
    // Count buckets across all the SIMD groups at once. Sharding avoids
    // a single contested counter, and a uniform SIMD group issues one add.
    auto local_sizes = histogram + (bucket / 4) * 16;
    for (int base = 0; base < domain; base += 512) {
        const int i = base + int(tid);
        const uint word = i < domain ? qsa_wide_plan_word<PACKED_MEMBERSHIP>(membership, i) : 0u;
        const uint mask = word >> 24;
        if constexpr (PACKED_MEMBERSHIP) {
            const bool occupied = simd_any(mask != 0);
            if (lane == 0 && i < domain) chunk_live[uint(i) >> 5] = uint(occupied);
        }
        const uint first = simd_broadcast_first(mask);
        if (simd_all(mask == first)) {
            if (lane == 0 && first != 0)
                atomic_fetch_add_explicit(local_sizes + first, 32u, memory_order_relaxed);
        } else if (mask != 0) {
            atomic_fetch_add_explicit(local_sizes + mask, 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute the bucket offsets in registers for each writer SIMD group.
    // Each writer visits its own bucket in ascending compact-block order.
    int count = 0;
    if (lane < 16) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i)
            count += int(atomic_load_explicit(histogram + i * 16 + lane, memory_order_relaxed));
    }
    if (bucket != 0) {
        const int prefix = simd_prefix_exclusive_sum(count);
        uint offset = uint(simd_shuffle(prefix, ushort(bucket)));
        const int size = simd_shuffle(count, ushort(bucket));
        if (lane == 0) ends[bucket - 1] = offset + size;
        if (size != 0) {
            const uint lower = (1u << lane) - 1u;
            if constexpr (PACKED_MEMBERSHIP) {
                const uint tail = lane < 8 ? tail_fields[lane] : 0xffffffffu;
                const uint tail_min = simd_min(tail >> 3);
                const uint tail_max = simd_max(tail == 0xffffffffu ? 0u : tail >> 3);
                const uint chunks = (uint(domain) + 31u) / 32u;
                // Skip empty 32-block spans between a sink and the window.
                // Ballot their occupancy in groups of 32 so active spans
                // are still emitted in chronological order.
                for (uint base = 0; base < chunks; base += 32) {
                    bool live = base + lane < chunks && chunk_live[base + lane] != 0;
                    uint occupied = static_cast<simd_vote::vote_t>(simd_ballot(live));
                    while (occupied != 0) {
                        const uint block = ((base + ctz(occupied)) << 5) + lane;
                        offset = qsa_wide_scatter_chunk<true>(membership, tail_fields, dst,
                            offset, block, lower, bucket, domain, physical, tail_min, tail_max);
                        occupied &= occupied - 1;
                    }
                }
            } else {
                for (uint base = 0; base < uint(domain); base += 32) {
                    offset = qsa_wide_scatter_chunk<false>(membership, tail_fields, dst,
                        offset, base + lane, lower, bucket, domain, physical, 0, 0);
                }
            }
        }
    } else if constexpr (PLAN_SPLIT) {
        const bool uses_left = (lane & 3u) != 0, uses_right = (lane & 12u) != 0;
        const int total = simd_sum(count);
        const int cross = simd_sum(uses_left && uses_right ? count : 0);
        const bool left = simd_any(uses_left && count != 0);
        const bool right = simd_any(uses_right && count != 0);
        // With little sharing across halves, dispatch two four-query tiles.
        if (lane == 0) ends[15] = int(left && right && cross * 4 < total);
    }
"""


_NVFP4_COMPACT_WIDE_PLAN_SOURCE = r"""
    constexpr bool PLAN_SPLIT = true;
    constexpr bool PACKED_MEMBERSHIP = false;
    constexpr int physical = 0;
    const int q_len = query_length[0], pairs = (q_len + 1) / 2;
    const int groups = (q_len + 7) / 8, width = remapped_blocks_shape[1];
    const size_t group = threadgroup_position_in_grid.y;
    const int b = group / groups, first_pair = int(group % groups) * 4;
    const int words = offsets_shape[1], domain = offsets[size_t(b + 1) * words - 1];
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint bucket = simdgroup_index_in_threadgroup;
    auto dst = packed_tags + group * (4 * size_t(width));
    auto ends = cuts + group * 16;

    threadgroup atomic_uint membership[BLOCK_CAPACITY], histogram[4 * 16];
    threadgroup uint tail_fields[8];
    threadgroup uint chunk_live[1];
    if (tid < 4 * 16) atomic_store_explicit(histogram + tid, 0u, memory_order_relaxed);
    for (int i = int(tid); i < domain; i += 512)
        atomic_store_explicit(membership + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int pair_slot = tid / 128;
    const int pair = first_pair + pair_slot;
    if (pair < pairs) {
        const size_t row = size_t(b) * pairs + pair;
        for (int i = int(tid % 128); i < union_counts[row]; i += 128) {
            const uint tag = uint(remapped_blocks[row * width + i]);
            const uint visible = tag & 63u;
            if (visible != 0) {
                const uint flags = (visible << (6 * pair_slot)) | (1u << (24 + pair_slot));
                atomic_fetch_or_explicit(membership + (tag >> 6), flags, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
""" + _NVFP4_WIDE_BUCKETS


_NVFP4_WIDE_PLAN_SOURCE = r"""
    constexpr bool PLAN_SPLIT = false;
    const int q_len = query_ends_shape[1], groups = (q_len + 7) / 8;
    constexpr int WIDTH = 8 * (TOPK + 1);
    const size_t group = threadgroup_position_in_grid.y;
    const int b = group / groups, first = int(group % groups) * 8;
    const int left = max(0, left_padding[b]);
    const int physical = max(0, key_length[0] - left);
    const int physical_blocks = (physical + 3) / 4;
    const uint tid = thread_index_in_threadgroup, lane = thread_index_in_simdgroup;
    const uint bucket = simdgroup_index_in_threadgroup;
    auto dst = packed_tags + group * WIDTH;
    auto ends = cuts + group * 15;
    const int words = offsets_shape[1];
    const auto prefix = offsets + size_t(b) * words;
    const int domain = COMPACT ? prefix[words - 1] : physical_blocks;
    if constexpr (COMPACT) {
        if (domain > capacity_blocks[0]) {
            if (tid < 15) ends[tid] = 0;
            return;
        }
    }
    const auto bits = masks + size_t(b) * words;

    // Long direct plans need only one membership byte per physical block.
    // The full counts are reconstructed after the bucket histogram.
    threadgroup atomic_uint membership[PACKED_MEMBERSHIP ? (BLOCK_CAPACITY + 3) / 4 : BLOCK_CAPACITY];
    threadgroup atomic_uint histogram[4 * 16];
    threadgroup uint tail_fields[8];
    threadgroup uint chunk_live[PACKED_MEMBERSHIP ? (BLOCK_CAPACITY + 31) / 32 : 1];
    if (tid < 4 * 16) atomic_store_explicit(histogram + tid, 0u, memory_order_relaxed);
    if constexpr (PACKED_MEMBERSHIP) {
        if (tid < 8) tail_fields[tid] = 0xffffffffu;
    }
    const int membership_words = PACKED_MEMBERSHIP ? (domain + 3) / 4 : domain;
    for (int i = int(tid); i < membership_words; i += 512)
        atomic_store_explicit(membership + i, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int row_slot = tid / 64;
    const int q = first + row_slot;
    if (q < q_len) {
        const size_t row = size_t(b) * q_len + q;
        const int visible = max(0, query_ends[row] - left);
        const int complete = visible / 4;
        const int selected = min(complete, TOPK);
        const uint member = 1u << (24 + row_slot / 2);
        const int shift = 3 * row_slot;
        auto blocks = block_indices + row * TOPK;
        for (int i = int(tid % 64); i < selected; i += 64) {
            const int block = complete <= TOPK ? i : blocks[i];
            if (block >= 0 && block < min(complete, physical_blocks)) {
                if constexpr (PACKED_MEMBERSHIP) {
                    qsa_wide_mark_row(membership, block, row_slot);
                } else {
                    const uint count = min(4, physical - block * 4);
                    const int dst = COMPACT
                        ? qsa_compact_id(bits[block >> 5], prefix[block >> 5], block) : block;
                    atomic_fetch_or_explicit(membership + dst, member | (count << shift),
                                             memory_order_relaxed);
                }
            }
        }
        if (tid % 64 == 0 && complete < physical_blocks && visible % 4 != 0) {
            const uint count = min(visible % 4, physical - complete * 4);
            if constexpr (PACKED_MEMBERSHIP) {
                tail_fields[row_slot] = (uint(complete) << 3) | count;
                qsa_wide_mark_row(membership, complete, row_slot);
            } else {
                const int dst = COMPACT
                    ? qsa_compact_id(bits[complete >> 5], prefix[complete >> 5], complete) : complete;
                atomic_fetch_or_explicit(membership + dst, member | (count << shift),
                                         memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

""" + _NVFP4_WIDE_BUCKETS


_INDEX_SCORE_HEADER = _ATTENTION_HEADER + r"""
template <typename T, int PARTS, bool PACKED, typename K, typename L>
inline metal::vec<float, 8> index_load_chunk(K base, long stride, L lut) {
    metal::vec<float, 8> chunk(0);
    if (PARTS == 4 && stride == 1) {
        if constexpr (PACKED) {
            auto v = *reinterpret_cast<const device metal::packed_uchar4*>(base);
            #pragma clang loop unroll(full)
            for (int i = 0; i < PARTS; ++i) chunk[i] = lut[v[i]];
        } else {
            using V4 = metal::conditional_t<metal::is_same_v<T, half>,
                                              metal::packed_half4, metal::packed_bfloat4>;
            auto v = *reinterpret_cast<const device V4*>(base);
            #pragma clang loop unroll(full)
            for (int i = 0; i < PARTS; ++i) chunk[i] = float(v[i]);
        }
    } else {
        #pragma clang loop unroll(full)
        for (int i = 0; i < PARTS; ++i) {
            auto x = base[i * stride];
            if constexpr (PACKED) chunk[i] = lut[uchar(x)];
            else chunk[i] = float(x);
        }
    }
    return chunk;
}
"""

_INDEX_SCORE_SOURCE = r"""
    const int b = int(threadgroup_position_in_grid.y);
    const int q_len = queries_shape[2];
    const int blocks = keys_shape[2];
    const int sg = int(simdgroup_index_in_threadgroup);
    const int first = (int(threadgroup_position_in_grid.x) * 8 + sg) * 2;
    const int lane = int(thread_index_in_simdgroup);
    if (first >= blocks) return;

    constexpr int parts = D / 32;
    const int dim_base = lane * parts;
    auto k0 = index_load_chunk<T, parts, PACKED>(
        keys + qsa_row(keys_strides, b, 0, first) + dim_base * keys_strides[3],
        keys_strides[3], lut);
    auto k1 = metal::vec<float, 8>(0);
    if (first + 1 < blocks)
        k1 = index_load_chunk<T, parts, PACKED>(
            keys + qsa_row(keys_strides, b, 0, first + 1) + dim_base * keys_strides[3],
            keys_strides[3], lut);

    // Every SIMD computes two blocks, reusing each load across all queries
    // and index heads. Each lane owns a contiguous slice of the head.
    for (int q = 0; q < q_len; ++q) {
        float score0 = 0.0f, score1 = 0.0f;
        #pragma clang loop unroll(full)
        for (int h = 0; h < HEADS; ++h) {
            auto qv = index_load_chunk<T, parts, false>(
                queries + qsa_row(queries_strides, b, h, q) + dim_base * queries_strides[3],
                queries_strides[3], lut);
            float dot0 = 0.0f, dot1 = 0.0f;
            #pragma clang loop unroll(full)
            for (int i = 0; i < parts; ++i) {
                dot0 = fma(qv[i], k0[i], dot0);
                dot1 = fma(qv[i], k1[i], dot1);
            }
            score0 += max(simd_sum(dot0), 0.0f);
            score1 += max(simd_sum(dot1), 0.0f);
        }
        if (lane == 0) {
            const size_t offset = (size_t(b) * q_len + q) * blocks + first;
            out[offset] = score0 * rsqrt(float(D));
            if (first + 1 < blocks) out[offset + 1] = score1 * rsqrt(float(D));
        }
    }
"""

_INDEX_NAX_HEADER = _FP4_ATTENTION_HEADER + r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#if __METAL_VERSION__ >= 410
#include <metal_packed_numeric>
#endif
using namespace mpp::tensor_ops;

template <typename T, typename P>
inline vec<T, 8> qsa_index_fp8x8(P src, long stride) {
#if __METAL_VERSION__ >= 410
    if (stride == 1 && (reinterpret_cast<ulong>(src) & 3ul) == 0) {
        using Packed = packed_metal_fp8_e4m3<8>;
        const uint2 words = uint2(*reinterpret_cast<const device packed_uint2*>(src));
        return vec<T, 8>(unpack<float>(Packed(as_type<Packed::storage_type>(words))));
    }
#endif
    vec<T, 8> decoded;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) decoded[j] = T(qsa_e4m3_half(src[j * stride]));
    return decoded;
}
"""

_INDEX_NAX_SOURCE = r"""
    constexpr int heads = 4, simd_rows = 32, simd_cols = 64;
    constexpr int rows = simd_rows * 2, cols = simd_cols * 2;
    constexpr int accum_per_lane = simd_rows * simd_cols / 32;
    constexpr int depth = 64, pitch = depth + 8, threads = 128;
    const int b = int(threadgroup_position_in_grid.z);
    const int q_len = queries_shape[2];
    const int blocks = keys_shape[2];
    const int q_base = int(threadgroup_position_in_grid.x) * (rows / heads);
    const int block_base = int(threadgroup_position_in_grid.y) * cols;
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tid = int(thread_index_in_threadgroup);
    using V8 = metal::vec<T, 8>;
    alignas(16) threadgroup T query_tile[rows * pitch], key_tile[cols * pitch];

    constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto descriptor = matmul2d_descriptor(simd_rows, simd_cols, 32, false, true, true, mode);
    matmul2d<descriptor, execution_simdgroup> mma;
    auto q_view = tensor(query_tile + (sg / 2) * simd_rows * pitch,
                         extents<int, depth, simd_rows>{}, array<int, 2>{1, pitch});
    auto k_view = tensor(key_tile + (sg % 2) * simd_cols * pitch,
                         extents<int, depth, simd_cols>{}, array<int, 2>{1, pitch});
    auto q_first = q_view.template slice<32, simd_rows>(0, 0);
    auto k_first = k_view.template slice<32, simd_cols>(0, 0);
    auto q_second = q_view.template slice<32, simd_rows>(32, 0);
    auto k_second = k_view.template slice<32, simd_cols>(32, 0);
    auto acc = mma.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(q_first)>,
        metal::remove_addrspace_t<decltype(k_first)>, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < accum_per_lane; ++i) acc[i] = 0.0f;

    // A 2x2 SIMD grid shares both operands. Stage 64 consecutive features
    // at a time; the 8-element padding skews the leading dimension.
    #pragma clang loop unroll(disable)
    for (int d = 0; d < D; d += depth) {
        for (int i = tid; i < rows * (depth / 8); i += threads) {
            const int row = i / (depth / 8), feature = (i % (depth / 8)) * 8;
            const int q = q_base + row / heads;
            auto src = queries + qsa_row(queries_strides, b, row % heads, min(q, q_len - 1))
                       + (d + feature) * queries_strides[3];
            V8 data(0);
            if (q < q_len) {
                if (queries_strides[3] == 1 && (reinterpret_cast<ulong>(src) & 15ul) == 0) {
                    data = *reinterpret_cast<const device V8*>(src);
                } else {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) data[j] = src[j * queries_strides[3]];
                }
            }
            *reinterpret_cast<threadgroup V8*>(query_tile + row * pitch + feature) = data;
        }
        for (int i = tid; i < cols * (depth / 8); i += threads) {
            const int col = i / (depth / 8), feature = (i % (depth / 8)) * 8;
            const int block = block_base + col;
            auto src = keys + qsa_row(keys_strides, b, 0, min(block, blocks - 1))
                       + (d + feature) * keys_strides[3];
            V8 data(0);
            if (block < blocks) {
                if constexpr (PACKED) {
                    data = qsa_index_fp8x8<T>(src, keys_strides[3]);
                } else if (keys_strides[3] == 1 && (reinterpret_cast<ulong>(src) & 15ul) == 0) {
                    data = *reinterpret_cast<const device V8*>(src);
                } else {
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 8; ++j) data[j] = src[j * keys_strides[3]];
                }
            }
            *reinterpret_cast<threadgroup V8*>(key_tile + col * pitch + feature) = data;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma.run(q_first, k_first, acc);
        mma.run(q_second, k_second, acc);
        if (d + depth < D) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // In Steel's fragment layout, lane bits 1 and 2 select the four rows
    // belonging to the same query/key. Apply ReLU before reducing heads.
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < accum_per_lane; ++i) {
        auto coord = acc.get_multidimensional_index(i);
        float value = max(acc[i], 0.0f);
        value += simd_shuffle_xor(value, 2);
        value += simd_shuffle_xor(value, 4);
        if ((coord[1] % heads) == 0) {
            const int q = q_base + (sg / 2) * (simd_rows / heads) + coord[1] / heads;
            const int block = block_base + (sg % 2) * simd_cols + coord[0];
            if (q < q_len && block < blocks)
                out[(size_t(b) * q_len + q) * blocks + block] = value * rsqrt(float(D));
        }
    }
"""


_TOPK_HEADER = r"""
#include <metal_stdlib>
using namespace metal;

inline uint qsa_score_rank(float value) {
    // Float-to-unsigned monotone mapping, sorting NaNs after numbers.
    uint bits = as_type<uint>(value == 0.0f ? 0.0f : value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0xffffffffu;
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}
"""

_TOPK_SOURCE = r"""
    constexpr int simds = THREADS / 32;
    int query_length = scores_shape[1];
    const size_t row = threadgroup_position_in_grid.y;
    int batch = row / query_length;
    int query = row % query_length;
    int lid = int(thread_index_in_simdgroup);
    int sg = int(simdgroup_index_in_threadgroup);
    int tid = sg * 32 + lid;
    int n = clamp(counts[row], 0, scores_shape[2]);
    auto out_row = out + row * K;
    if (n <= K) {
        for (int i = tid; i < K; i += THREADS) out_row[i] = i < n ? i : -1;
        return;
    }
    auto row_scores = scores + batch * scores_strides[0] + query * scores_strides[1];
    constexpr bool keep_ranks = RANK_CAPACITY != 0;
    constexpr int strips = keep_ranks ? (RANK_CAPACITY + THREADS - 1) / THREADS : 1;
    uint ranks[strips];
    if constexpr (keep_ranks) {
        #pragma clang loop unroll(full)
        for (int strip = 0; strip < strips; ++strip) {
            int index = strip * THREADS + tid;
            ranks[strip] = index < n ? qsa_score_rank(row_scores[index * scores_strides[2]]) : 0u;
        }
    }
    threadgroup atomic_uint hist[simds * 256];
    threadgroup uint merged[256];
    threadgroup uint threshold, rank, skip_ties;
    threadgroup uint prefix_ties[simds], prefix_picks[simds], ties, picks;
    if (tid == 0) {
        threshold = 0u;
        rank = K;
        skip_ties = 0u;
        ties = 0u;
        picks = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Find the cutoff score with four radix histograms. Only scores that
    // match the already selected prefix take part in the next pass.
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < simds * 256; i += THREADS)
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mask = shift == 24 ? 0u : ~0u << (shift + 8);
        uint prefix = threshold;
        if constexpr (keep_ranks) {
            #pragma clang loop unroll(full)
            for (int strip = 0; strip < strips; ++strip) {
                uint key = ranks[strip];
                bool valid = strip * THREADS + tid < n && (key & mask) == prefix;
                uint bucket = (key >> shift) & 255u;
                if constexpr (THREADS > 256) {
                    if (shift == 24) {
                        // Leading score bytes often coincide. Count a
                        // uniform SIMD span with one atomic instead of 32.
                        uint lo = simd_min(valid ? bucket : 256u);
                        uint hi = simd_max(valid ? bucket : 0u);
                        if (lo == hi) {
                            uint count = simd_sum(uint(valid));
                            if (lid == 0)
                                atomic_fetch_add_explicit(
                                    &hist[sg * 256 + lo], count, memory_order_relaxed);
                            valid = false;
                        }
                    }
                }
                if (valid) atomic_fetch_add_explicit(
                    &hist[sg * 256 + bucket], 1u, memory_order_relaxed);
            }
        } else {
            for (int i = tid; i < n; i += THREADS) {
                uint key = qsa_score_rank(row_scores[i * scores_strides[2]]);
                if ((key & mask) == prefix) {
                    uint bucket = (key >> shift) & 255u;
                    atomic_fetch_add_explicit(&hist[sg * 256 + bucket], 1u, memory_order_relaxed);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 256) {
            uint total = 0u;
            for (int i = 0; i < simds; ++i)
                total += atomic_load_explicit(&hist[i * 256 + tid], memory_order_relaxed);
            merged[tid] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            int high = 255 - lid * 8;
            uint group_total = 0u;
            for (int i = 0; i < 8; ++i) group_total += merged[high - i];
            uint earlier = simd_prefix_exclusive_sum(group_total);
            uint target = rank;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (earlier < target && target <= earlier + group_total) {
                for (int i = 0; i < 8; ++i) {
                    uint count = merged[high - i];
                    if (target <= earlier + count) {
                        threshold = prefix | (uint(high - i) << shift);
                        rank = target - earlier;
                        if (shift == 0) skip_ties = count - rank;
                        break;
                    }
                    earlier += count;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Stream over increasing block IDs. Prefix sums compact the winners
    // directly into sorted order. On an exact tie retain the newest blocks,
    // as taking the last K entries of a stable ascending argsort does.
    uint cutoff = threshold;
    if constexpr (keep_ranks) {
        // Ballots turn each 32-block span into two masks. Compact all the
        // spans with a pair of scans instead of synchronizing on every strip.
        constexpr int masks = strips * simds;
        constexpr int masks_per_thread = (masks + THREADS - 1) / THREADS;
        threadgroup uint greater_masks[masks], equal_masks[masks];
        #pragma clang loop unroll(full)
        for (int strip = 0; strip < strips; ++strip) {
            int index = strip * THREADS + tid;
            uint key = ranks[strip];
            uint g = static_cast<simd_vote::vote_t>(simd_ballot(index < n && key > cutoff));
            uint e = static_cast<simd_vote::vote_t>(simd_ballot(index < n && key == cutoff));
            if (lid == 0) {
                greater_masks[strip * simds + sg] = g;
                equal_masks[strip * simds + sg] = e;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint equal[masks_per_thread], greater[masks_per_thread];
        uint thread_ties = 0u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < masks_per_thread; ++i) {
            int span = tid * masks_per_thread + i;
            equal[i] = span < masks ? equal_masks[span] : 0u;
            greater[i] = span < masks ? greater_masks[span] : 0u;
            thread_ties += popcount(equal[i]);
        }
        uint tie_base = simd_prefix_exclusive_sum(thread_ties);
        uint simd_ties = simd_sum(thread_ties);
        if (lid == 0) prefix_ties[sg] = simd_ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < sg; ++i) tie_base += prefix_ties[i];

        uint thread_picks = 0u;
        #pragma clang loop unroll(full)
        for (int i = 0; i < masks_per_thread; ++i) {
            uint tie_count = popcount(equal[i]);
            uint remove = min(tie_count, skip_ties - min(skip_ties, tie_base));
            uint keep = equal[i];
            if (remove == tie_count) keep = 0u;
            else for (uint j = 0; j < remove; ++j) keep &= keep - 1u;
            greater[i] |= keep;
            tie_base += tie_count;
            thread_picks += popcount(greater[i]);
        }
        uint slot = simd_prefix_exclusive_sum(thread_picks);
        uint simd_picks = simd_sum(thread_picks);
        if (lid == 0) prefix_picks[sg] = simd_picks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = 0; i < sg; ++i) slot += prefix_picks[i];

        #pragma clang loop unroll(full)
        for (int i = 0; i < masks_per_thread; ++i) {
            uint bits = greater[i];
            int base = (tid * masks_per_thread + i) * 32;
            while (bits != 0u) {
                out_row[slot++] = base + int(ctz(bits));
                bits &= bits - 1u;
            }
        }
        return;
    }

    // Very long rows use streaming compaction to keep shared memory bounded.
    for (int base = 0; base < n; base += THREADS) {
        int index = base + tid;
        uint key = index < n ? qsa_score_rank(row_scores[index * scores_strides[2]]) : 0u;
        uint tie = index < n && key == cutoff ? 1u : 0u;
        uint local_tie = simd_prefix_exclusive_sum(tie);
        uint total_ties = simd_sum(tie);
        if (lid == 0) prefix_ties[sg] = total_ties;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tie_start = ties + local_tie;
        for (int i = 0; i < sg; ++i) tie_start += prefix_ties[i];
        uint pick = index < n && (key > cutoff || (tie && tie_start >= skip_ties)) ? 1u : 0u;
        uint local_pick = simd_prefix_exclusive_sum(pick);
        uint total_picks = simd_sum(pick);
        if (lid == 0) prefix_picks[sg] = total_picks;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint slot = picks + local_pick;
        for (int i = 0; i < sg; ++i) slot += prefix_picks[i];
        if (pick) out_row[slot] = index;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            for (int i = 0; i < simds; ++i) {
                ties += prefix_ties[i];
                picks += prefix_picks[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (picks == K) break;
    }
"""


def _metal_available():
    return mx.default_device() == mx.gpu and mx.metal.is_available()


def _nax_available():
    """Use the same OS and GPU availability gate as MLX's native NAX kernels."""
    return _metal_available() and getattr(mx.metal, "is_nax_available", lambda: False)()


@lru_cache(maxsize=None)
def _metal_kernel(name, inputs, outputs, source, header=""):
    return mx.fast.metal_kernel(
        name=f"qwen4_qsa_{name}",
        input_names=list(inputs),
        output_names=list(outputs),
        source=source,
        header=header,
        ensure_row_contiguous=False,
    )


def fuse_decode_index_blocks(
    cache, raw_keys, full_position_ids, left_padding, firsts, row_complete,
    width, ratio, norm, rotary, *, training=False,
):
    """Append a short FP8 block suffix using the standard fused MRoPE math."""
    if (
        getattr(cache, "indexer_kv_dtype", None) != "fp8"
        or training or norm.training
        or ratio != 4 or not 1 <= width <= 2
        or raw_keys.shape[-1] != 128
        or raw_keys.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or full_position_ids.ndim not in (2, 3)
        or not getattr(rotary, "fused_apply", False) or rotary.pairing != "half_split"
        or not 0 < rotary.dim <= 128 or rotary.dim % 2
        or any(pad < 0 for pad in getattr(cache, "left_padding_host", ()))
        or not _metal_available()
    ):
        return None
    multi = full_position_ids.ndim == 3
    positions = full_position_ids if multi else full_position_ids[None]
    batch = raw_keys.shape[0]
    kernel = _metal_kernel(
        "index_pool_fp8", ("keys", "positions", "left_padding", "firsts", "weight", "eps",
                           "inv_freq", "selector"),
        ("out",), _INDEX_POOL_FP8_SOURCE, _INDEX_POOL_FP8_HEADER,
    )
    blocks = kernel(
        inputs=[raw_keys, positions, left_padding, mx.array(firsts, dtype=mx.int32),
                norm.weight, norm.eps, rotary.inv_freq, rotary.position_selector],
        template=[("T", raw_keys.dtype), ("ROTARY_DIM", rotary.dim), ("MROPE", multi)],
        grid=(32, width, batch), threadgroup=(32, 1, 1),
        output_shapes=[(batch, 1, width, 128)], output_dtypes=[mx.uint8],
    )[0]
    if hasattr(cache, "index_block_counts"):
        return cache.store_index_blocks(blocks, ratio, firsts, row_complete, encoded=True)
    return cache.append_index_blocks(blocks, ratio, encoded=True)


@lru_cache(maxsize=2)
def _index_fp8_lut(packed):
    if not packed:
        return mx.array([0], dtype=mx.float32)
    # Finite E4M3 values, subnormals, signed zeros, and NaNs follow MLX's
    # own conversion exactly. Reuse the table across layers and requests.
    return mx.from_fp8(mx.arange(256, dtype=mx.int32).astype(mx.uint8), dtype=mx.float32)


def _index_nax_eligible(queries, keys):
    _, heads, _, dim = queries.shape
    return (
        heads == 4
        and dim % 64 == 0
        and queries.dtype in (mx.bfloat16, mx.float16)
        and (keys.dtype == mx.uint8 or queries.dtype == keys.dtype)
        and _nax_available()
    )


def score_index_blocks(queries, keys):
    """Score blocks in FP32, fusing the index-head reduction on Metal."""
    batch, heads, query_length, dim = queries.shape
    blocks = keys.shape[2]
    packed = keys.dtype == mx.uint8
    if not blocks or not query_length:
        return mx.zeros((batch, query_length, blocks), dtype=mx.float32)

    template = [("D", dim)]
    output_shapes = [(batch, query_length, blocks)]
    if (
        _metal_available()
        and query_length <= 4
        and 32 <= dim <= 256
        and dim % 32 == 0
        and heads <= 8
        and queries.dtype in (mx.bfloat16, mx.float16)
        and (packed or queries.dtype == keys.dtype)
    ):
        kernel = _metal_kernel(
            "index_scores", ("queries", "keys", "lut"), ("out",),
            _INDEX_SCORE_SOURCE, _INDEX_SCORE_HEADER,
        )
        return kernel(
            inputs=[queries, keys, _index_fp8_lut(packed)],
            template=[*template, ("T", queries.dtype), ("HEADS", heads), ("PACKED", packed)],
            grid=(((blocks + 15) // 16) * 256, batch, 1),
            threadgroup=(256, 1, 1),
            output_shapes=output_shapes,
            output_dtypes=[mx.float32],
        )[0]

    if _index_nax_eligible(queries, keys):
        kernel = _metal_kernel(
            "index_scores_nax", ("queries", "keys"), ("out",),
            _INDEX_NAX_SOURCE, _INDEX_NAX_HEADER,
        )
        return kernel(
            inputs=[queries, keys],
            template=[*template, ("T", queries.dtype), ("PACKED", packed)],
            grid=(((query_length + 15) // 16) * 128, (blocks + 127) // 128, batch),
            threadgroup=(128, 1, 1),
            output_shapes=output_shapes,
            output_dtypes=[mx.float32],
        )[0]

    keys = mx.from_fp8(keys, dtype=mx.float32) if packed else keys.astype(mx.float32)
    scores = queries.astype(mx.float32) @ keys.transpose(0, 1, 3, 2)
    return mx.sum(mx.maximum(scores, 0.0), axis=1) / dim**0.5


def select_index_blocks(scores, complete_counts, topk):
    """Select top-scoring visible blocks and emit IDs in ascending order."""
    batch, query_length, blocks = scores.shape
    if blocks <= topk:
        ids = mx.arange(topk, dtype=mx.int32)
        return mx.where(ids < mx.minimum(complete_counts[..., None], blocks), ids, -1)
    if _metal_available():
        kernel = _metal_kernel(
            "index_topk", ("scores", "counts"), ("out",), _TOPK_SOURCE, _TOPK_HEADER,
        )
        # Reuse a compiled pipeline as the cache grows by individual blocks.
        # The bucket only controls local rank storage, never the visible scores.
        rank_capacity = ((blocks + 2047) // 2048) * 2048 if blocks <= 16384 else 0
        threads = 512 if query_length <= 4 and rank_capacity else 256
        return kernel(
            inputs=[scores, mx.contiguous(complete_counts.astype(mx.int32))],
            template=[("RANK_CAPACITY", rank_capacity), ("THREADS", threads), ("K", topk)],
            grid=(threads, batch * query_length, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(batch, query_length, topk)],
            output_dtypes=[mx.int32],
        )[0]

    # Filter by the sorted rank so invisible blocks always lose, including
    # when a visible block actually scored -inf. Stable argsort favors newer
    # IDs at the cutoff, matching the Metal selector.
    ordered = mx.argsort(scores, axis=-1)
    ranks = mx.where(ordered < complete_counts[..., None], mx.arange(blocks), -1)
    picked = mx.argpartition(ranks, kth=-topk, axis=-1)[..., -topk:]
    selected = mx.take_along_axis(ordered, picked, axis=-1).astype(mx.int32)
    selected = mx.sort(mx.where(selected < complete_counts[..., None], selected, blocks))
    return mx.where(selected < blocks, selected, -1)


def rank_index_blocks(queries, keys, complete_counts, topk):
    """Score and select with at most 128 MiB of FP32 scores per query chunk."""
    batch, _, query_length, _ = queries.shape
    blocks = keys.shape[2]
    if blocks <= topk:
        ids = mx.arange(topk, dtype=mx.int32)
        return mx.where(ids < mx.minimum(complete_counts[..., None], blocks), ids, -1)

    nax = _index_nax_eligible(queries, keys)
    planes = 1 if nax else queries.shape[1]
    max_chunk = _INDEX_SCORE_BUDGET_BYTES // (batch * blocks * 4 * planes)
    if query_length <= max_chunk:
        return select_index_blocks(score_index_blocks(queries, keys), complete_counts, topk)

    # Submit each compact result so MLX can release its score graph and
    # throttle in-flight buffers. The concatenation depends on the submitted
    # results without waiting on the host after each chunk.
    alignment = 16 if nax and max_chunk >= 16 else 1
    chunk = max(1, max_chunk // alignment * alignment)
    selected = []
    for start in range(0, query_length, chunk):
        stop = start + chunk
        scores = score_index_blocks(queries[:, :, start:stop], keys)
        picks = select_index_blocks(scores, complete_counts[:, start:stop], topk)
        mx.async_eval(picks)
        selected.append(picks)
    return mx.concatenate(selected, axis=1)


def _kv_codes(kv):
    return kv[0] if isinstance(kv, (tuple, list)) and kv else kv


def select_qsa_execution_plan(
    queries, keys, values, block_indices, query_ends, *,
    block_size, causal, allow_sparse_decode=True,
):
    """Select one attention implementation without evaluating MLX arrays."""
    if not causal:
        return QSAExecutionPlan.DENSE_MASKED
    packed = isinstance(keys, (tuple, list))
    if packed != isinstance(values, (tuple, list)):
        return QSAExecutionPlan.DENSE_UNSUPPORTED
    k, v = _kv_codes(keys), _kv_codes(values)
    if (
        not all(isinstance(x, mx.array) for x in (queries, k, v, block_indices, query_ends))
        or queries.ndim != 4 or k.ndim != 4 or v.ndim != 4
        or block_indices.ndim != 3 or query_ends.ndim != 2
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED

    batch, heads, query_length, dim = queries.shape
    kv_heads = k.shape[1]
    if not kv_heads or not block_indices.shape[-1] or block_size <= 0:
        return QSAExecutionPlan.DENSE_SHORT_CONTEXT
    if query_length == 1 and not allow_sparse_decode and not packed:
        return QSAExecutionPlan.DENSE_DECODE
    if (
        not _metal_available()
        or queries.dtype not in (mx.bfloat16, mx.float16)
        or block_indices.shape[:2] != (batch, query_length)
        or query_ends.shape != (batch, query_length)
        or k.shape != v.shape or k.shape[0] != batch
        or heads % kv_heads != 0
        or heads // kv_heads > 8
        or dim % 32 != 0 or dim > 256
    ):
        return QSAExecutionPlan.DENSE_UNSUPPORTED
    if packed:
        if (
            len(keys) != 2 or len(values) != 2 or dim != 256
            or k.dtype != mx.uint32 or v.dtype != mx.uint32 or k.shape[-1] != dim // 8
            or any(
                not isinstance(scales, mx.array)
                or scales.dtype != mx.uint8
                or scales.shape != (*k.shape[:-1], dim // 16)
                for scales in (keys[1], values[1])
            )
        ):
            return QSAExecutionPlan.DENSE_UNSUPPORTED
    elif k.dtype != queries.dtype or v.dtype != queries.dtype or k.shape[-1] != dim:
        return QSAExecutionPlan.DENSE_UNSUPPORTED
    return QSAExecutionPlan.INDEXED_SPARSE_PREFILL


@lru_cache(maxsize=32)
def _attention_scalars(scale, batch):
    return mx.array([scale], dtype=mx.float32), mx.zeros((batch,), dtype=mx.int32)


def _prefill_pairs(block_indices, query_ends, left_padding, block_size):
    """Merge adjacent queries' blocks, preserving per-query membership."""
    batch, query_length, topk = block_indices.shape
    pairs = (query_length + 1) // 2
    kernel = _metal_kernel(
        "prefill_pair_blocks",
        ("block_indices", "query_ends", "left_padding"),
        ("union_blocks", "union_counts"),
        _PAIR_SOURCE,
        _PAIR_HEADER,
    )
    return kernel(
        inputs=[block_indices, query_ends, left_padding],
        template=[("BLOCK", block_size), ("TOPK", topk)],
        grid=(256, batch * pairs, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch * pairs, 2 * (topk + 1)), (batch * pairs,)],
        output_dtypes=[mx.int32, mx.int32],
    )


def _nvfp4_prefill_capacity(keys, queries, topk, block_size):
    """Limit the combined transient K and V allocation across the batch."""
    batch, heads, key_length, _ = keys.shape
    max_unique = min((key_length + block_size - 1) // block_size, queries.shape[2] * (topk + 1))
    bytes_per_block = batch * heads * block_size * queries.shape[-1] * queries.itemsize * 2
    capacity = min(max_unique, _NVFP4_PREFILL_SCRATCH_BYTES // bytes_per_block)
    return capacity, capacity < max_unique


def _prefill_nvfp4_membership(packed_keys, block_indices, query_ends, left_padding, block_size):
    batch, query_length, topk = block_indices.shape
    key_length = packed_keys.shape[2]
    blocks = (key_length + block_size - 1) // block_size
    words = (blocks + 31) // 32
    if words <= 512:
        shards = min(256, (query_length + 7) // 8)
        mark_source = _NVFP4_MARK_LOCAL_SOURCE
        mark_grid, mark_threads, init_value = (256 * shards, batch, 1), 256, None
    else:
        shards = min(64, (query_length + 7) // 8)
        mark_source = _NVFP4_MARK_SOURCE
        mark_grid, mark_threads, init_value = (((topk + 32) // 32) * 32, batch * query_length, 1), 128, 0
    mark = _metal_kernel(
        "nvfp4_mark_blocks", ("packed_keys", "block_indices", "query_ends", "left_padding"),
        ("marks",), mark_source, _NVFP4_MARK_HEADER,
    )
    (marks,) = mark(
        inputs=[packed_keys, block_indices, query_ends, left_padding],
        template=[("BLOCK", block_size), ("TOPK", topk)], init_value=init_value,
        grid=mark_grid, threadgroup=(mark_threads, 1, 1),
        output_shapes=[(batch, shards, words)], output_dtypes=[mx.uint32],
    )
    reduce_marks = _metal_kernel(
        "nvfp4_reduce_marks", ("marks",), ("masks", "counts"), _NVFP4_MASK_SOURCE,
    )
    masks, counts = reduce_marks(
        inputs=[marks], grid=(((words + 31) // 32) * 256, batch, 1), threadgroup=(256, 1, 1),
        output_shapes=[(batch, words)] * 2, output_dtypes=[mx.uint32, mx.int32],
    )
    return masks, mx.cumsum(counts, axis=-1)


def _prefill_nvfp4_scratch(
    packed_keys, packed_values, k_scales, v_scales, block_indices, query_ends,
    left_padding, union_blocks, union_counts, dtype, block_size, capacity, can_overflow,
):
    """Materialize each selected block once, keeping causal visibility in pair tags."""
    batch, heads, key_length, _ = packed_keys.shape
    blocks = (key_length + block_size - 1) // block_size
    masks, offsets = _prefill_nvfp4_membership(
        packed_keys, block_indices, query_ends, left_padding, block_size,
    )
    capacity_value = mx.array([capacity], dtype=mx.int32)
    template = [("BLOCK", block_size), ("CAN_OVERFLOW", can_overflow)]
    unpack = _metal_kernel(
        "nvfp4_unpack_unique", ("packed_keys", "packed_values", "k_scales", "v_scales",
                                 "left_padding", "masks", "offsets", "capacity_blocks"),
        ("keys", "values"), _NVFP4_UNPACK_SOURCE, _NVFP4_COMPACT_HEADER,
    )
    keys, values = unpack(
        inputs=[packed_keys, packed_values, k_scales, v_scales, left_padding,
                masks, offsets, capacity_value],
        template=template + [("KV_HEADS", heads)],
        grid=(blocks * block_size * 16, batch * heads, 1), threadgroup=(256, 1, 1),
        output_shapes=[(batch, heads, capacity * block_size, 256)] * 2,
        output_dtypes=[dtype, dtype],
    )
    remap = _metal_kernel(
        "nvfp4_remap_pairs", ("packed_keys", "union_blocks", "union_counts", "query_ends",
                              "left_padding", "masks", "offsets", "capacity_blocks"),
        ("remapped_blocks",), _NVFP4_REMAP_SOURCE, _NVFP4_COMPACT_HEADER,
    )
    (remapped_blocks,) = remap(
        inputs=[packed_keys, union_blocks, union_counts, query_ends, left_padding,
                masks, offsets, capacity_value],
        template=template,
        grid=(union_blocks.shape[1], union_blocks.shape[0], 1), threadgroup=(128, 1, 1),
        output_shapes=[union_blocks.shape], output_dtypes=[mx.int32],
    )
    return keys, values, remapped_blocks, offsets


def _prefill_wide_groups(remapped_blocks, union_counts, offsets, query_length, capacity):
    """Bucket compact block tags for the existing compact-planner checks."""
    groups = offsets.shape[0] * ((query_length + 7) // 8)
    width = 4 * remapped_blocks.shape[1]
    block_capacity = min(_NVFP4_PREFILL_WIDE_MAX_BLOCKS, 1 << (capacity - 1).bit_length())
    kernel = _metal_kernel(
        "nvfp4_compact_wide_plan",
        ("remapped_blocks", "union_counts", "offsets", "query_length"),
        ("packed_tags", "cuts"), _NVFP4_COMPACT_WIDE_PLAN_SOURCE, _NVFP4_WIDE_PLAN_HEADER,
    )
    return kernel(
        inputs=[remapped_blocks, union_counts, offsets, mx.array([query_length], dtype=mx.int32)],
        template=[("BLOCK_CAPACITY", block_capacity)],
        grid=(512, groups, 1), threadgroup=(512, 1, 1),
        output_shapes=[(groups, width), (groups, 16)], output_dtypes=[mx.uint64, mx.int32],
    )


def _prefill_direct_groups(
    block_indices, query_ends, left_padding, key_length, compact=None,
):
    """Bucket physical or compact KV blocks by the query pairs that consume them."""
    batch, query_length, topk = block_indices.shape
    groups = batch * ((query_length + 7) // 8)
    capacity = compact[2] if compact else (key_length + 3) // 4
    masks, offsets = compact[:2] if compact else (left_padding[:, None],) * 2
    capacity_blocks = mx.array([capacity], dtype=mx.int32)
    # Bucket nearby cache sizes into the same pipeline.
    planner_limit = (
        _NVFP4_PREFILL_WIDE_MAX_BLOCKS if capacity <= _NVFP4_PREFILL_WIDE_MAX_BLOCKS
        else _NVFP4_PREFILL_DIRECT_MAX_BLOCKS
    )
    block_capacity = min(planner_limit, 1 << (capacity - 1).bit_length())
    kernel = _metal_kernel(
        "nvfp4_wide_plan", ("block_indices", "query_ends", "left_padding", "key_length",
                            "masks", "offsets", "capacity_blocks"),
        ("packed_tags", "cuts"), _NVFP4_WIDE_PLAN_SOURCE, _NVFP4_WIDE_PLAN_HEADER,
    )
    return kernel(
        inputs=[block_indices, query_ends, left_padding, mx.array([key_length], dtype=mx.int32),
                masks, offsets, capacity_blocks],
        template=[
            ("BLOCK_CAPACITY", block_capacity), ("TOPK", topk), ("COMPACT", compact is not None),
            ("PACKED_MEMBERSHIP", compact is None and capacity > 2048),
        ],
        grid=(512, groups, 1), threadgroup=(512, 1, 1),
        output_shapes=[(groups, 8 * (topk + 1)), (groups, 15)], output_dtypes=[mx.uint64, mx.int32],
    )


def _prefill_nvfp4_dequantize_padded(keys, values, k_scales, v_scales, left_padding, dtype, compact):
    batch, heads, key_length, _ = keys.shape
    masks, offsets, capacity = compact if compact else (left_padding[:, None], left_padding[:, None], 0)
    length = (capacity * 4 if compact else key_length) + 1
    unpack = _metal_kernel(
        "nvfp4_unpack_unique_padded" if compact else "nvfp4_unpack_padded",
        ("packed_keys", "packed_values", "k_scales", "v_scales", "left_padding",
         "masks", "offsets", "capacity_blocks"),
        ("keys", "values", "nan_groups"), _NVFP4_PADDED_DEQ_SOURCE, _NVFP4_COMPACT_HEADER,
    )
    keys, values, nan_groups = unpack(
        inputs=[keys, values, k_scales, v_scales, left_padding, masks, offsets,
                mx.array([capacity], dtype=mx.int32)],
        template=[("T", dtype), ("KV_HEADS", heads), ("COMPACT", compact is not None)],
        grid=(((length + 1) // 2) * 32, batch * heads, 1), threadgroup=(256, 1, 1),
        output_shapes=[(batch, heads, length, 256)] * 2 + [(batch, heads, length)],
        output_dtypes=[dtype, dtype, mx.uint16],
    )
    # Reduce only the small masks, so the dequant dispatch need not clear
    # the K/V allocations just to initialize an atomic flag.
    return keys, values, nan_groups, mx.max(nan_groups).reshape(1)


def _qsa_wide_prefill(
    queries, keys, values, k_scales, v_scales, block_indices, query_ends, left_padding,
    scale, template, capacity, can_overflow, gate,
):
    key_length = keys.shape[2]
    compact = None
    if capacity:
        masks, offsets = _prefill_nvfp4_membership(keys, block_indices, query_ends, left_padding, 4)
        compact = (masks, offsets, capacity)
    else:
        offsets = left_padding[:, None]
    tags, cuts = _prefill_direct_groups(block_indices, query_ends, left_padding, key_length, compact)
    dkeys, dvalues, nan_groups, has_nan = _prefill_nvfp4_dequantize_padded(
        keys, values, k_scales, v_scales, left_padding, queries.dtype, compact,
    )
    names = ("queries", "keys", "values", "nan_groups", "has_nan", "left_padding",
             "plan_tags", "plan_cuts", "scale", "offsets")
    inputs = [queries, dkeys, dvalues, nan_groups, has_nan, left_padding, tags, cuts, scale, offsets]
    if gate is None:
        prefill = _metal_kernel(
            "prefill_nax_wide", names, ("out",), _PREFILL_WIDE_SOURCE, _PREFILL_WIDE_HEADER,
        )
    else:
        prefill = _metal_kernel(
            "prefill_nax_wide_gated", (*names, "gate"), ("out",),
            _PREFILL_WIDE_GATED_SOURCE, _PREFILL_WIDE_GATED_HEADER,
        )
        inputs.append(gate)
    wide = prefill(
        inputs=inputs,
        template=template + [("COMPACT", compact is not None), ("CHECK_OVERFLOW", can_overflow)],
        grid=(256, tags.shape[0], keys.shape[1]), threadgroup=(256, 1, 1),
        output_shapes=[queries.shape], output_dtypes=[queries.dtype],
    )[0]
    if not can_overflow:
        return wide

    # Extremely diverse selections can exceed the bounded compact allocation.
    # Dispatch the packed pair kernel only for those batch rows.
    batch, _, query_length, _ = queries.shape
    union_blocks, union_counts = _prefill_pairs(block_indices, query_ends, left_padding, 4)
    guard = r"""
        const size_t batch_row = threadgroup_position_in_grid.y
            / (size_t((queries_shape[2] + 1) / 2) * KV_HEADS);
        if (offsets[(batch_row + 1) * offsets_shape[1] - 1] <= capacity_blocks[0])
            return;
    """
    fallback = _metal_kernel(
        "prefill_nax_wide_overflow",
        ("queries", "keys", "values", "k_scales", "v_scales", "query_ends", "left_padding",
         "scale", "union_blocks", "union_counts", "offsets", "capacity_blocks"),
        ("out",), guard + _PREFILL_NAX_SOURCE, _PREFILL_NAX_HEADER,
    )
    packed = fallback(
        inputs=[queries, keys, values, k_scales, v_scales, query_ends, left_padding, scale,
                union_blocks, union_counts, offsets, mx.array([capacity], dtype=mx.int32)],
        template=template + [("HALF_PV", False)],
        grid=(256, batch * keys.shape[1] * ((query_length + 1) // 2), 1), threadgroup=(256, 1, 1),
        output_shapes=[queries.shape], output_dtypes=[queries.dtype],
    )[0]
    return mx.where((offsets[:, -1] > capacity)[:, None, None, None],
                    _apply_qsa_gate(packed, gate), wide)


def _qsa_nax_prefill(queries, keys, values, k_scales, v_scales, block_indices,
                     query_ends, left_padding, scale, template, packed, block_size, gate=None):
    batch, _, query_length, _ = queries.shape
    topk = block_indices.shape[-1]
    if packed and query_length >= _NVFP4_PREFILL_MIN_QUERIES and topk >= 32:
        capacity, can_overflow = 0, False
        key_length = keys.shape[2]
        bytes_per_token = batch * keys.shape[1] * queries.shape[-1] * queries.itemsize * 2
        pad_budget = _NVFP4_PREFILL_SCRATCH_BYTES // bytes_per_token - 1
        full = (
            key_length <= _NVFP4_PREFILL_DIRECT_MAX_BLOCKS * block_size
            and batch * keys.shape[1] * key_length <= _NVFP4_PREFILL_FULL_UNPACK_ROWS
        )
        if not full:
            max_unique = min((key_length + 3) // 4, query_length * (topk + 1))
            capacity = min(max_unique, _NVFP4_PREFILL_WIDE_MAX_BLOCKS, pad_budget // 4)
            can_overflow = capacity < max_unique
        if full or capacity > 0:
            fuse_gate = query_length > 32 and gate is not None and gate.dtype == queries.dtype
            out = _qsa_wide_prefill(
                queries, keys, values, k_scales, v_scales, block_indices, query_ends, left_padding,
                scale, template, capacity, can_overflow, gate if fuse_gate else None,
            )
            return out if fuse_gate else _apply_qsa_gate(out, gate)
    pairs = (query_length + 1) // 2
    union_blocks, union_counts = _prefill_pairs(block_indices, query_ends, left_padding, block_size)
    inputs = [queries, keys, values, k_scales, v_scales, query_ends, left_padding, scale,
              union_blocks, union_counts]
    names = ("queries", "keys", "values", "k_scales", "v_scales", "query_ends", "left_padding",
             "scale", "union_blocks", "union_counts")
    kernel_name, source = "prefill_nax", _PREFILL_NAX_SOURCE
    capacity, can_overflow = 0, False
    if packed and query_length >= _NVFP4_PREFILL_MIN_QUERIES:
        capacity, can_overflow = _nvfp4_prefill_capacity(keys, queries, block_indices.shape[-1], block_size)
    if capacity:
        ckeys, cvalues, remapped, offsets = _prefill_nvfp4_scratch(
            keys, values, k_scales, v_scales, block_indices, query_ends, left_padding,
            union_blocks, union_counts, queries.dtype, block_size, capacity, can_overflow,
        )
        inputs = [queries, ckeys, cvalues, query_ends, left_padding, scale, union_counts, remapped]
        names = ("queries", "keys", "values", "query_ends", "left_padding", "scale",
                 "union_counts", "remapped_blocks")
        kernel_name, source = "prefill_nax_compact", _PREFILL_NAX_ROW
        if can_overflow:
            source += _PREFILL_COMPACT_OVERFLOW
            names += ("packed_keys", "packed_values", "k_scales", "v_scales", "union_blocks", "offsets")
            inputs += [keys, values, k_scales, v_scales, union_blocks, offsets]
        source += _PREFILL_COMPACT_RUN

    half_pv = packed and block_indices.shape[-1] <= 16
    prefill = _metal_kernel(kernel_name, names, ("out",), source, _PREFILL_NAX_HEADER)
    out = prefill(
        inputs=inputs, template=template + [("HALF_PV", half_pv)],
        grid=(256, batch * keys.shape[1] * pairs, 1), threadgroup=(256, 1, 1),
        output_shapes=[queries.shape], output_dtypes=[queries.dtype],
    )[0]
    return _apply_qsa_gate(out, gate)


def _unpruned_prefill(queries, keys, values, query_ends, left_padding, scale):
    """Use native SDPA when every complete block fits the indexer's budget."""
    if isinstance(keys, (tuple, list)):
        keys, values = (
            mx.dequantize(
                *pair, group_size=16, bits=4, mode="nvfp4", dtype=queries.dtype
            )
            for pair in (keys, values)
        )
    positions = mx.arange(keys.shape[2], dtype=mx.int32)
    mask = (positions < query_ends[..., None]) & (
        positions >= left_padding[:, None, None]
    )
    output = mx.fast.scaled_dot_product_attention(
        queries, keys, values, scale=scale, mask=mask[:, None]
    )
    return mx.where(
        (query_ends > left_padding[:, None])[:, None, :, None], output, 0
    )


def _decode_splits(visible_block_limit, batch, heads):
    # Keep a few blocks per SIMD group when there are few independent heads,
    # and amortize the combine work when the batch already fills the GPU.
    blocks_per_split = min(32, max(4, (batch * heads + 7) // 8))
    budget = max(1, min(32, visible_block_limit // blocks_per_split))
    return 1 << (budget.bit_length() - 1), blocks_per_split


def _qsa_head_gate(gate, queries):
    if gate is None:
        return None
    batch, heads, length, dim = queries.shape
    if gate.shape == (batch, length, heads * dim):
        return gate.reshape(batch, length, heads, dim).transpose(0, 2, 1, 3)
    if gate.shape != queries.shape:
        raise ValueError("QSA gate must have shape (B, T, H * D) or (B, H, T, D)")
    return gate


@partial(mx.compile, shapeless=True)
def _multiply_qsa_gate(output, gate):
    return output * mx.sigmoid(gate)


def _apply_qsa_gate(output, gate):
    return output if gate is None else _multiply_qsa_gate(output, gate)


def qsa_sparse_attention(
    queries, keys, values, block_indices, query_ends, *, scale, block_size,
    left_padding=None, allow_sparse_decode=True, gate=None, _plan=None,
):
    """Attend to sorted selected blocks and the open causal tail using strided KV."""
    plan = _plan or select_qsa_execution_plan(
        queries, keys, values, block_indices, query_ends, block_size=block_size,
        causal=True, allow_sparse_decode=allow_sparse_decode,
    )
    if plan is not QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(f"The indexed QSA kernel cannot run plan {plan.value}.")

    gate = _qsa_head_gate(gate, queries)
    batch, heads, query_length, dim = queries.shape
    topk = block_indices.shape[-1]
    scale_array, zero_padding = _attention_scalars(float(scale), batch)
    left_padding = zero_padding if left_padding is None else left_padding
    if query_length > 4 and _kv_codes(keys).shape[2] < (topk + 1) * block_size:
        # The first chunk needs full causal attention. Native SDPA avoids
        # sparse staging. NVFP4 materializes only this bounded short prefix.
        return _apply_qsa_gate(
            _unpruned_prefill(queries, keys, values, query_ends, left_padding, scale), gate
        )

    packed = isinstance(keys, (tuple, list))
    if packed:
        (keys, k_scales), (values, v_scales) = keys, values
    else:
        # The unreachable FP4 branch still names these stride arguments.
        k_scales, v_scales = keys, values
    kv_heads = keys.shape[1]
    group = heads // kv_heads
    rows = batch * kv_heads * query_length
    inputs = [
        queries, keys, values, k_scales, v_scales,
        mx.contiguous(block_indices.astype(mx.int32)),
        mx.contiguous(query_ends.astype(mx.int32)),
        mx.contiguous(left_padding.astype(mx.int32)), scale_array,
    ]
    names = (
        "queries", "keys", "values", "k_scales", "v_scales",
        "block_indices", "query_ends", "left_padding", "scale",
    )
    common = [
        ("T", queries.dtype), ("D", dim), ("KV_HEADS", kv_heads), ("GROUP", group),
    ]
    template = common + [
        ("BLOCK", block_size), ("TOPK", topk), ("PACKED", packed),
    ]
    if query_length > 4 and group == 8:
        if dim == 256 and block_size == 4 and _nax_available():
            return _qsa_nax_prefill(*inputs, template, packed, block_size, gate)
        prefill = _metal_kernel(
            "prefill_mma", names, ("out",), _PREFILL_SOURCE, _PREFILL_HEADER,
        )
        out = prefill(
            inputs=inputs, template=template, grid=(64, rows, 1),
            threadgroup=(64, 1, 1), output_shapes=[queries.shape],
            output_dtypes=[queries.dtype],
        )[0]
        return _apply_qsa_gate(out, gate)

    max_blocks = min(topk + 1, (keys.shape[2] + block_size - 1) // block_size)
    splits, blocks_per_split = _decode_splits(max_blocks, batch, heads)
    decode_template = template + [("SPLITS", splits), ("BLOCKS_PER_SPLIT", blocks_per_split)]
    decode_threads = 32 * group
    if splits == 1:
        direct = _metal_kernel(
            "decode_direct", names, ("out",),
            _DECODE_SOURCE + _DECODE_DIRECT_OUTPUT, _DECODE_HEADER,
        )
        out = direct(
            inputs=inputs, template=decode_template,
            grid=(decode_threads, rows, 1), threadgroup=(decode_threads, 1, 1),
            output_shapes=[queries.shape], output_dtypes=[queries.dtype],
        )[0]
        return _apply_qsa_gate(out, gate)
    partial = _metal_kernel(
        "decode_split", names, ("partial", "stats"),
        _DECODE_SOURCE + _DECODE_PARTIAL_OUTPUT, _DECODE_HEADER,
    )
    combine = _metal_kernel(
        "decode_combine", ("partial", "stats", "queries"), ("out",), _COMBINE_SOURCE,
    )
    parts = partial(
        inputs=inputs,
        template=decode_template,
        grid=(decode_threads * splits, rows, 1), threadgroup=(decode_threads, 1, 1),
        output_shapes=[(rows * group, splits, dim), (rows * group, splits, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    out = combine(
        inputs=[*parts, queries], template=common + [("SPLITS", splits)],
        grid=(dim, rows * group, 1), threadgroup=(min(dim, 64), 1, 1),
        output_shapes=[queries.shape], output_dtypes=[queries.dtype],
    )[0]
    return _apply_qsa_gate(out, gate)


def dispatch_qsa_attention(
    queries, keys, values, block_indices, query_ends, *, cache, scale, block_size,
    causal, mask, mask_factory, left_padding=None, allow_sparse_decode=True, gate=None,
):
    """Dispatch to native indexed attention or the masked SDPA fallback."""
    plan = select_qsa_execution_plan(
        queries, keys, values, block_indices, query_ends, block_size=block_size,
        causal=causal, allow_sparse_decode=allow_sparse_decode,
    )
    if plan is QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        return qsa_sparse_attention(
            queries, keys, values, block_indices, query_ends, scale=scale,
            block_size=block_size, left_padding=left_padding, gate=gate, _plan=plan,
        )
    if mask is None:
        mask = mask_factory()
    out = scaled_dot_product_attention(
        queries, keys, values, cache=cache, scale=scale, mask=mask,
    )
    return _apply_qsa_gate(out, _qsa_head_gate(gate, queries))
