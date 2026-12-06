"""Strided, GQA-head-shared Metal kernels for Qwen Sparse Attention."""

from enum import Enum
from functools import lru_cache

import mlx.core as mx

from ..base import scaled_dot_product_attention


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
    const int row = int(threadgroup_position_in_grid.y);
    const int q_len = queries_shape[2];
    const int q = row % q_len;
    const int hkv = (row / q_len) % KV_HEADS;
    const int b = row / (q_len * KV_HEADS);
    const int hq = hkv * GROUP;
    const int left = int(left_padding[b]);
    const int end = min(int(query_ends[b * q_len + q]), keys_shape[2]);
    const int visible = max(0, end - left);
    const int complete = visible / BLOCK;
    const int selected = min(complete, TOPK) * BLOCK;
    const int tokens = selected + visible % BLOCK;
    auto blocks = block_indices + (b * q_len + q) * TOPK;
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

    const auto qv = qsa_decode_vector<T, chunk>(q_ptr, queries_strides[3], q_vector);
    qsa_octet acc = {float4(0), float4(0)};

    // Eight SIMD groups own eight heads. They traverse the same block range
    // independently, with coincident KV addresses served by the GPU caches.
    // Partition only by the row's visible token count, independent of q_len.
    float maximum = -INFINITY;
    float sum = 0.0f;
    const int block_count = (tokens + BLOCK - 1) / BLOCK;
    const int blocks_per_split = (block_count + SPLITS - 1) / SPLITS;
    const int first_block = split * blocks_per_split;
    const int stop_block = min(first_block + blocks_per_split, block_count);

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
            const float decay = fast::exp(maximum - hi);
            const float4 p = fast::exp(logits - float4(hi));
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

    const int slot = (row * GROUP + head) * SPLITS + split;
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

_COMBINE_SOURCE = r"""
    const int row_head = int(threadgroup_position_in_grid.y);
    const int d = int(thread_position_in_grid.x);
    const int lane = int(thread_index_in_simdgroup);
    const int row = row_head / GROUP;
    const int q_len = queries_shape[2];
    const int q = row % q_len;
    const int h = (row / q_len) % KV_HEADS * GROUP + row_head % GROUP;
    const int b = row / (KV_HEADS * q_len);
    const int split_base = row_head * SPLITS;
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
    out[((b * KV_HEADS * GROUP + h) * q_len + q) * D + d] =
        T(l > 0.0f ? (lo + high) / l : 0.0f);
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
        out[((b * KV_HEADS * 8 + hq + head) * Q_LEN + q) * D + i % D] =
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
    constexpr int PAIRS = (Q_LEN + 1) / 2, WIDTH = 2 * (TOPK + 1);
    constexpr int CHUNKS = (WIDTH + 31) / 32;
    const int pair = int(threadgroup_position_in_grid.y);
    const int lane = int(thread_index_in_simdgroup);
    const int sg = int(simdgroup_index_in_threadgroup);
    const int tid = int(thread_index_in_threadgroup);
    const int b = pair / PAIRS, q = (pair % PAIRS) * 2;
    const int left = left_padding[b];
    const int vis0 = max(0, query_ends[b * Q_LEN + q] - left);
    const int vis1 = q + 1 < Q_LEN ? max(0, query_ends[b * Q_LEN + q + 1] - left) : 0;
    const int complete0 = vis0 / BLOCK, complete1 = vis1 / BLOCK;
    const int n0 = min(complete0, TOPK) + int(vis0 % BLOCK != 0);
    const int n1 = min(complete1, TOPK) + int(vis1 % BLOCK != 0);
    auto a = block_indices + (b * Q_LEN + q) * TOPK;
    auto c = a + (q + 1 < Q_LEN ? TOPK : 0);
    auto dst = union_blocks + pair * WIDTH;

    // An unpruned pair has an implicit contiguous list. An empty row also
    // needs no merge, including the last row of an odd-sized chunk.
    if (n0 == 0 || n1 == 0 || (complete0 <= TOPK && complete1 <= TOPK)) {
        int count = max(n0, n1);
        for (int i = tid; i < count; i += 256) {
            int block = n0 == 0 ? qsa_pair_block(c, i, complete1, TOPK)
                      : n1 == 0 ? qsa_pair_block(a, i, complete0, TOPK) : i;
            dst[i] = (block << 4) | int(i < n0) | (int(i < n1) << 1);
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
        ranked[i + pos] = (block << 4) | (both ? 3 : 1);
    }
    for (int i = tid; i < n1; i += 256) {
        int block = qsa_pair_block(c, i, complete1, TOPK);
        int pos = qsa_pair_lower_bound(a, n0, complete0, TOPK, block, i);
        bool both = pos < n0 && qsa_pair_block(a, pos, complete0, TOPK) == block;
        ranked[i + pos + int(both)] = both ? -1 : (block << 4) | 2;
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

_PREFILL_NAX_HEADER = _FP4_ATTENTION_HEADER + r"""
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

template <int PACKS, typename Operand>
inline bool qsa_nax_shares_fp4(const thread Operand& operand, ushort lane) {
    // In the M5 16x16 fragment, lane bit 0 chooses the low/high half
    // of a code word and bit 3 chooses the word within a scale group.
    // Check the actual cooperative layout before using those broadcasts.
    bool valid = true;
    #pragma clang loop unroll(full)
    for (ushort pack = 0; pack < PACKS; ++pack) {
        auto coord = operand.get_multidimensional_index(pack * 4);
        ushort word_lane = lane & ~1u, scale_lane = lane & ~9u;
        int word = coord[0] / 8, scale = coord[0] / 16;
        int shared_word = simd_shuffle(word, word_lane);
        int shared_scale = simd_shuffle(scale, scale_lane);
        int shared_row = simd_shuffle(coord[1], scale_lane);
        valid &= (word == shared_word) & (scale == shared_scale) & (coord[1] == shared_row);
    }
    return simd_all(valid);
}

template <typename T, bool PACKED, typename K, typename S>
inline vec<T, 4> qsa_nax_fetch4(K keys, const constant int64_t* strides,
                               S scales, const constant int64_t* scale_strides,
                               int b, int hkv, int pos, int dim, bool share, ushort lane) {
    (void)share;
    (void)lane;
    if constexpr (PACKED) {
        if (pos < 0) return vec<T, 4>(0);
        uint word = keys[qsa_row(strides, b, hkv, pos) + (dim / 8) * strides[3]];
        half scale = qsa_e4m3_half(
            scales[qsa_row(scale_strides, b, hkv, pos) + (dim / 16) * scale_strides[3]]);
        return vec<T, 4>(qsa_fp4_unpack4(word >> (uint(dim & 4) * 4u), scale));
    } else {
        return pos < 0 ? vec<T, 4>(0)
                       : qsa_nax_plain4(keys, qsa_row(strides, b, hkv, pos), dim, strides[3]);
    }
}

template <int BLOCK, typename I>
inline int qsa_nax_position(I tags, int token, int tokens, int left, int key_length) {
    if (token >= tokens) return -1;
    int pos = left + (tags[token / BLOCK] >> 4) * BLOCK + token % BLOCK;
    return pos < key_length ? pos : -1;
}

template <typename T, int D, int Q_LEN, int KV_HEADS, int BLOCK, bool PACKED,
          typename QP, typename KP, typename VP, typename KS, typename VS, typename I, typename E>
__attribute__((always_inline)) inline void qsa_nax_prefill(
    QP queries, const constant int64_t* query_strides,
    KP keys, const constant int64_t* key_strides,
    VP values, const constant int64_t* value_strides,
    KS k_scales, const constant int64_t* k_scale_strides,
    VS v_scales, const constant int64_t* v_scale_strides,
    I tags, E ends, device T* out,
    threadgroup float* scores, threadgroup T* prob, threadgroup float* decay,
    threadgroup float* sums, threadgroup int* positions, threadgroup int* members,
    int b, int hkv, int q, int left, int key_length, int tokens,
    float scale, int sg, int tid
) {
    constexpr int ROWS = 16, TILE = 64, PITCH = TILE + 8, K_STEP = 32, THREADS = 256;
    constexpr int LANES_PER_ROW = THREADS / ROWS;
    // Aligned tensor operations distribute each complete fragment over 32 lanes.
    constexpr int QK_RESULT = (16 * 16) / 32;
    constexpr int QK_OPERAND = (16 * K_STEP) / 32;
    constexpr int PV_OPERAND = (K_STEP * 32) / 32;
    constexpr int PV_RESULT = (ROWS * 32) / 32;
    constexpr auto mode = matmul2d_descriptor::mode::multiply_accumulate;
    constexpr auto qk_desc = matmul2d_descriptor(16, 16, K_STEP, false, true, true, mode);
    constexpr auto pv_desc = matmul2d_descriptor(ROWS, 32, K_STEP, false, false, true, mode);
    matmul2d<qk_desc, execution_simdgroup> qk_op;
    matmul2d<pv_desc, execution_simdgroup> pv_op;

    const int n = (sg % 4) * 16;
    const int depth = (sg / 4) * (D / 2);
    const int depth_end = depth + D / 2;
    const int output_col = sg * 32;
    const int h0 = hkv * 8;
    const int head = tid / LANES_PER_ROW;
    const int sublane = tid % LANES_PER_ROW;
    const ushort lane = ushort(tid % 32);
    const int qi = q + head / 8;
    const int end = qi < Q_LEN ? ends[b * Q_LEN + qi] : left;
    const int row_bit = 1 << (head / 8);

    auto a = qk_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto k = qk_op.template get_right_input_cooperative_tensor<T, T, float>();
    auto s = qk_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(a)>, metal::remove_addrspace_t<decltype(k)>, float>();
    auto p = pv_op.template get_left_input_cooperative_tensor<T, T, float>();
    auto v = pv_op.template get_right_input_cooperative_tensor<T, T, float>();
    auto output = pv_op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(p)>, metal::remove_addrspace_t<decltype(v)>, float>();
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < PV_RESULT; ++e) output[e] = 0.0f;

    bool share_k = false, share_v = false;
    if constexpr (PACKED) {
        share_k = qsa_nax_shares_fp4<QK_OPERAND / 4>(k, lane);
        share_v = qsa_nax_shares_fp4<PV_OPERAND / 4>(v, lane);
    }
    int4 key_dims, key_rows;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < QK_OPERAND / 4; ++i) {
        auto coord = k.get_multidimensional_index(i * 4);
        key_dims[i] = coord[0];
        key_rows[i] = n + coord[1];
    }

    float row_max = -INFINITY;
    float row_sum = 0.0f;
    if (sublane == 0) sums[head] = 0.0f;

    for (int start = 0; start < tokens; start += TILE) {
        if (tid < TILE) {
            int token = start + tid;
            int pos = qsa_nax_position<BLOCK>(tags, token, tokens, left, key_length);
            positions[tid] = pos;
            members[tid] = pos >= 0 ? tags[token / BLOCK] & 15 : 0;
        }

        {
            // The eight SIMD groups split QK across four token panels
            // and two depth slices.
            // Position IDs for the NAX K operand are read into registers,
            // while the shared positions above are for the later PV stage.
            int4 key_positions;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < QK_OPERAND / 4; ++i)
                key_positions[i] = qsa_nax_position<BLOCK>(
                    tags, start + key_rows[i], tokens, left, key_length);
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < QK_RESULT; ++e) s[e] = 0.0f;
            #pragma clang loop unroll(disable)
            for (int d = depth; d < depth_end; d += K_STEP) {
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < QK_OPERAND; e += 4) {
                    auto coord = a.get_multidimensional_index(e);
                    int h = coord[1], q_row = q + h / 8;
                    auto data = q_row < Q_LEN
                        ? qsa_nax_plain4(queries, qsa_row(query_strides, b, h0 + h % 8, q_row),
                                         d + coord[0], query_strides[3])
                        : vec<T, 4>(0);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) a[e + j] = data[j];
                }
                #pragma clang loop unroll(full)
                for (ushort e = 0; e < QK_OPERAND; e += 4) {
                    auto data = qsa_nax_fetch4<T, PACKED>(
                        keys, key_strides, k_scales, k_scale_strides, b, hkv,
                        key_positions[e / 4], d + key_dims[e / 4], share_k, lane);
                    #pragma clang loop unroll(full)
                    for (int j = 0; j < 4; ++j) k[e + j] = data[j];
                }
                qk_op.run(a, k, s);
            }
            auto dst = tensor(scores + (sg / 4) * 16 * TILE + n,
                              extents<int, 16, 16>{}, array<int, 2>{1, TILE});
            s.store(dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float high = row_max;
        #pragma clang loop unroll(full)
        for (int i = 0; i < TILE / LANES_PER_ROW; ++i) {
            int col = sublane + i * LANES_PER_ROW;
            float dot = scores[head * TILE + col] + scores[(head + ROWS) * TILE + col];
            if ((members[col] & row_bit) && positions[col] < end)
                high = max(high, dot * scale);
        }
        #pragma clang loop unroll(full)
        for (ushort off = LANES_PER_ROW / 2; off > 0; off /= 2)
            high = max(high, simd_shuffle_xor(high, off));
        float rescale = high == -INFINITY ? 1.0f : fast::exp(row_max - high);
        float total = 0.0f;
        #pragma clang loop unroll(full)
        for (int i = 0; i < TILE / LANES_PER_ROW; ++i) {
            int col = sublane + i * LANES_PER_ROW;
            float dot = scores[head * TILE + col] + scores[(head + ROWS) * TILE + col];
            bool valid = (members[col] & row_bit) && positions[col] < end;
            float score = dot * scale;
            float weight = valid && score != -INFINITY ? fast::exp(score - high) : 0.0f;
            prob[head * PITCH + col] = T(weight);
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
        // Two disjoint halves of this 64-token tile. Every probability
        // participates once, with FP32 accumulation for the complete row.
        #pragma clang loop unroll(full)
        for (int k0 = 0; k0 < TILE; k0 += K_STEP) {
            p.load(probabilities.template slice<K_STEP, ROWS>(k0, 0));
            #pragma clang loop unroll(full)
            for (ushort e = 0; e < PV_OPERAND; e += 4) {
                auto coord = v.get_multidimensional_index(e);
                auto data = qsa_nax_fetch4<T, PACKED>(
                    values, value_strides, v_scales, v_scale_strides, b, hkv,
                    positions[k0 + coord[1]], output_col + coord[0], share_v, lane);
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) v[e + j] = data[j];
            }
            pv_op.run(p, v, output);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tokens == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < PV_RESULT; ++e) {
        auto coord = output.get_multidimensional_index(e);
        int h = coord[1], q_row = q + h / 8;
        if (q_row < Q_LEN) {
            int index = ((b * KV_HEADS * 8 + h0 + h % 8) * Q_LEN + q_row) * D
                        + output_col + coord[0];
            out[index] = T(sums[h] > 0.0f ? output[e] / sums[h] : 0.0f);
        }
    }
}
"""

_PREFILL_NAX_SOURCE = r"""
    constexpr int PAIRS = (Q_LEN + 1) / 2;
    constexpr int PAIR_WIDTH = 2 * (TOPK + 1);
    const int row = int(threadgroup_position_in_grid.y);
    const int pair = row % PAIRS;
    const int hkv = (row / PAIRS) % KV_HEADS;
    const int b = row / (PAIRS * KV_HEADS);
    const int pair_id = b * PAIRS + pair;
    const int count = union_counts[pair_id];
    auto tags = union_blocks + pair_id * PAIR_WIDTH;

    threadgroup float scores[32 * 64], decay[16], sums[16];
    threadgroup T prob[16 * 72];
    threadgroup int positions[64], members[64];
    qsa_nax_prefill<T, D, Q_LEN, KV_HEADS, BLOCK, PACKED>(
        queries, queries_strides, keys, keys_strides, values, values_strides,
        k_scales, k_scales_strides, v_scales, v_scales_strides,
        tags, query_ends, out, scores, prob, decay, sums, positions, members,
        b, hkv, pair * 2, left_padding[b], keys_shape[2], count * BLOCK,
        scale[0], int(simdgroup_index_in_threadgroup), int(thread_index_in_threadgroup));
"""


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
    #pragma clang loop unroll(full)
    for (int q = 0; q < Q_LEN; ++q) {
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
            int offset = (b * Q_LEN + q) * blocks + first;
            out[offset] = score0 * rsqrt(float(D));
            if (first + 1 < blocks) out[offset + 1] = score1 * rsqrt(float(D));
        }
    }
"""

_INDEX_UNPACK_SOURCE = r"""
    const int b = int(threadgroup_position_in_grid.y);
    const int blocks = keys_shape[2];
    int i = int(thread_position_in_grid.x) * 4;
    if (i >= blocks * D) return;
    auto base = keys + qsa_row(keys_strides, b, 0, i / D)
               + (i % D) * keys_strides[3];
    if (keys_strides[3] == 1) {
        auto v = *reinterpret_cast<const device metal::packed_uchar4*>(base);
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j) out[b * blocks * D + i + j] = T(lut[v[j]]);
    } else {
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j)
            out[b * blocks * D + i + j] = T(lut[base[j * keys_strides[3]]]);
    }
"""

_INDEX_NAX_HEADER = _ATTENTION_HEADER + r"""
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
"""

_INDEX_NAX_SOURCE = r"""
    constexpr int heads = 4, simd_rows = 32, simd_cols = 64;
    constexpr int rows = simd_rows * 2, cols = simd_cols * 2;
    constexpr int accum_per_lane = simd_rows * simd_cols / 32;
    constexpr int depth = 64, pitch = depth + 8, threads = 128;
    const int b = int(threadgroup_position_in_grid.z);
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
            auto src = queries + qsa_row(queries_strides, b, row % heads, min(q, Q_LEN - 1))
                       + (d + feature) * queries_strides[3];
            V8 data(0);
            if (q < Q_LEN) {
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
                if (keys_strides[3] == 1 && (reinterpret_cast<ulong>(src) & 15ul) == 0) {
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
            if (q < Q_LEN && block < blocks)
                out[(b * Q_LEN + q) * blocks + block] = value * rsqrt(float(D));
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
    int row = int(threadgroup_position_in_grid.y);
    int batch = row / query_length;
    int query = row % query_length;
    int lid = int(thread_index_in_simdgroup);
    int sg = int(simdgroup_index_in_threadgroup);
    int tid = sg * 32 + lid;
    int n = clamp(counts[batch * query_length + query], 0, scores_shape[2]);
    auto out_row = out + row * K;
    if (n <= K) {
        for (int i = tid; i < K; i += THREADS) out_row[i] = i < n ? i : -1;
        return;
    }
    auto row_scores = scores + batch * scores_strides[0] + query * scores_strides[1];
    constexpr int strips = (RANK_CAPACITY + THREADS - 1) / THREADS;
    constexpr bool keep_ranks = RANK_CAPACITY != 0;
    uint ranks[keep_ranks ? strips : 1];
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


def _unpack_index_keys(keys, dtype):
    batch, _, blocks, dim = keys.shape
    kernel = _metal_kernel(
        "index_unpack_fp8", ("keys", "lut"), ("out",), _INDEX_UNPACK_SOURCE, _ATTENTION_HEADER,
    )
    return kernel(
        inputs=[keys, _index_fp8_lut(True)],
        template=[("T", dtype), ("D", dim)],
        grid=(blocks * dim // 4, batch, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[keys.shape],
        output_dtypes=[dtype],
    )[0]


def score_index_blocks(queries, keys):
    """Score blocks in FP32, fusing the index-head reduction on Metal."""
    batch, heads, query_length, dim = queries.shape
    blocks = keys.shape[2]
    packed = keys.dtype == mx.uint8
    if not blocks or not query_length:
        return mx.zeros((batch, query_length, blocks), dtype=mx.float32)

    template = [("Q_LEN", query_length), ("D", dim)]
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
        if packed:
            keys = _unpack_index_keys(keys, queries.dtype)
        kernel = _metal_kernel(
            "index_scores_nax", ("queries", "keys"), ("out",),
            _INDEX_NAX_SOURCE, _INDEX_NAX_HEADER,
        )
        return kernel(
            inputs=[queries, keys],
            template=[*template, ("T", queries.dtype)],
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
        return mx.where(ids < complete_counts[..., None], ids, -1)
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

    ids = mx.arange(blocks, dtype=mx.int32)
    masked = mx.where(ids < complete_counts[..., None], scores, -mx.inf)
    # Stable score order makes equal cutoff scores match the Metal selector.
    selected = mx.sort(mx.argsort(masked, axis=-1)[..., -topk:], axis=-1).astype(mx.int32)
    return mx.where(selected < complete_counts[..., None], selected, -1)


def rank_index_blocks(queries, keys, complete_counts, topk):
    """Score and select with at most 128 MiB of FP32 scores per query chunk."""
    batch, _, query_length, _ = queries.shape
    blocks = keys.shape[2]
    if blocks <= topk:
        ids = mx.arange(topk, dtype=mx.int32)
        return mx.where(ids < complete_counts[..., None], ids, -1)

    nax = _index_nax_eligible(queries, keys)
    planes = 1 if nax or (_metal_available() and query_length <= 4) else queries.shape[1]
    max_chunk = (128 << 20) // (batch * blocks * 4 * planes)
    if query_length <= max_chunk:
        return select_index_blocks(score_index_blocks(queries, keys), complete_counts, topk)

    # Materialize each compact result before building another score chunk.
    # The NAX path unpacks long FP8 keys once, outside the query-chunk loop.
    if nax and keys.dtype == mx.uint8:
        keys = _unpack_index_keys(keys, queries.dtype)
    alignment = 16 if nax and max_chunk >= 16 else 1
    chunk = max(1, max_chunk // alignment * alignment)
    selected = []
    for start in range(0, query_length, chunk):
        stop = start + chunk
        scores = score_index_blocks(queries[:, :, start:stop], keys)
        picks = select_index_blocks(scores, complete_counts[:, start:stop], topk)
        mx.eval(picks)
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
        template=[("Q_LEN", query_length), ("BLOCK", block_size), ("TOPK", topk)],
        grid=(256, batch * pairs, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch * pairs, 2 * (topk + 1)), (batch * pairs,)],
        output_dtypes=[mx.int32, mx.int32],
    )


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

def qsa_sparse_attention(
    queries, keys, values, block_indices, query_ends, *, scale, block_size,
    left_padding=None, allow_sparse_decode=True, _plan=None,
):
    """Attend to sorted selected blocks and the open causal tail using strided KV."""
    plan = _plan or select_qsa_execution_plan(
        queries, keys, values, block_indices, query_ends, block_size=block_size,
        causal=True, allow_sparse_decode=allow_sparse_decode,
    )
    if plan is not QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        raise ValueError(f"The indexed QSA kernel cannot run plan {plan.value}.")

    batch, heads, query_length, dim = queries.shape
    topk = block_indices.shape[-1]
    scale_array, zero_padding = _attention_scalars(float(scale), batch)
    left_padding = zero_padding if left_padding is None else left_padding
    if query_length > 4 and _kv_codes(keys).shape[2] < (topk + 1) * block_size:
        # The first chunk needs full causal attention. Native SDPA avoids
        # sparse staging. NVFP4 materializes only this bounded short prefix.
        return _unpruned_prefill(queries, keys, values, query_ends, left_padding, scale)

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
        prefill_template = template + [("Q_LEN", query_length)]
        if dim == 256 and block_size == 4 and _nax_available():
            pairs = (query_length + 1) // 2
            lists = _prefill_pairs(*inputs[5:8], block_size)
            prefill = _metal_kernel(
                "prefill_nax",
                (*names[:5], *names[6:], "union_blocks", "union_counts"),
                ("out",),
                _PREFILL_NAX_SOURCE,
                _PREFILL_NAX_HEADER,
            )
            return prefill(
                inputs=[*inputs[:5], *inputs[6:], *lists],
                template=prefill_template,
                grid=(256, batch * kv_heads * pairs, 1),
                threadgroup=(256, 1, 1),
                output_shapes=[queries.shape],
                output_dtypes=[queries.dtype],
            )[0]
        prefill = _metal_kernel(
            "prefill_mma", names, ("out",), _PREFILL_SOURCE, _PREFILL_HEADER,
        )
        return prefill(
            inputs=inputs, template=prefill_template, grid=(64, rows, 1),
            threadgroup=(64, 1, 1), output_shapes=[queries.shape],
            output_dtypes=[queries.dtype],
        )[0]

    splits = 32
    partial = _metal_kernel(
        "decode_split", names, ("partial", "stats"), _DECODE_SOURCE, _DECODE_HEADER,
    )
    combine = _metal_kernel(
        "decode_combine", ("partial", "stats", "queries"), ("out",), _COMBINE_SOURCE,
    )
    parts = partial(
        inputs=inputs, template=template + [("SPLITS", splits)],
        grid=(256 * splits, rows, 1), threadgroup=(256, 1, 1),
        output_shapes=[(rows * group, splits, dim), (rows * group, splits, 2)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return combine(
        inputs=[*parts, queries], template=common + [("SPLITS", splits)],
        grid=(dim, rows * group, 1), threadgroup=(min(dim, 64), 1, 1),
        output_shapes=[queries.shape], output_dtypes=[queries.dtype],
    )[0]


def dispatch_qsa_attention(
    queries, keys, values, block_indices, query_ends, *, cache, scale, block_size,
    causal, mask, mask_factory, left_padding=None, allow_sparse_decode=True,
):
    """Dispatch to native indexed attention or the masked SDPA fallback."""
    plan = select_qsa_execution_plan(
        queries, keys, values, block_indices, query_ends, block_size=block_size,
        causal=causal, allow_sparse_decode=allow_sparse_decode,
    )
    if plan is QSAExecutionPlan.INDEXED_SPARSE_PREFILL:
        return qsa_sparse_attention(
            queries, keys, values, block_indices, query_ends, scale=scale,
            block_size=block_size, left_padding=left_padding, _plan=plan,
        )
    if mask is None:
        mask = mask_factory()
    return scaled_dot_product_attention(
        queries, keys, values, cache=cache, scale=scale, mask=mask,
    )
