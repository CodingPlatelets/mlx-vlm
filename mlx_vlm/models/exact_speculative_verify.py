from functools import lru_cache

import mlx.core as mx

# Match MLX GEMVKernel's four consecutive K elements per lane, SIMD shuffle
# tree, and (for K >= 16 * O) ordered sum of eight SIMD groups. Native wide
# GEMV has a different reduction tree. Verify rows can share the weight loads
# without sharing any accumulator or changing the order of these operations.
_DENSE_HEADER = r"""
#include <metal_simdgroup>
using namespace metal;

template <typename T, int K, bool Tail>
inline float4 verify_load4(const device T* row, int col, int64_t stride = 1) {
    if (stride == 1 && (!Tail || col <= K - 4)) {
        using V = vec<T, 4>;
        const device T* ptr = row + col;
        if ((reinterpret_cast<ulong>(ptr) & (alignof(V) - 1)) == 0) {
            return float4(*reinterpret_cast<const device V*>(ptr));
        }
        return float4(V(*reinterpret_cast<const device packed_vec<T, 4>*>(ptr)));
    }
    float4 values(0);
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        if (!Tail || col + n < K) values[n] = float(row[(col + n) * stride]);
    }
    return values;
}

template <typename T>
struct VerifyRows {
    const device T* data;
    int64_t row_stride;
    int64_t column_stride = 1;
    int64_t batch_padding = 0;
    uint length = 1;

    const device T* row(uint index) const {
        return data + int64_t(index) * row_stride
            + (batch_padding == 0 ? 0 : int64_t(index / length) * batch_padding);
    }

    template <int K, bool Tail>
    float4 load4(uint index, int col) const {
        return verify_load4<T, K, Tail>(row(index), col, column_stride);
    }
};

template <typename T, int K, int Rows, int TM, bool Tail>
inline void verify_accumulate(
    VerifyRows<T> x, VerifyRows<T> weight, uint first_row, uint first_output, int col, int active,
    int outputs, thread float (&result)[Rows][TM]
) {
    constexpr int TN = 4;
    float4 values[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        values[r] = r < active ? x.template load4<K, Tail>(first_row + r, col) : float4(0);
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        if (m < outputs) {
            float4 weights = weight.template load4<K, Tail>(first_output + m, col);
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    result[r][m] += weights[n] * values[r][n];
                }
            }
        }
    }
}

// MLX uses dot_product for a single output in singleton decode. Match its
// four accumulators per lane and two SIMD sums for one native 16384-K tile.
// Each weight load is reused across the verification rows.
template <typename T, int K, int R, int Rows, int Groups>
inline void verify_dot(
    VerifyRows<T> x, VerifyRows<T> weight, device T* out,
    uint row_block, uint simd_group, uint lane, threadgroup float* partials
) {
    constexpr int groups = (K + 1023) / 1024;
    const int first_row = row_block * Rows;
    const int active = R % Rows == 0 ? Rows : min(Rows, R - first_row);
    for (int group = simd_group; group < groups; group += Groups) {
        float4 result[Rows] = {};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int col = group * 1024 + i * 256 + lane * 8;
            if (col + 8 <= K) {
                #pragma unroll
                for (int j = 0; j < 8; j += 4) {
                    float4 w = weight.template load4<K, false>(0, col + j);
                    #pragma unroll
                    for (int r = 0; r < Rows; ++r) {
                        if (r < active) {
                            result[r] += x.template load4<K, false>(first_row + r, col + j) * w;
                        }
                    }
                }
            } else if constexpr (K % 8 != 0) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (col + j < K) {
                        float w = float(weight.data[(col + j) * weight.column_stride]);
                        #pragma unroll
                        for (int r = 0; r < Rows; ++r) {
                            if (r < active) {
                                result[r][j & 3] += float(
                                    x.row(first_row + r)[(col + j) * x.column_stride]
                                ) * w;
                            }
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float4 c = result[r];
            float sum = simd_sum(c[0] + c[1] + c[2] + c[3]);
            if (lane == 0) {
                partials[group * Rows + r] = sum;
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0 && lane < 16) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float sum = simd_sum(lane < groups ? partials[lane * Rows + r] : 0.0f);
            if (lane == 0 && r < active) {
                out[first_row + r] = static_cast<T>(sum);
            }
        }
    }
}

template <typename T, int Rows>
__attribute__((always_inline)) inline float4 verify_narrow_accumulate(
    VerifyRows<T> x, VerifyRows<T> weight, uint first_row, uint output, int col, float4 sum
) {
    constexpr int K = 2048;
    float4 w = weight.template load4<K, false>(output, col);
    float4 a = x.template load4<K, false>(first_row, col);
    float4 b = Rows > 1 ? x.template load4<K, false>(first_row + 1, col) : float4(0);
    float4 c = Rows > 2 ? x.template load4<K, false>(first_row + 2, col) : float4(0);
    float4 d = Rows > 3 ? x.template load4<K, false>(first_row + 3, col) : float4(0);
    sum += w.x * float4(a.x, b.x, c.x, d.x);
    sum += w.y * float4(a.y, b.y, c.y, d.y);
    sum += w.z * float4(a.z, b.z, c.z, d.z);
    return sum + w.w * float4(a.w, b.w, c.w, d.w);
}

template <typename T, int Rows>
__attribute__((always_inline)) inline float4 verify_narrow_partial(
    VerifyRows<T> x, VerifyRows<T> weight, uint first_row, uint output, int col
) {
    float4 sum = verify_narrow_accumulate<T, Rows>(x, weight, first_row, output, col, float4(0));
    sum = verify_narrow_accumulate<T, Rows>(x, weight, first_row, output, col + 1024, sum);
    sum += simd_shuffle_down(sum, 16);
    sum += simd_shuffle_down(sum, 8);
    sum += simd_shuffle_down(sum, 4);
    sum += simd_shuffle_down(sum, 2);
    return sum + simd_shuffle_down(sum, 1);
}

template <typename T, int Rows>
__attribute__((always_inline)) inline float4 verify_narrow_vec4_partial(
    VerifyRows<T> x, VerifyRows<T> weight, uint first_row, uint output, int col
) {
    constexpr int K = 2048;
    float4 w = weight.template load4<K, false>(output, col);
    float4 sum(0);
    sum.x += dot(w, x.template load4<K, false>(first_row, col));
    if constexpr (Rows > 1) sum.y += dot(w, x.template load4<K, false>(first_row + 1, col));
    if constexpr (Rows > 2) sum.z += dot(w, x.template load4<K, false>(first_row + 2, col));
    if constexpr (Rows > 3) sum.w += dot(w, x.template load4<K, false>(first_row + 3, col));
    sum.x = simd_sum(sum.x);
    if constexpr (Rows > 1) sum.y = simd_sum(sum.y);
    if constexpr (Rows > 2) sum.z = simd_sum(sum.z);
    if constexpr (Rows > 3) sum.w = simd_sum(sum.w);
    return sum;
}

template <typename T, int Rows>
inline uint verify_narrow_split_rows(
    VerifyRows<T> x, VerifyRows<T> weight, uint first_row
) {
    if (weight.row_stride % 4 != 0 || (reinterpret_cast<ulong>(weight.data) & 7ul)) return 0;
    // Matmul flattens the singleton batch and token axes. A unit-stride row
    // keeps its offset with pitch K. check_transpose copies a strided row.
    if (x.column_stride != 1) return (1u << Rows) - 1;
    uint mask = 0;
    #pragma unroll
    for (uint r = 0; r < Rows; ++r) {
        if ((reinterpret_cast<ulong>(x.row(first_row + r)) & 7ul) == 0) mask |= 1u << r;
    }
    return mask;
}

template <typename T, int Rows>
inline float4 verify_narrow_transposed(
    VerifyRows<T> x, VerifyRows<T> weight, uint first_row, uint output, uint lane
) {
    // Native GEMVT uses four groups of eight K lanes, each with four
    // consecutive elements per 128-wide iteration.
    float4 sum(0);
    for (int col = lane * 4; col < 2048; col += 128) {
        sum = verify_narrow_accumulate<T, Rows>(x, weight, first_row, output, col, sum);
    }
    sum += simd_shuffle_down(sum, 4);
    sum += simd_shuffle_down(sum, 2);
    sum += simd_shuffle_down(sum, 1);
    float4 first = simd_shuffle(sum, 0);
    first += simd_shuffle(sum, 8);
    first += simd_shuffle(sum, 16);
    return first + simd_shuffle(sum, 24);
}

// One SIMD group per output, with one FP32 accumulator per token row.
template <typename T, int Rows, int Groups, bool NativeSplit>
inline void verify_gdn_narrow(
    VerifyRows<T> x, VerifyRows<T> weight, device T* out,
    uint first_row, uint block, uint simd_group, uint lane
) {
    constexpr int O = 32;
    const uint col = lane * 4;
    const uint output = block * Groups + simd_group;
    const bool transposed = NativeSplit && (weight.row_stride == 1 || weight.column_stride != 1);
    const uint native_rows = NativeSplit && !transposed
        ? verify_narrow_split_rows<T, Rows>(x, weight, first_row) : 0u;
    float4 sum(0);
    if (transposed) {
        sum = verify_narrow_transposed<T, Rows>(x, weight, first_row, output, lane);
    } else if (native_rows != (1u << Rows) - 1) {
        sum = verify_narrow_partial<T, Rows>(x, weight, first_row, output, col);
        #pragma unroll
        for (int split = 1; split < 8; ++split) {
            sum += verify_narrow_partial<T, Rows>(x, weight, first_row, output, col + 128 * split);
        }
    }
    if (native_rows != 0) {
        // M5 Ultra BF16 GEMV reduces each 128-wide split independently.
        float4 sequential(0);
        #pragma unroll
        for (int split = 0; split < 16; ++split) {
            sequential += verify_narrow_vec4_partial<T, Rows>(
                x, weight, first_row, output, col + 128 * split
            );
        }
        sum = select(sum, sequential, bool4((native_rows & 1u) != 0, (native_rows & 2u) != 0,
                                           (native_rows & 4u) != 0, (native_rows & 8u) != 0));
    }
    if (lane == 0) {
        out[output] = static_cast<T>(sum.x);
        if constexpr (Rows > 1) out[O + output] = static_cast<T>(sum.y);
        if constexpr (Rows > 2) out[2 * O + output] = static_cast<T>(sum.z);
        if constexpr (Rows > 3) out[3 * O + output] = static_cast<T>(sum.w);
    }
}

template <typename T, int R, int Rows, int Groups, bool NativeSplit>
inline void verify_gdn_narrow_tile(
    VerifyRows<T> x, VerifyRows<T> weight, device T* out,
    uint block, uint row_block, uint simd_group, uint lane
) {
    const uint first_row = row_block * Rows;
    out += size_t(first_row) * 32;
    if constexpr (R % Rows != 0) {
        if (row_block == R / Rows) {
            verify_gdn_narrow<T, R % Rows, Groups, NativeSplit>(
                x, weight, out, first_row, block, simd_group, lane
            );
            return;
        }
    }
    verify_gdn_narrow<T, Rows, Groups, NativeSplit>(
        x, weight, out, first_row, block, simd_group, lane
    );
}

template <typename T, int K, int O, int R, int Rows, int Groups>
inline void verify_project(
    VerifyRows<T> x, VerifyRows<T> weight, device T* out,
    uint block, uint row_block, uint simd_group, uint lane,
    threadgroup float* partials
) {
    constexpr bool split_k = K >= 16 * O;
    constexpr int TM = split_k || O < 4 ? 1 : 4;
    constexpr int block_k = (split_k ? 8 : 1) * 32 * 4;
    const int first_output = (split_k ? block : block * Groups + simd_group) * TM;
    if (first_output >= O) {
        return;
    }
    const int first_row = row_block * Rows;
    const int active = R % Rows == 0 ? Rows : min(Rows, R - first_row);
    const int outputs = O % TM == 0 ? TM : min(TM, O - first_output);
    float result[Rows][TM] = {};
    int col = ((split_k ? simd_group * 32 : 0) + lane) * 4;
    for (int iter = 0; iter < K / block_k; ++iter, col += block_k) {
        verify_accumulate<T, K, Rows, TM, false>(
            x, weight, first_row, first_output, col, active, outputs, result
        );
    }
    if constexpr (K % block_k != 0) {
        verify_accumulate<T, K, Rows, TM, true>(
            x, weight, first_row, first_output, col, active, outputs, result
        );
    }

    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        #pragma unroll
        for (int m = 0; m < TM; ++m) {
            #pragma unroll
            for (ushort step = 16; step >= 1; step >>= 1) {
                result[r][m] += simd_shuffle_down(result[r][m], step);
            }
        }
    }
    if constexpr (split_k) {
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                partials[simd_group * Rows + r] = result[r][0];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group != 0) {
            return;
        }
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                #pragma unroll
                for (int group = 1; group < 8; ++group) {
                    result[r][0] += partials[group * Rows + r];
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                if (r < active && m < outputs) {
                    out[size_t(first_row + r) * O + first_output + m] =
                        static_cast<T>(result[r][m]);
                }
            }
        }
    }
}
"""


@lru_cache(maxsize=8)
def _dense_verify_kernel(projections: int, preserve_layout: bool = False):
    # Dispatch the projections over consecutive threadgroups. Siblings keep
    # their original weights and distinct contiguous outputs.
    source = """
    uint block = threadgroup_position_in_grid.x;
    uint row_block = threadgroup_position_in_grid.z;
    threadgroup float partials[PartialGroups * Rows];
    """
    if preserve_layout:
        # The narrow GEMV dispatch depends on the original pitches and
        # offsets. Bind those views directly, including in sibling launches.
        source += """
        const VerifyRows<T> input = {
            x, x_strides[1], x_strides[2], x_strides[0] - Length * x_strides[1], Length
        };
        """
    else:
        source += "const VerifyRows<T> input = {x, K};\n"
    for index in range(projections):
        pitch = f"weight{index}_strides[0], weight{index}_strides[1]" if preserve_layout else "K"
        source += f"""
        if (block < Blocks{index}) {{
            const VerifyRows<T> weight = {{weight{index}, {pitch}}};
            if constexpr (O{index} == 1) {{
                verify_dot<T, K, R, Rows, Groups>(
                    input, weight, out{index}, row_block,
                    simdgroup_index_in_threadgroup, thread_index_in_simdgroup, partials
                );
            }} else if constexpr (K == 2048 && O{index} == 32 && (R <= 4 || NativeNarrowSplit)) {{
                verify_gdn_narrow_tile<T, R, Rows, Groups, NativeNarrowSplit>(
                    input, weight, out{index}, block, row_block,
                    simdgroup_index_in_threadgroup, thread_index_in_simdgroup
                );
            }} else {{
                verify_project<T, K, O{index}, R, Rows, Groups>(
                    input, weight, out{index}, block, row_block,
                    simdgroup_index_in_threadgroup, thread_index_in_simdgroup, partials
                );
            }}
            return;
        }}
        block -= Blocks{index};
        """
    return mx.fast.metal_kernel(
        name=f"exact_speculative_verify_gemv_{projections}",
        input_names=["x", *(f"weight{i}" for i in range(projections))],
        output_names=[f"out{i}" for i in range(projections)],
        header=_DENSE_HEADER,
        source=source,
        ensure_row_contiguous=not preserve_layout,
    )


_EXACT_SPECULATIVE_VERIFY_SWITCH_GEMV = (
    mx.fast.metal_kernel(
        name="exact_speculative_verify_switch_gemv",
        input_names=["x", "weight", "expert_indices"],
        output_names=["out"],
        header=_DENSE_HEADER,
        source=r"""
        uint lane = thread_position_in_grid.x;
        uint out_block = thread_position_in_grid.y;
        uint row = thread_position_in_grid.z;

        constexpr int TM = 4;
        constexpr int TN = 4;
        constexpr int SN = 32;
        constexpr int blockN = SN * TN;

        if (row >= R) {
            return;
        }

        int out_row = int(out_block * TM);
        if (out_row >= O) {
            return;
        }

        uint input_row = BROADCAST_EXPERTS ? row / S : row;
        uint expert = expert_indices[row];
        const device T* in_vec = x + size_t(input_row) * K;
        const device T* mat = weight + (size_t(expert) * O + out_row) * K;

        float result[TM] = {0.0f, 0.0f, 0.0f, 0.0f};
        int col = int(lane * TN);
        int n_iter = K / blockN;
        int leftover = K - blockN * n_iter;

        for (int iter = 0; iter < n_iter; ++iter) {
            float4 v = verify_load4<T, K, false>(in_vec, col);

            for (int tm = 0; tm < TM; ++tm) {
                float4 w = verify_load4<T, K, false>(mat + tm * K, col);
                for (int tn = 0; tn < TN; ++tn) {
                    result[tm] += w[tn] * v[tn];
                }
            }

            col += blockN;
        }

        if (leftover > 0) {
            float4 v = verify_load4<T, K, true>(in_vec, col);

            for (int tm = 0; tm < TM; ++tm) {
                float4 w = verify_load4<T, K, true>(mat + tm * K, col);
                for (int tn = 0; tn < TN; ++tn) {
                    result[tm] += w[tn] * v[tn];
                }
            }
        }

        for (int tm = 0; tm < TM; ++tm) {
            for (ushort sn = (SN / 2); sn >= 1; sn >>= 1) {
                result[tm] += simd_shuffle_down(result[tm], sn);
            }
        }

        if (lane == 0) {
            for (int tm = 0; tm < TM; ++tm) {
                out[size_t(row) * O + out_row + tm] = static_cast<T>(result[tm]);
            }
        }
    """,
    )
    if mx.metal.is_available()
    else None
)


def exact_speculative_verify_dense_available() -> bool:
    return mx.metal.is_available()


def exact_speculative_verify_weight(weight: mx.array, x: mx.array) -> mx.array | None:
    """Multiply a small verification block by a dense BF16/FP16 weight."""
    outputs = exact_speculative_verify_weights((weight,), x)
    return None if outputs is None else outputs[0]


@lru_cache(maxsize=128)
def _dense_verify_projection(shape, dtype, widths):
    batch, length, dimensions = shape
    rows = batch * length
    groups = 8 if any(dimensions >= 16 * n or n >= 4096 for n in widths) else 4
    if (
        dtype == mx.bfloat16
        and length <= 4
        and dimensions <= 2048
        and 1 in widths
        and len(widths) > 1
        and all(n == 1 or (4 <= n < 4096 and dimensions < 16 * n) for n in widths)
        and sum((n + 31) // 32 for n in widths) < 64
    ):
        # Spread a sparse sibling grid over more cores. The dot has at most
        # two 1024-wide partials, and each other SIMD group owns four outputs
        # with no cross-group reduction.
        groups = 2
    tile_rows = min(rows, 4)
    # Each eligible tile uses the singleton reduction across its own rows.
    native_narrow_split = (
        dimensions == 2048
        and 32 in widths
        and dtype == mx.bfloat16
        and hasattr(mx.fast, "gather_qmm_swiglu")
        and mx.device_info().get("architecture", "").endswith("_g17d")
    )
    template = [
        ("T", dtype),
        ("K", dimensions),
        ("R", rows),
        ("Rows", tile_rows),
        ("Groups", groups),
        ("PartialGroups", 16 if 1 in widths else 8),
        ("NativeNarrowSplit", native_narrow_split),
    ]
    blocks = 0
    for index, width in enumerate(widths):
        narrow_gdn = (
            dimensions == 2048 and width == 32 and (rows <= 4 or native_narrow_split)
        )
        if narrow_gdn:
            outputs_per_group = groups
        elif dimensions >= 16 * width:
            outputs_per_group = 1
        else:
            outputs_per_group = groups * (1 if width < 4 else 4)
        count = (width + outputs_per_group - 1) // outputs_per_group
        template.extend(((f"O{index}", width), (f"Blocks{index}", count)))
        blocks += count

    threads = groups * 32
    if native_narrow_split:
        template.append(("Length", length))
    kernel = _dense_verify_kernel(len(widths), preserve_layout=native_narrow_split)
    launch = dict(
        template=template,
        grid=(blocks * threads, 1, (rows + tile_rows - 1) // tile_rows),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, length, width) for width in widths],
        output_dtypes=[dtype] * len(widths),
    )

    @mx.custom_function
    def project(x, *weights):
        return tuple(kernel(inputs=[x, *weights], **launch))

    @project.vjp
    def project_vjp(primals, cotangents, _output):
        # Differentiate the same linear maps using MLX's batched matmul rules.
        # The forward pass keeps the verifier's singleton reduction order.
        def reference(x, *weights):
            return [x @ weight.T for weight in weights]

        _, gradients = mx.vjp(reference, list(primals), list(cotangents))
        return tuple(gradients)

    return project


def exact_speculative_verify_weights(
    weights: tuple[mx.array, ...], x: mx.array
) -> tuple[mx.array, ...] | None:
    """Project verification rows with up to four sibling dense matrices."""
    if (
        not 1 <= len(weights) <= 4
        or x.ndim != 3
        or x.dtype not in (mx.bfloat16, mx.float16)
        or not exact_speculative_verify_dense_available()
        or mx.default_device() != mx.gpu
    ):
        return None

    batch, length, dimensions = x.shape
    rows = batch * length
    # Keep native fallbacks for small K and multi-tile dot products.
    if (
        not rows
        or dimensions <= 64
        or any(
            weight.ndim != 2
            or weight.shape[0] < 1
            or weight.shape[1] != dimensions
            or weight.dtype != x.dtype
            or (weight.shape[0] == 1 and dimensions > 16384)
            for weight in weights
        )
    ):
        return None

    widths = tuple(weight.shape[0] for weight in weights)
    return _dense_verify_projection(x.shape, x.dtype, widths)(x, *weights)


def exact_speculative_verify_switch_weight(
    weight: mx.array,
    x: mx.array,
    expert_indices: mx.array,
) -> mx.array | None:
    """Apply selected expert weights with singleton-equivalent accumulation."""
    if (
        _EXACT_SPECULATIVE_VERIFY_SWITCH_GEMV is None
        or x.ndim < 3
        or weight.ndim != 3
        or x.size < 8
        or weight.size < 8
        or not expert_indices.size
    ):
        return None

    broadcast_experts = x.shape[:-1] == expert_indices.shape[:-1]
    aligned_experts = x.shape[:-1] == expert_indices.shape
    if not broadcast_experts and not aligned_experts:
        return None

    dimensions = x.shape[-1]
    outputs = weight.shape[-2]
    if (
        weight.shape[-1] != dimensions
        or outputs < 4
        or outputs % 4 != 0
        or dimensions >= 16 * outputs
        or weight.dtype != x.dtype
    ):
        return None

    selected_shape = expert_indices.shape
    rows = expert_indices.size
    padded_rows = ((rows + 7) // 8) * 8
    out = _EXACT_SPECULATIVE_VERIFY_SWITCH_GEMV(
        inputs=[
            x.reshape(-1, dimensions),
            weight,
            expert_indices.astype(mx.uint32).reshape(-1),
        ],
        template=[
            ("T", x.dtype),
            ("K", dimensions),
            ("O", outputs),
            ("R", rows),
            ("S", selected_shape[-1]),
            ("BROADCAST_EXPERTS", broadcast_experts),
        ],
        grid=(32, outputs // 4, padded_rows),
        threadgroup=(32, 1, 8),
        output_shapes=[(rows, outputs)],
        output_dtypes=[x.dtype],
    )[0]
    return out.reshape(*selected_shape, outputs)


__all__ = [
    "exact_speculative_verify_dense_available",
    "exact_speculative_verify_switch_weight",
    "exact_speculative_verify_weight",
    "exact_speculative_verify_weights",
]
