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
inline float4 verify_load4(const device T* row, int col) {
    if (!Tail || col <= K - 4) {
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
        if (col + n < K) values[n] = float(row[col + n]);
    }
    return values;
}

template <typename T, int K, int Rows, int TM, bool Tail>
inline void verify_accumulate(
    const device T* x, const device T* weight, int col, int active,
    int outputs, thread float (&result)[Rows][TM]
) {
    constexpr int TN = 4;
    float4 values[Rows];
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        values[r] = r < active ? verify_load4<T, K, Tail>(x + r * K, col) : float4(0);
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        if (m < outputs) {
            float4 weights = verify_load4<T, K, Tail>(weight + m * K, col);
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

template <typename T, int K, int O, int R, int Rows, int Groups>
inline void verify_project(
    const device T* x, const device T* weight, device T* out,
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
    x += size_t(first_row) * K;
    weight += size_t(first_output) * K;
    float result[Rows][TM] = {};
    int col = ((split_k ? simd_group * 32 : 0) + lane) * 4;
    for (int iter = 0; iter < K / block_k; ++iter, col += block_k) {
        verify_accumulate<T, K, Rows, TM, false>(x, weight, col, active, outputs, result);
    }
    if constexpr (K % block_k != 0) {
        verify_accumulate<T, K, Rows, TM, true>(x, weight, col, active, outputs, result);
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


@lru_cache(maxsize=4)
def _dense_verify_kernel(projections: int):
    # Dispatch the projections over consecutive threadgroups. Siblings keep
    # their original weights and distinct contiguous outputs.
    source = """
    uint block = threadgroup_position_in_grid.x;
    uint row_block = threadgroup_position_in_grid.z;
    threadgroup float partials[8 * Rows];
    """
    for index in range(projections):
        source += f"""
        if (block < Blocks{index}) {{
            verify_project<T, K, O{index}, R, Rows, Groups>(
                x, weight{index}, out{index}, block, row_block,
                simdgroup_index_in_threadgroup, thread_index_in_simdgroup, partials
            );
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
    # K <= 64 and one-output matmuls have different native reduction trees.
    if (
        not rows
        or dimensions <= 64
        or any(
            weight.ndim != 2
            or weight.shape[0] < 2
            or weight.shape[1] != dimensions
            or weight.dtype != x.dtype
            for weight in weights
        )
    ):
        return None

    widths = [weight.shape[0] for weight in weights]
    groups = 8 if any(dimensions >= 16 * n or n >= 4096 for n in widths) else 4
    tile_rows = min(rows, 4)
    template = [
        ("T", x.dtype),
        ("K", dimensions),
        ("R", rows),
        ("Rows", tile_rows),
        ("Groups", groups),
    ]
    blocks = 0
    for index, width in enumerate(widths):
        split_k = dimensions >= 16 * width
        outputs_per_group = 1 if split_k else groups * (1 if width < 4 else 4)
        count = (width + outputs_per_group - 1) // outputs_per_group
        template.extend(((f"O{index}", width), (f"Blocks{index}", count)))
        blocks += count

    threads = groups * 32
    return tuple(
        _dense_verify_kernel(len(weights))(
            inputs=[x, *weights],
            template=template,
            grid=(blocks * threads, 1, (rows + tile_rows - 1) // tile_rows),
            threadgroup=(threads, 1, 1),
            output_shapes=[(batch, length, width) for width in widths],
            output_dtypes=[x.dtype] * len(weights),
        )
    )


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
