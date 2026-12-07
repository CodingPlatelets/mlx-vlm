"""Bounded FP32 GDN checkpoint and compact transition history for MTP-3."""

import os
from functools import lru_cache

import mlx.core as mx

VERIFY_TOKENS = 4
DEFAULT_WINDOW = 16


def replay_window():
    if os.environ.get("QWEN4_GDN_REPLAY", "1") == "0":
        return None
    window = int(os.environ.get("QWEN4_GDN_REPLAY_WINDOW", DEFAULT_WINDOW))
    if window < VERIFY_TOKENS:
        raise ValueError("QWEN4_GDN_REPLAY_WINDOW must be at least 4.")
    return window


def supports_replay(q, k, v, g, beta, mask):
    hk, dk = k.shape[2:]
    hv, dv = v.shape[2:]
    return (
        mx.default_device() == mx.gpu
        and mx.metal.is_available()
        and q.dtype == k.dtype == v.dtype
        and k.dtype in (mx.bfloat16, mx.float16)
        and dk % 32 == 0
        and dv % 4 == 0
        and hv % hk == 0
        and g.ndim == beta.ndim == 3
        and (mask is None or mask.shape == q.shape[:2])
    )


_HEADER = r"""
template <typename T, uint Hk, uint Hv, uint Dk, uint Dv>
inline void replay_transition(
    thread float (&s)[Dk / 32], device const uint* record,
    uint hk, uint hv, uint row, uint lane
) {
    constexpr uint U = Hk * Dk / 2;
    constexpr uint G = U + Hv * Dv;
    auto key = reinterpret_cast<device const T*>(record) + hk * Dk;
    float u = as_type<float>(record[U + hv * Dv + row]);
    float g = as_type<float>(record[G + hv]);
    if constexpr (Dk == 128) {
        auto keys_ptr = reinterpret_cast<device const vec<T, 4>*>(record);
        float4 keys = float4(keys_ptr[hk * 32 + lane]);
        float4 state(s[0], s[1], s[2], s[3]);
        state = fma(keys, u, state * g);
        s[0] = state.x; s[1] = state.y; s[2] = state.z; s[3] = state.w;
    } else {
        #pragma unroll
        for (uint i = 0; i < Dk / 32; ++i) {
            uint d = lane * (Dk / 32) + i;
            s[i] = s[i] * g;
            s[i] = s[i] + float(key[d]) * u;
        }
    }
}

template <typename T, uint Hk, uint Hv, uint Dk, uint Dv>
inline void verify_transition(
    thread float (&s)[Dk / 32], device const T* q, device const T* k,
    device const T* v, float g, float beta, bool valid, device T* y,
    device uint* record, uint hk, uint hv, uint row, uint lane
) {
    constexpr uint N = Dk / 32;
    constexpr uint U = Hk * Dk / 2;
    constexpr uint G = U + Hv * Dv;
    float correction = 0.0f;
    float out = 0.0f;
    if (valid) {
        float projection = 0.0f;
        #pragma unroll
        for (uint i = 0; i < N; ++i) {
            uint d = lane * N + i;
            s[i] = s[i] * g;
            projection += s[i] * float(k[d]);
        }
        correction = (float(v[row]) - simd_sum(projection)) * beta;
        #pragma unroll
        for (uint i = 0; i < N; ++i) {
            uint d = lane * N + i;
            s[i] = s[i] + float(k[d]) * correction;
            out += s[i] * float(q[d]);
        }
        out = simd_sum(out);
    }
    if (lane == 0) {
        y[row] = T(out);
        record[U + hv * Dv + row] = as_type<uint>(correction);
        if (row == 0) {
            record[G + hv] = as_type<uint>(valid ? g : 1.0f);
            record[G + Hv + hv] = as_type<uint>(valid ? beta : 0.0f);
            if constexpr ((G + 2 * Hv) % 4 != 0) {
                if (hv == Hv - 1) {
                    for (uint i = G + 2 * Hv; i % 4 != 0; ++i) record[i] = 0;
                }
            }
        }
    }
    if (row == 0 && hv % (Hv / Hk) == 0) {
        for (uint j = lane; j < Dk / 2; j += 32) {
            uint lo = valid ? as_type<ushort>(k[2 * j]) : 0u;
            uint hi = valid ? as_type<ushort>(k[2 * j + 1]) : 0u;
            record[hk * (Dk / 2) + j] = lo | (hi << 16);
        }
    }
}
"""


@lru_cache(maxsize=None)
def _kernel(verify, flush, masked, history, staged):
    inputs = ["checkpoint", *(["packed", "h"] if history else [])]
    outputs = ["state_out"] if flush else []
    source = r"""
        uint lane = thread_index_in_simdgroup;
        uint row = thread_position_in_grid.y;
        uint hv = thread_position_in_grid.z;
        uint hk = hv / (Hv / Hk);
        constexpr uint N = Dk / 32;
        constexpr uint words = (Hk * Dk / 2 + Hv * Dv + 2 * Hv + 3) & ~3u;
        uint offset = (hv * Dv + row) * Dk + lane * N;
        float s[N];
        #pragma unroll
        for (uint i = 0; i < N; ++i) {
            s[i] = checkpoint[offset + i];
        }
    """
    source += "uint prefix = h;" if history and not flush else "uint prefix = 0;"
    if staged:
        source += r"""

            constexpr uint U = Hk * Dk / 2;
            constexpr uint G = U + Hv * Dv;
            uint group_row = thread_position_in_threadgroup.y;
            uint base_row = row - group_row;
            uint tid = group_row * 32 + lane;
            threadgroup vec<InT, 4> keys[16 * 32];
            threadgroup float delta[16 * ROWS];
            threadgroup float decay[16];
            for (uint i = tid; i < h * 32; i += ROWS * 32) {
                auto record = reinterpret_cast<device const vec<InT, 4>*>(
                    packed + (i / 32) * words);
                keys[i] = record[hk * 32 + i % 32];
            }
            if (tid < h) {
                decay[tid] = as_type<float>(packed[tid * words + G + hv]);
            }
            if (tid < h * ROWS) {
                delta[tid] = as_type<float>(packed[(tid / ROWS) * words + U +
                                                   hv * Dv + base_row + tid % ROWS]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float4 state(s[0], s[1], s[2], s[3]);
            #pragma unroll(4)
            for (uint i = 0; i < h; ++i) {
                state = fma(float4(keys[i * 32 + lane]), delta[i * ROWS + group_row],
                            state * decay[i]);
            }
            s[0] = state.x; s[1] = state.y; s[2] = state.z; s[3] = state.w;
        """
    elif history:
        source += r"""
            for (uint i = 0; i < h; ++i) {
                replay_transition<InT, Hk, Hv, Dk, Dv>(
                    s, packed + i * words, hk, hv, row, lane);
            }
        """
    if flush:
        source += r"""
            #pragma unroll
            for (uint i = 0; i < N; ++i) {
                state_out[offset + i] = s[i];
            }
        """
    if verify:
        inputs += ["q", "k", "v", "g", "beta"]
        if masked:
            inputs.append("mask")
        outputs += ["y", "new_records"]
        if history and not flush:
            source += r"""
                uint index = (hv * Dv + row) * 32 + lane;
                constexpr uint threads = Hv * Dv * 32;
                auto src = reinterpret_cast<device const uint4*>(packed);
                auto dst = reinterpret_cast<device uint4*>(new_records);
                for (uint i = index; i < prefix * (words / 4); i += threads) {
                    dst[i] = src[i];
                }
            """
        for t in range(VERIFY_TOKENS):
            valid = f"mask[{t}]" if masked else "true"
            source += f"""
                verify_transition<InT, Hk, Hv, Dk, Dv>(
                    s, q + ({t} * Hk + hk) * Dk, k + ({t} * Hk + hk) * Dk,
                    v + ({t} * Hv + hv) * Dv, float(g[{t} * Hv + hv]),
                    float(beta[{t} * Hv + hv]), {valid},
                    y + ({t} * Hv + hv) * Dv, new_records + (prefix + {t}) * words,
                    hk, hv, row, lane);
            """
    return mx.fast.metal_kernel(
        name=f"qwen4_gdn_replay_{int(verify)}{int(flush)}{int(masked)}{int(history)}{int(staged)}",
        input_names=inputs,
        output_names=outputs,
        header=_HEADER,
        source=source,
    )


@lru_cache(maxsize=None)
def _projected_kernel(masked, history):
    # ReplaySSM Eqs. 9–11. Each threadgroup shares decay-weighted Gram
    # matrices across 64 value rows. The solve uses eight projections
    # (four keys and four queries) and four causal corrections.
    valid = "mask[(t)]" if masked else "true"
    source = f"#define GDN_VALID(t) {valid}\n"
    if not history:
        source += "constexpr uint h = 0; device const uint* packed = nullptr;\n"
    source += r"""
    constexpr uint D = 128;
    constexpr uint Hk = 16;
    constexpr uint Hv = 32;
    constexpr uint U = Hk * D / 2;
    constexpr uint G = U + Hv * D;
    constexpr uint words = G + 2 * Hv;
    constexpr uint tile = 64;
    constexpr uint threads = 256;
    constexpr uint cap = 16;
    uint tid = thread_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint row_base = threadgroup_position_in_grid.y * tile;
    uint hv = threadgroup_position_in_grid.z;
    uint hk = hv / 2;
    uint t = sg % 4;
    uint d = lane * 4;
    uint offset = (t * Hk + hk) * D + d;
    threadgroup float projection[D * 8];
    threadgroup float previous_terms[cap * 8];
    threadgroup float draft_terms[4 * 8];
    threadgroup float packed_u[tile * cap];
    threadgroup float projected[tile * 8];

    auto p = sg < 4 ? k : q;
    float4 p_value = float4(*reinterpret_cast<device const vec<InT,4>*>(p + offset));

    uint copy_idx = (hv * (D / tile) + row_base / tile) * threads + tid;
    for (uint i = copy_idx; i < h * (words / 4); i += Hv * (D / tile) * threads) {
        auto src = reinterpret_cast<device const uint4*>(packed);
        auto dst = reinterpret_cast<device uint4*>(new_records);
        dst[i] = src[i];
    }
    for (uint i = tid; i < cap * tile; i += threads) {
        uint j = i / tile;
        uint row = row_base + i % tile;
        packed_u[i] = j < h
            ? as_type<float>(packed[j * words + U + hv * D + row])
            : 0.0f;
    }

    if (row_base == 0) {
        uint index = hk * (D / 2) + lane * 2;
        if (sg < 4 && (hv % 2) == 0) {
            auto src = reinterpret_cast<device const uint2*>(k + offset);
            auto dst = reinterpret_cast<device uint2*>(new_records + (h + t) * words + index);
            *dst = GDN_VALID(t) ? *src : uint2(0);
        }
        if (lane == 0 && sg < 4) {
            auto out = new_records + (h + t) * words + G;
            bool valid = GDN_VALID(t);
            out[hv] = as_type<uint>(valid ? float(g[t * Hv + hv]) : 1.0f);
            out[Hv + hv] = as_type<uint>(valid ? float(beta[t * Hv + hv]) : 0.0f);
        }
    }
    // Walk backwards to form the decay from each correction to t.
    // The residual decay scales the checkpoint projection.
    float decay = 1.0f;
    for (int j = int(t); j >= 0; --j) {
        if (GDN_VALID(j)) {
            auto p_key = reinterpret_cast<device const vec<InT,4>*>(k + (j * Hk + hk) * D + d);
            float dot_v = simd_sum(dot(float4(*p_key), p_value));
            if (lane == 0) draft_terms[j * 8 + sg] = dot_v * decay;
            decay *= float(g[j * Hv + hv]);
        } else if (lane == 0) {
            draft_terms[j * 8 + sg] = 0.0f;
        }
    }

    for (int j = int(h) - 1; j >= 0; --j) {
        auto rec = packed + uint(j) * words;
        auto key = reinterpret_cast<device const vec<InT,4>*>(rec + hk * (D / 2) + lane * 2);
        float gram = simd_sum(dot(float4(*key), p_value));
        if (lane == 0) previous_terms[j * 8 + sg] = gram * decay;
        decay *= as_type<float>(rec[G + hv]);
    }
    for (uint j = h + lane; j < cap; j += 32) previous_terms[j * 8 + sg] = 0.0f;
    for (uint i = 0; i < 4; ++i) projection[(d + i) * 8 + sg] = p_value[i] * decay;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // [S_ckpt | U_committed] times the joined 8-column projection.
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
    auto state = checkpoint + (hv * D + row_base + sg * 8) * D;
    #pragma unroll
    for (uint col = 0; col < D; col += 8) {
        simdgroup_float8x8 lhs, rhs;
        simdgroup_load(lhs, state + col, D);
        simdgroup_load(rhs, projection + col * 8, 8);
        simdgroup_multiply_accumulate(acc, lhs, rhs, acc);
    }
    for (uint j = 0; j < h; j += 8) {
        simdgroup_float8x8 lhs, rhs;
        simdgroup_load(lhs, packed_u + j * tile + sg * 8, tile, ulong2(0), true);
        simdgroup_load(rhs, previous_terms + j * 8, 8);
        simdgroup_multiply_accumulate(acc, lhs, rhs, acc);
    }
    simdgroup_store(acc, projected + sg * 8 * 8, 8);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Four causal substitutions produce draft corrections and outputs.
    if (tid < tile) {
        auto pp = projected + tid * 8;
        uint row = row_base + tid;
        float corrections[4];
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            if (GDN_VALID(s)) {
                uint vo = (s * Hv + hv) * D + row;
                float mem = pp[s];
                float out = pp[4 + s];
                #pragma unroll
                for (uint j = 0; j < s; ++j) {
                    mem = fma(corrections[j], draft_terms[j * 8 + s], mem);
                    out = fma(corrections[j], draft_terms[j * 8 + 4 + s], out);
                }
                float u = (float(v[vo]) - mem) * float(beta[s * Hv + hv]);
                corrections[s] = u;
                y[vo] = InT(fma(u, draft_terms[s * 8 + 4 + s], out));
            } else {
                corrections[s] = 0.0f;
                y[(s * Hv + hv) * D + row] = InT(0);
            }
            new_records[(h + s) * words + U + hv * D + row] = as_type<uint>(corrections[s]);
        }
    }
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gdn_projected_{int(masked)}{int(history)}",
        input_names=[
            "checkpoint",
            *(["packed", "h"] if history else []),
            "q",
            "k",
            "v",
            "g",
            "beta",
            *(["mask"] if masked else []),
        ],
        output_names=["y", "new_records"],
        header="#include <metal_simdgroup_matrix>\n",
        source=source,
    )


class _ReplayRow:
    """One checkpoint and a token-major B1 buffer with a committed cursor."""

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.records = None
        self.length = 0
        self.pending = None
        self.before_flush = ()
        self.input_dtype = None
        self.key_heads = None

    def _run(self, records, h, flush, verify=(), mask=None):
        _, hv, dv, dk = self.checkpoint.shape
        hk = self.key_heads
        words = (hk * dk // 2 + hv * dv + 2 * hv + 3) & ~3
        inputs = [self.checkpoint, *([records, h] if h else []), *verify]
        if mask is not None:
            inputs.append(mask)
        shapes = [self.checkpoint.shape] if flush else []
        dtypes = [mx.float32] if flush else []
        if verify:
            prefix = 0 if flush else h
            shapes += [(1, VERIFY_TOKENS, hv, dv), (prefix + VERIFY_TOKENS, words)]
            dtypes += [self.input_dtype, mx.uint32]
        rows = 16 if dv % 16 == 0 else 4
        staged = 5 <= h <= 16 and dk == 128
        if verify and not flush and h <= 16 and (hk, hv, dk, dv) == (16, 32, 128, 128):
            return _projected_kernel(mask is not None, bool(h))(
                inputs=inputs,
                template=[("InT", self.input_dtype)],
                grid=(256, 2, hv),
                threadgroup=(256, 1, 1),
                output_shapes=shapes,
                output_dtypes=dtypes,
            )
        return _kernel(bool(verify), flush, mask is not None, bool(h), staged)(
            inputs=inputs,
            template=[
                ("InT", self.input_dtype),
                ("Hk", hk),
                ("Hv", hv),
                ("Dk", dk),
                ("Dv", dv),
                ("ROWS", rows),
            ],
            grid=(32, dv, hv),
            threadgroup=(32, rows, 1),
            output_shapes=shapes,
            output_dtypes=dtypes,
        )

    def verify(self, window, inputs, mask):
        self.input_dtype = inputs[0].dtype
        self.key_heads = inputs[0].shape[2]
        flush = self.length + VERIFY_TOKENS > window
        outputs = self._run(self.records, self.length, flush, inputs, mask)
        if flush:
            self.before_flush = (self.checkpoint, self.records, self.length)
            self.checkpoint, *outputs = outputs
            self.length = 0
            self.records = None
        output, self.pending = outputs
        return output

    def materialize(self):
        if self.length:
            (self.checkpoint,) = self._run(self.records, self.length, flush=True)
            self.records = None
            if self.pending is not None:
                self.pending = self.pending[self.length :]
            self.length = 0
        return self.checkpoint


class GDNReplay:
    """GDN checkpoints and committed prefixes for a batch of independent rows.

    A record packs activation-precision keys and FP32 corrections and gates.
    The correction already includes beta, which is also stored for inspection.
    Each non-flush dispatch carries over the compact committed prefix into
    its new B1 output because MLX custom kernels allocate immutable outputs.
    Rejection moves the committed cursor without dispatching a kernel.
    """

    def __init__(self, checkpoint, window=DEFAULT_WINDOW):
        if window < VERIFY_TOKENS:
            raise ValueError("The GDN replay window must hold at least 4 tokens.")
        self.window = window
        batch = checkpoint.shape[0]
        self._rows = [
            _ReplayRow(checkpoint if batch == 1 else checkpoint[b : b + 1])
            for b in range(batch)
        ]

    @property
    def lengths(self):
        return tuple(row.length for row in self._rows)

    @property
    def batch_size(self):
        return len(self._rows)

    @staticmethod
    def _join(rows):
        return rows[0] if len(rows) == 1 else mx.concatenate(rows, axis=0)

    @property
    def checkpoint(self):
        return self._join([row.checkpoint for row in self._rows])

    @property
    def arrays(self):
        return tuple(
            array
            for row in self._rows
            for array in (
                row.checkpoint,
                row.records,
                row.pending,
                *row.before_flush[:2],
            )
            if array is not None
        )

    @property
    def pending(self):
        return self._rows[0].pending is not None

    def compatible(self, q, v, window):
        row = self._rows[0]
        return (
            self.window == window
            and len(self._rows) == q.shape[0]
            and row.input_dtype == q.dtype
            and row.key_heads == q.shape[2]
            and row.checkpoint.shape == (1, *v.shape[2:], q.shape[-1])
        )

    def verify(self, q, k, v, g, beta, mask=None):
        if self.pending:
            raise RuntimeError("Commit or abort the active GDN replay first.")
        inputs = (q, k, v, g, beta)
        if len(self._rows) == 1:
            return self._rows[0].verify(self.window, inputs, mask)
        try:
            return self._join(
                [
                    row.verify(
                        self.window,
                        tuple(array[b : b + 1] for array in inputs),
                        None if mask is None else mask[b : b + 1],
                    )
                    for b, row in enumerate(self._rows)
                ]
            )
        except BaseException:
            self.abort()
            raise

    def commit(self, lengths):
        if isinstance(lengths, int):
            lengths = [lengths] * len(self._rows)
        if (
            not self.pending
            or len(lengths) != len(self._rows)
            or any(not 0 <= keep <= VERIFY_TOKENS for keep in lengths)
        ):
            raise ValueError("Invalid commit for the active GDN replay.")
        for row, keep in zip(self._rows, lengths):
            row.length += keep
            row.records = row.pending if row.length else None
            row.pending = None
            row.before_flush = ()

    def abort(self):
        """Discard the tentative records, including a lazy flush if it failed."""
        for row in self._rows:
            if row.before_flush:
                row.checkpoint, row.records, row.length = row.before_flush
                row.before_flush = ()
            row.pending = None

    def materialize(self):
        """Fold committed transitions into B0, leaving tentative records intact."""
        return self._join([row.materialize() for row in self._rows])

    def preview(self):
        """Read the speculative end state without committing it."""
        if not self.pending:
            return self.materialize()
        return self._join(
            [
                row._run(row.pending, row.length + VERIFY_TOKENS, flush=True)[0]
                for row in self._rows
            ]
        )
