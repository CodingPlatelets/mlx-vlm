"""Bounded FP32 GDN checkpoint and compact transition history for MTP-3."""

import os
from functools import lru_cache
from itertools import accumulate

import mlx.core as mx

VERIFY_TOKENS = 4
DEFAULT_WINDOW = 32
_PROJECTED_SHAPE = (16, 32, 128, 128)
# Leave room in Metal's 31 buffer slots for the checkpoint, chunk ends,
# five verifier inputs, optional mask, and three outputs.
_MAX_HISTORY_CHUNKS = 20
_HISTORY_BINDINGS = (1, 2, 4, 8, 12, 16, _MAX_HISTORY_CHUNKS)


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


def _history_inputs(chunks):
    return ["ends", *(f"chunk_{i}" for i in range(chunks))] if chunks else []


def _history_source(chunks, capacity, batched):
    """Build one threadgroup-local record address per committed token."""
    if not chunks:
        return ""
    batch_offset = "size_t(b) * 4 * words + " if batched else ""
    choices = []
    for i in range(chunks):
        begin = f"ends[{i - 1}]" if i else "0"
        choices.append(
            f"if (record_id < ends[{i}]) {{\n"
            f"    records[record_id] = chunk_{i} + "
            f"({batch_offset}(record_id - {begin}) * words);\n"
            "}\n"
        )
    return f"""
        const uint h = ends[{chunks - 1}];
        device const uint* threadgroup records[{capacity}];
        const uint record_id = thread_index_in_threadgroup;
        {" else ".join(choices)}
        threadgroup_barrier(mem_flags::mem_threadgroup);
    """


@lru_cache(maxsize=None)
def _kernel(verify, flush, masked, chunks, staged, batched=False):
    inputs = ["checkpoint", *_history_inputs(chunks)]
    outputs = ["state_out"] if flush else []
    source = r"""
        uint lane = thread_index_in_simdgroup;
        uint row = thread_position_in_grid.y;
        uint hv = thread_position_in_grid.z % Hv;
        uint hk = hv / (Hv / Hk);
        constexpr uint N = Dk / 32;
        constexpr uint words = (Hk * Dk / 2 + Hv * Dv + 2 * Hv + 3) & ~3u;
    """
    source += (
        "uint b = thread_position_in_grid.z / Hv;\n"
        if batched else "constexpr uint b = 0;\n"
    )
    source += _history_source(chunks, 32 if staged else chunks * VERIFY_TOKENS, batched)
    source += r"""
        size_t offset = ((size_t(b) * Hv + hv) * Dv + row) * Dk + lane * N;
        float s[N];
        #pragma unroll
        for (uint i = 0; i < N; ++i) {
            s[i] = checkpoint[offset + i];
        }
    """
    if staged:
        source += r"""

            constexpr uint U = Hk * Dk / 2;
            constexpr uint G = U + Hv * Dv;
            uint group_row = thread_position_in_threadgroup.y;
            uint base_row = row - group_row;
            uint tid = group_row * 32 + lane;
            threadgroup vec<InT, 4> keys[32 * 32];
            threadgroup float delta[32 * ROWS];
            threadgroup float decay[32];
            for (uint i = tid; i < h * 32; i += ROWS * 32) {
                auto record = reinterpret_cast<device const vec<InT, 4>*>(
                    records[i / 32]);
                keys[i] = record[hk * 32 + i % 32];
            }
            if (tid < h) {
                decay[tid] = as_type<float>(records[tid][G + hv]);
            }
            for (uint i = tid; i < h * ROWS; i += ROWS * 32) {
                delta[i] = as_type<float>(
                    records[i / ROWS][U + hv * Dv + base_row + i % ROWS]);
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
    elif chunks:
        source += r"""
            for (uint i = 0; i < h; ++i) {
                replay_transition<InT, Hk, Hv, Dk, Dv>(
                    s, records[i], hk, hv, row, lane);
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
        for t in range(VERIFY_TOKENS):
            valid = f"mask[b * {VERIFY_TOKENS} + {t}]" if masked else "true"
            source += f"""
                size_t step{t} = size_t(b) * {VERIFY_TOKENS} + {t};
                verify_transition<InT, Hk, Hv, Dk, Dv>(
                    s, q + (step{t} * Hk + hk) * Dk, k + (step{t} * Hk + hk) * Dk,
                    v + (step{t} * Hv + hv) * Dv, float(g[step{t} * Hv + hv]),
                    float(beta[step{t} * Hv + hv]), {valid},
                    y + (step{t} * Hv + hv) * Dv, new_records + step{t} * words,
                    hk, hv, row, lane);
            """
    return mx.fast.metal_kernel(
        name=(
            f"qwen4_gdn_replay_{int(verify)}{int(flush)}{int(masked)}"
            f"_{chunks}_{int(staged)}{int(batched)}"
        ),
        input_names=inputs,
        output_names=outputs,
        header=_HEADER,
        source=source,
    )


@lru_cache(maxsize=None)
def _projected_kernel(masked, chunks, batched=False):
    # ReplaySSM Eqs. 9–11. Each threadgroup shares decay-weighted Gram
    # matrices across 64 value rows. The solve uses eight projections
    # (four keys and four queries) and four causal corrections.
    valid = "mask[b * 4 + (t)]" if masked else "true"
    source = f"#define GDN_VALID(t) {valid}\n"
    source += (
        "const uint b = threadgroup_position_in_grid.z / 32;\n"
        if batched else "constexpr uint b = 0;\n"
    )
    source += r"""
    constexpr uint D = 128;
    constexpr uint Hk = 16;
    constexpr uint Hv = 32;
    constexpr uint U = Hk * D / 2;
    constexpr uint G = U + Hv * D;
    constexpr uint words = G + 2 * Hv;
    constexpr uint tile = 64;
    constexpr uint cap = 32;
    uint tid = thread_index_in_threadgroup;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint row_base = threadgroup_position_in_grid.y * tile;
    uint hv = threadgroup_position_in_grid.z % Hv;
    uint hk = hv / 2;
    uint t = sg % 4;
    uint d = lane * 4;
    const size_t key_base = size_t(b) * 4 * Hk * D + hk * D + d;
    const size_t value_base = size_t(b) * 4 * Hv * D + hv * D;
    const size_t gate_base = size_t(b) * 4 * Hv + hv;
    const size_t offset = key_base + t * Hk * D;
    auto next = new_records + size_t(b) * 4 * words;
    """
    source += _history_source(chunks, "cap", batched) if chunks else "constexpr uint h = 0;\n"
    source += r"""
    threadgroup float projection[D * 8];
    threadgroup float previous_terms[cap * 8];
    threadgroup float draft_terms[4 * 8];
    threadgroup float packed_u[tile * cap];
    threadgroup float projected[tile * 8];

    auto p = sg < 4 ? k : q;
    float4 p_value = float4(vec<InT, 4>(
        *reinterpret_cast<device const packed_vec<InT, 4>*>(p + offset)));

    """ + (r"""
    uint padded_h = (h + 7) & ~7u;
    for (uint i = tid; i < padded_h * tile; i += 256) {
        uint j = i / tile;
        uint row = row_base + i % tile;
        packed_u[i] = j < h
            ? as_type<float>(records[j][U + hv * D + row])
            : 0.0f;
    }
    """ if chunks else "") + r"""

    if (row_base == 0) {
        uint index = hk * (D / 2) + lane * 2;
        if (sg < 4 && (hv % 2) == 0) {
            auto src = reinterpret_cast<device const packed_ushort4*>(k + offset);
            auto dst = reinterpret_cast<device uint2*>(next + t * words + index);
            *dst = GDN_VALID(t) ? as_type<uint2>(ushort4(*src)) : uint2(0);
        }
        if (lane == 0 && sg < 4) {
            auto out = next + t * words + G;
            bool valid = GDN_VALID(t);
            out[hv] = as_type<uint>(valid ? float(g[gate_base + t * Hv]) : 1.0f);
            out[Hv + hv] = as_type<uint>(valid ? float(beta[gate_base + t * Hv]) : 0.0f);
        }
    }
    // Walk backwards to form the decay from each correction to t.
    // The residual decay scales the checkpoint projection.
    float decay = 1.0f;
    for (int j = int(t); j >= 0; --j) {
        if (GDN_VALID(j)) {
            auto p_key = reinterpret_cast<device const packed_vec<InT, 4>*>(k + key_base + j * Hk * D);
            float dot_v = simd_sum(dot(float4(vec<InT, 4>(*p_key)), p_value));
            if (lane == 0) draft_terms[j * 8 + sg] = dot_v * decay;
            decay *= float(g[gate_base + j * Hv]);
        } else if (lane == 0) {
            draft_terms[j * 8 + sg] = 0.0f;
        }
    }

    """ + (r"""
    for (int j = int(h) - 1; j >= 0; --j) {
        auto rec = records[j];
        auto key = reinterpret_cast<device const vec<InT,4>*>(rec + hk * (D / 2) + lane * 2);
        float gram = simd_sum(dot(float4(*key), p_value));
        if (lane == 0) previous_terms[j * 8 + sg] = gram * decay;
        decay *= as_type<float>(rec[G + hv]);
    }
    for (uint j = h + lane; j < padded_h; j += 32) previous_terms[j * 8 + sg] = 0.0f;
    """ if chunks else "") + r"""
    for (uint i = 0; i < 4; ++i) projection[(d + i) * 8 + sg] = p_value[i] * decay;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // [S_ckpt | U_committed] times the joined 8-column projection.
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
    auto state = checkpoint + ((size_t(b) * Hv + hv) * D + row_base + sg * 8) * D;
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
                size_t vo = value_base + s * Hv * D + row;
                float mem = pp[s];
                float out = pp[4 + s];
                #pragma unroll
                for (uint j = 0; j < s; ++j) {
                    mem = fma(corrections[j], draft_terms[j * 8 + s], mem);
                    out = fma(corrections[j], draft_terms[j * 8 + 4 + s], out);
                }
                float u = (float(v[vo]) - mem) * float(beta[gate_base + s * Hv]);
                corrections[s] = u;
                y[vo] = InT(fma(u, draft_terms[s * 8 + 4 + s], out));
            } else {
                corrections[s] = 0.0f;
                y[value_base + s * Hv * D + row] = InT(0);
            }
            next[s * words + U + hv * D + row] = as_type<uint>(corrections[s]);
        }
    }
    """
    return mx.fast.metal_kernel(
        name=f"qwen4_gdn_projected_{int(masked)}_{chunks}_{int(batched)}",
        input_names=[
            "checkpoint",
            *_history_inputs(chunks),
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


def _run_replay(checkpoint, records, input_dtype, hk, flush, verify=(), mask=None):
    # Highly rejected rounds can exhaust Metal's direct buffer slots before
    # the token window fills. Fold older chunks into an intermediate B0 while
    # preserving the committed history and cursor for rollback.
    while len(records) > _MAX_HISTORY_CHUNKS:
        (checkpoint,) = _run_replay(
            checkpoint, records[:_MAX_HISTORY_CHUNKS], input_dtype, hk, flush=True
        )
        records = records[_MAX_HISTORY_CHUNKS:]

    batch, hv, dv, dk = checkpoint.shape
    ends = tuple(accumulate(keep for _, keep in records))
    h = ends[-1] if ends else 0
    inputs = [checkpoint]
    chunks = 0
    if records:
        chunks = next(n for n in _HISTORY_BINDINGS if n >= len(records))
        pad = chunks - len(records)
        inputs.append(mx.array(ends + (h,) * pad, dtype=mx.uint32))
        inputs.extend(array for array, _ in records)
        inputs.extend([records[-1][0]] * pad)
    inputs.extend(verify)
    if mask is not None:
        inputs.append(mask)
    shapes = [checkpoint.shape] if flush else []
    dtypes = [mx.float32] if flush else []
    if verify:
        words = (hk * dk // 2 + hv * dv + 2 * hv + 3) & ~3
        record_shape = (VERIFY_TOKENS, words)
        if batch > 1:
            record_shape = (batch, *record_shape)
        shapes += [(batch, VERIFY_TOKENS, hv, dv), record_shape]
        dtypes += [input_dtype, mx.uint32]
    if verify and not flush and h <= 32 and (hk, hv, dk, dv) == _PROJECTED_SHAPE:
        return _projected_kernel(mask is not None, chunks, batch > 1)(
            inputs=inputs,
            template=[("InT", input_dtype)],
            grid=(256, 2, batch * hv),
            threadgroup=(256, 1, 1),
            output_shapes=shapes,
            output_dtypes=dtypes,
        )
    rows = 16 if dv % 16 == 0 else 4
    staged = 5 <= h <= 32 and dk == 128
    return _kernel(bool(verify), flush, mask is not None, chunks, staged, batch > 1)(
        inputs=inputs,
        template=[
            ("InT", input_dtype),
            ("Hk", hk),
            ("Hv", hv),
            ("Dk", dk),
            ("Dv", dv),
            ("ROWS", rows),
        ],
        grid=(32, dv, batch * hv),
        threadgroup=(32, rows, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )


class _ReplayRow:
    """One checkpoint and immutable B1 chunks with accepted prefix lengths."""

    def __init__(self, checkpoint):
        self.checkpoint = checkpoint
        self.records = ()
        self.length = 0
        self.pending = None
        self.before_flush = ()
        self.input_dtype = None
        self.key_heads = None

    def _run(self, records, flush, verify=(), mask=None):
        return _run_replay(
            self.checkpoint, records, self.input_dtype, self.key_heads, flush, verify, mask
        )

    def verify(self, window, inputs, mask):
        self.input_dtype = inputs[0].dtype
        self.key_heads = inputs[0].shape[2]
        flush = self.length + VERIFY_TOKENS > window
        outputs = self._run(self.records, flush, inputs, mask)
        if flush:
            self.before_flush = (self.checkpoint, self.records, self.length)
            self.checkpoint, *outputs = outputs
            self.length = 0
            self.records = ()
        output, self.pending = outputs
        return output

    def materialize(self):
        if self.length:
            (self.checkpoint,) = self._run(self.records, flush=True)
            self.records = ()
            self.length = 0
        return self.checkpoint


class GDNReplay:
    """GDN checkpoints and committed prefixes for a batch of independent rows.

    A record packs activation-precision keys and FP32 corrections and gates.
    The correction already includes beta, which is also stored for inspection.
    Each verify dispatch writes a fresh four-record B1 chunk. Commit appends
    an accepted prefix by reference, and abort discards the tentative chunk.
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
        self._batched_checkpoint = (
            checkpoint, tuple(row.checkpoint for row in self._rows)
        )
        self._batched_records = ()
        self._batched_pending = None
        self._batched_flush = None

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
        if self._batched_flush is not None:
            return self._batched_flush
        if self._batched_checkpoint is not None and not any(
            row.before_flush for row in self._rows
        ):
            return self._batched_checkpoint[0]
        return self._join([row.checkpoint for row in self._rows])

    @property
    def arrays(self):
        return tuple(
            array
            for row in self._rows
            for array in (
                row.checkpoint,
                row.pending,
                *(record for record, _ in row.records),
                *(
                    (row.before_flush[0], *(record for record, _ in row.before_flush[1]))
                    if row.before_flush else ()
                ),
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

    def _verify_batch(self, inputs, mask, h):
        q = inputs[0]
        hk = q.shape[2]
        checkpoint = self._batched_checkpoint[0]
        flush = h + VERIFY_TOKENS > self.window
        outputs = _run_replay(
            checkpoint, self._batched_records, q.dtype, hk, flush, inputs, mask
        )
        if flush:
            self._batched_flush, *outputs = outputs
        output, records = outputs
        self._batched_pending = records
        for b, row in enumerate(self._rows):
            if self._batched_flush is not None:
                row.before_flush = (row.checkpoint, row.records, row.length)
                row.checkpoint = self._batched_flush[b : b + 1]
                row.records = ()
                row.length = 0
            row.input_dtype, row.key_heads = q.dtype, hk
            row.pending = records[b]
        return output

    def verify(self, q, k, v, g, beta, mask=None):
        if self.pending:
            raise RuntimeError("Commit or abort the active GDN replay first.")
        inputs = (q, k, v, g, beta)
        if len(self._rows) == 1:
            return self._rows[0].verify(self.window, inputs, mask)
        try:
            h = self._rows[0].length
            if (
                self._batched_checkpoint is not None
                and self._batched_records is not None
                and (q.shape[2], v.shape[2], q.shape[3], v.shape[3]) == _PROJECTED_SHAPE
            ):
                # Both inputs already have a batch allocation. Keep ragged
                # histories on the row path instead of copying B0 to join them.
                return self._verify_batch(inputs, mask, h)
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
            if keep:
                row.length += keep
                row.records += ((row.pending, keep),)
            row.pending = None
            row.before_flush = ()
        if self._batched_flush is not None:
            self._batched_checkpoint = (
                self._batched_flush, tuple(row.checkpoint for row in self._rows)
            )
            self._batched_flush = None
            self._batched_records = ()
        elif self._batched_checkpoint is not None and any(
            row.checkpoint is not state
            for row, state in zip(self._rows, self._batched_checkpoint[1])
        ):
            self._batched_checkpoint = None
            self._batched_records = None
        if any(lengths):
            if self._batched_pending is not None and all(
                keep == lengths[0] for keep in lengths
            ):
                self._batched_records += ((self._batched_pending, lengths[0]),)
            else:
                self._batched_records = None
        self._batched_pending = None

    def abort(self):
        """Discard the tentative records, including a lazy flush if it failed."""
        for row in self._rows:
            if row.before_flush:
                row.checkpoint, row.records, row.length = row.before_flush
                row.before_flush = ()
            row.pending = None
        self._batched_pending = None
        self._batched_flush = None

    def materialize(self):
        """Fold committed transitions into B0, leaving tentative records intact."""
        if any(row.length for row in self._rows):
            self._batched_checkpoint = None
            self._batched_records = None
            self._batched_pending = None
        return self._join([row.materialize() for row in self._rows])

    def preview(self):
        """Read the speculative end state without committing it."""
        if not self.pending:
            return self.materialize()
        return self._join(
            [
                row._run((*row.records, (row.pending, VERIFY_TOKENS)), flush=True)[0]
                for row in self._rows
            ]
        )
