"""Qwen4 QSA caches, including the indexer's independently appended history."""

from contextlib import contextmanager
from dataclasses import replace
from math import ceil
from weakref import WeakSet

import mlx.core as mx
from mlx.utils import tree_map

from ...kv_quant import (
    NVFP4_BITS,
    NVFP4_GROUP_SIZE,
    NVFP4_SCHEME,
    resolve_qsa_indexer_kv_dtype,
)
from ..cache import (
    BatchKVCache,
    BatchQuantizedKVCache,
    KVCache,
    QuantizedKVCache,
    _kv_memory_profile,
    cache_nbytes,
    dynamic_roll,
)
from .qsa_kernel import _FP8_ENCODE_HEADER, _metal_available, _metal_kernel


_NVFP4_APPEND_HEADER = _FP8_ENCODE_HEADER + r"""
inline uint qsa_encode_e2m1(float value) {
    if (isnan(value)) return 7u;
    const float x = abs(value);
    const uint sign = signbit(value) ? 8u : 0u;
    const uint magnitude = uint(x > 0.25f) + uint(x >= 0.75f) + uint(x > 1.25f)
        + uint(x >= 1.75f) + uint(x > 2.5f) + uint(x >= 3.5f) + uint(x > 5.0f);
    return sign | magnitude;
}
"""

_NVFP4_APPEND_SOURCE = r"""
    const uint d = thread_position_in_grid.x;
    const uint rows = keys_shape[2];
    const uint row = thread_position_in_grid.y;
    const uint token = row % rows;
    const uint head = (row / rows) % keys_shape[1];
    const uint batch = row / (rows * keys_shape[1]);
    const bool value_plane = thread_position_in_grid.z != 0;
    const float x = value_plane
        ? float(values[qsa_row(values_strides, batch, head, token) + d * values_strides[3]])
        : float(keys[qsa_row(keys_strides, batch, head, token) + d * keys_strides[3]]);
    const uint lane = thread_index_in_simdgroup;
    const float max_l = simd_max(lane < 16 ? abs(x) : 0.0f);
    const float max_r = simd_max(lane >= 16 ? abs(x) : 0.0f);
    const uchar scale = qsa_encode_e4m3((lane < 16 ? max_l : max_r) / 6.0f);
    const float decoded = float(qsa_e4m3_half(scale));
    const uint nibble = qsa_encode_e2m1(x * (decoded == 0.0f ? 0.0f : 1.0f / decoded));
    uint word = nibble << ((lane % 8u) * 4u);
    word |= simd_shuffle_xor(word, ushort(1));
    word |= simd_shuffle_xor(word, ushort(2));
    word |= simd_shuffle_xor(word, ushort(4));
    const size_t index = size_t(row) * D + d;
    if ((d & 15u) == 0u) {
        if (value_plane) value_scales[index / 16] = scale;
        else key_scales[index / 16] = scale;
    }
    if ((d & 7u) == 0u) {
        if (value_plane) value_codes[index / 8] = word;
        else key_codes[index / 8] = word;
    }
"""


def _pack_nvfp4_tails(keys, values):
    if (
        keys.shape != values.shape
        or keys.dtype != values.dtype
        or keys.dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or keys.ndim != 4
        or not keys.size
        or not 1 <= keys.shape[2] <= 8
        or keys.shape[-1] < 32
        or keys.shape[-1] % 32
        or not _metal_available()
    ):
        return None
    batch, heads, tokens, dim = keys.shape
    codes_shape = (batch, heads, tokens, dim // 8)
    scales_shape = (batch, heads, tokens, dim // 16)
    kernel = _metal_kernel(
        "nvfp4_pack_tails", ("keys", "values"),
        ("key_codes", "key_scales", "value_codes", "value_scales"),
        _NVFP4_APPEND_SOURCE, _NVFP4_APPEND_HEADER,
    )
    kc, ks, vc, vs = kernel(
        inputs=[keys, values],
        template=[("D", dim)],
        grid=(dim, batch * heads * tokens, 2),
        threadgroup=(32, 1, 1),
        output_shapes=[codes_shape, scales_shape, codes_shape, scales_shape],
        output_dtypes=[mx.uint32, mx.uint8, mx.uint32, mx.uint8],
    )
    return (kc, ks), (vc, vs)


def _pad(x, left, right, axis):
    if not (left or right):
        return x
    padding = [(0, 0)] * x.ndim
    padding[axis] = (left, right)
    return mx.pad(x, padding)


def _reserve(x, needed, axis, step):
    capacity = x.shape[axis]
    if needed <= capacity:
        return x
    rounded = (needed + step - 1) // step * step
    return _pad(x, 0, rounded - capacity, axis)


def _restore_write_input(buffer):
    """Recover the evaluated source still owned by a failed append graph."""
    constants = {}
    sources = {}
    output = None

    def inspect(node):
        nonlocal output
        if node["type"] == "outputs":
            output = node["outputs"][0][0]
        elif node["type"] == "constants":
            constants.update(node["constants"])
        elif node["type"] == "primitive":
            if node["name"] in ("SliceUpdate", "ScatterAxis"):
                sources[node["outputs"][0][0]] = node["inputs"][0][0]
            elif node["name"] == "Depends":
                for result, source in zip(node["outputs"], node["inputs"]):
                    sources[result[0]] = source[0]

    # The first input stays alive in the failed graph. Access it only on
    # failure so the usual update can donate its descriptor's backing.
    mx.export_function(inspect, lambda: buffer)
    source = output
    while source in sources:
        source = sources[source]
    if source != output:
        buffer[...] = constants[source]


@contextmanager
def _speculative_writes(guarded):
    if not guarded:
        yield None
        return

    pending, in_place = [], []

    def track(candidate, *, reuse_wrapper=False):
        pending.append(candidate)
        if reuse_wrapper:
            in_place.append(candidate)

    try:
        yield track
        # Submit related planes together to share the Metal command buffer.
        _submit_speculative_write(*pending)
    except BaseException:
        for buffer in in_place:
            _restore_write_input(buffer)
        raise


def _write(x, values, start, axis, step, min_capacity=0, *, track=None):
    previous = x
    end = start + values.shape[axis]
    needed = max(end, min_capacity)
    if x is None:
        shape = list(values.shape)
        shape[axis] = (needed + step - 1) // step * step
        x = mx.zeros(shape, dtype=values.dtype)
    else:
        x = _reserve(x, needed, axis, step)
    index = [slice(None)] * x.ndim
    index[axis] = slice(start, end)
    if track is not None and x is previous:
        if values.shape[axis] == x.shape[axis]:
            # MLX replaces the descriptor outright for a full slice. Keep
            # the original wrapper because there is no SliceUpdate input.
            x = mx.array(x)
        else:
            _submit_speculative_write(x)
    if track is not None:
        track(x, reuse_wrapper=x is previous)
    x[tuple(index)] = values
    return x


def _short_row_indices(starts, width):
    if 0 < width <= 8 and min(starts) != max(starts):
        return mx.array([list(range(start, start + width)) for start in starts], dtype=mx.int32)
    return None


def _write_rows(
    buffer, values, starts, row_axis, token_axis, step, min_capacity=0, tokens=None,
    *, track=None,
):
    """Scatter only the incoming suffix; equal tails use one slice update."""
    if min(starts) == max(starts):
        return _write(
            buffer, values, starts[0], token_axis, step, min_capacity, track=track
        )
    previous = buffer
    width = values.shape[token_axis]
    needed = max(max(starts) + width, min_capacity)
    if buffer is None:
        shape = list(values.shape)
        shape[token_axis] = ceil(needed / step) * step
        buffer = mx.zeros(shape, dtype=values.dtype)
    else:
        buffer = _reserve(buffer, needed, token_axis, step)
    if tokens is None:
        tokens = _short_row_indices(starts, width)
    if tokens is None:
        tokens = mx.array(starts)[:, None] + mx.arange(width)
    if row_axis == -2 and values.ndim == 3:
        tokens = tokens[None]
    elif token_axis == 2:
        tokens = tokens[:, None, :, None]
    elif token_axis == 1:
        tokens = tokens[..., None]
    if track is not None and buffer is previous:
        _submit_speculative_write(buffer)
    candidate = mx.put_along_axis(buffer, tokens, values, axis=token_axis)
    if buffer is previous and candidate.shape == buffer.shape:
        # Whole-array assignment just replaces the descriptor in MLX. The
        # old descriptor is now held only by ScatterAxis and can be donated.
        buffer[...] = candidate
        candidate = buffer
    if track is not None:
        track(candidate, reuse_wrapper=candidate is previous)
    return candidate


def _position_rank(x, dimensions, axes=3):
    if x.ndim == dimensions:
        return x
    if x.ndim == 2 and dimensions == 3:
        return mx.broadcast_to(x[None], (axes, *x.shape))
    raise ValueError(f"Unsupported QSA position shape {x.shape}")


def _copy_arrays(value):
    return tree_map(lambda x: mx.array(x) if isinstance(x, mx.array) else x, value)


def _cache_planes(value):
    return tuple(value) if isinstance(value, list) else value


def _submit_speculative_write(*arrays):
    evaluate = mx.async_eval if _metal_available() else mx.eval
    evaluate(*arrays)


def _stage_speculative_suffix(guarded, *arrays):
    if guarded:
        # Catch lazy pack and producer errors before they can become a cache
        # descriptor's dependency. Submit only the new suffix on Metal.
        _submit_speculative_write(*arrays)


class _QSAIndexerCache:
    preserve_auxiliary_kv_state = True

    def _init_indexer(self, indexer_kv_dtype):
        self.indexer_kv_dtype = resolve_qsa_indexer_kv_dtype(indexer_kv_dtype)
        self._index_keys = self._index_positions = self._index_blocks = None
        self.index_offset = self._index_block_count = 0
        self.index_block_ratio = None
        self._prefill_capacity = 0

    def reserve(self, min_capacity_tokens):
        """Allocate each plane on its next write, when its layout is known."""
        self._prefill_capacity = max(self._prefill_capacity, int(min_capacity_tokens))

    def reserve_prefill(self, additional_tokens):
        storage = self._kv_storage
        end = storage.offset if storage is self else storage._idx
        self.reserve(max(end, self.index_offset) + int(additional_tokens))

    @property
    def index_keys(self):
        if self._index_keys is not None:
            if self.index_offset == self._index_keys.shape[1]:
                return self._index_keys
            return self._index_keys[:, : self.index_offset]

    @index_keys.setter
    def index_keys(self, value):
        self._index_keys = value
        self.index_offset = 0 if value is None else value.shape[1]

    @property
    def index_position_ids(self):
        if self._index_positions is not None:
            if self.index_offset == self._index_positions.shape[-1]:
                return self._index_positions
            return self._index_positions[..., : self.index_offset]

    @index_position_ids.setter
    def index_position_ids(self, value):
        self._index_positions = value

    @property
    def index_block_keys(self):
        if self._index_blocks is not None:
            if self._index_block_count == self._index_blocks.shape[2]:
                return self._index_blocks
            return self._index_blocks[:, :, : self._index_block_count, :]

    @index_block_keys.setter
    def index_block_keys(self, value):
        self._index_blocks = value
        self._index_block_count = 0 if value is None else value.shape[2]

    def update_indexer(self, keys, position_ids):
        if position_ids.ndim not in (2, 3) or position_ids.shape[-2:] != keys.shape[:2]:
            raise ValueError("QSA index positions must match the batch and token axes")
        previous = self._index_positions
        if previous is not None:
            if previous.ndim == 3 and position_ids.ndim == 2:
                position_ids = _position_rank(position_ids, 3, previous.shape[0])
            elif previous.ndim == 2 and position_ids.ndim == 3:
                previous = _position_rank(previous, 3, position_ids.shape[0])
        guarded = self._speculative_write_guarded
        if self._index_keys is not None or previous is not None:
            _stage_speculative_suffix(guarded, keys, position_ids)
        start = self.index_offset
        with _speculative_writes(guarded) as track:
            index_keys = _write(
                self._index_keys, keys, start, 1, self.step, self._prefill_capacity,
                track=track,
            )
            index_positions = _write(
                previous, position_ids, start, -1, self.step, self._prefill_capacity,
                track=track,
            )
        self._index_keys, self._index_positions = index_keys, index_positions
        self.index_offset += keys.shape[1]
        return self.index_keys, self.index_position_ids

    def encode_index_blocks(self, keys):
        return mx.to_fp8(keys) if self.indexer_kv_dtype == "fp8" else keys

    def append_index_blocks(self, keys, ratio, *, encoded=False):
        if not encoded:
            keys = self.encode_index_blocks(keys)
        guarded = self._speculative_write_guarded
        if self._index_blocks is not None:
            _stage_speculative_suffix(guarded, keys)
        if self.index_block_ratio != ratio:
            self.clear_index_blocks()
        start = self._index_block_count
        with _speculative_writes(guarded) as track:
            index_blocks = _write(
                self._index_blocks, keys, start, 2, max(1, self.step // ratio),
                self._prefill_capacity // ratio, track=track,
            )
        self._index_blocks = index_blocks
        self._index_block_count += keys.shape[2]
        self.index_block_ratio = ratio
        return self.index_block_keys

    def clear_index_blocks(self):
        self.index_block_keys = None
        self.index_block_ratio = None

    def trim_index_blocks_to(self, count):
        self._index_block_count = max(0, min(count, self._index_block_count))

    def trim_indexer_to(self, length):
        self.index_offset = max(0, min(self.index_offset, int(length)))
        if self.index_block_ratio:
            valid_complete_blocks = self.index_offset // self.index_block_ratio
            self.trim_index_blocks_to(valid_complete_blocks)

    @property
    def _index_state(self):
        return (
            self.index_keys,
            self.index_position_ids,
            self.index_block_keys,
            self.index_block_ratio,
        )

    @_index_state.setter
    def _index_state(self, state):
        if len(state) == 2:
            state = (*state, None, None)
        (
            self.index_keys,
            self.index_position_ids,
            self.index_block_keys,
            self.index_block_ratio,
        ) = state

    def _index_row(self, row, start=0, end=None):
        keys, positions, blocks, ratio = self._index_state
        if keys is not None:
            keys = keys[row : row + 1, start:end]
            positions = positions[..., row : row + 1, start:end]
        if blocks is not None and keys is not None and ratio:
            valid = keys.shape[1] // ratio
            blocks = blocks[row : row + 1, :, :valid]
        else:
            blocks = ratio = None
        return keys, positions, blocks, ratio

    def _filter_index(self, rows, trim_left=0):
        if self._index_keys is not None:
            self._index_keys = self._index_keys[rows, trim_left:]
            self._index_positions = self._index_positions[..., rows, trim_left:]
            self.index_offset = max(0, self.index_offset - trim_left)
        if self._index_blocks is not None:
            self._index_blocks = self._index_blocks[rows]

    @property
    def _kv_storage(self):
        return self

    @property
    def _speculative_write_guarded(self):
        return bool(getattr(self._kv_storage, "_rollback_guards", ()))

    def evaluation_state(self):
        """Return owning buffers for submission without making prefix views."""
        storage = self._kv_storage
        return (
            storage.keys,
            storage.values,
            self._index_keys,
            self._index_positions,
            self._index_blocks,
        )

    def speculative_rollback(self):
        # QSA only writes at or beyond its current row ends. Preserve the
        # cursors and existing array wrappers without pinning their buffers.
        storage = self._kv_storage
        guards = None
        if isinstance(storage, _NVFP4Storage):
            guards = getattr(storage, "_rollback_guards", None)
            if guards is None:
                guards = storage._rollback_guards = WeakSet()
        layer_state = self.__dict__.copy()
        storage_state = storage.__dict__.copy() if storage is not self else None

        def restore():
            # Guarded writes have been submitted or recovered before reaching
            # here. Keep compatible capacity and hide rejected suffixes.
            for name in ("_index_keys", "_index_positions", "_index_blocks"):
                old, new = layer_state[name], getattr(self, name)
                same_layout = name != "_index_blocks" or (
                    self.index_block_ratio == layer_state["index_block_ratio"]
                )
                if (
                    same_layout and old is not None and new is not None
                    and old.ndim == new.ndim and old.dtype == new.dtype
                ):
                    layer_state[name] = new
            original = layer_state if storage_state is None else storage_state
            for name in ("keys", "values"):
                if original[name] is not None:
                    original[name] = getattr(storage, name)
            self.__dict__.clear()
            self.__dict__.update(layer_state)
            if storage_state is not None:
                storage.__dict__.clear()
                storage.__dict__.update(storage_state)

        if guards is not None:
            # The verifier and drafter own these callbacks until commit or
            # abort. A weak guard adds no reference to a cache plane.
            guards.add(restore)
        return restore

    def prefix_cache_snapshot(self):
        return {"state": self.state, "meta_state": self.meta_state}

    def prefix_cache_restore(self, snapshot):
        # APC already detached and scheduled these arrays for producer-side
        # evaluation. Keep the payload without constructing another graph.
        self.state = snapshot["state"]
        self.meta_state = snapshot["meta_state"]

    def prefix_cache_reserve(self, min_capacity_tokens):
        storage = self._kv_storage
        reserve = lambda x: _reserve(x, min_capacity_tokens, 2, self.step)
        if storage.keys is not None:
            storage.keys = tree_map(reserve, storage.keys)
            storage.values = tree_map(reserve, storage.values)
        if self._index_keys is not None:
            self._index_keys = _reserve(
                self._index_keys, min_capacity_tokens, 1, self.step
            )
            self._index_positions = _reserve(
                self._index_positions, min_capacity_tokens, -1, self.step
            )
        if self._index_blocks is not None and self.index_block_ratio:
            ratio = self.index_block_ratio
            self._index_blocks = _reserve(
                self._index_blocks,
                min_capacity_tokens // ratio,
                2,
                max(1, self.step // ratio),
            )
        return (
            storage.keys,
            storage.values,
            self._index_keys,
            self._index_positions,
            self._index_blocks,
        )

    @property
    def nbytes(self):
        storage = self._kv_storage
        return cache_nbytes(
            (
                storage.keys,
                storage.values,
                self._index_keys,
                self._index_positions,
                self._index_blocks,
            )
        )

    def memory_profile(self, token_count):
        storage = self._kv_storage
        profile = _kv_memory_profile(storage, token_count)
        key_rate = position_rate = block_rate = 0
        ratio = self.index_block_ratio or 1
        if self._index_keys is not None and self._index_keys.shape[1]:
            key_rate = self._index_keys.nbytes / self._index_keys.shape[1]
            position_rate = (
                self._index_positions.nbytes / self._index_positions.shape[-1]
            )
            if self._index_blocks is not None and self._index_blocks.shape[2]:
                block_rate = self._index_blocks.nbytes / self._index_blocks.shape[2]
            else:
                block_rate = key_rate / (
                    self._index_keys.itemsize if self.indexer_kv_dtype == "fp8" else 1
                )
        block_step = max(1, self.step // ratio)
        # Standard QSA uses four tokens per block, so token-step rounding
        # covers all KV and index planes together.
        # Native NVFP4 rounds absolute endpoints to the same step as its
        # indexer. The legacy KV caches can instead grow from an unaligned
        # cursor, leaving up to one extra step beyond the rounded estimate.
        kv_slack = (
            0
            if getattr(storage, "mode", None) == NVFP4_SCHEME
            else (profile.step - 1) * profile.bytes_per_token
        )
        block_slack = 0 if self.step % ratio == 0 else (block_step - 1) * block_rate
        return replace(
            profile,
            source_bytes=self.nbytes,
            fixed_bytes=ceil(kv_slack + block_slack),
            bytes_per_token=(
                profile.bytes_per_token + key_rate + position_rate + block_rate / ratio
            ),
            step=self.step,
        )

    @classmethod
    def from_state(cls, state, meta_state):
        cache = cls()
        cache.state = _copy_arrays(state)
        cache.meta_state = meta_state
        return cache


class _QSASingleCache(_QSAIndexerCache):
    def _append_kv(self, keys, values):
        start = self.offset

        def append(planes, x):
            parts = self._pack(x)
            if isinstance(parts, tuple) and planes is None:
                codes, scales, biases = parts
                # Match QuantizedKVCache's scale dtype on initial allocation.
                parts = (codes, scales.astype(keys.dtype), biases.astype(keys.dtype))
                planes = (None,) * len(parts)
            return tree_map(
                lambda plane, part: _write(
                    plane, part, start, 2, self.step, self._prefill_capacity
                ),
                planes, parts,
            )

        self.keys, self.values = append(self.keys, keys), append(self.values, values)
        self.offset += keys.shape[2]
        return tree_map(lambda x: x[..., :self.offset, :], (self.keys, self.values))

    def update_and_fetch(self, keys, values):
        if self.offset < self._prefill_capacity:
            return self._append_kv(keys, values)
        return super().update_and_fetch(keys, values)

    @property
    def state(self):
        keys, values = (None, None) if self.keys is None else super().state
        return keys, values, *self._index_state

    @state.setter
    def state(self, state):
        self.keys, self.values = map(_cache_planes, state[:2])
        part = self.keys[0] if isinstance(self.keys, tuple) else self.keys
        self.offset = 0 if part is None else part.shape[2]
        self._index_state = state[2:]

    def size(self):
        return self.offset

    @property
    def meta_state(self):
        return self.indexer_kv_dtype

    @meta_state.setter
    def meta_state(self, value):
        # Older QSA snapshots omit this field.
        self.indexer_kv_dtype = value or "bf16"

    def trim(self, n):
        trimmed = super().trim(max(0, int(n)))
        self.trim_indexer_to(self.offset)
        return trimmed

    def trim_right(self, right_padding):
        counts = (
            [right_padding]
            if isinstance(right_padding, int)
            else [int(count) for count in right_padding]
        )
        if not counts or len(set(counts)) > 1:
            raise ValueError("Singleton QSA cache requires a uniform right trim")
        return self.trim(counts[0])

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None and any(int(x) for x in left_padding):
            raise ValueError("Singleton QSA cache does not accept left padding")
        self._right_padding = right_padding

    def finalize(self):
        padding = getattr(self, "_right_padding", None)
        if padding is not None:
            self.trim_right(padding)
            self._right_padding = None

    def extract(self, idx):
        part = self.keys[0] if isinstance(self.keys, tuple) else self.keys
        if part is None:
            part = self._index_keys
        idx = _row_index(idx, 1 if part is None else part.shape[0])
        keys, values = self.state[:2]
        select = lambda x: mx.contiguous(x[idx : idx + 1])
        if keys is not None:
            keys, values = tree_map(select, (keys, values))
        state = (keys, values, *self._index_row(idx))
        return type(self).from_state(state, self.meta_state)

    def filter(self, batch_indices):
        batch_indices = mx.array(batch_indices, dtype=mx.int32)
        if self.keys is not None:
            self.keys, self.values = tree_map(
                lambda x: x[batch_indices], (self.keys, self.values)
            )
        self._filter_index(batch_indices)

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        return cls.batch_type.merge(caches, prefix_lens=prefix_lens)

    def prefix_cache_merge(self, rows, prefix_lens):
        if not all(type(row) is type(self) for row in rows):
            return None
        return self.merge(rows, prefix_lens=prefix_lens)

    def _batch_kwargs(self):
        return {"indexer_kv_dtype": self.indexer_kv_dtype}

    def to_batch(self, left_padding):
        padding = [int(pad) for pad in left_padding]
        batch = self.batch_type(padding, **self._batch_kwargs())
        if self.empty() and self.index_keys is None:
            return batch
        if len(padding) != 1:
            raise ValueError("A warm QSA cache can only seed one batch row")
        pad = padding[0]
        keys, values = self.state[:2]
        kv_state = (None, None, mx.array([self.offset]), batch.left_padding)
        if keys is not None:
            keys, values = tree_map(lambda x: _pad(x, pad, 0, 2), (keys, values))
            kv_state = (keys, values, *kv_state[2:])
        index, positions, blocks, ratio = self._index_state
        if index is not None:
            index = _pad(index, pad, 0, 1)
            positions = _pad(positions, pad, 0, -1)
        block_count = 0 if blocks is None else blocks.shape[2]
        tails = (
            (self.offset + pad if keys is not None else 0,),
            (self.index_offset + pad if index is not None else 0,),
            (block_count,), tuple(padding),
        )
        batch.state = _copy_arrays((kv_state, index, positions, blocks, ratio, tails))
        return batch


class QSAKVCache(_QSASingleCache, KVCache):
    """Floating-point KV planes and the QSA indexer state."""

    def __init__(self, *, indexer_kv_dtype=None):
        super().__init__()
        self._init_indexer(indexer_kv_dtype)

    def _pack(self, x):
        return x

    def to_quantized(self, group_size=64, bits=4):
        base = super().to_quantized(group_size=group_size, bits=bits)
        cache = QSAQuantizedKVCache(group_size, bits, **self._batch_kwargs())
        if base.keys is not None:
            cache.keys, cache.values = tuple(base.keys), tuple(base.values)
        cache.offset = self.offset
        cache._index_state = _copy_arrays(self._index_state)
        return cache

    def to_nvfp4(self):
        cache = QSANVFP4KVCache(**self._batch_kwargs())
        if self.keys is not None:
            cache.update_and_fetch(*self.state[:2])
        cache._index_state = _copy_arrays(self._index_state)
        return cache


class QSAQuantizedKVCache(_QSASingleCache, QuantizedKVCache):
    """Affine integer-quantized KV planes with the QSA indexer state."""

    def __init__(self, group_size=64, bits=8, *, indexer_kv_dtype=None):
        super().__init__(group_size=group_size, bits=bits)
        self._init_indexer(indexer_kv_dtype)

    def _pack(self, x):
        return tuple(mx.quantize(x, group_size=self.group_size, bits=self.bits))

    @property
    def meta_state(self):
        return (
            str(self.offset),
            str(self.group_size),
            str(self.bits),
            self.indexer_kv_dtype,
        )

    @meta_state.setter
    def meta_state(self, value):
        self.offset, self.group_size, self.bits = map(int, value[:3])
        self.indexer_kv_dtype = value[3] if len(value) > 3 else "bf16"

    def _batch_kwargs(self):
        return {
            **super()._batch_kwargs(),
            "group_size": self.group_size,
            "bits": self.bits,
        }


class _NVFP4Storage:
    mode = NVFP4_SCHEME

    def _append_nvfp4(self, keys, values, start, min_capacity=0):
        guarded = bool(getattr(self, "_rollback_guards", ()))

        def append(planes, packed, track):
            previous = (None, None) if planes is None else planes
            return tuple(
                _write(buffer, part, start, 2, self.step, min_capacity, track=track)
                for buffer, part in zip(previous, packed)
            )

        packed_keys, packed_values = self._prepare_packed_append(keys, values)
        with _speculative_writes(guarded) as track:
            packed_keys = append(self.keys, packed_keys, track)
            packed_values = append(self.values, packed_values, track)
        self.keys, self.values = packed_keys, packed_values
        end = start + keys.shape[2]
        return tree_map(lambda x: x[..., :end, :], (packed_keys, packed_values))

    @classmethod
    def pack_tails(cls, keys, values):
        # MLX can donate the existing cache backing to its native updates.
        # The custom kernel emits only the appended tiles, so readers with a
        # retained cache view keep MLX's normal copy-on-write semantics.
        packed = _pack_nvfp4_tails(keys, values)
        return (cls.pack(keys), cls.pack(values)) if packed is None else packed

    def _prepare_packed_append(self, keys, values):
        packed = self.pack_tails(keys, values)
        if self.keys is not None:
            _stage_speculative_suffix(bool(getattr(self, "_rollback_guards", ())), packed)
        return packed

    @staticmethod
    def pack(x):
        # The MLX CPU fallback packs two groups at a time. A model with
        # an odd total number of groups needs a temporary second group.
        dim = x.shape[-1]
        pad = NVFP4_GROUP_SIZE if x.size % (2 * NVFP4_GROUP_SIZE) else 0
        packed = mx.quantize(
            _pad(x, 0, pad, -1),
            group_size=NVFP4_GROUP_SIZE,
            bits=NVFP4_BITS,
            mode=NVFP4_SCHEME,
        )
        if pad:
            codes, scales = packed
            packed = (
                codes[..., : dim * NVFP4_BITS // 32],
                scales[..., : dim // NVFP4_GROUP_SIZE],
            )
        return tuple(packed)

    @staticmethod
    def dequantize(keys, values, *, dtype):
        def unpack(planes):
            codes, scales = planes
            # Match the fallback's same two-group alignment on unpack.
            pad = 1 if scales.size % 2 else 0
            output = mx.dequantize(
                _pad(codes, 0, pad * NVFP4_GROUP_SIZE * NVFP4_BITS // 32, -1),
                _pad(scales, 0, pad, -1),
                group_size=NVFP4_GROUP_SIZE,
                bits=NVFP4_BITS,
                mode=NVFP4_SCHEME,
                dtype=dtype,
            )
            return output[..., : scales.shape[-1] * NVFP4_GROUP_SIZE] if pad else output

        return unpack(keys), unpack(values)


class QSANVFP4KVCache(_NVFP4Storage, QSAQuantizedKVCache):
    """Unit-global-scale E2M1 KV with one E4M3FN scale per 16 elements."""

    def __init__(self, *, indexer_kv_dtype=None):
        super().__init__(
            group_size=NVFP4_GROUP_SIZE,
            bits=NVFP4_BITS,
            indexer_kv_dtype=indexer_kv_dtype,
        )

    def update_and_fetch(self, keys, values):
        result = self._append_nvfp4(keys, values, self.offset, self._prefill_capacity)
        self.offset += keys.shape[2]
        return result

    def _batch_kwargs(self):
        return _QSASingleCache._batch_kwargs(self)

    def dequantize_for_apc(self):
        if self.empty() or not self.offset:
            return None, None
        return self.dequantize(*self.state[:2], dtype=mx.bfloat16)


class _BatchNVFP4Storage(_NVFP4Storage, BatchQuantizedKVCache):
    def __init__(self, left_padding):
        super().__init__(left_padding, group_size=NVFP4_GROUP_SIZE, bits=NVFP4_BITS)

    def update_and_fetch(self, keys, values):
        result = self._append_nvfp4(keys, values, self._idx)
        self.offset += keys.shape[2]
        self._idx += keys.shape[2]
        return result


def _row_index(idx, batch_size):
    idx = int(idx)
    if idx < 0:
        idx += batch_size
    if idx < 0 or idx >= batch_size:
        raise IndexError("QSA cache row index out of range")
    return idx


class BatchQSAKVCache(_QSAIndexerCache):
    """Right-aligned batch of floating-point QSA KV and index states."""

    step = BatchKVCache.step
    single_type = QSAKVCache

    def __init__(self, left_padding=(0,), *, indexer_kv_dtype=None):
        self.kv_cache = BatchKVCache([int(pad) for pad in left_padding])
        self._init_batch(left_padding, indexer_kv_dtype)

    def _init_batch(self, left_padding, indexer_kv_dtype):
        self._init_indexer(indexer_kv_dtype)
        self.left_padding_host = tuple(map(int, left_padding))
        self.row_ends = (0,) * len(self.left_padding_host)
        self.index_row_ends = self.row_ends
        self.index_block_counts = self.row_ends
        self._right_padding_host = None

    @property
    def _kv_storage(self):
        return self.kv_cache

    def evaluation_state(self):
        return (*super().evaluation_state(), self.offset, self.left_padding)

    @property
    def keys(self):
        return self.kv_cache.keys

    @property
    def values(self):
        return self.kv_cache.values

    @property
    def offset(self):
        return self.kv_cache.offset

    @offset.setter
    def offset(self, value):
        self.kv_cache.offset = value

    @property
    def left_padding(self):
        return self.kv_cache.left_padding

    @left_padding.setter
    def left_padding(self, value):
        self.kv_cache.left_padding = value
        self.left_padding_host = tuple(map(int, value.tolist()))

    @property
    def _idx(self):
        return self.kv_cache._idx

    @property
    def batch_size(self):
        return len(self.row_ends)

    def _set_ends(self, ends):
        self.row_ends = tuple(ends)
        self.kv_cache._idx = max(self.row_ends, default=0)
        self.offset = mx.array(
            [end - pad for end, pad in zip(self.row_ends, self.left_padding_host)],
            dtype=mx.int32,
        )

    def set_prefill_offsets(self, offsets):
        """Keep negative logical offsets for rows still consuming left padding."""
        pads = tuple(end - off for end, off in zip(self.row_ends, offsets))
        if pads != self.left_padding_host:
            self.left_padding_host = pads
            self.kv_cache.left_padding = mx.array(pads, dtype=mx.int32)
            self._set_ends(self.row_ends)

    def _pack(self, x):
        return x

    def _pack_pair(self, keys, values):
        return self._pack(keys), self._pack(values)

    def update_and_fetch(self, keys, values):
        width = keys.shape[2]
        starts = self.row_ends
        tokens = _short_row_indices(starts, width)
        storage = self.kv_cache
        guarded = self._speculative_write_guarded

        def append(old, new, track):
            if isinstance(new, tuple) and old is None:
                old = (None,) * len(new)
            return tree_map(
                lambda buffer, part: _write_rows(
                    buffer, part, starts, 0, 2, self.step, self._prefill_capacity, tokens,
                    track=track,
                ),
                old, new,
            )

        packed_keys, packed_values = self._pack_pair(keys, values)
        with _speculative_writes(guarded) as track:
            packed_keys = append(storage.keys, packed_keys, track)
            packed_values = append(storage.values, packed_values, track)
        storage.keys, storage.values = packed_keys, packed_values
        self._set_ends(end + width for end in self.row_ends)
        return tree_map(lambda x: x[..., :self._idx, :], (self.keys, self.values))

    def update_indexer(self, keys, position_ids):
        if position_ids.ndim not in (2, 3) or position_ids.shape[-2:] != keys.shape[:2]:
            raise ValueError("QSA index positions must match the batch and token axes")
        previous = self._index_positions
        # M-RoPE positions fit in 32 bits. Metal's indexed updates cannot
        # write int64 planes, including older text-mask derived positions.
        position_ids = position_ids.astype(mx.int32)
        if previous is not None and previous.dtype != mx.int32:
            previous = previous.astype(mx.int32)
        if previous is not None:
            if previous.ndim == 3 and position_ids.ndim == 2:
                position_ids = _position_rank(position_ids, 3, previous.shape[0])
            elif previous.ndim == 2 and position_ids.ndim == 3:
                previous = _position_rank(previous, 3, position_ids.shape[0])
        starts = self.index_row_ends
        tokens = _short_row_indices(starts, keys.shape[1])
        guarded = self._speculative_write_guarded
        if self._index_keys is not None or previous is not None:
            _stage_speculative_suffix(guarded, keys, position_ids, tokens)
        with _speculative_writes(guarded) as track:
            index_keys = _write_rows(
                self._index_keys, keys, starts, 0, 1, self.step, self._prefill_capacity, tokens,
                track=track,
            )
            index_positions = _write_rows(
                previous, position_ids, starts, -2, -1, self.step, self._prefill_capacity, tokens,
                track=track,
            )
        self._index_keys, self._index_positions = index_keys, index_positions
        self.index_row_ends = tuple(end + keys.shape[1] for end in self.index_row_ends)
        self.index_offset = max(self.index_row_ends, default=0)
        return self.index_keys, self.index_position_ids

    @property
    def index_block_keys(self):
        """Common valid pooled prefix, retained for cache inspection callers."""
        blocks = self.all_index_block_keys
        return None if blocks is None else blocks[:, :, :min(self.index_block_counts, default=0)]

    @index_block_keys.setter
    def index_block_keys(self, value):
        _QSAIndexerCache.index_block_keys.fset(self, value)

    @property
    def all_index_block_keys(self):
        return _QSAIndexerCache.index_block_keys.fget(self)

    @property
    def _index_state(self):
        return (
            self.index_keys, self.index_position_ids,
            self.all_index_block_keys, self.index_block_ratio,
        )

    @_index_state.setter
    def _index_state(self, state):
        _QSAIndexerCache._index_state.fset(self, state)

    def append_index_blocks(self, keys, ratio, *, encoded=False):
        first = self._index_block_count if self.index_block_ratio == ratio else 0
        return self.store_index_blocks(
            keys, ratio, (first,) * self.batch_size,
            (first + keys.shape[2],) * self.batch_size, encoded=encoded,
        )

    def store_index_blocks(self, keys, ratio, starts, counts, *, encoded=False):
        previous = self._index_blocks if self.index_block_ratio == ratio else None
        if not encoded:
            keys = self.encode_index_blocks(keys)
        tokens = _short_row_indices(starts, keys.shape[2])
        guarded = self._speculative_write_guarded
        if previous is not None:
            _stage_speculative_suffix(guarded, keys, tokens)
        with _speculative_writes(guarded) as track:
            index_blocks = _write_rows(
                previous, keys, starts, 0, 2, max(1, self.step // ratio),
                self._prefill_capacity // ratio, tokens, track=track,
            )
        self._index_blocks = index_blocks
        self.index_block_counts = tuple(counts)
        self._index_block_count = max(counts, default=0)
        self.index_block_ratio = ratio
        return self.all_index_block_keys

    def clear_index_blocks(self):
        super().clear_index_blocks()
        self.index_block_counts = (0,) * self.batch_size

    def prepare(self, *, left_padding=None, lengths=None, right_padding=None):
        if left_padding is not None:
            pads = tuple(map(int, left_padding))
            self.kv_cache.prepare(left_padding=pads)
            self.left_padding_host = tuple(a + b for a, b in zip(self.left_padding_host, pads))
        if right_padding is not None:
            self._right_padding_host = tuple(map(int, right_padding))
            self.kv_cache.prepare(right_padding=self._right_padding_host)

    def finalize(self):
        padding = self._right_padding_host
        if padding is None and self.kv_cache._right_padding is not None:
            padding = self.kv_cache._right_padding.tolist()
        self._right_padding_host = self.kv_cache._right_padding = None
        if padding is None or not any(padding) or self.empty():
            return

        # Finalizing right-padded prefill preserves the BatchKVCache contract:
        # move the prefill padding to the left. Speculative rejection instead
        # calls trim_right directly and never moves the retained prefix.
        shift = mx.array(padding, dtype=mx.int32)
        self.kv_cache.keys, self.kv_cache.values = tree_map(
            lambda plane: dynamic_roll(plane, shift[:, None], axis=2),
            (self.keys, self.values),
        )
        if self._index_keys is not None:
            self._index_keys = dynamic_roll(self._index_keys, shift, axis=1)
            position_shift = shift[None] if self._index_positions.ndim == 3 else shift
            self._index_positions = dynamic_roll(
                self._index_positions, position_shift, axis=self._index_positions.ndim - 1
            )
        self.left_padding_host = tuple(a + b for a, b in zip(self.left_padding_host, padding))
        self.kv_cache.left_padding = mx.array(self.left_padding_host, dtype=mx.int32)
        self._set_ends(self.row_ends)
        self._set_index_ends(self.index_row_ends)

    def trim_right(self, right_padding):
        padding = tuple(map(int, right_padding))
        if len(padding) != self.batch_size or any(
            not 0 <= n <= end - pad
            for n, end, pad in zip(padding, self.row_ends, self.left_padding_host)
        ):
            raise ValueError("QSA right trim exceeds the valid tokens in a batch row")
        if not any(padding):
            return
        self._set_ends(end - n for end, n in zip(self.row_ends, padding))
        self._set_index_ends(max(0, end - n) for end, n in zip(self.index_row_ends, padding))

    def _set_index_ends(self, ends):
        self.index_row_ends = tuple(ends)
        self.index_offset = max(self.index_row_ends, default=0)
        if self.index_block_ratio:
            self.index_block_counts = tuple(
                min(count, max(0, end - pad) // self.index_block_ratio)
                for count, end, pad in zip(
                    self.index_block_counts, self.index_row_ends, self.left_padding_host
                )
            )
            self._index_block_count = max(self.index_block_counts, default=0)

    def trim_indexer_to(self, length):
        self._set_index_ends(min(end, int(length)) for end in self.index_row_ends)

    def make_mask(self, N, **kwargs):
        queries = mx.array(self.row_ends)[:, None, None] + mx.arange(N)[None, :, None]
        keys = mx.arange(self._idx + N)
        return ((keys <= queries) & (keys >= self.left_padding[:, None, None]))[:, None]

    def filter(self, batch_indices):
        rows = tuple(map(int, batch_indices))
        indices = mx.array(rows, dtype=mx.int32)
        pads = tuple(self.left_padding_host[i] for i in rows)
        shift = min(min(pads, default=0), min((self.row_ends[i] for i in rows), default=0))
        self.kv_cache.keys, self.kv_cache.values = tree_map(
            lambda x: None if x is None else x[indices, :, shift:],
            (self.keys, self.values),
        )
        self.left_padding_host = tuple(pad - shift for pad in pads)
        self.kv_cache.left_padding = mx.array(self.left_padding_host, dtype=mx.int32)
        self._set_ends(self.row_ends[i] - shift for i in rows)
        self._filter_index(indices, shift)
        self.index_block_counts = tuple(self.index_block_counts[i] for i in rows)
        self._set_index_ends(max(0, self.index_row_ends[i] - shift) for i in rows)
        if self.kv_cache._right_padding is not None:
            self.kv_cache._right_padding = self.kv_cache._right_padding[indices]
        if self._right_padding_host is not None:
            self._right_padding_host = tuple(self._right_padding_host[i] for i in rows)

    def _layout_kwargs(self):
        return {"indexer_kv_dtype": self.indexer_kv_dtype}

    def extend(self, other):
        if (
            type(self) is not type(other)
            or self._layout_kwargs() != other._layout_kwargs()
        ):
            raise TypeError("Cannot extend QSA batches with different cache layouts")
        target = max(self._idx, other._idx, self.index_offset, other.index_offset)
        index_state = self._join_index([self, other], target)
        right_a, right_b = self.kv_cache._right_padding, other.kv_cache._right_padding
        if right_a is not None or right_b is not None:
            pending = mx.concatenate(
                [
                    mx.zeros_like(self.offset) if right_a is None else right_a,
                    mx.zeros_like(other.offset) if right_b is None else right_b,
                ]
            )
        else:
            pending = None

        keys = values = None
        sample = self if self.keys is not None else other
        if sample.keys is not None:
            def aligned(row):
                if row.keys is None:
                    def empty(x):
                        shape = (row.batch_size, x.shape[1], target, x.shape[3])
                        return mx.zeros(shape, dtype=x.dtype)

                    return tree_map(empty, (sample.keys, sample.values))
                left = target - row._idx
                return tree_map(
                    lambda x: _pad(x[..., : row._idx, :], left, 0, 2),
                    (row.keys, row.values),
                )

            keys, values = tree_map(
                lambda a, b: mx.concatenate((a, b)), aligned(self), aligned(other)
            )
        rows = (self, other)
        shifts = [target - row._idx for row in rows]
        ends = tuple(end + shift for row, shift in zip(rows, shifts) for end in row.row_ends)
        self.left_padding_host = tuple(
            pad + shift for row, shift in zip(rows, shifts) for pad in row.left_padding_host
        )
        self.index_row_ends = tuple(
            end + shift
            for row, shift in zip(rows, shifts) for end in row.index_row_ends
        )
        self.kv_cache.keys, self.kv_cache.values = keys, values
        self.kv_cache.left_padding = mx.array(self.left_padding_host, dtype=mx.int32)
        self._set_ends(ends)
        self.kv_cache._right_padding = pending
        self._right_padding_host = None
        block_counts = self.index_block_counts + other.index_block_counts
        self._index_state = index_state
        self.index_block_counts = (
            block_counts if self._index_blocks is not None else (0,) * self.batch_size
        )
        self._set_index_ends(self.index_row_ends)

    @staticmethod
    def _join_index(rows, target):
        samples = [row for row in rows if row.index_keys is not None]
        if not samples:
            return None, None, None, None
        sample = max(samples, key=lambda c: c.index_position_ids.ndim)
        shape = sample.index_position_ids.shape
        key_parts, position_parts = [], []
        for row in rows:
            length = row._idx if isinstance(row, BatchQSAKVCache) else row.offset
            left = target - length
            keys, positions = row.index_keys, row.index_position_ids
            if keys is None:
                batch_size = row.batch_size if isinstance(row, BatchQSAKVCache) else 1
                keys = mx.zeros(
                    (batch_size, 0, sample.index_keys.shape[2]),
                    dtype=sample.index_keys.dtype,
                )
                positions = mx.zeros(
                    (*shape[:-2], batch_size, 0), dtype=sample.index_position_ids.dtype
                )
            positions = _position_rank(positions, len(shape), shape[0])
            key_parts.append(_pad(keys, left, length - keys.shape[1], 1))
            position_parts.append(_pad(positions, left, length - positions.shape[-1], -1))
        blocks = [
            row.all_index_block_keys if isinstance(row, BatchQSAKVCache) else row.index_block_keys
            for row in rows
        ]
        ratios = {row.index_block_ratio for row, block in zip(rows, blocks) if block is not None}
        if len(ratios) == 1:
            template = next(part for part in blocks if part is not None)
            target_blocks = max(part.shape[2] for part in blocks if part is not None)
            block_parts = []
            for row, part in zip(rows, blocks):
                if part is None:
                    batch = row.batch_size if isinstance(row, BatchQSAKVCache) else 1
                    part = mx.zeros(
                        (batch, template.shape[1], 0, template.shape[3]), dtype=template.dtype
                    )
                block_parts.append(_pad(part, 0, target_blocks - part.shape[2], 2))
            block_state = mx.concatenate(block_parts), ratios.pop()
        else:
            block_state = None, None
        return (
            mx.concatenate(key_parts),
            mx.concatenate(position_parts, axis=-2),
            *block_state,
        )

    def extract(self, idx):
        idx = _row_index(idx, self.batch_size)
        start = self.left_padding_host[idx]
        end = self.row_ends[idx]
        cache = self.single_type(**self._layout_kwargs())
        keys, values = self.keys, self.values
        if keys is not None:
            keys, values = tree_map(
                lambda x: mx.contiguous(x[idx : idx + 1, :, start:end]), (keys, values)
            )
        index, positions, blocks, ratio = self._index_row(idx, start, end)
        if blocks is not None:
            blocks = blocks[:, :, :self.index_block_counts[idx]]
        cache.state = (keys, values, index, positions, blocks, ratio)
        cache.trim_indexer_to(cache.offset)
        pending = self.kv_cache._right_padding
        if self._right_padding_host is not None:
            cache._right_padding = self._right_padding_host[idx]
        elif pending is not None:
            cache._right_padding = int(pending[idx].item())
        return cache

    @classmethod
    def merge(cls, caches, prefix_lens=None):
        rows = list(caches)
        if not rows:
            return cls([])
        if prefix_lens is not None and len(prefix_lens) != len(rows):
            raise ValueError("prefix_lens must have one entry per QSA cache")
        if not all(type(row) is cls.single_type for row in rows):
            raise TypeError(
                f"Cannot merge mixed singleton cache types into {cls.__name__}"
            )
        options = rows[0]._batch_kwargs()
        if any(row._batch_kwargs() != options for row in rows[1:]):
            raise ValueError("Cannot merge QSA caches with different cache layouts")
        lengths = [row.offset for row in rows]
        target = max(lengths)
        padding = [target - length for length in lengths]
        out = cls(padding, **options)
        sample = next((row for row in rows if not row.empty()), None)
        if sample is not None:
            states = [row.state[:2] for row in rows]

            def stack_plane(ref, parts):
                shape = (len(rows), ref.shape[1], target, ref.shape[3])
                plane = mx.zeros(shape, dtype=ref.dtype)
                for i, (part, pad) in enumerate(zip(parts, padding)):
                    if part is not None:
                        plane[i : i + 1, :, pad:] = part
                return plane

            def stack(ref, parts):
                if isinstance(ref, tuple):
                    return tuple(
                        stack_plane(x, [None if p is None else p[i] for p in parts])
                        for i, x in enumerate(ref)
                    )
                return stack_plane(ref, parts)

            keys = stack(sample.keys, [state[0] for state in states])
            values = stack(sample.values, [state[1] for state in states])
            out.kv_cache.keys, out.kv_cache.values = keys, values
            out._set_ends([target] * len(rows))
        out._index_state = cls._join_index(rows, target)
        out.index_row_ends = tuple(
            pad + row.index_offset for pad, row in zip(padding, rows)
        ) if out._index_keys is not None else (0,) * len(rows)
        out.index_block_counts = tuple(
            min(row._index_block_count, out._index_block_count) for row in rows
        )
        pending = [getattr(row, "_right_padding", None) for row in rows]
        padding = [
            int(pad if isinstance(pad, int) else pad[0]) if pad is not None else 0
            for pad in pending
        ]
        if any(padding):
            out._right_padding_host = tuple(padding)
            out.kv_cache._right_padding = mx.array(padding)
        return out

    def trim(self, n):
        old_end = self._idx
        n = max(0, int(n))
        self.trim_right([
            min(n, max(0, end - pad))
            for end, pad in zip(self.row_ends, self.left_padding_host)
        ])
        return old_end - self._idx

    def size(self):
        return self._idx

    def empty(self):
        return self.kv_cache.empty()

    def is_trimmable(self):
        return True

    @property
    def state(self):
        return (
            self.kv_cache.state, *self._index_state,
            (
                self.row_ends, self.index_row_ends, self.index_block_counts,
                self.left_padding_host,
            ),
        )

    @state.setter
    def state(self, state):
        kv_state, *index_state = state
        if kv_state is not None:
            keys, values, offsets, left_padding = kv_state
            self.kv_cache.state = (
                _cache_planes(keys),
                _cache_planes(values),
                offsets,
                left_padding,
            )
            if kv_state[0] is None:
                self.kv_cache._idx = 0
        self.kv_cache._right_padding = self._right_padding_host = None
        tails = index_state.pop() if len(index_state) == 5 else None
        self.left_padding_host = (
            tuple(tails[3]) if tails is not None and len(tails) == 4
            else tuple(map(int, self.kv_cache.left_padding.tolist()))
        )
        self._index_state = index_state
        if tails is None:
            tails = (
                (self._idx,) * len(self.left_padding_host),
                (self.index_offset,) * len(self.left_padding_host),
                (self._index_block_count,) * len(self.left_padding_host),
            )
        self.row_ends, self.index_row_ends, self.index_block_counts = map(tuple, tails[:3])

    @property
    def meta_state(self):
        return self.indexer_kv_dtype

    @meta_state.setter
    def meta_state(self, value):
        self.indexer_kv_dtype = value or "bf16"

    def to_nvfp4(self):
        if type(self) is not BatchQSAKVCache:
            raise TypeError("NVFP4 conversion requires floating-point QSA KV")
        out = BatchQSANVFP4KVCache(
            self.left_padding_host, indexer_kv_dtype=self.indexer_kv_dtype
        )
        keys, values = self.kv_cache.state[:2]
        if keys is not None:
            out.update_and_fetch(keys, values)
            out._set_ends(self.row_ends)
        out.kv_cache._right_padding = self.kv_cache._right_padding
        out._index_state = _copy_arrays(self._index_state)
        out.index_row_ends = self.index_row_ends
        out.index_block_counts = self.index_block_counts
        out._right_padding_host = self._right_padding_host
        return out


class BatchQSAQuantizedKVCache(BatchQSAKVCache):
    """Right-aligned batch of affine integer-quantized QSA caches."""

    single_type = QSAQuantizedKVCache

    def __init__(
        self, left_padding=(0,), group_size=64, bits=8, *, indexer_kv_dtype=None
    ):
        self.kv_cache = BatchQuantizedKVCache(
            [int(pad) for pad in left_padding], group_size=group_size, bits=bits
        )
        self._init_batch(left_padding, indexer_kv_dtype)

    def _pack(self, x):
        return tuple(mx.quantize(x, group_size=self.group_size, bits=self.bits))

    @property
    def group_size(self):
        return self.kv_cache.group_size

    @property
    def bits(self):
        return self.kv_cache.bits

    @property
    def meta_state(self):
        return str(self.group_size), str(self.bits), self.indexer_kv_dtype

    @meta_state.setter
    def meta_state(self, value):
        self.kv_cache.group_size, self.kv_cache.bits = map(int, value[:2])
        self.indexer_kv_dtype = value[2]

    def _layout_kwargs(self):
        return {
            **super()._layout_kwargs(),
            "group_size": self.group_size,
            "bits": self.bits,
        }


class BatchQSANVFP4KVCache(BatchQSAQuantizedKVCache):
    """Right-aligned batch of unit-global-scale NVFP4 QSA caches."""

    single_type = QSANVFP4KVCache
    mode = NVFP4_SCHEME
    dequantize = staticmethod(_NVFP4Storage.dequantize)

    def __init__(self, left_padding=(0,), *, indexer_kv_dtype=None):
        self.kv_cache = _BatchNVFP4Storage([int(pad) for pad in left_padding])
        self._init_batch(left_padding, indexer_kv_dtype)

    _pack = staticmethod(_NVFP4Storage.pack)

    def _pack_pair(self, keys, values):
        return self.kv_cache._prepare_packed_append(keys, values)

    def _layout_kwargs(self):
        return BatchQSAKVCache._layout_kwargs(self)

    def to_nvfp4(self):
        return self


QSAKVCache.batch_type = BatchQSAKVCache
QSAQuantizedKVCache.batch_type = BatchQSAQuantizedKVCache
QSANVFP4KVCache.batch_type = BatchQSANVFP4KVCache
