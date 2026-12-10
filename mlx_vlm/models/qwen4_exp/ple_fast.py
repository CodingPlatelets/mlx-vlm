"""Prepare PLE rows before the first decoder layer schedules GPU work."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .ple_storage import (
    OffloadedNGramEmbedding,
    QuantizedMMapNGramEmbedding,
    _dedup_saves_copy,
    _materialize_mmap_rows,
)


def _ngram_metadata(embedding):
    return (
        embedding.layer_multipliers,
        embedding.ngram_heads_vocab_sizes,
        embedding.ngram_heads_offsets,
    )


def _cached_metadata(embedding):
    current = _ngram_metadata(embedding)
    cached = getattr(embedding, "_ple_host_metadata", None)
    if cached is not None and all(a is b for a, b in zip(current, cached[0])):
        return cached[1]
    return None


def ngram_row_ids(
    embedding, token_history: np.ndarray, length: int, *, metadata=None
) -> np.ndarray:
    """Hash n-grams with the same signed int64 arithmetic and EOS boundaries."""
    if metadata is None:
        metadata = _cached_metadata(embedding)
    if metadata is None:
        metadata = tuple(np.asarray(array) for array in _ngram_metadata(embedding))
    multipliers, sizes, offsets = metadata
    eos = embedding.eos_token_id

    mixed = token_history * multipliers[0]
    crosses_eos = np.zeros(token_history.shape, dtype=np.bool_)
    blocks = []
    for shift in range(1, embedding.ngram_size):
        shifted = np.full_like(token_history, eos)
        shifted[:, shift:] = token_history[:, :-shift]
        crosses_eos |= shifted == eos
        shifted[crosses_eos] = eos
        mixed ^= shifted * multipliers[shift]
        start = (shift - 1) * embedding.heads_per_ngram
        end = start + embedding.heads_per_ngram
        blocks.append(mixed[:, -length:, None] % sizes[start:end] + offsets[start:end])
    return np.concatenate(blocks, axis=-1)


def _offloaded_dtype(table):
    shards = getattr(table, "shards", ())
    if not shards or not isinstance(shards[0], OffloadedNGramEmbedding):
        return None
    dtype = shards[0]._dtype
    if all(
        isinstance(shard, OffloadedNGramEmbedding) and shard._dtype == dtype
        for shard in shards
    ):
        return dtype
    return None


def _read_offloaded_shards(table, indices, cancel_event=None):
    flat = indices.reshape(-1)
    first_rows = table.shards[0]._rows
    if not flat.size:
        return np.empty((0, table.dims), dtype=first_rows.dtype), None

    order = np.argsort(flat, kind="stable")
    sorted_indices = flat[order]
    if sorted_indices[0] < 0 or sorted_indices[-1] >= table.shard_offsets[-1]:
        raise IndexError("embedding index is outside the sharded vocabulary")

    # We already sorted for shard locality. Compact adjacent duplicate IDs
    # when the avoided copies are larger than the inverse gather's index buffer.
    distinct = np.empty(flat.size, dtype=np.bool_)
    distinct[0] = True
    distinct[1:] = sorted_indices[1:] != sorted_indices[:-1]
    unique_count = np.count_nonzero(distinct)
    inverse = None
    if _dedup_saves_copy(flat.size, unique_count, first_rows):
        inverse = np.empty(flat.size, dtype=np.int32)
        inverse[order] = np.cumsum(distinct, dtype=np.int32) - 1
        sorted_indices = sorted_indices[distinct]
        order = None

    boundaries = np.searchsorted(sorted_indices, table.shard_offsets)
    rows = np.empty((sorted_indices.size, table.dims), dtype=first_rows.dtype)
    for index in np.flatnonzero(np.diff(boundaries)):
        if cancel_event is not None and cancel_event.is_set():
            return None
        positions = slice(boundaries[index], boundaries[index + 1])
        local = sorted_indices[positions] - table.shard_offsets[index]
        destination = positions if order is None else order[positions]
        rows[destination] = table.shards[index]._rows[local]
    return rows, inverse


def _lookup_shards(table, indices: np.ndarray) -> mx.array:
    dtype = _offloaded_dtype(table)
    if dtype is not None:
        rows, inverse = _read_offloaded_shards(table, indices)
        return _materialize_mmap_rows(rows, dtype, indices.shape, inverse) + 0

    flat = indices.reshape(-1)
    if flat.size == 0:
        return table.shards[0](mx.array(flat, dtype=mx.int32)).reshape(
            *indices.shape, table.dims
        )

    order = np.argsort(flat, kind="stable")
    sorted_indices = flat[order]
    if sorted_indices[0] < 0 or sorted_indices[-1] >= table.shard_offsets[-1]:
        raise IndexError("embedding index is outside the sharded vocabulary")

    boundaries = np.searchsorted(sorted_indices, table.shard_offsets)
    groups = []
    for index in np.flatnonzero(np.diff(boundaries)):
        positions = slice(boundaries[index], boundaries[index + 1])
        local = sorted_indices[positions] - table.shard_offsets[index]
        groups.append((table.shards[index], positions, local))

    values = [shard(mx.array(local, dtype=mx.int32)) for shard, _, local in groups]
    dtype = values[0].dtype
    sorted_values = mx.concatenate([value.astype(dtype) for value in values])
    inverse = np.empty(flat.size, dtype=np.int32)
    inverse[order] = np.arange(flat.size, dtype=np.int32)
    values = sorted_values[mx.array(inverse)]

    # The old scatter initialized the destination to zero and added each row.
    # Preserve its signed-zero behavior with one elementwise operation.
    return (values + 0).reshape(*indices.shape, table.dims)


def _host_context(layer_cache):
    previous = None if layer_cache is None else layer_cache[3]
    if previous is not None:
        shadow = getattr(layer_cache, "_ple_host_context", None)
        if shadow is not None and previous is shadow[0] and previous.shape == shadow[1]:
            return shadow[2]
    return previous


def _save_metadata(embedding):
    sources = _ngram_metadata(embedding)
    host = tuple(np.asarray(array) for array in sources)
    object.__setattr__(embedding, "_ple_host_metadata", (sources, host))
    return host


def _prepare_history(embedding, host_ids, previous):
    if previous is None:
        previous = np.full(
            (host_ids.shape[0], embedding.context_len),
            embedding.eos_token_id,
            dtype=np.int64,
        )
    return np.concatenate((np.asarray(previous, dtype=np.int64), host_ids), axis=1)


def _stage_embeddings(embedding, values, history, layer_cache):
    staged_history = host_context = None
    if layer_cache is not None:
        staged_history = mx.array(history)
        # Retain only the small causal window in the host shadow.
        start = history.shape[1] - embedding.context_len
        host_context = history[:, start:].copy()
    return values.reshape(*values.shape[:-2], -1), staged_history, host_context


def make_ple_prefetcher(
    layers, input_ids, cache=None, *, left_padding=None, split_rows=False
):
    """Snapshot causal windows on the MLX thread, then gather chunks using NumPy."""
    ids = np.asarray(input_ids, dtype=np.int64)
    entries, reads = [], {}
    for index, layer in enumerate(layers):
        if "ple" not in layer:
            continue
        embedding = layer.ple.ple_embedding
        table = embedding.ngram_embedding
        dtype = _offloaded_dtype(table)
        if dtype is None and not isinstance(table, QuantizedMMapNGramEmbedding):
            continue
        previous = _host_context(None if cache is None else cache[index])
        expected_shape = (ids.shape[0], embedding.context_len)
        if previous is not None and previous.shape != expected_shape:
            continue
        if isinstance(previous, mx.array):
            reads[id(previous)] = previous
        metadata = _cached_metadata(embedding)
        if metadata is None:
            for array in _ngram_metadata(embedding):
                if isinstance(array, mx.array):
                    reads[id(array)] = array
        entries.append((index, embedding, table, dtype, previous, metadata))
    if not entries:
        return None
    if reads:
        with mx.stream(mx.cpu):
            mx.eval(*reads.values())
    snapshots = []
    for index, embedding, table, dtype, previous, metadata in entries:
        if previous is None:
            previous = np.full(
                (ids.shape[0], embedding.context_len),
                embedding.eos_token_id,
                dtype=np.int64,
            )
        else:
            previous = np.array(previous, dtype=np.int64, copy=True)
        if metadata is None:
            metadata = _save_metadata(embedding)
        snapshots.append((index, embedding, table, dtype, previous, metadata))
    padding = (0,) * ids.shape[0] if left_padding is None else tuple(left_padding)

    def gather(batch_slice, start, stop, first_real, cancel_event):
        prepared = {}
        if start >= stop:
            return prepared
        for index, embedding, table, dtype, previous, metadata in snapshots:
            if cancel_event is not None and cancel_event.is_set():
                return None
            context_start = max(first_real, start - embedding.context_len)
            prior_count = start - context_start
            initial = previous[batch_slice, prior_count:]
            history = np.concatenate(
                (initial, ids[batch_slice, context_start:stop]), axis=1
            )
            indices = ngram_row_ids(
                embedding, history, stop - start, metadata=metadata
            )
            if dtype is None:
                rows = table.prepare_rows(indices)
            else:
                gathered = _read_offloaded_shards(table, indices, cancel_event)
                if gathered is None:
                    return None
                rows = (indices.shape, *gathered)
            prepared[index] = (rows, history)
        return prepared

    def fetch(start, stop, cancel_event=None):
        if split_rows:
            return tuple(
                gather(slice(row, row + 1), max(start, pad), stop, pad, cancel_event)
                for row, pad in enumerate(padding)
            )
        return gather(slice(None), start, stop, 0, cancel_event)

    return fetch


def prepare_ple_embeddings(layers, input_ids: mx.array, cache, prefetched=None) -> dict:
    """Resolve PLE rows at model entry and stage causal-window updates."""
    prepared = {}
    host_layers, reads = [], {}
    for index, layer in enumerate(layers):
        if "ple" not in layer:
            continue
        embedding = layer.ple.ple_embedding
        layer_cache = cache[index]
        table = embedding.ngram_embedding
        entry = prefetched.get(index) if prefetched is not None else None
        if entry is not None:
            rows, history = entry
            expected_shape = (input_ids.shape[0], input_ids.shape[1] + embedding.context_len)
            if history.shape == expected_shape:
                if isinstance(table, QuantizedMMapNGramEmbedding):
                    values = table.materialize_rows(rows)
                else:
                    shape, data, inverse = rows
                    values = _materialize_mmap_rows(
                        data, table.shards[0]._dtype, shape, inverse
                    ) + 0
                prepared[index] = _stage_embeddings(
                    embedding, values, history, layer_cache
                )
                continue

        previous = None if layer_cache is None else layer_cache[3]
        shards = getattr(table, "shards", ())
        if (
            isinstance(input_ids, mx.array)
            and input_ids.shape[1] > 0
            and len(shards) == 1
            and type(shards[0]) is nn.Embedding
        ):
            prepared[index] = _prepare_device_rows(embedding, shards[0], input_ids, previous)
            continue

        previous = _host_context(layer_cache)
        if isinstance(previous, mx.array):
            # Rollback, APC restore and batch surgery can replace this slot.
            reads[id(previous)] = previous
        metadata = _cached_metadata(embedding)
        if metadata is None:
            for array in _ngram_metadata(embedding):
                if isinstance(array, mx.array):
                    reads[id(array)] = array
        host_layers.append((index, embedding, layer_cache, previous, metadata))

    if not host_layers:
        return prepared
    if isinstance(input_ids, mx.array):
        reads[id(input_ids)] = input_ids
    if len(reads) > 1:
        # Host-backed tables need IDs. Join any stale layer windows and
        # uncached constants with the input IDs once at model entry.
        mx.eval(*reads.values())
    host_ids = np.asarray(input_ids, dtype=np.int64)
    for index, embedding, layer_cache, previous, metadata in host_layers:
        if metadata is None:
            metadata = _save_metadata(embedding)
        history = _prepare_history(embedding, host_ids, previous)
        indices = ngram_row_ids(embedding, history, host_ids.shape[1], metadata=metadata)
        table = embedding.ngram_embedding
        if hasattr(table, "shards"):
            values = _lookup_shards(table, indices)
        else:
            # External quantized mmap PLE already accepts host row indices.
            values = table(indices)
        prepared[index] = _stage_embeddings(embedding, values, history, layer_cache)
    return prepared


def _prepare_device_rows(embedding, shard, input_ids, previous):
    ids = input_ids.astype(mx.int64)
    if previous is None:
        previous = mx.full(
            (ids.shape[0], embedding.context_len), embedding.eos_token_id, dtype=mx.int64
        )
    history = mx.concatenate((previous, ids), axis=1)
    multipliers, sizes, offsets = _ngram_metadata(embedding)
    mixed = ids * multipliers[0]
    blocks = []
    for shift in range(1, embedding.ngram_size):
        shifted = embedding._shift_right_ignore_eos(history, shift)[:, -ids.shape[1] :]
        mixed = mx.bitwise_xor(mixed, shifted * multipliers[shift])
        start = (shift - 1) * embedding.heads_per_ngram
        end = start + embedding.heads_per_ngram
        blocks.append(mixed[..., None] % sizes[start:end] + offsets[start:end])
    values = shard(mx.concatenate(blocks, axis=-1)) + 0
    return values.reshape(*values.shape[:-2], -1), history, None


def resolve_ple_embeddings(embedding, input_ids, cache, prepared):
    """Consume staged rows and record the PLE window at its original layer."""
    if prepared is None:
        return embedding(input_ids, cache)
    values, history, host_context = prepared
    if cache is not None:
        window = cache.update_window(3, history, embedding.context_len)
        cache._ple_host_context = (
            None if host_context is None else (window, window.shape, host_context)
        )
    return values
