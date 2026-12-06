"""Prepare PLE rows before the first decoder layer schedules GPU work."""

import mlx.core as mx
import numpy as np

from .ple_storage import OffloadedNGramEmbedding


def ngram_row_ids(embedding, token_history: np.ndarray, length: int) -> np.ndarray:
    """Hash n-grams with the same signed int64 arithmetic and EOS boundaries."""
    multipliers = np.asarray(embedding.layer_multipliers)
    sizes = np.asarray(embedding.ngram_heads_vocab_sizes)
    offsets = np.asarray(embedding.ngram_heads_offsets)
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


def _lookup_shards(table, indices: np.ndarray) -> mx.array:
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

    first = groups[0][0]
    if isinstance(first, OffloadedNGramEmbedding) and all(
        isinstance(shard, OffloadedNGramEmbedding) and shard._dtype == first._dtype
        for shard, _, _ in groups
    ):
        # Copy only selected rows. The full weights exposed by these modules
        # for export are lazy and must stay out of the inference graph.
        rows = np.empty((flat.size, table.dims), dtype=first._rows.dtype)
        for shard, positions, local in groups:
            rows[order[positions]] = shard._rows[local]
        values = mx.array(rows).view(first._dtype, stream=mx.cpu)
    else:
        values = [
            shard(mx.array(local, dtype=mx.int32)) for shard, _, local in groups
        ]
        dtype = values[0].dtype
        sorted_values = mx.concatenate([value.astype(dtype) for value in values])
        inverse = np.empty(flat.size, dtype=np.int32)
        inverse[order] = np.arange(flat.size, dtype=np.int32)
        values = sorted_values[mx.array(inverse)]

    # The old scatter initialized the destination to zero and added each row.
    # Preserve its signed-zero behavior with one elementwise operation.
    return (values + 0).reshape(*indices.shape, table.dims)


def prepare_ple_embeddings(layers, input_ids: mx.array, cache) -> dict:
    """Resolve PLE rows at model entry and stage causal-window updates."""
    prepared = {}
    host_ids = None
    for index, layer in enumerate(layers):
        if "ple" not in layer:
            continue
        if host_ids is None:
            host_ids = np.asarray(input_ids, dtype=np.int64)
        embedding = layer.ple.ple_embedding
        layer_cache = cache[index]
        previous = None if layer_cache is None else layer_cache[3]
        if previous is None:
            previous = np.full(
                (host_ids.shape[0], embedding.context_len),
                embedding.eos_token_id,
                dtype=np.int64,
            )
        else:
            shadow = getattr(layer_cache, "_ple_host_context", None)
            if (
                shadow is not None
                and previous is shadow[0]
                and previous.shape == shadow[1]
            ):
                previous = shadow[2]
            else:
                # Rollback, APC restore and batch surgery can replace this slot.
                previous = np.asarray(previous, dtype=np.int64)
        history = np.concatenate((previous, host_ids), axis=1)
        indices = ngram_row_ids(embedding, history, host_ids.shape[1])
        table = embedding.ngram_embedding
        if hasattr(table, "shards"):
            values = _lookup_shards(table, indices)
        else:
            # External quantized mmap PLE already accepts host row indices.
            values = table(indices)
        staged_history = host_context = None
        if layer_cache is not None:
            staged_history = mx.array(history)
            # Keep just the small window instead of retaining the prompt chunk.
            start = history.shape[1] - embedding.context_len
            host_context = history[:, start:].copy()
        prepared[index] = (
            values.reshape(*values.shape[:-2], -1),
            staged_history,
            host_context,
        )
    return prepared


def resolve_ple_embeddings(embedding, input_ids, cache, prepared):
    """Consume staged rows and record the PLE window at its original layer."""
    if prepared is None:
        return embedding(input_ids, cache)
    values, history, host_context = prepared
    if cache is not None:
        window = cache.update_window(3, history, embedding.context_len)
        cache._ple_host_context = (window, window.shape, host_context)
    return values
