"""Shared cache transactions for speculative verification rollback."""

from typing import Any, Iterable, Optional

import mlx.core as mx

from ..models.cache import BatchRotatingKVCache, CacheList, RotatingKVCache


class _RotatingCacheTransaction:
    """Record incoming KV while the serving cache keeps its native layout."""

    def __init__(self, cache):
        self.cache = cache
        self.update = cache.update_and_fetch
        if isinstance(self.update, _RotatingCacheTransaction):
            raise RuntimeError("A rotating cache transaction is already active.")
        self.original = {
            name: mx.array(value) if isinstance(value, mx.array) else value
            for name, value in cache.__dict__.items()
        }
        self.updates = []
        cache.update_and_fetch = self

    def __call__(self, keys, values):
        self.updates.append((mx.array(keys), mx.array(values)))
        return self.update(keys, values)

    def abort(self):
        self.cache.__dict__.clear()
        self.cache.__dict__.update(self.original)
        self.updates.clear()

    def validate(self, lengths):
        if len(set(lengths)) > 1 and not isinstance(self.cache, BatchRotatingKVCache):
            raise RuntimeError("This rotating cache requires uniform acceptance.")

    def commit(self, lengths, length):
        cache = self.cache
        if all(value == length for value in lengths):
            if "update_and_fetch" in self.original:
                cache.update_and_fetch = self.original["update_and_fetch"]
            else:
                del cache.update_and_fetch
        else:
            from .cache_kernels import commit_rotating_prefix

            if commit_rotating_prefix(
                cache, self.original, self.updates, lengths, length
            ):
                self.updates.clear()
                return
            updates = self.updates[:]
            self.abort()
            keep = max(lengths)
            ragged = len(set(lengths)) > 1
            if ragged:
                cache.prepare(
                    lengths=lengths,
                    right_padding=[keep - value for value in lengths],
                )
            for keys, values in updates:
                count = min(keep, keys.shape[2])
                if count:
                    cache.update_and_fetch(keys[..., :count, :], values[..., :count, :])
                    keep -= count
                if not keep:
                    break
            if ragged:
                cache.finalize()
        self.updates.clear()


def iter_leaf_caches(caches: Iterable[Any]):
    """Yield non-container caches from a possibly nested cache sequence."""
    for cache in caches:
        if cache is None:
            continue
        if isinstance(cache, CacheList):
            yield from iter_leaf_caches(cache.caches)
        else:
            yield cache


def cache_rollback(cache):
    """Capture pre-round state, using cursor-only rollback on append-only QSA."""
    snapshot = getattr(cache, "speculative_rollback", None)
    if callable(snapshot):
        return snapshot()

    def clone(value):
        if isinstance(value, mx.array):
            return mx.array(value)
        if isinstance(value, dict):
            return {key: clone(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(clone(item) for item in value)
        return value

    original = clone(cache.__dict__)

    def restore():
        generation = getattr(cache, "_speculation_generation", None)
        cache.__dict__.clear()
        cache.__dict__.update(original)
        if generation is not None:
            cache._speculation_generation = generation
            cache._speculation = None

    return restore


class SpeculativeCacheTransaction:
    """A bounded transaction over temporal and append-only caches."""

    def __init__(self, entries, positions, caches, length):
        self.caches = tuple(caches)
        self.length = int(length)
        self._entries = entries
        self._positions = positions
        self._restore = []
        self._rotating = {}
        self.after_commit = None
        self._active = True

    @property
    def active(self):
        return self._active

    def _check_ownership(self):
        if any(
            getattr(cache, "_speculation_generation", generation) != generation
            for cache, generation in self._entries
        ):
            self._finish()
            raise RuntimeError("Attempted to use a stale cache transaction.")

    def validate(self, lengths) -> None:
        if not self._active:
            raise RuntimeError("Speculative cache transaction is no longer active.")
        for cache, generation in self._entries:
            cache.validate_speculation(lengths, generation)
        for transaction in self._rotating.values():
            transaction.validate(lengths)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.abort()

    def commit(self, lengths) -> None:
        """Retain exactly these input positions, including append-only caches."""
        if isinstance(lengths, int):
            batch = next(
                (cache.batch_size for cache in self.caches if hasattr(cache, "batch_size")), 1
            )
            lengths = [lengths] * batch
        elif isinstance(lengths, mx.array):
            lengths = lengths.reshape(-1).tolist()
        lengths = [int(value) for value in lengths]
        if not lengths or any(value < 0 or value > self.length for value in lengths):
            raise ValueError(f"Commit lengths must be between 0 and {self.length}.")
        self._check_ownership()
        try:
            self.validate(lengths)
            _trim_append_caches(self.caches, lengths, self.length, self)
            for cache, generation in self._entries:
                cache.commit_speculation(lengths, generation)
            for transaction in self._rotating.values():
                transaction.commit(lengths, self.length)
            if self.after_commit is not None:
                self.after_commit()
        except BaseException:
            self._restore_original()
            raise
        self._finish()

    def _finish(self):
        self._restore.clear()
        self._rotating.clear()
        self.after_commit = None
        self._active = False

    def _restore_original(self, restored=()):
        try:
            for cache, restore in reversed(self._restore):
                if id(cache) not in restored:
                    restore()
        finally:
            self._finish()

    def abort(self) -> None:
        if not self._active:
            return
        self._check_ownership()
        restored = set()
        try:
            for cache, generation in self._entries:
                cache.abort_speculation(generation)
                restored.add(id(cache))
        except BaseException:
            self._restore_original()
            raise
        else:
            # A successful native abort may materialize committed replay state.
            self._restore_original(restored)

    def cache_advance(self, cache) -> Optional[int]:
        entry = self._positions.get(id(cache))
        if entry is None:
            return None
        return entry[1]() - entry[2]


def _cache_position_reader(cache):
    """Resolve each legacy cache's physical cursor once when binding a round."""
    for name in ("offset", "_offset", "_idx"):
        if isinstance(getattr(cache, name, None), int):
            return lambda name=name: getattr(cache, name)
    size = getattr(cache, "size", None)
    return size if callable(size) and isinstance(size(), int) else None


def start_speculative_cache(
    caches: Iterable[Any], length: int, cache_types: Optional[tuple] = None
):
    """Track append positions and start each capable temporal cache."""
    leaves = tuple({id(c): c for c in iter_leaf_caches(caches)}.values())
    entries = []
    positions = {}
    transaction = SpeculativeCacheTransaction(entries, positions, leaves, length)
    try:
        for cache in leaves:
            transaction._restore.append((cache, cache_rollback(cache)))
            start = getattr(cache, "start_speculation", None)
            if callable(start) and (
                cache_types is None or isinstance(cache, cache_types)
            ):
                entries.append((cache, start(length)))
            elif isinstance(cache, (RotatingKVCache, BatchRotatingKVCache)):
                # Native cache transactions take precedence; older rotating
                # caches retain the bounded replay adapter.
                transaction._rotating[id(cache)] = _RotatingCacheTransaction(cache)
            else:
                read_position = _cache_position_reader(cache)
                if read_position is not None and callable(getattr(cache, "trim", None)):
                    positions[id(cache)] = (cache, read_position, read_position())
    except BaseException:
        transaction.abort()
        raise
    return transaction


def rollback_speculative_cache(
    caches: Iterable[Any],
    transaction: SpeculativeCacheTransaction,
    accepted,
    block_size: int,
) -> int:
    """Commit accepted prefixes and rewind ordinary append-only caches."""
    if isinstance(accepted, int):
        accepted_values = [int(accepted)]
    elif isinstance(accepted, mx.array):
        accepted_values = [int(value) for value in accepted.reshape(-1).tolist()]
    else:
        accepted_values = [int(value) for value in accepted]

    retained = [value + 1 for value in accepted_values]
    if isinstance(transaction, SpeculativeCacheTransaction):
        transaction.commit(retained)
    else:
        # Compatibility for model adapters that still return legacy state.
        _trim_append_caches(iter_leaf_caches(caches), retained, block_size)
    return max(accepted_values)


def abort_speculative_round(state):
    """Release and restore an unfinished transaction returned by a target."""
    if isinstance(state, SpeculativeCacheTransaction):
        state.abort()


def commit_speculative_round(model, caches, state, accepted, block_size):
    """Translate accepted draft counts once at the legacy target boundary."""
    if isinstance(accepted, int):
        values = [accepted]
    elif isinstance(accepted, mx.array):
        values = accepted.reshape(-1).tolist()
    else:
        values = list(accepted)
    if isinstance(state, SpeculativeCacheTransaction):
        state.commit([value + 1 for value in values])
    elif any(value < block_size - 1 for value in values):
        model.rollback_speculative_cache(caches, state, accepted, block_size)


def _trim_append_caches(caches, retained, block_size, transaction=None):
    max_retained = max(retained)
    trim = int(block_size) - max_retained
    right_padding = [max_retained - value for value in retained]
    has_ragged_tail = any(right_padding)

    actions = []
    owned = set() if transaction is None else (
        {id(cache) for cache, _ in transaction._entries} | transaction._rotating.keys()
    )
    for cache in caches:
        if id(cache) in owned:
            continue
        if getattr(cache, "is_speculating", False):
            continue
        trim_cache = getattr(cache, "trim", None)
        if not callable(trim_cache):
            raise RuntimeError(
                f"{type(cache).__name__} cannot roll back a speculative block."
            )
        cache_trim = trim
        if isinstance(transaction, SpeculativeCacheTransaction):
            advance = transaction.cache_advance(cache)
            if advance is not None:
                if advance == 0:
                    continue
                cache_trim = max(0, advance - max_retained)
                if has_ragged_tail and advance != int(block_size):
                    raise RuntimeError(
                        f"{type(cache).__name__} advanced by {advance} tokens "
                        f"during a {block_size}-token speculative block."
                    )

        right_trimmed = False
        if has_ragged_tail:
            prepare = getattr(cache, "prepare", None)
            finalize = getattr(cache, "finalize", None)
            if callable(getattr(cache, "trim_right", None)) or (
                getattr(cache, "keys", None) is not None
                and callable(prepare)
                and callable(finalize)
            ):
                right_trimmed = True
        if (
            has_ragged_tail
            and not right_trimmed
            and hasattr(cache, "_idx")
            and getattr(cache, "keys", None) is not None
        ):
            raise RuntimeError(
                "Batched speculative rollback requires uniform acceptance or "
                "a cache with per-row tail trimming; got "
                f"{type(cache).__name__}."
            )
        actions.append((cache, trim_cache, cache_trim, right_trimmed))

    for cache, trim_cache, cache_trim, right_trimmed in actions:
        if right_trimmed and hasattr(cache, "row_ends"):
            cache.trim_right([cache_trim + tail for tail in right_padding])
            continue
        if cache_trim > 0:
            trim_cache(cache_trim)
        if right_trimmed:
            if callable(getattr(cache, "trim_right", None)):
                cache.trim_right(right_padding)
            else:
                cache.prepare(right_padding=right_padding)
                cache.finalize()


__all__ = [
    "SpeculativeCacheTransaction",
    "abort_speculative_round",
    "commit_speculative_round",
    "iter_leaf_caches",
    "rollback_speculative_cache",
    "start_speculative_cache",
]
