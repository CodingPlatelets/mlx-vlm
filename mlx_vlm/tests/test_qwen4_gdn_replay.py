"""Metal and cache regression tests for Qwen4 MTP-3 GDN replay."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from mlx_vlm.apc_adapters import CheckpointAdapter
from mlx_vlm.generate.ar import SpeculativeGenerationBatch
from mlx_vlm.models.qwen3_5 import gated_delta as gd
from mlx_vlm.speculative import cache_kernels
from mlx_vlm.speculative.cache_state import commit_speculative_round, start_speculative_cache
from mlx_vlm.tests.test_models import model_case, regression_config

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available() or mx.default_device() != mx.gpu,
    reason="Requires Metal",
)

_WINDOW = 32
_VERIFY = 4


def _unit(x):
    return x * mx.rsqrt(mx.sum(mx.square(x), axis=-1, keepdims=True))


def _inputs(batch, length=_VERIFY, shared_key=None):
    q = _unit(mx.random.normal((batch, length, 16, 128))) * 128**-0.5
    k = mx.random.normal(q.shape)
    if shared_key is not None:
        k = shared_key + k * 0.02
    v = mx.random.normal((batch, length, 32, 128))
    if shared_key is None:
        g = mx.exp(-0.5 * mx.random.uniform(shape=v.shape[:-1]))
        beta = mx.sigmoid(mx.random.normal(v.shape[:-1]))
    else:
        # Include near-identical keys and the hardest unit-decay, high-beta heads.
        g = mx.broadcast_to(mx.array([1.0, 0.99, 0.5, 0.997] * 8), v.shape[:-1])
        beta = mx.broadcast_to(mx.array([1.0, 0.99, 0.9, 0.7] * 8), v.shape[:-1])
    return (
        q.astype(mx.bfloat16),
        _unit(k).astype(mx.bfloat16),
        v.astype(mx.bfloat16),
        g,
        beta.astype(mx.bfloat16),
    )


def _assert_close(actual, expected, atol, *, context=""):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    error = mx.max(
        mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32))
    ).item()
    assert error <= atol, f"{context}: max abs error {error} > {atol}"


def _legacy(inputs, initial, lengths, mask=None):
    steps = inputs[0].shape[1] - 1
    y, final, history = gd.gated_delta_update_prepared(
        *inputs, state=initial, mask=mask, state_steps=steps
    )
    states = (initial, *(history[:, step] for step in range(steps)), final)
    committed = mx.concatenate(
        [states[length][row : row + 1] for row, length in enumerate(lengths)],
        axis=0,
    )
    return y, committed


@pytest.mark.parametrize("length", [1, 2, 3, 4, 4096])
def test_prepare_emits_fresh_conv_window(length, monkeypatch):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp.fused_ops import prepare_gdn

    batch = 1 if length == 4096 else 2
    state = mx.broadcast_to(
        mx.array([-3, -2, -1], dtype=mx.bfloat16)[None, :, None], (batch, 3, 8192)
    )
    tokens = (mx.arange(length + 2) % 61).astype(mx.bfloat16)[None, :, None]
    qkv = mx.broadcast_to(tokens, (batch, length + 2, 8192))[:, 1:-1]
    cache = ArraysCache(size=2)
    cache[0] = state
    if batch > 1:
        cache.lengths = mx.array([length - 1, length + 1])
    conv = nn.Conv1d(8192, 8192, 4, groups=8192, bias=False)
    conv.weight = conv.weight.astype(mx.bfloat16)
    gates = mx.zeros((batch, length, 32), dtype=mx.bfloat16)
    bias = mx.zeros((32,), dtype=mx.bfloat16)
    reference = ArraysCache(size=2)
    reference.update_window(
        0, mx.concatenate((state, qkv), axis=1), 3, lengths=cache.lengths
    )

    def forbid(*_args, **_kwargs):
        pytest.fail("Fused GDN prepare dispatched a separate convolution window update")

    with monkeypatch.context() as scoped:
        scoped.setattr(mx, "concatenate", forbid)
        outputs = prepare_gdn(state, conv, gates, gates, bias, bias, qkv=qkv, cache=cache)
        mx.eval(outputs, cache[0])
    assert cache[0] is not state
    _assert_close(cache[0], reference[0], 0)


@pytest.mark.parametrize("accepted", [None, (0, 4), (1, 3), (4, 4)])
def test_prepare_conv_window_transaction(accepted, monkeypatch):
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp.fused_ops import prepare_gdn

    state = mx.random.normal((2, 3, 8192)).astype(mx.bfloat16)
    qkv = mx.random.normal((2, 4, 8192)).astype(mx.bfloat16)
    conv = nn.Conv1d(8192, 8192, 4, groups=8192, bias=False)
    conv.weight = conv.weight.astype(mx.bfloat16)
    gates = mx.zeros((2, 4, 32), dtype=mx.bfloat16)
    bias = mx.zeros((32,), dtype=mx.bfloat16)
    cache = ArraysCache(size=2)
    cache[0] = state
    source = mx.concatenate((state, qkv), axis=1)
    tx = start_speculative_cache([cache], 4)

    def forbid(*_args, **_kwargs):
        pytest.fail("Speculative GDN prepare concatenated convolution history")

    with monkeypatch.context() as scoped:
        scoped.setattr(mx, "concatenate", forbid)
        prepare_gdn(state, conv, gates, gates, bias, bias, qkv=qkv, cache=cache)
        tentative = cache[0]
        _assert_close(tentative, source[:, 4:], 0)
    assert tentative is not state
    if accepted is None:
        tx.abort()
        assert cache[0] is state
        _assert_close(cache[0], source[:, :3], 0)
    else:
        tx.commit(accepted)
        expected = mx.concatenate(
            [source[b : b + 1, keep : keep + 3] for b, keep in enumerate(accepted)]
        )
        _assert_close(cache[0], expected, 0)
        if accepted == (4, 4):
            assert cache[0] is tentative
    _assert_close(state, source[:, :3], 0)


@pytest.mark.parametrize("batch, dtype, activation", [
    (1, mx.bfloat16, "silu"),
    (2, mx.float16, "sigmoid"),
])
def test_projected_replay_fuses_gated_rms_without_changing_history(batch, dtype, activation):
    from mlx_vlm.models.qwen4_exp.gdn_replay import GDNReplay
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNormGated

    mx.random.seed(92)
    state = mx.random.normal((batch, 32, 128, 128)) * 0.075
    actual = GDNReplay(state, window=8)
    reference = GDNReplay(state, window=8)
    norm = Qwen4ExpRMSNormGated(128, 1e-6, activation).eval()
    norm.weight = mx.random.normal((128,))
    mask = mx.broadcast_to(mx.array([[True, False, True, True]]), (batch, 4))
    schedule = ((4, 4), (2, 2), (3, None), (1, 1), (3, 2), (4, 0), (4, 3))
    for index, (width, keep) in enumerate(schedule):
        q, k, v, g, beta = _inputs(batch, length=width)
        inputs = (q.astype(dtype), k.astype(dtype), v.astype(dtype), g, beta)
        if keep == 2 and batch > 1:
            keep = [1, 2]
        gate = mx.random.normal(v.shape).astype(dtype)
        active_mask = mask[:, :width]
        expected = norm(reference.verify(*inputs, mask=active_mask), gate)
        if index < 2:
            # Ensure the common projected path bypasses the standalone norm.
            def forbid(*_args, **_kwargs):
                pytest.fail("Projected replay used the separate gated RMS kernel")

            with pytest.MonkeyPatch.context() as scoped:
                scoped.setattr(Qwen4ExpRMSNormGated, "__call__", forbid)
                output = actual.verify(*inputs, mask=active_mask, gate_norm=(gate, norm))
        else:
            output = actual.verify(*inputs, mask=active_mask, gate_norm=(gate, norm))
        _assert_close(output, expected, 0)
        _assert_close(actual.preview(), reference.preview(), 0)
        for replay in (actual, reference):
            if keep is None:
                replay.abort()
            else:
                replay.commit(keep)
    _assert_close(actual.materialize(), reference.materialize(), 0)


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16])
def test_projected_replay_at_two_byte_offsets(dtype):
    from mlx_vlm.models.qwen4_exp.gdn_replay import GDNReplay

    mx.random.seed(218)
    state = mx.random.normal((2, 32, 128, 128)) * 0.075
    actual = GDNReplay(state, window=8)
    expected = [GDNReplay(state[b : b + 1], window=8) for b in range(2)]
    mask = mx.array([[True, False, True, True], [False, True, False, True]])
    for keep in (2, 0, None, 3, None, 2, 0):
        q, k, v, g, beta = _inputs(2)
        q, k, v = (a.astype(dtype) for a in (q, k, v))

        def offset_view(a):
            flat = mx.concatenate((mx.zeros((1,), dtype=dtype), a.flatten()))
            mx.eval(flat)
            return flat[1:].reshape(a.shape)

        inputs = (q, k, v, g, beta)
        output = actual.verify(offset_view(q), offset_view(k), v, g, beta, mask)
        reference = mx.concatenate([
            replay.verify(*(a[b : b + 1] for a in inputs), mask[b : b + 1])
            for b, replay in enumerate(expected)
        ])
        _assert_close(output, reference, 0.0)
        _assert_close(actual.preview(), mx.concatenate([r.preview() for r in expected]), 0.0)
        for replay in (actual, *expected):
            if keep is None:
                replay.abort()
            else:
                replay.commit(keep)
    _assert_close(actual.materialize(), mx.concatenate([r.materialize() for r in expected]), 0.0)


@pytest.mark.parametrize("batch", [1, 3])
@pytest.mark.parametrize("correlated", [False, True])
def test_replay_matches_snapshot_kernel_over_multiple_flushes(batch, correlated):
    from mlx_vlm.models.qwen4_exp.gdn_replay import GDNReplay

    mx.random.seed(114 + batch)
    state = mx.random.normal((batch, 32, 128, 128)) * 0.075
    replay = GDNReplay(state, window=_WINDOW)
    shared_key = mx.random.normal((batch, 1, 16, 128)) if correlated else None
    flushes = 0
    filled_window = False
    seen_lengths = set()
    # Exercise at least three flushes even for the singleton acceptance schedule.
    for step in range(44):
        lengths = tuple(
            4 if step < 8 else (step + row) % _VERIFY + 1 for row in range(batch)
        )
        seen_lengths.update(lengths)
        # A masked token counts toward the cursor but leaves the GDN state alone.
        mask = (
            mx.array([[False, True, True, True]] + [[True] * 4] * (batch - 1))
            if batch > 1 and step % 5 == 0
            else None
        )
        inputs = _inputs(batch, shared_key=shared_key)
        expected, next_state = _legacy(inputs, state, lengths, mask)
        previous_checkpoints = tuple(row.checkpoint for row in replay._rows)
        previous_lengths = tuple(replay.lengths)
        flush_rows = tuple(n + _VERIFY > _WINDOW for n in previous_lengths)
        filled_window |= max(previous_lengths) + _VERIFY == _WINDOW
        y = replay.verify(*inputs, mask=mask)
        _assert_close(y, expected, 2e-3, context=f"step {step}, retained {lengths}")
        replay.commit(lengths)
        if any(flush_rows):
            flushes += 1
        for b, (row, previous, flushed) in enumerate(
            zip(replay._rows, previous_checkpoints, flush_rows)
        ):
            if flushed:
                assert row.checkpoint is not previous
                _assert_close(
                    row.checkpoint,
                    state[b : b + 1],
                    5e-3,
                    context=f"flush {step}, row {b}",
                )
            else:
                assert row.checkpoint is previous
        assert tuple(replay.lengths) == tuple(
            kept if flushed else old + kept
            for old, kept, flushed in zip(previous_lengths, lengths, flush_rows)
        )
        mx.eval(next_state)
        state = next_state

    assert flushes >= 3
    assert filled_window, "The equality edge h + T == L was not exercised"
    assert seen_lengths == {1, 2, 3, 4}
    materialized = replay.materialize()
    _assert_close(materialized, state, 5e-3, context="materialization")
    assert tuple(replay.lengths) == (0,) * batch
    if batch == 1:
        assert replay.materialize() is materialized


@pytest.mark.parametrize("batch", [1, 3])
def test_mixed_verify_widths_preserve_replay_for_rollback_and_flush(batch):
    from mlx_vlm.models.qwen4_exp.gdn_replay import GDNReplay

    mx.random.seed(72)
    window = 9
    state = mx.random.normal((batch, 32, 128, 128)) * 0.075
    replay = GDNReplay(state, window)
    schedule = ((4, 4), (2, 1), (3, 3), (1, 1), (4, 0), (2, None), (3, 2), (1, 1))
    flushes = 0
    for step, (width, keep) in enumerate(schedule):
        lengths = [width if keep is None else keep] * batch
        if step == 6 and batch == 3:
            lengths = [2, 1, 0]
        mask = (mx.arange(batch * width).reshape(batch, width) + step) % 4 != 3
        inputs = _inputs(batch, length=width)
        old_lengths = replay.lengths
        checkpoints = tuple(row.checkpoint for row in replay._rows)
        old_records = tuple(row.records for row in replay._rows)
        expected, new_state = _legacy(inputs, state, lengths, mask)
        output = replay.verify(*inputs, mask=mask)
        preview = _legacy(inputs, state, [width] * batch, mask)[1]
        _assert_close(output, expected, 2e-3, context=f"step {step}, T={width}")
        _assert_close(replay.preview(), preview, 5e-3, context=f"preview {step}")
        if keep is None:
            replay.abort()
        else:
            replay.commit(lengths)
        if keep in (None, 0):
            assert replay.lengths == old_lengths
            for row, checkpoint, records in zip(replay._rows, checkpoints, old_records):
                assert row.checkpoint is checkpoint
                assert row.records is records
            continue
        new_lengths = []
        for row, old, checkpoint, count in zip(replay._rows, old_lengths, checkpoints, lengths):
            if old + width > window:
                flushes += 1
                new_lengths.append(count)
            else:
                assert row.checkpoint is checkpoint
                new_lengths.append(old + count)
        assert replay.lengths == tuple(new_lengths)
        state = new_state
        mx.eval(state)
    assert flushes >= batch
    _assert_close(replay.materialize(), state, 5e-3)


def test_default_window_reuses_batched_chunks_across_abort_and_partial_commit():
    from mlx_vlm.models.qwen4_exp.gdn_replay import GDNReplay

    mx.random.seed(548)
    state = mx.zeros((2, 32, 128, 128), dtype=mx.float32)
    replay = GDNReplay(state)
    assert replay.window == _WINDOW
    for step in range(8):
        inputs = _inputs(2)
        expected, state = _legacy(inputs, state, [4, 4])
        previous = replay._batched_records
        output = replay.verify(*inputs)
        pending = replay._batched_pending
        assert pending.shape[:2] == (2, 4)
        assert replay._batched_records is previous
        assert replay.lengths == (4 * step, 4 * step)
        _assert_close(output, expected, 2e-3)
        replay.commit(4)
        assert all(
            old is kept for old, kept in zip(previous, replay._batched_records)
        )
        assert replay._batched_records[-1][0] is pending
        mx.eval(state)
    assert replay.lengths == (_WINDOW, _WINDOW)

    records, checkpoint = replay._batched_records, replay.checkpoint
    inputs = _inputs(2)
    expected, preview = _legacy(inputs, state, [4, 4])
    output = replay.verify(*inputs)
    assert replay.lengths == (0, 0)
    assert replay.checkpoint is not checkpoint
    _assert_close(output, expected, 2e-3)
    _assert_close(replay.preview(), preview, 5e-3)
    replay.abort()
    assert replay.lengths == (_WINDOW, _WINDOW)
    assert replay._batched_records is records
    assert replay.checkpoint is checkpoint

    _assert_close(replay.verify(*inputs), expected, 2e-3)
    replay.commit([1, 3])
    assert replay.lengths == (1, 3)
    _, state = _legacy(inputs, state, [1, 3])
    inputs = _inputs(2)
    expected, state = _legacy(inputs, state, [2, 0])
    _assert_close(replay.verify(*inputs), expected, 2e-3)
    replay.commit([2, 0])
    _assert_close(replay.materialize(), state, 5e-3)


@pytest.mark.parametrize("batch", [1, 3])
def test_single_record_chunks_stay_in_window_past_metal_binding_limit(batch):
    from mlx_vlm.models.qwen4_exp.gdn_replay import GDNReplay, _MAX_HISTORY_CHUNKS

    mx.random.seed(661)
    state = mx.zeros((batch, 32, 128, 128), dtype=mx.float32)
    replay = GDNReplay(state)
    checkpoint = replay.checkpoint
    for count in range(_MAX_HISTORY_CHUNKS + 2):
        inputs = _inputs(batch, length=count % 4 + 1)
        expected, state = _legacy(inputs, state, [1] * batch)
        _assert_close(replay.verify(*inputs), expected, 2e-3)
        replay.commit(1)
        assert replay.checkpoint is checkpoint
        assert replay.lengths == (count + 1,) * batch
        mx.eval(state)
    _assert_close(replay.materialize(), state, 5e-3)


def test_fp16_replay_with_a_larger_window():
    from mlx_vlm.models.qwen4_exp.gdn_replay import GDNReplay

    mx.random.seed(83)
    state = mx.zeros((1, 32, 128, 128), dtype=mx.float32)
    replay = GDNReplay(state, window=20)
    for retained in (4, 4, 4, 4, 4, 2):
        q, k, v, g, beta = _inputs(1)
        inputs = (
            q.astype(mx.float16),
            k.astype(mx.float16),
            v.astype(mx.float16),
            g,
            beta,
        )
        y, state = _legacy(inputs, state, [retained])
        _assert_close(replay.verify(*inputs), y, 2e-3)
        replay.commit(retained)
    assert replay.lengths == (2,)
    _assert_close(replay.materialize(), state, 5e-3)


def test_replay_preserves_records_for_odd_head_count():
    from mlx_vlm.models.qwen4_exp.gdn_replay import GDNReplay

    mx.random.seed(110)
    state = mx.zeros((1, 1, 16, 32), dtype=mx.float32)
    replay = GDNReplay(state)
    for retained in (2, 1, 3, 4, 2):
        q = (_unit(mx.random.normal((1, 4, 1, 32))) * 32**-0.5).astype(mx.bfloat16)
        k = _unit(mx.random.normal(q.shape)).astype(mx.bfloat16)
        v = mx.random.normal((1, 4, 1, 16)).astype(mx.bfloat16)
        g = mx.full((1, 4, 1), 0.977)
        beta = mx.full((1, 4, 1), 0.91, dtype=mx.bfloat16)
        inputs = (q, k, v, g, beta)
        y, state = _legacy(inputs, state, [retained])
        _assert_close(replay.verify(*inputs), y, 2e-3)
        replay.commit(retained)
    _assert_close(replay.materialize(), state, 5e-3)


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setenv("MLX_GATED_DELTA_STAGED", "0")
    monkeypatch.delenv("QWEN4_GDN_REPLAY_WINDOW", raising=False)
    module, config = regression_config(
        model_case("qwen4_exp"),
        {
            "text_config": {
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
            }
        },
    )
    mx.random.seed(252)
    lm = module.Model(config).language_model.eval()
    lm.set_dtype(mx.bfloat16)
    return lm


def _forbid_state_selection(*args, **kwargs):
    pytest.fail("Replay commit dispatched the legacy full-state selection kernel")


def _round(model, caches, start, retained, batch=1, width=_VERIFY):
    tokens = mx.broadcast_to(mx.arange(start, start + width)[None], (batch, width))
    hidden, _, tx = model.speculative_verify_hidden(tokens, caches)
    mx.eval(hidden)
    accepted = retained - 1 if isinstance(retained, int) else [n - 1 for n in retained]
    commit_speculative_round(model, caches, tx, accepted, width)
    return hidden


def _caches(model, monkeypatch, toggle, batch=1):
    if toggle is None:
        monkeypatch.delenv("QWEN4_GDN_REPLAY", raising=False)
    else:
        monkeypatch.setenv("QWEN4_GDN_REPLAY", toggle)
    rows = []
    for row in range(batch):
        row_caches = model.make_cache()
        model(mx.arange(1 + row, 8 + row)[None], cache=row_caches)
        mx.eval([entry.state for entry in row_caches])
        rows.append(row_caches)
    if batch == 1:
        return rows[0]
    return [
        entries[0].prefix_cache_merge(entries, [7] * batch) for entries in zip(*rows)
    ]


def _pending(cache):
    replay = cache._gdn_replay
    return (0,) * cache.batch_size if replay is None else tuple(replay.lengths)


def test_model_verifier_toggle_and_ragged_commit(model, monkeypatch):
    legacy = _caches(model, monkeypatch, "0", batch=3)
    replay = _caches(model, monkeypatch, "1", batch=3)
    generation = SimpleNamespace(prompt_cache=replay)
    expected_pending = (0, 0, 0)
    rounds = ((4, [4, 2, 1]), (2, [1, 2, 2]), (3, [2, 1, 3]), (1, [1, 1, 1]), (4, [4, 3, 2]))
    for step, (width, retained) in enumerate(rounds):
        monkeypatch.setenv("QWEN4_GDN_REPLAY", "0")
        expected = _round(model, legacy, 10 + 4 * step, retained, batch=3, width=width)
        with monkeypatch.context() as replay_env:
            replay_env.setenv("QWEN4_GDN_REPLAY", "1")
            replay_env.setattr(
                cache_kernels, "select_temporal_states", _forbid_state_selection
            )
            actual = _round(model, replay, 10 + 4 * step, retained, batch=3, width=width)
        expected_pending = tuple(
            old + kept for old, kept in zip(expected_pending, retained)
        )
        mx.eval(SpeculativeGenerationBatch.cache_states(generation))
        assert _pending(replay[0]) == expected_pending
        assert _pending(legacy[0]) == (0, 0, 0)
        _assert_close(actual, expected, 2e-3, context=f"model verifier step {step}")
    _assert_close(replay[0][1], legacy[0][1], 5e-3)
    _assert_close(replay[0][0], legacy[0][0], 0)


@pytest.mark.parametrize(
    "boundary", ["slot", "state", "snapshot", "filter", "extract", "merge", "trim"]
)
def test_cache_boundary_materializes_committed_replay(model, monkeypatch, boundary):
    legacy = _caches(model, monkeypatch, "0")
    _round(model, legacy, 10, 2)
    expected_conv, expected = legacy[0].state
    replay = _caches(model, monkeypatch, "1")
    _round(model, replay, 10, 2)
    cache = replay[0]
    original_conv = cache[0]
    assert _pending(cache) == (2,)

    if boundary == "slot":
        actual = cache[1]
    elif boundary == "state":
        actual = cache.state[1]
    elif boundary == "snapshot":
        adapter = CheckpointAdapter()
        fragment = adapter.capture(cache, prefix_len=9)
        restored = model.make_cache()[0]
        adapter.restore(restored, fragment)
        _assert_close(restored[0], expected_conv, 0)
        actual = restored[1]
    elif boundary == "filter":
        cache.filter(mx.array([0]))
        assert _pending(cache) == (0,)
        actual = cache[1]
    elif boundary == "extract":
        extracted = cache.extract(0)
        _assert_close(extracted[0], expected_conv, 0)
        actual = extracted[1]
    elif boundary == "merge":
        merged = type(cache).merge([cache, legacy[0]])
        _assert_close(merged[0], mx.concatenate([expected_conv] * 2), 0)
        _assert_close(merged[1], mx.concatenate([expected] * 2), 5e-3)
        actual = merged[1][:1]
    else:
        assert cache.trim(0) == 0
        assert _pending(cache) == (0,)
        actual = cache[1]

    assert _pending(cache) == (0,)
    _assert_close(actual, expected, 5e-3, context=boundary)
    _assert_close(cache[0], expected_conv, 0)
    if boundary != "filter":
        assert cache[0] is original_conv


@pytest.mark.parametrize("batch,length", [(1, 1), (1, 4), (1, 7), (3, 7)])
def test_regular_forward_materializes_pending_replay(model, monkeypatch, batch, length):
    retained = [2] if batch == 1 else [2, 1, 4]
    legacy = _caches(model, monkeypatch, "0", batch=batch)
    _round(model, legacy, 10, retained, batch=batch)
    continuation = mx.broadcast_to(mx.arange(30, 30 + length)[None], (batch, length))
    expected = model(continuation, cache=legacy).logits

    replay = _caches(model, monkeypatch, "1", batch=batch)
    _round(model, replay, 10, retained, batch=batch)
    assert _pending(replay[0]) == tuple(retained)
    actual = model(continuation, cache=replay).logits

    assert _pending(replay[0]) == (0,) * batch
    _assert_close(actual, expected, 1e-2, context=f"regular T={length}")
    _assert_close(replay[0][1], legacy[0][1], 5e-3)
    _assert_close(replay[0][0], legacy[0][0], 0)


@pytest.mark.parametrize("operation", ["commit_zero", "abort"])
@pytest.mark.parametrize("flush", [False, True])
def test_zero_rollback_preserves_committed_prefix(model, monkeypatch, operation, flush):
    if flush:
        monkeypatch.setenv("QWEN4_GDN_REPLAY_WINDOW", "5")
    legacy = _caches(model, monkeypatch, "0")
    _round(model, legacy, 10, 2)
    replay = _caches(model, monkeypatch, "1")
    _round(model, replay, 10, 2)
    assert _pending(replay[0]) == (2,)

    hidden, _, tx = model.speculative_verify_hidden(mx.arange(20, 24)[None], replay)
    mx.eval(hidden)
    if operation == "abort":
        tx.abort()
    else:
        tx.commit([0])

    assert _pending(replay[0]) == (2,)
    _assert_close(replay[0][1], legacy[0][1], 5e-3)
    _assert_close(replay[0][0], legacy[0][0], 0)
    assert replay[1].offset == legacy[1].offset


def test_default_toggle_and_custom_window(model, monkeypatch):
    monkeypatch.setenv("QWEN4_GDN_REPLAY_WINDOW", "5")
    caches = _caches(model, monkeypatch, None)
    _round(model, caches, 10, 2)
    assert _pending(caches[0]) == (2,)
    _round(model, caches, 20, 1)
    assert _pending(caches[0]) == (1,)


def test_toggle_off_materializes_replay_before_legacy_verify(model, monkeypatch):
    replay = _caches(model, monkeypatch, "1")
    _round(model, replay, 10, 2)
    assert _pending(replay[0]) == (2,)

    legacy = _caches(model, monkeypatch, "0")
    _round(model, legacy, 10, 2)
    expected = _round(model, legacy, 20, 1)
    actual = _round(model, replay, 20, 1)

    assert _pending(replay[0]) == (0,)
    _assert_close(actual, expected, 2e-3)
    _assert_close(replay[0][1], legacy[0][1], 5e-3)


def test_state_read_during_verification_preserves_partial_commit(model, monkeypatch):
    def verify(toggle):
        caches = _caches(model, monkeypatch, toggle)
        _round(model, caches, 10, 2)
        hidden, _, tx = model.speculative_verify_hidden(mx.arange(20, 24)[None], caches)
        mx.eval(hidden)
        return caches, tx

    legacy, legacy_transaction = verify("0")
    replay, replay_transaction = verify("1")
    assert _pending(replay[0]) == (2,)
    _assert_close(replay[0].state[1], legacy[0].state[1], 5e-3)
    assert _pending(replay[0]) == (0,)

    legacy_transaction.commit([3])
    replay_transaction.commit([3])
    assert _pending(replay[0]) == (3,)
    _assert_close(replay[0][1], legacy[0][1], 5e-3)
    _assert_close(replay[0][0], legacy[0][0], 0)
