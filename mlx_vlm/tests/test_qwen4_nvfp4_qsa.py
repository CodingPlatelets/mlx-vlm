import unittest
from ctypes import addressof, c_char
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx

from mlx_vlm.apc import (
    DiskBlockStore,
    apc_disk_namespace,
    make_warm_batch_exact_cache_multi,
    snapshot_prompt_cache_row,
)
from mlx_vlm.models.base import slice_kv_sequence
from mlx_vlm.models.qwen3_5.language import Qwen3_5RotaryEmbedding
from mlx_vlm.models.qwen4_exp import fused_ops, qsa_kernel, qsa_kv_cache
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpQSAIndexer, Qwen4ExpRMSNorm
from mlx_vlm.models.qwen4_exp.qsa_kernel import (
    QSAExecutionPlan,
    _decode_splits,
    _prefill_pairs,
    _unpruned_prefill,
    qsa_sparse_attention,
    rank_index_blocks,
    score_index_blocks,
    select_index_blocks,
    select_qsa_execution_plan,
)
from mlx_vlm.models.qwen4_exp.qsa_kv_cache import (
    BatchQSANVFP4KVCache,
    QSAKVCache,
    QSANVFP4KVCache,
)
from mlx_vlm.speculative.cache_state import start_speculative_cache


def _kv_inputs(batch, length):
    keys = mx.random.normal((batch, 2, length, 256)).astype(mx.bfloat16)
    values = mx.random.normal((batch, 2, length, 256)).astype(mx.bfloat16)
    return keys, values


def _append(cache, batch, length, start, mrope=False):
    keys, values = _kv_inputs(batch, length)
    positions = mx.broadcast_to(mx.arange(start, start + length)[None], (batch, length))
    if mrope:
        positions = positions[None] + mx.arange(3)[:, None, None]
    cache.update_indexer(keys[:, 0, :, :128], positions)
    cache.update_and_fetch(keys, values)


def _lazy_qsa_fault():
    if mx.default_device() == mx.gpu and mx.metal.is_available():
        # Metal compiles custom kernels when their graph is submitted.
        kernel = mx.fast.metal_kernel(
            name="qwen4_nvfp4_test_failed_pack",
            input_names=["source"],
            output_names=["out"],
            source="out[0] = qwen4_nvfp4_injected_undefined_pack(source[0]);",
        )
        return kernel(
            inputs=[mx.zeros((1,), dtype=mx.uint32)],
            grid=(1, 1, 1),
            threadgroup=(1, 1, 1),
            output_shapes=[(1,)],
            output_dtypes=[mx.uint32],
        )[0]
    # The local MLX CPU GatherMM rejects BF16 in eval_cpu.
    x = mx.ones((1, 1, 1), dtype=mx.bfloat16)
    indices = mx.zeros((1,), dtype=mx.uint32)
    return mx.gather_mm(x, x, lhs_indices=indices, rhs_indices=indices, stream=mx.cpu)


class QSAKVCacheTests(unittest.TestCase):
    def assert_cache_tree_equal(self, expected, actual):
        if isinstance(expected, mx.array):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertEqual(actual.shape, expected.shape)
            self.assertTrue(mx.array_equal(actual, expected).item())
        elif isinstance(expected, (tuple, list)):
            self.assertEqual(len(actual), len(expected))
            for a, b in zip(expected, actual):
                self.assert_cache_tree_equal(a, b)
        else:
            self.assertEqual(actual, expected)

    def test_packed_storage_matches_mlx(self):
        keys, values = _kv_inputs(1, 17)
        cache = QSANVFP4KVCache()
        cache.update_and_fetch(keys[..., :11, :], values[..., :11, :])
        actual = cache.update_and_fetch(keys[..., 11:, :], values[..., 11:, :])
        for original, (codes, scales) in zip((keys, values), actual):
            self.assertEqual(codes.shape, (1, 2, 17, 32))
            self.assertEqual(scales.shape, (1, 2, 17, 16))
            self.assertEqual(codes.dtype, mx.uint32)
            self.assertEqual(scales.dtype, mx.uint8)
            self.assertEqual(codes.nbytes + scales.nbytes, 17 * 2 * 144)
            expected = mx.quantize(original, group_size=16, bits=4, mode="nvfp4")
            self.assert_cache_tree_equal(expected, (codes, scales))
        expected = tuple(
            mx.dequantize(*pair, group_size=16, bits=4, mode="nvfp4", dtype=mx.float32)
            for pair in actual
        )
        self.assert_cache_tree_equal(
            expected, cache.dequantize(*actual, dtype=mx.float32)
        )

    def test_one_million_context_reserves_packed_bytes_exactly(self):
        cache = QSANVFP4KVCache(indexer_kv_dtype="fp8")
        _append(cache, 1, 4, 0, mrope=True)
        cache.append_index_blocks(mx.zeros((1, 1, 1, 128), dtype=mx.bfloat16), 4)
        limit = 1_048_576
        self.assertEqual(cache.memory_profile(4).footprint(limit), 876 * limit)
        cache.prefix_cache_reserve(limit)
        self.assertEqual(cache.nbytes, 876 * limit)
        self.assertEqual((cache.offset, cache.index_offset), (4, 4))

    def test_nvfp4_single_group_preserves_native_layout(self):
        x = mx.arange(16, dtype=mx.float32).reshape(1, 1, 1, 16)
        padded = mx.pad(x, [(0, 0)] * 3 + [(0, 16)])
        codes, scales = mx.quantize(padded, group_size=16, bits=4, mode="nvfp4")
        cache = QSANVFP4KVCache()
        keys, values = cache.update_and_fetch(x, x)
        self.assert_cache_tree_equal((codes[..., :2], scales[..., :1]), keys)
        expected = mx.dequantize(
            codes, scales, group_size=16, bits=4, mode="nvfp4", dtype=mx.float32
        )
        unpacked, _ = cache.dequantize(keys, values, dtype=mx.float32)
        self.assert_cache_tree_equal(expected[..., :16], unpacked)

    def test_short_nvfp4_appends_match_native_packing_after_ragged_commit(self):
        for batch_size in (1, 2):
            cache = (
                QSANVFP4KVCache(indexer_kv_dtype="fp8")
                if batch_size == 1
                else BatchQSANVFP4KVCache([0, 0], indexer_kv_dtype="fp8")
            )
            cache.reserve(512)
            prefix = _kv_inputs(batch_size, 11)
            cache.update_and_fetch(*prefix)
            round_inputs = _kv_inputs(batch_size, 4)
            txn = start_speculative_cache([cache], 4)
            retained = cache.update_and_fetch(*round_inputs)
            accepted = [1, 3][:batch_size]
            txn.commit(accepted)

            capacities = [plane.shape[2] for pair in (cache.keys, cache.values) for plane in pair]
            saved = [
                (cache if batch_size == 1 else cache.extract(i)).prefix_cache_snapshot()
                for i in range(batch_size)
            ]
            for length in range(1, 9):
                with self.subTest(batch=batch_size, length=length):
                    txn = start_speculative_cache([cache], length)
                    # Both head planes and feature rows retain non-contiguous strides.
                    incoming = tuple(x[..., ::2, :] for x in _kv_inputs(batch_size, length * 2))
                    cache.update_and_fetch(*incoming)
                    self.assertEqual(
                        [plane.shape[2] for pair in (cache.keys, cache.values) for plane in pair],
                        capacities,
                    )
                    for i, keep in enumerate(accepted):
                        row = cache if batch_size == 1 else cache.extract(i)
                        self.assertEqual(row.offset, 11 + keep + length)
                        expected = [
                            mx.quantize(
                                mx.concatenate((base[i:i + 1], draft[i:i + 1, :, :keep], new[i:i + 1]), axis=2),
                                group_size=16, bits=4, mode="nvfp4",
                            )
                            for base, draft, new in zip(prefix, round_inputs, incoming)
                        ]
                        self.assert_cache_tree_equal(expected, row.state[:2])
                    txn.abort()
                    for i, snapshot in enumerate(saved):
                        row = cache if batch_size == 1 else cache.extract(i)
                        self.assert_cache_tree_equal(snapshot["state"], row.state)
            original = tuple(
                mx.quantize(mx.concatenate((old, draft), axis=2), group_size=16, bits=4, mode="nvfp4")
                for old, draft in zip(prefix, round_inputs)
            )
            self.assert_cache_tree_equal(original, retained)

    def test_failed_lazy_nvfp4_tail_leaves_committed_planes_reusable(self):
        def quantize(x):
            return mx.quantize(x, group_size=16, bits=4, mode="nvfp4")

        def failed_pack(keys, values):
            fault = _lazy_qsa_fault()
            batch, heads, width, dim = keys.shape
            codes = mx.broadcast_to(fault.reshape(()).astype(mx.uint32), (batch, heads, width, dim // 8))
            scales = mx.zeros((batch, heads, width, dim // 16), dtype=mx.uint8)
            return (codes, scales), (codes, scales)

        for batch_size, committed in ((1, (11,)), (2, (9, 11))):
            with self.subTest(batch=batch_size):
                cache = QSANVFP4KVCache() if batch_size == 1 else BatchQSANVFP4KVCache([0, 0])
                cache.reserve(512)
                prefix = _kv_inputs(batch_size, 11)
                cache.update_and_fetch(*prefix)
                if batch_size == 2:
                    cache.trim_right([2, 0])
                mx.eval(cache.keys, cache.values)
                owners = (*cache.keys, *cache.values)
                incoming = _kv_inputs(batch_size, 4)

                with self.assertRaisesRegex(RuntimeError, "GatherMM|qwen4_nvfp4_injected_undefined_pack"):
                    with start_speculative_cache([cache], 4), patch.object(
                        qsa_kv_cache, "_pack_nvfp4_tails", side_effect=failed_pack
                    ):
                        mx.eval(cache.update_and_fetch(*incoming))

                for before, current in zip(owners, (*cache.keys, *cache.values), strict=True):
                    self.assertIs(current, before)
                for i, length in enumerate(committed):
                    row = cache if batch_size == 1 else cache.extract(i)
                    self.assertEqual(row.offset, length)
                    mx.eval(row.state)
                    expected = tuple(quantize(x[i:i + 1, :, :length]) for x in prefix)
                    self.assert_cache_tree_equal(expected, row.state[:2])

                accepted = (2, 3)[:batch_size]
                with start_speculative_cache([cache], 4) as transaction:
                    mx.eval(cache.update_and_fetch(*incoming))
                    transaction.commit(accepted)
                self.assertFalse(cache._kv_storage._rollback_guards)
                for i, (length, count) in enumerate(zip(committed, accepted, strict=True)):
                    row = cache if batch_size == 1 else cache.extract(i)
                    self.assertEqual(row.offset, length + count)
                    expected = tuple(
                        quantize(mx.concatenate((old[i:i + 1, :, :length], new[i:i + 1, :, :count]), axis=2))
                        for old, new in zip(prefix, incoming, strict=True)
                    )
                    self.assert_cache_tree_equal(expected, row.state[:2])

    def test_failed_lazy_index_suffix_preserves_fp8_index_prefix_and_retry(self):
        width, ratio = 4, 4

        def fault_like(array):
            return mx.broadcast_to(_lazy_qsa_fault().reshape(()).astype(array.dtype), array.shape)

        for batch in (1, 2):
            for plane in ("keys", "positions", "fp8_blocks"):
                with self.subTest(batch=batch, failed_plane=plane):
                    cache = (
                        QSANVFP4KVCache(indexer_kv_dtype="fp8") if batch == 1 else
                        BatchQSANVFP4KVCache([0, 0], indexer_kv_dtype="fp8")
                    )
                    cache.reserve(64)
                    _append(cache, batch, 12, 0)
                    blocks = mx.ones((batch, 1, 3, 128), dtype=mx.bfloat16)
                    cache.append_index_blocks(blocks, ratio)
                    ends = (12,) if batch == 1 else (9, 12)
                    if batch > 1:
                        cache.trim_right([3, 0])
                    mx.eval(cache.evaluation_state())
                    before = []
                    for i in range(batch):
                        row = cache if batch == 1 else cache.extract(i)
                        before.append(tuple(mx.array(x.tolist(), dtype=x.dtype) for x in row._index_state[:3]))
                    incoming_keys = mx.full((batch, width, 128), 2, dtype=mx.bfloat16)
                    positions = mx.array(ends, dtype=mx.int32)[:, None] + mx.arange(width)
                    encoded = mx.to_fp8(mx.full((batch, 1, 1, 128), 2, dtype=mx.bfloat16))
                    firsts = tuple(end // ratio for end in ends)
                    counts = tuple(first + 1 for first in firsts)

                    with self.assertRaisesRegex(RuntimeError, "GatherMM|qwen4_nvfp4_injected_undefined_pack"):
                        with start_speculative_cache([cache], width):
                            raw, full_positions = cache.update_indexer(
                                fault_like(incoming_keys) if plane == "keys" else incoming_keys,
                                fault_like(positions) if plane == "positions" else positions,
                            )
                            if plane == "fp8_blocks":
                                # Inject a genuinely lazy failure at the output of the FP8 pool.
                                norm = SimpleNamespace(training=False, weight=mx.ones(128), eps=1e-5)
                                rotary = SimpleNamespace(
                                    fused_apply=True, pairing="half_split", dim=2,
                                    inv_freq=mx.ones(1), position_selector=mx.zeros(1, mx.int32),
                                )
                                with (
                                    patch.object(qsa_kernel, "_metal_available", return_value=True),
                                    patch.object(qsa_kernel, "_metal_kernel", return_value=lambda **_: [fault_like(encoded)]),
                                ):
                                    pooled = qsa_kernel.fuse_decode_index_blocks(
                                        cache, raw, full_positions, mx.zeros((batch,), mx.int32),
                                        firsts, counts, 1, ratio, norm, rotary,
                                    )
                                self.assertIsNotNone(pooled)
                            mx.eval(cache.evaluation_state())

                    for i, end in enumerate(ends):
                        row = cache if batch == 1 else cache.extract(i)
                        self.assertEqual(row.index_offset, end)
                        self.assert_cache_tree_equal(before[i], row._index_state[:3])

                    with start_speculative_cache([cache], width) as transaction:
                        cache.update_indexer(incoming_keys, positions)
                        if batch == 1:
                            cache.append_index_blocks(encoded, ratio, encoded=True)
                        else:
                            cache.store_index_blocks(encoded, ratio, firsts, counts, encoded=True)
                        cache.update_and_fetch(*_kv_inputs(batch, width))
                        mx.eval(cache.evaluation_state())
                        transaction.commit([width] * batch)

                    for i, end in enumerate(ends):
                        row = cache if batch == 1 else cache.extract(i)
                        self.assertEqual(row.index_offset, end + width)
                        old_keys, old_positions, old_blocks = before[i]
                        expected = (
                            mx.concatenate((old_keys, incoming_keys[i:i + 1]), axis=1),
                            mx.concatenate((old_positions, positions[i:i + 1]), axis=-1),
                            mx.concatenate((old_blocks, encoded[i:i + 1]), axis=2),
                        )
                        self.assert_cache_tree_equal(expected, row._index_state[:3])

    def test_failed_speculative_write_preserves_committed_nvfp4_and_retry(self):
        for batch, primitive in ((1, "SliceUpdate"), (2, "ScatterAxis"), (2, None)):
            with self.subTest(batch=batch, primitive=primitive):
                width = 4
                cache = QSANVFP4KVCache() if batch == 1 else BatchQSANVFP4KVCache([0, 0])
                cache.reserve(64)
                prefix = _kv_inputs(batch, 12)
                mx.eval(cache.update_and_fetch(*prefix))
                ends = (12,) if batch == 1 else (9, 12)
                if batch == 2:
                    cache.trim_right([3, 0])
                incoming = _kv_inputs(batch, width)

                if primitive is not None:
                    # Fail submission after the fourth plane's wrapper has
                    # adopted the new primitive, while other writes succeed.
                    target = cache.values[1]
                    evaluate_name = "async_eval" if qsa_kv_cache._metal_available() else "eval"
                    evaluate = getattr(mx, evaluate_name)

                    def fail_write(*arrays):
                        if any(array is target for array in arrays):
                            graph = StringIO()
                            mx.export_to_dot(graph, target)
                            if primitive in graph.getvalue():
                                evaluate(*(array for array in arrays if array is not target))
                                raise RuntimeError(f"injected {primitive} submission failure")
                        return evaluate(*arrays)

                    fault = patch.object(mx, evaluate_name, side_effect=fail_write)
                    error = f"injected {primitive}"
                else:
                    scatter = mx.put_along_axis
                    calls = 0

                    def fail_scatter(*args, **kwargs):
                        nonlocal calls
                        calls += 1
                        candidate = scatter(*args, **kwargs)
                        if calls == 4:
                            return mx.depends(candidate, _lazy_qsa_fault())
                        return candidate

                    fault = patch.object(mx, "put_along_axis", side_effect=fail_scatter)
                    error = "GatherMM|qwen4_nvfp4_injected_undefined_pack"

                with self.assertRaisesRegex(RuntimeError, error):
                    with start_speculative_cache([cache], width), fault:
                        cache.update_and_fetch(*incoming)
                        mx.eval(cache.evaluation_state())

                def check_prefix(with_tail=False):
                    for i, end in enumerate(ends):
                        row = cache if batch == 1 else cache.extract(i)
                        self.assertEqual(row.offset, end + (width if with_tail else 0))
                        expected = []
                        for old, new in zip(prefix, incoming, strict=True):
                            keys = old[i:i + 1, :, :end]
                            if with_tail:
                                keys = mx.concatenate((keys, new[i:i + 1]), axis=2)
                            expected.append(QSANVFP4KVCache.pack(keys))
                        self.assert_cache_tree_equal(tuple(expected), row.state[:2])

                check_prefix()
                with start_speculative_cache([cache], width) as transaction:
                    mx.eval(cache.update_and_fetch(*incoming))
                    transaction.commit([width] * batch)
                check_prefix(with_tail=True)

    def test_speculative_nvfp4_append_donates_preallocated_long_prefix(self):
        def addresses(cache):
            result = []
            for plane in (*cache.keys, *cache.values):
                with memoryview(plane) as view:
                    result.append(addressof(c_char.from_buffer(view)))
            return result

        for batch, trim in ((1, 0), (2, 0), (2, 3)):
            with self.subTest(batch=batch, trim=trim):
                cache = QSANVFP4KVCache() if batch == 1 else BatchQSANVFP4KVCache([0, 0])
                cache.reserve(44_016)
                prefix = mx.zeros((batch, 2, 44_000, 256), dtype=mx.bfloat16)
                mx.eval(cache.update_and_fetch(prefix, prefix))
                if trim:
                    cache.trim_right([trim, 0])
                backing = cache.evaluation_state()
                self.assertIs(backing[0], cache.keys)
                self.assertIs(backing[1], cache.values)
                self.assertGreater(backing[0][0].shape[2], cache.size())
                del backing
                before = addresses(cache)
                tail = _kv_inputs(batch, 4)
                with start_speculative_cache([cache], 4) as transaction:
                    mx.eval(cache.update_and_fetch(*tail))
                    self.assertEqual(addresses(cache), before)
                    transaction.commit([4] * batch)
                self.assertEqual(cache.size(), 44_004)
                if batch == 2:
                    self.assertEqual(cache.row_ends, (44_004 - trim, 44_004))

    def test_index_capacity_and_complete_blocks_survive_trim(self):
        for cls in (QSAKVCache, QSANVFP4KVCache):
            with self.subTest(cache=cls.__name__):
                cache = cls(indexer_kv_dtype="fp8")
                _append(cache, 1, 15, 0)
                index_capacity = cache._index_keys.shape[1]
                position_capacity = cache._index_positions.shape[-1]
                blocks = mx.random.normal((1, 1, 3, 128)).astype(mx.bfloat16)
                cache.append_index_blocks(blocks, 4)
                _append(cache, 1, 2, 15, mrope=True)
                cache.append_index_blocks(mx.ones((1, 1, 1, 128), dtype=mx.bfloat16), 4)
                self.assertEqual(cache.index_position_ids.shape, (3, 1, 17))
                self.assertEqual(
                    cache.index_position_ids[:, 0, -1].tolist(), [16, 17, 18]
                )
                self.assertEqual(cache.trim(2), 2)
                self.assertEqual(cache.offset, 15)
                self.assertEqual(cache.index_offset, 15)
                self.assertEqual(cache._index_keys.shape[1], index_capacity)
                self.assertEqual(cache._index_positions.shape[-1], position_capacity)
                self.assertEqual(cache.index_block_ratio, 4)
                self.assert_cache_tree_equal(mx.to_fp8(blocks), cache.index_block_keys)
                self.assertEqual(cache.memory_profile(15).source_bytes, cache.nbytes)
                _append(cache, 1, 260, 15)
                self.assertEqual(cache.index_keys.shape[1], 275)
                self.assertGreater(cache._index_keys.shape[1], index_capacity)
                self.assert_cache_tree_equal(mx.to_fp8(blocks), cache.index_block_keys)

    def test_batch_lifecycle_and_ragged_speculative_rollback(self):
        batch = BatchQSANVFP4KVCache([0, 0], indexer_kv_dtype="fp8")
        _append(batch, 2, 7, 0, mrope=True)
        batch.append_index_blocks(mx.ones((2, 1, 1, 128), dtype=mx.bfloat16), 4)
        speculation = start_speculative_cache([batch], 4)
        _append(batch, 2, 4, 7, mrope=True)
        expected = [batch.extract(i) for i in range(2)]
        speculation.commit([1, 3])
        self.assertEqual(batch.offset.tolist(), [8, 10])
        self.assertEqual(batch.left_padding.tolist(), [0, 0])
        self.assertEqual(batch.row_ends, (8, 10))
        self.assertEqual(batch.index_row_ends, (8, 10))
        self.assertEqual(batch.index_offset, 10)
        self.assertEqual(batch.index_block_keys.shape[2], 1)
        for i, count in enumerate([3, 1]):
            expected[i].trim(count)
            actual = batch.extract(i)
            self.assert_cache_tree_equal(expected[i].state, actual.state)
            self.assertEqual(actual.indexer_kv_dtype, "fp8")

        snapshot = batch.prefix_cache_snapshot()
        restored = BatchQSANVFP4KVCache.from_state(
            snapshot["state"], snapshot["meta_state"]
        )
        self.assert_cache_tree_equal(batch.state, restored.state)
        restored.filter(mx.array([0]))
        self.assertEqual(restored.left_padding.tolist(), [0])
        self.assert_cache_tree_equal(
            expected[0].state[:4], restored.extract(0).state[:4]
        )
        restored.extend(expected[1].to_batch([0]))
        self.assertEqual(restored.offset.tolist(), [8, 10])
        for row in range(2):
            self.assert_cache_tree_equal(
                batch.extract(row).state[:4], restored.extract(row).state[:4]
            )

        restored.prepare(right_padding=[0, 1], lengths=[2, 1])
        self.assertEqual(restored.extract(1).offset, 10)
        restored = type(restored).merge([restored.extract(0), restored.extract(1)])
        self.assertEqual(restored.kv_cache._right_padding.tolist(), [0, 1])
        _append(restored, 2, 2, 10)
        restored.finalize()
        self.assertEqual(restored.offset.tolist(), [10, 11])

    def test_abort_restores_index_cursor_before_main_kv_append(self):
        cache = QSANVFP4KVCache()
        _append(cache, 1, 7, 0)
        expected = cache.state
        speculation = start_speculative_cache([cache], 4)
        cache.update_indexer(mx.zeros((1, 4, 128)), mx.arange(7, 11)[None])
        self.assertEqual(cache.index_offset, 11)
        speculation.abort()
        self.assertEqual(cache.offset, 7)
        self.assertEqual(cache.index_offset, 7)
        self.assert_cache_tree_equal(expected, cache.state)

    def test_legacy_uniform_conversion_keeps_auxiliary_state_through_batching(self):
        cache = QSAKVCache(indexer_kv_dtype="fp8")
        _append(cache, 1, 8, 0)
        cache.append_index_blocks(mx.ones((1, 1, 2, 128), dtype=mx.bfloat16), 4)
        packed = cache.to_quantized(group_size=32, bits=4)
        batch = packed.to_batch([0])
        self.assertEqual(batch.group_size, 32)
        self.assertEqual(batch.bits, 4)
        self.assert_cache_tree_equal(packed.state, batch.extract(0).state)
        merged = type(batch).merge([packed, packed])
        self.assert_cache_tree_equal(packed.state, merged.extract(1).state)

    def test_exact_apc_persists_packed_state_and_fp8_policy(self):
        cache = QSANVFP4KVCache(indexer_kv_dtype="fp8")
        _append(cache, 1, 8, 0)
        cache.append_index_blocks(mx.ones((1, 1, 2, 128), dtype=mx.bfloat16), 4)
        (snapshot,) = snapshot_prompt_cache_row([cache])
        self.assert_cache_tree_equal(cache.state, snapshot.state)
        with TemporaryDirectory() as directory:
            disk = DiskBlockStore(Path(directory))
            try:
                self.assertTrue(
                    disk.save_exact_cache(1, range(8), 0, [snapshot], synchronous=True)
                )
                tokens, extra_hash, (warm,) = disk.load_exact_cache(
                    1, min_capacity_tokens=17
                )
            finally:
                disk.close()
        self.assertEqual(tokens, tuple(range(8)))
        self.assertEqual(extra_hash, 0)
        self.assertIsInstance(warm, QSANVFP4KVCache)
        self.assertEqual(warm.indexer_kv_dtype, "fp8")
        self.assert_cache_tree_equal(snapshot.state, warm.state)
        warm.trim(4)
        self.assert_cache_tree_equal(
            snapshot.index_block_keys[:, :, :1], warm.index_block_keys
        )

        (batch,), length = make_warm_batch_exact_cache_multi(
            [[snapshot], [QSAKVCache()]],
            [8, 0],
            kv_quant_config={"scheme": "nvfp4", "qsa_indexer_kv_dtype": "fp8"},
        )
        self.assertEqual(length, 8)
        self.assertIsInstance(batch, BatchQSANVFP4KVCache)
        self.assertEqual(batch.indexer_kv_dtype, "fp8")
        self.assert_cache_tree_equal(snapshot.state[:4], batch.extract(0).state[:4])
        self.assertIsInstance(batch.extract(1), QSANVFP4KVCache)
        self.assertEqual(batch.extract(1).offset, 0)
        default = apc_disk_namespace("qwen4", kv_quant_scheme="nvfp4")
        explicit = apc_disk_namespace(
            "qwen4",
            kv_quant_scheme="nvfp4",
            kv_bits=4,
            kv_group_size=16,
            quantized_kv_start=0,
        )
        fp8 = apc_disk_namespace(
            "qwen4", kv_quant_scheme="nvfp4", qsa_indexer_kv_dtype="fp8"
        )
        self.assertEqual(default, explicit)
        self.assertNotEqual(default, fp8)


class QSAIndexerTests(unittest.TestCase):
    def test_topk_matches_argpartition_with_causal_counts(self):
        # Include a large row, the first pruning boundary, and a padded row.

        blocks, k = 10_993, 512
        permutation = mx.random.permutation(blocks).astype(mx.float32)
        # Distinct scores make the comparison valid even on backends with
        # unstable argpartition. Use a strided [B, Q, blocks] score view.
        scores = mx.broadcast_to(permutation[:, None], (blocks, 8))
        scores = scores.T.reshape(2, 4, blocks)
        counts = mx.array([[blocks, 513, 512, 511], [703, 2, 0, blocks - 5]])
        actual = select_index_blocks(scores, counts, k)
        indices = mx.arange(blocks)
        masked = mx.where(indices < counts[..., None], scores, -mx.inf)
        expected = mx.argpartition(masked, kth=-k, axis=-1)[..., -k:].astype(mx.int32)
        expected = mx.sort(
            mx.where(expected < counts[..., None], expected, blocks), axis=-1
        )
        expected = mx.where(expected < blocks, expected, -1)
        self.assertTrue(mx.array_equal(actual, expected).item())

    def test_one_million_context_topk(self):
        blocks, topk = 262_144, 512
        scores = mx.arange(blocks, dtype=mx.float32)[None, None, :]
        valid = blocks - 17
        picks = select_index_blocks(scores, mx.array([[valid]]), topk)
        self.assertEqual(picks.tolist()[0][0], list(range(valid - topk, valid)))

    def test_ties_favor_newer_blocks_and_emit_sorted_ids(self):

        scores = mx.ones((1, 2, 1_037))
        counts = mx.array([[1_037, 8]])
        actual = select_index_blocks(scores, counts, 512).tolist()[0]
        self.assertEqual(actual[0], list(range(525, 1_037)))
        self.assertEqual(actual[1], list(range(8)) + [-1] * 504)

    def test_tied_scores_across_rank_storage_boundary(self):
        for blocks in (16_384, 16_385):
            for score in (0.0, -float("inf")):
                with self.subTest(blocks=blocks, score=score):
                    scores = mx.full((1, 3, blocks), score)
                    counts = mx.array([[blocks, blocks - 1, 3]])
                    self.assertEqual(select_index_blocks(scores, counts, 8).tolist()[0], [
                        list(range(blocks - 8, blocks)),
                        list(range(blocks - 9, blocks - 1)),
                        [0, 1, 2, -1, -1, -1, -1, -1],
                    ])

    def test_rank_chunks_submit_without_host_joins(self):
        blocks = 16_385
        keys = mx.zeros((1, 1, blocks, 32), dtype=mx.bfloat16)
        queries = mx.ones((1, 1, 5, 32), dtype=mx.bfloat16)
        counts = mx.array([[0, 3, blocks - 1, blocks, 32]])
        with (
            patch.object(qsa_kernel, "_INDEX_SCORE_BUDGET_BYTES", blocks * 4 * 2),
            patch.object(mx, "eval", side_effect=AssertionError("ranking joined the host")),
            patch.object(mx, "async_eval", wraps=mx.async_eval) as submit,
        ):
            picks = rank_index_blocks(queries, keys, counts, 8)
        self.assertEqual(submit.call_count, 3)
        self.assertEqual(picks.tolist()[0], [
            [-1] * 8, [0, 1, 2] + [-1] * 5,
            list(range(blocks - 9, blocks - 1)), list(range(blocks - 8, blocks)),
            list(range(24, 32)),
        ])

    @unittest.skipUnless(mx.metal.is_available(), "Metal device required")
    def test_short_fp8_pool_matches_separate_rms_and_mrope(self):
        norm = Qwen4ExpRMSNorm(128)
        norm.weight = mx.random.uniform(-0.2, 0.2, (128,))
        norm.eval()
        rotary = Qwen3_5RotaryEmbedding(64)
        for batch_size in (1, 2):
            pads = (0, 1)[:batch_size]
            firsts = (2, 3)[:batch_size]
            counts = (4, 4)[:batch_size]
            left = mx.array(pads, dtype=mx.int32)
            keys = mx.random.normal((batch_size, 18, 256)).astype(mx.bfloat16)[..., ::2]
            positions = mx.broadcast_to(mx.arange(18)[None], (batch_size, 18))
            block_starts = left[:, None] + 4 * (
                mx.array(firsts, dtype=mx.int32)[:, None] + mx.arange(2)[None]
            )
            for full_positions in (positions, positions[None] * (1 + mx.arange(3)[:, None, None])):
                with self.subTest(batch=batch_size, rank=full_positions.ndim):
                    cache = (
                        QSANVFP4KVCache(indexer_kv_dtype="fp8")
                        if batch_size == 1 else BatchQSANVFP4KVCache(pads, indexer_kv_dtype="fp8")
                    )
                    prefix = mx.zeros((batch_size, 1, max(firsts), 128), dtype=keys.dtype)
                    if batch_size == 1:
                        cache.append_index_blocks(prefix, 4)
                    else:
                        cache.store_index_blocks(prefix, 4, (0, 0), firsts)

                    starts = mx.minimum(block_starts, positions.shape[-1] - 1)
                    if full_positions.ndim == 3:
                        starts = mx.broadcast_to(starts[None], (3, *starts.shape))
                    block_positions = mx.take_along_axis(full_positions, starts, axis=-1)
                    pooled = fused_ops.index_pool_and_norm(norm, keys, block_starts, 2, 4)[:, None]
                    rotated, _ = rotary.apply_rotary(pooled, pooled, block_positions)
                    expected = mx.to_fp8(rotated)
                    actual = qsa_kernel.fuse_decode_index_blocks(
                        cache, keys, full_positions, left, firsts, counts, 2, 4, norm, rotary
                    )
                    for b, (start, count) in enumerate(zip(firsts, counts)):
                        self.assertTrue(
                            mx.array_equal(actual[b, :, start:count], expected[b, :, :count - start]).item()
                        )

    def test_ragged_pool_and_rollback_keep_indexer_selections_aligned(self):


        class IdentityRotary:
            def apply_rotary(self, query, keys, positions, *, unsqueeze_dim):
                return query, keys

        config = SimpleNamespace(
            hidden_size=20,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=4,
            indexer_budget=8,
            indexer_compress_ratio=4,
            rms_norm_eps=1e-6,
        )
        indexer = Qwen4ExpQSAIndexer(config, IdentityRotary())
        x = mx.random.normal((2, 23, 20)).astype(mx.bfloat16)
        dense = BatchQSANVFP4KVCache([3, 0], indexer_kv_dtype="fp8")
        first = indexer.select_from_projected(x[:, :20], dense, None)
        retained = dense.index_block_keys
        self.assertEqual(retained.shape[2], 4)
        self.assertEqual(first.query_ends[:, -1].tolist(), [20, 20])
        self.assertEqual(first.complete_counts[:, -1].tolist(), [4, 5])
        for row, pad in enumerate([3, 0]):
            standalone = QSANVFP4KVCache(indexer_kv_dtype="fp8")
            expected = indexer.select_from_projected(x[row:row + 1, pad:20], standalone, None)
            self.assertEqual(
                expected.selected_blocks[0, -1].tolist(), first.selected_blocks[row, -1].tolist()
            )

        indexer.select_from_projected(x[:, 20:], dense, None)
        self.assertEqual(dense.index_block_keys.shape[2], 5)
        self.assertTrue(mx.array_equal(retained, dense.index_block_keys[:, :, :4]).item())

        cache = QSANVFP4KVCache(indexer_kv_dtype="fp8")
        pristine = indexer.select_from_projected(x[:1, :20], cache, None)
        self.assertEqual(cache.index_block_keys.dtype, mx.uint8)
        indexer.select_from_projected(x[:1, 20:], cache, None)
        cache.trim_indexer_to(20)
        repeat = indexer.select_from_projected(x[:1, 20:], cache, None)
        full = indexer.select_from_projected(x[:1], QSANVFP4KVCache(indexer_kv_dtype="fp8"), None)
        self.assertTrue(mx.array_equal(pristine.selected_blocks, full.selected_blocks[:, :20]).item())
        self.assertTrue(mx.array_equal(repeat.selected_blocks, full.selected_blocks[:, 20:]).item())



class QSAPrefillPrecisionTests(unittest.TestCase):
    def test_unpruned_dispatch_handles_packed_pitched_cache_and_left_padding(self):
        keys, values = _kv_inputs(2, 70)
        queries = mx.random.normal((2, 16, 32, 256)).astype(mx.bfloat16)
        ends = mx.broadcast_to(mx.arange(20, 52)[None], (2, 32))
        left = mx.array([0, 25])
        scale = 256**-0.5
        cache = BatchQSANVFP4KVCache([0, 25])
        packed = cache.update_and_fetch(keys, values)
        plain = cache.dequantize(*packed, dtype=queries.dtype)
        positions = mx.arange(keys.shape[2])
        mask = ((positions < ends[..., None]) & (positions >= left[:, None, None]))[:, None]
        expected = mx.fast.scaled_dot_product_attention(
            queries, *plain, scale=scale, mask=mask
        )
        expected = mx.where((ends > left[:, None])[:, None, :, None], expected, 0)
        for layout in (tuple, list):
            stores = tuple(layout(side) for side in packed)
            actual = _unpruned_prefill(queries, *stores, ends, left, scale)
            self.assertTrue(mx.allclose(actual, expected, atol=0.002, rtol=0.015).item())
            with patch("mlx_vlm.models.qwen4_exp.qsa_kernel._metal_available", return_value=True):
                plan = select_qsa_execution_plan(
                    queries, *stores, mx.zeros((2, 32, 1), dtype=mx.int32), ends,
                    block_size=4, causal=True,
                )
            self.assertEqual(plan, QSAExecutionPlan.INDEXED_SPARSE_PREFILL)


class QSAKernelDispatchTests(unittest.TestCase):
    def test_prefill_query_lengths_share_metal_templates(self):
        calls = {}

        def metal_kernel(name, inputs, outputs, source, header=""):
            def launch(**kwargs):
                calls.setdefault(name, []).append((source, kwargs))
                return [
                    mx.zeros(shape, dtype=dtype)
                    for shape, dtype in zip(kwargs["output_shapes"], kwargs["output_dtypes"])
                ]
            return launch

        dtype = mx.bfloat16
        prefill_lengths = (256, 512, 966, 967, 2048, 4096)
        keys = mx.zeros((1, 1, 64, 256), dtype=dtype)
        packed = (
            mx.zeros((1, 1, 64, 32), dtype=mx.uint32),
            mx.zeros((1, 1, 64, 16), dtype=mx.uint8),
        )
        index_keys = mx.zeros((1, 1, 16, 128), dtype=dtype)
        with (
            patch.object(qsa_kernel, "_metal_available", return_value=True),
            patch.object(qsa_kernel, "_nax_available", return_value=True) as nax,
            patch.object(qsa_kernel, "_metal_kernel", side_effect=metal_kernel),
        ):
            for length in (2, 4, *prefill_lengths):
                index_queries = mx.zeros((1, 4, length, 128), dtype=dtype)
                self.assertEqual(score_index_blocks(index_queries, index_keys).shape, (1, length, 16))
            for length in prefill_lengths:
                queries = mx.zeros((1, 8, length, 256), dtype=dtype)
                ends = mx.full((1, length), 64, dtype=mx.int32)
                blocks = mx.zeros((1, length, 2), dtype=mx.int32)
                for supports_nax in (True, False):
                    nax.return_value = supports_nax
                    actual = qsa_sparse_attention(
                        queries, keys, keys, blocks, ends, scale=0.0625, block_size=4
                    )
                    self.assertEqual(actual.shape, queries.shape)
                nax.return_value = True
                actual = qsa_sparse_attention(
                    queries, packed, packed, blocks, ends, scale=0.0625, block_size=4
                )
                self.assertEqual(actual.shape, queries.shape)

        for name, lengths in (
            ("index_scores", (2, 4)),
            ("index_scores_nax", prefill_lengths),
            ("prefill_pair_blocks", tuple(length for length in prefill_lengths for _ in range(2))),
            ("prefill_mma", prefill_lengths),
            ("prefill_nax", prefill_lengths),
            ("prefill_nax_compact", prefill_lengths),
        ):
            with self.subTest(kernel=name):
                variants = calls[name]
                self.assertEqual(len(variants), len(lengths))
                template = variants[0][1]["template"]
                self.assertNotIn("Q_LEN", dict(template))
                for (source, call), length in zip(variants, lengths):
                    self.assertEqual(call["template"], template)
                    if name == "prefill_pair_blocks":
                        self.assertIn("query_ends_shape[1]", source)
                        self.assertEqual(call["inputs"][1].shape[1], length)
                        self.assertEqual(call["grid"][1], (length + 1) // 2)
                    else:
                        self.assertIn("queries_shape[2]", source)
                        self.assertEqual(call["inputs"][0].shape[2], length)
                        if name == "prefill_nax_compact":
                            self.assertEqual(call["inputs"][1].dtype, dtype)
                            self.assertEqual(call["threadgroup"], (256, 1, 1))
                            self.assertEqual(call["grid"][1], (length + 1) // 2)

    def test_nvfp4_prefill_capacity_bounds_all_batch_rows(self):
        keys = SimpleNamespace(shape=(3, 2, 22528, 32))
        queries = SimpleNamespace(shape=(3, 16, 2048, 256), itemsize=2)
        capacity, overflow = qsa_kernel._nvfp4_prefill_capacity(keys, queries, 512, 4)
        self.assertEqual(capacity, (64 << 20) // (3 * 2 * 4 * 256 * 2 * 2))
        self.assertTrue(overflow)
        keys.shape = (1, 2, 22528, 32)
        self.assertEqual(qsa_kernel._nvfp4_prefill_capacity(keys, queries, 512, 4), (5632, False))


@unittest.skipUnless(mx.metal.is_available(), "Metal device required")
class QSAMetalAttentionTests(unittest.TestCase):
    def _inputs(self, q_length, kv_length, packed, left_pads):
        batch = len(left_pads)
        queries = mx.random.normal((batch, q_length, 16, 256))
        queries = queries.astype(mx.bfloat16).transpose(0, 2, 1, 3)
        # Retain pitch in both batch and head dimensions. The kernel must
        # address live KV by Metal strides, independently of its allocation.
        keys, values = (x[:, :, 3:3 + kv_length] for x in _kv_inputs(batch, kv_length + 65))
        dequantized = keys, values
        if packed:
            cache = BatchQSANVFP4KVCache(left_pads)
            keys, values = cache.update_and_fetch(keys, values)
            dequantized = cache.dequantize(keys, values, dtype=queries.dtype)

        left = mx.array(left_pads, dtype=mx.int32)
        ends = mx.broadcast_to(
            mx.arange(kv_length - q_length + 1, kv_length + 1)[None], (batch, q_length)
        )
        complete = mx.maximum(ends - left[:, None], 0) // 4
        scores = mx.random.uniform(shape=(batch, q_length, kv_length // 4))
        blocks = select_index_blocks(scores, complete, 512)
        return queries, keys, values, blocks, ends, left, dequantized

    def _reference(self, queries, dequantized, blocks, ends, left, unpruned):
        keys, values = dequantized
        key_len = keys.shape[2]
        if unpruned:
            # Compare the identical BF16 native SDPA shape. Splitting the Q
            # axis or using FP32 selects a different numerical reduction.
            positions = mx.arange(key_len)
            mask = ((positions < ends[..., None]) & (positions >= left[:, None, None]))
            return mx.fast.scaled_dot_product_attention(
                queries, keys, values, scale=256**-0.5, mask=mask[:, None]
            )

        mask_builder = SimpleNamespace(compress_ratio=4, block_topk=blocks.shape[-1])
        keys, values = keys.astype(mx.float32), values.astype(mx.float32)
        outputs = []
        for start in range(0, queries.shape[2], 128):
            stop = start + 128
            query_ends = ends[:, start:stop]
            selection = SimpleNamespace(
                selected_blocks=blocks[:, start:stop],
                query_ends=query_ends,
                left_padding=left,
                complete_counts=mx.maximum(query_ends - left[:, None], 0) // 4,
                key_len=key_len,
            )
            mask = Qwen4ExpQSAIndexer.build_mask(mask_builder, selection)
            expected = mx.fast.scaled_dot_product_attention(
                queries[:, :, start:stop].astype(mx.float32),
                keys,
                values,
                scale=256**-0.5,
                mask=mask,
            ).astype(queries.dtype)
            mx.eval(expected)
            outputs.append(expected)
        return mx.concatenate(outputs, axis=2)

    def _assert_bfloat16_parity(self, actual, expected):
        def ordered_bits(x):
            bits = x.view(mx.uint16).astype(mx.int32)
            return mx.where(bits >= 0x8000, 0xFFFF - bits, bits + 0x8000)

        distance = mx.abs(ordered_bits(actual) - ordered_bits(expected))
        actual_f32, expected_f32 = actual.astype(mx.float32), expected.astype(mx.float32)
        delta = mx.abs(actual_f32 - expected_f32)
        near_zero = mx.maximum(mx.abs(actual_f32), mx.abs(expected_f32)) < 0.125
        allowed = (distance <= 2) | (near_zero & (delta <= 0.002))
        if not mx.all(mx.isfinite(actual_f32) & mx.isfinite(expected_f32) & allowed).item():
            self.fail(
                f"max abs error {mx.max(delta).item()}, "
                f"max abs error outside tolerance {mx.max(mx.where(allowed, 0, delta)).item()}"
            )

    def test_prefill_plan_preserves_shared_and_pair_membership(self):
        def pairs(ids, ends):
            return _prefill_pairs(
                mx.array([ids], dtype=mx.int32),
                mx.array([ends], dtype=mx.int32),
                mx.array([0]),
                4,
            )

        # The first query is unpruned, and its tail is selected by the
        # second query. The last query has no partner.
        union, counts = pairs([[0, 1], [0, 2], [1, 2]], [11, 12, 14])
        self.assertEqual(counts.tolist(), [3, 3])
        self.assertEqual(union[:, :3].tolist(), [[3, 17, 35], [17, 33, 49]])

        # Identical selections can still have independently visible tails.
        union, counts = pairs([[0, 2]] * 4, [16, 17, 18, 19])
        self.assertEqual(counts.tolist(), [3, 3])
        self.assertEqual(union[:, :3].tolist(), [[3, 35, 66], [3, 35, 67]])

        union, counts = pairs([[0, 2], [1, 3]], [32, 32])
        self.assertEqual(counts.tolist(), [4])
        self.assertEqual(union[:, :4].tolist(), [[1, 18, 33, 50]])

        # Both rows are below the pruning threshold. The planner ignores
        # index sentinels and enumerates the contiguous complete/tail blocks.
        union, counts = pairs([[-1, -1], [-1, -1]], [3, 5])
        self.assertEqual(counts.tolist(), [2])
        self.assertEqual(union[:, :2].tolist(), [[3, 18]])

    def test_gqa_matches_dense_attention(self):
        for packed in (False, True):
            for q_length, kv_length, pads in (
                (1, 2051, [0]),
                (1, 2052, [0]),
                (1, 4211, [0]),
                (2, 47, [0]),
                (2, 2052, [0]),
                (4, 2053, [0, 2]),
                (4, 4211, [0, 7]),
                (64, 2051, [0]),
                (64, 2052, [0]),
                (64, 4177, [0]),
                (65, 4211, [0, 7]),
                (2048, 2048, [0]),
                (2048, 4351, [0]),
            ):
                with self.subTest(
                    packed=packed, q_length=q_length, kv_length=kv_length, pads=pads
                ):
                    q, k, v, blocks, ends, left, plain = self._inputs(
                        q_length, kv_length, packed, pads
                    )
                    if packed and q_length == 4:
                        k, v = list(k), list(v)
                    actual = qsa_sparse_attention(
                        q, k, v, blocks, ends, scale=256**-0.5, block_size=4, left_padding=left
                    )
                    unpruned = q_length > 4 and kv_length < 2052
                    expected = self._reference(q, plain, blocks, ends, left, unpruned)
                    if unpruned:
                        self.assertTrue(mx.array_equal(actual, expected).item())
                    else:
                        self._assert_bfloat16_parity(actual, expected)

    def test_prefill_compacts_only_referenced_blocks_and_preserves_tail_counts(self):
        # The unique set crosses bitmap words and includes a final partial
        # physical block. Left padding changes the actual stored token rows.
        keys, values = _kv_inputs(1, 274)
        packs = [mx.quantize(x, group_size=16, bits=4, mode="nvfp4") for x in (keys, values)]
        blocks = mx.array([[[0, 33], [3, 65], [0, 65], [-1, -1], [33, 65]]], dtype=mx.int32)
        ends = mx.array([[142, 269, 274, 2, 273]], dtype=mx.int32)
        left = mx.array([3], dtype=mx.int32)
        planner = _prefill_pairs(blocks, ends, left, 4)
        ckeys, cvalues, tags, prefix = qsa_kernel._prefill_nvfp4_scratch(
            packs[0][0], packs[1][0], packs[0][1], packs[1][1], blocks, ends, left,
            *planner, mx.bfloat16, 4, capacity=8, can_overflow=True,
        )
        unique = [0, 3, 33, 34, 65, 66, 67]
        self.assertEqual(prefix.tolist(), [[2, 4, 7]])
        for compact, packed in zip((ckeys, cvalues), packs):
            dense = mx.dequantize(*packed, group_size=16, bits=4, mode="nvfp4", dtype=mx.bfloat16)
            for i, block in enumerate(unique):
                start = 3 + 4 * block
                n = min(4, dense.shape[2] - start)
                self.assertTrue(mx.array_equal(compact[:, :, i * 4:i * 4 + n], dense[:, :, start:start + n]).item())
        counts = planner[1].tolist()
        self.assertEqual([tags[i, :n].tolist() for i, n in enumerate(counts)], [
            [4, 96, 132, 195, 288, 336],
            [4, 260, 387],
            [132, 260, 386],
        ])

    def test_wide_prefill_plan_preserves_sparse_pair_masks_and_chooses_width(self):
        def pair(block, first, second):
            return (block << 6) | (second << 3) | first

        # The first group shares two blocks across all four pairs. The
        # second has no cross-half overlap. The last group has one row.
        pairs = [
            [pair(1, 4, 4), pair(277, 1, 2), pair(281, 4, 0)],
            [pair(1, 4, 4), pair(277, 2, 3)],
            [pair(1, 4, 4), pair(277, 0, 4)],
            [pair(1, 4, 4), pair(277, 4, 1), pair(282, 0, 3)],
            [pair(10, 4, 4), pair(11, 2, 0)],
            [pair(10, 4, 4), pair(11, 0, 3)],
            [pair(20, 4, 4), pair(25, 2, 0)],
            [pair(20, 4, 4), pair(25, 0, 1)],
            [pair(290, 3, 0)],
        ]
        remapped = mx.array([tags + [0] * (3 - len(tags)) for tags in pairs], dtype=mx.int32)
        counts = mx.array([len(tags) for tags in pairs], dtype=mx.int32)
        prefix = mx.array([[32, 64, 96, 128, 160, 192, 224, 256, 288, 291]], dtype=mx.int32)
        tags, cuts = qsa_kernel._prefill_wide_groups(remapped, counts, prefix, 17, 320)
        self.assertEqual(tags.dtype, mx.uint64)
        self.assertEqual(tags.shape, (3, 12))
        self.assertEqual(cuts.shape, (3, 16))
        self.assertEqual(cuts[:2, -1].tolist(), [0, 1])

        for group, actual_cuts in enumerate(cuts.tolist()):
            visible = {}
            for slot, row in enumerate(pairs[group * 4:group * 4 + 4]):
                for tag in row:
                    block, limits = tag >> 6, tag & 63
                    visible[block] = visible.get(block, 0) | (limits << (6 * slot))
            buckets = [[] for _ in range(15)]
            for block, limits in sorted(visible.items()):
                mask = sum(1 << p for p in range(4) if (limits >> (6 * p)) & 63)
                buckets[mask - 1].append((block << 24) | limits)
            start = 0
            for bucket, stop in zip(buckets, actual_cuts[:15]):
                self.assertEqual(stop - start, len(bucket))
                self.assertEqual(tags[group, start:stop].tolist(), bucket)
                start = stop

    def test_wide_nvfp4_prefill_matches_dense_on_shared_and_disjoint_groups(self):
        if not qsa_kernel._nax_available():
            self.skipTest("Requires NAX")
        length, kv_length, topk = 17, 883, 32
        left = mx.array([5], dtype=mx.int32)
        ends = mx.array([[5, *range(865, 880), kv_length]], dtype=mx.int32)
        q = mx.random.normal((1, length, 16, 256), key=mx.random.key(21))
        q = q.astype(mx.bfloat16).transpose(0, 2, 1, 3)
        k, v = (
            mx.quantize(
                mx.random.normal((1, 2, kv_length, 256), key=mx.random.key(seed)).astype(mx.bfloat16),
                group_size=16, bits=4, mode="nvfp4",
            )
            for seed in (28, 42)
        )
        dense = tuple(
            mx.dequantize(*x, group_size=16, bits=4, mode="nvfp4", dtype=q.dtype)
            for x in (k, v)
        )
        for disjoint in (False, True):
            with (
                self.subTest(disjoint=disjoint),
                patch.object(qsa_kernel, "_metal_kernel", wraps=qsa_kernel._metal_kernel) as kernels,
            ):
                offsets = mx.arange(length, dtype=mx.int32) // 2 % 4
                offsets = offsets * (40 if disjoint else 0)
                blocks = (offsets[:, None] + mx.arange(topk, dtype=mx.int32))[None]
                actual = qsa_sparse_attention(
                    q, k, v, blocks, ends, scale=256**-0.5, block_size=4,
                    left_padding=left,
                )
                self.assertIn("prefill_nax_wide", [call.args[0] for call in kernels.call_args_list])
                expected = self._reference(
                    q[:, :, 1:], dense, blocks[:, 1:], ends[:, 1:], left, unpruned=False
                )
                self.assertTrue(mx.all(actual[:, :, 0] == 0).item())
                self._assert_bfloat16_parity(actual[:, :, 1:], expected)

    def test_wide_nvfp4_prefill_masks_poison_in_a_causal_tail(self):
        if not qsa_kernel._nax_available():
            self.skipTest("Requires NAX")
        length, kv_length, topk = 17, 272, 32
        left = mx.array([5], dtype=mx.int32)
        # Relative to left padding, position 253 starts an open block.
        # Rows 0 and 1 attend to part of it. Later rows omit the block.
        ends = mx.array([[254, 255, *range(257, 272)]], dtype=mx.int32)
        blocks = mx.broadcast_to(mx.arange(topk, dtype=mx.int32), (1, length, topk))
        queries = mx.ones((1, 8, length, 256), dtype=mx.bfloat16)
        plain = mx.ones((1, 1, kv_length, 256), dtype=mx.bfloat16)
        keys = mx.quantize(plain, group_size=16, bits=4, mode="nvfp4")
        codes, scales = keys
        poison = (mx.arange(kv_length)[None, None, :, None] == 253) & (mx.arange(16) == 11)
        values = codes, mx.where(poison, mx.array(0x7f, dtype=mx.uint8), scales)
        kwargs = dict(scale=256**-0.5, block_size=4, left_padding=left)
        actual = qsa_sparse_attention(queries, keys, values, blocks, ends, **kwargs)
        clean = qsa_sparse_attention(queries, keys, keys, blocks, ends, **kwargs)
        poisoned_feature = (mx.arange(256) // 16) == 11
        poisoned_row = mx.arange(length) < 2
        expected_nan = mx.broadcast_to(poisoned_row[:, None] & poisoned_feature, actual.shape)
        self.assertTrue(mx.array_equal(mx.isnan(actual), expected_nan).item())
        self.assertTrue(mx.array_equal(mx.where(expected_nan, clean, actual), clean).item())

    def test_grouped_nvfp4_prefill_masks_empty_exclusive_and_ragged_rows(self):
        if not qsa_kernel._nax_available():
            self.skipTest("Requires NAX")
        length, kv_length = 9, 80
        left = mx.array([3], dtype=mx.int32)
        ends = mx.array([[2, 7, 54, 55, 64, 65, 66, 67, 70]], dtype=mx.int32)
        blocks = mx.array([[
            [-1, -1, -1, -1], [-1, -1, -1, -1], [4, 5, 6, 7], [4, 5, 7, 8],
            [0, 4, 5, 6], [0, 5, 7, 8], [1, 2, 4, 9], [1, 2, 4, 10], [5, 6, 8, 10],
        ]], dtype=mx.int32)
        k, v = (
            mx.quantize(
                mx.random.normal((1, 2, kv_length, 256), key=mx.random.key(seed)).astype(mx.bfloat16),
                group_size=16, bits=4, mode="nvfp4",
            )
            for seed in (19, 23)
        )

        # Interleave an unused lane so both planes are feature-strided.
        def pitch(side):
            return tuple(
                mx.stack((x, mx.zeros_like(x)), axis=-1)
                .reshape(*x.shape[:-1], x.shape[-1] * 2)[..., ::2]
                for x in side
            )

        pitched_k, pitched_v = pitch(k), pitch(v)
        for dtype in (mx.bfloat16, mx.float16):
            q = mx.random.normal((1, length, 16, 512), key=mx.random.key(17))
            q = q.astype(dtype)[..., ::2].transpose(0, 2, 1, 3)
            dense = tuple(mx.dequantize(*x, group_size=16, bits=4, mode="nvfp4", dtype=dtype)
                          for x in (k, v))
            expected = self._reference(q[:, :, 1:], dense, blocks[:, 1:], ends[:, 1:], left, unpruned=False)
            # Lower the threshold so the same regression runs through the
            # compact, device-selected overflow, and direct packed routes.
            for budget in (64 << 20, 8192, 0):
                with (
                    self.subTest(dtype=dtype, scratch_bytes=budget),
                    patch.object(qsa_kernel, "_NVFP4_PREFILL_MIN_QUERIES", 5),
                    patch.object(qsa_kernel, "_NVFP4_PREFILL_SCRATCH_BYTES", budget),
                ):
                    actual = qsa_sparse_attention(
                        q, pitched_k, pitched_v, blocks, ends, scale=256**-0.5, block_size=4, left_padding=left
                    )
                    self.assertTrue(mx.all(actual[:, :, 0] == 0).item())
                    if dtype == mx.bfloat16:
                        self._assert_bfloat16_parity(actual[:, :, 1:], expected)
                    else:
                        self.assertTrue(mx.allclose(actual[:, :, 1:], expected, atol=0.002, rtol=0.003).item())

    def test_gqa_prefill_with_shared_and_shifted_blocks(self):
        for packed in (False, True):
            q, k, v, _, ends, left, plain = self._inputs(65, 4211, packed, [0, 7])
            for shifted in (False, True):
                offset = mx.arange(65, dtype=mx.int32) % 3 if shifted else mx.zeros(65, dtype=mx.int32)
                blocks = mx.broadcast_to(
                    mx.arange(512, dtype=mx.int32)[None] + offset[:, None], (2, 65, 512)
                )
                with self.subTest(packed=packed, shifted=shifted):
                    actual = qsa_sparse_attention(
                        q, k, v, blocks, ends, scale=256**-0.5, block_size=4, left_padding=left
                    )
                    expected = self._reference(q, plain, blocks, ends, left, unpruned=False)
                    self._assert_bfloat16_parity(actual, expected)

    def test_verification_rows_match_singleton_across_first_pruning(self):

        for packed in (False, True):
            q, k, v, blocks, ends, left, _ = self._inputs(4, 2053, packed, [0])
            kwargs = dict(scale=256**-0.5, block_size=4, left_padding=left)
            actual = qsa_sparse_attention(q, k, v, blocks, ends, **kwargs)
            for i, end in enumerate(ends.tolist()[0]):
                single = qsa_sparse_attention(
                    q[:, :, i:i + 1], slice_kv_sequence(k, end), slice_kv_sequence(v, end),
                    blocks[:, i:i + 1], ends[:, i:i + 1], **kwargs,
                )
                self.assertTrue(mx.array_equal(actual[:, :, i:i + 1], single).item())

    def test_dynamic_decode_splits_for_short_and_medium_rows(self):
        self.assertEqual(_decode_splits(3, 1, 16)[0], 1)
        self.assertLess(_decode_splits(32, 1, 16)[0], 32)
        self.assertLess(_decode_splits(32, 8, 16)[0], _decode_splits(32, 1, 16)[0])
        self.assertEqual(_decode_splits(513, 1, 16)[0], 32)
        for kv_length in (13, 127):
            for packed in (False, True):
                q, k, v, blocks, ends, left, plain = self._inputs(4, kv_length, packed, [0, 5])
                kwargs = dict(scale=256**-0.5, block_size=4, left_padding=left)
                actual = qsa_sparse_attention(q, k, v, blocks, ends, **kwargs)
                reference = self._reference(q, plain, blocks, ends, left, unpruned=False)
                self._assert_bfloat16_parity(actual, reference)
                for i in range(4):
                    stop = int(mx.max(ends[:, i]).item())
                    single = qsa_sparse_attention(
                        q[:, :, i:i + 1], slice_kv_sequence(k, stop), slice_kv_sequence(v, stop),
                        blocks[:, i:i + 1], ends[:, i:i + 1], **kwargs,
                    )
                    self.assertTrue(mx.array_equal(actual[:, :, i:i + 1], single).item())

    def test_nax_masks_nonfinite_value_columns_before_pv(self):
        if not qsa_kernel._nax_available():
            self.skipTest("Requires NAX")
        ends = mx.array([[7, 8, 9, 10, 11]])
        ids = mx.array([[[0, 1]] * 5])
        q = mx.ones((1, 8, 5, 256), dtype=mx.bfloat16)
        plain = mx.ones((1, 1, 16, 256), dtype=mx.bfloat16)
        positions = mx.arange(16)[None, None, :, None]
        stale = (positions == 7) | (positions == 11)
        for packed in (False, True):
            if packed:
                codes, scales = mx.quantize(plain, group_size=16, bits=4, mode="nvfp4")
                k = clean = (codes, scales)
                poisoned = (codes, mx.where(stale, mx.array(0x7f, dtype=mx.uint8), scales))
            else:
                k = clean = plain
                poisoned = mx.where(stale, mx.nan, plain)
            kwargs = dict(scale=256**-0.5, block_size=4)
            actual = qsa_sparse_attention(q, k, poisoned, ids, ends, **kwargs)
            expected = qsa_sparse_attention(q, k, clean, ids, ends, **kwargs)
            self.assertTrue(mx.array_equal(actual[:, :, :1], expected[:, :, :1]).item())
            self.assertTrue(mx.any(mx.isnan(actual[:, :, 1:2])).item())

    def test_nax_masks_poisoned_features_in_second_tile(self):
        if not qsa_kernel._nax_available():
            self.skipTest("Requires NAX")
        ends = mx.array([[33, 34, 35, 36, 37]], dtype=mx.int32)
        offsets = mx.array([0, 0, 0, 1, 1], dtype=mx.int32)
        ids = (offsets[:, None] + mx.arange(8, dtype=mx.int32))[None]
        q = mx.ones((1, 8, 5, 256), dtype=mx.bfloat16)
        plain = mx.ones((1, 1, 64, 256), dtype=mx.bfloat16)
        keys = mx.quantize(plain, group_size=16, bits=4, mode="nvfp4")
        codes, scales = keys
        positions = mx.arange(64)[None, None, :, None]
        features = mx.arange(16)[None, None, None, :]
        affected = ((positions == 33) & (features == 5)) | (positions == 37)
        values = codes, mx.where(affected, mx.array(0x7f, dtype=mx.uint8), scales)
        kwargs = dict(scale=256**-0.5, block_size=4)
        actual = qsa_sparse_attention(q, keys, values, ids, ends, **kwargs)
        expected = qsa_sparse_attention(q, keys, keys, ids, ends, **kwargs)
        feature_group = (mx.arange(256) >= 80) & (mx.arange(256) < 96)
        unmasked = (mx.arange(5)[:, None] > 0) & feature_group[None, :]
        visible_poison = mx.broadcast_to(unmasked, actual.shape)
        self.assertTrue(mx.array_equal(mx.isnan(actual), visible_poison).item())
        self.assertTrue(mx.array_equal(mx.where(unmasked, expected, actual), expected).item())

    def test_fp8_index_scores_match_unpacked_float_reference(self):
        pooled = mx.random.normal((2, 1, 1095, 256)).astype(mx.bfloat16)
        fp8 = mx.to_fp8(pooled)
        for length in (2, 4, 7, 64):
            queries = mx.random.normal((2, 4, length, 128)).astype(mx.bfloat16)
            for keys in (pooled, fp8):
                for features in (slice(128), slice(None, None, 2)):
                    view = keys[:, :, :1039, features]
                    with self.subTest(length=length, precision=view.dtype, features=features):
                        self._assert_index_score_reference(queries, view)

    def _assert_index_score_reference(self, queries, keys):
        plain = mx.from_fp8(keys, dtype=mx.float32) if keys.dtype == mx.uint8 else keys.astype(mx.float32)
        products = queries.astype(mx.float32) @ plain.transpose(0, 1, 3, 2)
        ref = mx.sum(mx.maximum(products, 0), axis=1) / 128**0.5
        self.assertTrue(
            mx.allclose(score_index_blocks(queries, keys), ref, atol=2e-6, rtol=5e-6).item()
        )


_DIRECT_SCALE = 256**-0.5
_DIRECT_NVFP4 = dict(group_size=16, bits=4, mode="nvfp4")


class QSADirectDispatchTests(unittest.TestCase):
    def test_direct_plan_and_attention_keep_the_same_templates_across_query_lengths(self):
        calls = []

        def capture(name, inputs, outputs, source, header=""):
            def launch(**kwargs):
                calls.append((name, source, kwargs))
                return [
                    mx.zeros(shape, dtype=dtype)
                    for shape, dtype in zip(kwargs["output_shapes"], kwargs["output_dtypes"])
                ]
            return launch

        batch, key_length, topk = 2, 69632, 512
        codes = mx.zeros((batch, 2, key_length, 32), dtype=mx.uint32)
        scales = mx.zeros((batch, 2, key_length, 16), dtype=mx.uint8)
        templates = {}
        with (
            patch.object(qsa_kernel, "_metal_available", return_value=True),
            patch.object(qsa_kernel, "_nax_available", return_value=True),
            patch.object(qsa_kernel, "_metal_kernel", side_effect=capture),
        ):
            for length in (16, 17, 256, 512, 966, 967, 2048, 4096):
                with self.subTest(length=length):
                    calls.clear()
                    q = mx.zeros((batch, 16, length, 256), dtype=mx.bfloat16)
                    blocks = mx.zeros((batch, length, topk), dtype=mx.int32)
                    ends = mx.full((batch, length), key_length, dtype=mx.int32)
                    actual = qsa_kernel.qsa_sparse_attention(
                        q, (codes, scales), (codes, scales), blocks, ends,
                        scale=_DIRECT_SCALE, block_size=4,
                    )
                    self.assertEqual(actual.shape, q.shape)
                    expected_names = [
                        "nvfp4_mark_blocks",
                        "nvfp4_reduce_marks",
                        "nvfp4_wide_plan",
                        "nvfp4_unpack_unique_padded",
                        "prefill_nax_wide",
                        "prefill_pair_blocks",
                        "prefill_nax_wide_overflow",
                    ]
                    self.assertEqual([c[0] for c in calls], expected_names)
                    for name, source, launch in calls:
                        template = launch.get("template", ())
                        self.assertEqual(template, templates.setdefault(name, template))
                        self.assertNotIn("Q_LEN", dict(template))
                        if name in ("nvfp4_mark_blocks", "nvfp4_wide_plan", "prefill_pair_blocks"):
                            self.assertIn("query_ends_shape[1]", source)
                        elif name in ("prefill_nax_wide", "prefill_nax_wide_overflow"):
                            self.assertIn("queries_shape[2]", source)
                    by_name = {name: launch for name, _, launch in calls}
                    unpack = by_name["nvfp4_unpack_unique_padded"]
                    for array, original in zip(unpack["inputs"][:4], (codes, codes, scales, scales)):
                        self.assertIs(array, original)
                    attention = by_name["prefill_nax_wide"]
                    self.assertEqual(attention["threadgroup"], (256, 1, 1))
                    self.assertEqual(attention["grid"], (256, batch * ((length + 7) // 8), 2))
                    overflow = by_name["prefill_nax_wide_overflow"]
                    for array, original in zip(overflow["inputs"][1:5], (codes, codes, scales, scales)):
                        self.assertIs(array, original)
                    self.assertEqual(overflow["threadgroup"], (256, 1, 1))
                    self.assertEqual(overflow["grid"][1], batch * 2 * ((length + 1) // 2))

    def test_direct_padded_dispatch_at_22528(self):
        calls = []

        def capture(name, inputs, outputs, source, header=""):
            def launch(**kwargs):
                calls.append((name, source, kwargs))
                return [
                    mx.zeros(shape, dtype=dtype)
                    for shape, dtype in zip(kwargs["output_shapes"], kwargs["output_dtypes"])
                ]
            return launch

        batch, key_length, topk = 2, 22528, 512
        codes = mx.zeros((batch, 2, key_length, 32), dtype=mx.uint32)
        scales = mx.zeros((batch, 2, key_length, 16), dtype=mx.uint8)
        with (
            patch.object(qsa_kernel, "_metal_available", return_value=True),
            patch.object(qsa_kernel, "_nax_available", return_value=True),
            patch.object(qsa_kernel, "_metal_kernel", side_effect=capture),
        ):
            for length in (16, 2048, 4096):
                with self.subTest(length=length):
                    calls.clear()
                    q = mx.zeros((batch, 16, length, 256), dtype=mx.bfloat16)
                    blocks = mx.zeros((batch, length, topk), dtype=mx.int32)
                    ends = mx.full((batch, length), key_length, dtype=mx.int32)
                    actual = qsa_kernel.qsa_sparse_attention(
                        q, (codes, scales), (codes, scales), blocks, ends,
                        scale=_DIRECT_SCALE, block_size=4,
                    )
                    self.assertEqual(actual.shape, q.shape)
                    self.assertEqual(
                        [c[0] for c in calls],
                        ["nvfp4_wide_plan", "nvfp4_unpack_padded", "prefill_nax_wide"],
                    )
                    by_name = {name: launch for name, _, launch in calls}
                    unpack = by_name["nvfp4_unpack_padded"]
                    self.assertFalse(dict(unpack["template"])["COMPACT"])
                    for array, original in zip(unpack["inputs"][:4], (codes, codes, scales, scales)):
                        self.assertIs(array, original)
                    attention = by_name["prefill_nax_wide"]
                    attention_template = dict(attention["template"])
                    self.assertFalse(attention_template["COMPACT"])
                    self.assertFalse(attention_template["CHECK_OVERFLOW"])
                    self.assertEqual(attention["threadgroup"], (256, 1, 1))
                    self.assertEqual(attention["grid"], (256, batch * ((length + 7) // 8), 2))


@unittest.skipUnless(mx.metal.is_available(), "Metal device required")
class QSADirectMetalTests(unittest.TestCase):
    def setUp(self):
        if not qsa_kernel._nax_available():
            self.skipTest("Requires NAX")

    def test_wide_prefill_gate_preserves_separate_sigmoid_rounding(self):
        batch, heads, length, dim = 2, 16, 33, 256
        query = mx.random.normal((batch, heads, length, dim)).astype(mx.bfloat16)
        k, v = _kv_inputs(batch, 148)
        keys = mx.quantize(k, **_DIRECT_NVFP4)
        values = mx.quantize(v, **_DIRECT_NVFP4)
        ends = mx.broadcast_to(mx.arange(100, 100 + length, dtype=mx.int32), (batch, length))
        blocks = mx.broadcast_to(mx.arange(32, dtype=mx.int32), (batch, length, 32))
        gate = mx.random.normal((batch, length, heads * dim * 2)).astype(query.dtype)[..., ::2]
        head_gate = gate.reshape(batch, length, heads, dim).transpose(0, 2, 1, 3)
        kwargs = dict(scale=_DIRECT_SCALE, block_size=4)
        before_gate = qsa_sparse_attention(query, keys, values, blocks, ends, **kwargs)
        expected = before_gate * mx.sigmoid(head_gate)
        for gates in (gate, head_gate):
            with patch.object(qsa_kernel, "_metal_kernel", wraps=qsa_kernel._metal_kernel) as kernels:
                actual = qsa_sparse_attention(query, keys, values, blocks, ends, gate=gates, **kwargs)
            self.assertIn("prefill_nax_wide_gated", [call.args[0] for call in kernels.call_args_list])
            self.assertTrue(mx.array_equal(actual, expected).item())

    def test_direct_planner_preserves_masks_and_clips_physical_tail(self):
        length, key_length, topk = 17, 752, 32
        ids, ends = [], []
        for b, left in enumerate((0, 5)):
            ids.append([])
            ends.append([])
            for q in range(length):
                if q < 8:
                    start = b * 4
                else:
                    start = 8 + 40 * (((q - 8) // 4) % 2)
                row = [-1] + list(range(start, start + topk - 3)) + [186, 187]
                ids[b].append(row)
                ends[b].append((left, 80, 673, 702, 711, 712, 751, 756)[q % 8])

        tags, cuts = qsa_kernel._prefill_direct_groups(
            mx.array(ids), mx.array(ends), mx.array([0, 5]), key_length
        )
        for index, actual_cuts in enumerate(cuts.tolist()):
            batch, chunk = divmod(index, 3)
            left = (0, 5)[batch]
            membership = {}
            for slot, q in enumerate(range(chunk * 8, min(length, chunk * 8 + 8))):
                end = ends[batch][q]
                complete, tail = divmod(max(0, end - left), 4)
                blocks = list(range(complete)) if complete <= topk else ids[batch][q]
                if tail:
                    blocks = [*blocks, complete]
                for block in blocks:
                    if block < 0 or block > complete or (block == complete and not tail):
                        continue
                    count = min(4, min(end, key_length) - (left + block * 4))
                    if count > 0:
                        membership[block] = membership.get(block, 0) | (count << (3 * slot))
            buckets = [[] for _ in range(16)]
            for block, mask in sorted(membership.items()):
                bucket = sum(1 << pair for pair in range(4) if mask & (63 << (6 * pair)))
                buckets[bucket].append((block << 24) | mask)
            begin = 0
            self.assertEqual(len(actual_cuts), 15)
            for expected, end in zip(buckets[1:], actual_cuts):
                self.assertEqual(tags[index, begin:end].tolist(), expected)
                begin = end

    def test_packed_prefill_matches_fp32_reference_with_strides_and_ragged_windows(self):
        cases = [
            (1, 1, 4, mx.bfloat16),
            (17, 2, 4, mx.float16),
            (17, 2, 64, mx.bfloat16),
            (2048, 1, 4, mx.bfloat16),
            (4096, 1, 4, mx.bfloat16),
        ]
        for length, batch, block, dtype in cases:
            with self.subTest(length=length, batch=batch, block=block, dtype=dtype):
                key_length = 4352 if length >= 2048 else 704
                topk = 512 if length >= 2048 else (32 if block == 4 else 4)
                left = mx.array([0, 7][:batch], dtype=mx.int32)
                positions = mx.arange(key_length - length + 1, key_length + 1)
                ends = mx.broadcast_to(positions[None], (batch, length))
                if batch == 2:
                    ends = mx.where((mx.arange(batch)[:, None] == 1) & (mx.arange(length) == 0),
                                    left[:, None], ends - mx.arange(batch)[:, None])
                complete = mx.maximum(0, ends - left[:, None]) // block
                ids = mx.maximum(0, complete[..., None] - topk) + mx.arange(topk)
                # Retain a sink and a hole in a sliding sparse selection.
                ids = mx.where(mx.arange(topk) == 0, -1, ids)
                ids = mx.where(mx.arange(topk) == 1, 0, ids)
                queries = mx.random.normal((batch, length, 16, 256), key=mx.random.key(38))
                queries = queries.astype(dtype).transpose(0, 2, 1, 3)
                packed = [
                    mx.quantize(
                        mx.random.normal((batch, 2, key_length, 256), key=mx.random.key(seed)).astype(dtype),
                        **_DIRECT_NVFP4,
                    )
                    for seed in (40, 42)
                ]
                plain = [mx.dequantize(*side, **_DIRECT_NVFP4, dtype=dtype).astype(mx.float32) for side in packed]
                if batch == 2:
                    packed = [tuple(
                        mx.stack((x, mx.zeros_like(x)), axis=-1)
                        .reshape(*x.shape[:-1], x.shape[-1] * 2)[..., ::2]
                        for x in side
                    ) for side in packed]
                actual = qsa_kernel.qsa_sparse_attention(
                    queries, *packed, ids, ends, scale=_DIRECT_SCALE, block_size=block, left_padding=left
                )
                mx.eval(actual, *plain)
                builder = SimpleNamespace(compress_ratio=block, block_topk=topk)
                for start in range(0, length, 128):
                    rows = slice(start, start + 128)
                    mask = Qwen4ExpQSAIndexer.build_mask(builder, SimpleNamespace(
                        selected_blocks=ids[:, rows], query_ends=ends[:, rows],
                        complete_counts=complete[:, rows], left_padding=left, key_len=key_length,
                    ))
                    expected = mx.fast.scaled_dot_product_attention(
                        queries[:, :, rows].astype(mx.float32), *plain, scale=_DIRECT_SCALE, mask=mask,
                    )
                    expected = mx.where(ends[:, None, rows, None] > left[:, None, None, None], expected, 0)
                    self.assertTrue(mx.allclose(
                        actual[:, :, rows].astype(mx.float32), expected.astype(dtype).astype(mx.float32),
                        atol=0.002, rtol=0.01,
                    ).item())

    def test_signed_nan_scales_only_poison_visible_output_groups(self):
        length, key_length, topk = 17, 272, 32
        ends = mx.array([[254, 255, *range(257, 272)]], dtype=mx.int32)
        blocks = mx.broadcast_to(mx.arange(topk, dtype=mx.int32), (1, length, topk))
        queries = mx.ones((1, 8, length, 256), dtype=mx.bfloat16)
        keys = mx.quantize(mx.ones((1, 1, key_length, 256), dtype=mx.bfloat16), **_DIRECT_NVFP4)
        codes, scales = keys
        pos = mx.arange(key_length)[:, None]
        group = mx.arange(16)
        positive = (pos == 253) & (group == 3)
        negative = (pos == 254) & (group == 11)
        scales = mx.where(positive, mx.array(127, dtype=mx.uint8), scales)
        scales = mx.where(negative, mx.array(255, dtype=mx.uint8), scales)
        kwargs = dict(scale=_DIRECT_SCALE, block_size=4, left_padding=mx.array([5]))
        result = qsa_kernel.qsa_sparse_attention(queries, keys, (codes, scales), blocks, ends, **kwargs)
        clean = qsa_kernel.qsa_sparse_attention(queries, keys, keys, blocks, ends, **kwargs)
        row, feature = mx.arange(length)[:, None], mx.arange(256) // 16
        poison = ((row < 2) & (feature == 3)) | ((row == 1) & (feature == 11))
        self.assertTrue(mx.array_equal(mx.isnan(result), mx.broadcast_to(poison, result.shape)).item())
        self.assertTrue(mx.array_equal(mx.where(poison, clean, result), clean).item())
