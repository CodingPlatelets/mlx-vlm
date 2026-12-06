import unittest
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
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpQSAIndexer
from mlx_vlm.models.qwen4_exp.qsa_kernel import (
    QSAExecutionPlan,
    _prefill_pairs,
    _unpruned_prefill,
    qsa_sparse_attention,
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
        self.assertEqual(batch.left_padding.tolist(), [2, 0])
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

        mask_builder = SimpleNamespace(compress_ratio=4, block_topk=512)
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
            ).astype(mx.bfloat16)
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
        self.assertTrue(
            mx.all(mx.isfinite(actual_f32) & mx.isfinite(expected_f32) & allowed).item(),
            f"max abs error {mx.max(delta).item()}",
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

    def test_fp8_index_scores_match_unpacked_float_reference(self):
        pooled = mx.random.normal((2, 1, 1095, 128)).astype(mx.bfloat16)
        for length in (2, 4, 7, 64):
            queries = mx.random.normal((2, 4, length, 128)).astype(mx.bfloat16)
            for keys in (pooled[:, :, :1039], mx.to_fp8(pooled)[:, :, :1039]):
                with self.subTest(length=length, precision=keys.dtype):
                    plain = (
                        mx.from_fp8(keys, dtype=mx.float32)
                        if keys.dtype == mx.uint8 else keys.astype(mx.float32)
                    )
                    products = queries.astype(mx.float32) @ plain.transpose(0, 1, 3, 2)
                    ref = mx.sum(mx.maximum(products, 0), axis=1) / 128**0.5
                    self.assertTrue(
                        mx.allclose(score_index_blocks(queries, keys), ref, atol=2e-6, rtol=5e-6).item()
                    )
