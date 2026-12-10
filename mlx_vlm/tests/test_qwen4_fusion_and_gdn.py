"""Regression coverage for Qwen4 inference fusions and speculative state."""

import os
import tempfile
import unittest
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.exact_speculative_verify import exact_speculative_verify_weight
from mlx_vlm.models.qwen3_5 import gated_delta as gd
from mlx_vlm.models.qwen3_5.speculative_verifier import (
    Qwen3_5BatchInvariantForward,
    _mxfp8_gate_up,
)
from mlx_vlm.models.qwen4_exp import fused_ops as fused
from mlx_vlm.models.qwen4_exp.config import TextConfig
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpBatchInvariantForward,
    Qwen4ExpGatedResidual,
    Qwen4ExpModel,
    Qwen4ExpNGramEmbedding,
    Qwen4ExpRMSNorm,
    Qwen4ExpSparseMoeBlock,
)
from mlx_vlm.models.qwen4_exp.ple_fast import (
    prepare_ple_embeddings,
    resolve_ple_embeddings,
)
from mlx_vlm.models.qwen4_exp.ple_storage import OffloadedNGramEmbedding
from mlx_vlm.models.switch_layers import SwitchGLU, _scatter_unsort
from mlx_vlm.speculative.mtp import _mtp_walk_target_tokens
from mlx_vlm.speculative.ops.linear import _target_verify_linear, _target_verify_linears

_METAL = mx.metal.is_available() and mx.default_device() == mx.gpu


class TestQwen4Fusion(unittest.TestCase):
    def setUp(self):
        mx.random.seed(19)

    def assertArrayEqual(self, actual, expected):
        self.assertTrue(mx.array_equal(actual, expected).item())

    def assertRelativeError(self, actual, expected, bound):
        actual, expected = actual.astype(mx.float32), expected.astype(mx.float32)
        error = mx.linalg.norm(actual - expected) / mx.maximum(
            mx.linalg.norm(expected), 1e-8
        )
        self.assertLess(error.item(), bound)

    def test_gate_conventions(self):
        a = mx.array([[[0.2, -1.5], [3.1, 0.02]]]).astype(mx.bfloat16)
        b = mx.array([[[-0.5, 0.7], [1.0, -2.0]]]).astype(mx.bfloat16)
        a_log = mx.array([-1.5, 0.4]).astype(mx.bfloat16)
        bias = mx.array([0.1, 0.2]).astype(mx.bfloat16)
        gamma, beta = gd._compute_g_beta(a_log, a, b, bias)
        log_decay = -mx.exp(a_log.astype(mx.float32)) * nn.softplus(a + bias)
        self.assertRelativeError(gamma, mx.exp(log_decay), 1e-6)
        self.assertArrayEqual(beta, mx.sigmoid(b))
        self.assertEqual(gamma.dtype, mx.float32)
        self.assertEqual(beta.dtype, b.dtype)

    def test_centered_norm_and_moe_preserve_low_precision_boundaries(self):
        x = mx.random.normal((2, 3, 32)).astype(mx.bfloat16)
        w = mx.random.normal((32,)).astype(mx.bfloat16) * 0.02
        module = SimpleNamespace(training=False, weight=w, eps=1e-6, group_size=8)
        y = x.astype(mx.float32).reshape(2, 3, 4, 8)
        y = y * mx.rsqrt(mx.mean(mx.square(y), axis=-1, keepdims=True) + 1e-6)
        expected = (y * (1 + w.astype(mx.float32).reshape(4, 8))).reshape(x.shape)
        self.assertRelativeError(fused.centered_rms_norm(module, x), expected.astype(x.dtype), 0.003)

        for length in (2, 4):
            logits = mx.random.normal((2, length, 256)).astype(mx.bfloat16)
            probs = mx.softmax(logits, axis=-1, precise=True)
            indices = mx.argpartition(probs, kth=-8)[..., -8:]
            scores = mx.take_along_axis(probs, indices, axis=-1)
            scores = scores / scores.sum(axis=-1, keepdims=True)
            fused_indices, fused_scores = fused.moe_route(8, True)(logits)
            self.assertArrayEqual(fused_indices, indices)
            self.assertArrayEqual(fused_scores, scores)
            routed = mx.random.normal((2, length, 8, 32)).astype(mx.bfloat16)
            shared = mx.random.normal((2, length, 32)).astype(mx.bfloat16)
            gate = mx.random.normal((2, length, 1)).astype(mx.bfloat16)
            expected = (routed * scores[..., None]).sum(axis=-2) + mx.sigmoid(gate) * shared
            self.assertArrayEqual(fused.moe_epilogue(routed, scores, shared, gate), expected)

    def test_moe_unsort_weighted_sum_matches_fp32_reference(self):
        scores = mx.softmax(mx.random.normal((2, 17, 8)), axis=-1).astype(mx.bfloat16)
        order = mx.argsort(mx.random.uniform(shape=(scores.size,)))
        inverse = mx.argsort(order)
        for width in (29, 2048):
            routed = mx.random.normal((*scores.shape, width)).astype(mx.bfloat16)
            sorted_rows = routed.reshape(-1, width)[order]
            expected = (
                routed.astype(mx.float32) * scores.astype(mx.float32)[..., None]
            ).sum(axis=-2).astype(mx.bfloat16)
            for indices in (inverse, inverse.reshape(-1, 8)):
                actual = fused.fused_moe_unsort_weighted_sum(sorted_rows, indices, scores)
                self.assertEqual(actual.shape, (2, 17, width))
                self.assertEqual(actual.dtype, mx.bfloat16)
                self.assertRelativeError(actual, expected, 0.001)

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_sorted_moe_prefill_epilogue_preserves_model_routing(self):
        config = SimpleNamespace(
            hidden_size=128, moe_intermediate_size=64, shared_expert_intermediate_size=32,
            num_experts=16, num_experts_per_tok=8, norm_topk_prob=True,
        )
        block = Qwen4ExpSparseMoeBlock(config)
        block.set_dtype(mx.bfloat16)
        block.eval()
        x = mx.random.normal((2, 41, config.hidden_size)).astype(mx.bfloat16)
        for quantized in (False, True):
            if quantized:
                nn.quantize(block.switch_mlp, group_size=32, bits=8, mode="mxfp8")
            with patch.object(fused, "_sorted_prefill_experts", return_value=None):
                expected = block(x)
            with patch.object(
                fused, "fused_moe_unsort_weighted_sum",
                wraps=fused.fused_moe_unsort_weighted_sum,
            ) as epilogue:
                actual = block(x)
                epilogue.assert_called_once()
                block(x[:, :4])
                Qwen4ExpBatchInvariantForward()._feed_forward(block, x[:, :4])
                epilogue.assert_called_once()
                self.assertRelativeError(actual, expected, 0.006)

    @unittest.skipUnless(
        _METAL and os.getenv("QWEN4_BENCH_MOE_EPILOGUE") == "1",
        "Set QWEN4_BENCH_MOE_EPILOGUE=1 on a Metal host",
    )
    def test_benchmark_38_layer_moe_epilogue(self):
        tokens, routes, width, layers = 4096, 8, 2048, 38
        seed = mx.random.normal((tokens * routes, width)).astype(mx.bfloat16)
        mx.eval(seed)
        cases = []
        for layer in range(layers):
            experts = mx.random.randint(0, 256, (tokens * routes,))
            inverse = mx.argsort(mx.argsort(experts))
            scores = mx.softmax(mx.random.normal((tokens, routes)), axis=-1).astype(mx.bfloat16)
            sorted_rows = seed + layer / 1024
            mx.eval(sorted_rows, inverse, scores)
            cases.append((sorted_rows, inverse, scores))
        del seed

        @mx.compile
        def weighted_sum(routed, scores):
            return (routed * scores[..., None]).sum(axis=-2)

        def baseline(sorted_rows, inverse, scores):
            return weighted_sum(_scatter_unsort(sorted_rows, inverse, scores.shape), scores)

        def run(epilogue):
            mx.eval([epilogue(*case) for case in cases])
            mx.synchronize()

        optimized = fused.fused_moe_unsort_weighted_sum
        self.assertRelativeError(optimized(*cases[0]), baseline(*cases[0]), 0.006)
        for epilogue in (baseline, optimized):
            run(epilogue)
        timings = {baseline: [], optimized: []}
        for repeat in range(5):
            order = (baseline, optimized) if repeat % 2 == 0 else (optimized, baseline)
            for epilogue in order:
                start = perf_counter()
                run(epilogue)
                timings[epilogue].append((perf_counter() - start) * 1000)
        before, after = median(timings[baseline]), median(timings[optimized])
        print(f"T=4096, 38 MoE epilogues: {before:.2f} -> {after:.2f} ms ({1 - after / before:.1%})")

    def test_ple_staging_preserves_mmap_reads_and_ragged_history(self):
        config = SimpleNamespace(
            ngram_size=4,
            heads_per_ngram=2,
            vocab_size=64,
            seed=550,
            eos_token_id=2,
            ngram_vocab_size_base=13,
            make_ngram_vocab_size_divisible_by=16,
            ple_storage=None,
            split_ngram_parts=7,
        )
        embedding = Qwen4ExpNGramEmbedding(config, 24, 1, 0)
        with tempfile.TemporaryDirectory() as directory:
            table = embedding.ngram_embedding
            for index, shard in enumerate(table.shards):
                weight = shard.weight.astype(mx.bfloat16)
                file = Path(directory) / f"shard{index}.bin"
                np.asarray(weight.view(mx.uint16)).tofile(file)
                table.shards[index] = OffloadedNGramEmbedding(
                    weight,
                    file,
                    {"shape": weight.shape, "data_offsets": (0, weight.nbytes), "dtype": "BF16"},
                    0,
                )

            layer = nn.Module()
            layer.ple = nn.Module()
            layer.ple.ple_embedding = embedding
            reference, staged = ArraysCache(size=4), ArraysCache(size=4)
            for tokens in ([[3, 2, 9], [8, 2, 2]], [[11, 12, 2], [2, 13, 17]]):
                ids = mx.array(tokens)
                for cache in (reference, staged):
                    cache.start_speculation(ids.shape[1])
                prepared = prepare_ple_embeddings([layer], ids, [staged])[0]
                expected = embedding(ids, reference)
                with patch.object(mx, "eval", side_effect=AssertionError("mid-layer sync")):
                    actual = resolve_ple_embeddings(embedding, ids, staged, prepared)
                self.assertArrayEqual(actual, expected)
                for cache in (reference, staged):
                    cache.commit_speculation([1, 3])
                self.assertArrayEqual(staged[3], reference[3])

    def test_ple_host_shadow_tracks_only_the_current_cache_window(self):
        config = SimpleNamespace(
            ngram_size=4,
            heads_per_ngram=2,
            vocab_size=64,
            seed=550,
            eos_token_id=2,
            ngram_vocab_size_base=13,
            make_ngram_vocab_size_divisible_by=16,
            ple_storage=None,
            split_ngram_parts=7,
        )
        layer = nn.Module()
        layer.ple = nn.Module()
        embedding = Qwen4ExpNGramEmbedding(config, 24, 1, 0)
        layer.ple.ple_embedding = embedding
        reference, staged = ArraysCache(size=4), ArraysCache(size=4)
        ids = mx.array([[3, 2, 9], [8, 11, 12]])

        def step(read_previous):
            previous = staged[3]
            with patch.object(np, "asarray", wraps=np.asarray) as asarray:
                prepared = prepare_ple_embeddings([layer], ids, [staged])[0]
            self.assertEqual(
                sum(call.args[0] is previous for call in asarray.call_args_list),
                read_previous,
            )
            self.assertArrayEqual(
                resolve_ple_embeddings(embedding, ids, staged, prepared),
                embedding(ids, reference),
            )
            self.assertArrayEqual(staged[3], reference[3])

        step(0)
        step(0)
        for cache in (reference, staged):
            cache.start_speculation(ids.shape[1])
        step(0)
        before_commit = staged[3]
        for cache in (reference, staged):
            cache.commit_speculation([1, 3])
        self.assertIsNot(staged[3], before_commit)
        self.assertEqual(staged[3].shape, before_commit.shape)
        step(1)

        snapshot = staged.prefix_cache_snapshot()
        snapshot["state"] = list(snapshot["state"])
        snapshot["state"][3] = mx.array(snapshot["state"][3])
        old_window = staged[3]
        staged.prefix_cache_restore(snapshot)
        self.assertIsNot(staged[3], old_window)
        step(1)
        step(0)

    def test_single_resident_ple_shard_stays_on_device(self):
        config = SimpleNamespace(
            ngram_size=4, heads_per_ngram=2, vocab_size=64, seed=550,
            eos_token_id=2, ngram_vocab_size_base=13,
            make_ngram_vocab_size_divisible_by=16, ple_storage=None, split_ngram_parts=1,
        )
        embedding = Qwen4ExpNGramEmbedding(config, 24, 1, 0)
        layer = nn.Module()
        layer.ple = nn.Module()
        layer.ple.ple_embedding = embedding
        reference, staged = ArraysCache(size=4), ArraysCache(size=4)
        for ids in (mx.array([[4, 2, 7], [2, 3, 5]]), mx.array([[11], [15]])):
            expected = embedding(ids, reference)
            with (
                patch.object(mx, "eval", side_effect=AssertionError("resident PLE joined MLX")),
                patch.object(np, "asarray", side_effect=AssertionError("resident PLE read IDs")),
            ):
                prepared = prepare_ple_embeddings([layer], ids, [staged])[0]
                actual = resolve_ple_embeddings(embedding, ids, staged, prepared)
            self.assertArrayEqual(actual, expected)
            self.assertArrayEqual(staged[3], reference[3])

    def test_mtp_acceptance_joins_once_for_ragged_and_uniform_walks(self):
        draft = mx.array([[5, 6, 7], [8, 9, 10]])
        target = mx.array([[5, 6, 14, 15], [17, 9, 10, 18]])
        for uniform in (False, True):
            with patch.object(mx, "eval", wraps=mx.eval) as evaluate:
                accepted, tokens = _mtp_walk_target_tokens(
                    draft, target, [2, 4], uniform=uniform
                )
                evaluate.assert_called_once_with(draft, target)
            self.assertEqual(accepted, [0, 0] if uniform else [2, 0])
            self.assertEqual(tokens, [[5], [17]] if uniform else [[5, 6], [17]])

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_sibling_projections_match_singleton_reductions(self):
        for widths, input_size in (
            ((256, 4), 8192),
            ((8192, 4096, 32, 32), 2048),
            ((8192, 512, 512, 640), 2048),
            ((1408, 1408), 2048),
        ):
            linears = [nn.Linear(input_size, width, bias=False) for width in widths]
            for linear in linears:
                linear.weight = linear.weight.astype(mx.bfloat16)
            for batch, length in ((1, 2), (1, 3), (1, 4), (2, 3)):
                x = mx.random.normal((batch, length, input_size)).astype(mx.bfloat16)
                fused_outputs = _target_verify_linears(linears, x)
                for linear, output in zip(linears, fused_outputs):
                    singleton = mx.concatenate(
                        [
                            mx.concatenate(
                                [
                                    _target_verify_linear(
                                        linear,
                                        x[b : b + 1, t : t + 1],
                                        stable_singleton=True,
                                    )
                                    for t in range(length)
                                ],
                                axis=1,
                            )
                            for b in range(batch)
                        ]
                    )
                    self.assertArrayEqual(output, singleton)
                    self.assertArrayEqual(_target_verify_linear(linear, x), singleton)

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_exact_verify_vector_loads_preserve_singletons_and_tails(self):
        # Include both reduction trees and widths that break vector alignment
        # between rows. Evaluate the flat source before taking offset views.
        for dtype in (mx.bfloat16, mx.float16):
            for width, outputs in ((128, 17), (131, 13), (515, 3)):
                x = mx.random.normal((1 + 4 * width,)).astype(dtype)
                weights = mx.random.normal((1 + outputs * width,)).astype(dtype)
                mx.eval(x, weights)
                x = x[1:].reshape(1, 4, width)
                weights = weights[1:].reshape(outputs, width)
                actual = exact_speculative_verify_weight(weights, x)
                for t in range(4):
                    row = x[:, t:t + 1]
                    singleton = exact_speculative_verify_weight(weights, row)
                    self.assertArrayEqual(actual[:, t:t + 1], singleton)
                    self.assertArrayEqual(singleton, row @ weights.T)

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_hyper_connection_fusion_preserves_bfloat16_rounding(self):
        config = SimpleNamespace(hc_count=4, hidden_size=132, hc_lowrank=16, rms_norm_eps=1e-6)
        x = mx.random.normal((2, 4, 4 * config.hidden_size)).astype(mx.bfloat16)
        for combine in (False, True):
            layer = Qwen4ExpGatedResidual(config, use_combine=combine)
            layer.eval()
            for proj in filter(None, (
                layer.input_mix_weight_down, layer.input_mix_weight_up,
                getattr(layer, "block_inject_weight", None),
            )):
                proj.weight = proj.weight.astype(mx.bfloat16)
            activate, mix, injection_gate = fused.hyper_pointwise(4, config.hidden_size)
            normed = layer.hc_norm(x)
            down = layer.input_mix_weight_down(normed)
            up = layer.input_mix_weight_up(activate(down))
            actual = layer(x)
            if combine:
                self.assertArrayEqual(actual[0], mix(up, normed))
                self.assertIs(actual[1], x)
                self.assertArrayEqual(actual[2], injection_gate(layer.block_inject_weight(normed)))
            else:
                self.assertArrayEqual(actual, mix(up, normed))

    @staticmethod
    def _make_hc(rank, *, combine=True):
        config = SimpleNamespace(
            hc_count=4, hidden_size=2048, hc_lowrank=rank, rms_norm_eps=1e-6
        )
        layer = Qwen4ExpGatedResidual(config, use_combine=combine)
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        return layer

    def test_packed_weight_cache_tracks_replacement_and_in_place_updates(self):
        layer = nn.Sequential(nn.Linear(8, 4, bias=False), nn.Linear(8, 2, bias=False))
        key_names = set(dict(tree_flatten(layer.parameters())))

        def packed():
            return fused._packed_weight(layer, tuple(proj.weight for proj in layer.layers))

        before = packed()
        self.assertIs(packed(), before)
        first = layer.layers[0]
        first.weight[0, :] = mx.zeros((8,))
        updated = packed()
        self.assertIsNot(updated, before)
        self.assertArrayEqual(updated[:4], first.weight)
        mx.eval(updated)
        first.weight = mx.ones_like(first.weight)
        after = packed()
        self.assertIsNot(after, updated)
        self.assertIs(packed(), after)
        self.assertArrayEqual(after[:4], first.weight)
        self.assertEqual(set(dict(tree_flatten(layer.parameters()))), key_names)
        self.assertNotIn("_packed_input_weight", layer)

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_hc_simd_and_inject_norm_match_rowwise_reference(self):
        layer = self._make_hc(320)
        norm = Qwen4ExpRMSNorm(8192, group_size=2048)
        norm.weight = mx.random.normal((8192,)).astype(mx.bfloat16) * 0.01
        norm.eval()
        verifier = Qwen4ExpBatchInvariantForward()
        x = mx.random.normal((2, 4, 8192)).astype(mx.bfloat16)
        normed = layer.hc_norm(x)
        mixed, hidden, weights = verifier._hyper_connection(layer, x)
        expected = fused._hyper_connection_reference(layer, x, normed, verifier._linears)
        self.assertArrayEqual(mixed, expected[0])
        self.assertIs(hidden, x)
        self.assertArrayEqual(weights, expected[2])
        for b in range(2):
            for t in range(4):
                token = x[b:b + 1, t:t + 1]
                m, _, w = verifier._hyper_connection(layer, token)
                self.assertArrayEqual(m, mixed[b:b + 1, t:t + 1])
                self.assertArrayEqual(w, weights[b:b + 1, t:t + 1])
        injected, prepared = fused.inject_and_norm(mixed, hidden, weights, norm)
        expected_hidden = fused.inject(mixed, hidden, weights)
        self.assertArrayEqual(injected, expected_hidden)
        self.assertArrayEqual(prepared, norm(expected_hidden))
        ple = mx.random.normal(x.shape).astype(x.dtype)
        added, prepared = fused.add_and_norm(injected, ple, norm)
        self.assertArrayEqual(added, expected_hidden + ple)
        self.assertArrayEqual(prepared, norm(expected_hidden + ple))

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_hc_native_prefill_matches_reference_with_partial_tile(self):
        for rank, combine in ((256, True), (320, True), (320, False)):
            layer = self._make_hc(rank, combine=combine)
            x = mx.random.normal((2, 33, 8192)).astype(mx.bfloat16)
            normed = layer.hc_norm(x)
            with patch.object(fused, "_hc_prefill_up", wraps=fused._hc_prefill_up) as prefill:
                actual = layer(x)
                prefill.assert_called_once()
                layer(x[:, :32])
                prefill.assert_called_once()
            expected = fused._hyper_connection_reference(layer, x, normed, None)
            if combine:
                mixed, hidden, weights = actual
                self.assertIs(hidden, x)
                self.assertRelativeError(mixed, expected[0], 0.008)
                self.assertRelativeError(weights, expected[2], 0.004)
            else:
                self.assertRelativeError(actual, expected, 0.008)

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_hc_vector_finish_matches_scalar_bfloat16_rounding(self):
        projected, normed = [
            mx.random.normal((2, 33, 8192)).astype(mx.bfloat16) for _ in range(2)
        ]
        template = [("T", mx.bfloat16), ("D", 2048)]
        outputs = []
        for vectorized, columns in ((False, 2048), (True, 512)):
            (mixed,) = fused._hyper_finish_kernel(False, vectorized=vectorized)(
                inputs=[projected, normed],
                template=template,
                grid=(columns, 66, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(2, 33, 2048)],
                output_dtypes=[mx.bfloat16],
            )
            outputs.append(mixed)
        self.assertArrayEqual(*outputs)

    def test_gdn_prefill_packing_is_disabled_by_default(self):
        layer = nn.Module()
        layer.eval()
        with (
            patch.dict(os.environ),
            patch.object(fused, "_metal_inference", return_value=True),
            patch.object(fused, "_packed_weight") as pack,
        ):
            os.environ.pop("QWEN4_PACK_GDN_WEIGHTS", None)
            self.assertIsNone(fused._packed_gdn_inputs(layer, (), mx.zeros((1, 33, 128))))
        pack.assert_not_called()
        self.assertFalse(hasattr(layer, "_packed_input_weight"))

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_gdn_packed_dense_prefill_preserves_projection_order(self):
        layer = nn.Module()
        layer.eval()
        projections = tuple(nn.Linear(128, n, bias=False) for n in (256, 128, 32, 32))
        for proj in projections:
            proj.weight = proj.weight.astype(mx.bfloat16)
        x = mx.random.normal((2, 17, 128)).astype(mx.bfloat16)
        with patch.dict(os.environ, {"QWEN4_PACK_GDN_WEIGHTS": "1"}):
            packed = fused._packed_gdn_inputs(layer, projections, x)
            for actual, projection in zip(packed, projections):
                self.assertRelativeError(actual, projection(x), 0.006)
            self.assertIsNone(fused._packed_gdn_inputs(layer, projections, x[:, :4]))

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_index_pool_norm_handles_pitched_keys_and_ragged_starts(self):
        keys = mx.random.normal((2, 25, 128)).astype(mx.bfloat16)
        mx.eval(keys)
        keys = keys[:, 3:20]
        norm = Qwen4ExpRMSNorm(128)
        norm.weight = mx.random.normal((128,)).astype(mx.bfloat16) * 0.02
        norm.eval()
        starts = mx.array([[0, 4, 8], [3, 11, 16]])
        ids = mx.minimum(starts[..., None] + mx.arange(4), keys.shape[1] - 1)
        grouped = mx.take_along_axis(keys, ids.reshape(2, -1, 1), axis=1).reshape(2, 3, 4, 128)
        expected = norm(mx.mean(grouped.astype(mx.float32), axis=2).astype(keys.dtype))
        actual = fused.index_pool_and_norm(norm, keys, starts, 3, 4)
        self.assertArrayEqual(actual, expected)
        self.assertArrayEqual(mx.to_fp8(actual), mx.to_fp8(expected))

    @unittest.skipUnless(
        _METAL and os.getenv("QWEN4_BENCH_HC") == "1",
        "Set QWEN4_BENCH_HC=1 on a Metal host",
    )
    def test_benchmark_48_layer_hc_cycle(self):
        # Synthetic BF16 weights for 48 layers at rank 320. Treat each HC
        # output as its branch so graph evaluation includes the full cycle.
        hcs = [self._make_hc(320) for _ in range(96)]
        mx.eval([layer.parameters() for layer in hcs])
        verifier = Qwen4ExpBatchInvariantForward()

        def run(x, linears, optimized):
            normed = None
            for index, hc in enumerate(hcs):
                if optimized:
                    mixed, hidden, weights = (
                        hc(x, normed=normed) if linears is None
                        else verifier._hyper_connection(hc, x, normed=normed)
                    )
                    next_norm = hcs[index + 1].hc_norm if index + 1 < len(hcs) else None
                    x, normed = fused.inject_and_norm(mixed, hidden, weights, next_norm)
                else:
                    mixed, hidden, weights = fused._hyper_connection_reference(
                        hc, x, hc.hc_norm(x), linears
                    )
                    x = fused.inject(mixed, hidden, weights)
                if (index + 1) % 24 == 0 and index + 1 < len(hcs):
                    mx.async_eval(x, normed)
            mx.eval(x)
            return x

        print(f"Device {mx.device_info()}")
        for length, mode, linears in (
            (4, "decode", None), (4, "verify", verifier._linears), (4096, "prefill", None)
        ):
            x = mx.random.normal((1, length, 8192)).astype(mx.bfloat16)
            mx.eval(x)
            reference = run(x, linears, False)
            actual = run(x, linears, True)
            self.assertRelativeError(actual, reference, 0.025)
            timings = {False: [], True: []}
            for repeat in range(5):
                for optimized in (bool(repeat % 2), not bool(repeat % 2)):
                    start = perf_counter()
                    run(x, linears, optimized)
                    timings[optimized].append((perf_counter() - start) * 1000)
            before, after = median(timings[False]), median(timings[True])
            print(f"T={length} {mode}: {before:.2f} -> {after:.2f} ms ({1 - after / before:.1%})")

        packed = [
            fused._packed_weight(
                hc, (hc.input_mix_weight_down.weight, hc.block_inject_weight.weight), pad=28
            )
            for hc in hcs
        ]
        weights = {352: packed, 324: [weight[:324] for weight in packed]}
        mx.eval(*weights.values())

        def project_down(width):
            mx.eval([x @ weight.T for weight in weights[width]])

        for width in weights:
            project_down(width)
        timings = {width: [] for width in weights}
        for repeat in range(5):
            for width in ((324, 352) if repeat % 2 else (352, 324)):
                start = perf_counter()
                project_down(width)
                timings[width].append((perf_counter() - start) * 1000)
        print(
            "T=4096 packed down across 96 HC blocks: "
            + ", ".join(f"N={width} {median(timings[width]):.2f} ms" for width in (324, 352))
        )

    def test_fused_gate_up_requires_opt_in(self):
        verifier = Qwen3_5BatchInvariantForward()
        switch = SwitchGLU(4, 8, 2)
        x = mx.ones((1, 4, 4))
        routes = mx.tile(mx.array([0, 1]), (1, 4, 1))
        with patch(
            "mlx_vlm.models.qwen3_5.speculative_verifier._mxfp8_gate_up",
            return_value=None,
        ) as fused_gate:
            with patch.dict("os.environ", {"QWEN4_FUSED_MOE_GATE_UP": "0"}):
                default = verifier._switch_glu(switch, x, routes)
                fused_gate.assert_not_called()
            with patch.dict("os.environ", {"QWEN4_FUSED_MOE_GATE_UP": "1"}):
                opt_in = verifier._switch_glu(switch, x, routes)
                fused_gate.assert_called_once()
        self.assertArrayEqual(default, opt_in)

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_mxfp8_gate_up_matches_independent_gathers_and_activation(self):
        switch = SwitchGLU(256, 64, 16)
        for name in ("up_proj", "gate_proj", "down_proj"):
            layer = getattr(switch, name)
            setattr(switch, name, layer.to_quantized(group_size=32, bits=8, mode="mxfp8"))
        switch.eval()
        verifier = Qwen3_5BatchInvariantForward()
        for batch, length, routes, offset in ((1, 1, 8, 0), (1, 4, 8, 0), (1, 4, 8, 1), (2, 4, 8, 0)):
            flat = mx.random.normal((offset + batch * length * 256,)).astype(mx.bfloat16)
            mx.eval(flat)
            flat = flat[offset:].reshape(batch * length, 256)
            ids = mx.random.randint(0, 16, (batch * length, routes))
            up, gate = _mxfp8_gate_up(switch, flat, ids)
            expanded = mx.expand_dims(flat, (-2, -3))
            ref_up = switch.up_proj(expanded, ids, sorted_indices=False)
            ref_gate = switch.gate_proj(expanded, ids, sorted_indices=False)
            self.assertArrayEqual(up, ref_up)
            self.assertArrayEqual(gate, ref_gate)
            expected = switch.down_proj(switch.activation(ref_up, ref_gate), ids)
            actual = verifier._switch_glu(
                switch, flat.reshape(batch, length, 256), ids.reshape(batch, length, routes)
            )
            self.assertArrayEqual(actual, expected.reshape(batch, length, routes, 256))

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_fused_gdn_preparation_and_gated_norm(self):
        conv = nn.Conv1d(8192, 8192, 4, groups=8192, bias=False)
        conv.weight = conv.weight.astype(mx.bfloat16)
        for length in (1, 4, 17):
            conv_input = mx.random.normal((2, length + 3, 8192)).astype(mx.bfloat16)
            a, b = (mx.random.normal((2, length, 32)).astype(mx.bfloat16) for _ in range(2))
            a_log = mx.random.normal((32,)).astype(mx.bfloat16)
            bias = mx.random.normal((32,)).astype(mx.bfloat16)
            expected = fused._prepare_gdn_reference(conv(conv_input), a, b, a_log, bias)
            actual = fused.prepare_gdn(conv_input, conv, a, b, a_log, bias)
            for output, reference, bound in zip(actual, expected, (0.006, 0.006, 0.004, 1e-5, 1e-5)):
                self.assertRelativeError(output, reference, bound)
            x, gate = actual[2], mx.random.normal(actual[2].shape).astype(mx.bfloat16)
            for sigmoid in (True, False):
                weight = mx.random.normal((128,)).astype(mx.bfloat16)
                module = SimpleNamespace(
                    training=False, weight=weight, eps=1e-6,
                    activation="sigmoid" if sigmoid else "silu",
                )
                normalized = mx.fast.rms_norm(x, weight, module.eps)
                expected = fused._rms_gate_reference(sigmoid)(normalized, gate).astype(x.dtype)
                self.assertArrayEqual(fused.gated_rms_norm(module, x, gate), expected)

    @unittest.skipUnless(_METAL and hasattr(mx.fast, "gated_delta_update"), "Requires native Metal GDN")
    def test_native_prefill_and_snapshot_decode(self):
        def unit(shape):
            x = mx.random.normal(shape)
            return (x * mx.rsqrt(mx.sum(mx.square(x), axis=-1, keepdims=True))).astype(mx.bfloat16)

        for length in (1, 2, 3, 4, 257):
            q = unit((1, length, 16, 128)) * 128**-0.5
            k = unit(q.shape)
            v = mx.random.normal((1, length, 32, 128)).astype(mx.bfloat16)
            g = mx.exp(-mx.random.uniform(shape=v.shape[:-1]) * 0.5)
            beta = mx.sigmoid(mx.random.normal(v.shape[:-1])).astype(mx.bfloat16)
            initial = mx.random.normal((1, 32, 128, 128)) * 0.05
            with patch.object(mx.fast, "gated_delta_update", wraps=mx.fast.gated_delta_update) as call:
                output, final = gd.gated_delta_update_prepared(q, k, v, g, beta, initial)
                call.assert_called_once()
            if length == 257:
                expected, state = gd.gated_delta_kernel(q, k, v, g, beta, initial)
                self.assertRelativeError(output, expected, 0.012)
                self.assertRelativeError(final, state, 0.012)
            else:
                cache = ArraysCache(size=2)
                cache[1] = initial
                cache.start_speculation(length)
                verified, _ = gd.gated_delta_update_prepared(q, k, v, g, beta, cache=cache)
                states, expected = [], []
                state = initial
                for step in range(length):
                    inputs = [a[:, step:step+1] for a in (q, k, v, g, beta)]
                    token, state = gd.gated_delta_update_prepared(*inputs, state)
                    expected.append(token)
                    states.append(state)
                self.assertArrayEqual(verified, mx.concatenate(expected, axis=1))
                keep = max(1, length - 1)
                cache.commit_speculation(keep)
                self.assertArrayEqual(cache[1], states[keep - 1])


if __name__ == "__main__":
    unittest.main()
