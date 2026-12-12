"""Regression coverage for Qwen4 inference fusions and speculative state."""

import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch
from weakref import ref

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from mlx_vlm.models import exact_speculative_verify as exact_verify
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.exact_speculative_verify import exact_speculative_verify_weight
from mlx_vlm.models.qwen3_5 import gated_delta as gd
from mlx_vlm.models.qwen3_5.speculative_verifier import (
    Qwen3_5BatchInvariantForward,
    _mxfp8_gate_up,
)
from mlx_vlm.models.qwen4_exp import fused_ops as fused
from mlx_vlm.models.qwen4_exp import language as qwen4_language
from mlx_vlm.models.qwen4_exp.config import TextConfig
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpAttention,
    Qwen4ExpBatchInvariantForward,
    Qwen4ExpGatedDeltaNet,
    Qwen4ExpGatedResidual,
    Qwen4ExpModel,
    Qwen4ExpNGramEmbedding,
    Qwen4ExpQSAIndexer,
    Qwen4ExpRMSNorm,
    Qwen4ExpSparseMoeBlock,
)
from mlx_vlm.models.qwen4_exp.ple_fast import (
    prepare_ple_embeddings,
    resolve_ple_embeddings,
)
from mlx_vlm.models.qwen4_exp.ple_storage import OffloadedNGramEmbedding
from mlx_vlm.models.switch_layers import SwitchGLU, _inverse_permutation, _scatter_unsort
from mlx_vlm.speculative.mtp import _mtp_walk_target_tokens
from mlx_vlm.speculative.ops.linear import _target_verify_linear, _target_verify_linears

_METAL = mx.metal.is_available() and mx.default_device() == mx.gpu


class TestQwen4Fusion(unittest.TestCase):
    def setUp(self):
        mx.random.seed(19)

    def test_verifier_releases_submission_inputs_before_forward(self):
        class Marker:
            pass

        class Cache:
            offset = 7

            @property
            def state(self):
                raise AssertionError("The verifier must use raw evaluation state.")

            def evaluation_state(self):
                return Marker()

        submitted = []

        def submit(arrays):
            submitted.append(ref(arrays[0]))

        hidden = mx.zeros((1, 2, 8))

        def forward(*args, **kwargs):
            self.assertEqual(len(submitted), 1)
            self.assertIsNone(submitted[0]())
            self.assertEqual(kwargs["position_ids"].tolist(), [[7, 8]])
            return SimpleNamespace(hidden_states=[hidden])

        model = SimpleNamespace(model=SimpleNamespace(fa_idx=0), _rope_deltas=None, _position_ids=None)
        with (
            patch.object(mx, "async_eval", new=submit),
            patch.object(qwen4_language, "_QWEN4_BATCH_INVARIANT_FORWARD", new=forward),
        ):
            result, _, transaction = qwen4_language.LanguageModel._speculative_verify(
                model, mx.zeros((1, 2), dtype=mx.int32), [Cache()]
            )
        transaction.abort()
        self.assertIs(result, hidden)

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
        inverse = _inverse_permutation(order)
        self.assertArrayEqual(inverse, mx.argsort(order))
        for width in (29, 2048):
            routed = mx.random.normal((*scores.shape, width)).astype(mx.bfloat16)
            sorted_rows = routed.reshape(-1, width)[order]
            shared = mx.random.normal((*scores.shape[:-1], width)).astype(mx.bfloat16)
            gate = mx.random.normal((*scores.shape[:-1], 1)).astype(mx.bfloat16)
            expected = (
                routed.astype(mx.float32) * scores.astype(mx.float32)[..., None]
            ).sum(axis=-2).astype(mx.bfloat16)
            for indices in (inverse, inverse.reshape(-1, 8)):
                actual = fused.fused_moe_unsort_weighted_sum(sorted_rows, indices, scores)
                self.assertEqual(actual.shape, (2, 17, width))
                self.assertEqual(actual.dtype, mx.bfloat16)
                self.assertRelativeError(actual, expected, 0.001)
                actual = fused.fused_moe_unsort_weighted_sum(
                    sorted_rows, indices, scores, shared, gate
                )
                self.assertRelativeError(actual, expected + mx.sigmoid(gate) * shared, 0.004)

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_decode_moe_fused_epilogue_matches_reference_and_singletons(self):
        scores = mx.softmax(mx.random.normal((2, 4, 8)), axis=-1).astype(mx.bfloat16)
        routed = mx.random.normal((*scores.shape, 2048)).astype(mx.bfloat16)
        shared = mx.random.normal((*scores.shape[:-1], 2048)).astype(mx.bfloat16)
        gate = mx.random.normal((*scores.shape[:-1], 1)).astype(mx.bfloat16)
        with patch.object(
            fused, "_moe_unsort_weighted_sum_kernel", wraps=fused._moe_unsort_weighted_sum_kernel
        ) as dispatch:
            actual = fused._decode_moe_epilogue(routed, scores, shared, gate)
            dispatch.assert_called_once_with(False, True)
        self.assertRelativeError(actual, fused.moe_epilogue(routed, scores, shared, gate), 0.004)
        for batch in range(2):
            for t in range(4):
                index = (slice(batch, batch + 1), slice(t, t + 1))
                singleton = fused._decode_moe_epilogue(
                    routed[index], scores[index], shared[index], gate[index]
                )
                self.assertArrayEqual(singleton, actual[index])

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
    def test_benchmark_40_layer_moe_epilogue(self):
        tokens, routes, width, layers = 4096, 8, 2048, 40
        seed = mx.random.normal((tokens * routes, width)).astype(mx.bfloat16)
        mx.eval(seed)
        cases = []
        for layer in range(layers):
            experts = mx.random.randint(0, 256, (tokens * routes,))
            order = mx.argsort(experts)
            scores = mx.softmax(mx.random.normal((tokens, routes)), axis=-1).astype(mx.bfloat16)
            sorted_rows = seed + layer / 1024
            shared = mx.random.normal((tokens, width)).astype(mx.bfloat16)
            gate = mx.random.normal((tokens, 1)).astype(mx.bfloat16)
            mx.eval(sorted_rows, order, scores, shared, gate)
            cases.append((sorted_rows, order, scores, shared, gate))
        del seed

        def baseline(sorted_rows, order, scores, shared, gate):
            routed = _scatter_unsort(sorted_rows, mx.argsort(order), scores.shape)
            return fused.moe_epilogue(routed, scores, shared, gate)

        def optimized(sorted_rows, order, scores, shared, gate):
            return fused.fused_moe_unsort_weighted_sum(
                sorted_rows, _inverse_permutation(order), scores, shared, gate
            )

        def run(epilogue):
            mx.eval([epilogue(*case) for case in cases])
            mx.synchronize()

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
        print(
            f"T=4096, 40 MoE epilogues: {before:.2f} -> {after:.2f} ms "
            f"({1 - after / before:.1%})"
        )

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

    def test_retiled_moe_projection_launch_and_vjp(self):
        widths = (256, 1, 512, 512)
        dtype = mx.bfloat16
        weights = [mx.random.normal((width, 2048)).astype(dtype) for width in widths]
        padded = [mx.pad(w, ((0, 0), (1, 3)))[:, 1:2049] for w in weights]
        mx.eval(weights, padded)
        metal_kernel = exact_verify._dense_verify_kernel(len(widths)) if _METAL else None

        def reference(x, *weights):
            return [x @ weight.T for weight in weights]

        def check_launch(*, inputs, grid, threadgroup, template, **kwargs):
            self.assertEqual(threadgroup, (64, 1, 1))
            self.assertEqual(grid[0] // threadgroup[0], 161)
            plan = dict(template)
            self.assertEqual(tuple(plan[f"Blocks{i}"] for i in range(4)), (32, 1, 64, 64))
            self.assertEqual(grid[2], (plan["R"] + plan["Rows"] - 1) // plan["Rows"])
            if metal_kernel is not None:
                return metal_kernel(
                    inputs=inputs,
                    grid=grid,
                    threadgroup=threadgroup,
                    template=template,
                    **kwargs,
                )
            return [mx.stop_gradient(output) for output in reference(*inputs)]

        for batch in (1, 2):
            for length in (1, 2, 3, 4):
                with self.subTest(batch=batch, length=length):
                    x = mx.random.normal((batch, length, 2048)).astype(dtype)
                    with patch.object(
                        exact_verify, "_dense_verify_kernel", return_value=check_launch
                    ):
                        project = exact_verify._dense_verify_projection.__wrapped__(
                            x.shape, dtype, widths
                        )
                    cotangents = [
                        mx.random.normal((batch, length, width)).astype(dtype)
                        for width in widths
                    ]
                    pitched = mx.pad(x, ((0, 0), (0, 0), (1, 3)))[..., 1:2049]
                    for primals in ([x, *weights], [pitched, *padded]):
                        _, actual = mx.vjp(project, primals, cotangents)
                        _, expected = mx.vjp(reference, primals, cotangents)
                        for grad, expected_grad in zip(actual, expected, strict=True):
                            self.assertArrayEqual(
                                grad.view(mx.uint16), expected_grad.view(mx.uint16)
                            )

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_retiled_moe_projection_preserves_singleton_bits(self):
        widths = (256, 1, 512, 512)
        dtype = mx.bfloat16
        packed = mx.random.normal((sum(widths), 2048)).astype(dtype)
        x = mx.random.normal((2, 4, 2048)).astype(dtype)
        for row in (0, widths[0]):
            # Both GEMV and dot can lose this residual during FP32 reduction.
            packed[row] = mx.zeros((2048,), dtype=dtype)
            packed[row, 0] = 1
            packed[row, 128] = 2 ** -25
            packed[row, 1024] = -1
        for column in (0, 128, 1024):
            x[..., column] = 1
        x_padded = mx.pad(x, ((0, 0), (0, 0), (1, 3)))
        packed_padded = mx.pad(packed, ((0, 0), (1, 3)))
        mx.eval(x, packed, x_padded, packed_padded)

        for pitched in (False, True):
            inputs = x_padded[..., 1:2049] if pitched else x
            backing = packed_padded[:, 1:2049] if pitched else packed
            weights = tuple(mx.split(backing, (256, 257, 769), axis=0))
            # Standalone launches use the existing singleton tiling for each
            # projection. Cache their results for every B and T prefix below.
            expected = [
                mx.concatenate(
                    [
                        exact_speculative_verify_weight(
                            weight, inputs[b : b + 1, t : t + 1]
                        )
                        for b in range(2)
                        for t in range(4)
                    ]
                ).reshape(2, 4, -1)
                for weight in weights
            ]
            self.assertArrayEqual(expected[0][..., 0], mx.zeros((2, 4), dtype=dtype))
            for batch in (1, 2):
                for length in (1, 2, 3, 4):
                    with self.subTest(pitched=pitched, batch=batch, length=length):
                        actual = exact_verify.exact_speculative_verify_weights(
                            weights, inputs[:batch, :length]
                        )
                        self.assertIsNotNone(actual)
                        for output, singleton in zip(actual, expected):
                            self.assertArrayEqual(
                                output.view(mx.uint16),
                                singleton[:batch, :length].view(mx.uint16),
                            )

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_narrow_gdn_split_k_matches_native_cancellation(self):
        if (
            not hasattr(mx.fast, "gather_qmm_swiglu")
            or not mx.device_info().get("architecture", "").endswith("_g17d")
        ):
            self.skipTest("Requires the M5 Ultra BF16 split-K GEMV path")

        weight = mx.zeros((32, 2048), dtype=mx.bfloat16)
        weight[0, 0] = 1
        weight[0, 128] = 2 ** -25
        weight[0, 1024] = -1
        weight[1, 2047] = 2

        def compare(x, weights, expected):
            batch, length, _ = x.shape
            native = mx.concatenate(
                [
                    x[b : b + 1, t : t + 1] @ weights.T
                    for b in range(batch)
                    for t in range(length)
                ]
            ).reshape(batch, length, 32)
            actual = exact_speculative_verify_weight(weights, x)
            self.assertIsNotNone(actual)
            self.assertArrayEqual(native[..., 0], expected)
            self.assertArrayEqual(actual.view(mx.uint16), native.view(mx.uint16))
            return actual

        for layout, x_offset, weight_offset, expected in (
            ("contiguous", 0, 0, 0),
            ("contiguous", 4, 4, 0),
            ("contiguous", 1, 0, 2 ** -25),
            ("contiguous", 0, 1, 2 ** -25),
            ("pitched_weight", 0, 1, 2 ** -25),
            ("pitched_weight", 0, 0, 0),
            ("unaligned_weight_pitch", 0, 0, 2 ** -25),
            ("pitched_input", 1, 0, 2 ** -25),
            ("pitched_input", 0, 0, 0),
            ("pitched_both", 1, 1, 2 ** -25),
        ):
            if layout in ("pitched_weight", "pitched_both", "unaligned_weight_pitch"):
                pitch = 2050 if layout == "unaligned_weight_pitch" else 2052
                storage = mx.zeros((32, pitch), dtype=weight.dtype)
                storage[:, weight_offset : weight_offset + 2048] = weight
                mx.eval(storage)
                weights = storage[:, weight_offset : weight_offset + 2048]
            else:
                storage = mx.concatenate(
                    (mx.zeros(weight_offset, dtype=weight.dtype), weight.flatten())
                )
                mx.eval(storage)
                weights = storage[weight_offset:].reshape(weight.shape)
            for batch, length in (
                (1, 1), (1, 2), (1, 3), (1, 4),
                (2, 1), (2, 2), (2, 3), (2, 4), (3, 3),
            ):
                with self.subTest(
                    batch=batch, length=length, layout=layout,
                    x_offset=x_offset, weight_offset=weight_offset,
                ):
                    row_count = batch * length
                    last = mx.arange(1, row_count + 1).astype(weight.dtype)
                    if layout in ("pitched_input", "pitched_both"):
                        padded = mx.ones((batch, length, 2052), dtype=weight.dtype)
                        padded[..., x_offset + 2047] = last.reshape(batch, length)
                        mx.eval(padded)
                        x = padded[..., x_offset : x_offset + 2048]
                    else:
                        flat = mx.ones(x_offset + row_count * 2048, dtype=weight.dtype)
                        flat[x_offset + 2047 :: 2048] = last
                        mx.eval(flat)
                        x = flat[x_offset:].reshape(batch, length, 2048)
                    actual = compare(
                        x, weights, mx.full((batch, length), expected, dtype=x.dtype)
                    )
                    if layout == "contiguous" and row_count <= 4 and expected == 0:
                        self.assertArrayEqual(
                            actual.view(mx.uint16), (x @ weights.T).view(mx.uint16)
                        )

        # A tile can span batch rows whose input offsets have different alignment.
        gapped_input = mx.as_strided(
            mx.contiguous(mx.ones(6 * 2048 + 1, dtype=weight.dtype)),
            shape=(2, 3, 2048), strides=(3 * 2048 + 1, 2048, 1),
        )
        with self.subTest(layout="gapped_batch"):
            compare(gapped_input, weight, mx.array([[0] * 3, [2 ** -25] * 3], dtype=weight.dtype))
        with self.subTest(layout="transposed_weight"):
            compare(gapped_input, mx.contiguous(weight.T).T, mx.zeros((2, 3), dtype=weight.dtype))
        with self.subTest(layout="strided_columns"):
            x = mx.contiguous(mx.ones((2, 4, 4096), dtype=weight.dtype))[..., 1::2]
            compare(x, weight, mx.zeros((2, 4), dtype=weight.dtype))

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_exact_verify_vector_loads_preserve_singletons_and_tails(self):
        # Include both reduction trees and widths that break vector alignment
        # between rows. Evaluate the flat source before taking offset views.
        for dtype in (mx.bfloat16, mx.float16):
            for width, outputs in ((128, 17), (131, 13), (515, 3), (2048, 1)):
                x = mx.random.normal((1 + 4 * width,)).astype(dtype)
                weights = mx.random.normal((1 + outputs * width,)).astype(dtype)
                mx.eval(x, weights)
                x = x[1:].reshape(1, 4, width)
                weights = weights[1:].reshape(outputs, width)
                actual = exact_speculative_verify_weight(weights, x)
                if outputs == 1:
                    native = mx.concatenate([x[:, t:t + 1] @ weights.T for t in range(4)], axis=1)
                    self.assertRelativeError(actual, native, 0.008)
                for t in range(4):
                    row = x[:, t:t + 1]
                    singleton = exact_speculative_verify_weight(weights, row)
                    self.assertArrayEqual(actual[:, t:t + 1], singleton)
                    if outputs > 1:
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

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_hc_fused_decode_sees_replaced_and_in_place_weights(self):
        layer = self._make_hc(256)
        x = mx.random.normal((1, 1, 8192)).astype(mx.bfloat16)
        before, _, before_gate = layer(x)
        mx.eval(before, before_gate)
        keys = set(dict(tree_flatten(layer.parameters())))

        gate_proj = layer.block_inject_weight
        down_proj = layer.input_mix_weight_down
        gate_proj.weight[:, :] = mx.zeros_like(gate_proj.weight)
        down_proj.weight = mx.zeros_like(down_proj.weight)
        with patch.object(mx, "export_to_dot", side_effect=AssertionError("HC exported its graph")):
            mixed, _, gate = layer(x)
        expected = fused._hyper_connection_reference(layer, x, layer.hc_norm(x), None)
        self.assertArrayEqual(mixed, expected[0])
        self.assertArrayEqual(gate, mx.ones_like(gate))
        self.assertFalse(mx.array_equal(mixed, before).item())
        self.assertFalse(mx.array_equal(gate, before_gate).item())
        self.assertEqual(set(dict(tree_flatten(layer.parameters()))), keys)

    def test_hc_training_projects_current_traced_weights(self):
        layer = self._make_hc(256)
        layer.train()
        x = mx.random.normal((1, 4, 8192)).astype(mx.bfloat16)

        def loss():
            mixed, _, gates = layer(x)
            return mixed.astype(mx.float32).sum() + gates.astype(mx.float32).sum()

        _, gradients = nn.value_and_grad(layer, loss)()
        gradients = dict(tree_flatten(gradients))
        for name in ("input_mix_weight_down", "input_mix_weight_up", "block_inject_weight"):
            gradient = gradients[f"{name}.weight"]
            self.assertTrue(mx.all(mx.isfinite(gradient)).item())
            self.assertTrue(mx.any(gradient != 0).item())

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_hc_simd_and_inject_norm_match_rowwise_reference(self):
        layer = self._make_hc(320)
        norm = Qwen4ExpRMSNorm(8192, group_size=2048)
        norm.weight = mx.random.normal((8192,)).astype(mx.bfloat16) * 0.01
        norm.eval()
        verifier = Qwen4ExpBatchInvariantForward()
        x = mx.random.normal((2, 4, 8192)).astype(mx.bfloat16)
        normed = layer.hc_norm(x)
        with patch.object(mx, "export_to_dot", side_effect=AssertionError("HC exported its graph")):
            mixed, hidden, weights = verifier._hyper_connection(layer, x)
            ordinary, _, ordinary_weights = layer(x)
        expected = fused._hyper_connection_reference(layer, x, normed, verifier._linears)
        self.assertArrayEqual(mixed, expected[0])
        self.assertIs(hidden, x)
        self.assertArrayEqual(weights, expected[2])
        self.assertArrayEqual(ordinary, mixed)
        self.assertArrayEqual(ordinary_weights, weights)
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

        injected, prepared = fused.inject_and_norm(
            mixed, hidden, weights, layer.hc_norm, defer_norm=True
        )
        self.assertArrayEqual(injected, expected_hidden)
        self.assertEqual(prepared.shape, injected.shape)
        self.assertEqual(prepared.dtype, injected.dtype)
        from_injection = verifier._hyper_connection(layer, injected, normed=prepared)
        materialized = verifier._hyper_connection(layer, injected, normed=layer.hc_norm(injected))
        self.assertArrayEqual(from_injection[0], materialized[0])
        self.assertArrayEqual(from_injection[2], materialized[2])

        added, prepared = fused.add_and_norm(injected, ple, layer.hc_norm, defer_norm=True)
        self.assertArrayEqual(added, expected_hidden + ple)
        from_add = verifier._hyper_connection(layer, added, normed=prepared)
        materialized = verifier._hyper_connection(layer, added, normed=layer.hc_norm(added))
        self.assertArrayEqual(from_add[0], materialized[0])
        self.assertArrayEqual(from_add[2], materialized[2])

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_hc_native_prefill_matches_reference_with_partial_and_full_tiles(self):
        for rank, combine, length, batch in (
            (256, True, 33, 2),
            (320, True, 33, 2),
            (320, False, 33, 2),
            (256, True, 4096, 1),
        ):
            layer = self._make_hc(rank, combine=combine)
            x = mx.random.normal((batch, length, 8192)).astype(mx.bfloat16)
            layer.hc_norm.weight = mx.random.normal((8192,)).astype(mx.bfloat16) * 0.01
            x, inverse = fused.add_and_norm(x, mx.zeros_like(x), layer.hc_norm, defer_norm=True)
            normed = layer.hc_norm(x)
            prefill = "_hc_nax_projections" if fused._hc_nax_available() else "_hc_prefill_up"
            with patch.object(fused, prefill, wraps=getattr(fused, prefill)) as dispatch:
                actual = layer(x, normed=inverse)
                dispatch.assert_called_once()
                if length == 33:
                    layer(x[:, :32])
                    dispatch.assert_called_once()
            expected = fused._hyper_connection_reference(layer, x, normed, None)
            if combine:
                mixed, hidden, weights = actual
                self.assertIs(hidden, x)
                self.assertRelativeError(mixed, expected[0], 0.008)
                self.assertRelativeError(weights, expected[2], 0.004)
            else:
                self.assertRelativeError(actual, expected, 0.008)

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_hc_nax_prefill_reads_odd_offset_inputs_and_weights(self):
        if not fused._hc_nax_available():
            self.skipTest("Requires native NAX")

        def offset_view(array):
            backing = mx.concatenate((mx.zeros((1,), dtype=array.dtype), array.flatten()))
            view = backing[1:].reshape(array.shape)
            self.assertEqual(np.asarray(mx.view(view, mx.uint16)).ctypes.data % 16, 2)
            return view

        layer = self._make_hc(256)
        layer.hc_norm.weight = mx.random.normal((8192,)).astype(mx.bfloat16) * 0.01
        hidden = mx.random.normal((1, 33, 8192)).astype(mx.bfloat16)
        normed = layer.hc_norm(hidden)
        expected = layer(hidden, normed=normed)
        mx.eval(expected)
        for projection in (layer.input_mix_weight_down, layer.input_mix_weight_up, layer.block_inject_weight):
            projection.weight = offset_view(projection.weight)
        with patch.object(fused, "_hc_nax_projections", wraps=fused._hc_nax_projections) as dispatch:
            actual = layer(offset_view(hidden), normed=offset_view(normed))
            dispatch.assert_called_once()
        self.assertArrayEqual(actual[0], expected[0])
        self.assertArrayEqual(actual[2], expected[2])

    def test_hc_native_prefill_gate_reuses_first_down_tile(self):
        for rank, columns in ((256, 2), (320, 3)):
            hidden = SimpleNamespace(size=4096 * 8192, shape=(1, 4096, 8192), dtype=mx.bfloat16)
            up = SimpleNamespace(shape=(8192, rank))
            down_launch = unittest.mock.Mock(return_value=["activations", "gate"])
            up_launch = unittest.mock.Mock(return_value=["mixed"])
            with (
                patch.object(fused, "_hc_norm_down_nax_kernel", return_value=down_launch),
                patch.object(fused, "_hc_up_mix_nax_kernel", return_value=up_launch),
            ):
                result = fused._hc_nax_projections(hidden, None, None, (None, None), up, [])
            self.assertEqual(result, ("mixed", "gate"))
            self.assertEqual(down_launch.call_args.kwargs["grid"], (256 * columns, 64, 1))
            self.assertEqual(up_launch.call_args.kwargs["grid"], (256 * 32, 128, 1))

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

    @unittest.skipUnless(_METAL, "Requires Metal")
    def test_packed_coinputs_share_weights_and_preserve_token_rows(self):
        for widths in ((256, 1, 512, 512), (8192, 4096, 32, 32), (8192, 512, 512, 640)):
            with self.subTest(widths=widths):
                layer = nn.Sequential(*(nn.Linear(2048, width, bias=False) for width in widths))
                layer.set_dtype(mx.bfloat16)
                linears = tuple(layer.layers)
                names = set(dict(tree_flatten(layer.parameters())))
                x = mx.random.normal((1, 33, 2048)).astype(mx.bfloat16)
                self.assertIsNone(fused._project_coinputs(layer, linears, x))
                self.assertFalse(hasattr(layer, "_packed_coinput"))
                layer.eval()
                expected = [linear(x) for linear in linears]
                mx.eval(*expected)
                verified = fused._project_coinputs(layer, linears, x[:, :4], decode_only=True)
                self.assertEqual(tuple(y.shape[-1] for y in verified), widths)
                for t in range(4):
                    decoded = fused._project_coinputs(layer, linears, x[:, t:t + 1])
                    for group, single in zip(verified, decoded):
                        self.assertArrayEqual(
                            group[:, t:t + 1].view(mx.uint16), single.view(mx.uint16)
                        )
                self.assertFalse(hasattr(layer, "_packed_coinput"))

                projected = fused._project_coinputs(layer, linears, x)
                views, packed, _, _ = layer._packed_coinput
                self.assertEqual(packed.shape, (sum(widths), 2048))
                packed_host = np.asarray(packed.view(mx.uint16))
                offset = 0
                for view, linear, width in zip(views, linears, widths):
                    self.assertIs(view, linear.weight)
                    host_view = np.asarray(view.view(mx.uint16))
                    self.assertTrue(np.shares_memory(packed_host, host_view))
                    np.testing.assert_array_equal(packed_host[offset:offset + width], host_view)
                    offset += width
                self.assertEqual(set(dict(tree_flatten(layer.parameters()))), names)

                for got, want in zip(projected, expected):
                    self.assertRelativeError(got, want, 0.006)
                self.assertIs(layer._packed_coinput[1], packed)

                linears[0].weight = mx.zeros_like(linears[0].weight)
                replaced = fused._project_coinputs(layer, linears, x[:, :1])
                self.assertArrayEqual(replaced[0], mx.zeros_like(replaced[0]))
                self.assertFalse(hasattr(layer, "_packed_coinput"))
                replaced = fused._project_coinputs(layer, linears, x)
                self.assertArrayEqual(replaced[0], mx.zeros_like(replaced[0]))
                self.assertIsNot(layer._packed_coinput[1], packed)

    def test_packed_coinputs_prefill_reuses_storage_on_cpu(self):
        widths = (16, 1, 32, 32)
        layer = nn.Sequential(*(nn.Linear(128, width, bias=False) for width in widths))
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        linears = tuple(layer.layers)
        x = mx.random.normal((1, 33, 128)).astype(mx.bfloat16)
        expected = tuple(linear(x) for linear in linears)
        with patch.object(fused, "_metal_inference", return_value=True):
            for actual, reference in zip(fused._project_coinputs(layer, linears, x), expected):
                self.assertRelativeError(actual, reference, 0.006)
            _, packed, _, _ = layer._packed_coinput
            packed_host = np.asarray(packed.view(mx.uint16))
            for linear in linears:
                self.assertTrue(np.shares_memory(packed_host, np.asarray(linear.weight.view(mx.uint16))))
            fused._project_coinputs(layer, linears, x)
            self.assertIs(layer._packed_coinput[1], packed)
            linears[0].weight = linears[0].weight.astype(mx.float32)
            self.assertIsNone(fused._project_coinputs(layer, linears, x))
            self.assertFalse(hasattr(layer, "_packed_coinput"))

    def test_packed_coinputs_release_stale_allocation_on_single_token(self):
        def verify_live_weights(weights, x):
            self.assertIsNone(stale())
            return tuple(x @ weight.T for weight in weights)

        with (
            patch.object(fused, "_metal_inference", return_value=True),
            patch.object(
                fused, "exact_speculative_verify_weights", side_effect=verify_live_weights
            ),
        ):
            for replacement in ("new wrappers", "slice assignment", "new dtype"):
                with self.subTest(replacement=replacement):
                    layer = nn.Sequential(
                        nn.Linear(128, 16, bias=False), nn.Linear(128, 32, bias=False)
                    )
                    layer.set_dtype(mx.bfloat16)
                    layer.eval()
                    linears = tuple(layer.layers)
                    x = mx.ones((1, 33, 128), dtype=mx.bfloat16)
                    mx.eval(fused._project_coinputs(layer, linears, x))
                    stale = ref(layer._packed_coinput[1])
                    self.assertIsNotNone(stale())

                    for linear in linears:
                        if replacement == "slice assignment":
                            weight = linear.weight
                            weight[:] = mx.zeros_like(weight)
                            self.assertIs(linear.weight, weight)
                        elif replacement == "new wrappers":
                            linear.weight = mx.zeros_like(linear.weight)
                        else:
                            linear.weight = linear.weight.astype(mx.float16)
                    mx.eval(*(linear.weight for linear in linears))

                    single = x[:, :1]
                    if replacement == "new dtype":
                        single = single.astype(mx.float16)
                    result = fused._project_coinputs(layer, linears, single)
                    self.assertFalse(hasattr(layer, "_packed_coinput"))
                    self.assertIsNone(stale())
                    if replacement == "new dtype":
                        self.assertIsNone(result)
                    else:
                        for output in result:
                            self.assertArrayEqual(output, mx.zeros_like(output))

    def test_packed_coinputs_use_slice_assigned_weights(self):
        layer = nn.Sequential(nn.Linear(128, 16, bias=False), nn.Linear(128, 32, bias=False))
        layer.set_dtype(mx.bfloat16)
        layer.eval()
        linears = tuple(layer.layers)
        x = mx.ones((1, 33, 128), dtype=mx.bfloat16)
        with ExitStack() as stack:
            if not _METAL:
                stack.enter_context(patch.object(fused, "_metal_inference", return_value=True))
                stack.enter_context(patch.object(
                    fused, "exact_speculative_verify_weights",
                    side_effect=lambda weights, x: tuple(x @ w.T for w in weights),
                ))
            with patch.object(mx, "eval", side_effect=AssertionError("decode repacked weights")):
                self.assertIsNotNone(fused._project_coinputs(layer, linears, x[:, :1]))
            self.assertFalse(hasattr(layer, "_packed_coinput"))
            fused._project_coinputs(layer, linears, x)
            _, packed, _, _ = layer._packed_coinput

            weight = linears[0].weight
            weight[:] = mx.zeros_like(weight)
            self.assertIs(linears[0].weight, weight)
            for inputs in (x[:, :1], x):
                result = fused._project_coinputs(layer, linears, inputs)
                self.assertArrayEqual(result[0], mx.zeros_like(result[0]))
                self.assertRelativeError(result[1], linears[1](inputs), 0.006)
            self.assertIsNot(layer._packed_coinput[1], packed)
            self.assertTrue(np.shares_memory(
                np.asarray(layer._packed_coinput[1].view(mx.uint16)),
                np.asarray(linears[0].weight.view(mx.uint16)),
            ))

    def test_eval_packed_coinputs_input_grad_and_weight_vjp(self):
        def mock_kernel(*, inputs, **_):
            x, *weights = inputs
            return [mx.stop_gradient(x @ weight.T) for weight in weights]

        def launch(weights, x):
            widths = tuple(weight.shape[0] for weight in weights)
            return exact_verify._dense_verify_projection(x.shape, x.dtype, widths)(x, *weights)

        with ExitStack() as stack:
            if not _METAL:
                exact_verify._dense_verify_projection.cache_clear()
                stack.callback(exact_verify._dense_verify_projection.cache_clear)
                stack.enter_context(patch.object(fused, "_metal_inference", return_value=True))
                stack.enter_context(patch.object(fused, "exact_speculative_verify_weights", launch))
                stack.enter_context(patch.object(exact_verify, "_dense_verify_kernel", return_value=mock_kernel))

            def reference(x, *weights):
                return [x @ weight.T for weight in weights]

            for length in (1, 4, 33):
                layer = nn.Sequential(nn.Linear(128, 16, bias=False), nn.Linear(128, 32, bias=False))
                layer.set_dtype(mx.bfloat16)
                layer.eval()
                linears = tuple(layer.layers)
                x = mx.ones((1, length, 128), dtype=mx.bfloat16)

                def loss(project, x):
                    return sum(out.astype(mx.float32).sum() for out in project(x))

                expected = mx.grad(lambda arg: loss(lambda x: tuple(w(x) for w in linears), arg))(x)
                for warmed in (False, True):
                    with self.subTest(length=length, warmed=warmed):
                        if warmed:
                            prefill = mx.broadcast_to(x[:, :1], (1, 33, 128))
                            mx.eval(fused._project_coinputs(layer, linears, prefill))
                        actual = mx.grad(lambda arg: loss(
                            lambda x: fused._project_coinputs(layer, linears, x), arg,
                        ))(x)
                        self.assertRelativeError(actual, expected, 0.01)

                if length <= 4:
                    params = [x, *(linear.weight for linear in linears)]
                    cotangents = [mx.ones_like(out) for out in reference(*params)]
                    _, actual = mx.vjp(lambda x, *weights: launch(weights, x), params, cotangents)
                    _, expected = mx.vjp(reference, params, cotangents)
                    for actual_grad, expected_grad in zip(actual, expected):
                        self.assertArrayEqual(actual_grad, expected_grad)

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
    def test_benchmark_81_hc_blocks(self):
        # Use the HC output as the branch input in the synthetic cycle.
        hcs = [self._make_hc(256, combine=index < 80) for index in range(81)]
        mx.eval([layer.parameters() for layer in hcs])
        verifier = Qwen4ExpBatchInvariantForward()

        def run(x, linears, optimized):
            normed = None
            for index, hc in enumerate(hcs):
                if optimized:
                    result = (
                        hc(x, normed=normed) if linears is None
                        else verifier._hyper_connection(hc, x, normed=normed)
                    )
                else:
                    result = fused._hyper_connection_reference(
                        hc, x, hc.hc_norm(x), linears
                    )
                if index == len(hcs) - 1:
                    x = result
                    break
                mixed, hidden, weights = result
                if optimized:
                    x, normed = fused.inject_and_norm(
                        mixed, hidden, weights, hcs[index + 1].hc_norm, defer_norm=True
                    )
                else:
                    x = fused.inject(mixed, hidden, weights)
                if (index + 1) % 24 == 0:
                    mx.async_eval(x, normed)
            mx.eval(x)
            return x

        print(f"Device {mx.device_info()}")
        for length, mode, linears in (
            (1, "decode", None), (4, "verify", verifier._linears), (4096, "prefill", None)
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
        for length in (1, 2, 4, 17, 33):
            state = mx.random.normal((2, 3, 8192)).astype(mx.bfloat16)
            qkv = mx.random.normal((2, length + 2, 8192)).astype(mx.bfloat16)[:, 1:-1]
            conv_input = mx.concatenate((state, qkv), axis=1)
            a, b = (mx.random.normal((2, length, 32)).astype(mx.bfloat16) for _ in range(2))
            a_log = mx.random.normal((32,)).astype(mx.bfloat16)
            bias = mx.random.normal((32,)).astype(mx.bfloat16)
            expected = fused._prepare_gdn_reference(conv(conv_input), a, b, a_log, bias)
            with patch.object(
                mx, "concatenate", side_effect=AssertionError("GDN QKV was copied")
            ):
                actual = fused.prepare_gdn(state, conv, a, b, a_log, bias, qkv=qkv)
            for output, reference, bound in zip(actual, expected, (0.006, 0.006, 0.004, 1e-5, 1e-5)):
                self.assertRelativeError(output, reference, bound)
            for output, legacy in zip(actual, fused.prepare_gdn(conv_input, conv, a, b, a_log, bias)):
                self.assertArrayEqual(output, legacy)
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

    def test_gdn_split_cache_window_matches_contiguous_and_ragged_updates(self):
        state = mx.arange(2 * 3 * 8).reshape(2, 3, 8).astype(mx.bfloat16)
        for length in (1, 2, 3, 4, 33):
            qkv = (100 + mx.arange(2 * length * 8)).reshape(2, length, 8).astype(mx.bfloat16)
            original = mx.concatenate((state, qkv), axis=1)
            for lengths in (None, mx.array([-1, length + 1]), mx.array([1, length - 1])):
                old, new = ArraysCache(size=2), ArraysCache(size=2)
                old[0] = new[0] = state
                old.lengths = new.lengths = lengths
                old.update_window(0, original, 3, lengths=lengths)
                fused._update_gdn_conv_state(new, state, qkv)
                self.assertArrayEqual(new[0], old[0])

        qkv = mx.full((2, 4, 8), 7, dtype=mx.bfloat16)
        original = mx.concatenate((state, qkv), axis=1)
        for accepted in ([0, 4], [1, 3], [2, 2]):
            old, new = ArraysCache(size=2), ArraysCache(size=2)
            old[0] = new[0] = state
            old.start_speculation(4)
            new.start_speculation(4)
            old.update_window(0, original, 3)
            fused._update_gdn_conv_state(new, state, qkv)
            old.commit_speculation(accepted)
            new.commit_speculation(accepted)
            self.assertArrayEqual(new[0], old[0])

    def test_gdn_forward_dispatches_all_speculative_widths(self):
        layer = Qwen4ExpGatedDeltaNet(
            SimpleNamespace(
                hidden_size=32,
                linear_num_value_heads=1,
                linear_num_key_heads=1,
                linear_key_head_dim=32,
                linear_value_head_dim=32,
                linear_conv_kernel_dim=4,
                rms_norm_eps=1e-6,
                output_gate_type="sigmoid",
            )
        ).eval()
        cache = ArraysCache(size=2)
        with patch.object(
            cache, "update_gdn_replay", side_effect=lambda _q, _k, v, *_a, **_kw: v
        ) as replay:
            for width in range(1, 5):
                with self.subTest(width=width):
                    cache.start_speculation(width)
                    mx.eval(layer(mx.ones((1, width, 32)), cache=cache))
                    self.assertEqual(replay.call_args.args[0].shape[1], width)
                    cache.abort_speculation()
            replay.reset_mock()
            mx.eval(layer(mx.ones((1, 1, 32)), cache=cache))
            replay.assert_not_called()

    def test_gdn_replay_launches_mixed_width_history_on_host(self):
        from mlx_vlm.models.qwen4_exp import gdn_replay

        for batch in (1, 3):
            with self.subTest(batch=batch):
                window = 32
                initial = mx.zeros((batch, 32, 128, 128), dtype=mx.float32)
                replay = gdn_replay.GDNReplay(initial, window)
                history = [[] for _ in range(batch)]
                compacted = False
                flushed = False

                def kernel(chunks, batched, flush):
                    def launch(*, inputs, template, output_shapes, output_dtypes, **_):
                        nonlocal compacted, flushed
                        tokens = dict(template)["TOKENS"]
                        q = inputs[2 + chunks if chunks else 1]
                        markers = q[:, :, 0, 0].astype(mx.uint32)
                        row_ids = [marker[0] // 256 for marker in markers.tolist()]
                        seen = [[] for _ in row_ids]
                        if chunks:
                            metadata = inputs[1].tolist()
                            self.assertEqual(len(metadata), chunks * (2 if batched else 1))
                            start = 0
                            for index, end in enumerate(metadata[:chunks]):
                                records = inputs[2 + index]
                                compacted |= records.shape[-2] > 4
                                if batched:
                                    self.assertEqual(metadata[chunks + index], records.shape[-2])
                                    chunk = records[:, : end - start, 0].tolist()
                                else:
                                    chunk = [records[: end - start, 0].tolist()]
                                for row, values in zip(seen, chunk):
                                    row.extend(values)
                                start = end
                        for index, row in enumerate(row_ids):
                            self.assertEqual(seen[index], history[row])
                            self.assertEqual(flush, len(seen[index]) + tokens > window)
                        flushed |= flush
                        y = mx.zeros(output_shapes[-2], dtype=output_dtypes[-2])
                        shape = output_shapes[-1]
                        tags = markers[:, :, None] if batched else markers.reshape(tokens, 1)
                        result = [y, mx.broadcast_to(tags, shape)]
                        return [inputs[0], *result] if flush else result

                    return launch

                with (
                    patch.object(
                        gdn_replay, "_kernel",
                        side_effect=lambda _v, flush, _m, chunks, _s, batched: kernel(chunks, batched, flush),
                    ),
                    patch.object(
                        gdn_replay, "_projected_kernel",
                        side_effect=lambda _m, chunks, batched, _g: kernel(chunks, batched, False),
                    ),
                ):
                    for step, width in enumerate((4, 2, 3, 1) * 10):
                        marks = mx.arange(width)[None] + mx.arange(batch)[:, None] * 256
                        marks = marks + 4 * step
                        q = mx.broadcast_to(
                            marks[:, :, None, None], (batch, width, 16, 128)
                        ).astype(mx.float16)
                        v = mx.zeros((batch, width, 32, 128), dtype=q.dtype)
                        coefficients = mx.ones(v.shape[:3], dtype=mx.float32)
                        output = replay.verify(q, q, v, coefficients, coefficients)
                        self.assertEqual(output.shape, v.shape)
                        if step == 5:
                            replay.abort()
                            continue
                        lengths = [1] * batch
                        if step == 4:
                            lengths = [0] * batch
                        elif step == 24 and batch == 3:
                            lengths = [2, 1, 0]
                        replay.commit(lengths)
                        if any(lengths):
                            for row, (values, keep) in enumerate(zip(marks.tolist(), lengths)):
                                if len(history[row]) + width > window:
                                    history[row] = []
                                history[row].extend(values[:keep])
                        self.assertEqual(replay.lengths, tuple(map(len, history)))
                self.assertTrue(compacted)
                self.assertTrue(flushed)

    def test_qsa_pool_hook_and_external_gate(self):
        gate = mx.arange(40).reshape(2, 5, 4).astype(mx.bfloat16) / 20 - 1
        attention_out = mx.arange(40).reshape(2, 2, 5, 2).astype(mx.bfloat16)
        pos = mx.zeros((2, 5), dtype=mx.int32)
        selection = SimpleNamespace(selected_blocks=None, query_ends=None, left_padding=None)
        attention = SimpleNamespace(
            scale=1.0,
            indexer=SimpleNamespace(compress_ratio=4),
            _prepare_projected_qkv=lambda *args: (attention_out,) * 3 + (gate, None),
        )
        with patch.object(
            qwen4_language, "dispatch_qsa_attention", return_value=attention_out,
        ) as dispatch:
            actual = Qwen4ExpAttention._attend_indexed(
                attention, (gate,) * 3, selection, None, pos, None, None
            )
        self.assertIsNone(dispatch.call_args.kwargs["gate"])
        expected = attention_out.transpose(0, 2, 1, 3).reshape(2, 5, 4) * mx.sigmoid(gate)
        self.assertArrayEqual(actual, expected)

        norm, rotary = object(), object()
        indexer = SimpleNamespace(compress_ratio=4, k_layernorm=norm, rotary_emb=rotary, training=False)
        keys = mx.ones((1, 4, 8))
        pos = mx.zeros((1, 1), dtype=mx.int32)
        expected = mx.ones((1, 1, 1, 8))
        with patch.object(qwen4_language, "_fuse_decode_index_blocks", return_value=expected) as pool:
            actual = Qwen4ExpQSAIndexer._pool_keys(indexer, None, keys, pos, None, (1,), True)
            pool.assert_called_once_with(None, keys, pos, None, (0,), (1,), 1, 4, norm, rotary, training=False)
        self.assertIs(actual, expected)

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
