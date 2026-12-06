"""Regression coverage for Qwen4 inference fusions and speculative state."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen3_5 import gated_delta as gd
from mlx_vlm.models.qwen4_exp import fused_ops as fused
from mlx_vlm.models.qwen4_exp.config import TextConfig
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpBatchInvariantForward,
    Qwen4ExpModel,
    Qwen4ExpNGramEmbedding,
)
from mlx_vlm.models.qwen4_exp.ple_fast import (
    prepare_ple_embeddings,
    resolve_ple_embeddings,
)
from mlx_vlm.models.qwen4_exp.ple_storage import OffloadedNGramEmbedding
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
