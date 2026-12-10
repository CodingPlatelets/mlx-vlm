"""Regression tests for Qwen4 cache and serving state transitions."""

import asyncio
import base64
import hashlib
import json
import os
import runpy
import sys
import unittest
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from queue import Queue
from threading import Event, Lock, Thread
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageOps

try:
    import mlx.core as mx
except ImportError as exc:
    if "No Metal device available" not in str(exc):
        raise
    raise unittest.SkipTest(str(exc)) from exc

from mlx_vlm import macos_image_accel
from mlx_vlm.fp8 import transform_fp8_weights
from mlx_vlm.generate.ar import (
    BatchGenerator,
    PromptProcessingBatch,
    SpeculativeGenerationBatch,
    requires_target_decoding,
)
from mlx_vlm.generate.common import PromptCacheState
from mlx_vlm.generate.dispatch import _save_prompt_cache_state, stream_generate
from mlx_vlm.models.cache import ArraysCache
from mlx_vlm.models.qwen3_5.language import LanguageModel as Qwen35LanguageModel
from mlx_vlm.models.qwen3_5.qwen3_5 import Model
from mlx_vlm.models.qwen3_vl.config import VisionConfig
from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import (
    Qwen3VLImageProcessor,
    Qwen3VLProcessor,
)
from mlx_vlm.models.qwen3_vl.qwen3_vl import Model as Qwen3VLModel
from mlx_vlm.models.qwen3_vl.qwen3_vl import masked_scatter
from mlx_vlm.models.qwen3_vl.vision import VisionModel
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpQSAIndexer,
    _create_qwen4_exp_attention_mask,
)
from mlx_vlm.models.qwen4_exp.qsa_kv_cache import (
    BatchQSAKVCache,
    BatchQSANVFP4KVCache,
    BatchQSAQuantizedKVCache,
)
from mlx_vlm.models.switch_layers import SwitchGLU, swiglu
from mlx_vlm.server.generation import (
    GenerationArguments,
    GenerationContext,
    GenerationMetrics,
    QueuedGenerationRequest,
    ResponseGenerator,
    StreamingToken,
    _request_handle,
    run_with_request_handle,
)
from mlx_vlm.server.schemas import GenerationTimings
from mlx_vlm.speculative import mtp
from mlx_vlm.speculative.cache_state import start_speculative_cache
from mlx_vlm.speculative.common import _record_speculative_round
from mlx_vlm.speculative.drafters.mtp_base import AutoregressiveMTPDraftModel
from mlx_vlm.utils import prepare_inputs
from mlx_vlm.vision_cache import VisionFeatureCache


def append(cache, values):
    cache.update_indexer(values[:, 0], values[:, 0, :, 0].astype(mx.int32))
    cache.update_and_fetch(values, values)


def worker_stub(queue_size=2):
    worker = ResponseGenerator.__new__(ResponseGenerator)
    worker.requests = Queue(queue_size)
    worker._request_lock = Lock()
    worker._cancel_lock = Lock()
    worker._live_requests = {}
    worker._cancelled = set()
    worker._ready = Event()
    worker._stop = False
    worker.admission_timeout = 2
    worker._thread = SimpleNamespace(is_alive=lambda: True)
    return worker


class PromptCacheTests(unittest.TestCase):
    def test_unconsumed_bonus_is_reprocessed_next_turn(self):
        for ids, committed in (([1, 2, 3], 2), ([1, 2, 3, 4, 5], 4)):
            with self.subTest(ids=ids):
                state = PromptCacheState()
                caches = [SimpleNamespace(is_trimmable=lambda: False)]
                _save_prompt_cache_state(
                    state, ids, caches, committed, visible_len=len(ids)
                )
                followup = ids + [10, 11]
                self.assertIs(state.cache, caches)
                self.assertEqual(state.find_prefix_length(followup), committed)
                self.assertEqual(followup[committed:], [ids[-1], 10, 11])

    def test_second_stream_turn_replays_the_first_turn_bonus(self):
        processed = []
        lm = SimpleNamespace()
        model = SimpleNamespace(config=SimpleNamespace(model_type="qwen4_moe"), language_model=lm)
        tokenizer = SimpleNamespace(stopping_criteria=lambda token: token == 9)
        detokenizer = SimpleNamespace(
            last_segment="", add_token=lambda *args, **kwargs: None, finalize=lambda: None
        )
        for first_output in ([8], [7, 8, 9]):
            with self.subTest(first_output=first_output):
                state = PromptCacheState()
                kv = SimpleNamespace(offset=0, is_trimmable=lambda: False)
                processed.clear()

                def step(ids, *_args, prompt_cache, **_kwargs):
                    processed.append(ids.tolist()[0])
                    target = prompt_cache[0]
                    target.offset += ids.size
                    if len(processed) == 1:
                        # The EOS case consumes only the visible accepted tokens.
                        target.offset += len(first_output) - 1
                        yield from ((token, None) for token in first_output)
                    else:
                        yield 8, None

                with (
                    patch("mlx_vlm.generate.dispatch.generate_step", side_effect=step),
                    patch("mlx_vlm.generate.dispatch.make_streaming_detokenizer", return_value=detokenizer),
                    patch("mlx_vlm.generate.dispatch.make_generation_prompt_cache", return_value=[kv]),
                ):
                    list(stream_generate(
                        model, tokenizer, "", input_ids=mx.array([[1, 2]]),
                        max_tokens=len(first_output), draft_kind="mtp", draft_model=object(),
                        prompt_cache_state=state,
                    ))
                    visible = [token for token in first_output if token != 9]
                    result = list(stream_generate(
                        model, tokenizer, "", input_ids=mx.array([[1, 2, *visible, 10]]),
                        max_tokens=1, draft_kind="mtp", draft_model=object(),
                        prompt_cache_state=state,
                    ))
                expected_suffix = [8, 10] if len(first_output) == 1 else [10]
                self.assertEqual(processed[1], expected_suffix)
                self.assertEqual(result[-1].cached_tokens, 2 + len(visible) - len(expected_suffix) + 1)

    def test_early_stop_invalidates_hybrid_cache_ahead_of_visible_prefix(self):
        state = PromptCacheState()
        hybrid = [SimpleNamespace(is_trimmable=lambda: False)]
        _save_prompt_cache_state(state, [1, 2, 7, 8], hybrid, 4, visible_len=3)
        self.assertIsNone(state.cache)
        self.assertEqual(state.committed_len, 0)

    def test_committed_stop_is_rewound_for_trimmable_caches(self):
        state = PromptCacheState()
        trims = []
        caches = [SimpleNamespace(is_trimmable=lambda: True, trim=trims.append)]
        _save_prompt_cache_state(state, [1, 2, 7, 8], caches, 4, visible_len=3)
        self.assertEqual(trims, [1])
        self.assertEqual(state.find_prefix_length([1, 2, 7, 9]), 3)


class QSARuntimeTests(unittest.TestCase):
    def test_cold_prefill_reserves_kv_and_indexer_on_first_write(self):
        schemes = (
            (BatchQSAKVCache, {}, 2),
            (BatchQSANVFP4KVCache, {}, 4),
            (BatchQSAQuantizedKVCache, {"group_size": 32, "bits": 4}, 6),
        )
        for batch_type, options, plane_count in schemes:
            for cache_type in (batch_type.single_type, batch_type):
                with self.subTest(cache_type=cache_type.__name__):
                    args = ([0],) if cache_type is batch_type else ()
                    cache, expected = (
                        cache_type(*args, indexer_kv_dtype="fp8", **options)
                        for _ in range(2)
                    )
                    capacity = 3 * cache.step
                    cache.reserve_prefill(capacity - 3)
                    self.assertTrue(cache.empty())
                    self.assertEqual(cache.nbytes, 0)
                    values = mx.sin(
                        mx.arange(8 * 32, dtype=mx.float32).reshape(1, 1, 8, 32)
                    )
                    for cache_to_update in (cache, expected):
                        append(cache_to_update, values)
                        cache_to_update.append_index_blocks(values[:, :, :2], 4)

                    first_planes = tuple(self._arrays((
                        cache.keys, cache.values, cache._index_keys,
                        cache._index_positions, cache._index_blocks,
                    )))
                    self.assertEqual(
                        [x.shape[2] for x in self._arrays((cache.keys, cache.values))],
                        [capacity] * plane_count,
                    )
                    self.assertEqual(cache._index_keys.shape[1], capacity)
                    self.assertEqual(cache._index_positions.shape[-1], capacity)
                    self.assertEqual(cache._index_blocks.shape[2], capacity // 4)
                    self.assertEqual(cache.size(), 8)
                    self.assertEqual(cache.index_keys.shape[1], 8)
                    self.assertEqual(cache.index_block_keys.shape[2], 2)

                    for cache_to_update in (cache, expected):
                        append(cache_to_update, values + 1)
                        cache_to_update.append_index_blocks(values[:, :, 2:4], 4)

                    current = self._arrays((
                        cache.keys, cache.values, cache._index_keys,
                        cache._index_positions, cache._index_blocks,
                    ))
                    for first, latest in zip(first_planes, current, strict=True):
                        self.assertIs(first, latest)
                    for a, b in zip(
                        self._arrays(cache.state), self._arrays(expected.state),
                        strict=True,
                    ):
                        self.assertTrue(mx.array_equal(a, b).item())

    def test_warm_ragged_prefill_reserve_preserves_restored_prefix(self):
        cache = BatchQSANVFP4KVCache([0, 0], indexer_kv_dtype="fp8")
        values = mx.sin(mx.arange(2 * 8 * 32, dtype=mx.float32).reshape(2, 1, 8, 32))
        append(cache, values)
        cache.append_index_blocks(values[:, :, :2], 4)
        cache.trim_right([2, 0])
        warm = type(cache).from_state(cache.state, cache.meta_state)
        reference = type(cache).from_state(cache.state, cache.meta_state)
        warm.reserve_prefill(2 * warm.step - 8)
        self.assertEqual(warm.row_ends, (6, 8))
        self.assertEqual(warm.index_block_counts, (1, 2))

        for row_cache in (warm, reference):
            append(row_cache, values[..., :4, :] + 2)
            row_cache.store_index_blocks(values[:, :, 2:3], 4, (1, 2), (2, 3))

        self.assertEqual(warm.keys[0].shape[2], 2 * warm.step)
        self.assertEqual(warm._index_keys.shape[1], 2 * warm.step)
        self.assertEqual(warm._index_blocks.shape[2], warm.step // 2)
        self.assertEqual(warm.row_ends, (10, 12))
        self.assertEqual(warm.index_block_counts, (2, 3))
        for i in range(warm.batch_size):
            for a, b in zip(
                self._arrays(warm.extract(i).state),
                self._arrays(reference.extract(i).state),
                strict=True,
            ):
                self.assertTrue(mx.array_equal(a, b).item())

    def test_unequal_acceptance_matches_contiguous_singletons(self):
        for cache_type in (BatchQSAKVCache, BatchQSANVFP4KVCache):
            with self.subTest(cache_type=cache_type.__name__):
                batch = cache_type([2, 0], indexer_kv_dtype="fp8")
                prefix = (mx.arange(2 * 8 * 32).reshape(2, 1, 8, 32) / 511).astype(mx.float32)
                verify = prefix[:, :, :4] + 1
                suffix = prefix[:, :, :2] + 3
                singles = [batch.single_type(indexer_kv_dtype="fp8") for _ in range(2)]
                append(batch, prefix)
                for row, pad in enumerate((2, 0)):
                    append(singles[row], prefix[row:row + 1, :, pad:])
                transaction = start_speculative_cache([batch], 4)
                append(batch, verify)
                before = batch.keys
                with patch("mlx_vlm.models.cache.dynamic_roll", side_effect=AssertionError):
                    transaction.commit([1, 3])
                self.assertIs(batch.keys, before)
                self.assertEqual(batch.left_padding_host, (2, 0))
                self.assertEqual(batch.row_ends, (9, 11))
                self.assertEqual(batch.index_row_ends, (9, 11))
                append(batch, suffix)
                for row, keep in enumerate((1, 3)):
                    append(singles[row], verify[row:row + 1, :, :keep])
                    append(singles[row], suffix[row:row + 1])
                    actual = batch.extract(row)
                    for got, expected in zip(
                        self._arrays(actual.state), self._arrays(singles[row].state),
                        strict=True,
                    ):
                        self.assertTrue(mx.array_equal(got, expected).item())
                restored = cache_type.from_state(batch.state, batch.meta_state)
                self.assertEqual(restored.row_ends, (11, 13))
                self.assertEqual(restored.index_row_ends, (11, 13))

    @classmethod
    def _arrays(cls, values):
        for value in values:
            if isinstance(value, mx.array):
                yield value
            elif isinstance(value, (tuple, list)):
                yield from cls._arrays(value)

    def test_indexer_query_ends_and_pooled_counts_follow_ragged_rows(self):
        class IdentityRotary:
            def apply_rotary(self, query, keys, positions, *, unsqueeze_dim):
                return query, keys

        config = SimpleNamespace(
            hidden_size=12, indexer_n_heads=2, indexer_kv_heads=1,
            indexer_head_dim=4, indexer_budget=4, indexer_compress_ratio=4,
            rms_norm_eps=1e-6,
        )
        indexer = Qwen4ExpQSAIndexer(config, IdentityRotary())
        qk = mx.sin(mx.arange(2 * 19 * 12).reshape(2, 19, 12).astype(mx.float32))
        batch = BatchQSAKVCache([0, 0], indexer_kv_dtype="fp8")

        def update(cache, values):
            hidden = values[..., :4][:, None]
            selection = indexer.select_from_projected(values, cache, None)
            cache.update_and_fetch(hidden, hidden)
            return selection

        update(batch, qk[:, :16])
        batch.trim_right([3, 0])
        self.assertEqual(_create_qwen4_exp_attention_mask(qk[:, 16:], batch), "causal")
        actual = update(batch, qk[:, 16:])
        self.assertEqual(actual.query_ends.tolist(), [[14, 15, 16], [17, 18, 19]])
        self.assertEqual(actual.complete_counts.tolist(), [[3, 3, 4], [4, 4, 4]])
        for row, end in enumerate((13, 16)):
            single = batch.single_type(indexer_kv_dtype="fp8")
            update(single, qk[row:row + 1, :end])
            expected = update(single, qk[row:row + 1, 16:])
            self.assertEqual(
                actual.selected_blocks[row].tolist(), expected.selected_blocks[0].tolist()
            )
            self.assertTrue(mx.array_equal(
                batch.extract(row).index_block_keys, single.index_block_keys
            ).item())


class CacheTransactionTests(unittest.TestCase):
    def test_abort_preserves_materialized_committed_replay(self):
        state = mx.ones((1, 2))
        cache = ArraysCache(2)
        cache[1] = mx.zeros_like(state)
        replay = SimpleNamespace(
            _rows=[SimpleNamespace(length=2)], pending=False,
            abort=lambda: None, materialize=lambda: state,
        )
        cache._gdn_replay = replay
        transaction = start_speculative_cache([cache], 4)
        transaction.abort()
        self.assertIsNone(cache._gdn_replay)
        self.assertIs(cache[1], state)
        self.assertFalse(cache.is_speculating)

    def test_abort_and_commit_restore_all_layers_on_injected_failure(self):
        class Temporal:
            def __init__(self, fail):
                self.value = 3
                self.fail = fail

            def start_speculation(self, length):
                self.value = 7
                return length

            def validate_speculation(self, lengths, generation):
                pass

            def commit_speculation(self, lengths, generation):
                self.value = 8
                if self.fail:
                    raise RuntimeError("injected commit")

            def abort_speculation(self, generation):
                self.value = 9
                if self.fail:
                    raise RuntimeError("injected abort")

        for operation in ("commit", "abort"):
            with self.subTest(operation=operation):
                qsa = BatchQSAKVCache([0, 0])
                prefix = mx.ones((2, 1, 4, 4))
                append(qsa, prefix)
                first, second = Temporal(False), Temporal(True)
                txn = start_speculative_cache([qsa, first, second], 2)
                append(qsa, 2 * prefix[:, :, :2])
                with self.assertRaisesRegex(RuntimeError, f"injected {operation}"):
                    txn.commit([1, 2]) if operation == "commit" else txn.abort()
                self.assertFalse(txn.active)
                self.assertEqual((first.value, second.value), (3, 3))
                self.assertEqual(qsa.row_ends, (4, 4))
                self.assertEqual(qsa.index_row_ends, (4, 4))
                self.assertTrue(mx.array_equal(qsa.extract(0).keys, prefix[:1]).item())


class SpeculativeRequestTests(unittest.TestCase):
    def test_drafter_rollback_stop_truncation_and_request_stats(self):
        class Draft(AutoregressiveMTPDraftModel):
            def draft_block(self, bonus, *_args, **_kwargs):
                append(self._cache[0], mx.full((1, 1, 2, 4), bonus))
                self._next_position += 2
                return mx.array([[6, 7]])

            def accept_verified_tokens(self, *_args, **_kwargs):
                self._seed_token = mx.array([10])
                if self.fail:
                    raise RuntimeError("injected drafter commit")

        config = SimpleNamespace(block_size=3)
        drafts = [Draft(config), Draft(config)]
        for i, draft in enumerate(drafts):
            draft.fail = i == 1
            draft._cache = [BatchQSAKVCache([0]).single_type()]
        target = BatchQSAKVCache([0, 0])
        append(target, mx.zeros((2, 1, 1, 4), dtype=mx.int32))

        def verify(_model, inputs, caches, *_args, **_kwargs):
            txn = start_speculative_cache(caches, inputs.shape[1])
            kv = mx.repeat(inputs[:, None, :, None], 4, axis=-1)
            append(caches[0], kv)
            return mtp._MTPVerifyResult(
                mx.zeros((2, 3, 4)), {}, mx.array([[6, 7, 8], [4, 7, 8]]), txn
            )

        batch = mtp.MTPBatch.__new__(mtp.MTPBatch)
        batch.model = SimpleNamespace()
        batch.draft = Draft(config)
        batch.cache = [target]
        batch.sampler = lambda logits: mx.argmax(logits, axis=-1)
        batch.dtype = mx.int32
        batch.greedy = True
        batch.positioned = False
        batch.block_size = batch.configured_block_size = 3
        batch.requested_block_size = 3
        batch.rope_deltas = None
        batch._profile_rows = None
        batch.stop_check = lambda token: token == 7
        batch.rows = [
            mtp._MTPRow(draft, mtp._SpeculativeSamplerRNG(draft, enabled=False),
                        mx.zeros((1, 1, 4)), 3, 1)
            for draft in drafts
        ]
        with patch.object(mtp, "_mtp_verify_target", side_effect=verify):
            with self.assertRaisesRegex(RuntimeError, "injected drafter commit"):
                batch.step([4, 4], [1, 1])
            self.assertEqual(target.row_ends, (1, 1))
            for draft in drafts:
                self.assertEqual(draft._cache[0].offset, 0)
                self.assertEqual(draft._next_position, 0)
                self.assertIsNone(draft._seed_token)
                self.assertEqual(draft.accept_lens, [])
            drafts[1].fail = False
            self.assertEqual(batch.step([4, 4], [1, 1]), [[6, 7], [4]])
        self.assertEqual(target.row_ends, (3, 2))
        self.assertEqual(batch.stats(0), (1, 1, 2))
        self.assertEqual(batch.stats(1), (1, 0, 2))

    def test_history_bounded_while_lifetime_counters_continue(self):
        draft = SimpleNamespace(accept_lens=[], draft_lens=[])
        for _ in range(1000):
            _record_speculative_round(draft, 2, 3)
        self.assertLessEqual(len(draft.accept_lens), 128)
        self.assertLessEqual(len(draft.draft_lens), 128)
        self.assertEqual(draft.speculative_total_accepted, 2000)
        self.assertEqual(draft.speculative_total_drafted, 3000)


class ServingTests(unittest.TestCase):
    def test_context_preflight_hands_processor_outputs_to_generation_once(self):
        worker = worker_stub()
        worker._ready.set()
        worker._load_error = worker.model = worker.processor = worker.config = None
        worker._tokenizer_lock = Lock()
        images = ["andarium.png"]
        raw_inputs = {"input_ids": mx.array([[1, 2, 3]])}
        prepared, admitted = [], []

        def preprocess(prompt, *media, **kwargs):
            prepared.append((prompt, media, kwargs))
            return raw_inputs

        def admit(request):
            admitted.append(request.raw_inputs)
            return GenerationContext(0, request.prompt_tokens)

        worker._preprocess_request = preprocess
        worker._admit = admit
        worker._make_thinking_budget_criteria = lambda *args: None
        args = GenerationArguments(max_tokens=1, _reuse_preflight_inputs=True)
        with patch("mlx_vlm.server.generation.get_configured_context_limit", return_value=4):
            worker.validate_context_budget("prompt", images=images, args=args)
            ctx, tokens = worker.generate("prompt", images=images, args=args)
            tokens.close()
            self.assertEqual(ctx.prompt_tokens, 3)
            self.assertEqual(len(prepared), 1)
            self.assertIs(admitted[0], raw_inputs)
            self.assertIsNone(args._preflight_inputs)

            worker.validate_context_budget("old prompt", images=images, args=args)
            _, tokens = worker.generate("new prompt", images=images, args=args)
            tokens.close()
            self.assertEqual([p[0] for p in prepared], ["prompt", "old prompt", "new prompt"])

    def test_vision_cache_hits_and_bypass_reported_in_usage_timings(self):
        worker = worker_stub()
        worker.vision_cache = VisionFeatureCache()
        encoded = []

        def embed(ids, pixels, *, vision_cache=None, _image_key=None, **kwargs):
            features = vision_cache.get(_image_key) if vision_cache is not None else None
            if features is None:
                encoded.append(pixels)
                features = mx.zeros((1, 3, 4))
                if vision_cache is not None:
                    vision_cache.put(_image_key, features)
            return SimpleNamespace(to_dict=lambda: {"inputs_embeds": features})

        worker.model = SimpleNamespace(get_input_embeddings=embed)
        raw = {"input_ids": mx.array([[1, 2, 3]]), "pixel_values": mx.ones((2, 4))}
        first, reused, bypassed = (
            worker._gpu_embed(raw, ["image"], bypass_vision_cache=bypass)[1]
            for bypass in (False, False, True)
        )
        self.assertEqual(len(encoded), 2)
        for result, expected in zip((first, reused, bypassed), (0, 1, 0)):
            metrics = GenerationMetrics()
            metrics.record_chunk(StreamingToken(
                "x", 1, None, "length",
                vision_cache_hits=result.get("_vision_cache_hits", 0),
                prefill_gpu_started_unix_s=123.5,
                prefill_finished_unix_s=127.5,
            ))
            timings = GenerationTimings.from_metrics(metrics, 3, 1).model_dump()
            self.assertEqual(timings["vision_cache_hits"], expected)
            self.assertEqual(timings["prefill_gpu_started_unix_s"], 123.5)
            self.assertEqual(timings["prefill_finished_unix_s"], 127.5)

    def test_disconnect_cancels_blocked_pre_admission(self):
        worker = worker_stub(queue_size=1)
        worker.requests.put(object())
        observed = Event()
        ended = Event()
        http = SimpleNamespace(headers={})

        async def disconnected():
            return observed.is_set()

        http.is_disconnected = disconnected

        def admit():
            handle = _request_handle.get()
            observed.set()
            try:
                worker._admit(SimpleNamespace(handle=handle, session=None))
            finally:
                ended.set()

        with self.assertRaisesRegex(Exception, "disconnected"):
            asyncio.run(run_with_request_handle(http, worker, admit))
        self.assertTrue(ended.wait(1))
        self.assertFalse(worker._live_requests)
        self.assertEqual(worker.requests.qsize(), 1)

    def test_disconnect_after_enqueue_cannot_bind_a_worker_uid(self):
        worker = worker_stub()
        http = SimpleNamespace(headers={})

        async def disconnected():
            return not worker.requests.empty()

        http.is_disconnected = disconnected

        def admit():
            handle = _request_handle.get()
            return worker._admit(
                SimpleNamespace(handle=handle, session=None, rqueue=handle.rqueue)
            )

        with self.assertRaisesRegex(Exception, "disconnected"):
            asyncio.run(run_with_request_handle(http, worker, admit))
        pending = worker.requests.get_nowait()
        self.assertTrue(pending.handle.cancelled.is_set())
        self.assertFalse(pending.handle.bind(7))
        self.assertIsNone(worker._start_batch_request(pending, None, {}, None))
        self.assertFalse(worker._live_requests)

    def test_worker_exit_releases_queued_admission_and_active_waiter(self):
        worker = worker_stub()
        active = worker.new_request()
        active.bind(9)
        worker._live_requests[active] = None
        pending = worker.new_request()
        request = SimpleNamespace(handle=pending, session=None, rqueue=pending.rqueue)
        worker.requests.put(request)
        active.rqueue.put(GenerationContext(9, 1))
        worker._run_impl = lambda: None
        thread = Thread(target=worker._run)
        thread.start()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(active.rqueue.get(timeout=1), GenerationContext)
        self.assertRegex(str(active.rqueue.get(timeout=1)), "worker exited")
        self.assertRegex(str(pending.rqueue.get(timeout=1)), "worker exited")
        self.assertTrue(worker.requests.empty())
        self.assertFalse(worker._live_requests)

    def test_target_fallback_and_cross_group_prefill_cap(self):
        for option in ("logprobs", "logit_bias", "repetition_penalty",
                       "presence_penalty", "frequency_penalty", "logits_processors"):
            self.assertTrue(requires_target_decoding({option: True}))
        self.assertFalse(requires_target_decoding({"logprobs": False}))
        engine = SimpleNamespace(
            model=SimpleNamespace(supports_nvfp4_kv_cache=True),
            prefill_step_size=4096,
            peer_decoding=True,
        )
        with patch.dict("os.environ", {"QWEN4_MIXED_PREFILL_STEP_SIZE": ""}):
            self.assertEqual(BatchGenerator._prefill_chunk_size(engine, 1), 512)
            self.assertEqual(BatchGenerator._prefill_chunk_size(engine, 2), 256)
            engine.peer_decoding = False
            engine._generation_batch = [1]
            self.assertEqual(BatchGenerator._prefill_chunk_size(engine, 1), 512)
            engine._generation_batch.clear()
            self.assertEqual(BatchGenerator._prefill_chunk_size(engine, 1), 4096)
        engine.peer_decoding = True
        with patch.dict("os.environ", {"QWEN4_MIXED_PREFILL_STEP_SIZE": "1024"}):
            self.assertEqual(BatchGenerator._prefill_chunk_size(engine, 1), 1024)
            engine.prefill_step_size = 384
            self.assertEqual(BatchGenerator._prefill_chunk_size(engine, 1), 384)

    def test_scheduler_steps_live_decode_before_embedding_another_group(self):
        worker = worker_stub()
        worker.model = object()
        worker.draft_model = None
        worker._initialize_model = lambda: None
        worker._batch_key = lambda request: request.name
        first = SimpleNamespace(name="first", raw_inputs={})
        second = SimpleNamespace(name="second", raw_inputs={})
        image = SimpleNamespace(name="image", raw_inputs={"pixel_values": object()})
        queued = iter([([first, second], False), ([image], False), ([], True)])
        worker._collect_pending_requests = lambda **kwargs: next(queued)
        events, engines = [], {}

        def start(request, engine, active, stream, *, vision_yield=None):
            name = request.name
            events.append(("embed", name))
            if name == "image":
                for chunk in (1, 2):
                    events.append(("vision", chunk))
                    self.assertTrue(vision_yield())
                events.append(("vision", 3))
            else:
                self.assertIsNone(vision_yield)
            active[name] = {"rqueue": Queue()}
            engine = SimpleNamespace(key=name, _generation_batch=[1], close=lambda: None)
            engines[name] = engine
            return engine

        def step(engine, active, phase):
            events.append((phase, engine.key))
            if phase == "prefill" and "image" in engines:
                active.clear()

        worker._start_batch_request = start
        worker._step_group_phase = step
        with patch("mlx_vlm.server.generation.wired_limit", return_value=nullcontext()):
            worker._run_impl()
        start_vision = events.index(("embed", "image"))
        self.assertIn(("decode", "first"), events[:start_vision])
        self.assertIn(("decode", "second"), events[:start_vision])
        self.assertEqual(events[start_vision + 1:start_vision + 8], [
            ("vision", 1), ("decode", "first"), ("decode", "second"),
            ("vision", 2), ("decode", "first"), ("decode", "second"),
            ("vision", 3),
        ])
        self.assertTrue(engines["image"].peer_decoding)

    def test_failed_warm_embedding_releases_pick_and_retries_cold(self):
        worker = worker_stub()
        ids = mx.array([[90, 91, 92, 93]])
        warm_pick = {"prefix_len": 3, "warm_cache": [object()], "matched_blocks": []}
        calls = []
        cold_embeddings = mx.zeros((1, 4, 8))
        worker.model = SimpleNamespace(get_cached_prefix_embeddings=lambda: None)
        worker.tokenizer = worker.processor = None
        worker._log_prefill_started = lambda *args, **kwargs: {}
        worker._emit_prompt_progress = lambda *args: None
        worker._make_logits_processors = lambda *args: []

        def embed(raw_inputs, images, apc_semantic_hash, *, prefix_len=0):
            calls.append(("embed", prefix_len))
            if prefix_len:
                raise ValueError("cached media positions do not match")
            return ids, {"inputs_embeds": cold_embeddings}

        def insert(prompts, *, prompt_kwargs, **kwargs):
            calls.append(("insert", prompts))
            self.assertEqual(list(prompt_kwargs[0]), ["inputs_embeds"])
            self.assertIs(prompt_kwargs[0]["inputs_embeds"], cold_embeddings)
            engine.uid_count += 1
            return (0,)

        worker._gpu_embed = embed
        engine = SimpleNamespace(
            apc=SimpleNamespace(is_checkpoint=True, prepare_prefill=lambda *a, **k: None),
            _prefill_chunk_size=lambda _: 256,
            _apc_pick_for=lambda *a, **k: warm_pick,
            _apc_prefix_has_media_tokens=lambda *a: True,
            _release_prefill_pick=lambda pick: calls.append(("release", pick)),
            insert=insert,
        )
        request = QueuedGenerationRequest(
            Queue(), {"input_ids": ids, "pixel_values": mx.zeros((1, 2))},
            4, GenerationArguments(max_tokens=1), apc_semantic_hash=2,
        )
        active = {}
        with (
            patch("mlx_vlm.server.generation._ServerTokenStreamer"),
            patch("mlx_vlm.server.generation.make_streaming_detokenizer"),
        ):
            self.assertIs(worker._start_batch_request(request, engine, active, None), engine)
        self.assertEqual(calls, [
            ("embed", 3), ("release", warm_pick), ("embed", 0), ("insert", [[90, 91, 92, 93]]),
        ])
        self.assertEqual(request.rqueue.get_nowait(), GenerationContext(0, 4))

    def test_warm_media_embeddings_only_embed_suffix_with_full_rope(self):
        ids = mx.array([[90, 91, 92, 93]])
        positions = mx.array([[[0, 1, 1, 2]]] * 3)
        rope_inputs, embeddings = [], []

        def rope(tokens, grid, *_):
            rope_inputs.append((tokens.tolist(), grid))
            return positions, mx.array([[-1]])

        def embed(tokens):
            embeddings.append(tokens.tolist())
            return tokens[..., None]

        model = SimpleNamespace(language_model=SimpleNamespace(
            get_rope_index=rope, model=SimpleNamespace(embed_tokens=embed)
        ))
        output = Model.get_cached_prefix_embeddings(model, ids, 3, image_grid_thw="grid")
        self.assertEqual(embeddings, [[[93]]])
        self.assertEqual(rope_inputs, [([[90, 91, 92, 93]], "grid")])
        self.assertIs(output.position_ids, positions)


class VisionChunkTests(unittest.TestCase):
    def test_vision_scatter_preserves_global_token_order(self):
        embeds = mx.arange(24).reshape(2, 4, 3).astype(mx.float32)
        mask = mx.array([[False, True, False, True], [True, False, False, True]])
        features = mx.array([[31, 32, 33], [41, 42, 43], [51, 52, 53], [61, 62, 63]])
        expected = np.asarray(embeds).copy()
        expected[np.asarray(mask)] = np.asarray(features)
        for supplied_mask in (mask, mx.broadcast_to(mask[..., None], embeds.shape)):
            actual = masked_scatter(embeds, supplied_mask, features, token_count=4)
            np.testing.assert_array_equal(np.asarray(actual), expected)
            self.assertEqual(actual.dtype, embeds.dtype)

        input_ids = mx.where(mask, 101, 1)
        for short_features in (features[:0], features[:3]):
            with self.assertRaisesRegex(ValueError, "tokens: 4, features"):
                Qwen3VLModel.merge_input_ids_with_image_features(
                    short_features, embeds, input_ids, 101, 102, token_count=4
                )

        def vision(*args):
            return features[:3], None

        vision.patch_embed = SimpleNamespace(proj=SimpleNamespace(weight=embeds))
        model = SimpleNamespace(
            config=SimpleNamespace(image_token_index=101, video_token_index=102),
            language_model=SimpleNamespace(model=SimpleNamespace(embed_tokens=lambda _: embeds)),
            vision_tower=vision,
            merge_input_ids_with_image_features=Qwen3VLModel.merge_input_ids_with_image_features,
        )
        for cached in (None, features[:3]):
            with self.subTest(cached=cached is not None):
                with self.assertRaisesRegex(ValueError, "tokens: 4, features 3"):
                    Qwen3VLModel.get_input_embeddings(
                        model, input_ids, pixel_values=embeds, cached_image_features=cached
                    )

    def test_mrope_mixed_media_and_padding(self):
        lm = Qwen35LanguageModel.__new__(Qwen35LanguageModel)
        lm.config = SimpleNamespace(
            vision_config=SimpleNamespace(spatial_merge_size=2),
            image_token_id=101, video_token_id=102, vision_start_token_id=100,
        )
        tokens = mx.array([
            [0, 10, 100, 101, 101, 101, 101, 11, 100, 101, 12],
            [100, 102, 102, 9, 100, 102, 102, 8, 0, 0, 0],
            [0] * 11,
        ])
        positions, deltas = lm.get_rope_index(
            tokens, mx.array([[1, 4, 4], [1, 2, 2]]), mx.array([[2, 2, 4]]),
            tokens != 0,
        )
        np.testing.assert_array_equal(np.asarray(positions[:, 0]), [
            [1, 0, 1, 2, 2, 2, 2, 4, 5, 6, 7],
            [1, 0, 1, 2, 2, 3, 3, 4, 5, 6, 7],
            [1, 0, 1, 2, 3, 2, 3, 4, 5, 6, 7],
        ])
        np.testing.assert_array_equal(np.asarray(positions[:, 1]), [
            [0, 1, 1, 3, 4, 5, 5, 7, 1, 1, 1],
            [0, 1, 1, 3, 4, 5, 5, 7, 1, 1, 1],
            [0, 1, 2, 3, 4, 5, 6, 7, 1, 1, 1],
        ])
        np.testing.assert_array_equal(np.asarray(positions[:, 2]), np.ones((3, 11)))
        self.assertEqual(deltas.tolist(), [[-2], [0], [0]])
        text_positions, text_deltas = lm.get_rope_index(tokens[:, :3])
        self.assertEqual(text_positions.tolist(), [[0, 1, 2]] * 3)
        self.assertEqual(text_deltas.tolist(), [[0]] * 3)

    def test_chunk_boundaries_and_deepstack_match_uninterrupted(self):
        vision = VisionModel(VisionConfig(
            model_type="qwen3_vl", depth=5, hidden_size=32, num_heads=4,
            intermediate_size=40, out_hidden_size=24, patch_size=2,
            num_position_embeddings=16, deepstack_visual_indexes=[1, 3],
        ))
        pixels = mx.arange(16 * 24).reshape(16, 24).astype(mx.float32) / 256
        grid = mx.array([[1, 4, 4]])
        baseline, baseline_features = vision(pixels, grid)
        events = []
        submit = mx.async_eval

        def async_eval(*arrays):
            events.append(("submit", len(arrays)))
            submit(*arrays)

        def decode():
            events.append(("decode",))

        with patch.object(mx, "async_eval", side_effect=async_eval):
            actual, features = vision(pixels, grid, vision_yield=decode, vision_chunk_size=2)
        self.assertEqual(events, [("submit", 2), ("decode",), ("submit", 2), ("decode",)])
        for result, expected in zip([actual, *features], [baseline, *baseline_features]):
            self.assertTrue(mx.array_equal(result, expected).item())


class ImageAccelerationTests(unittest.TestCase):
    @staticmethod
    def image_bytes(*, orientation=1, format="PNG", mode="RGBA", size=(137, 89)):
        width, height = size
        y, x = np.indices((height, width))
        rgb = np.stack(
            ((3 * x + y) % 256, (11 * y + x) % 256, (y + 2 * x) % 256), axis=-1
        )
        image = Image.fromarray(rgb.astype(np.uint8)).convert(mode)
        if mode == "RGBA":
            image.putalpha(Image.fromarray(x.astype(np.uint8)))
        buffer = BytesIO()
        exif = Image.Exif()
        exif[274] = orientation
        image.save(buffer, format=format, exif=exif)
        return buffer.getvalue()

    @unittest.skipUnless(sys.platform == "darwin", "requires ImageIO")
    def test_native_png_preserves_rgb_and_exif_orientation(self):
        payload = self.image_bytes(orientation=7)
        rgba, orientation = macos_image_accel.decode_rgba(payload)
        self.assertEqual(orientation, 7)
        self.assertTrue(rgba.flags.c_contiguous)
        np.testing.assert_array_equal(rgba, np.array(Image.open(BytesIO(payload))))
        self.assertIsNone(macos_image_accel.decode_rgba(self.image_bytes(mode="P")))
        jpeg = self.image_bytes(orientation=6, mode="RGB", format="JPEG")
        pixels, orientation = macos_image_accel.decode_rgba(jpeg)
        self.assertEqual((pixels.shape, orientation), ((89, 137, 4), 6))

    @unittest.skipUnless(sys.platform == "darwin", "requires ImageIO")
    def test_exif_layout_matches_pillow_for_all_orientations(self):
        for orientation in range(1, 9):
            with self.subTest(orientation=orientation):
                encoded = self.image_bytes(orientation=orientation)
                rgba, exif = macos_image_accel.decode_rgba(encoded)
                self.assertEqual(exif, orientation)
                height, width = rgba.shape[:2]
                out_h, out_w, origin, dx, dy = macos_image_accel._exif_layout(
                    width, height, exif
                )
                y, x = np.indices((out_h, out_w))
                transformed = rgba.reshape(-1, 4)[origin + y * dy + x * dx]
                with Image.open(BytesIO(encoded)) as source:
                    np.testing.assert_array_equal(transformed, ImageOps.exif_transpose(source))

    def test_antialiased_bicubic_coefficients_match_pil(self):
        def resize_axis(pixels, dest):
            source = pixels.shape[1]
            start, weights = macos_image_accel._bicubic_axis(source, dest)
            indices = np.minimum(start[:, None] + np.arange(weights.shape[1]), source - 1)
            total = (pixels[:, indices] * weights[None, :, :, None]).sum(axis=2)
            return np.clip((total + (1 << 21)) >> 22, 0, 255).astype(np.uint8)

        for orientation in (1, 7):
            encoded = self.image_bytes(orientation=orientation, mode="RGB")
            with Image.open(BytesIO(encoded)) as image:
                source = ImageOps.exif_transpose(image)
            pixels = np.array(source)
            for h, w in ((48, 80), (160, 224), (128, 40), (89, 137), (7, 5), (64, 96)):
                with self.subTest(orientation=orientation, height=h, width=w):
                    if macos_image_accel._resize_vertical_first(*pixels.shape[:2], h, w):
                        vertical = resize_axis(pixels.swapaxes(0, 1), h).swapaxes(0, 1)
                        actual = resize_axis(vertical, w)
                    else:
                        horizontal = resize_axis(pixels, w)
                        actual = resize_axis(horizontal.swapaxes(0, 1), h).swapaxes(0, 1)
                    expected = source.resize((w, h), Image.Resampling.BICUBIC)
                    np.testing.assert_array_equal(actual, np.array(expected))

    @unittest.skipUnless(sys.platform == "darwin", "requires ImageIO")
    def test_prepare_inputs_caches_content_across_references_and_sizes(self):
        class Tokenizer:
            pad_token = "<pad>"

            def __call__(self, text, **kwargs):
                return {"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}

        processor = Qwen3VLProcessor.__new__(Qwen3VLProcessor)
        processor.tokenizer = Tokenizer()
        processor.image_token = "<|image_pad|>"
        processor.vision_start_token = "<|vision_start|>"
        processor.vision_end_token = "<|vision_end|>"
        processor.image_processor = Qwen3VLImageProcessor()
        payload = self.image_bytes(orientation=6)
        uri = "data:image/png;base64," + base64.b64encode(payload).decode("ascii")
        cache = macos_image_accel._ImageCache(max_entries=1)
        images = []

        def patchify(rgba, orientation, size, patch, merge, temporal, *args, **kwargs):
            images.append((orientation, size))
            grid = (1, size[0] // patch, size[1] // patch)
            return mx.zeros((grid[1] * grid[2], 3 * temporal * patch**2)), grid

        def prepare(image, height):
            return prepare_inputs(
                processor, images=image, prompts=processor.image_token,
                resized_height=height, resized_width=96,
            )["pixel_values"]

        with (
            patch.object(macos_image_accel, "available", return_value=True),
            patch.object(macos_image_accel, "_cache", cache),
            patch.object(macos_image_accel, "patchify_rgba", side_effect=patchify),
            patch.object(macos_image_accel, "decode_rgba", wraps=macos_image_accel.decode_rgba) as decode,
        ):
            cold = prepare(uri, 64)
            self.assertIs(prepare(BytesIO(payload), 64), cold)
            self.assertIsNot(prepare(uri, 96), cold)
            self.assertIsNot(prepare(uri, 64), cold)
            self.assertEqual(decode.call_count, 3)
        self.assertEqual(images, [(6, (64, 96)), (6, (96, 96)), (6, (64, 96))])
        self.assertEqual(cache.nbytes, cold.nbytes)

    @unittest.skipUnless(macos_image_accel.available(), "requires Apple GPU and ImageIO")
    def test_metal_bicubic_and_patch_layout_match_pil(self):
        processor = Qwen3VLImageProcessor(patch_size=8, merge_size=2)
        for orientation, size, dtype in (
            (1, (48, 80), mx.float32),      # Downscale with widened filter
            (2, (96, 144), mx.float32),     # Upscale and mirror
            (3, (64, 144), mx.float32),
            (4, (64, 96), mx.float32),
            (5, (64, 96), mx.float32),
            (6, (144, 48), mx.float32),     # Mixed scaling with 90° rotation
            (7, (64, 96), mx.bfloat16),
            (7, (64, 96), mx.float32),
            (8, (128, 80), mx.float32),
            (1, (64, 96), mx.float32),      # Identity resize
        ):
            with self.subTest(orientation=orientation, size=size, dtype=dtype):
                source_size = (96, 64) if (orientation, size) == (1, (64, 96)) else (137, 89)
                encoded = self.image_bytes(orientation=orientation, size=source_size)
                rgba, exif = macos_image_accel.decode_rgba(encoded)
                actual, grid = macos_image_accel.patchify_rgba(
                    rgba, exif, size, 8, 2, 2, 1 / 255, (0.5,) * 3, (0.5,) * 3, dtype=dtype,
                )
                with Image.open(BytesIO(encoded)) as image:
                    expected = processor(
                        ImageOps.exif_transpose(image).convert("RGB"),
                        resized_height=size[0], resized_width=size[1],
                    )
                np.testing.assert_array_equal(grid, expected["image_grid_thw"][0])
                reference = mx.array(expected["pixel_values"]).astype(dtype).astype(mx.float32)
                np.testing.assert_allclose(
                    np.array(actual.astype(mx.float32)), np.array(reference), atol=2e-7, rtol=0
                )


class SwitchGLUFusionTests(unittest.TestCase):
    def test_sorted_mxfp8_swiglu_dispatch_and_fallback(self):
        layer = SwitchGLU(32, 32, 4).eval()
        layer.gate_proj = layer.gate_proj.to_quantized(32, 8, "mxfp8")
        layer.up_proj = layer.up_proj.to_quantized(32, 8, "mxfp8")
        x = mx.arange(32 * 32, dtype=mx.float32).reshape(32, 32) / 1024
        indices = (mx.arange(64).reshape(32, 2) * 3) % 4

        def fused(x, gate, gate_scales, up, up_scales, **kwargs):
            self.assertIs(gate, layer.gate_proj.weight)
            self.assertIs(up, layer.up_proj.weight)
            self.assertTrue(kwargs["sorted_indices"])
            self.assertEqual((kwargs["group_size"], kwargs["bits"], kwargs["mode"]), (32, 8, "mxfp8"))
            gate_output = mx.gather_qmm(x, gate, gate_scales, transpose=True, **kwargs)
            up_output = mx.gather_qmm(x, up, up_scales, transpose=True, **kwargs)
            return swiglu(gate_output, up_output)

        with patch.object(mx.fast, "gather_qmm_swiglu", None, create=True):
            reference = layer(x, indices)
        with (
            patch.object(mx.fast, "gather_qmm_swiglu", side_effect=fused, create=True) as fused_op,
            patch.dict(os.environ, {"MLX_MXFP8_FUSED_SWIGLU": "1"}),
        ):
            self.assertTrue(mx.array_equal(layer(x, indices), reference).item())
            fused_op.assert_called_once()
            fused_op.reset_mock()
            with patch.dict(os.environ, {"MLX_MXFP8_FUSED_SWIGLU": "0"}):
                self.assertTrue(mx.array_equal(layer(x, indices), reference).item())
            layer(x[:16], indices[:16])
            layer.up_proj.bias = mx.zeros((4, 32))
            layer(x, indices)
            fused_op.assert_not_called()


class AndariumBenchmarkTests(unittest.TestCase):
    def test_metal_capture_limits_128_token_request_to_tokens_11_through_20(self):
        capture = Path(__file__).resolve().parents[3] / "chatgpt" / "metal-capture-server.py"
        if not capture.is_file():
            self.skipTest("requires the Qwen4 benchmark checkout")
        module = runpy.run_path(str(capture))
        events = []
        vision_callback = object()

        def admit(worker, request, batch, active, stream, *, vision_yield):
            self.assertIs(vision_yield, vision_callback)
            active[request.uid] = True

        def step(batch, budgets, positions, thinking_budget_criteria=None):
            count = min(4, budgets[0])
            self.assertGreater(count, 0)
            start = positions[0] + 1
            events.append(("decode", start, start + count - 1))
            return [list(range(start, start + count))]

        def next_batch(batch):
            [tokens] = mtp.MTPBatch.step(
                batch, [128 - batch.position], [batch.position]
            )
            batch.position += len(tokens)

        def start(path):
            events.append(("start",))

        def stop():
            events.append(("stop",))

        active = {}
        with (
            patch.object(BatchGenerator, "remove", lambda *a: None),
            patch.object(ResponseGenerator, "_run", lambda *a: None),
            patch.object(ResponseGenerator, "_start_batch_request", admit),
            patch.object(SpeculativeGenerationBatch, "_next_continuous", next_batch),
            patch.object(mtp.MTPBatch, "step", step),
            patch.object(mx, "synchronize"),
            patch.object(mx.metal, "start_capture", start),
            patch.object(mx.metal, "stop_capture", stop),
            patch("threading.Timer"),
            redirect_stdout(StringIO()),
        ):
            module["arm_metal_capture"](Path("test.gputrace"), "andarium")
            for uid, budget in enumerate((19, 20, 128)):
                args = SimpleNamespace(tenant_id="andarium", max_tokens=budget)
                request = SimpleNamespace(args=args, uid=uid)
                ResponseGenerator._start_batch_request(
                    None, request, None, active, None, vision_yield=vision_callback
                )
            warm_batch = SimpleNamespace(uids=[2], draft_kind="mtp", position=1)
            while warm_batch.position < 128:
                SpeculativeGenerationBatch._next_continuous(warm_batch)
        start_idx, stop_idx = events.index(("start",)), events.index(("stop",))
        self.assertEqual(events[start_idx - 1], ("decode", 10, 10))
        self.assertEqual(events[start_idx + 1:stop_idx], [
            ("decode", 11, 14), ("decode", 15, 18), ("decode", 19, 20)
        ])
        self.assertEqual(events[stop_idx + 1], ("decode", 21, 24))
        self.assertEqual(warm_batch.position, 128)

    def test_output_digest_flags_and_output_budget(self):
        benchmark = Path(__file__).resolve().parents[3] / "chatgpt" / "benchmark.py"
        if not benchmark.is_file():
            self.skipTest("requires the Qwen4 benchmark checkout")
        module = runpy.run_path(str(benchmark))
        output = "Andarium provides an Android execution environment."
        output_digest = hashlib.sha256(output.encode()).hexdigest()

        def run(flags, *, cached_tokens=0, vision_cache_hits=0):
            requests = []

            def urlopen(request, **kwargs):
                payload = json.loads(request.data)
                headers = {key.lower(): value for key, value in request.header_items()}
                requests.append((payload, headers))
                salted = headers["x-apc-tenant"].startswith("qwen4-warmup-")
                warm = len(requests) == 3
                events = [
                    {"choices": [{"delta": {"content": output}}]},
                    {
                        "usage": {
                            "prompt_tokens": 64,
                            "completion_tokens": payload["max_tokens"],
                            "prompt_tokens_details": {
                                "cached_tokens": 63 if warm else (0 if salted else cached_tokens),
                            },
                        },
                        "timings": {
                            "draft_kind": "mtp",
                            "draft_n_accepted": 2,
                            "vision_cache_hits": 0 if salted else vision_cache_hits,
                        },
                    },
                ]
                return BytesIO(b"".join(
                    b"data: " + json.dumps(event).encode() + b"\n" for event in events
                ) + b"data: [DONE]\n")

            stdout, stderr = StringIO(), StringIO()
            code = 0
            with (
                patch.object(sys, "argv", [str(benchmark), *flags]),
                patch("urllib.request.urlopen", side_effect=urlopen),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                try:
                    module["main"]()
                except SystemExit as error:
                    code = error.code
            return code, json.loads(stdout.getvalue() or "{}"), stderr.getvalue(), requests

        self.assertEqual(module["FIXED_OUTPUT_TOKENS"], 128)
        code, _, error, _ = run([])
        self.assertEqual(code, 1)
        self.assertIn(module["ANDARIUM_OUTPUT_SHA256"], error)
        code, reports, _, requests = run(["--skip-output-digest-check", "--print-output"])
        self.assertEqual(code, 0)
        self.assertEqual(set(reports), {"warmup", "uncached"})
        self.assertEqual(reports["uncached"]["output_text"], output)
        self.assertEqual(reports["uncached"]["output_sha256"], output_digest)
        (warmup, warmup_headers), (normal, normal_headers) = requests
        self.assertEqual([warmup["max_tokens"], normal["max_tokens"]], [16, 128])
        self.assertNotEqual(warmup_headers["x-apc-tenant"], normal_headers["x-apc-tenant"])
        self.assertEqual(normal_headers["x-vision-cache"], "bypass")
        warm_content = warmup["messages"][0]["content"]
        normal_content = normal["messages"][0]["content"]
        warmup_text = [item["text"] for item in warm_content if item["type"] == "text"]
        self.assertTrue(any("[SALTWUP-" in text for text in warmup_text))
        self.assertIn("key engineering design trade-offs.", normal_content[1]["text"])

        def pixels(content):
            url = next(item["image_url"]["url"] for item in content if item["type"] == "image_url")
            data = base64.b64decode(url.split(",", 1)[1])
            with Image.open(BytesIO(data)) as image:
                return data, np.asarray(image).copy()

        normal_png, normal_pixels = pixels(normal_content)
        warm_png, warm_pixels = pixels(warm_content)
        fixture = benchmark.parent / "cases" / "andarium" / "screenshot.png"
        self.assertEqual(normal_png, fixture.read_bytes())
        self.assertNotEqual(warm_png, normal_png)
        normal_pixels[0, 0, 0] ^= 1
        np.testing.assert_array_equal(warm_pixels, normal_pixels)

        for mode, pixel in (("L", 24), ("P", 2), ("RGB", (24, 31, 57))):
            with self.subTest(mode=mode):
                image = Image.new(mode, (2, 2), pixel)
                if mode == "P":
                    image.putpalette(list(range(256)) * 3)
                encoded = BytesIO()
                image.save(encoded, format="PNG")
                url = f"data:image/png;base64,{base64.b64encode(encoded.getvalue()).decode()}"
                content = [
                    {"type": "image_url", "image_url": {"url": url}},
                    {"type": "text", "text": "Prompt"},
                ]
                _, salted = pixels(module["salted_content"](content, "test"))
                expected = np.asarray(image).copy()
                expected[(0, 0) if expected.ndim == 2 else (0, 0, 0)] ^= 1
                np.testing.assert_array_equal(salted, expected)

        skip = ["--skip-output-digest-check"]
        self.assertEqual(set(run([*skip, "--warmup-only"])[1]), {"warmup"})
        self.assertEqual(set(run([*skip, "--no-warmup"])[1]), {"uncached"})
        self.assertEqual(set(run([*skip, "--include-apc-warm"])[1]), {"warmup", "uncached", "warm"})
        self.assertEqual(run(skip, cached_tokens=1)[0], 1)
        self.assertEqual(run(skip, vision_cache_hits=1)[0], 1)
        self.assertEqual(run(skip, vision_cache_hits=None)[0], 1)
        self.assertEqual(run(["--expected-output-sha256", output_digest])[0], 0)
        self.assertEqual(run(["--max-tokens", "20"])[0], 2)

    def test_single_request_prefill_utilization(self):
        from datetime import datetime, timezone

        timeline = Path(__file__).resolve().parents[3] / "chatgpt" / "timeline.py"
        if not timeline.is_file():
            self.skipTest("requires the Qwen4 benchmark checkout")
        module = runpy.run_path(str(timeline))
        start = datetime.fromtimestamp(100, timezone.utc)
        phase = ("Uncached", {
            "request_id": "request",
            "prefill_gpu_started_unix_s": 101,
            "prefill_finished_unix_s": 105,
        }, (0, 6, 9))
        tracks = (
            [(1.0, 2.0), (1.5, 2.5), (3.5, 4.5), (7.0, 8.0)],
            [(0.5, 1.5), (3.0, 3.5)],
            [(1.0, 1.0), (3.5, 3.5), (7.0, 7.0)],
        )
        self.assertEqual(module["decode_phase"]([phase]), phase)
        stats = module["prefill_summary"]([phase], tracks, start)
        self.assertAlmostEqual(stats["gpu_span_bubble_pct"], 28.571)
        self.assertAlmostEqual(stats["server_prefill_bubble_pct"], 37.5)
        self.assertAlmostEqual(stats["client_ttft_utilization_pct"], 41.667)
        self.assertEqual(stats["encoder_count"], 2)
        self.assertEqual(stats["command_buffer_count"], 2)
        self.assertEqual(stats["top_inter_interval_gaps"][0]["duration_ms"], 1000)

        jitter_tracks = ([(1.0, 6.1)], *tracks[1:])
        phase[1]["prefill_finished_unix_s"] = 106.03
        stats = module["prefill_summary"]([phase], jitter_tracks, start)
        self.assertAlmostEqual(stats["server_prefill_ms"], 5030)
        self.assertAlmostEqual(stats["client_ttft_utilization_pct"], 83.333)
        phase[1]["prefill_finished_unix_s"] = 106.07
        self.assertIsNone(module["prefill_summary"]([phase], jitter_tracks, start))


class PrefillPLETests(unittest.TestCase):
    def test_prompt_batch_reuses_vision_prefetch_and_cancels_lookahead(self):
        jobs = Queue()
        cancelled_job = Event()
        requests = []
        forwards = []
        scheduled = []

        class TestModel:
            supports_nvfp4_kv_cache = True

            def make_cache(self, **kwargs):
                return [BatchQSANVFP4KVCache([0])]

            def make_ple_prefetcher(self, host_ids, *args, **kwargs):
                requests.append(host_ids.tolist())

                def gather(start, stop, cancelled):
                    jobs.put((start, stop))
                    if start == 6 and cancelled.wait(timeout=5):
                        cancelled_job.set()
                    return host_ids[:, start:stop]

                return gather

            def __call__(self, ids, *, cache, prefetched_ple, **kwargs):
                tokens = ids.tolist()
                forwards.append(tokens)
                if (tokens[0][-1] + 1, tokens[0][-1] + 4) not in scheduled:
                    raise AssertionError("The next PLE lookup was scheduled after model entry")
                if tokens != prefetched_ple.tolist():
                    raise AssertionError("PLE lookup used the wrong chunk")
                values = mx.broadcast_to(
                    ids[:, None, :, None], (ids.shape[0], 1, ids.shape[1], 32)
                )
                append(cache[0], values.astype(mx.float32))
                return SimpleNamespace(logits=mx.zeros((1, 1, 2)))

        model = TestModel()
        engine = SimpleNamespace(
            model=model, _prompt_batch=None, _unprocessed_sequences=[],
            _prefill_chunk_size=lambda _: 3,
        )
        tokens = list(range(10))
        ids, prefetch = BatchGenerator._start_vision_ple_prefetch(
            engine, mx.array([tokens]), None
        )
        try:
            self.assertEqual(jobs.get(timeout=5), (0, 3))
            batch = PromptProcessingBatch(
                model, [1], [ids], [1], mx.zeros((1, len(ids), 8)), {},
                prefill_step_size=3, ple_prefetch=prefetch,
            )
            schedule = prefetch.schedule

            def observe(start, stop):
                scheduled.append((start, stop))
                schedule(start, stop)

            with patch.object(prefetch, "schedule", side_effect=observe):
                self.assertEqual(batch.prompt_step(), 3)
                self.assertEqual(jobs.get(timeout=5), (3, 6))
                self.assertEqual(batch.prompt_step(), 3)
            self.assertEqual(jobs.get(timeout=5), (6, 9))
            self.assertEqual(requests, [[tokens]])
            self.assertEqual(forwards, [[tokens[:3]], [tokens[3:6]]])
            self.assertEqual(batch.prompt_cache[0]._prefill_capacity, len(tokens))
            batch.remove(1)
            self.assertTrue(cancelled_job.wait(timeout=5))
        finally:
            prefetch.close()

    def test_async_mmap_prefetch_matches_warm_ragged_layers(self):
        from concurrent.futures import ThreadPoolExecutor
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import mlx.nn as nn
        import numpy as np

        from mlx_vlm.models.qwen4_exp.language import Qwen4ExpNGramEmbedding
        from mlx_vlm.models.qwen4_exp.ple_fast import (
            make_ple_prefetcher,
            prepare_ple_embeddings,
            resolve_ple_embeddings,
        )
        from mlx_vlm.models.qwen4_exp.ple_storage import OffloadedNGramEmbedding

        config = SimpleNamespace(
            ngram_size=4, heads_per_ngram=2, vocab_size=64, seed=550,
            eos_token_id=2, ngram_vocab_size_base=13,
            make_ngram_vocab_size_divisible_by=16, ple_storage=None,
            split_ngram_parts=7,
        )
        embedding = Qwen4ExpNGramEmbedding(config, 24, 1, 0)
        layer = nn.Module()
        layer.ple = nn.Module()
        layer.ple.ple_embedding = embedding
        ids = np.array([[0, 0, 3, 2] + [9] * 14, [8, 7, 2] + [5] * 14 + [2]])
        padding = (2, 0)

        with TemporaryDirectory() as directory, ThreadPoolExecutor(max_workers=1) as pool:
            table = embedding.ngram_embedding
            for index, shard in enumerate(table.shards):
                weight = shard.weight.astype(mx.bfloat16)
                path = Path(directory) / f"shard-{index}.bin"
                np.asarray(weight.view(mx.uint16)).tofile(path)
                table.shards[index] = OffloadedNGramEmbedding(
                    weight, path,
                    {"shape": weight.shape, "data_offsets": (0, weight.nbytes), "dtype": "BF16"},
                    0,
                )

            history = [[2, 13, 4], [11, 5, 6]]
            warm = ArraysCache(size=4)
            warm[3] = mx.array(history)
            fetch = make_ple_prefetcher(
                [layer], ids, [warm], left_padding=padding, split_rows=True
            )
            reference = [warm.extract(row) for row in range(2)]
            staged = [warm.extract(row) for row in range(2)]
            ranges = [(0, 2), (2, 5), (5, ids.shape[1])]
            future = pool.submit(fetch, *ranges[0])
            for index, (start, stop) in enumerate(ranges):
                prefetched = future.result(timeout=10)
                if index + 1 < len(ranges):
                    future = pool.submit(fetch, *ranges[index + 1])
                for row, pad in enumerate(padding):
                    if stop <= pad:
                        self.assertEqual(prefetched[row], {})
                        continue
                    chunk = mx.array(ids[row : row + 1, max(start, pad) : stop])
                    expected = embedding(chunk, reference[row])
                    with patch(
                        "mlx_vlm.models.qwen4_exp.ple_fast._lookup_shards",
                        side_effect=AssertionError("prefetch fell back to mmap on the caller"),
                    ):
                        prepared = prepare_ple_embeddings(
                            [layer], chunk, [staged[row]], prefetched=prefetched[row]
                        )[0]
                    actual = resolve_ple_embeddings(embedding, chunk, staged[row], prepared)
                    self.assertTrue(mx.array_equal(actual, expected).item())
                    self.assertTrue(mx.array_equal(staged[row][3], reference[row][3]).item())

            self.assertIsNotNone(prefetched[1][0][0][2], "repeated rows should use an inverse gather")
            cancelled = Event()
            cancelled.set()
            self.assertEqual(pool.submit(fetch, 2, 5, cancelled).result(timeout=10), (None, None))


class FP8Tests(unittest.TestCase):
    def test_missing_scale_is_an_error_even_when_no_scale_keys_exist(self):
        config = {"quantization_config": {
            "quant_method": "fp8", "weight_block_size": [128, 128],
        }}
        with self.assertRaisesRegex(ValueError, "Missing FP8 scale.*linear.weight"):
            transform_fp8_weights({"linear.weight": mx.zeros((128, 128), mx.uint8)}, config)


if __name__ == "__main__":
    unittest.main()
