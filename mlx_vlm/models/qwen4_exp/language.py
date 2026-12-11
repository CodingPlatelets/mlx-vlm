from __future__ import annotations

import math
import os
from bisect import bisect_right
from functools import partial
from types import SimpleNamespace
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn

from ...kv_quant import (
    NVFP4_SCHEME,
    kv_quant_scheme_from_env,
    resolve_qsa_indexer_kv_dtype,
)
from ...speculative.cache_state import start_speculative_cache
from ...speculative.ops.linear import (
    _target_verify_embedding_as_linear,
    _target_verify_linear,
    _target_verify_linears,
)
from ..base import LanguageModelOutput
from ..cache import ArraysCache
from ..quantized_verifier import (
    singleton_quantized_linear,
    supports_optimized_affine_head,
)
from ..qwen3_5.language import LanguageModel as Qwen3_5LanguageModel
from ..qwen3_5.language import (
    Qwen3_5Attention,
    Qwen3_5GatedDeltaNet,
    _create_qwen3_5_attention_mask,
    _create_qwen3_5_ssm_mask,
    _extract_row_cache,
    _pad_row_time,
    _qwen3_5_left_padding_info,
    _restore_batch_padding_metadata,
)
from ..qwen3_5.speculative_verifier import Qwen3_5BatchInvariantForward
from ..qwen3_5_moe.language import Qwen3_5MoeSparseMoeBlock
from . import fused_ops, qsa_kernel
from .config import ModelConfig, TextConfig
from .fused_ops import inject as _qwen4_inject
from .ple_fast import make_ple_prefetcher, prepare_ple_embeddings, resolve_ple_embeddings
from .qsa_kernel import _apply_qsa_gate, dispatch_qsa_attention, rank_index_blocks
from .qsa_kv_cache import (
    BatchQSAKVCache,
    QSAKVCache,
    QSANVFP4KVCache,
    QSAQuantizedKVCache as QSAQuantizedKVCache,
)

_fuse_decode_index_blocks = getattr(qsa_kernel, "fuse_decode_index_blocks", None)


def _row_invariant_quantized_projection(linear, x: mx.array) -> mx.array:
    """Use decode-equivalent quantized reductions for each token row."""

    if x.ndim == 3 and x.shape[1] > 1:
        output = singleton_quantized_linear(linear, x)
        if output is not None:
            return output
    return linear(x)


class Qwen4ExpRMSNorm(nn.Module):
    """Qwen4 RMSNorm, whose checkpoint weights are centered at zero."""

    def __init__(self, dim: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.group_size = group_size
        if group_size is not None and dim % group_size:
            raise ValueError(f"{dim=} must be divisible by {group_size=}")
        self.weight = mx.zeros(dim)

    __call__ = fused_ops.centered_rms_norm


class Qwen4ExpRMSNormGated(nn.Module):
    def __init__(self, dim: int, eps: float, activation: str):
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = mx.ones(dim)

    __call__ = fused_ops.gated_rms_norm


class Qwen4ExpGatedDeltaNet(Qwen3_5GatedDeltaNet):
    def __init__(self, config: TextConfig):
        super().__init__(config)
        self.norm = Qwen4ExpRMSNormGated(
            self.head_v_dim,
            eps=config.rms_norm_eps,
            activation=config.output_gate_type or config.hidden_act,
        )

    __call__ = fused_ops.gated_delta_forward

    def _normalize_qk(self, q: mx.array, k: mx.array):
        # Transformers/FLA uses L2 normalization (epsilon after the sum),
        # followed by the usual 1/sqrt(head_dim) query scaling.
        scale = q.shape[-1] ** -0.5
        q = q * mx.rsqrt(mx.sum(mx.square(q), axis=-1, keepdims=True) + 1e-6)
        k = k * mx.rsqrt(mx.sum(mx.square(k), axis=-1, keepdims=True) + 1e-6)
        return q * scale, k

    def _project_gates(self, inputs: mx.array):
        return (
            _row_invariant_quantized_projection(self.in_proj_b, inputs),
            _row_invariant_quantized_projection(self.in_proj_a, inputs),
        )


class Qwen4ExpQSAIndexer(nn.Module):
    """Select compressed key blocks using Qwen Sparse Attention scores."""

    def __init__(self, config: TextConfig, rotary_emb):
        super().__init__()
        self.n_heads = config.indexer_n_heads
        self.kv_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_emb = rotary_emb
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4ExpRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4ExpRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    @staticmethod
    def _default_position_ids(batch: int, start: int | mx.array, length: int):
        steps = mx.arange(length, dtype=mx.int32)
        if isinstance(start, mx.array) and start.ndim > 0:
            return start[:batch, None].astype(mx.int32) + steps[None]
        if isinstance(start, mx.array):
            start = int(start.item())
        return mx.broadcast_to((start + steps)[None], (batch, length))

    def _apply_rope(self, x: mx.array, position_ids: mx.array) -> mx.array:
        # MRoPE's helper applies the same partial rotary transform to both
        # operands, so use a throwaway second operand for indexer-only states.
        rotated, _ = self.rotary_emb.apply_rotary(x, x, position_ids, unsqueeze_dim=1)
        return rotated

    def __call__(
        self,
        hidden_states: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[mx.array]:
        return self.from_projected(
            self.index_qk_proj(hidden_states), cache, position_ids
        )

    def select(
        self,
        hidden_states: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[SimpleNamespace]:
        return self.select_from_projected(
            self.index_qk_proj(hidden_states), cache, position_ids
        )

    def from_projected(
        self,
        qk: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[mx.array]:
        selection = self.select_from_projected(qk, cache, position_ids)
        return None if selection is None else self.build_mask(selection)

    def select_from_projected(
        self,
        qk: mx.array,
        cache: Optional[QSAKVCache],
        position_ids: Optional[mx.array],
    ) -> Optional[SimpleNamespace]:
        batch, seq_len, _ = qk.shape
        past_len = cache.offset if cache is not None else 0
        past_index_len = getattr(cache, "index_offset", past_len)
        if position_ids is None:
            position_ids = self._default_position_ids(batch, past_len, seq_len)

        qk = qk.reshape(batch, seq_len, self.n_heads + self.kv_heads, self.head_dim)
        query = qk[:, :, : self.n_heads]
        raw_keys = qk[:, :, self.n_heads :].squeeze(2)
        if cache is not None:
            raw_keys, full_position_ids = cache.update_indexer(raw_keys, position_ids)
            if cache.index_block_ratio is None:
                cache.index_block_ratio = self.compress_ratio
        else:
            full_position_ids = position_ids

        key_len = raw_keys.shape[1]
        left_padding = getattr(cache, "left_padding", None)
        padding_info = _qwen3_5_left_padding_info(cache, prefer_host=True)
        max_pad = 0 if padding_info is None else padding_info[1]
        row_ends = getattr(cache, "index_row_ends", None)
        if row_ends is None:
            row_ends = (key_len,) * batch
        pads = (0,) * batch if padding_info is None else padding_info[0]
        row_complete = tuple(
            max(0, end - pad) // self.compress_ratio
            for end, pad in zip(row_ends, pads)
        )
        max_complete_blocks = max(row_complete)
        if not isinstance(left_padding, mx.array) or left_padding.ndim == 0:
            left_padding = mx.zeros((batch,), dtype=mx.int32)
        else:
            left_padding = left_padding[:batch].astype(mx.int32)

        query_ends = (
            mx.array(row_ends, dtype=mx.int32)[:, None]
            + mx.arange(1 - seq_len, 1, dtype=mx.int32)[None]
        )
        visible_counts = mx.maximum(query_ends - left_padding[:, None], 0)
        complete_counts = visible_counts // self.compress_ratio
        if max_complete_blocks <= self.block_topk:
            # No pruning is needed. Raw keys are retained so the first later
            # sparse invocation can pool every complete block from the prefix.
            ids = mx.arange(self.block_topk, dtype=mx.int32)
            selected_blocks = mx.where(ids < complete_counts[..., None], ids, -1)
        else:
            query = self.q_layernorm(query).transpose(0, 2, 1, 3)
            query = self._apply_rope(query, position_ids)
            pooled = self._pool_keys(
                cache,
                raw_keys,
                full_position_ids,
                left_padding,
                row_complete,
                max_pad == 0,
            )
            selected_blocks = rank_index_blocks(
                query, pooled, complete_counts, self.block_topk
            )

        return SimpleNamespace(
            selected_blocks=selected_blocks,
            query_ends=query_ends,
            complete_counts=complete_counts,
            left_padding=left_padding,
            key_len=key_len,
        )

    def _pool_keys(
        self,
        cache,
        raw_keys,
        full_position_ids,
        left_padding,
        row_complete,
        zero_padding,
    ):
        batch, key_len, _ = raw_keys.shape
        ratio = self.compress_ratio
        counts = getattr(cache, "index_block_counts", None)
        previous = (
            cache.all_index_block_keys if counts is not None
            else getattr(cache, "index_block_keys", None)
        )
        complete = max(row_complete)
        firsts = (0,) * batch
        if previous is not None and cache.index_block_ratio == ratio:
            if counts is not None:
                firsts = tuple(min(old, new) for old, new in zip(counts, row_complete))
            else:
                firsts = (min(previous.shape[2], complete),) * batch

        width = max(end - start for end, start in zip(row_complete, firsts))
        if width == 0:
            return previous[..., :complete, :]
        if _fuse_decode_index_blocks is not None:
            fused = _fuse_decode_index_blocks(
                cache, raw_keys, full_position_ids, left_padding, firsts, row_complete,
                width, ratio, self.k_layernorm, self.rotary_emb, training=self.training,
            )
            if fused is not None:
                return fused
        starts = None
        if zero_padding and min(firsts) == max(firsts):
            first = firsts[0] * ratio
            end = (firsts[0] + width) * ratio
            raw_keys = raw_keys[:, first:end]
            block_positions = full_position_ids[..., first:end:ratio]
        else:
            starts = left_padding[:, None] + (
                mx.array(firsts, dtype=mx.int32)[:, None] + mx.arange(width)[None]
            ) * ratio
            position_starts = mx.minimum(starts, key_len - 1)
            if full_position_ids.ndim == 3:
                position_starts = mx.broadcast_to(
                    position_starts[None],
                    (full_position_ids.shape[0], *position_starts.shape),
                )
            block_positions = mx.take_along_axis(
                full_position_ids, position_starts, axis=-1
            )

        pooled = fused_ops.index_pool_and_norm(
            self.k_layernorm, raw_keys, starts, width, ratio, training=self.training
        )
        if pooled is None:
            pooled = raw_keys
            if starts is not None:
                indices = mx.minimum(starts[..., None] + mx.arange(ratio), key_len - 1)
                pooled = mx.take_along_axis(raw_keys, indices.reshape(batch, -1, 1), axis=1)
            pooled = pooled.reshape(batch, width, ratio, self.head_dim)
            pooled = mx.mean(pooled.astype(mx.float32), axis=2).astype(raw_keys.dtype)
            pooled = self.k_layernorm(pooled)
        pooled = self._apply_rope(pooled[:, None], block_positions)
        if cache is None:
            return pooled
        if counts is not None:
            return cache.store_index_blocks(pooled, ratio, firsts, row_complete)
        return cache.append_index_blocks(pooled, ratio)

    def build_mask(self, selection: SimpleNamespace) -> mx.array:
        selected_blocks = selection.selected_blocks
        query_ends = selection.query_ends
        complete_counts = selection.complete_counts
        left_padding = selection.left_padding
        key_len = selection.key_len
        batch, seq_len, _ = selected_blocks.shape

        # Scatter the winning blocks directly onto the token axis. Comparing
        # every token against every pick would cost seq_len * key_len *
        # block_topk bytes per prefill step.
        selected_token_indices = (
            left_padding[:, None, None, None]
            + selected_blocks[..., None] * self.compress_ratio
            + mx.arange(self.compress_ratio, dtype=mx.int32)[None, None, None]
        ).reshape(batch, seq_len, -1)
        valid_selected_tokens = (
            (selected_blocks[..., None] >= 0)
            & (selected_blocks[..., None] < complete_counts[..., None, None])
        )
        valid_selected_tokens = mx.broadcast_to(
            valid_selected_tokens, (*selected_blocks.shape, self.compress_ratio)
        ).reshape(batch, seq_len, -1) & (selected_token_indices < key_len)
        selected_token_indices = mx.where(
            valid_selected_tokens, selected_token_indices, key_len
        )
        selected_tokens = mx.put_along_axis(
            mx.zeros((batch, seq_len, key_len + 1), dtype=mx.bool_),
            selected_token_indices,
            valid_selected_tokens,
            axis=-1,
        )[..., :key_len]

        token_indices = mx.arange(key_len)
        tail_starts = left_padding[:, None] + complete_counts * self.compress_ratio
        tail = (token_indices[None, None, :] >= tail_starts[..., None]) & (
            token_indices[None, None, :] < query_ends[..., None]
        )
        causal = (token_indices[None, None, :] >= left_padding[:, None, None]) & (
            token_indices[None, None, :] < query_ends[..., None]
        )
        use_sparse = complete_counts > self.block_topk
        selected_tokens = mx.where(
            use_sparse[..., None], selected_tokens | tail, causal
        )
        return selected_tokens[:, None]


class Qwen4ExpAttention(Qwen3_5Attention):
    def __init__(self, config: TextConfig):
        super().__init__(config)
        self.q_norm = Qwen4ExpRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4ExpRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = Qwen4ExpQSAIndexer(config, self.rotary_emb)

    def _project_qsa(self, x, linears=None):
        projections = (self.q_proj, self.k_proj, self.v_proj, self.indexer.index_qk_proj)
        projected = fused_ops._project_coinputs(
            self, projections, x, decode_only=linears is not None
        )
        if projected is not None:
            return projected
        if linears is not None:
            return linears(projections, x)
        return tuple(linear(x) for linear in projections)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[mx.array] = None,
        cache: Optional[Any] = None,
        position_ids: Optional[mx.array] = None,
        position_embeddings: Optional[tuple[mx.array, mx.array]] = None,
    ) -> mx.array:
        if isinstance(mask, str) and mask not in ("causal", "left_padded_decode"):
            self.indexer.select(x, cache, position_ids)
            return super().__call__(
                x,
                mask=mask,
                cache=cache,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )

        *projected, index_qk = self._project_qsa(x)
        selection = self.indexer.select_from_projected(index_qk, cache, position_ids)
        return self.o_proj(
            self._attend_indexed(
                projected, selection, cache, position_ids, position_embeddings, mask
            )
        )

    def _attend_indexed(
        self, projected, selection, cache, position_ids, position_embeddings, mask
    ):
        batch, length, _ = projected[0].shape
        if cache is None and position_ids is None:
            position_ids = self.indexer._default_position_ids(batch, 0, length)
        causal = mask is None or (
            isinstance(mask, str) and mask in ("causal", "left_padded_decode")
        )
        queries, keys, values, gate, mask = self._prepare_projected_qkv(
            *projected,
            cache,
            position_ids,
            position_embeddings,
            None if causal else mask,
        )

        def build_mask():
            qsa_mask = self.indexer.build_mask(selection)
            if mask is None:
                return qsa_mask
            if mask.dtype == mx.bool_:
                return mask & qsa_mask
            return mask + mx.where(qsa_mask, 0.0, -mx.inf).astype(mask.dtype)

        output = dispatch_qsa_attention(
            queries,
            keys,
            values,
            selection.selected_blocks,
            selection.query_ends,
            cache=cache,
            scale=self.scale,
            block_size=self.indexer.compress_ratio,
            causal=causal,
            mask=None,
            mask_factory=build_mask,
            left_padding=selection.left_padding,
            gate=None,
        )
        # Keep the wide NAX prefill pipeline free of the gate's register pressure.
        output = output.transpose(0, 2, 1, 3)
        return _apply_qsa_gate(output, gate.reshape(output.shape)).reshape(batch, length, -1)


class Qwen4ExpGatedResidual(nn.Module):
    def __init__(self, config: TextConfig, use_combine: bool = True):
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = self.hc_count * self.hidden_size
        self.hc_norm = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.input_mix_weight_down = nn.Linear(
            hc_hidden_size, config.hc_lowrank, bias=False
        )
        self.input_mix_weight_up = nn.Linear(
            config.hc_lowrank, hc_hidden_size, bias=False
        )
        if use_combine:
            self.block_inject_weight = nn.Linear(
                hc_hidden_size, self.hc_count, bias=False
            )

    __call__ = fused_ops.hyper_connection


class Qwen4ExpSparseMoeBlock(Qwen3_5MoeSparseMoeBlock):
    __call__ = fused_ops.sparse_moe_forward


_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(
    unigram_vocab_size: int, ngram_size: int, ple_layer_index: int, seed: int
):
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return mx.array(multipliers, dtype=mx.int64)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start: int, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class ShardedEmbedding(nn.Module):
    """Embedding kept in checkpoint-sized row shards to avoid a 100 GB join."""

    def __init__(self, num_embeddings: int, dims: int, num_shards: int):
        super().__init__()
        if num_shards <= 0 or num_shards > num_embeddings:
            raise ValueError("num_shards must be in [1, num_embeddings]")
        base, remainder = divmod(num_embeddings, num_shards)
        self.shard_sizes = tuple(
            base + (1 if index < remainder else 0) for index in range(num_shards)
        )
        self.shards = [nn.Embedding(size, dims) for size in self.shard_sizes]
        offsets = [0]
        for size in self.shard_sizes:
            offsets.append(offsets[-1] + size)
        self.shard_offsets = tuple(offsets)
        self.dims = dims

    def __call__(self, indices: mx.array) -> mx.array:
        flat = indices.reshape(-1)
        # One tiny host sync avoids scheduling gathers against all 128 giant
        # PLE shards for every token.
        mx.eval(flat)
        host_indices = [int(index) for index in flat.tolist()]
        if not host_indices:
            return self.shards[0](flat).reshape(*indices.shape, self.dims)
        if any(index < 0 or index >= self.shard_offsets[-1] for index in host_indices):
            raise IndexError("embedding index is outside the sharded vocabulary")

        shard_indices = [
            bisect_right(self.shard_offsets, index) - 1 for index in host_indices
        ]
        result = None
        for shard_index in sorted(set(shard_indices)):
            positions_list = [
                position
                for position, current_shard in enumerate(shard_indices)
                if current_shard == shard_index
            ]
            local_indices = [
                host_indices[position] - self.shard_offsets[shard_index]
                for position in positions_list
            ]
            positions = mx.array(positions_list, dtype=mx.int32)
            values = self.shards[shard_index](mx.array(local_indices, dtype=mx.int32))
            if result is None:
                result = mx.zeros((len(host_indices), self.dims), dtype=values.dtype)
            result = result.at[positions].add(values)
        return result.reshape(*indices.shape, self.dims)


class Qwen4ExpNGramEmbedding(nn.Module):
    def __init__(
        self,
        config: TextConfig,
        embedding_dim: int,
        layer_idx: int,
        ple_layer_index: int,
    ):
        super().__init__()
        self.layer_idx = layer_idx
        self.ngram_size = config.ngram_size
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = self.context_len * self.heads_per_ngram
        self.ple_layer_index = ple_layer_index
        self.unigram_vocab_size = config.vocab_size
        self.seed = config.seed
        eos = config.eos_token_id
        self.eos_token_id = eos[0] if isinstance(eos, list) else eos

        head_vocab_sizes = []
        head_offsets = []
        total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(
                config.ngram_vocab_size_base - 1, global_head_idx + 1
            )
            head_vocab_sizes.append(size)
            head_offsets.append(total_vocab_size)
            total_vocab_size += size

        self.layer_multipliers = _build_layer_multipliers(
            self.unigram_vocab_size,
            self.ngram_size,
            ple_layer_index,
            self.seed,
        )
        self.ngram_heads_vocab_sizes = mx.array(head_vocab_sizes, dtype=mx.int64)
        self.ngram_heads_offsets = mx.array(head_offsets, dtype=mx.int64)
        divisor = config.make_ngram_vocab_size_divisible_by
        padded_vocab_size = math.ceil(total_vocab_size / divisor) * divisor
        if config.ple_storage:
            from .ple_storage import QuantizedMMapNGramEmbedding

            manifest = config.ple_storage.get("manifest")
            if not manifest:
                raise ValueError("ple_storage requires a manifest path")
            self.ngram_embedding = QuantizedMMapNGramEmbedding(
                manifest, cache_rows=config.ple_storage.get("cache_rows")
            )
            if self.ngram_embedding.row_count != padded_vocab_size:
                raise ValueError(
                    "external PLE row count does not match model configuration: "
                    f"{self.ngram_embedding.row_count} != {padded_vocab_size}"
                )
            row_width = embedding_dim // self.ngram_heads
            if self.ngram_embedding.row_width != row_width:
                raise ValueError(
                    "external PLE row width does not match model configuration"
                )
        else:
            self.ngram_embedding = ShardedEmbedding(
                padded_vocab_size,
                embedding_dim // self.ngram_heads,
                config.split_ngram_parts,
            )

    def _shift_right_ignore_eos(self, token_ids: mx.array, shift: int):
        if shift == 0:
            return token_ids
        batch, seq_len = token_ids.shape
        positions = mx.arange(seq_len, dtype=mx.int64)
        eos_positions = mx.where(token_ids == self.eos_token_id, positions, -1)
        previous_eos_inclusive = mx.cummax(eos_positions, axis=1)
        previous_eos = mx.concatenate(
            [mx.full((batch, 1), -1, dtype=mx.int64), previous_eos_inclusive[:, :-1]],
            axis=1,
        )
        segment_start = previous_eos + 1
        position_in_segment = positions[None] - segment_start
        source_positions = positions - shift
        gather_positions = mx.broadcast_to(
            mx.maximum(source_positions, 0)[None], (batch, seq_len)
        )
        shifted = mx.take_along_axis(token_ids, gather_positions, axis=1)
        valid = (position_in_segment >= shift) & (source_positions[None] >= 0)
        return mx.where(valid, shifted, self.eos_token_id)

    def __call__(self, input_ids: mx.array, cache: Optional[ArraysCache]):
        input_ids = input_ids.astype(mx.int64)
        batch = input_ids.shape[0]
        if cache is not None and cache[3] is not None:
            previous_context = cache[3]
        else:
            previous_context = mx.full(
                (batch, self.context_len), self.eos_token_id, dtype=mx.int64
            )

        token_history = mx.concatenate([previous_context, input_ids], axis=-1)
        if cache is not None:
            cache.update_window(3, token_history, self.context_len)

        shifted_tokens = [
            self._shift_right_ignore_eos(token_history, shift)
            for shift in range(self.ngram_size)
        ]
        blocks = []
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
            for position in range(1, ngram):
                mixed_ids = mx.bitwise_xor(
                    mixed_ids,
                    shifted_tokens[position] * self.layer_multipliers[position],
                )
            sizes = self.ngram_heads_vocab_sizes[start:end]
            offsets = self.ngram_heads_offsets[start:end]
            ngram_ids = mixed_ids[..., None] % sizes[None, None]
            blocks.append(ngram_ids + offsets[None, None])

        ngram_ids = mx.concatenate(blocks, axis=-1)[:, -input_ids.shape[1] :]
        embeddings = self.ngram_embedding(ngram_ids)
        return embeddings.reshape(*embeddings.shape[:-2], -1)


class Qwen4ExpPLELayer(nn.Module):
    def __init__(self, config: TextConfig, layer_idx: int, ple_layer_index: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        hc_hidden_size = self.hidden_size * self.hc_count
        self.ple_embedding = Qwen4ExpNGramEmbedding(
            config, config.ple_embed_dim, layer_idx, ple_layer_index
        )
        self.key_proj = nn.Linear(config.ple_embed_dim, hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.norm_query = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.norm_conv = Qwen4ExpRMSNorm(
            hc_hidden_size,
            group_size=self.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.conv_dilation = config.ngram_size
        self.short_conv_state_len = (
            config.ple_conv_kernel_size - 1
        ) * self.conv_dilation
        self.conv1d = nn.Conv1d(
            hc_hidden_size,
            hc_hidden_size,
            kernel_size=config.ple_conv_kernel_size,
            dilation=self.conv_dilation,
            groups=hc_hidden_size,
            bias=False,
        )

    def _short_conv(self, x: mx.array, cache: Optional[ArraysCache]):
        batch = x.shape[0]
        if cache is not None and cache[2] is not None:
            state = cache[2]
        else:
            state = mx.zeros(
                (batch, self.short_conv_state_len, x.shape[-1]), dtype=x.dtype
            )
        conv_input = mx.concatenate([state, x], axis=1)
        if cache is not None:
            cache.update_window(2, conv_input, self.short_conv_state_len)
        return nn.silu(self.conv1d(conv_input))

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: Optional[ArraysCache],
        mask: Optional[mx.array],
        ple_embeddings=None,
    ):
        embeddings = resolve_ple_embeddings(
            self.ple_embedding, input_ids, cache, ple_embeddings
        )
        keys = self.norm_key(self.key_proj(embeddings)).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        values = self.value_proj(embeddings)
        queries = self.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], self.hc_count, self.hidden_size
        )
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            self.hidden_size
        )
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated_values = mx.sigmoid(gate) * values[..., None, :]
        gated_values = gated_values.reshape(*hidden_states.shape)
        normed = self.norm_conv(gated_values)
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            gated_values = mx.where(mask[..., None], gated_values, 0)
            normed = mx.where(mask[..., None], normed, 0)
        return gated_values + self._short_conv(normed, cache)


class Qwen4ExpDecoderLayer(nn.Module):
    mlp_class = Qwen4ExpSparseMoeBlock

    def __init__(self, config: TextConfig, layer_idx: int):
        super().__init__()
        self.layer_type = config.layer_types[layer_idx]
        self.is_linear = self.layer_type == "linear_attention"
        if self.is_linear:
            self.linear_attn = Qwen4ExpGatedDeltaNet(config)
        else:
            self.self_attn = Qwen4ExpAttention(config)
        self.mlp = self.mlp_class(config)
        ple_index = (
            config.ple_layer_ids.index(layer_idx + 1)
            if layer_idx + 1 in config.ple_layer_ids
            else None
        )
        if ple_index is not None:
            self.ple = Qwen4ExpPLELayer(config, layer_idx, ple_index)
        self.attn_hyper_connection = Qwen4ExpGatedResidual(config)
        self.mlp_hyper_connection = Qwen4ExpGatedResidual(config)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        mask: Optional[mx.array],
        cache: Optional[Any],
        position_ids: Optional[mx.array],
        ple_embeddings=None,
    ):
        hidden_states, _ = self._forward_hc(
            hidden_states, input_ids, mask, cache, position_ids, ple_embeddings
        )
        return hidden_states

    def _forward_hc(
        self, hidden_states, input_ids, mask, cache, position_ids, ple_embeddings,
        *, normed=None, next_norm=None,
    ):
        if "ple" in self:
            ple = self.ple(
                hidden_states, input_ids, cache, mask, ple_embeddings
            )
            hidden_states, normed = fused_ops.add_and_norm(
                hidden_states, ple, self.attn_hyper_connection.hc_norm, defer_norm=True
            )

        mixed, hyper_input, injection_weights = self.attn_hyper_connection(
            hidden_states, normed=normed
        )
        if self.is_linear:
            branch = self.linear_attn(mixed, mask=mask, cache=cache)
        else:
            branch = self.self_attn(
                mixed, mask=mask, cache=cache, position_ids=position_ids
            )
        hidden_states, normed = fused_ops.inject_and_norm(
            branch, hyper_input, injection_weights, self.mlp_hyper_connection.hc_norm,
            defer_norm=True,
        )

        mixed, hyper_input, injection_weights = self.mlp_hyper_connection(
            hidden_states, normed=normed
        )
        branch = self.mlp(mixed)
        return fused_ops.inject_and_norm(
            branch, hyper_input, injection_weights, next_norm, defer_norm=True
        )


def _next_hc_norm(layers, index, layer_count, final_norm):
    if index + 1 == layer_count:
        return final_norm
    next_layer = layers[index + 1]
    # PLE consumes the already-injected residual before attention normalization.
    return None if "ple" in next_layer else next_layer.attn_hyper_connection.hc_norm


def _create_qwen4_exp_attention_mask(h, cache):
    # The QSA selection already carries each row's padding and causal end.
    # Keep the sparse dispatcher eligible on ragged rows as well as flat rows.
    if isinstance(cache, BatchQSAKVCache):
        return None if h.shape[1] == 1 else "causal"
    return _create_qwen3_5_attention_mask(h, cache)


class Qwen4ExpModel(nn.Module):
    decoder_layer_class = Qwen4ExpDecoderLayer

    def __init__(self, config: TextConfig):
        super().__init__()
        self.args = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            self.decoder_layer_class(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ]
        self.hyper_connection_mixer = Qwen4ExpGatedResidual(config, use_combine=False)
        self.ssm_idx = next(
            (i for i, layer in enumerate(self.layers) if layer.is_linear), 0
        )
        self.fa_idx = next(
            (i for i, layer in enumerate(self.layers) if not layer.is_linear), 0
        )

    def __call__(
        self,
        inputs: mx.array,
        inputs_embeds: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        cache=None,
        position_ids: Optional[mx.array] = None,
        capture_layer_ids=None,
        hidden_sink=None,
        prefetched_ple=None,
        **kwargs,
    ):
        del kwargs
        hidden_states = (
            self.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        )
        if cache is None:
            cache = [None] * len(self.layers)

        # Qwen4's quantized hyper-connections, recurrent state, and MoE routing
        # are batch-shape sensitive. Build every batched prefill cache through
        # singleton-equivalent rows, then merge the caches for batched decode.
        # This covers equal-length and ragged batches with one invariant path.
        fa_cache = cache[self.fa_idx]
        if (
            hidden_states.shape[0] > 1
            and hidden_states.shape[1] > 1
            and hidden_sink is None
            and fa_cache is not None
            and hasattr(fa_cache, "extract")
            and hasattr(fa_cache.__class__, "merge")
            and isinstance(getattr(fa_cache, "offset", None), mx.array)
            and fa_cache.offset.ndim > 0
        ):
            if isinstance(fa_cache, BatchQSAKVCache):
                query_left_padding = [
                    min(max(0, pad - end), hidden_states.shape[1])
                    for pad, end in zip(fa_cache.left_padding_host, fa_cache.row_ends)
                ]
            else:
                query_left_padding = mx.minimum(
                    mx.maximum(-fa_cache.offset, 0), hidden_states.shape[1]
                ).tolist()
            row_outputs = []
            row_caches = [[] for _ in cache]
            batch_offsets = []
            for cache_entry in cache:
                offsets = getattr(cache_entry, "offset", None)
                if (
                    isinstance(offsets, mx.array)
                    and offsets.ndim > 0
                    and offsets.size >= hidden_states.shape[0]
                ):
                    batch_offsets.append(offsets[: hidden_states.shape[0]])
                else:
                    batch_offsets.append(None)

            for row, pad in enumerate(query_left_padding):
                pad = min(max(int(pad), 0), hidden_states.shape[1])
                current_cache = []
                for cache_entry in cache:
                    if cache_entry is None:
                        current_cache.append(None)
                    elif isinstance(cache_entry, BatchQSAKVCache):
                        current_cache.append(cache_entry.extract(row))
                    else:
                        current_cache.append(_extract_row_cache(cache_entry, row))
                if pad == hidden_states.shape[1]:
                    row_outputs.append(mx.zeros_like(hidden_states[row : row + 1]))
                    for index, cache_entry in enumerate(current_cache):
                        layer = self.layers[index]
                        if (
                            isinstance(cache_entry, ArraysCache)
                            and "ple" in layer
                            and cache_entry[3] is None
                        ):
                            embedding = layer.ple.ple_embedding
                            cache_entry[3] = mx.full(
                                (1, embedding.context_len),
                                embedding.eos_token_id,
                                dtype=mx.int64,
                            )
                        row_caches[index].append(cache_entry)
                    continue

                row_position_ids = None
                if position_ids is not None:
                    if position_ids.ndim == 2:
                        row_position_ids = position_ids[row : row + 1, pad:]
                    else:
                        row_position_ids = position_ids[:, row : row + 1, pad:]
                row_mask = mask
                if isinstance(mask, mx.array) and mask.ndim == 2:
                    row_mask = mask[row : row + 1, pad:]
                row_output = self(
                    inputs[row : row + 1, pad:],
                    inputs_embeds=hidden_states[row : row + 1, pad:],
                    mask=row_mask,
                    cache=current_cache,
                    position_ids=row_position_ids,
                    prefetched_ple=(
                        prefetched_ple[row] if isinstance(prefetched_ple, tuple) else None
                    ),
                )
                if pad > 0:
                    row_output = _pad_row_time(row_output, pad, hidden_states.shape[1])
                row_outputs.append(row_output)
                for index, cache_entry in enumerate(current_cache):
                    row_caches[index].append(cache_entry)

            for index, entries in enumerate(row_caches):
                if cache[index] is None:
                    continue
                previous = cache[index]
                if not hasattr(previous.__class__, "merge"):
                    continue
                merged = previous.__class__.merge(entries)
                if isinstance(previous, BatchQSAKVCache):
                    merged.set_prefill_offsets(
                        end - pad + hidden_states.shape[1]
                        for end, pad in zip(previous.row_ends, previous.left_padding_host)
                    )
                    cache[index] = merged
                else:
                    cache[index] = _restore_batch_padding_metadata(
                        merged, batch_offsets[index], hidden_states.shape[1],
                    )
            return mx.concatenate(row_outputs, axis=0)

        hidden_states = mx.tile(hidden_states, (1, 1, self.args.hc_count))
        fa_mask = _create_qwen4_exp_attention_mask(hidden_states, cache[self.fa_idx])
        ssm_mask = _create_qwen3_5_ssm_mask(hidden_states, cache[self.ssm_idx])
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            ssm_mask = mask

        prepared_ple = prepare_ple_embeddings(
            self.layers, inputs, cache,
            prefetched=prefetched_ple if isinstance(prefetched_ple, dict) else None,
        )
        stride = 0
        if (
            inputs.shape[1] > 16
            and not self.training
            and mx.default_device() == mx.gpu
            and mx.metal.is_available()
        ):
            stride = max(0, int(os.environ.get("QWEN4_PREFILL_ASYNC_EVAL_STRIDE", "6")))
        capture = set(capture_layer_ids or [])
        normed = None
        prev_async = None
        layer_count = min(len(self.layers), len(cache))
        for index, (layer, layer_cache) in enumerate(zip(self.layers, cache)):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            next_norm = _next_hc_norm(
                self.layers, index, layer_count, self.hyper_connection_mixer.hc_norm
            )
            hidden_states, normed = layer._forward_hc(
                hidden_states,
                inputs,
                mask=layer_mask,
                cache=layer_cache,
                position_ids=position_ids,
                ple_embeddings=prepared_ple.get(index),
                normed=normed,
                next_norm=next_norm,
            )
            if hidden_sink is not None and index in capture:
                hidden_sink.append(self.hyper_connection_mixer(
                    hidden_states, normed=normed if index + 1 == layer_count else None
                ))
            if stride and (index + 1) % stride == 0 and index + 1 < len(self.layers):
                mx.async_eval(hidden_states, normed)
                if prev_async is not None:
                    mx.eval(*prev_async)
                prev_async = (hidden_states, normed)

        if hidden_sink is not None and capture_layer_ids == []:
            # Native Qwen4 MTP consumes the complete hyper-connection state,
            # before the final 4-stream mixer.  An explicit empty capture list
            # is reserved for that final pre-mixer capture; ordinary layer
            # captures above retain their public, mixed hidden-state contract.
            hidden_sink.append(hidden_states)
        return self.hyper_connection_mixer(hidden_states, normed=normed)


class Qwen4ExpBatchInvariantForward(Qwen3_5BatchInvariantForward):
    """Qwen4 forward path with batch-invariant dense reductions."""

    @staticmethod
    def can_quantized_head(linear):
        return supports_optimized_affine_head(linear)

    # Keep the baseline singleton reduction even when MLX selects a different native GEMV.
    _linear = staticmethod(partial(_target_verify_linear, stable_singleton=True))
    _linears = staticmethod(partial(_target_verify_linears, stable_singleton=True))
    _embedding_as_linear = staticmethod(
        partial(_target_verify_embedding_as_linear, stable_singleton=True)
    )

    def _gated_delta(self, layer, inputs, mask, cache):
        return fused_ops.gated_delta_forward(layer, inputs, mask, cache, self._linears)

    def _feed_forward(self, module, x):
        if not isinstance(module, Qwen4ExpSparseMoeBlock):
            return super()._feed_forward(module, x)
        return fused_ops.sparse_moe_forward(module, x, self._linears, self._switch_glu)

    def _hyper_connection(self, module, hidden_states, *, normed=None):
        return fused_ops.hyper_connection(
            module, hidden_states, self._linears, normed=normed, verify=True
        )

    @staticmethod
    def _inject(branch, hyper_input, injection_weights):
        return _qwen4_inject(branch, hyper_input, injection_weights)

    def _ple(self, module, hidden_states, input_ids, cache, mask, ple_embeddings=None):
        embeddings = resolve_ple_embeddings(
            module.ple_embedding, input_ids, cache, ple_embeddings
        )
        keys = module.norm_key(self._linear(module.key_proj, embeddings)).reshape(
            *hidden_states.shape[:-1], module.hc_count, module.hidden_size
        )
        values = self._linear(module.value_proj, embeddings)
        queries = module.norm_query(hidden_states).reshape(
            *hidden_states.shape[:-1], module.hc_count, module.hidden_size
        )
        gate = mx.sum(keys * queries, axis=-1, keepdims=True) / math.sqrt(
            module.hidden_size
        )
        gate = mx.sign(gate) * mx.sqrt(mx.maximum(mx.abs(gate), 1e-6))
        gated_values = (mx.sigmoid(gate) * values[..., None, :]).reshape(
            *hidden_states.shape
        )
        normed = module.norm_conv(gated_values)
        if mask is not None and isinstance(mask, mx.array) and mask.ndim == 2:
            gated_values = mx.where(mask[..., None], gated_values, 0)
            normed = mx.where(mask[..., None], normed, 0)

        return gated_values + module._short_conv(normed, cache)

    def _qsa_attention(self, attention, hidden_states, cache, position_ids, mask):
        *qkv, projected = attention._project_qsa(hidden_states, self._linears)
        selection = attention.indexer.select_from_projected(
            projected, cache, position_ids
        )
        if (
            isinstance(cache, BatchQSAKVCache)
            and getattr(cache.kv_cache, "_right_padding", None) is None
        ):
            # The verifier supplies only cache-derived causal masks. The
            # indexed kernel applies each row's left padding and causal bound.
            mask = "causal"
        output = attention._attend_indexed(
            qkv, selection, cache, position_ids, None, mask
        )
        return self._linear(attention.o_proj, output)

    def _layer(
        self,
        layer,
        hidden,
        input_ids,
        mask,
        cache,
        position_ids,
        ple_embeddings=None,
    ):
        hidden, _ = self._layer_hc(
            layer, hidden, input_ids, mask, cache, position_ids, ple_embeddings
        )
        return hidden

    def _layer_hc(
        self, layer, hidden, input_ids, mask, cache, position_ids, ple_embeddings,
        *, normed=None, next_norm=None,
    ):
        if "ple" in layer:
            ple = self._ple(
                layer.ple,
                hidden,
                input_ids,
                cache,
                mask,
                ple_embeddings,
            )
            hidden, normed = fused_ops.add_and_norm(
                hidden, ple, layer.attn_hyper_connection.hc_norm, defer_norm=True
            )

        mixed, hyper_input, injection = self._hyper_connection(
            layer.attn_hyper_connection, hidden, normed=normed
        )
        if layer.is_linear:
            branch = self._gated_delta(layer.linear_attn, mixed, mask, cache)
        else:
            branch = self._qsa_attention(
                layer.self_attn,
                mixed,
                cache,
                position_ids,
                mask,
            )
        hidden, normed = fused_ops.inject_and_norm(
            branch, hyper_input, injection, layer.mlp_hyper_connection.hc_norm, defer_norm=True
        )

        mixed, hyper_input, injection = self._hyper_connection(
            layer.mlp_hyper_connection, hidden, normed=normed
        )
        branch = self._feed_forward(layer.mlp, mixed)
        return fused_ops.inject_and_norm(branch, hyper_input, injection, next_norm, defer_norm=True)

    def _model(
        self,
        model,
        inputs,
        cache,
        inputs_embeds,
        position_ids,
    ):
        hidden, _ = self._model_hc(model, inputs, cache, inputs_embeds, position_ids)
        return hidden

    def _model_hc(
        self, model, inputs, cache, inputs_embeds, position_ids, *, final_norm=None,
    ):
        hidden = model.embed_tokens(inputs) if inputs_embeds is None else inputs_embeds
        hidden = mx.tile(hidden, (1, 1, model.args.hc_count))
        if cache is None:
            cache = [None] * len(model.layers)
        fa_mask = _create_qwen3_5_attention_mask(hidden, cache[model.fa_idx])
        ssm_mask = _create_qwen3_5_ssm_mask(hidden, cache[model.ssm_idx])
        prepared_ple = prepare_ple_embeddings(model.layers, inputs, cache)
        stride = fused_ops.async_eval_stride()
        normed = None
        layer_count = min(len(model.layers), len(cache))
        for index, (layer, layer_cache) in enumerate(zip(model.layers, cache)):
            layer_mask = ssm_mask if layer.is_linear else fa_mask
            next_norm = _next_hc_norm(model.layers, index, layer_count, final_norm)
            hidden, normed = self._layer_hc(
                layer,
                hidden,
                inputs,
                layer_mask,
                layer_cache,
                position_ids,
                prepared_ple.get(index),
                normed=normed,
                next_norm=next_norm,
            )
            if stride and (index + 1) % stride == 0:
                mx.async_eval(hidden, normed)
        return hidden, normed

    def __call__(
        self,
        language_model,
        inputs,
        *,
        cache=None,
        inputs_embeds=None,
        position_ids=None,
        skip_logits=False,
    ):
        hidden, normed = self._model_hc(
            language_model.model,
            inputs,
            cache,
            inputs_embeds,
            position_ids,
            final_norm=language_model.model.hyper_connection_mixer.hc_norm,
        )
        logits_hidden = self._hyper_connection(
            language_model.model.hyper_connection_mixer, hidden, normed=normed
        )
        if skip_logits:
            logits = None
        elif language_model.args.tie_word_embeddings:
            logits = self._embedding_as_linear(
                language_model.model.embed_tokens, logits_hidden
            )
        else:
            logits = self._linear(language_model.lm_head, logits_hidden)
        return LanguageModelOutput(
            logits=logits,
            hidden_states=[hidden],
            shared_kv_states={},
        )


_QWEN4_BATCH_INVARIANT_FORWARD = Qwen4ExpBatchInvariantForward()
# Backward-compatible private alias for integrations that inspect the MTP helper.
_QWEN4_EXACT_SPECULATIVE_VERIFIER = _QWEN4_BATCH_INVARIANT_FORWARD


class LanguageModel(Qwen3_5LanguageModel):
    model_class = Qwen4ExpModel
    requires_uniform_batch_acceptance = False

    def __init__(self, args: TextConfig, config: ModelConfig = None):
        nn.Module.__init__(self)
        self.args = args
        self.config = config
        self.model_type = args.model_type
        self.model = self.model_class(args)
        self._position_ids = None
        self._rope_deltas = None
        if not args.tie_word_embeddings:
            self.lm_head = nn.Linear(args.hidden_size, args.vocab_size, bias=False)

    def __call__(self, inputs, inputs_embeds=None, mask=None, cache=None, **kwargs):
        return_hidden = bool(kwargs.get("return_hidden", False))
        if return_hidden and kwargs.get("capture_layer_ids") is None:
            # Force Qwen4ExpModel to capture its final pre-mixer HC state.  The
            # inherited wrapper also appends the mixed output; keep only the
            # first entry so MTP always sees [B, L, hc_count * hidden_size].
            kwargs["capture_layer_ids"] = []
        output = super().__call__(inputs, inputs_embeds, mask, cache, **kwargs)
        if return_hidden and output.hidden_states:
            output.hidden_states = [output.hidden_states[0]]
        return output

    def make_ple_prefetcher(
        self, input_ids, cache=None, *, left_padding=None, split_rows=False
    ):
        return make_ple_prefetcher(
            self.model.layers,
            input_ids,
            cache,
            left_padding=left_padding,
            split_rows=split_rows,
        )

    def _batch_invariant_decode(
        self,
        inputs,
        *,
        cache,
        inputs_embeds=None,
        position_ids=None,
        skip_logits=False,
    ):
        return _QWEN4_BATCH_INVARIANT_FORWARD(
            self,
            inputs,
            cache=cache,
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            skip_logits=skip_logits,
        )

    def _supports_batch_invariant_decode(self):
        if self.args.tie_word_embeddings:
            return not isinstance(self.model.embed_tokens, nn.QuantizedEmbedding)
        return not isinstance(
            self.lm_head, nn.QuantizedLinear
        ) or _QWEN4_BATCH_INVARIANT_FORWARD.can_quantized_head(self.lm_head)

    def _mtp_logits_hidden(self, hidden: mx.array) -> mx.array:
        hc_width = self.args.hc_count * self.args.hidden_size
        if hidden.shape[-1] == hc_width:
            return _QWEN4_BATCH_INVARIANT_FORWARD._hyper_connection(
                self.model.hyper_connection_mixer, hidden
            )
        return hidden

    def speculative_logits_from_hidden(self, hidden: mx.array) -> mx.array:
        hidden = self._mtp_logits_hidden(hidden)
        verifier = _QWEN4_BATCH_INVARIANT_FORWARD
        if self.args.tie_word_embeddings:
            return verifier._embedding_as_linear(self.model.embed_tokens, hidden)
        if isinstance(self.lm_head, nn.Linear):
            return verifier._linear(self.lm_head, hidden)
        return super().speculative_logits_from_hidden(hidden)

    def speculative_argmax_from_hidden(self, hidden: mx.array):
        return super().speculative_argmax_from_hidden(self._mtp_logits_hidden(hidden))

    def speculative_draft_hidden(self, hidden: mx.array) -> mx.array:
        expected = self.args.hc_count * self.args.hidden_size
        if hidden.ndim != 3 or hidden.shape[-1] != expected:
            raise ValueError(
                "Qwen4-Exp MTP expects target hidden shape "
                "[batch, tokens, hc_count * hidden_size]."
            )
        return hidden

    def fused_greedy_decode(
        self,
        inputs: mx.array,
        cache=None,
        logits_processors=None,
        **kwargs,
    ):
        if (
            self.args.tie_word_embeddings
            or not _QWEN4_BATCH_INVARIANT_FORWARD.can_quantized_head(self.lm_head)
            or "bias" in self.lm_head
        ):
            return None

        token_mask = None
        if logits_processors:
            if not self.supports_fused_greedy_logits_processors(logits_processors):
                return None
            token_mask = mx.concatenate(
                [
                    processors[0].prepare_next_token_mask(token)
                    for processors, token in zip(
                        logits_processors, inputs[:, -1].tolist()
                    )
                ],
                axis=0,
            )
            token_mask = _QWEN4_BATCH_INVARIANT_FORWARD.pad_token_mask(
                token_mask, self.lm_head.weight.shape[0]
            )

        output = self(
            inputs,
            cache=cache,
            return_hidden=True,
            skip_logits=True,
            **kwargs,
        )
        hidden = self._mtp_logits_hidden(output.hidden_states[-1])
        sampled = _QWEN4_BATCH_INVARIANT_FORWARD.quantized_argmax(
            self.lm_head, hidden, token_mask=token_mask
        )
        if sampled is not None:
            return sampled
        if token_mask is not None:
            raise RuntimeError("masked fused greedy decode became unsupported")
        return mx.argmax(self.speculative_logits_from_hidden(hidden), axis=-1)

    def _speculative_verify(self, inputs: mx.array, cache, sampler=None):
        batch, length = inputs.shape
        # Queue any lazy prefix-cache writes before the verifier appends to the
        # same backing buffers. This preserves dependency order without adding
        # a host synchronization point.
        backing_arrays = [
            entry.evaluation_state() if hasattr(entry, "evaluation_state") else entry.state
            for entry in cache
        ]
        mx.async_eval(backing_arrays)
        del backing_arrays
        cache_entry = cache[self.model.fa_idx]
        cache_offset = getattr(cache_entry, "offset", 0)
        if isinstance(cache_offset, mx.array) and cache_offset.ndim > 0:
            offsets = cache_offset[:batch].astype(mx.int64)
        else:
            offsets = mx.full((batch,), int(cache_offset), dtype=mx.int64)
        rope_deltas = self._rope_deltas
        if rope_deltas is not None:
            offsets = offsets + rope_deltas[:batch].reshape(-1).astype(mx.int64)
        position_ids = offsets[:, None] + mx.arange(length, dtype=mx.int64)[None]
        if self._position_ids is not None and self._position_ids.ndim == 3:
            position_ids = mx.broadcast_to(position_ids[None], (3, batch, length))
        transaction = start_speculative_cache(cache, inputs.shape[1])
        try:
            output = _QWEN4_BATCH_INVARIANT_FORWARD(
                self,
                inputs,
                cache=cache,
                position_ids=position_ids,
                skip_logits=sampler is None,
            )
            rollback_state = transaction
            hidden = output.hidden_states[-1]
            if sampler is None:
                return hidden, {}, rollback_state
            return hidden, {}, rollback_state, sampler(output.logits)
        except BaseException:
            transaction.abort()
            raise

    def speculative_verify_hidden(self, inputs: mx.array, cache):
        return self._speculative_verify(inputs, cache)

    def speculative_verify_logits(self, inputs: mx.array, cache, sampler):
        return self._speculative_verify(inputs, cache, sampler)

    supports_nvfp4_kv_cache = True

    def configure_qsa_cache(self, kv_quant_scheme, qsa_indexer_kv_dtype):
        self._qsa_kv_quant_scheme = kv_quant_scheme
        self._qsa_indexer_kv_dtype = qsa_indexer_kv_dtype

    def make_cache(self, *, kv_quant_scheme=None, qsa_indexer_kv_dtype=None):
        scheme = (
            kv_quant_scheme
            or getattr(self, "_qsa_kv_quant_scheme", None)
            or kv_quant_scheme_from_env()
        )
        indexer_dtype = resolve_qsa_indexer_kv_dtype(
            qsa_indexer_kv_dtype or getattr(self, "_qsa_indexer_kv_dtype", None)
        )
        qsa_cache = QSANVFP4KVCache if scheme == NVFP4_SCHEME else QSAKVCache
        return [
            ArraysCache(size=4 if "ple" in layer else 2)
            if layer.is_linear
            else qsa_cache(indexer_kv_dtype=indexer_dtype)
            for layer in self.layers
        ]

    @property
    def quant_predicate(self):
        def predicate(path, _module):
            if ".ple.ple_embedding.ngram_embedding.shards." in path:
                # Affine group-64 cannot represent 160-wide PLE rows. Preserve
                # compatible modes such as NVFP4/group-16 and otherwise fall
                # back to affine group-32.
                return {"fallback_group_size": 32}
            if path.endswith("mlp.gate") or path.endswith("shared_expert_gate"):
                return {"group_size": 64, "bits": 8, "mode": "affine"}
            return True

        return predicate
