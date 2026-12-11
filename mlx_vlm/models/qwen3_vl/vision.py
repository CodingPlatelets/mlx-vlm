from functools import partial
from itertools import accumulate
from typing import Callable, Optional

import mlx.core as mx
import mlx.nn as nn

from ..base import ensure_fused_sdpa
from ..rope_utils import rotate_half
from .config import VisionConfig


DEFAULT_VISION_CHUNK_SIZE = 4


def check_array_shape(arr):
    shape = arr.shape

    # Check if the shape has 4 or 5 dimensions
    if len(shape) not in [4, 5]:
        return False

    B, out_channels, kH, KW, t = shape

    if t == 3:
        return True

    # Check if out_channels is the largest, and kH and KW are the same
    if (out_channels >= kH) and (out_channels >= KW) and (kH == KW):
        return True
    else:
        return False


@mx.compile
def _rotary_tables(freqs):
    freqs = mx.concatenate((freqs, freqs), axis=-1)[None, :, None, :]
    return mx.cos(freqs), mx.sin(freqs)


@mx.compile
def _apply_rotary(tensor, cos, sin) -> mx.array:
    return (tensor * cos + rotate_half(tensor) * sin).astype(tensor.dtype)


@partial(mx.compile, shapeless=True)
def _compiled_residual_and_layer_norm(residual, attended, weight, bias, eps):
    hidden_states = residual + attended
    return hidden_states, mx.fast.layer_norm(hidden_states, weight, bias, eps)


def _residual_and_layer_norm(residual, attended, weight, bias, eps):
    if mx.default_device() == mx.gpu:
        return _compiled_residual_and_layer_norm(residual, attended, weight, bias, eps)
    hidden_states = residual + attended
    return hidden_states, mx.fast.layer_norm(hidden_states, weight, bias, eps)


@mx.compile
def apply_rotary_pos_emb_vision(tensor, freqs) -> mx.array:
    return _apply_rotary(tensor, *_rotary_tables(freqs))


@mx.compile
def _dense_tanh_mlp(x, up_weight, up_bias, down_weight, down_bias):
    hidden = nn.gelu_approx(mx.addmm(up_bias, x, up_weight.T))
    return mx.addmm(down_bias, hidden, down_weight.T)


class VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        self.dim = dim
        self.theta = theta

    def __call__(self, seqlen: int) -> mx.array:
        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        seq = mx.arange(seqlen, dtype=inv_freq.dtype)
        freqs = mx.outer(seq, inv_freq)
        return freqs


class PatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        in_channels: int = 3,
        hidden_size: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.hidden_size = hidden_size

        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(
            in_channels,
            hidden_size,
            kernel_size=kernel_size,
            stride=kernel_size,
            bias=True,
        )

    def __call__(self, hidden_states: mx.array) -> mx.array:
        # stride == kernel, so the Conv3d is a matmul over the flattened patch.
        weight = self.proj.weight.moveaxis(4, 1).reshape(self.hidden_size, -1)
        return hidden_states.reshape(-1, weight.shape[1]) @ weight.T + self.proj.bias


class PatchMerger(nn.Module):
    def __init__(self, config: VisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        x = self.norm(
            x.reshape(-1, self.hidden_size) if self.use_postshuffle_norm else x
        ).reshape(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 16) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def __call__(self, x: mx.array, split_indices: list[int], rotary_tables) -> mx.array:
        seq_length = x.shape[0]
        qkv = (
            self.qkv(x).reshape(seq_length, 3, self.num_heads, -1).transpose(1, 0, 2, 3)
        )
        # Both Q and K use the same per-position tables. Rotate their shared
        # view together so each elementwise kernel is launched once per block.
        qk, v = mx.split(qkv, [2])
        q, k = mx.split(_apply_rotary(qk, *rotary_tables), 2)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        splits = [mx.split(tensor, split_indices, axis=2) for tensor in (q, k, v)]

        attn_outputs = []
        for q, k, v in zip(*splits):
            if self.head_dim == 72 and q.shape[2] > 8:
                # MLX supports width 72 in full attention and selects its own
                # NAX padding when appropriate. Avoid the intermediate width 80.
                out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
            else:
                out = ensure_fused_sdpa(q, k, v, self.scale)
            attn_outputs.append(out)

        output = mx.concatenate(attn_outputs, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(seq_length, -1)
        return self.proj(output)


class MLP(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.linear_fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.linear_fc2 = nn.Linear(hidden_dim, dim, bias=True)
        self.act_fn = nn.GELU(approx="tanh")

    def __call__(self, x: mx.array) -> mx.array:
        fc1, fc2, activation = self.linear_fc1, self.linear_fc2, self.act_fn
        # Resolve weights at each call so layers share the compiled graph and
        # quantized projections still dispatch through their own modules.
        if (
            type(fc1) is nn.Linear
            and type(fc2) is nn.Linear
            and "bias" in fc1
            and "bias" in fc2
            and type(activation) is nn.GELU
            and activation._approx in ("tanh", "precise")
        ):
            return _dense_tanh_mlp(x, fc1.weight, fc1.bias, fc2.weight, fc2.bias)
        return fc2(activation(fc1(x)))


class Qwen3VLMoEVisionBlock(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)

        self.attn = Attention(dim=config.hidden_size, num_heads=config.num_heads)
        self.mlp = MLP(dim=config.hidden_size, hidden_dim=config.intermediate_size)

    def __call__(self, hidden_states, split_indices, rotary_tables) -> mx.array:
        attended = self.attn(
            self.norm1(hidden_states),
            split_indices=split_indices,
            rotary_tables=rotary_tables,
        )
        hidden_states, normalized = _residual_and_layer_norm(
            hidden_states, attended, self.norm2.weight, self.norm2.bias, self.norm2.eps
        )
        return hidden_states + self.mlp(normalized)


class VisionModel(nn.Module):
    def __init__(self, config: VisionConfig) -> None:
        super().__init__()
        self.config = config
        self.model_type = config.model_type

        if self.model_type not in [
            "qwen3_vl",
            "qwen3_5",
            "qwen3_5_moe",
            "qwen3_5_vision",
            "qwen3_5_moe_vision",
            "qwen4_exp",
            "qwen4_exp_vision",
            "qwen4",
            "qwen4_vision",
            "qwen4_moe",
            "qwen4_moe_vision",
        ]:
            raise ValueError(f"Unsupported model type: {self.model_type}")

        self.spatial_merge_size = config.spatial_merge_size

        self.patch_embed = PatchEmbed(
            patch_size=config.patch_size,
            temporal_patch_size=config.temporal_patch_size,
            in_channels=config.in_channels,
            hidden_size=config.hidden_size,
        )

        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = VisionRotaryEmbedding(head_dim // 2)

        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )
        self.num_grid_per_side = int(config.num_position_embeddings**0.5)

        self.blocks = [Qwen3VLMoEVisionBlock(config) for _ in range(config.depth)]
        self.merger = PatchMerger(config=config, use_postshuffle_norm=False)

        self.deepstack_visual_indexes = config.deepstack_visual_indexes
        self.deepstack_merger_list = [
            PatchMerger(
                config=config,
                use_postshuffle_norm=True,
            )
            for _ in range(len(config.deepstack_visual_indexes))
        ]

    def rot_pos_emb(self, grid_thw) -> mx.array:
        merge_size = self.spatial_merge_size
        if isinstance(grid_thw, mx.array):
            grid_thw = grid_thw.tolist()

        # Get max grid size for frequency table
        max_hw = max(int(max(height, width)) for _, height, width in grid_thw)
        freq_table = self.rotary_pos_emb(max_hw)  # Shape: (max_hw, dim // 2)

        pos_ids = []

        for num_frames, height, width in grid_thw:
            num_frames, height, width = int(num_frames), int(height), int(width)
            merged_h, merged_w = height // merge_size, width // merge_size

            # Create block indices
            block_rows = mx.arange(merged_h)
            block_cols = mx.arange(merged_w)

            # Create intra-block indices
            intra_row = mx.arange(merge_size)
            intra_col = mx.arange(merge_size)

            # Compute full-resolution positions
            row_idx = (
                block_rows[:, None, None, None] * merge_size
                + intra_row[None, None, :, None]
            )
            col_idx = (
                block_cols[None, :, None, None] * merge_size
                + intra_col[None, None, None, :]
            )

            # Broadcast and flatten
            row_idx = mx.broadcast_to(
                row_idx, (merged_h, merged_w, merge_size, merge_size)
            ).reshape(-1)
            col_idx = mx.broadcast_to(
                col_idx, (merged_h, merged_w, merge_size, merge_size)
            ).reshape(-1)

            # Stack into coordinate pairs
            coords = mx.stack([row_idx, col_idx], axis=-1)

            # Repeat for temporal dimension
            if num_frames > 1:
                coords = mx.tile(coords, (num_frames, 1))

            pos_ids.append(coords)

        # Concatenate all position IDs - shape: (total_tokens, 2)
        pos_ids = mx.concatenate(pos_ids, axis=0)

        # Lookup embeddings: freq_table[h_pos] and freq_table[w_pos]
        # pos_ids[:, 0] = height positions, pos_ids[:, 1] = width positions
        h_embeddings = freq_table[pos_ids[:, 0]]  # (total_tokens, dim // 2)
        w_embeddings = freq_table[pos_ids[:, 1]]  # (total_tokens, dim // 2)

        # Concatenate height and width embeddings
        embeddings = mx.concatenate([h_embeddings, w_embeddings], axis=-1)

        return embeddings

    def fast_pos_embed_interpolate(self, grid_thw):
        grid_thw_list = grid_thw.tolist() if isinstance(grid_thw, mx.array) else grid_thw
        idx_list = [[] for _ in range(4)]
        weight_list = [[] for _ in range(4)]

        for t, h, w in grid_thw_list:
            h = int(h)
            w = int(w)
            t = int(t)

            h_idxs = mx.linspace(0, self.num_grid_per_side - 1, h)
            w_idxs = mx.linspace(0, self.num_grid_per_side - 1, w)

            h_idxs_floor = h_idxs.astype(mx.int32)
            w_idxs_floor = w_idxs.astype(mx.int32)
            h_idxs_ceil = mx.minimum(h_idxs_floor + 1, self.num_grid_per_side - 1)
            w_idxs_ceil = mx.minimum(w_idxs_floor + 1, self.num_grid_per_side - 1)

            dh = h_idxs - h_idxs_floor.astype(mx.float32)
            dw = w_idxs - w_idxs_floor.astype(mx.float32)

            base_h = h_idxs_floor * self.num_grid_per_side
            base_h_ceil = h_idxs_ceil * self.num_grid_per_side

            indices = [
                (base_h[:, None] + w_idxs_floor[None, :]).flatten(),
                (base_h[:, None] + w_idxs_ceil[None, :]).flatten(),
                (base_h_ceil[:, None] + w_idxs_floor[None, :]).flatten(),
                (base_h_ceil[:, None] + w_idxs_ceil[None, :]).flatten(),
            ]

            weights = [
                ((1 - dh)[:, None] * (1 - dw)[None, :]).flatten(),
                ((1 - dh)[:, None] * dw[None, :]).flatten(),
                (dh[:, None] * (1 - dw)[None, :]).flatten(),
                (dh[:, None] * dw[None, :]).flatten(),
            ]

            for i in range(4):
                idx_list[i].append(indices[i])
                weight_list[i].append(weights[i])

        idx_tensor = mx.stack([mx.concatenate(indices) for indices in idx_list])
        # Weight the rows in the dtype they come back in, not in pos_embed.weight.dtype:
        # a quantized pos_embed is an nn.QuantizedEmbedding whose weight is the packed
        # uint32 array, and casting the fractional weights to it truncates them to 0.
        pos_embeds = self.pos_embed(idx_tensor)
        weight_tensor = mx.stack(
            [mx.concatenate(weights) for weights in weight_list]
        ).astype(pos_embeds.dtype)
        pos_embeds = pos_embeds * weight_tensor[:, :, None]
        patch_pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]

        split_sizes = [int(h * w) for t, h, w in grid_thw_list]
        if len(split_sizes) > 1:
            split_indices = list(accumulate(split_sizes[:-1]))
            patch_pos_embeds_split = mx.split(patch_pos_embeds, split_indices, axis=0)
        else:
            patch_pos_embeds_split = [patch_pos_embeds]

        patch_pos_embeds_permute = []
        merge_size = self.config.spatial_merge_size

        for pos_embed, (t, h, w) in zip(patch_pos_embeds_split, grid_thw_list):
            t, h, w = int(t), int(h), int(w)
            feature_dim = pos_embed.shape[-1]
            pos_embed = mx.tile(pos_embed, (t, 1))
            pos_embed = pos_embed.reshape(t, h, w, feature_dim)
            pos_embed = (
                pos_embed.reshape(
                    t,
                    h // merge_size,
                    merge_size,
                    w // merge_size,
                    merge_size,
                    feature_dim,
                )
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(-1, feature_dim)
            )
            patch_pos_embeds_permute.append(pos_embed)

        patch_pos_embeds = mx.concatenate(patch_pos_embeds_permute)
        return patch_pos_embeds

    def __call__(
        self,
        hidden_states: mx.array,
        grid_thw: mx.array,
        *,
        vision_yield: Optional[Callable[[], Optional[bool]]] = None,
        vision_chunk_size: int = DEFAULT_VISION_CHUNK_SIZE,
        **kwargs,
    ) -> tuple[mx.array, list[mx.array]]:
        grid_thw = [tuple(map(int, row)) for row in grid_thw.tolist()]
        frame_sizes = [
            height * width
            for frames, height, width in grid_thw
            for _ in range(frames)
        ]
        split_indices = list(accumulate(frame_sizes[:-1]))
        hidden_states = self.patch_embed(hidden_states)
        pos_embeds = self.fast_pos_embed_interpolate(grid_thw)
        hidden_states = hidden_states + pos_embeds
        rotary_tables = _rotary_tables(self.rot_pos_emb(grid_thw))

        if vision_yield is not None and vision_chunk_size < 1:
            raise ValueError("vision_chunk_size must be positive")
        deepstack_features = []
        depth = len(self.blocks)
        start = 0
        while start < depth:
            stop = (
                depth if vision_yield is None else min(start + vision_chunk_size, depth)
            )
            hidden_states, features = self._run_blocks(
                hidden_states, split_indices, rotary_tables, start, stop
            )
            deepstack_features.extend(features)
            if vision_yield is not None and stop < depth:
                # Submit this slice before letting decode submit its next step.
                mx.async_eval(hidden_states, *features)
                if vision_yield() is False:
                    vision_yield = None
            start = stop

        return self.merger(hidden_states), deepstack_features

    def _run_blocks(self, hidden_states, split_indices, rotary_tables, start, stop):
        deepstack_features = []
        for layer_num in range(start, stop):
            hidden_states = self.blocks[layer_num](
                hidden_states, split_indices, rotary_tables
            )
            if layer_num in self.deepstack_visual_indexes:
                index = self.deepstack_visual_indexes.index(layer_num)
                deepstack_features.append(self.deepstack_merger_list[index](hidden_states))
        return hidden_states, deepstack_features

    def sanitize(self, weights):
        sanitized_weights = {}
        for k, v in weights.items():
            if "position_ids" in k:
                # Remove unused position_ids
                continue
            elif "patch_embed.proj.weight" in k:
                # PyTorch conv2d weight tensors have shape:
                #   [out_channels, in_channels, kH, KW]
                # MLX conv2d expects the weight be of shape:
                #   [out_channels, kH, KW, in_channels]
                if check_array_shape(v):
                    sanitized_weights[k] = v
                else:
                    sanitized_weights[k] = v.transpose(0, 2, 3, 4, 1)
            else:
                sanitized_weights[k] = v

        return sanitized_weights
