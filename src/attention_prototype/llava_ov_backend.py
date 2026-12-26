"""Standalone LLaVA-OneVision-7B adapter for unmodified ProtoKVMemory.

Connects ``llava-hf/llava-onevision-qwen2-7b-ov-hf`` (standard 1D RoPE Qwen2
decoder + SigLIP vision tower with 2x2 bilinear spatial pooling -> 196 visual
tokens/frame on a 14x14 spatial grid) directly to unmodified ``ProtoKVMemory``
without changing ``protokv.py``.

Key parity details verified against ``transformers==4.57.3``:
1. ``LlavaOnevisionModel.get_video_features`` processes every frame
   independently (SigLIP -> MLP projector -> 14x14 bilinear pooling -> 196
   tokens/frame), so per-frame streaming embeddings are bit-identical to
   single-shot full-video encoding.
2. HuggingFace's ``LlavaOnevisionModel.forward`` appends ONE single
   ``image_newline`` embedding at the very end of the video stream (not after
   each frame). Streaming therefore omits ``image_newline`` during per-frame
   ingestion and injects the exact single ``image_newline`` embedding at the
   first token of the question prompt (at ``cursor.next_position``), achieving
   exact Full KV parity with stock ``LlavaOnevisionForConditionalGeneration``.
3. Persistent keys stay pre-RoPE and are rotated on cache materialization using
   the Qwen2 decoder's exact 1D ``rotary_emb`` at ``positions[..., 0]``.
   Visual token positions store ``[pos_1d, row, col]`` so ``ProtoKVMemory``
   simultaneously gets exact 1D temporal ordering in column 0 and exact
   normalized 2D ``(x, y)`` coordinates in ``[0, 1]^2`` for its spatial
   continuity term.
"""
from __future__ import annotations

import hashlib
import math
import time
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torch.nn import functional as F
from transformers import AutoProcessor, LlavaOnevisionForConditionalGeneration
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

from .protokv import ProtoKVMemory, decode_residual_modes
from .qwen_backend import StreamCursor

DEFAULT_LLAVA_OV_MODEL_ID = "llava-hf/llava-onevision-qwen2-7b-ov-hf"
DEFAULT_LLAVA_OV_RAW_TOKEN_CAP = 352_800  # Paper App. C.2: 1800 frames @ 0.5 fps * 196 tok/frame


def tensor_digest(tensor: Tensor) -> str:
    """Deterministic SHA-256 hex digest of a tensor's raw bytes."""
    return hashlib.sha256(
        tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
    ).hexdigest()


def normalized_spatial_grid(
    grid_h: int,
    grid_w: int,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Return row-major normalized (x, y) coordinates in [0, 1]^2 for a grid_h x grid_w frame."""
    if grid_h < 1 or grid_w < 1:
        raise ValueError("Spatial grid dimensions must be positive.")
    rows = torch.arange(grid_h, device=device, dtype=torch.float32)
    cols = torch.arange(grid_w, device=device, dtype=torch.float32)
    yy = rows[:, None].expand(grid_h, grid_w) / float(max(1, grid_h - 1))
    xx = cols[None, :].expand(grid_h, grid_w) / float(max(1, grid_w - 1))
    return torch.stack((xx, yy), dim=-1).reshape(grid_h * grid_w, 2)


@dataclass
class PreparedLlavaVideo:
    """Preprocessed causal video stream for LLaVA-OneVision (1 frame = 1 unit)."""

    prefix_ids: Tensor
    prefix_positions: Tensor
    visual_ids: Tensor
    visual_positions: Tensor
    pixels: Tensor  # [num_frames, C, H, W] float32 on CPU
    grid_hw: tuple[int, int]
    metadata: dict[str, Any]

    @property
    def units(self) -> int:
        return int(self.pixels.shape[0])

    @property
    def tokens_per_unit(self) -> int:
        return int(self.grid_hw[0] * self.grid_hw[1])


class LlavaOnevisionVideoBackend:
    """Frozen eager LLaVA-OneVision-7B adapter compatible with ProtoKVMemory and MemoryState."""

    _BIAS_ATTRIBUTE = "_protokv_log_mass"

    def __init__(
        self,
        model: LlavaOnevisionForConditionalGeneration,
        processor: Any,
        *,
        mass_bias_override: str | None = None,
    ) -> None:
        self._pq_decode_cache: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
        if mass_bias_override not in (None, "log_mass", "split_log_mass", "zero"):
            raise ValueError(
                f"Unsupported mass_bias_override={mass_bias_override!r}; "
                "expected None, 'log_mass', 'split_log_mass', or 'zero'."
            )
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.processor = processor
        self.mass_bias_override = mass_bias_override

        self.text_config = model.config.text_config
        self.vision_config = model.config.vision_config
        self.num_layers = int(self.text_config.num_hidden_layers)
        self.num_kv_heads = int(self.text_config.num_key_value_heads)
        self.num_query_heads = int(self.text_config.num_attention_heads)
        self.head_dim = int(
            getattr(self.text_config, "head_dim", self.text_config.hidden_size // self.num_query_heads)
        )
        layer_types = getattr(self.text_config, "layer_types", None)
        if layer_types is not None and any(t != "full_attention" for t in layer_types):
            raise ValueError("LLaVA-OneVision backend requires full-attention decoder layers.")
        scaling = getattr(self.text_config, "rope_scaling", None) or {}
        rope_type = scaling.get("rope_type", scaling.get("type", "default"))
        if rope_type not in ("default", None):
            raise ValueError(f"Expected standard 1D RoPE, got rope_type={rope_type!r}.")

        vid_tok_id = getattr(model.config, "video_token_id", None)
        if vid_tok_id is None:
            vid_tok_id = getattr(model.config, "video_token_index", None)
        if vid_tok_id is None:
            raise ValueError("Model config does not define video_token_id or video_token_index.")
        self.video_token_id = int(vid_tok_id)
        self.video_token = str(getattr(processor, "video_token", "<video>"))

        image_size = int(self.vision_config.image_size)
        patch_size = int(self.vision_config.patch_size)
        if image_size < patch_size or patch_size < 1:
            raise ValueError("Invalid vision_config image_size / patch_size.")
        patches_hw = image_size // patch_size
        pooled_hw = math.ceil(patches_hw / 2)
        self.grid_hw = (pooled_hw, pooled_hw)
        self.tokens_per_frame = pooled_hw * pooled_hw
        self.feature_dim = 0

        self.model.set_attn_implementation("eager")
        emb_weight = self.model.get_input_embeddings().weight
        self.device = emb_weight.device
        self.dtype = emb_weight.dtype

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_LLAVA_OV_MODEL_ID,
        device: str = "auto",
        dtype: str = "auto",
        cache_dir: str | Path | None = None,
        revision: str | None = None,
        mass_bias_override: str | None = None,
    ) -> "LlavaOnevisionVideoBackend":
        if device == "auto":
            device = (
                "cuda:0" if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        if dtype == "auto":
            dtype = (
                "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported()
                else ("float16" if device.startswith(("cuda", "mps")) else "float32")
            )
        dtypes = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        if dtype not in dtypes:
            raise ValueError(f"Unsupported dtype: {dtype}")
        kwargs: dict[str, Any] = {}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        if revision is not None:
            kwargs["revision"] = revision
        processor = AutoProcessor.from_pretrained(model_id, **kwargs)
        model = LlavaOnevisionForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=dtypes[dtype],
            attn_implementation="eager",
            **kwargs,
        ).to(device)
        return cls(model, processor, mass_bias_override=mass_bias_override)

    def _tokenize(self, text: str) -> Tensor:
        return self.processor.tokenizer(
            text, add_special_tokens=False, return_tensors="pt",
        )["input_ids"].to(self.device)

    @staticmethod
    def _text_positions(length: int, start: int, device: torch.device) -> Tensor:
        """Return [length, 3] integer positions with 1D RoPE index replicated across 3 axes."""
        return torch.arange(start, start + length, device=device, dtype=torch.long).unsqueeze(1).expand(-1, 3).contiguous()

    def _frame_positions(self, start: int, device: torch.device) -> Tensor:
        """Return [tokens_per_frame, 3] positions = [pos_1d, row, col] for one frame."""
        grid_h, grid_w = self.grid_hw
        n = grid_h * grid_w
        pos_1d = torch.arange(start, start + n, device=device, dtype=torch.long)
        rows = torch.arange(grid_h, device=device, dtype=torch.long)[:, None].expand(grid_h, grid_w).reshape(-1)
        cols = torch.arange(grid_w, device=device, dtype=torch.long)[None, :].expand(grid_h, grid_w).reshape(-1)
        return torch.stack((pos_1d, rows, cols), dim=-1)

    @torch.inference_mode()
    def rotate_keys(
        self,
        keys: Tensor,
        positions: Tensor,
        inverse: bool = False,
    ) -> Tensor:
        """Apply (or invert) standard 1D Qwen2 RoPE on [L, H_kv, T, D] at positions[..., 0].

        Runs in float32 and chunks large caches across layers to bound peak VRAM
        while preserving exact numerical fidelity.
        """
        if keys.shape[:-1] + (3,) != positions.shape:
            raise ValueError("Expected one three-column position [pos_1d, row, col] per cached key.")
        if keys.shape[2] == 0:
            return keys.clone()
        if keys.shape[0] > 1 and keys.numel() > getattr(self, "rope_chunk_elements", 8_000_000):
            return torch.cat(
                [self.rotate_keys(keys[i:i + 1], positions[i:i + 1], inverse) for i in range(keys.shape[0])],
                dim=0,
            )
        layers, heads, tokens, dim = keys.shape
        x = keys.float().reshape(layers * heads, tokens, dim)
        pos_1d = positions[..., 0].reshape(layers * heads, tokens).to(device=x.device, dtype=torch.long)
        cos, sin = self.model.model.language_model.rotary_emb(x, pos_1d)
        rotated_half = torch.cat((-x[..., dim // 2:], x[..., :dim // 2]), dim=-1)
        if inverse:
            result = (x * cos - rotated_half * sin) / (cos.square() + sin.square())
        else:
            result = x * cos + rotated_half * sin
        return result.reshape_as(keys).to(keys.dtype)

    def _new_raw_kv(self, cache: DynamicCache, positions: Tensor) -> tuple[Tensor, Tensor]:
        length = int(positions.shape[0])
        keys = torch.stack([cache[i][0][0, :, -length:].clone() for i in range(self.num_layers)])
        values = torch.stack([cache[i][1][0, :, -length:].clone() for i in range(self.num_layers)])
        expanded = positions[None, None].expand(self.num_layers, self.num_kv_heads, -1, -1)
        return self.rotate_keys(keys, expanded, inverse=True), values

    def _apply_mass_bias_override(self, memory: Any, bias: Tensor) -> Tensor:
        """Optionally override ProtoKV prototype mass bias (e.g., Table 2 w/o mass bias b_k=0).

        Inactive prototype slots (mass == 0) always remain -inf so empty slots
        never receive attention.
        """
        override = self.mass_bias_override
        if override is None or not isinstance(memory, ProtoKVMemory):
            return bias
        if override == memory.config.mass_bias_mode:
            return bias
        out = bias.clone()
        near_len = int(memory.num_near)
        k = int(memory.config.prototypes)
        s = int(memory.config.pseudo_tokens)
        if override == "zero":
            far_raw = torch.zeros_like(memory.mass, dtype=torch.float32).masked_fill(memory.mass <= 0, -torch.inf)
        elif override == "split_log_mass":
            far_raw = (memory.mass.float().clamp_min(1) / s).log().masked_fill(memory.mass <= 0, -torch.inf)
        else:
            far_raw = memory.mass.float().clamp_min(1).log().masked_fill(memory.mass <= 0, -torch.inf)
        far_bias = far_raw[:, :, None].expand(memory.banks, k, s).reshape(
            self.num_layers, self.num_kv_heads, k * s,
        )
        out[:, :, near_len:near_len + k * s] = far_bias
        return out

    @torch.no_grad()
    def _materialize_protokv_with_bias(
        self,
        memory: ProtoKVMemory,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Bit-identical incremental PQ residual materialization without modifying protokv.py.

        ``decode_residual_modes(hist[b, k], books[b], ...)`` is a pure function of
        each slot's histogram and frozen codebook. Caching decoded residuals across
        frames and recomputing only slots whose ``(residual_count, generation,
        codebooks_ready, active_residual)`` changed yields bit-identical outputs
        to ``memory.materialize_with_bias()`` while avoiding redundant O(B*K)
        beam searches during 24k (K=2250) streaming.
        """
        cfg = memory.config
        if (
            cfg.residual_mode == "zero"
            or type(memory).materialize_with_bias is not ProtoKVMemory.materialize_with_bias
            or not bool(memory.codebooks_ready.all().item())
        ):
            return memory.materialize_with_bias()

        b, k, s, d = memory.banks, cfg.prototypes, cfg.pseudo_tokens, memory.head_dim
        active_residual = (memory.mass > 0) & (memory.residual_count > 0) & memory.codebooks_ready[:, None]
        entry = self._pq_decode_cache.get(memory)
        if entry is None:
            res_k = torch.zeros((b, k, s, d), device=memory.device, dtype=torch.float32)
            res_v = torch.zeros((b, k, s, d), device=memory.device, dtype=torch.float32)
            dirty = active_residual
            entry = {
                "res_k": res_k,
                "res_v": res_v,
                "prev_rc": torch.full_like(memory.residual_count, -1),
                "prev_gen": torch.full_like(memory.generation, -1),
                "prev_active": torch.zeros_like(active_residual),
            }
            self._pq_decode_cache[memory] = entry
        else:
            res_k = entry["res_k"]
            res_v = entry["res_v"]
            dirty = (
                (memory.residual_count != entry["prev_rc"])
                | (memory.generation != entry["prev_gen"])
                | (active_residual != entry["prev_active"])
            )

        if bool(dirty.any().item()):
            cleared = dirty & (~active_residual)
            if bool(cleared.any().item()):
                res_k[cleared] = 0.0
                res_v[cleared] = 0.0
            recompute = dirty & active_residual
            if bool(recompute.any().item()):
                rec_counts = recompute.sum(-1)
                max_rec = int(rec_counts.max().item())
                rec_banks = torch.where(rec_counts > 0)[0]
                rec_slots = torch.argsort(
                    recompute[rec_banks].long(), dim=-1, descending=True, stable=True,
                )[:, :max_rec]
                valid = recompute[rec_banks[:, None], rec_slots]
                valid_mask = valid[:, :, None, None]
                dec_k = decode_residual_modes(
                    memory.key_histograms[rec_banks[:, None], rec_slots],
                    memory.key_codebooks[rec_banks],
                    s,
                    cfg.beam_size,
                    cfg.smoothing,
                )
                dec_v = decode_residual_modes(
                    memory.value_histograms[rec_banks[:, None], rec_slots],
                    memory.value_codebooks[rec_banks],
                    s,
                    cfg.beam_size,
                    cfg.smoothing,
                )
                # Write ONLY valid dirty slots so untouched slots in the compacted padding keep cached values.
                cur_k = res_k[rec_banks[:, None], rec_slots]
                cur_v = res_v[rec_banks[:, None], rec_slots]
                res_k[rec_banks[:, None], rec_slots] = torch.where(valid_mask, dec_k, cur_k)
                res_v[rec_banks[:, None], rec_slots] = torch.where(valid_mask, dec_v, cur_v)
            entry["prev_rc"].copy_(memory.residual_count)
            entry["prev_gen"].copy_(memory.generation)
            entry["prev_active"].copy_(active_residual)

        far_keys = (res_k + memory.key_centers[:, :, None].float()).reshape(
            memory.num_layers, memory.num_kv_heads, k * s, d,
        ).to(memory.dtype)
        far_values = (res_v + memory.value_centers[:, :, None].float()).reshape_as(far_keys).to(memory.dtype)
        far_positions = memory.source_positions[:, :, None].expand(b, k, s, 3).reshape(
            memory.num_layers, memory.num_kv_heads, k * s, 3,
        ).to(memory.near_positions.dtype)
        if cfg.mass_bias_mode == "split_log_mass":
            bias_raw = (memory.mass.float().clamp_min(1) / s).log().masked_fill(memory.mass <= 0, -torch.inf)
        else:
            bias_raw = memory.mass.float().clamp_min(1).log().masked_fill(memory.mass <= 0, -torch.inf)
        far_bias = bias_raw[:, :, None].expand(b, k, s).reshape(memory.num_layers, memory.num_kv_heads, k * s)
        near_positions = memory.near_positions.expand(memory.num_layers, memory.num_kv_heads, memory.num_near, 3)
        return (
            torch.cat((memory.near_keys, far_keys), dim=2),
            torch.cat((memory.near_values, far_values), dim=2),
            torch.cat((near_positions, far_positions), dim=2),
            torch.cat(
                (torch.zeros((memory.num_layers, memory.num_kv_heads, memory.num_near), device=memory.device), far_bias),
                dim=2,
            ),
        )

    @torch.inference_mode()
    def build_cache(self, memory: Any, cursor: StreamCursor) -> DynamicCache:
        """Materialize disposable [prefix | memory] DynamicCache with per-bank mass bias."""
        if not hasattr(memory, "materialize_with_bias"):
            keys, values, positions = memory.materialize_raw()
            prefix_pos = cursor.prefix_positions[None, None].expand(
                self.num_layers, self.num_kv_heads, -1, -1,
            )
            keys = torch.cat((cursor.prefix_keys, keys), dim=2)
            values = torch.cat((cursor.prefix_values, values), dim=2)
            positions = torch.cat((prefix_pos, positions), dim=2)
            rotated = self.rotate_keys(keys, positions)
            cache = DynamicCache()
            for layer in range(self.num_layers):
                cache.update(rotated[layer].unsqueeze(0), values[layer].unsqueeze(0), layer)
            return cache

        if isinstance(memory, ProtoKVMemory):
            keys, values, positions, bias = self._materialize_protokv_with_bias(memory)
        else:
            keys, values, positions, bias = memory.materialize_with_bias()
        bias = self._apply_mass_bias_override(memory, bias)
        shape = (self.num_layers, self.num_kv_heads, keys.shape[2])
        if keys.shape != shape + (self.head_dim,) or values.shape != keys.shape:
            raise ValueError("ProtoKV keys/values must have shape [layer, KV head, token, dim].")
        if positions.shape != shape + (3,) or bias.shape != shape:
            raise ValueError("ProtoKV positions/bias must match the materialized KV banks.")
        if not torch.is_floating_point(bias) or torch.isnan(bias).any() or torch.isposinf(bias).any():
            raise ValueError("Log-mass must be finite or negative infinity for inactive slots.")
        prefix_pos = cursor.prefix_positions[None, None].expand(
            self.num_layers, self.num_kv_heads, -1, -1,
        )
        keys = torch.cat((cursor.prefix_keys, keys), dim=2)
        values = torch.cat((cursor.prefix_values, values), dim=2)
        positions = torch.cat((prefix_pos, positions), dim=2)
        rotated = self.rotate_keys(keys, positions)
        cache = DynamicCache()
        for layer in range(self.num_layers):
            cache.update(rotated[layer].unsqueeze(0), values[layer].unsqueeze(0), layer)
        prefix_bias = bias.new_zeros((self.num_layers, self.num_kv_heads, prefix_pos.shape[2]))
        setattr(cache, self._BIAS_ATTRIBUTE, torch.cat((prefix_bias, bias), dim=2))
        return cache

    @torch.inference_mode()
    def build_ingest_cache(self, memory: Any, cursor: StreamCursor) -> DynamicCache:
        """Materialize ingestion cache (near-only if ingest_mode=='near', else full ProtoKV)."""
        if (
            getattr(getattr(memory, "config", None), "ingest_mode", "protokv") == "near"
            and hasattr(memory, "materialize_near")
        ):
            keys, values, positions = memory.materialize_near()
            shape = (self.num_layers, self.num_kv_heads, keys.shape[2])
            if keys.shape != shape + (self.head_dim,) or values.shape != keys.shape or positions.shape != shape + (3,):
                raise ValueError("Near-only ingestion keys/values/positions have unexpected shapes.")
            prefix_pos = cursor.prefix_positions[None, None].expand(
                self.num_layers, self.num_kv_heads, -1, -1,
            )
            keys = torch.cat((cursor.prefix_keys, keys), dim=2)
            values = torch.cat((cursor.prefix_values, values), dim=2)
            positions = torch.cat((prefix_pos, positions), dim=2)
            rotated = self.rotate_keys(keys, positions)
            cache = DynamicCache()
            for layer in range(self.num_layers):
                cache.update(rotated[layer].unsqueeze(0), values[layer].unsqueeze(0), layer)
            return cache
        return self.build_cache(memory, cursor)

    def _attention_mask_with_mass(
        self,
        mask: Tensor | None,
        bank_bias: Tensor,
        query_length: int,
        key_length: int,
        hidden: Tensor,
    ) -> Tensor:
        """Preserve causality and expand each KV head's mass bias across its GQA group."""
        if mask is None:
            past_length = key_length - query_length
            queries = torch.arange(query_length, device=hidden.device) + past_length
            keys = torch.arange(key_length, device=hidden.device)
            mask = hidden.new_full((1, 1, query_length, key_length), torch.finfo(hidden.dtype).min)
            mask.masked_fill_(keys[None, :] <= queries[:, None], 0.0)
        if mask.ndim != 4 or mask.shape[-1] < key_length or not torch.is_floating_point(mask):
            raise ValueError("Expected Qwen2's four-dimensional additive causal attention mask.")
        if mask.shape[1] not in (1, self.num_query_heads):
            raise ValueError("Unexpected query-head dimension in the causal mask.")
        if self.num_query_heads % self.num_kv_heads:
            raise ValueError("Query heads must divide into equal GQA groups.")
        expanded = bank_bias.to(device=mask.device, dtype=mask.dtype).repeat_interleave(
            self.num_query_heads // self.num_kv_heads, dim=0,
        )
        padding = expanded.new_zeros((self.num_query_heads, mask.shape[-1] - expanded.shape[-1]))
        expanded = torch.cat((expanded, padding), dim=-1)
        return mask + expanded[None, :, None, :]

    @torch.inference_mode()
    def _forward(
        self,
        input_ids: Tensor | None,
        positions: Tensor,
        cache: DynamicCache | None = None,
        output_attentions: bool = False,
        *,
        inputs_embeds: Tensor | None = None,
        **extra_inputs: Tensor,
    ) -> Any:
        """Run one causal decoder forward pass with explicit 1D RoPE and optional mass bias."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids or inputs_embeds.")
        past_length = 0 if cache is None else cache.get_seq_length()
        query_length = int(inputs_embeds.shape[1] if inputs_embeds is not None else input_ids.shape[1])
        if query_length == 0:
            raise ValueError("Cannot forward an empty token sequence.")
        if positions.shape != (query_length, 3):
            raise ValueError(f"Expected positions shape ({query_length}, 3), got {tuple(positions.shape)}.")

        # Inject the exact trailing LLaVA-OneVision ``image_newline`` embedding
        # when the question prompt starts with the single ``<video>`` placeholder.
        if (
            inputs_embeds is None
            and input_ids is not None
            and "pixel_values_videos" not in extra_inputs
            and query_length > 1
            and int(input_ids[0, 0].item()) == self.video_token_id
        ):
            embeds = self.model.get_input_embeddings()(input_ids).clone()
            embeds[0, 0] = self.model.model.image_newline.to(device=embeds.device, dtype=embeds.dtype)
            input_ids = None
            inputs_embeds = embeds

        pos_1d = positions[:, 0].unsqueeze(0).to(device=self.device, dtype=torch.long)
        cache_pos = torch.arange(past_length, past_length + query_length, device=self.device, dtype=torch.long)
        attn_mask = torch.ones((1, past_length + query_length), device=self.device, dtype=torch.long)

        def _run_model() -> Any:
            return self.model(
                input_ids=input_ids,
                inputs_embeds=inputs_embeds,
                position_ids=pos_1d,
                cache_position=cache_pos,
                attention_mask=attn_mask,
                past_key_values=cache,
                use_cache=True,
                output_attentions=output_attentions,
                return_dict=True,
                **extra_inputs,
            )

        bias = getattr(cache, self._BIAS_ATTRIBUTE, None)
        if bias is None:
            return _run_model()

        if bias.ndim != 3 or bias.shape[:2] != (self.num_layers, self.num_kv_heads) or bias.shape[2] > past_length:
            raise ValueError("Cache log-mass does not match its layer/head/token dimensions.")
        if torch.isnan(bias).any() or torch.isposinf(bias).any():
            raise ValueError("Cache log-mass contains NaN or positive infinity.")
        if self.model.config._attn_implementation != "eager":
            raise ValueError("ProtoKV mass-bias adapter requires eager decoder attention.")

        key_length = past_length + query_length
        handles = []

        def hook_for(layer_index: int):
            def add_bias(module, args, kwargs):
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                if hidden is None:
                    raise ValueError("Decoder attention did not provide hidden states.")
                if len(args) > 1:
                    raise ValueError("Unexpected positional decoder-attention arguments.")
                kwargs = dict(kwargs)
                kwargs["attention_mask"] = self._attention_mask_with_mass(
                    kwargs.get("attention_mask"),
                    bias[layer_index],
                    query_length,
                    key_length,
                    hidden,
                )
                return args, kwargs
            return add_bias

        try:
            for index, layer in enumerate(self.model.model.language_model.layers):
                handles.append(layer.self_attn.register_forward_pre_hook(hook_for(index), with_kwargs=True))
            output = _run_model()
            if output.past_key_values is not None:
                setattr(output.past_key_values, self._BIAS_ATTRIBUTE, bias)
            return output
        finally:
            for handle in handles:
                handle.remove()

    def _prefix_text(self) -> str:
        messages = [{"role": "user", "content": [{"type": "video"}]}]
        template = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False,
        )
        if self.video_token not in template:
            raise ValueError(f"Video token {self.video_token!r} missing from chat template: {template!r}")
        return template.split(self.video_token, 1)[0]

    def question_input_text(self, question: str) -> str:
        """Return exact post-video prompt text including the single trailing video newline token."""
        return f"{self.video_token}\n{question}<|im_end|><|im_start|>assistant\n"

    @torch.inference_mode()
    def prepare_video(
        self,
        paths: Sequence[str | Path],
        timestamps: Sequence[float],
        *,
        raw_token_cap: int = DEFAULT_LLAVA_OV_RAW_TOKEN_CAP,
        sample_fps: float | None = 0.5,
        preprocess_chunk_size: int = 64,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
    ) -> PreparedLlavaVideo:
        """Causally preprocess video frames into exact 196-tok/frame LLaVA-OV tensors.

        The question is completely excluded. Frames are resized/normalized in
        bounded chunks via ``processor.video_processor`` (bit-identical to full
        batch preprocessing) so long 30-minute streams avoid open-file limits.
        """
        del min_pixels, max_pixels  # Fixed SigLIP 384x384 input; accepted for interface parity.
        if not paths or len(paths) != len(timestamps):
            raise ValueError("Expected one timestamp per input frame.")
        ts_list = [float(t) for t in timestamps]
        if any(not math.isfinite(t) for t in ts_list) or any(b <= a for a, b in zip(ts_list, ts_list[1:])):
            raise ValueError("Frame timestamps must be finite and strictly increasing.")
        if raw_token_cap < 1:
            raise ValueError("raw_token_cap must be positive.")
        if preprocess_chunk_size < 1:
            raise ValueError("preprocess_chunk_size must be positive.")

        per_frame = self.tokens_per_frame
        max_frames = raw_token_cap // per_frame
        if max_frames < 1:
            raise ValueError(f"A single frame ({per_frame} tokens) exceeds raw_token_cap={raw_token_cap}.")

        chosen = list(range(len(paths)))
        if len(chosen) > max_frames:
            chosen = np.linspace(0, len(paths) - 1, max_frames).round().astype(int).tolist()
        sampled_times = [ts_list[i] for i in chosen]

        pixel_chunks: list[Tensor] = []
        for start_i in range(0, len(chosen), preprocess_chunk_size):
            batch_indices = chosen[start_i:start_i + preprocess_chunk_size]
            pil_frames: list[Image.Image] = []
            for idx in batch_indices:
                with Image.open(paths[idx]) as source:
                    pil_frames.append(source.convert("RGB").copy())
            vp_out = self.processor.video_processor(pil_frames, return_tensors="pt")
            pv = vp_out["pixel_values_videos"]
            if pv.ndim == 5:
                pv = pv[0]
            if pv.ndim != 4 or pv.shape[0] != len(pil_frames):
                raise ValueError(f"Unexpected pixel_values_videos shape: {tuple(vp_out['pixel_values_videos'].shape)}")
            pixel_chunks.append(pv.contiguous().cpu())
        pixels = torch.cat(pixel_chunks, dim=0)  # [T, C, H, W]

        fps = (
            (len(chosen) - 1) / (sampled_times[-1] - sampled_times[0])
            if len(chosen) > 1 else (float(sample_fps) if sample_fps else 0.5)
        )
        if sample_fps is not None:
            if not math.isfinite(sample_fps) or sample_fps <= 0:
                raise ValueError("sample_fps must be positive and finite.")
            fps = float(sample_fps) * len(chosen) / len(paths)

        prefix_text = self._prefix_text()
        prefix_ids = self.processor.tokenizer(
            prefix_text, add_special_tokens=False, return_tensors="pt",
        )["input_ids"].cpu()
        prefix_len = int(prefix_ids.shape[1])
        prefix_positions = self._text_positions(prefix_len, 0, torch.device("cpu"))

        num_frames = int(pixels.shape[0])
        num_visual = num_frames * per_frame
        if num_visual > raw_token_cap:
            raise ValueError(f"Visual tokens {num_visual} exceeded raw_token_cap {raw_token_cap}.")
        visual_ids = torch.full((1, num_visual), self.video_token_id, dtype=torch.long)

        frame_pos_list = [
            self._frame_positions(prefix_len + f * per_frame, torch.device("cpu"))
            for f in range(num_frames)
        ]
        visual_positions = torch.cat(frame_pos_list, dim=0)

        full_ids = torch.cat((prefix_ids, visual_ids), dim=1)
        full_positions = torch.cat((prefix_positions, visual_positions), dim=0)

        metadata = {
            "input_frames": len(paths),
            "used_frames": num_frames,
            "padding_frames": 0,
            "selected_frame_indices": chosen,
            "sampled_timestamps_seconds": sampled_times,
            "effective_fps": float(fps),
            "grid_hw": list(self.grid_hw),
            "tokens_per_frame": per_frame,
            "raw_visual_tokens": num_visual,
            "raw_visual_token_cap": int(raw_token_cap),
            "input_ids_sha256": tensor_digest(full_ids),
            "position_ids_sha256": tensor_digest(full_positions),
            "pixel_values_sha256": tensor_digest(pixels),
            "preprocessing": (
                "LLaVA-OneVision native video frames (1 frame = 1 unit, 14x14 pooled = 196 tok/frame); "
                "source frames selected causally; question excluded."
            ),
        }
        return PreparedLlavaVideo(
            prefix_ids=prefix_ids,
            prefix_positions=prefix_positions,
            visual_ids=visual_ids,
            visual_positions=visual_positions,
            pixels=pixels,
            grid_hw=self.grid_hw,
            metadata=metadata,
        )

    @torch.inference_mode()
    def start_video(self, video: PreparedLlavaVideo) -> StreamCursor:
        """Encode the constant-size chat prefix into a reusable StreamCursor."""
        ids = video.prefix_ids.to(self.device)
        positions = video.prefix_positions.to(self.device)
        out = self._forward(ids, positions)
        keys, values = self._new_raw_kv(out.past_key_values, positions)
        return StreamCursor(keys, values, positions.clone(), int(positions[:, 0].max()) + 1)

    @torch.inference_mode()
    def ingest_unit(
        self,
        video: PreparedLlavaVideo,
        index: int,
        memory: Any,
        cursor: StreamCursor,
    ) -> dict[str, Any]:
        """Encode and append one video frame (196 visual tokens) into memory."""
        if not 0 <= index < video.units:
            raise IndexError(index)
        tokens = video.tokens_per_unit
        start, end = index * tokens, (index + 1) * tokens
        positions = video.visual_positions[start:end].to(self.device)
        frame_pixels = video.pixels[index:index + 1].unsqueeze(0).to(device=self.device, dtype=self.dtype)

        video_features = self.model.model.get_video_features(
            frame_pixels,
            vision_feature_layer=self.model.config.vision_feature_layer,
            vision_feature_select_strategy=self.model.config.vision_feature_select_strategy,
        ).to(device=self.device, dtype=self.dtype)
        if video_features.shape[:2] != (1, tokens):
            raise ValueError(
                f"Expected get_video_features shape (1, {tokens}, D), got {tuple(video_features.shape)}."
            )

        if hasattr(memory, "begin_frame"):
            memory.begin_frame(index + 1)

        out = self._forward(
            None,
            positions,
            self.build_ingest_cache(memory, cursor),
            inputs_embeds=video_features,
        )
        keys, values = self._new_raw_kv(out.past_key_values, positions)
        visual = torch.ones(tokens, device=self.device, dtype=torch.bool)
        if isinstance(memory, ProtoKVMemory):
            spatial = normalized_spatial_grid(video.grid_hw[0], video.grid_hw[1], device=self.device)
            memory.append(keys, values, positions, visual, spatial=spatial)
        else:
            memory.append(keys, values, positions, visual)
        cursor.next_position = max(cursor.next_position, int(positions[:, 0].max()) + 1)
        return {
            "unit": index,
            "visual_tokens": tokens,
            "next_position": cursor.next_position,
        }

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def evaluate_question(
        self,
        memory: Any,
        cursor: StreamCursor,
        question: str,
        answer: str | None = None,
        max_new_tokens: int = 16,
        repetition_penalty: float = 1.0,
        include_timing: bool = False,
    ) -> dict[str, Any]:
        """Read-only question evaluation on a disposable cache (never mutates memory or cursor)."""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative.")
        if (
            isinstance(repetition_penalty, bool)
            or not isinstance(repetition_penalty, (int, float))
            or not math.isfinite(repetition_penalty)
            or repetition_penalty <= 0
        ):
            raise ValueError("repetition_penalty must be a finite positive number.")
        repetition_penalty = float(repetition_penalty)
        if answer is not None:
            answer_ids = self._tokenize(answer)
            if answer_ids.shape[1] == 0:
                raise ValueError("Teacher answers must contain at least one token.")
        else:
            answer_ids = None

        result: dict[str, Any] = {"prediction": "", "nll": None, "generated_ids": []}
        timing: dict[str, Any] = {
            "generated_tokens": 0,
            "query_cache_build_seconds": 0.0,
            "prompt_prefill_seconds": 0.0,
            "ttft_seconds": 0.0,
            "decode_seconds": 0.0,
            "e2e_latency_seconds": 0.0,
            "nll_eval_seconds": 0.0,
        }
        prompt = None
        prompt_length = 0
        if max_new_tokens:
            self._synchronize()
            t_query_start = time.perf_counter()
            prompt = self._tokenize(self.question_input_text(question))
            prompt_length = int(prompt.shape[1])
            positions = self._text_positions(prompt_length, cursor.next_position, self.device)
            self._synchronize()
            t_cache_start = time.perf_counter()
            cache = self.build_cache(memory, cursor)
            self._synchronize()
            query_cache_build_seconds = time.perf_counter() - t_cache_start
            t_prefill_start = time.perf_counter()
            out = self._forward(prompt, positions, cache)
            next_position = cursor.next_position + prompt_length
            eos = self.model.generation_config.eos_token_id
            eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
            logits_proc = (
                RepetitionPenaltyLogitsProcessor(repetition_penalty)
                if repetition_penalty != 1.0 else None
            )
            seen_ids = prompt.clone() if logits_proc is not None else None
            ttft_seconds = 0.0
            prompt_prefill_seconds = 0.0
            for index in range(max_new_tokens):
                if logits_proc is not None:
                    scores = logits_proc(seen_ids, out.logits[:, -1].float())
                    token = scores.argmax(-1, keepdim=True)
                else:
                    token = out.logits[:, -1].argmax(-1, keepdim=True)
                token_id = int(token.item())
                if index == 0:
                    self._synchronize()
                    now = time.perf_counter()
                    ttft_seconds = now - t_query_start
                    prompt_prefill_seconds = now - t_prefill_start
                if token_id in eos_ids:
                    break
                result["generated_ids"].append(token_id)
                if index + 1 < max_new_tokens:
                    if seen_ids is not None:
                        seen_ids = torch.cat((seen_ids, token), dim=1)
                    step_pos = self._text_positions(1, next_position, self.device)
                    out = self._forward(token, step_pos, out.past_key_values)
                    next_position += 1
            result["prediction"] = self.processor.tokenizer.decode(
                result["generated_ids"], skip_special_tokens=True,
            ).strip()
            self._synchronize()
            e2e_latency_seconds = time.perf_counter() - t_query_start
            timing["generated_tokens"] = len(result["generated_ids"])
            timing["query_cache_build_seconds"] = query_cache_build_seconds
            timing["prompt_prefill_seconds"] = prompt_prefill_seconds
            timing["ttft_seconds"] = ttft_seconds
            timing["decode_seconds"] = max(0.0, e2e_latency_seconds - ttft_seconds)
            timing["e2e_latency_seconds"] = e2e_latency_seconds

        if answer_ids is not None:
            self._synchronize()
            t_nll_start = time.perf_counter()
            if prompt is None:
                prompt = self._tokenize(self.question_input_text(question))
                prompt_length = int(prompt.shape[1])
            teacher_ids = torch.cat((prompt, answer_ids), dim=1)
            positions = self._text_positions(teacher_ids.shape[1], cursor.next_position, self.device)
            teacher = self._forward(teacher_ids, positions, self.build_cache(memory, cursor))
            logits = teacher.logits[0, prompt_length - 1:-1].float()
            result["nll"] = float(F.cross_entropy(logits, answer_ids[0]))
            self._synchronize()
            timing["nll_eval_seconds"] = time.perf_counter() - t_nll_start

        if include_timing:
            result.update(timing)
        return result

    @torch.inference_mode()
    def verify_full_kv_parity(
        self,
        paths: Sequence[str | Path],
        timestamps: Sequence[float],
        question: str,
        *,
        max_new_tokens: int = 8,
    ) -> dict[str, Any]:
        """Verify streamed Full KV matches stock HuggingFace forward() and model.generate()."""
        from .memory import MemoryConfig, MemoryState

        prepared = self.prepare_video(paths, timestamps, sample_fps=0.5)
        cursor = self.start_video(prepared)
        full_mem = MemoryState(
            MemoryConfig(near_tokens=prepared.visual_ids.shape[1] + 16, prototypes=0),
            self.num_layers,
            self.num_kv_heads,
            self.head_dim,
            feature_dim=0,
            device=self.device,
            dtype=self.dtype,
        )
        for u in range(prepared.units):
            self.ingest_unit(prepared, u, full_mem, cursor)
            full_mem.compress()

        reconstructed = self.build_cache(full_mem, cursor)
        prompt_ids = self._tokenize(self.question_input_text(question))
        prompt_pos = self._text_positions(int(prompt_ids.shape[1]), cursor.next_position, self.device)
        streamed_prefill = self._forward(prompt_ids, prompt_pos, reconstructed)
        streamed_eval = self.evaluate_question(
            full_mem, cursor, question, max_new_tokens=max_new_tokens, repetition_penalty=1.0,
        )

        # Stock single-shot HuggingFace forward & generate on identical pixels/prompt.
        full_input_ids = torch.cat(
            (prepared.prefix_ids.to(self.device), prepared.visual_ids.to(self.device), prompt_ids),
            dim=1,
        )
        pv_videos = prepared.pixels.unsqueeze(0).to(device=self.device, dtype=self.dtype)
        attn_mask = torch.ones_like(full_input_ids)
        hf_out = self.model(
            input_ids=full_input_ids,
            pixel_values_videos=pv_videos,
            attention_mask=attn_mask,
            use_cache=True,
            return_dict=True,
        )
        max_kv_diff = 0.0
        for layer_idx in range(self.num_layers):
            s_k, s_v = streamed_prefill.past_key_values[layer_idx]
            h_k, h_v = hf_out.past_key_values[layer_idx]
            max_kv_diff = max(
                max_kv_diff,
                float((s_k.float() - h_k.float()).abs().max().item()),
                float((s_v.float() - h_v.float()).abs().max().item()),
            )
        max_last_logits_diff = float(
            (streamed_prefill.logits[:, -1].float() - hf_out.logits[:, -1].float()).abs().max().item()
        )
        hf_gen = self.model.generate(
            input_ids=full_input_ids,
            pixel_values_videos=pv_videos,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
        hf_new_ids = hf_gen[0, full_input_ids.shape[1]:].tolist()
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        hf_trimmed: list[int] = []
        for tid in hf_new_ids:
            if int(tid) in eos_ids:
                break
            hf_trimmed.append(int(tid))
        hf_pred = self.processor.tokenizer.decode(hf_trimmed, skip_special_tokens=True).strip()

        return {
            "num_frames": prepared.units,
            "tokens_per_frame": prepared.tokens_per_unit,
            "total_visual_tokens": int(prepared.visual_ids.shape[1]),
            "max_kv_diff": max_kv_diff,
            "max_last_logits_diff": max_last_logits_diff,
            "generated_ids_exact_match": streamed_eval["generated_ids"] == hf_trimmed,
            "streamed_generated_ids": streamed_eval["generated_ids"],
            "hf_generated_ids": hf_trimmed,
            "streamed_prediction": streamed_eval["prediction"],
            "hf_prediction": hf_pred,
        }
