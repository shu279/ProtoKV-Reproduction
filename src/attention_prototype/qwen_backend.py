"""Frozen Qwen2.5-VL frame-stream backend for the assignment experiment.

Frames are independent images in one open user turn, not native Qwen video
chunks. Keys in persistent memory are *pre-RoPE*. On each forward pass they
are rotated at their saved three-dimensional positions, including a separate
representative position for every layer/KV-head prototype.

This research implementation deliberately uses eager attention to expose
weights. It does not claim FlashAttention-compatible performance.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import torch
from PIL import Image
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

if TYPE_CHECKING:
    from .memory import MemoryState


@dataclass
class StreamCursor:
    """Exact, constant-size prompt state and next *logical* RoPE position."""

    prefix_keys: torch.Tensor
    prefix_values: torch.Tensor
    prefix_positions: torch.Tensor
    next_position: int

    def clone(self) -> "StreamCursor":
        return StreamCursor(
            self.prefix_keys.clone(), self.prefix_values.clone(),
            self.prefix_positions.clone(), self.next_position,
        )

    def storage_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (
            self.prefix_keys, self.prefix_values, self.prefix_positions,
        ))


class QwenBackend:
    """One frozen model on one device; independent cursors share its weights."""

    def __init__(
        self, model: Qwen2_5_VLForConditionalGeneration, processor: Any,
        selected_layers: Sequence[int] | None = None,
        selected_heads: Sequence[int] | None = None,
    ) -> None:
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.processor = processor
        self.text_config = model.config.text_config
        self.num_layers = self.text_config.num_hidden_layers
        self.num_kv_heads = self.text_config.num_key_value_heads
        self.num_query_heads = self.text_config.num_attention_heads
        self.head_dim = self.text_config.hidden_size // self.num_query_heads
        if any(t != "full_attention" for t in self.text_config.layer_types):
            raise ValueError("The minimal backend requires full-attention decoder layers.")
        scaling = self.text_config.rope_scaling or {}
        if scaling.get("rope_type", scaling.get("type", "default")) not in ("default", "mrope"):
            raise ValueError("Only fixed-frequency multimodal RoPE is supported.")
        self.mrope_section = list(scaling["mrope_section"])
        self.selected_layers = self._indices(
            selected_layers, self.num_layers, [self.num_layers // 4, 3 * self.num_layers // 4],
        )
        self.selected_heads = self._indices(
            selected_heads, self.num_query_heads, [0, self.num_query_heads // 2],
        )
        self.feature_dim = len(self.selected_layers) * len(self.selected_heads)
        # We use all layers' returned cache and selected query-head attention.
        self.model.set_attn_implementation("eager")
        self.device = self.model.get_input_embeddings().weight.device
        self.dtype = self.model.get_input_embeddings().weight.dtype

    @staticmethod
    def _indices(given: Sequence[int] | None, size: int, defaults: list[int]) -> list[int]:
        indices = sorted(set(defaults if given is None else given))
        if not indices or any(i < 0 or i >= size for i in indices):
            raise ValueError(f"Indices must be nonempty and lie in [0, {size}).")
        return indices

    @classmethod
    def from_pretrained(
        cls, model_id: str, device: str = "auto", dtype: str = "auto",
        min_pixels: int = 4 * 28 * 28, max_pixels: int = 64 * 28 * 28,
        cache_dir: str | Path | None = None,
        selected_layers: Sequence[int] | None = None,
        selected_heads: Sequence[int] | None = None,
        revision: str | None = None,
    ) -> "QwenBackend":
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu"
            )
        if dtype == "auto":
            dtype = "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported() else (
                "float16" if device.startswith(("cuda", "mps")) else "float32"
            )
        dtypes = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        if dtype not in dtypes:
            raise ValueError(f"Unsupported dtype: {dtype}")
        if min_pixels <= 0 or max_pixels < min_pixels:
            raise ValueError("Expected 0 < min_pixels <= max_pixels.")
        kwargs = {"cache_dir": str(cache_dir) if cache_dir is not None else None}
        if revision is not None:
            kwargs["revision"] = revision
        processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=min_pixels, max_pixels=max_pixels, **kwargs,
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=dtypes[dtype], attn_implementation="eager", **kwargs,
        ).to(device)
        return cls(model, processor, selected_layers, selected_heads)

    def _tokenize(self, text: str) -> torch.Tensor:
        return self.processor.tokenizer(
            text, add_special_tokens=False, return_tensors="pt",
        )["input_ids"].to(self.device)

    @staticmethod
    def _text_positions(length: int, start: int, device: torch.device) -> torch.Tensor:
        return torch.arange(start, start + length, device=device).unsqueeze(1).expand(-1, 3)

    @torch.inference_mode()
    def rotate_keys(
        self, keys: torch.Tensor, positions: torch.Tensor, inverse: bool = False,
    ) -> torch.Tensor:
        """Rotate [layer, KV head, token, dim] at [layer, head, token, 3].

        Floating-point inverse includes the RoPE amplitude factor. Calculating
        in float32 avoids repeatedly doing prototype rotations in low precision.
        """
        if keys.shape[:-1] + (3,) != positions.shape:
            raise ValueError("Expected one three-axis position per cached key.")
        if keys.shape[2] == 0:
            return keys.clone()
        # mRoPE builds separate cosine/sine tensors for all three position
        # axes. At the 49,920-token raw ceiling, rotating every layer together
        # would allocate many GB of temporary float32 tensors. Layers are
        # independent, so process large caches one layer at a time.
        if keys.shape[0] > 1 and keys.numel() > getattr(self, "rope_chunk_elements", 8_000_000):
            return torch.cat([self.rotate_keys(keys[i:i + 1], positions[i:i + 1], inverse)
                              for i in range(keys.shape[0])], dim=0)
        layers, heads, tokens, dim = keys.shape
        x = keys.float().reshape(layers * heads, tokens, dim)
        pos = positions.reshape(layers * heads, tokens, 3).permute(2, 0, 1)
        cos, sin = self.model.model.language_model.rotary_emb(x, pos)
        sections = self.mrope_section * 2
        cos = torch.cat([part[i % 3] for i, part in enumerate(cos.split(sections, -1))], -1)
        sin = torch.cat([part[i % 3] for i, part in enumerate(sin.split(sections, -1))], -1)
        rotated_half = torch.cat((-x[..., dim // 2:], x[..., :dim // 2]), dim=-1)
        if inverse:
            result = (x * cos - rotated_half * sin) / (cos.square() + sin.square())
        else:
            result = x * cos + rotated_half * sin
        return result.reshape_as(keys).to(keys.dtype)

    @torch.inference_mode()
    def _forward(
        self, input_ids: torch.Tensor, positions: torch.Tensor,
        cache: DynamicCache | None = None, output_attentions: bool = False,
        **image_inputs: torch.Tensor,
    ) -> Any:
        """Physical causal-mask indices are independent of logical RoPE ids."""
        past_length = 0 if cache is None else cache.get_seq_length()
        length = input_ids.shape[1]
        if length == 0:
            raise ValueError("Cannot forward an empty token sequence.")
        return self.model(
            input_ids=input_ids,
            position_ids=positions.transpose(0, 1).unsqueeze(1),
            cache_position=torch.arange(past_length, past_length + length, device=self.device),
            attention_mask=torch.ones(1, past_length + length, device=self.device, dtype=torch.long),
            past_key_values=cache,
            use_cache=True, output_attentions=output_attentions, return_dict=True,
            **image_inputs,
        )

    def _new_raw_kv(self, cache: DynamicCache, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = len(positions)
        keys = torch.stack([cache[i][0][0, :, -length:].clone() for i in range(self.num_layers)])
        values = torch.stack([cache[i][1][0, :, -length:].clone() for i in range(self.num_layers)])
        expanded = positions[None, None].expand(self.num_layers, self.num_kv_heads, -1, -1)
        return self.rotate_keys(keys, expanded, inverse=True), values

    @torch.inference_mode()
    def start(self) -> StreamCursor:
        text = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nWatch the following video frames in order.\n"
        )
        ids = self._tokenize(text)
        positions = self._text_positions(ids.shape[1], 0, self.device)
        out = self._forward(ids, positions)
        keys, values = self._new_raw_kv(out.past_key_values, positions)
        return StreamCursor(keys, values, positions.clone(), int(positions.max()) + 1)

    @torch.inference_mode()
    def build_cache(self, memory: "MemoryState", cursor: StreamCursor) -> DynamicCache:
        """Materialize disposable prefix + prototypes + near cache tensors."""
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

    @torch.no_grad()
    def ingest(self, frame_path: str | Path, memory: "MemoryState", cursor: StreamCursor) -> dict[str, Any]:
        """Read one frame, collect causal visual-query attention, append KV.

        Only queries from visual tokens contribute to history. Each new token
        is observed only by strictly subsequent visual queries, excluding self
        attention. No question, answer or event label is accepted by this API.
        The caller must invoke memory.compress() after this method.
        """
        with Image.open(frame_path) as source:
            image = source.convert("RGB")
            inputs = self.processor(
                text=["<|vision_start|><|image_pad|><|vision_end|>\n"],
                images=[image], return_tensors="pt",
            )
        ids = inputs["input_ids"].to(self.device)
        image_inputs = {
            name: inputs[name].to(self.device)
            for name in ("pixel_values", "image_grid_thw")
        }
        local_positions, _ = self.model.model.get_rope_index(
            ids, image_grid_thw=image_inputs["image_grid_thw"],
            attention_mask=torch.ones_like(ids),
        )
        positions = local_positions[:, 0].transpose(0, 1) + cursor.next_position
        visual = ids[0] == self.model.config.image_token_id
        query_indices = visual.nonzero(as_tuple=True)[0]
        if not query_indices.numel():
            raise ValueError("The processor produced no visual tokens.")
        cache = self.build_cache(memory, cursor)
        past_length = cache.get_seq_length()
        old_near_length = memory.near_keys.shape[2]
        near_start = past_length - old_near_length
        out = self._forward(ids, positions, cache, output_attentions=True, **image_inputs)
        if out.attentions is None or any(out.attentions[l] is None for l in self.selected_layers):
            raise RuntimeError("Attention extraction failed; eager attention is required.")
        current_length = ids.shape[1]
        observed = query_indices[:, None] > torch.arange(current_length, device=self.device)[None, :]
        past_sums, new_sums = [], []
        for layer in self.selected_layers:
            attn = out.attentions[layer][0]
            for head in self.selected_heads:
                rows = attn[head, query_indices].float()
                past_sums.append(rows[:, near_start:past_length].sum(0))
                new_sums.append((rows[:, past_length:] * observed).sum(0))
        old_sums = torch.stack(past_sums, dim=-1)
        old_counts = torch.full((old_near_length,), query_indices.numel(), device=self.device)
        memory.observe_near(old_sums, old_counts)
        keys, values = self._new_raw_kv(out.past_key_values, positions)
        memory.append(
            keys, values, positions, visual,
            features_sum=torch.stack(new_sums, dim=-1),
            features_count=observed.sum(0),
        )
        cursor.next_position = int(positions.max()) + 1
        return {
            "frame": str(frame_path), "new_tokens": current_length,
            "visual_tokens": int(visual.sum()), "feature_dim": self.feature_dim,
            "next_position": cursor.next_position,
        }

    def question_input_text(self, question: str) -> str:
        return f"\n{question}<|im_end|>\n<|im_start|>assistant\n"

    def _synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def evaluate_question(
        self, memory: "MemoryState", cursor: StreamCursor, question: str,
        answer: str | None = None, max_new_tokens: int = 12,
        repetition_penalty: float = 1.0,
        include_timing: bool = False,
    ) -> dict[str, Any]:
        """Answer from a disposable cache; teacher NLL never alters memory.

        max_new_tokens=0 skips decoding and is intended for oracle collection.
        NLL uses only completion tokens, not the question or prefix tokens.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be nonnegative.")
        if (isinstance(repetition_penalty, bool)
                or not isinstance(repetition_penalty, (int, float))
                or not math.isfinite(repetition_penalty)
                or repetition_penalty <= 0):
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
            prompt_length = prompt.shape[1]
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
            processor = RepetitionPenaltyLogitsProcessor(repetition_penalty) if repetition_penalty != 1.0 else None
            seen_ids = prompt.clone() if processor is not None else None
            ttft_seconds = 0.0
            prompt_prefill_seconds = 0.0
            for index in range(max_new_tokens):
                if processor is not None:
                    scores = processor(seen_ids, out.logits[:, -1].float())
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
                    positions = self._text_positions(1, next_position, self.device)
                    out = self._forward(token, positions, out.past_key_values)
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
                prompt_length = prompt.shape[1]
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
