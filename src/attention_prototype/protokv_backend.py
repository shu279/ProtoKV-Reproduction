"""Qwen adapter for ProtoKV centers, residual pseudo-tokens, and mass bias.

Input remains the existing independent-image stream. This isolates the memory
mechanism; it does not reproduce the paper's native-video evaluation protocol.
Both frame ingestion and delayed questions attend to the materialized Near and
Far pseudo-token cache. Persistent keys stay pre-RoPE, as in QwenBackend.

Per-layer/KV-head log-mass belongs to each disposable cache, not the model. A
temporary decoder-attention hook adds it to the existing causal mask. Prefix,
current tokens, and subsequent generated tokens receive zero extra bias.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from PIL import Image
from transformers.cache_utils import DynamicCache

from .qwen_backend import QwenBackend, StreamCursor


class ProtoKVBackend(QwenBackend):
    """Frozen eager Qwen with a separate log-mass bias for every KV bank."""

    _BIAS_ATTRIBUTE = "_protokv_log_mass"

    @torch.inference_mode()
    def build_cache(self, memory: Any, cursor: StreamCursor) -> DynamicCache:
        if not hasattr(memory, "materialize_with_bias"):
            # Exact full/Near-only memories can share this adapter with no bias.
            return super().build_cache(memory, cursor)
        keys, values, positions, bias = memory.materialize_with_bias()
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
        # Concatenation owns new storage: subsequent core updates cannot change
        # an already materialized question cache's bias.
        prefix_bias = bias.new_zeros((self.num_layers, self.num_kv_heads, prefix_pos.shape[2]))
        setattr(cache, self._BIAS_ATTRIBUTE, torch.cat((prefix_bias, bias), dim=2))
        return cache

    @torch.inference_mode()
    def build_ingest_cache(self, memory: Any, cursor: StreamCursor) -> DynamicCache:
        if (getattr(getattr(memory, "config", None), "ingest_mode", "protokv") == "near"
                and hasattr(memory, "materialize_near")):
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
        self, mask: torch.Tensor | None, bank_bias: torch.Tensor,
        query_length: int, key_length: int, hidden: torch.Tensor,
    ) -> torch.Tensor:
        """Preserve causality and expand each KV head's bias to its GQA group."""
        if mask is None:
            # Eager Qwen normally supplies a 4-D additive mask. Explicit causal
            # fallback also handles a one-token decoding call with no mask.
            past_length = key_length - query_length
            queries = torch.arange(query_length, device=hidden.device) + past_length
            keys = torch.arange(key_length, device=hidden.device)
            mask = hidden.new_full((1, 1, query_length, key_length), torch.finfo(hidden.dtype).min)
            mask.masked_fill_(keys[None, :] <= queries[:, None], 0.)
        if mask.ndim != 4 or mask.shape[-1] < key_length or not torch.is_floating_point(mask):
            raise ValueError("Expected Qwen's four-dimensional additive causal attention mask.")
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
        self, input_ids: torch.Tensor, positions: torch.Tensor,
        cache: DynamicCache | None = None, output_attentions: bool = False,
        **image_inputs: torch.Tensor,
    ) -> Any:
        bias = getattr(cache, self._BIAS_ATTRIBUTE, None)
        if bias is None:
            # start() always enters this path: no cache means no prior mass bias.
            return super()._forward(input_ids, positions, cache, output_attentions, **image_inputs)
        past_length = cache.get_seq_length()
        if bias.ndim != 3 or bias.shape[:2] != (self.num_layers, self.num_kv_heads) or bias.shape[2] > past_length:
            raise ValueError("Cache log-mass does not match its layer/head/token dimensions.")
        if torch.isnan(bias).any() or torch.isposinf(bias).any():
            raise ValueError("Cache log-mass contains NaN or positive infinity.")
        if self.model.config._attn_implementation != "eager":
            raise ValueError("ProtoKV mass-bias adapter requires eager decoder attention.")
        query_length = input_ids.shape[1]
        key_length = past_length + query_length
        handles = []

        def hook_for(layer_index):
            def add_bias(module, args, kwargs):
                hidden = kwargs.get("hidden_states", args[0] if args else None)
                if hidden is None:
                    raise ValueError("Decoder attention did not provide hidden states.")
                # Qwen's decoder passes attention_mask by keyword. Fail rather
                # than silently overriding a future positional-mask interface.
                if len(args) > 1:
                    raise ValueError("Unexpected positional decoder-attention arguments.")
                kwargs = dict(kwargs)
                kwargs["attention_mask"] = self._attention_mask_with_mass(
                    kwargs.get("attention_mask"), bias[layer_index], query_length, key_length, hidden,
                )
                return args, kwargs
            return add_bias

        try:
            for index, layer in enumerate(self.model.model.language_model.layers):
                handles.append(layer.self_attn.register_forward_pre_hook(hook_for(index), with_kwargs=True))
            output = super()._forward(input_ids, positions, cache, output_attentions, **image_inputs)
            # DynamicCache is normally updated in place; retain metadata even
            # if a compatible model version returns a distinct cache object.
            if output.past_key_values is not None:
                setattr(output.past_key_values, self._BIAS_ATTRIBUTE, bias)
            return output
        finally:
            for handle in handles:
                handle.remove()

    @torch.inference_mode()
    def ingest(self, frame_path: str | Path, memory: Any, cursor: StreamCursor) -> dict[str, Any]:
        """Append one frame's KV without collecting unused attention history.

        Core append derives normalized spatial coordinates from the visual
        tokens' RoPE positions. Only the frame is accepted here; question/answer
        tokens are confined to inherited readout on disposable caches.
        """
        if hasattr(memory, "begin_frame"):
            memory.begin_frame(memory.current_step + 1)
        with Image.open(frame_path) as source:
            inputs = self.processor(
                text=["<|vision_start|><|image_pad|><|vision_end|>\n"],
                images=[source.convert("RGB")], return_tensors="pt",
            )
        ids = inputs["input_ids"].to(self.device)
        image_inputs = {name: inputs[name].to(self.device) for name in ("pixel_values", "image_grid_thw")}
        local_positions, _ = self.model.model.get_rope_index(
            ids, image_grid_thw=image_inputs["image_grid_thw"], attention_mask=torch.ones_like(ids),
        )
        positions = local_positions[:, 0].transpose(0, 1) + cursor.next_position
        visual = ids[0] == self.model.config.image_token_id
        if not visual.any():
            raise ValueError("The processor produced no visual tokens.")
        output = self._forward(ids, positions, self.build_ingest_cache(memory, cursor),
                               output_attentions=False, **image_inputs)
        keys, values = self._new_raw_kv(output.past_key_values, positions)
        memory.append(keys, values, positions, visual)
        cursor.next_position = int(positions.max()) + 1
        return {"frame": str(frame_path), "new_tokens": ids.shape[1], "visual_tokens": int(visual.sum()),
                "feature_dim": 0, "next_position": cursor.next_position}
