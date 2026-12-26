"""Native Qwen video patches streamed into bounded or full KV memories.

The question is excluded from preparation and ingestion. Temporal patches are
encoded separately, with the same pixels and global mRoPE positions for every
memory method. This matches the disclosed video representation, not an
unreleased ProtoKV evaluation script.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

from .protokv_backend import ProtoKVBackend
from .qwen_backend import StreamCursor


def tensor_digest(tensor: Tensor) -> str:
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


@dataclass
class PreparedVideo:
    prefix_ids: Tensor
    prefix_positions: Tensor
    visual_ids: Tensor
    visual_positions: Tensor
    pixels: Tensor
    grid: Tensor
    metadata: dict

    @property
    def units(self):
        return int(self.grid[0, 0])

    @property
    def tokens_per_unit(self):
        return self.visual_ids.shape[1] // self.units


class QwenVideoBackend(ProtoKVBackend):
    """Use stock video patches, without collecting attention for learned routing."""

    def question_input_text(self, question: str) -> str:
        # The prefix ended with the last video token, not vision_end. A text
        # content item directly follows the video in Qwen's chat template.
        return f"<|vision_end|>{question}<|im_end|>\n<|im_start|>assistant\n"

    @torch.inference_mode()
    def prepare_video(self, paths: list[Path], timestamps: list[float], *,
                      min_pixels: int, max_pixels: int, raw_token_cap: int = 49920,
                      sample_fps: float | None = None) -> PreparedVideo:
        if not paths or len(paths) != len(timestamps):
            raise ValueError("Expected one timestamp per input frame")
        if any(not math.isfinite(t) for t in timestamps) or any(b <= a for a, b in zip(timestamps, timestamps[1:])):
            raise ValueError("Frame timestamps must be finite and strictly increasing")
        if raw_token_cap < 1:
            raise ValueError("Raw token cap must be positive")
        patch = self.model.config.vision_config.patch_size
        merge = self.model.config.vision_config.spatial_merge_size
        temporal = self.model.config.vision_config.temporal_patch_size
        with Image.open(paths[0]) as image:
            h, w = smart_resize(image.height, image.width, factor=patch * merge,
                                min_pixels=min_pixels, max_pixels=max_pixels)
        per_unit = h * w // (patch * merge) ** 2
        # smart_resize can round up slightly when min_pixels == max_pixels.
        # Enforce the paper's raw ceiling on the actual resulting token count.
        max_units = raw_token_cap // per_unit
        if max_units < 1:
            raise ValueError("A single temporal patch exceeds the raw token cap")
        limit = max_units * temporal
        chosen = list(range(len(paths)))
        if len(chosen) > limit:
            chosen = np.linspace(0, len(paths) - 1, limit).round().astype(int).tolist()
        sampled_times = [timestamps[i] for i in chosen]
        frames = []
        for i in chosen:
            with Image.open(paths[i]) as source:
                rgb = torch.from_numpy(np.asarray(source.convert("RGB")).copy()).permute(2, 0, 1)
                # Match qwen-vl-utils' tensor bicubic resize and uint8 rounding.
                frames.append(resize(rgb, [h, w], interpolation=InterpolationMode.BICUBIC, antialias=True).float())
        # A duplicate final frame is Qwen's temporal-patch padding; it never
        # exposes a frame after the question. Record this separately.
        padded = (-len(frames)) % temporal
        frames.extend([frames[-1]] * padded)
        fps = ((len(chosen) - 1) / (sampled_times[-1] - sampled_times[0]) if len(chosen) > 1 else 2.0)
        if sample_fps is not None:
            if not math.isfinite(sample_fps) or sample_fps <= 0:
                raise ValueError("Sample fps must be positive and finite")
            fps = sample_fps * len(chosen) / len(paths)
        messages = [{"role": "user", "content": [{"type": "video", "video": "unused.mp4"}]}]
        template = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        prefix = template.split("<|video_pad|>")[0]
        if "<|vision_start|>" not in prefix:
            raise ValueError("Unexpected video chat template")
        inputs = self.processor(
            text=[prefix + "<|video_pad|>"], videos=[torch.stack(frames)],
            return_tensors="pt", do_sample_frames=False, do_resize=False, fps=fps,
        )
        ids, grid = inputs["input_ids"], inputs["video_grid_thw"]
        visual = ids[0] == self.model.config.video_token_id
        start = int(torch.where(visual)[0][0])
        if not visual[start:].all() or int(visual.sum()) > raw_token_cap:
            raise ValueError("Unexpected video token layout or raw token cap exceeded")
        positions, _ = self.model.model.get_rope_index(
            ids, video_grid_thw=grid,
            second_per_grid_ts=inputs.get("second_per_grid_ts", [temporal / fps]),
            attention_mask=torch.ones_like(ids),
        )
        positions = positions[:, 0].T.contiguous()
        pixels = inputs["pixel_values_videos"]
        return PreparedVideo(ids[:, :start], positions[:start], ids[:, start:], positions[start:], pixels, grid,
            {"input_frames": len(paths), "used_frames": len(chosen), "padding_frames": padded,
             "selected_frame_indices": chosen, "sampled_timestamps_seconds": sampled_times,
             "effective_fps": fps, "resized_hw": [h, w], "video_grid_thw": grid.tolist(),
             "raw_visual_tokens": int(visual.sum()), "raw_visual_token_cap": raw_token_cap,
             "second_per_grid_ts": [float(x) for x in inputs.get("second_per_grid_ts", [temporal / fps])],
             "input_ids_sha256": tensor_digest(ids), "position_ids_sha256": tensor_digest(positions),
             "pixel_values_sha256": tensor_digest(pixels),
             "preprocessing": "Native Qwen video patches; source frames selected causally; question excluded."})

    @torch.inference_mode()
    def start_video(self, video: PreparedVideo) -> StreamCursor:
        ids, positions = video.prefix_ids.to(self.device), video.prefix_positions.to(self.device)
        out = self._forward(ids, positions)
        keys, values = self._new_raw_kv(out.past_key_values, positions)
        return StreamCursor(keys, values, positions.clone(), int(positions.max()) + 1)

    @torch.inference_mode()
    def ingest_unit(self, video: PreparedVideo, index: int, memory, cursor: StreamCursor) -> dict:
        if not 0 <= index < video.units:
            raise IndexError(index)
        tokens = video.tokens_per_unit
        start, end = index * tokens, (index + 1) * tokens
        ids = video.visual_ids[:, start:end].to(self.device)
        positions = video.visual_positions[start:end].to(self.device)
        patches = int(video.grid[0, 1] * video.grid[0, 2])
        grid = video.grid.clone().to(self.device)
        grid[0, 0] = 1
        pixels = video.pixels[index * patches:(index + 1) * patches].to(self.device, self.dtype)
        if hasattr(memory, "begin_frame"):
            memory.begin_frame(index + 1)
        out = self._forward(ids, positions, self.build_ingest_cache(memory, cursor),
                            pixel_values_videos=pixels, video_grid_thw=grid)
        keys, values = self._new_raw_kv(out.past_key_values, positions)
        memory.append(keys, values, positions, torch.ones(tokens, device=self.device, dtype=torch.bool))
        cursor.next_position = max(cursor.next_position, int(positions.max()) + 1)
        return {"unit": index, "visual_tokens": tokens, "next_position": cursor.next_position}
