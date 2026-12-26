"""Configuration and baseline memory construction."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .memory import MemoryConfig, MemoryState


@dataclass
class ExperimentConfig:
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    assignment_layer_group: int = 1
    device: str = "auto"
    dtype: str = "auto"
    cache_dir: str = "models/hf"
    revision: str | None = None
    min_pixels: int = 12544
    max_pixels: int = 12544
    near_tokens: int = 24
    prototypes: int = 8
    max_new_tokens: int = 12
    repetition_penalty: float = 1.0
    seed: int = 0

    def __post_init__(self):
        if (
            not isinstance(self.assignment_layer_group, int)
            or isinstance(self.assignment_layer_group, bool)
            or self.assignment_layer_group < 1
        ):
            raise ValueError("assignment_layer_group must be a positive integer.")
        if self.prototypes < 2 or self.near_tokens < 1:
            raise ValueError("Use at least two prototypes and one near token.")
        if (
            isinstance(self.repetition_penalty, bool)
            or not isinstance(self.repetition_penalty, (int, float))
            or not math.isfinite(self.repetition_penalty)
            or self.repetition_penalty <= 0
        ):
            raise ValueError("repetition_penalty must be a finite positive number.")
        self.repetition_penalty = float(self.repetition_penalty)

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text()))


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def make_memory(backend, cursor, cfg, mode="near", full_capacity=None):
    """Allocate an exact KV baseline from the model's prefix tensor type."""
    if mode == "full":
        if full_capacity is None:
            raise ValueError("Full-cache diagnostic requires an explicit capacity.")
        near = full_capacity
    elif mode == "near":
        near = cfg.near_tokens
    else:
        raise ValueError(f"Unknown baseline: {mode}")
    tensor = cursor.prefix_keys
    return MemoryState(
        MemoryConfig(near_tokens=near),
        backend.num_layers,
        backend.num_kv_heads,
        backend.head_dim,
        backend.feature_dim,
        device=tensor.device,
        dtype=tensor.dtype,
    )
