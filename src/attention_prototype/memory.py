"""Sliding-window and full KV baselines for streaming evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class MemoryConfig:
    near_tokens: int = 64
    prototypes: int = 0

    def __post_init__(self):
        if not isinstance(self.near_tokens, int) or self.near_tokens < 0:
            raise ValueError("near_tokens must be a nonnegative integer")
        if self.prototypes != 0:
            raise ValueError("Use ProtoKVMemory for a prototype bank")


class MemoryState:
    """Uncompressed KV entries. Truncate only after each chunk.

    The empty far tensors preserve the storage accounting and readout
    interface shared with the video adapters.
    """

    _tensor_names = (
        "near_keys",
        "near_values",
        "near_positions",
        "near_visual",
        "history_sum",
        "history_count",
        "far_keys",
        "far_values",
        "far_positions",
        "far_features",
        "far_counts",
    )

    def __init__(
        self,
        config: MemoryConfig,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        feature_dim: int,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if min(num_layers, num_kv_heads, head_dim) < 1 or feature_dim < 0:
            raise ValueError(
                "KV dimensions must be positive; feature_dim must be non-negative."
            )
        if not torch.empty(0, dtype=dtype).is_floating_point():
            raise TypeError("KV dtype must be floating point.")
        self.config = config
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.feature_dim = feature_dim
        shape = (num_layers, num_kv_heads, 0, head_dim)
        self.near_keys = torch.empty(shape, device=device, dtype=dtype)
        self.near_values = torch.empty_like(self.near_keys)
        self.near_positions = torch.empty((0, 3), device=device, dtype=torch.long)
        self.near_visual = torch.empty(0, device=device, dtype=torch.bool)
        self.history_sum = torch.empty(
            (0, feature_dim), device=device, dtype=torch.float32
        )
        self.history_count = torch.empty(0, device=device, dtype=torch.float32)
        self.far_keys = torch.empty_like(self.near_keys)
        self.far_values = torch.empty_like(self.near_values)
        self.far_positions = torch.empty(
            (num_layers, num_kv_heads, 0, 3), device=device, dtype=torch.long
        )
        self.far_features = torch.empty(
            (num_layers, num_kv_heads, 0, feature_dim),
            device=device,
            dtype=torch.float32,
        )
        self.far_counts = torch.empty(
            (num_layers, num_kv_heads, 0), device=device, dtype=torch.long
        )
        self.ingested_tokens = 0
        self.absorbed_visual_tokens = 0
        self.dropped_tokens = 0
        self.assignment_decisions = 0
        self.effective_decisions = 0
        self.assignment_seconds = 0.0

    @property
    def device(self) -> torch.device:
        return self.near_keys.device

    @property
    def dtype(self) -> torch.dtype:
        return self.near_keys.dtype

    @property
    def num_near(self) -> int:
        return self.near_keys.shape[2]

    @property
    def num_prototypes(self) -> int:
        return self.far_keys.shape[2]

    def clone(self) -> MemoryState:
        """Return an independent branch, including feature histories and counters."""
        other = MemoryState(
            self.config,
            self.num_layers,
            self.num_kv_heads,
            self.head_dim,
            self.feature_dim,
            self.device,
            self.dtype,
        )
        for name in self._tensor_names:
            setattr(other, name, getattr(self, name).clone())
        for name in (
            "ingested_tokens",
            "absorbed_visual_tokens",
            "dropped_tokens",
            "assignment_decisions",
            "effective_decisions",
            "assignment_seconds",
        ):
            setattr(other, name, getattr(self, name))
        return other

    def _history_inputs(
        self, sums: Tensor | None, counts: Tensor | None, n: int
    ) -> tuple[Tensor, Tensor]:
        if sums is None and counts is None:
            return (
                torch.zeros((n, self.feature_dim), device=self.device),
                torch.zeros(n, device=self.device),
            )
        if sums is None or counts is None:
            raise ValueError(
                "Attention sums and observation counts must be supplied together."
            )
        if tuple(sums.shape) != (n, self.feature_dim) or tuple(counts.shape) != (n,):
            raise ValueError(
                f"Expected attention sums [{n}, {self.feature_dim}] and counts [{n}]."
            )
        sums = sums.detach().to(device=self.device, dtype=torch.float32)
        counts = counts.detach().to(device=self.device, dtype=torch.float32)
        if not torch.isfinite(sums).all() or not torch.isfinite(counts).all():
            raise ValueError("Attention statistics must be finite.")
        if (counts < 0).any() or (sums < 0).any():
            raise ValueError("Attention statistics must be non-negative.")
        if ((counts == 0) & (sums.abs().sum(-1) != 0)).any():
            raise ValueError(
                "A nonzero attention sum requires at least one observation."
            )
        return sums, counts

    @torch.no_grad()
    def append(
        self,
        keys: Tensor,
        values: Tensor,
        positions: Tensor,
        is_visual: Tensor,
        features_sum: Tensor | None = None,
        features_count: Tensor | None = None,
    ) -> None:
        """Append raw (unrotated) KV [L,H,T,D] and metadata without eviction."""
        if keys.ndim != 4:
            raise ValueError(
                "keys must have shape [layers, KV heads, tokens, head dimension]."
            )
        n = keys.shape[2]
        expected = (self.num_layers, self.num_kv_heads, n, self.head_dim)
        if tuple(keys.shape) != expected or tuple(values.shape) != expected:
            raise ValueError(f"Expected keys and values with shape {expected}.")
        if tuple(positions.shape) != (n, 3) or tuple(is_visual.shape) != (n,):
            raise ValueError("Expected positions [tokens,3] and visual mask [tokens].")
        if positions.is_floating_point() or positions.is_complex():
            raise TypeError("Positions must be integer coordinates.")
        if is_visual.dtype != torch.bool:
            raise TypeError("is_visual must be a boolean tensor.")
        if not torch.isfinite(keys).all() or not torch.isfinite(values).all():
            raise ValueError("KV tensors must be finite.")
        sums, counts = self._history_inputs(features_sum, features_count, n)
        self.near_keys = torch.cat(
            (self.near_keys, keys.detach().to(self.near_keys)), dim=2
        )
        self.near_values = torch.cat(
            (self.near_values, values.detach().to(self.near_values)), dim=2
        )
        self.near_positions = torch.cat(
            (self.near_positions, positions.detach().to(self.near_positions)), dim=0
        )
        self.near_visual = torch.cat(
            (self.near_visual, is_visual.detach().to(self.near_visual)), dim=0
        )
        self.history_sum = torch.cat((self.history_sum, sums), dim=0)
        self.history_count = torch.cat((self.history_count, counts), dim=0)
        self.ingested_tokens += n

    @torch.no_grad()
    def observe_near(self, sum_values: Tensor, counts: Tensor) -> None:
        """Add observations for currently resident near tokens, in cache order."""
        sums, counts = self._history_inputs(sum_values, counts, self.num_near)
        self.history_sum.add_(sums)
        self.history_count.add_(counts)

    def near_features(self) -> Tensor:
        """Return mean attention per token; unobserved tokens have zero features."""
        return torch.where(
            self.history_count[:, None] > 0,
            self.history_sum / self.history_count[:, None].clamp_min(1e-12),
            torch.zeros_like(self.history_sum),
        )

    @torch.no_grad()
    def compress(self) -> list[dict]:
        """Discard the oldest keys and values beyond the configured window."""
        evictions = max(0, self.num_near - self.config.near_tokens)
        self.dropped_tokens += evictions
        if evictions:
            # clone prevents a small near slice from retaining the entire chunk storage.
            self.near_keys = self.near_keys[:, :, evictions:].clone()
            self.near_values = self.near_values[:, :, evictions:].clone()
            self.near_positions = self.near_positions[evictions:].clone()
            self.near_visual = self.near_visual[evictions:].clone()
            self.history_sum = self.history_sum[evictions:].clone()
            self.history_count = self.history_count[evictions:].clone()
        return []

    def materialize_raw(self) -> tuple[Tensor, Tensor, Tensor]:
        """Return far centers followed by near KV, with positions [L,H,T,3]."""
        positions = self.near_positions.expand(
            self.num_layers, self.num_kv_heads, self.num_near, 3
        )
        return (
            torch.cat((self.far_keys, self.near_keys), dim=2),
            torch.cat((self.far_values, self.near_values), dim=2),
            torch.cat((self.far_positions, positions), dim=2),
        )

    def storage_bytes(self) -> int:
        """Bytes in persistent memory tensors, excluding model/workspace/prefix."""
        return sum(
            getattr(self, name).numel() * getattr(self, name).element_size()
            for name in self._tensor_names
        )

    def stats(self) -> dict:
        return {
            "near_tokens": self.num_near,
            "far_prototypes": self.num_prototypes,
            "storage_bytes": self.storage_bytes(),
            "ingested_tokens": self.ingested_tokens,
            "absorbed_visual_tokens": self.absorbed_visual_tokens,
            "dropped_tokens": self.dropped_tokens,
            "assignment_decisions": self.assignment_decisions,
        }
