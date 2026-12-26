"""Read-only internal diagnostics and query-time attention probes for ProtoKV.

This module intentionally makes zero modifications to ProtoKV's update,
assignment, maintenance, or synthesis algorithms. All extra tracking state lives
inside a private non-tensor container dict so that ``ProtoKVMemory.storage_bytes()``,
``persistent_tensors()``, ``state_digest()``, and materialized KV caches remain
bit-identical to an unmodified ``ProtoKVMemory`` instance.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache
from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

from .protokv import ProtoKVConfig, ProtoKVMemory


def _quantiles(values: Tensor, probs: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 0.9)) -> dict[str, float | None]:
    if values.numel() == 0:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "max": None,
            **{f"p{int(round(p * 100))}": None for p in probs},
        }
    flat = values.detach().float().reshape(-1)
    q_tensor = torch.tensor(list(probs), device=flat.device, dtype=torch.float32)
    qs = torch.quantile(flat, q_tensor).cpu().tolist()
    result: dict[str, float | None] = {
        "count": int(flat.numel()),
        "min": float(flat.min().item()),
        "mean": float(flat.mean().item()),
        "max": float(flat.max().item()),
    }
    for p, val in zip(probs, qs):
        result[f"p{int(round(p * 100))}"] = float(val)
    return result


def _gini(values: Tensor) -> float | None:
    if values.numel() == 0:
        return None
    flat = values.detach().float().reshape(-1)
    total = float(flat.sum().item())
    n = int(flat.numel())
    if n <= 1 or total <= 0.0:
        return 0.0
    sorted_vals, _ = torch.sort(flat)
    index = torch.arange(1, n + 1, device=flat.device, dtype=torch.float32)
    return float(((2.0 * index - n - 1.0) * sorted_vals).sum().item() / (n * total))


EPISODE_GAP_THRESHOLDS: tuple[int, ...] = (5, 12, 20, 40)


def _pearson_corr(x: Tensor, y: Tensor) -> float | None:
    if x.numel() < 2 or y.numel() != x.numel():
        return None
    xf = x.detach().float().reshape(-1)
    yf = y.detach().float().reshape(-1)
    xm = xf - xf.mean()
    ym = yf - yf.mean()
    denom = float((xm.norm() * ym.norm()).item())
    if denom <= 1e-12:
        return None
    return float((xm * ym).sum().item() / denom)


def compute_pairwise_order_inversion_rate(
    birth_pos_t: Tensor,
    anchor_pos_t: Tensor,
    active_mask: Tensor,
    *,
    max_slots_per_bank: int = 384,
    max_banks: int = 32,
) -> dict[str, float | int | None]:
    """Fraction of strictly birth-ordered active slot pairs reversed by RoPE anchor overwriting."""
    b, _ = active_mask.shape
    bank_ids = (
        torch.linspace(0, b - 1, steps=min(b, max_banks), dtype=torch.long).unique().tolist()
        if b > 0 else []
    )
    total_pairs = 0
    inverted_pairs = 0
    tied_pairs = 0
    concordant_pairs = 0

    for bi in bank_ids:
        idx = torch.where(active_mask[bi])[0]
        if idx.numel() < 2:
            continue
        if idx.numel() > max_slots_per_bank:
            sel = torch.linspace(0, idx.numel() - 1, steps=max_slots_per_bank, dtype=torch.long)
            idx = idx[sel]
        bt = birth_pos_t[bi, idx].detach().cpu()
        at = anchor_pos_t[bi, idx].detach().cpu()
        strictly_earlier = bt[:, None] < bt[None, :]
        n_pairs = int(strictly_earlier.sum().item())
        if n_pairs == 0:
            continue
        inv = strictly_earlier & (at[:, None] > at[None, :])
        tie = strictly_earlier & (at[:, None] == at[None, :])
        conc = strictly_earlier & (at[:, None] < at[None, :])
        total_pairs += n_pairs
        inverted_pairs += int(inv.sum().item())
        tied_pairs += int(tie.sum().item())
        concordant_pairs += int(conc.sum().item())

    if total_pairs == 0:
        return {
            "evaluated_pairs": 0,
            "inversion_rate": None,
            "tie_rate": None,
            "concordance_rate": None,
            "kendall_tau_approx": None,
        }
    inv_rate = inverted_pairs / total_pairs
    tie_rate = tied_pairs / total_pairs
    conc_rate = concordant_pairs / total_pairs
    return {
        "evaluated_pairs": int(total_pairs),
        "inversion_rate": float(inv_rate),
        "tie_rate": float(tie_rate),
        "concordance_rate": float(conc_rate),
        "kendall_tau_approx": float(conc_rate - inv_rate),
    }


@dataclass
class FarStateSnapshot:
    """Lightweight CPU snapshot of ProtoKV far-memory state at reference time t0."""

    step: int
    max_source_pos_t: int
    absorbed_visual_tokens: int
    mass: Tensor
    generation: Tensor
    updated_at: Tensor
    source_pos_t: Tensor
    init_step: Tensor
    gen_absorptions: Tensor
    key_centers: Tensor
    value_centers: Tensor


def memory_storage_breakdown(memory: Any, cursor: Any | None = None) -> dict[str, Any]:
    """Return exact persistent tensor byte counts grouped by storage role."""
    cursor_bytes = int(cursor.storage_bytes()) if cursor is not None else 0
    if isinstance(memory, ProtoKVMemory):
        pers = memory.persistent_tensors()

        def _b(*names: str) -> int:
            total = 0
            for name in names:
                tensor = pers.get(name)
                if torch.is_tensor(tensor):
                    total += tensor.numel() * tensor.element_size()
            return int(total)

        near_kv = _b("near_keys", "near_values")
        near_meta = _b("near_positions", "near_visual", "near_spatial", "near_source_order")
        centers = _b("key_centers", "value_centers")
        histograms = _b("key_histograms", "value_histograms")
        codebooks = _b("key_codebooks", "value_codebooks")
        warmup = _b("warmup_keys", "warmup_values", "warmup_slots", "warmup_generations", "warmup_count")
        merge_cache = _b(
            "merge_candidates",
            "_merge_pair_banks",
            "_merge_pair_first",
            "_merge_pair_second",
            "merge_candidate_count",
        )
        proto_meta = _b(
            "mass", "spatial_mean", "spatial_covariance", "updated_at",
            "source_order", "source_positions", "ever_used", "generation",
            "residual_count", "codebooks_ready", "_bank_indices",
        )
        total_memory = int(memory.storage_bytes())
        # Theoretical minimal far-memory representation in model KV dtype (e.g. bf16)
        # with uint16 histograms and no post-warmup buffer or dense KxK merge cache.
        b, k, d = memory.banks, memory.config.prototypes, memory.head_dim
        g, c = memory.config.subspaces, memory.config.codewords
        kv_elem = memory.near_keys.element_size()
        theoretical_far_minimal = (
            2 * b * k * d * kv_elem                # centers in model dtype
            + 2 * b * k * g * c * 2                # uint16 PQ histograms
            + 2 * b * g * c * (d // g) * kv_elem   # PQ codebooks in model dtype
            + b * k * (4 + 2 * 4 + 4 * 4 + 4 + 3 * 4 + 4)  # mass/spatial/updated/pos/res_count (int32/fp32)
        )
        return {
            "kind": "protokv",
            "near_kv_bytes": near_kv,
            "near_meta_bytes": near_meta,
            "centers_bytes": centers,
            "histograms_bytes": histograms,
            "codebooks_bytes": codebooks,
            "warmup_bytes": warmup,
            "merge_cache_bytes": merge_cache,
            "proto_meta_bytes": proto_meta,
            "memory_total_bytes": total_memory,
            "cursor_prefix_bytes": cursor_bytes,
            "persistent_total_bytes": total_memory + cursor_bytes,
            "theoretical_minimal_protokv_bytes": int(near_kv + near_meta + theoretical_far_minimal + cursor_bytes),
        }

    # MemoryState (near-only or full exact cache)
    near_kv = 0
    near_meta = 0
    far_bytes = 0
    for name in ("near_keys", "near_values"):
        t = getattr(memory, name, None)
        if torch.is_tensor(t):
            near_kv += t.numel() * t.element_size()
    for name in ("near_positions", "near_visual", "history_sum", "history_count"):
        t = getattr(memory, name, None)
        if torch.is_tensor(t):
            near_meta += t.numel() * t.element_size()
    for name in ("far_keys", "far_values", "far_positions", "far_features", "far_counts"):
        t = getattr(memory, name, None)
        if torch.is_tensor(t):
            far_bytes += t.numel() * t.element_size()
    total_memory = int(memory.storage_bytes())
    return {
        "kind": "exact_memory",
        "near_kv_bytes": int(near_kv),
        "near_meta_bytes": int(near_meta),
        "far_bytes": int(far_bytes),
        "memory_total_bytes": total_memory,
        "cursor_prefix_bytes": cursor_bytes,
        "persistent_total_bytes": total_memory + cursor_bytes,
    }


class InstrumentedProtoKVMemory(ProtoKVMemory):
    """Bit-identical ProtoKVMemory subclass with read-only diagnostic tracking.

    All auxiliary tensors are stored in ``self._diag`` (a Python dict) rather
    than as direct Tensor attributes so ``storage_bytes()`` and
    ``persistent_tensors()`` remain strictly identical to ``ProtoKVMemory``.
    """

    def __init__(
        self,
        config: ProtoKVConfig,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        feature_dim: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(config, num_layers, num_kv_heads, head_dim, feature_dim, device=device, dtype=dtype)
        b, k = self.banks, config.prototypes
        self._diag: dict[str, Tensor] = {
            "init_step": torch.full((b, k), -1, device=self.device, dtype=torch.long),
            "init_source_order": torch.full((b, k), -1, device=self.device, dtype=torch.long),
            "init_source_pos_t": torch.full((b, k), -1, device=self.device, dtype=torch.long),
            "gen_absorptions": torch.zeros((b, k), device=self.device, dtype=torch.long),
            "gen_merges_in": torch.zeros((b, k), device=self.device, dtype=torch.long),
            "total_slot_hits": torch.zeros((b, k), device=self.device, dtype=torch.long),
            "last_absorb_step": torch.full((b, k), -1, device=self.device, dtype=torch.long),
            "distinct_steps": torch.zeros((b, k), device=self.device, dtype=torch.long),
            "max_gap_steps": torch.zeros((b, k), device=self.device, dtype=torch.long),
            "last_absorbed_pos_t": torch.full((b, k), -1, device=self.device, dtype=torch.long),
            "max_absorbed_pos_t": torch.full((b, k), -1, device=self.device, dtype=torch.long),
            "anchor_overwrite_events": torch.zeros((b, k), device=self.device, dtype=torch.long),
            "anchor_overwrite_last_step": torch.full((b, k), -1, device=self.device, dtype=torch.long),
        }
        for gap in EPISODE_GAP_THRESHOLDS:
            self._diag[f"episode_count_gap{gap}"] = torch.zeros((b, k), device=self.device, dtype=torch.long)

    def _initialize(self, banks, slots, keys, values, spatial, positions, source_order):
        super()._initialize(banks, slots, keys, values, spatial, positions, source_order)
        pos_t = positions[..., 0].to(device=self.device, dtype=torch.long) if torch.is_tensor(positions) else int(positions[0])
        self._diag["init_step"][banks, slots] = self.current_step
        self._diag["init_source_order"][banks, slots] = source_order
        self._diag["init_source_pos_t"][banks, slots] = pos_t
        self._diag["gen_absorptions"][banks, slots] = 1
        self._diag["gen_merges_in"][banks, slots] = 0
        self._diag["total_slot_hits"][banks, slots] += 1
        if "last_absorb_step" in self._diag:
            self._diag["last_absorb_step"][banks, slots] = self.current_step
            self._diag["distinct_steps"][banks, slots] = 1
            self._diag["max_gap_steps"][banks, slots] = 0
            self._diag["last_absorbed_pos_t"][banks, slots] = pos_t
            self._diag["max_absorbed_pos_t"][banks, slots] = pos_t
            self._diag["anchor_overwrite_events"][banks, slots] = 0
            self._diag["anchor_overwrite_last_step"][banks, slots] = self.current_step
            for gap in EPISODE_GAP_THRESHOLDS:
                self._diag[f"episode_count_gap{gap}"][banks, slots] = 1

    def _merge(self, banks, first, second):
        super()._merge(banks, first, second)
        init_first = self._diag["init_step"][banks, first].clone()
        init_second = self._diag["init_step"][banks, second].clone()
        self._diag["gen_absorptions"][banks, first] += self._diag["gen_absorptions"][banks, second]
        self._diag["gen_merges_in"][banks, first] += 1 + self._diag["gen_merges_in"][banks, second]
        merged_init = torch.minimum(init_first, init_second)
        self._diag["init_step"][banks, first] = merged_init
        self._diag["init_source_order"][banks, first] = torch.minimum(
            self._diag["init_source_order"][banks, first], self._diag["init_source_order"][banks, second],
        )
        self._diag["init_source_pos_t"][banks, first] = torch.minimum(
            self._diag["init_source_pos_t"][banks, first], self._diag["init_source_pos_t"][banks, second],
        )
        if "last_absorb_step" in self._diag:
            last_first = self._diag["last_absorb_step"][banks, first].clone()
            last_second = self._diag["last_absorb_step"][banks, second].clone()
            merged_last = torch.maximum(last_first, last_second)
            both_valid = (init_first >= 0) & (init_second >= 0) & (last_first >= 0) & (last_second >= 0)
            inter_gap = torch.where(
                both_valid,
                torch.maximum(init_second - last_first, init_first - last_second).clamp_min(0),
                torch.zeros_like(init_first),
            )
            merged_span = (merged_last - merged_init).clamp_min(0)
            ds_sum = self._diag["distinct_steps"][banks, first] + self._diag["distinct_steps"][banks, second]
            self._diag["distinct_steps"][banks, first] = torch.minimum(ds_sum, merged_span + 1)
            self._diag["max_gap_steps"][banks, first] = torch.maximum(
                torch.maximum(
                    self._diag["max_gap_steps"][banks, first],
                    self._diag["max_gap_steps"][banks, second],
                ),
                inter_gap,
            )
            self._diag["last_absorb_step"][banks, first] = merged_last
            self._diag["max_absorbed_pos_t"][banks, first] = torch.maximum(
                self._diag["max_absorbed_pos_t"][banks, first], self._diag["max_absorbed_pos_t"][banks, second],
            )
            self._diag["last_absorbed_pos_t"][banks, first] = torch.maximum(
                self._diag["last_absorbed_pos_t"][banks, first], self._diag["last_absorbed_pos_t"][banks, second],
            )
            self._diag["anchor_overwrite_events"][banks, first] += self._diag["anchor_overwrite_events"][banks, second]
            self._diag["anchor_overwrite_last_step"][banks, first] = torch.maximum(
                self._diag["anchor_overwrite_last_step"][banks, first],
                self._diag["anchor_overwrite_last_step"][banks, second],
            )
            for gap in EPISODE_GAP_THRESHOLDS:
                key = f"episode_count_gap{gap}"
                ep1 = self._diag[key][banks, first]
                ep2 = self._diag[key][banks, second]
                ep_combined = torch.where(inter_gap > gap, ep1 + ep2, torch.maximum(ep1, ep2))
                ep_upper = 1 + merged_span // (gap + 1)
                self._diag[key][banks, first] = torch.minimum(ep_combined, ep_upper)
                self._diag[key][banks, second] = 0
            self._diag["distinct_steps"][banks, second] = 0
            self._diag["max_gap_steps"][banks, second] = 0
            self._diag["last_absorb_step"][banks, second] = -1
            self._diag["last_absorbed_pos_t"][banks, second] = -1
            self._diag["max_absorbed_pos_t"][banks, second] = -1
            self._diag["anchor_overwrite_events"][banks, second] = 0
            self._diag["anchor_overwrite_last_step"][banks, second] = -1
        self._diag["gen_absorptions"][banks, second] = 0
        self._diag["gen_merges_in"][banks, second] = 0

    def _record_residual(self, banks, slots, residual_keys, residual_values):
        super()._record_residual(banks, slots, residual_keys, residual_values)
        self._diag["gen_absorptions"][banks, slots] += 1
        self._diag["total_slot_hits"][banks, slots] += 1
        if "last_absorb_step" in self._diag:
            prev_step = self._diag["last_absorb_step"][banks, slots]
            has_prev = prev_step >= 0
            step_gap = torch.where(
                has_prev, (self.current_step - prev_step).clamp_min(0), torch.zeros_like(prev_step),
            )
            self._diag["distinct_steps"][banks, slots] += (has_prev & (step_gap > 0)).long()
            self._diag["max_gap_steps"][banks, slots] = torch.maximum(
                self._diag["max_gap_steps"][banks, slots], step_gap,
            )
            for gap in EPISODE_GAP_THRESHOLDS:
                self._diag[f"episode_count_gap{gap}"][banks, slots] += (has_prev & (step_gap > gap)).long()
            self._diag["last_absorb_step"][banks, slots] = self.current_step

            absorbed_pos_t = self.source_positions[banks, slots, 0].to(torch.long)
            prev_pos_t = self._diag["last_absorbed_pos_t"][banks, slots]
            self._diag["max_absorbed_pos_t"][banks, slots] = torch.maximum(
                self._diag["max_absorbed_pos_t"][banks, slots], absorbed_pos_t,
            )
            ovr_last = self._diag["anchor_overwrite_last_step"][banks, slots]
            new_ovr = (prev_pos_t >= 0) & (absorbed_pos_t > prev_pos_t) & (ovr_last < self.current_step)
            self._diag["anchor_overwrite_events"][banks, slots] += new_ovr.long()
            self._diag["anchor_overwrite_last_step"][banks, slots] = torch.where(
                new_ovr, torch.full_like(ovr_last, self.current_step), ovr_last,
            )
            self._diag["last_absorbed_pos_t"][banks, slots] = absorbed_pos_t

    _batched_record_residual_owner = _record_residual

    def _record_residual_batch(self, slots_bt, residual_keys_btd, residual_values_btd, valid_bt=None):
        super()._record_residual_batch(slots_bt, residual_keys_btd, residual_values_btd, valid_bt)
        inc = torch.ones_like(slots_bt) if valid_bt is None else valid_bt.to(slots_bt.dtype)
        self._diag["gen_absorptions"].scatter_add_(1, slots_bt, inc)
        self._diag["total_slot_hits"].scatter_add_(1, slots_bt, inc)
        if "last_absorb_step" in self._diag:
            b, k = self.banks, self.config.prototypes
            if valid_bt is None:
                hit = torch.zeros((b, k), dtype=torch.bool, device=self.device)
                hit.scatter_(1, slots_bt, True)
            else:
                counts = torch.zeros((b, k), dtype=torch.long, device=self.device)
                counts.scatter_add_(1, slots_bt, valid_bt.to(torch.long))
                hit = counts > 0

            prev_step = self._diag["last_absorb_step"]
            has_prev = prev_step >= 0
            step_gap = torch.where(
                has_prev, (self.current_step - prev_step).clamp_min(0), torch.zeros_like(prev_step),
            )
            self._diag["distinct_steps"] = self._diag["distinct_steps"] + (hit & has_prev & (step_gap > 0)).to(torch.long)
            self._diag["max_gap_steps"] = torch.where(
                hit, torch.maximum(self._diag["max_gap_steps"], step_gap), self._diag["max_gap_steps"],
            )
            for gap in EPISODE_GAP_THRESHOLDS:
                key = f"episode_count_gap{gap}"
                self._diag[key] = self._diag[key] + (hit & has_prev & (step_gap > gap)).to(torch.long)
            self._diag["last_absorb_step"] = torch.where(
                hit, torch.full_like(prev_step, self.current_step), prev_step,
            )

            absorbed_pos_t = self.source_positions[:, :, 0].to(torch.long)
            prev_pos_t = self._diag["last_absorbed_pos_t"]
            self._diag["max_absorbed_pos_t"] = torch.where(
                hit, torch.maximum(self._diag["max_absorbed_pos_t"], absorbed_pos_t), self._diag["max_absorbed_pos_t"],
            )
            ovr_last = self._diag["anchor_overwrite_last_step"]
            new_ovr = hit & (prev_pos_t >= 0) & (absorbed_pos_t > prev_pos_t) & (ovr_last < self.current_step)
            self._diag["anchor_overwrite_events"] = self._diag["anchor_overwrite_events"] + new_ovr.to(torch.long)
            self._diag["anchor_overwrite_last_step"] = torch.where(
                new_ovr, torch.full_like(ovr_last, self.current_step), ovr_last,
            )
            self._diag["last_absorbed_pos_t"] = torch.where(hit, absorbed_pos_t, prev_pos_t)

    def max_observed_pos_t(self) -> int:
        best = -1
        if self.num_near > 0:
            best = max(best, int(self.near_positions[:, 0].max().item()))
        active = self.mass > 0
        if active.any():
            best = max(best, int(self.source_positions[:, :, 0][active].max().item()))
        return best

    @torch.no_grad()
    def snapshot_far_state(self) -> FarStateSnapshot:
        return FarStateSnapshot(
            step=int(self.current_step),
            max_source_pos_t=self.max_observed_pos_t(),
            absorbed_visual_tokens=int(self.absorbed_visual_tokens),
            mass=self.mass.detach().cpu().clone(),
            generation=self.generation.detach().cpu().clone(),
            updated_at=self.updated_at.detach().cpu().clone(),
            source_pos_t=self.source_positions[:, :, 0].detach().cpu().clone(),
            init_step=self._diag["init_step"].detach().cpu().clone(),
            gen_absorptions=self._diag["gen_absorptions"].detach().cpu().clone(),
            key_centers=self.key_centers.detach().to(dtype=torch.float16).cpu().clone(),
            value_centers=self.value_centers.detach().to(dtype=torch.float16).cpu().clone(),
        )

    @torch.no_grad()
    def compare_to_snapshot(self, snap: FarStateSnapshot) -> dict[str, Any]:
        """Measure prototype survival, decay, center drift, and temporal anchor shift since t0."""
        t0_active = snap.mass > 0
        t0_count = int(t0_active.sum().item())
        cur_mass = self.mass.detach().cpu()
        cur_gen = self.generation.detach().cpu()
        cur_upd = self.updated_at.detach().cpu()
        cur_pos_t = self.source_positions[:, :, 0].detach().cpu()
        cur_init_step = self._diag["init_step"].detach().cpu()
        cur_active = cur_mass > 0
        cur_active_count = int(cur_active.sum().item())

        out: dict[str, Any] = {
            "snapshot_step": int(snap.step),
            "current_step": int(self.current_step),
            "delta_steps": int(self.current_step - snap.step),
            "snapshot_max_source_pos_t": int(snap.max_source_pos_t),
            "post_t0_absorbed_visual_tokens": int(self.absorbed_visual_tokens - snap.absorbed_visual_tokens),
            "t0_active_slots": t0_count,
            "current_active_slots": cur_active_count,
            "all_active_pre_t0_anchor_frac": (
                float((cur_active & (cur_pos_t <= snap.max_source_pos_t)).sum().item() / cur_active_count)
                if cur_active_count > 0 else None
            ),
            "all_active_pre_t0_birth_frac": (
                float((cur_active & (cur_init_step <= snap.step) & (cur_init_step >= 0)).sum().item() / cur_active_count)
                if cur_active_count > 0 else None
            ),
        }
        if t0_count == 0:
            out.update({
                "surviving_same_gen_slots": 0,
                "surviving_same_gen_frac": None,
                "recycled_or_dead_frac": None,
                "surviving_unrefreshed_frac": None,
                "surviving_refreshed_frac": None,
                "surviving_mass_ratio": _quantiles(torch.empty(0)),
                "unrefreshed_mass_ratio_mean": None,
                "key_center_cosine": _quantiles(torch.empty(0)),
                "value_center_cosine": _quantiles(torch.empty(0)),
                "key_center_rel_l2_mean": None,
                "value_center_rel_l2_mean": None,
                "key_center_cosine_lt_0p9_frac": None,
                "value_center_cosine_lt_0p9_frac": None,
                "refreshed_key_cosine_mean": None,
                "refreshed_value_cosine_mean": None,
                "surviving_anchor_overwritten_post_t0_frac": None,
                "surviving_anchor_shift": _quantiles(torch.empty(0)),
            })
            return out

        surviving = t0_active & cur_active & (cur_gen == snap.generation)
        surv_count = int(surviving.sum().item())
        unrefreshed = surviving & (cur_upd <= snap.step)
        refreshed = surviving & (cur_upd > snap.step)
        out["surviving_same_gen_slots"] = surv_count
        out["surviving_same_gen_frac"] = float(surv_count / t0_count)
        out["recycled_or_dead_frac"] = float(1.0 - surv_count / t0_count)
        out["surviving_unrefreshed_frac"] = float(unrefreshed.sum().item() / t0_count)
        out["surviving_refreshed_frac"] = float(refreshed.sum().item() / t0_count)

        if surv_count == 0:
            out.update({
                "surviving_mass_ratio": _quantiles(torch.empty(0)),
                "unrefreshed_mass_ratio_mean": None,
                "key_center_cosine": _quantiles(torch.empty(0)),
                "value_center_cosine": _quantiles(torch.empty(0)),
                "key_center_rel_l2_mean": None,
                "value_center_rel_l2_mean": None,
                "key_center_cosine_lt_0p9_frac": None,
                "value_center_cosine_lt_0p9_frac": None,
                "refreshed_key_cosine_mean": None,
                "refreshed_value_cosine_mean": None,
                "surviving_anchor_overwritten_post_t0_frac": None,
                "surviving_anchor_shift": _quantiles(torch.empty(0)),
            })
            return out

        mass_ratio = cur_mass[surviving].float() / snap.mass[surviving].float().clamp_min(1.0)
        out["surviving_mass_ratio"] = _quantiles(mass_ratio)
        out["unrefreshed_mass_ratio_mean"] = (
            float((cur_mass[unrefreshed].float() / snap.mass[unrefreshed].float().clamp_min(1.0)).mean().item())
            if unrefreshed.any() else None
        )

        cur_k = self.key_centers.detach().cpu()[surviving].float()
        old_k = snap.key_centers[surviving].float()
        cur_v = self.value_centers.detach().cpu()[surviving].float()
        old_v = snap.value_centers[surviving].float()

        k_cos = F.cosine_similarity(cur_k, old_k, dim=-1, eps=1e-8)
        v_cos = F.cosine_similarity(cur_v, old_v, dim=-1, eps=1e-8)
        k_rel_l2 = (cur_k - old_k).norm(dim=-1) / old_k.norm(dim=-1).clamp_min(1e-8)
        v_rel_l2 = (cur_v - old_v).norm(dim=-1) / old_v.norm(dim=-1).clamp_min(1e-8)

        out["key_center_cosine"] = _quantiles(k_cos)
        out["value_center_cosine"] = _quantiles(v_cos)
        out["key_center_rel_l2_mean"] = float(k_rel_l2.mean().item())
        out["value_center_rel_l2_mean"] = float(v_rel_l2.mean().item())
        out["key_center_cosine_lt_0p9_frac"] = float((k_cos < 0.9).float().mean().item())
        out["value_center_cosine_lt_0p9_frac"] = float((v_cos < 0.9).float().mean().item())

        if refreshed.any():
            ref_mask = (cur_upd[surviving] > snap.step)
            out["refreshed_key_cosine_mean"] = float(k_cos[ref_mask].mean().item())
            out["refreshed_value_cosine_mean"] = float(v_cos[ref_mask].mean().item())
        else:
            out["refreshed_key_cosine_mean"] = None
            out["refreshed_value_cosine_mean"] = None

        overwritten = cur_pos_t[surviving] > snap.max_source_pos_t
        anchor_shift = (cur_pos_t[surviving] - snap.source_pos_t[surviving]).float()
        out["surviving_anchor_overwritten_post_t0_frac"] = float(overwritten.float().mean().item())
        out["surviving_anchor_shift"] = _quantiles(anchor_shift)
        return out

    @torch.no_grad()
    def diagnostic_summary(self, cursor: Any | None = None) -> dict[str, Any]:
        """Summarize internal ProtoKV state at the current stream step."""
        active = self.mass > 0
        total_slots = int(self.banks * self.config.prototypes)
        active_count = int(active.sum().item())
        ever_used_count = int(self.ever_used.sum().item())
        active_mass = self.mass[active]
        active_abs = self._diag["gen_absorptions"][active]
        active_age = (self.current_step - self.updated_at[active]) if active_count > 0 else torch.empty(0, device=self.device)
        active_lifetime = (self.current_step - self._diag["init_step"][active]) if active_count > 0 else torch.empty(0, device=self.device)
        active_gen = self.generation[active]
        active_span_pos_t = (
            (self.source_positions[:, :, 0][active] - self._diag["init_source_pos_t"][active])
            if active_count > 0 else torch.empty(0, device=self.device)
        )
        idle_active = active & ((self.current_step - self.updated_at) > self.config.idle_threshold)
        mass_sum = float(active_mass.sum().item()) if active_count > 0 else 0.0
        abs_sum = float(active_abs.sum().item()) if active_count > 0 else 0.0
        summary: dict[str, Any] = {
            "current_step": int(self.current_step),
            "near_tokens": int(self.num_near),
            "total_slots": total_slots,
            "active_slots": active_count,
            "active_slot_frac": float(active_count / total_slots) if total_slots else 0.0,
            "ever_used_slot_frac": float(ever_used_count / total_slots) if total_slots else 0.0,
            "ingested_tokens": int(self.ingested_tokens),
            "absorbed_visual_tokens": int(self.absorbed_visual_tokens),
            "dropped_tokens": int(self.dropped_tokens),
            "assignment_decisions": int(self.assignment_decisions),
            "merges": int(self.merges),
            "decays": int(self.decays),
            "reseeds": int(self.reseeds),
            "codebooks_ready_banks": int(self.codebooks_ready.sum().item()),
            "total_active_mass": mass_sum,
            "total_active_gen_absorptions": abs_sum,
            "mass_to_gen_absorptions_ratio": float(mass_sum / abs_sum) if abs_sum > 0 else None,
            "mass_per_bank_to_absorbed_visual_ratio": (
                float((mass_sum / self.banks) / self.absorbed_visual_tokens)
                if self.absorbed_visual_tokens > 0 else None
            ),
            "idle_active_slot_frac": float(idle_active.sum().item() / active_count) if active_count > 0 else None,
            "mass_stats": _quantiles(active_mass),
            "gen_absorptions_stats": _quantiles(active_abs),
            "gen_absorptions_gini": _gini(active_abs),
            "age_steps_stats": _quantiles(active_age),
            "lifetime_steps_stats": _quantiles(active_lifetime),
            "generation_stats": _quantiles(active_gen),
            "temporal_span_pos_t_stats": _quantiles(active_span_pos_t),
            "storage_breakdown": memory_storage_breakdown(self, cursor),
        }
        if "distinct_steps" in self._diag:
            active_distinct = (
                self._diag["distinct_steps"][active] if active_count > 0 else torch.empty(0, device=self.device)
            )
            active_max_gap = (
                self._diag["max_gap_steps"][active] if active_count > 0 else torch.empty(0, device=self.device)
            )
            active_overwrite = (
                self._diag["anchor_overwrite_events"][active] if active_count > 0 else torch.empty(0, device=self.device)
            )
            birth_pos_t = self._diag["init_source_pos_t"]
            cur_pos_t = self.source_positions[:, :, 0].to(torch.long)
            anchor_overwritten_frac = (
                float((cur_pos_t[active] > birth_pos_t[active]).float().mean().item())
                if active_count > 0 else None
            )
            gap_metrics: dict[str, Any] = {}
            for gap in EPISODE_GAP_THRESHOLDS:
                key = f"episode_count_gap{gap}"
                ep_cnt = self._diag[key][active].float() if active_count > 0 else torch.empty(0, device=self.device)
                gap_metrics[f"gap_{gap}_steps"] = {
                    "gap_steps": int(gap),
                    "episode_count_stats": _quantiles(ep_cnt),
                    "multi_episode_slot_frac": float((ep_cnt >= 2.0).float().mean().item()) if active_count > 0 else None,
                    "ge_3_episode_slot_frac": float((ep_cnt >= 3.0).float().mean().item()) if active_count > 0 else None,
                    "corr_mass_vs_episode_count": (
                        _pearson_corr(active_mass.float(), ep_cnt) if active_count > 0 else None
                    ),
                    "corr_absorptions_vs_episode_count": (
                        _pearson_corr(active_abs.float(), ep_cnt) if active_count > 0 else None
                    ),
                }
            summary.update({
                "distinct_steps_stats": _quantiles(active_distinct),
                "max_gap_steps_stats": _quantiles(active_max_gap),
                "corr_mass_vs_distinct_steps": (
                    _pearson_corr(active_mass.float(), active_distinct.float()) if active_count > 0 else None
                ),
                "anchor_overwritten_from_birth_frac": anchor_overwritten_frac,
                "anchor_overwrite_events_stats": _quantiles(active_overwrite),
                "episode_fusion": gap_metrics,
                "rope_order_inversion": compute_pairwise_order_inversion_rate(birth_pos_t, cur_pos_t, active),
            })
        return summary


def build_cache_with_bias_override(
    backend: Any,
    memory: Any,
    cursor: Any,
    mass_bias_mode_override: str | None = None,
) -> DynamicCache:
    """Build a disposable query cache, optionally overriding ProtoKV's mass-bias formula read-only."""
    cache = backend.build_cache(memory, cursor)
    if mass_bias_mode_override is None or not isinstance(memory, ProtoKVMemory):
        return cache
    if mass_bias_mode_override not in ("log_mass", "split_log_mass", "zero"):
        raise ValueError(f"Unsupported mass_bias_mode_override: {mass_bias_mode_override}")
    if mass_bias_mode_override == memory.config.mass_bias_mode:
        return cache
    bias = getattr(cache, backend._BIAS_ATTRIBUTE, None)
    if bias is None:
        return cache
    bias = bias.clone()
    prefix_len = int(cursor.prefix_positions.shape[0])
    near_len = int(memory.num_near)
    far_start = prefix_len + near_len
    s = int(memory.config.pseudo_tokens)
    k = int(memory.config.prototypes)
    if mass_bias_mode_override == "zero":
        far_raw = torch.zeros_like(memory.mass, dtype=torch.float32).masked_fill(memory.mass <= 0, -torch.inf)
    elif mass_bias_mode_override == "split_log_mass":
        far_raw = (memory.mass.float().clamp_min(1) / s).log().masked_fill(memory.mass <= 0, -torch.inf)
    else:
        far_raw = memory.mass.float().clamp_min(1).log().masked_fill(memory.mass <= 0, -torch.inf)
    far_bias = far_raw[:, :, None].expand(memory.banks, k, s).reshape(
        memory.num_layers, memory.num_kv_heads, k * s,
    )
    bias[:, :, far_start:far_start + k * s] = far_bias
    setattr(cache, backend._BIAS_ATTRIBUTE, bias)
    return cache


def _layer_bucket(layer_idx: int, num_layers: int) -> str:
    if layer_idx < num_layers // 3:
        return "early"
    if layer_idx < (2 * num_layers) // 3:
        return "mid"
    return "late"


@torch.inference_mode()
def evaluate_question_diagnosed(
    backend: Any,
    memory: Any,
    cursor: Any,
    question: str,
    *,
    answer: str | None = None,
    choices: Sequence[str] | None = None,
    max_new_tokens: int = 16,
    repetition_penalty: float = 1.0,
    mass_bias_mode_override: str | None = None,
    capture_attention: bool = True,
    snapshot_t0: FarStateSnapshot | None = None,
    max_pos_t_at_t0: int | None = None,
    prebuilt_cache: DynamicCache | None = None,
) -> dict[str, Any]:
    """Read-only question evaluation with choice log-likelihoods and query-time attention telemetry.

    Memory and cursor are never mutated. When ``capture_attention=True``, a
    lightweight forward hook on each decoder layer's ``self_attn`` reduces the
    final prompt token's attention weights immediately on GPU and discards the
    full attention tensor before returning, keeping peak GPU overhead minimal.
    """
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative.")
    prompt_text = backend.question_input_text(question)
    prompt = backend._tokenize(prompt_text)
    prompt_length = int(prompt.shape[1])
    positions = backend._text_positions(prompt_length, cursor.next_position, backend.device)

    prefix_len = int(cursor.prefix_positions.shape[0])
    near_len = int(memory.num_near)
    is_protokv = isinstance(memory, ProtoKVMemory)
    far_len = int(memory.config.prototypes * memory.config.pseudo_tokens) if is_protokv else 0
    past_visual_len = near_len + far_len

    if backend.device.type == "cuda":
        torch.cuda.synchronize(backend.device)
    t_query_start = time.perf_counter()
    if prebuilt_cache is not None:
        # Clone DynamicCache tensors shallowly only via new DynamicCache wrapper so
        # appending prompt tokens never mutates the caller's reusable cache.
        cache = DynamicCache()
        for layer_idx in range(backend.num_layers):
            k_l, v_l = prebuilt_cache[layer_idx]
            cache.update(k_l.clone(), v_l.clone(), layer_idx)
        base_bias = getattr(prebuilt_cache, backend._BIAS_ATTRIBUTE, None)
        if base_bias is not None:
            setattr(cache, backend._BIAS_ATTRIBUTE, base_bias.clone())
        if mass_bias_mode_override is not None and is_protokv and mass_bias_mode_override != memory.config.mass_bias_mode:
            s = int(memory.config.pseudo_tokens)
            k = int(memory.config.prototypes)
            if mass_bias_mode_override == "zero":
                far_raw = torch.zeros_like(memory.mass, dtype=torch.float32).masked_fill(memory.mass <= 0, -torch.inf)
            elif mass_bias_mode_override == "split_log_mass":
                far_raw = (memory.mass.float().clamp_min(1) / s).log().masked_fill(memory.mass <= 0, -torch.inf)
            else:
                far_raw = memory.mass.float().clamp_min(1).log().masked_fill(memory.mass <= 0, -torch.inf)
            far_bias = far_raw[:, :, None].expand(memory.banks, k, s).reshape(
                memory.num_layers, memory.num_kv_heads, k * s,
            )
            bias_mod = getattr(cache, backend._BIAS_ATTRIBUTE).clone()
            bias_mod[:, :, prefix_len + near_len:prefix_len + near_len + k * s] = far_bias
            setattr(cache, backend._BIAS_ATTRIBUTE, bias_mod)
    else:
        cache = build_cache_with_bias_override(backend, memory, cursor, mass_bias_mode_override)
    if backend.device.type == "cuda":
        torch.cuda.synchronize(backend.device)
    cache_build_seconds = time.perf_counter() - t_query_start

    # Prepare read-only attention accumulator hooks on prompt prefill pass.
    attn_stats: dict[str, Any] | None = None
    hook_handles = []
    layer_records: list[dict[str, float]] = []

    # Precompute device-resident masks for pre-t0 attribution
    near_pre_t0_mask: Tensor | None = None
    if max_pos_t_at_t0 is not None and near_len > 0:
        near_pre_t0_mask = (memory.near_positions[:, 0] <= max_pos_t_at_t0).to(backend.device)
    proto_t0_surviving: Tensor | None = None
    proto_pre_t0_anchor: Tensor | None = None
    proto_overwritten_t0: Tensor | None = None
    proto_reseeded_post_t0: Tensor | None = None
    proto_mass_f: Tensor | None = None
    proto_age_f: Tensor | None = None
    proto_abs_f: Tensor | None = None
    proto_distinct_steps_f: Tensor | None = None
    proto_max_gap_f: Tensor | None = None
    proto_ep_counts_f: dict[int, Tensor] = {}
    if capture_attention and is_protokv and far_len > 0:
        shape_lhk = (backend.num_layers, backend.num_kv_heads, memory.config.prototypes)
        proto_mass_f = memory.mass.detach().float().view(shape_lhk)
        proto_age_f = (memory.current_step - memory.updated_at).detach().float().view(shape_lhk)
        if hasattr(memory, "_diag"):
            proto_abs_f = memory._diag["gen_absorptions"].detach().float().view(shape_lhk)
            if "distinct_steps" in memory._diag:
                proto_distinct_steps_f = memory._diag["distinct_steps"].detach().float().view(shape_lhk)
                proto_max_gap_f = memory._diag["max_gap_steps"].detach().float().view(shape_lhk)
                for gap in EPISODE_GAP_THRESHOLDS:
                    key = f"episode_count_gap{gap}"
                    if key in memory._diag:
                        proto_ep_counts_f[gap] = memory._diag[key].detach().float().view(shape_lhk)
        if snapshot_t0 is not None:
            t0_active = (snapshot_t0.mass > 0).to(backend.device)
            t0_gen = snapshot_t0.generation.to(backend.device)
            cur_active = memory.mass > 0
            cur_pos_t = memory.source_positions[:, :, 0]
            surv = (t0_active & cur_active & (memory.generation == t0_gen))
            pre_anchor = (cur_active & (cur_pos_t <= snapshot_t0.max_source_pos_t))
            overwritten = (surv & (cur_pos_t > snapshot_t0.max_source_pos_t))
            reseeded = (cur_active & ~surv)
            proto_t0_surviving = surv.view(shape_lhk)
            proto_pre_t0_anchor = pre_anchor.view(shape_lhk)
            proto_overwritten_t0 = overwritten.view(shape_lhk)
            proto_reseeded_post_t0 = reseeded.view(shape_lhk)

    if capture_attention:
        gqa_group = backend.num_query_heads // backend.num_kv_heads
        near_start = prefix_len
        far_start = prefix_len + near_len
        prompt_start = prefix_len + past_visual_len

        def make_attn_hook(layer_idx: int):
            def _hook(module, args, output):
                if not isinstance(output, tuple) or len(output) < 2 or output[1] is None:
                    return output
                weights = output[1]  # [1, num_q_heads, Q, K_len]
                # Final prompt token drives the first answer token's logits.
                last = weights[0, :, -1, :].float()  # [num_q_heads, K_len]
                mean_last = last.mean(dim=0)         # [K_len]
                prefix_share = float(mean_last[:near_start].sum().item())
                near_share = float(mean_last[near_start:far_start].sum().item()) if near_len > 0 else 0.0
                far_share = float(mean_last[far_start:prompt_start].sum().item()) if far_len > 0 else 0.0
                prompt_share = float(mean_last[prompt_start:].sum().item())
                rec: dict[str, float] = {
                    "layer": float(layer_idx),
                    "prefix_share": prefix_share,
                    "near_share": near_share,
                    "far_share": far_share,
                    "prompt_share": prompt_share,
                }
                if near_pre_t0_mask is not None and near_len > 0:
                    near_vec = mean_last[near_start:far_start]
                    rec["near_pre_t0_share"] = float(near_vec[near_pre_t0_mask].sum().item())
                    rec["near_post_t0_share"] = float(near_vec[~near_pre_t0_mask].sum().item())
                if is_protokv and far_len > 0:
                    # Group query heads by KV head so prototype indices align exactly with banks!
                    kv_last = last.view(backend.num_kv_heads, gqa_group, -1).mean(dim=1)  # [H_kv, K_len]
                    far_kv = kv_last[:, far_start:prompt_start].view(
                        backend.num_kv_heads, memory.config.prototypes, memory.config.pseudo_tokens,
                    ).sum(dim=-1)  # [H_kv, K]
                    far_total_h = far_kv.sum(dim=-1, keepdim=True)  # [H_kv, 1]
                    far_prob = far_kv / far_total_h.clamp_min(1e-12)
                    ent = -(far_prob * far_prob.clamp_min(1e-12).log()).sum(dim=-1)
                    rec["far_eff_prototypes"] = float(ent.exp().mean().item())
                    k_slots = memory.config.prototypes
                    top_k = min(10, k_slots)
                    top_vals, top_idx = torch.topk(far_prob, k=top_k, dim=-1)
                    rec["far_top1_cond_share"] = float(top_vals[:, 0].mean().item())
                    rec["far_top5_cond_share"] = float(top_vals[:, :min(5, k_slots)].sum(dim=-1).mean().item())
                    rec["far_top10_cond_share"] = float(top_vals[:, :top_k].sum(dim=-1).mean().item())
                    top5_idx = top_idx[:, :min(5, k_slots)]
                    rec["top5_mean_mass"] = float(proto_mass_f[layer_idx].gather(1, top5_idx).mean().item())
                    rec["top5_mean_age"] = float(proto_age_f[layer_idx].gather(1, top5_idx).mean().item())
                    if proto_abs_f is not None:
                        rec["top5_mean_absorptions"] = float(proto_abs_f[layer_idx].gather(1, top5_idx).mean().item())
                    if proto_distinct_steps_f is not None:
                        rec["top5_mean_distinct_steps"] = float(
                            proto_distinct_steps_f[layer_idx].gather(1, top5_idx).mean().item()
                        )
                    if proto_max_gap_f is not None:
                        rec["top5_mean_max_gap_steps"] = float(
                            proto_max_gap_f[layer_idx].gather(1, top5_idx).mean().item()
                        )
                    for gap, ep_tensor in proto_ep_counts_f.items():
                        top5_ep = ep_tensor[layer_idx].gather(1, top5_idx)
                        rec[f"top5_mean_episode_count_gap{gap}"] = float(top5_ep.mean().item())
                        if gap == 12:
                            rec["top5_multi_episode_frac_gap12"] = float((top5_ep >= 2.0).float().mean().item())
                    if proto_t0_surviving is not None:
                        rec["far_t0_surviving_share"] = float(
                            (far_kv * proto_t0_surviving[layer_idx].float()).sum(dim=-1).mean().item()
                        )
                        rec["far_pre_t0_anchor_share"] = float(
                            (far_kv * proto_pre_t0_anchor[layer_idx].float()).sum(dim=-1).mean().item()
                        )
                        rec["far_overwritten_t0_share"] = float(
                            (far_kv * proto_overwritten_t0[layer_idx].float()).sum(dim=-1).mean().item()
                        )
                        rec["far_reseeded_post_t0_share"] = float(
                            (far_kv * proto_reseeded_post_t0[layer_idx].float()).sum(dim=-1).mean().item()
                        )
                        rec["top5_pre_t0_anchor_frac"] = float(
                            proto_pre_t0_anchor[layer_idx].gather(1, top5_idx).float().mean().item()
                        )
                layer_records.append(rec)
                # Drop full attention weights tensor so HuggingFace does not accumulate
                # 28 x (Q, K_len) matrices across all layers simultaneously.
                return (output[0], None) + output[2:]
            return _hook

        for layer_idx, layer in enumerate(backend.model.model.language_model.layers):
            hook_handles.append(layer.self_attn.register_forward_hook(make_attn_hook(layer_idx)))

    t_prefill_start = time.perf_counter()
    try:
        out = backend._forward(prompt, positions, cache, output_attentions=capture_attention)
    finally:
        for handle in hook_handles:
            handle.remove()

    first_logits = out.logits[:, -1].float()  # [1, vocab]
    log_probs = F.log_softmax(first_logits, dim=-1)

    if capture_attention and layer_records:
        keys_to_avg = [k for k in layer_records[0].keys() if k != "layer"]
        attn_stats = {
            "num_layers": len(layer_records),
            "overall": {
                k: float(sum(r[k] for r in layer_records) / len(layer_records))
                for k in keys_to_avg
            },
            "by_depth": {},
        }
        depth_keys = (
            "prefix_share",
            "near_share",
            "far_share",
            "prompt_share",
            "far_eff_prototypes",
            "far_top1_cond_share",
            "far_top5_cond_share",
            "far_top10_cond_share",
            "far_pre_t0_anchor_share",
            "far_overwritten_t0_share",
            "far_reseeded_post_t0_share",
            "top5_mean_mass",
            "top5_mean_age",
            "top5_mean_absorptions",
            "top5_pre_t0_anchor_frac",
            "top5_mean_distinct_steps",
            "top5_mean_episode_count_gap12",
            "top5_multi_episode_frac_gap12",
        )
        for bucket in ("early", "mid", "late"):
            part = [r for r in layer_records if _layer_bucket(int(r["layer"]), backend.num_layers) == bucket]
            if part:
                attn_stats["by_depth"][bucket] = {
                    k: float(sum(r[k] for r in part) / len(part))
                    for k in depth_keys
                    if k in part[0]
                }
        if near_pre_t0_mask is not None:
            attn_stats["near_pre_t0_token_frac"] = float(near_pre_t0_mask.float().mean().item())
        elif near_len == 0 and max_pos_t_at_t0 is not None:
            attn_stats["near_pre_t0_token_frac"] = 0.0

    # Greedy decoding from the prefill output (identical to QwenBackend.evaluate_question).
    generated_ids: list[int] = []
    ttft_seconds = 0.0
    prompt_prefill_seconds = 0.0
    if max_new_tokens > 0:
        next_position = cursor.next_position + prompt_length
        eos = backend.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        processor = RepetitionPenaltyLogitsProcessor(float(repetition_penalty)) if repetition_penalty != 1.0 else None
        seen_ids = prompt.clone() if processor is not None else None
        cur_out = out
        for step_idx in range(max_new_tokens):
            if processor is not None:
                scores = processor(seen_ids, cur_out.logits[:, -1].float())
                token = scores.argmax(-1, keepdim=True)
            else:
                token = cur_out.logits[:, -1].argmax(-1, keepdim=True)
            token_id = int(token.item())
            if step_idx == 0:
                if backend.device.type == "cuda":
                    torch.cuda.synchronize(backend.device)
                now = time.perf_counter()
                ttft_seconds = now - t_query_start
                prompt_prefill_seconds = now - t_prefill_start
            if token_id in eos_ids:
                break
            generated_ids.append(token_id)
            if step_idx + 1 < max_new_tokens:
                if seen_ids is not None:
                    seen_ids = torch.cat((seen_ids, token), dim=1)
                step_pos = backend._text_positions(1, next_position, backend.device)
                cur_out = backend._forward(token, step_pos, cur_out.past_key_values)
                next_position += 1
        prediction = backend.processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    else:
        prediction = ""

    if backend.device.type == "cuda":
        torch.cuda.synchronize(backend.device)
    e2e_seconds = time.perf_counter() - t_query_start

    # Exact teacher NLL for answer and candidate choices.
    def _score_candidate(text: str) -> float:
        cand_ids = backend._tokenize(text)
        if cand_ids.shape[1] == 0:
            raise ValueError(f"Empty tokenization for candidate: {text!r}")
        if cand_ids.shape[1] == 1:
            return float(-log_probs[0, int(cand_ids[0, 0].item())].item())
        # Multi-token fallback via teacher forcing on a fresh disposable cache.
        teacher_ids = torch.cat((prompt, cand_ids), dim=1)
        t_pos = backend._text_positions(teacher_ids.shape[1], cursor.next_position, backend.device)
        t_cache = build_cache_with_bias_override(backend, memory, cursor, mass_bias_mode_override)
        t_out = backend._forward(teacher_ids, t_pos, t_cache)
        logits = t_out.logits[0, prompt_length - 1:-1].float()
        return float(F.cross_entropy(logits, cand_ids[0]).item())

    answer_nll = _score_candidate(answer) if answer is not None else None
    choice_nlls: dict[str, float] | None = None
    choice_pred: str | None = None
    choice_probs: dict[str, float] | None = None
    if choices:
        choice_nlls = {c: _score_candidate(c) for c in choices}
        choice_pred = min(choice_nlls.keys(), key=lambda c: choice_nlls[c])
        min_nll = min(choice_nlls.values())
        weights = {c: math.exp(-(v - min_nll)) for c, v in choice_nlls.items()}
        z = sum(weights.values())
        choice_probs = {c: float(w / z) for c, w in weights.items()}

    return {
        "prediction": prediction,
        "generated_ids": generated_ids,
        "nll": answer_nll,
        "choice_nlls": choice_nlls,
        "choice_probs": choice_probs,
        "choice_prediction": choice_pred,
        "attention_diagnostics": attn_stats,
        "query_cache_build_seconds": cache_build_seconds,
        "prompt_prefill_seconds": prompt_prefill_seconds,
        "ttft_seconds": ttft_seconds,
        "e2e_latency_seconds": e2e_seconds,
    }
