"""Independent implementation of ProtoKV Algorithms 1--4 (arXiv:2606.26762v1).

Paper defaults are retained; unspecified engineering choices are explicit in
ProtoKVConfig. Here 4k means 4000, not 4096. Frame delimiters share the bounded
near capacity but are dropped on eviction, whereas visual tokens enter far
memory. The separately retained model prefix is outside this module's budget.

Maintenance never seeds previously unused slots: this reconciles Algorithm 2
with the paper's gradual-fill initialization. Retired slots use distinct recent
near visual tokens, cycling if necessary. Merge ordering is lexicographic;
spatial covariance uses old masses and the pooled-covariance identity. Warm-up
means eligible post-EMA residual updates, not frames. Every warm-up observation
is replayed after the fixed codebooks are fitted, except observations belonging
to a subsequently recycled prototype generation. No future data is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import math
import weakref

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class ProtoKVConfig:
    near_tokens: int = 1000
    prototypes: int = 375
    pseudo_tokens: int = 8
    subspaces: int = 8
    codewords: int = 16
    beam_size: int = 32
    key_rate: float = .05
    value_rate: float = .05
    spatial_rate: float = .05
    spatial_weight: float = .1
    idle_weight: float = .01
    idle_threshold: int = 120
    decay_rate: float = .05
    merge_key_threshold: float = .20
    merge_value_threshold: float = .25
    warmup_residuals: int = 256
    reservoir_size: int = 512
    smoothing: float = 1e-6
    covariance_jitter: float = 1e-4
    kmeans_epochs: int = 5
    kmeans_batch_size: int = 64
    seed: int = 0
    maintenance_unit: str = "token"
    reseed_on_merge: bool = True
    mass_bias_mode: str = "log_mass"
    anchor_mode: str = "max_order"
    ingest_mode: str = "protokv"
    value_update_mode: str = "ema"
    residual_mode: str = "pq_beam"
    assignment_layer_group: int = 1
    center_dtype: str = "float32"

    def __post_init__(self):
        integer_positive = ("prototypes", "pseudo_tokens", "subspaces", "codewords", "beam_size",
                            "warmup_residuals", "reservoir_size", "kmeans_epochs", "kmeans_batch_size")
        for name in integer_positive:
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.near_tokens, int) or self.near_tokens < 0:
            raise ValueError("near_tokens must be a nonnegative integer")
        if self.beam_size < self.pseudo_tokens or self.codewords ** self.subspaces < self.pseudo_tokens:
            raise ValueError("Beam and available PQ combinations must accommodate pseudo_tokens")
        if self.reservoir_size < self.warmup_residuals:
            raise ValueError("reservoir_size must retain all warm-up residuals for exact histogram replay")
        if self.idle_threshold < 0:
            raise ValueError("idle_threshold must be nonnegative")
        for name in ("key_rate", "value_rate", "spatial_rate", "decay_rate"):
            if not math.isfinite(getattr(self, name)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0,1]")
        for name in ("smoothing", "covariance_jitter"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        for name in ("spatial_weight", "idle_weight", "merge_key_threshold", "merge_value_threshold"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.maintenance_unit not in ("token", "step"):
            raise ValueError("maintenance_unit must be 'token' or 'step'")
        if not isinstance(self.reseed_on_merge, bool):
            raise ValueError("reseed_on_merge must be a boolean")
        if self.mass_bias_mode not in ("log_mass", "split_log_mass"):
            raise ValueError("mass_bias_mode must be 'log_mass' or 'split_log_mass'")
        if self.anchor_mode not in ("max_order", "latest_absorbed"):
            raise ValueError("anchor_mode must be 'max_order' or 'latest_absorbed'")
        if self.ingest_mode not in ("protokv", "near"):
            raise ValueError("ingest_mode must be 'protokv' or 'near'")
        if self.value_update_mode not in ("ema", "running_mean"):
            raise ValueError("value_update_mode must be 'ema' or 'running_mean'")
        if self.residual_mode not in ("pq_beam", "zero"):
            raise ValueError("residual_mode must be 'pq_beam' or 'zero'")
        if self.center_dtype not in ("float32", "bfloat16", "float16"):
            raise ValueError("center_dtype must be 'float32', 'bfloat16', or 'float16'")

    @property
    def context_tokens(self):
        return self.near_tokens + self.prototypes * self.pseudo_tokens


_CENTER_DTYPES: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


# Module-level WeakKeyDictionary holding transient per-instance CUDA Graphs for the
# steady-state compress() loop. Entries carry zero persistent KV information across
# steps (all inputs are overwritten every call), never appear in `vars(self)` or
# `storage_bytes()`, do not interfere with `copy.deepcopy()`, and are freed automatically
# when the `ProtoKVMemory` instance is garbage-collected.
_STEP_GRAPH_CACHE: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


@torch.jit.script
def _jit_step_assign_and_update(
    kc: Tensor,
    vc: Tensor,
    kc_norm: Tensor,
    kc_norm2: Tensor,
    state8: Tensor,
    idle_pen: Tensor,
    keys_f: Tensor,
    vals_f: Tensor,
    k_norms: Tensor,
    sp_x: Tensor,
    sp_y: Tensor,
    key_rate: float,
    value_rate: float,
    spatial_rate: float,
    spatial_weight: float,
    jitter: float,
    compute_residuals: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Steady-state per-token assignment + EMA + spatial covariance loop (C++ TorchScript).

    `state8` packs `[sm_x, sm_y, c00, c01, c11, inv00, inv11, inv01]` along dim -1
    to cut per-token gather/scatter launches by 8x and make the loop CUDA-Graph-safe.
    """
    b = kc.shape[0]
    vis_count = keys_f.shape[1]
    dim = kc.shape[2]
    one_minus_sr = 1.0 - spatial_rate
    jitter2 = jitter * jitter
    slots_tb = torch.empty((vis_count, b), device=kc.device, dtype=torch.long)
    if compute_residuals:
        res_k_tbd = torch.empty((vis_count, b, dim), device=kc.device, dtype=torch.float32)
        res_v_tbd = torch.empty((vis_count, b, dim), device=kc.device, dtype=torch.float32)
    else:
        res_k_tbd = torch.empty((0, b, dim), device=kc.device, dtype=torch.float32)
        res_v_tbd = torch.empty((0, b, dim), device=kc.device, dtype=torch.float32)
    zero_1 = torch.zeros((b, 1), device=kc.device, dtype=torch.float32)

    for t in range(vis_count):
        k_t = keys_f[:, t]
        v_t = vals_f[:, t]
        sx_t = sp_x[t]
        sy_t = sp_y[t]

        dot = torch.bmm(kc, k_t.unsqueeze(-1)).squeeze(-1)
        score = -(dot / (kc_norm * k_norms[:, t:t + 1]).clamp_min(1e-8))
        dx = sx_t - state8[:, :, 0]
        dy = sy_t - state8[:, :, 1]
        quad = (
            state8[:, :, 5] * dx * dx
            + state8[:, :, 6] * dy * dy
            + state8[:, :, 7] * (dx * dy)
        ).clamp_min(0.0).sqrt()
        score = score + spatial_weight * quad + idle_pen
        slot = score.argmin(-1)
        slots_tb[t] = slot

        slot_1 = slot.unsqueeze(1)
        slot_d = slot_1.unsqueeze(2).expand(b, 1, dim)

        old_kc = kc.gather(1, slot_d).squeeze(1)
        new_kc = torch.lerp(old_kc, k_t, key_rate)
        kc.scatter_(1, slot_d, new_kc.unsqueeze(1))
        new_kn2 = (new_kc * new_kc).sum(-1, keepdim=True)
        kc_norm2.scatter_(1, slot_1, new_kn2)
        kc_norm.scatter_(1, slot_1, new_kn2.sqrt())

        old_vc = vc.gather(1, slot_d).squeeze(1)
        new_vc = torch.lerp(old_vc, v_t, value_rate)
        vc.scatter_(1, slot_d, new_vc.unsqueeze(1))
        if compute_residuals:
            res_k_tbd[t] = k_t - new_kc
            res_v_tbd[t] = v_t - new_vc

        slot_8 = slot_1.unsqueeze(2).expand(b, 1, 8)
        st = state8.gather(1, slot_8).squeeze(1)
        sx_b = sx_t.expand(b)
        sy_b = sy_t.expand(b)
        new_sx = torch.lerp(st[:, 0], sx_b, spatial_rate)
        new_sy = torch.lerp(st[:, 1], sy_b, spatial_rate)
        d0 = sx_t - new_sx
        d1 = sy_t - new_sy
        nc00 = one_minus_sr * st[:, 2] + spatial_rate * (d0 * d0)
        nc01 = one_minus_sr * st[:, 3] + spatial_rate * (d0 * d1)
        nc11 = one_minus_sr * st[:, 4] + spatial_rate * (d1 * d1)
        ca = nc00 + jitter
        cd = nc11 + jitter
        cdet = (ca * cd - nc01 * nc01).clamp_min(jitter2)
        new_st = torch.stack(
            (new_sx, new_sy, nc00, nc01, nc11, cd / cdet, ca / cdet, (-2.0 * nc01) / cdet),
            dim=-1,
        )
        state8.scatter_(1, slot_8, new_st.unsqueeze(1))
        idle_pen.scatter_(1, slot_1, zero_1)

    return slots_tb, res_k_tbd, res_v_tbd


@torch.jit.script
def _jit_step_assign_and_update_lowp(
    kc: Tensor,
    vc: Tensor,
    kc_f: Tensor,
    kc_norm: Tensor,
    kc_norm2: Tensor,
    state8: Tensor,
    idle_pen: Tensor,
    keys_f: Tensor,
    vals_f: Tensor,
    k_norms: Tensor,
    sp_x: Tensor,
    sp_y: Tensor,
    key_rate: float,
    value_rate: float,
    spatial_rate: float,
    spatial_weight: float,
    jitter: float,
    compute_residuals: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Low-precision (bf16/fp16) center variant of `_jit_step_assign_and_update`.

    Stores updated centers back in `kc.dtype`/`vc.dtype` on every token update so
    EMA quantization and rounding behavior faithfully matches persistent storage.
    """
    b = kc.shape[0]
    vis_count = keys_f.shape[1]
    dim = kc.shape[2]
    one_minus_sr = 1.0 - spatial_rate
    jitter2 = jitter * jitter
    slots_tb = torch.empty((vis_count, b), device=kc.device, dtype=torch.long)
    if compute_residuals:
        res_k_tbd = torch.empty((vis_count, b, dim), device=kc.device, dtype=torch.float32)
        res_v_tbd = torch.empty((vis_count, b, dim), device=kc.device, dtype=torch.float32)
    else:
        res_k_tbd = torch.empty((0, b, dim), device=kc.device, dtype=torch.float32)
        res_v_tbd = torch.empty((0, b, dim), device=kc.device, dtype=torch.float32)
    zero_1 = torch.zeros((b, 1), device=kc.device, dtype=torch.float32)

    for t in range(vis_count):
        k_t = keys_f[:, t]
        v_t = vals_f[:, t]
        sx_t = sp_x[t]
        sy_t = sp_y[t]

        dot = torch.bmm(kc_f, k_t.unsqueeze(-1)).squeeze(-1)
        score = -(dot / (kc_norm * k_norms[:, t:t + 1]).clamp_min(1e-8))
        dx = sx_t - state8[:, :, 0]
        dy = sy_t - state8[:, :, 1]
        quad = (
            state8[:, :, 5] * dx * dx
            + state8[:, :, 6] * dy * dy
            + state8[:, :, 7] * (dx * dy)
        ).clamp_min(0.0).sqrt()
        score = score + spatial_weight * quad + idle_pen
        slot = score.argmin(-1)
        slots_tb[t] = slot

        slot_1 = slot.unsqueeze(1)
        slot_d = slot_1.unsqueeze(2).expand(b, 1, dim)

        old_kc_f = kc.gather(1, slot_d).squeeze(1).float()
        new_kc = torch.lerp(old_kc_f, k_t, key_rate).to(kc.dtype)
        kc.scatter_(1, slot_d, new_kc.unsqueeze(1))
        new_kc_f = new_kc.float()
        kc_f.scatter_(1, slot_d, new_kc_f.unsqueeze(1))
        new_kn2 = (new_kc_f * new_kc_f).sum(-1, keepdim=True)
        kc_norm2.scatter_(1, slot_1, new_kn2)
        kc_norm.scatter_(1, slot_1, new_kn2.sqrt())

        old_vc_f = vc.gather(1, slot_d).squeeze(1).float()
        new_vc = torch.lerp(old_vc_f, v_t, value_rate).to(vc.dtype)
        vc.scatter_(1, slot_d, new_vc.unsqueeze(1))
        if compute_residuals:
            res_k_tbd[t] = k_t - new_kc_f
            res_v_tbd[t] = v_t - new_vc.float()

        slot_8 = slot_1.unsqueeze(2).expand(b, 1, 8)
        st = state8.gather(1, slot_8).squeeze(1)
        sx_b = sx_t.expand(b)
        sy_b = sy_t.expand(b)
        new_sx = torch.lerp(st[:, 0], sx_b, spatial_rate)
        new_sy = torch.lerp(st[:, 1], sy_b, spatial_rate)
        d0 = sx_t - new_sx
        d1 = sy_t - new_sy
        nc00 = one_minus_sr * st[:, 2] + spatial_rate * (d0 * d0)
        nc01 = one_minus_sr * st[:, 3] + spatial_rate * (d0 * d1)
        nc11 = one_minus_sr * st[:, 4] + spatial_rate * (d1 * d1)
        ca = nc00 + jitter
        cd = nc11 + jitter
        cdet = (ca * cd - nc01 * nc01).clamp_min(jitter2)
        new_st = torch.stack(
            (new_sx, new_sy, nc00, nc01, nc11, cd / cdet, ca / cdet, (-2.0 * nc01) / cdet),
            dim=-1,
        )
        state8.scatter_(1, slot_8, new_st.unsqueeze(1))
        idle_pen.scatter_(1, slot_1, zero_1)

    return slots_tb, res_k_tbd, res_v_tbd


def decode_residual_modes(histograms: Tensor, codebooks: Tensor, modes: int,
                          beam_size: int, smoothing: float = 1e-6) -> Tensor:
    """Batched Algorithm 3: [B,K,G,C], [B,G,C,d] -> [B,K,S,G*d].

    Stable sorting resolves equal scores by the previous beam rank then code
    index. Key and value callers decode separately and pair results by rank.
    """
    b, k, groups, codes = histograms.shape
    sub_dim = codebooks.shape[-1]
    if b == 0 or k == 0:
        return codebooks.new_empty((b, k, modes, groups * sub_dim))
    device = histograms.device
    probabilities = histograms.float() + smoothing
    logp = (probabilities / probabilities.sum(-1, keepdim=True)).log()

    parents_hist: list[Tensor] = []
    codes_hist: list[Tensor] = []

    # Group 0: initial beam has width 1 and score 0, so expanded == logp[:, :, 0, :].
    keep0 = min(modes if groups == 1 else beam_size, codes)
    s0_all, i0_all = torch.sort(logp[:, :, 0, :], dim=-1, descending=True, stable=True)
    scores = s0_all[..., :keep0]
    idx0 = i0_all[..., :keep0]
    parents_hist.append(torch.zeros_like(idx0))
    codes_hist.append(idx0)

    for group in range(1, groups - 1):
        expanded = (scores[..., None] + logp[:, :, group, None, :]).flatten(-2)
        keep = min(beam_size, expanded.shape[-1])
        s_all, i_all = torch.sort(expanded, dim=-1, descending=True, stable=True)
        indices = i_all[..., :keep]
        parents_hist.append(indices // codes)
        codes_hist.append(indices % codes)
        scores = s_all[..., :keep]

    if groups > 1:
        # Exact final-group pruning: since `scores` and `lp_s` are descending and
        # stably ordered by ascending parent/code index on ties, only the top
        # `min(modes, B)` parents x top `min(modes, C)` codes can enter the top
        # `modes` beams (reduces final sort from 512 -> 64 elements bit-exactly).
        mp = min(modes, scores.shape[-1])
        mc = min(modes, codes)
        lp_s, lp_i = torch.sort(logp[:, :, groups - 1, :], dim=-1, descending=True, stable=True)
        lp_sm, lp_im = lp_s[..., :mc], lp_i[..., :mc]
        exp_last = (scores[..., :mp, None] + lp_sm[:, :, None, :]).flatten(-2)
        _, idx_last = torch.sort(exp_last, dim=-1, descending=True, stable=True)
        idx_last = idx_last[..., :modes]
        parents_hist.append(idx_last // mc)
        codes_hist.append(lp_im.gather(2, idx_last % mc))

    # Backtrack only the top `modes` beams instead of gathering full `beam_size` tuples each group.
    beam_idx = torch.arange(modes, device=device, dtype=torch.long).view(1, 1, modes).expand(b, k, modes)
    final_codes: list[Tensor] = [beam_idx] * groups
    for group in range(groups - 1, -1, -1):
        final_codes[group] = codes_hist[group].gather(2, beam_idx)
        if group > 0:
            beam_idx = parents_hist[group].gather(2, beam_idx)

    tuples = torch.stack(final_codes, dim=-1)  # [b, k, modes, groups]
    bg_offset = (
        torch.arange(b, device=device, dtype=torch.long)[:, None, None, None] * groups
        + torch.arange(groups, device=device, dtype=torch.long)[None, None, None, :]
    )
    flat_idx = (bg_offset * codes + tuples).reshape(-1)
    return codebooks.reshape(b * groups * codes, sub_dim).index_select(0, flat_idx).reshape(b, k, modes, groups * sub_dim)


class ProtoKVMemory:
    """Independent per-layer/KV-head banks; raw keys are before RoPE.

    Centers default to float32 (configurable via ``center_dtype``), spatial
    statistics and PQ codebooks are float32, PQ histograms and per-slot integer
    metadata use int32, merge candidates are stored as canonical sorted sparse
    edges (0 bytes when empty), and warm-up scratch buffers are freed once all
    banks fit their codebooks. Exact near KV retains the requested model dtype;
    all public materialization is read-only and casts synthesized KV back.
    """

    def __init__(self, config: ProtoKVConfig, num_layers: int, num_kv_heads: int,
                 head_dim: int, feature_dim: int = 0, device="cpu", dtype=torch.float32):
        if min(num_layers, num_kv_heads, head_dim) < 1 or head_dim % config.subspaces:
            raise ValueError("Positive dimensions and head_dim divisible by PQ subspaces are required")
        if not torch.empty(0, dtype=dtype).is_floating_point():
            raise TypeError("KV dtype must be floating point")
        if getattr(config, "assignment_layer_group", 1) > 1 and num_layers % config.assignment_layer_group != 0:
            raise ValueError("num_layers must be divisible by assignment_layer_group")
        self.config, self.num_layers, self.num_kv_heads = config, num_layers, num_kv_heads
        self.head_dim, self.feature_dim = head_dim, feature_dim
        self.banks = num_layers * num_kv_heads
        b, k, g, c, r = self.banks, config.prototypes, config.subspaces, config.codewords, config.reservoir_size
        center_t_dtype = _CENTER_DTYPES[config.center_dtype]
        def zeros(*shape, dtype=torch.float32):
            return torch.zeros(shape, device=device, dtype=dtype)
        self.near_keys = zeros(num_layers, num_kv_heads, 0, head_dim, dtype=dtype)
        self.near_values = torch.empty_like(self.near_keys)
        self.near_positions = zeros(0, 3, dtype=torch.long)
        self.near_visual = zeros(0, dtype=torch.bool)
        self.near_spatial = zeros(0, 2)
        self.near_source_order = zeros(0, dtype=torch.long)
        self.key_centers = zeros(b, k, head_dim, dtype=center_t_dtype)
        self.value_centers = zeros(b, k, head_dim, dtype=center_t_dtype)
        self.mass = zeros(b, k, dtype=torch.int32)
        self.spatial_mean = zeros(b, k, 2)
        self.spatial_covariance = torch.eye(2, device=device).expand(b, k, 2, 2).clone()
        self.updated_at = torch.full((b, k), -1, device=device, dtype=torch.int32)
        self.source_order = torch.full_like(self.updated_at, -1)
        self.source_positions = zeros(b, k, 3, dtype=torch.int32)
        self.ever_used = zeros(b, k, dtype=torch.bool)
        self.generation = zeros(b, k, dtype=torch.int32)
        self.residual_count = zeros(b, k, dtype=torch.int32)
        self.codebooks_ready = zeros(b, dtype=torch.bool)
        self.warmup_count = zeros(b, dtype=torch.long)
        if config.residual_mode == "zero":
            # Center-only mode: allocate 0-byte empty PQ histograms, codebooks,
            # and warm-up scratch buffers.
            self.key_histograms = torch.empty((0, 0, g, c), device=device, dtype=torch.int32)
            self.value_histograms = torch.empty((0, 0, g, c), device=device, dtype=torch.int32)
            self.key_codebooks = torch.empty((0, g, c, head_dim // g), device=device, dtype=torch.float32)
            self.value_codebooks = torch.empty((0, g, c, head_dim // g), device=device, dtype=torch.float32)
            self.warmup_keys = torch.empty((0, 0, head_dim), device=device, dtype=torch.float32)
            self.warmup_values = torch.empty((0, 0, head_dim), device=device, dtype=torch.float32)
            self.warmup_slots = torch.empty((0, 0), device=device, dtype=torch.int32)
            self.warmup_generations = torch.empty((0, 0), device=device, dtype=torch.int32)
        else:
            self.key_histograms = zeros(b, k, g, c, dtype=torch.int32)
            self.value_histograms = zeros(b, k, g, c, dtype=torch.int32)
            self.key_codebooks, self.value_codebooks = zeros(b, g, c, head_dim // g), zeros(b, g, c, head_dim // g)
            self.warmup_keys, self.warmup_values = zeros(b, r, head_dim), zeros(b, r, head_dim)
            self.warmup_slots = torch.full((b, r), -1, device=device, dtype=torch.int32)
            self.warmup_generations = torch.full_like(self.warmup_slots, -1)
        # Canonical sorted sparse undirected merge-candidate edges (first < second).
        # Occupies 0 bytes when no eligible pairs exist, eliminating the O(B*K^2) bool cache.
        self._merge_pair_banks = zeros(0, dtype=torch.int32)
        self._merge_pair_first = zeros(0, dtype=torch.int32)
        self._merge_pair_second = zeros(0, dtype=torch.int32)
        self.merge_candidate_count = zeros(b, dtype=torch.long)
        self._bank_indices = torch.arange(b, device=device)
        self.current_step = 0
        self._last_decay_step = -1
        self._defer_pair_refresh = False
        self.ingested_tokens = self.absorbed_visual_tokens = self.dropped_tokens = 0
        self.assignment_decisions = self.merges = self.reseeds = self.decays = 0

    @property
    def merge_candidates(self) -> Tensor:
        """On-demand symmetric [B, K, K] bool pair matrix (not stored persistently)."""
        mat = torch.zeros(
            (self.banks, self.config.prototypes, self.config.prototypes),
            device=self.device,
            dtype=torch.bool,
        )
        if self._merge_pair_banks.numel() > 0:
            eb = self._merge_pair_banks.long()
            ef = self._merge_pair_first.long()
            es = self._merge_pair_second.long()
            mat[eb, ef, es] = True
            mat[eb, es, ef] = True
        return mat

    def _recompute_merge_candidate_count(self) -> None:
        self.merge_candidate_count.zero_()
        n = self._merge_pair_banks.numel()
        if n > 0:
            self.merge_candidate_count.scatter_add_(
                0,
                self._merge_pair_banks.long(),
                torch.full((n,), 2, device=self.device, dtype=self.merge_candidate_count.dtype),
            )

    def _clear_merge_pairs_for_slots(self, dirty_slots: Tensor) -> None:
        if self._merge_pair_banks.numel() == 0:
            return
        eb = self._merge_pair_banks.long()
        ef = self._merge_pair_first.long()
        es = self._merge_pair_second.long()
        keep = ~(dirty_slots[eb, ef] | dirty_slots[eb, es])
        if not bool(keep.all().item()):
            self._merge_pair_banks = self._merge_pair_banks[keep]
            self._merge_pair_first = self._merge_pair_first[keep]
            self._merge_pair_second = self._merge_pair_second[keep]
            self._recompute_merge_candidate_count()

    def _clear_merge_pairs_for_pairs(self, banks: Tensor, slots: Tensor) -> None:
        if self._merge_pair_banks.numel() == 0 or banks.numel() == 0:
            return
        dirty_slots = torch.zeros((self.banks, self.config.prototypes), device=self.device, dtype=torch.bool)
        dirty_slots[banks, slots] = True
        self._clear_merge_pairs_for_slots(dirty_slots)

    def _add_merge_pairs(self, new_b: Tensor, new_i: Tensor, new_j: Tensor) -> None:
        if new_b.numel() == 0:
            return
        u = torch.minimum(new_i, new_j)
        v = torch.maximum(new_i, new_j)
        valid = u < v
        if not bool(valid.all().item()):
            new_b, u, v = new_b[valid], u[valid], v[valid]
        if new_b.numel() == 0:
            return
        k = self.config.prototypes
        k2 = k * k
        new_keys = (new_b.long() * k + u.long()) * k + v.long()
        if self._merge_pair_banks.numel() > 0:
            old_keys = (
                (self._merge_pair_banks.long() * k + self._merge_pair_first.long()) * k
                + self._merge_pair_second.long()
            )
            all_keys = torch.cat((old_keys, new_keys))
        else:
            all_keys = new_keys
        uniq = torch.unique(all_keys, sorted=True)
        ub = uniq // k2
        rem = uniq % k2
        self._merge_pair_banks = ub.to(torch.int32)
        self._merge_pair_first = (rem // k).to(torch.int32)
        self._merge_pair_second = (rem % k).to(torch.int32)
        self._recompute_merge_candidate_count()

    @property
    def device(self):
        return self.near_keys.device

    @property
    def dtype(self):
        return self.near_keys.dtype

    @property
    def num_near(self):
        return self.near_keys.shape[2]

    @property
    def num_prototypes(self):
        return self.config.prototypes

    def clone(self):
        return copy.deepcopy(self)

    def begin_frame(self, step: int):
        if not isinstance(step, int) or step < self.current_step:
            raise ValueError("Frame steps must be monotonic integers")
        self.current_step = step

    @torch.no_grad()
    def append(self, keys, values, positions, is_visual, features_sum=None, features_count=None, spatial=None):
        if keys.ndim != 4 or values.shape != keys.shape or tuple(keys.shape[:2]) != (self.num_layers, self.num_kv_heads) or keys.shape[-1] != self.head_dim:
            raise ValueError("KV must have shape [layers, KV heads, tokens, head_dim]")
        n = keys.shape[2]
        if positions.shape != (n, 3) or is_visual.shape != (n,) or is_visual.dtype != torch.bool:
            raise ValueError("Expected integer positions [tokens,3] and boolean visual mask [tokens]")
        if positions.is_floating_point() or positions.is_complex():
            raise TypeError("RoPE positions must be integers")
        if not torch.isfinite(keys).all() or not torch.isfinite(values).all():
            raise ValueError("KV must be finite")
        mask = is_visual.to(self.device)
        if spatial is None:
            spatial = torch.zeros((n, 2), device=self.device)
            # A backend append is one complete frame; image positions contain
            # a common text offset, removed by per-frame min/max normalization.
            if mask.any():
                xy = positions.to(self.device)[mask][:, [2, 1]].float()
                xy = (xy - xy.amin(0)) / (xy.amax(0) - xy.amin(0)).clamp_min(1)
                spatial[mask] = xy
        spatial = spatial.to(device=self.device, dtype=torch.float32)
        if spatial.shape != (n, 2) or not torch.isfinite(spatial).all() or (spatial < 0).any() or (spatial > 1).any():
            raise ValueError("Normalized spatial coordinates must be finite [tokens,2] in [0,1]")
        self.near_keys = torch.cat((self.near_keys, keys.detach().to(self.near_keys)), 2)
        self.near_values = torch.cat((self.near_values, values.detach().to(self.near_values)), 2)
        self.near_positions = torch.cat((self.near_positions, positions.detach().to(self.near_positions)))
        self.near_visual = torch.cat((self.near_visual, mask))
        self.near_spatial = torch.cat((self.near_spatial, spatial))
        self.near_source_order = torch.cat((self.near_source_order, torch.arange(self.ingested_tokens, self.ingested_tokens + n, device=self.device)))
        self.ingested_tokens += n

    def observe_near(self, sum_values, counts):
        """Attention histories are intentionally unused by unmodified ProtoKV."""

    def _refresh_pairs(self, banks, slots):
        if banks.numel() == 0:
            return
        kt2 = self.config.merge_key_threshold ** 2
        vt2 = self.config.merge_value_threshold ** 2
        n = banks.numel()
        if kt2 <= 0.0 or vt2 <= 0.0:
            self._clear_merge_pairs_for_pairs(banks, slots)
            return
        kc_all = (self.key_centers if (banks is self._bank_indices) else self.key_centers[banks]).float()
        kc_slot = self.key_centers[banks, slots].float()  # [N, D]
        mass_b = self.mass if (banks is self._bank_indices) else self.mass[banks]
        slot_active = mass_b[torch.arange(n, device=self.device), slots] > 0  # [N]
        # Two-stage exact screening: fast GEMM dot-product screen with generous FP32
        # rounding margin, followed by exact (a - b)^2.sum(-1) verification only on
        # surviving candidate pairs (typically 0 pairs).
        k_norm2 = kc_all.square().sum(-1)  # [N, K]
        s_norm2 = kc_slot.square().sum(-1, keepdim=True)  # [N, 1]
        dot = torch.bmm(kc_all, kc_slot.unsqueeze(-1)).squeeze(-1)  # [N, K]
        kd_approx = k_norm2 + s_norm2 - 2.0 * dot
        screen = (
            (kd_approx < kt2 + 1e-3 * (k_norm2 + s_norm2) + 1e-5)
            & (mass_b > 0)
            & slot_active[:, None]
        )
        screen[torch.arange(n, device=self.device), slots] = False
        cand_row, cand_j = torch.where(screen)
        self._clear_merge_pairs_for_pairs(banks, slots)
        if cand_row.numel() == 0:
            return
        cand_b = banks[cand_row]
        cand_i = slots[cand_row]
        exact_kd = (self.key_centers[cand_b, cand_i].float() - self.key_centers[cand_b, cand_j].float()).square().sum(-1)
        exact_vd = (self.value_centers[cand_b, cand_i].float() - self.value_centers[cand_b, cand_j].float()).square().sum(-1)
        exact_ok = (exact_kd < kt2) & (exact_vd < vt2)
        if exact_ok.any():
            self._add_merge_pairs(cand_b[exact_ok], cand_i[exact_ok], cand_j[exact_ok])

    def _refresh_dirty_slots(self, dirty_slots: Tensor, key_norm2: Tensor | None = None):
        """Exact batched sparse pair-cache refresh for all dirty (bank, slot) entries at a step boundary."""
        if not dirty_slots.any():
            return
        kt2 = self.config.merge_key_threshold ** 2
        vt2 = self.config.merge_value_threshold ** 2
        if kt2 <= 0.0 or vt2 <= 0.0:
            self._clear_merge_pairs_for_slots(dirty_slots)
            return

        k = self.config.prototypes
        counts = dirty_slots.sum(-1)
        max_dirty = int(counts.max().item())
        if max_dirty == 0:
            return
        # Compact unique dirty slot indices per bank into [B, M] (M <= min(evictions, K)).
        order = torch.argsort(dirty_slots.to(torch.int8), dim=-1, descending=True)[:, :max_dirty]
        dirty_valid = dirty_slots.gather(1, order)  # [B, M]
        b_col = self._bank_indices[:, None]
        kc_f = self.key_centers.float()
        k_norm2 = kc_f.square().sum(-1) if key_norm2 is None else key_norm2  # [B, K]
        dirty_active = dirty_valid & (self.mass[b_col, order] > 0)
        k_arange = torch.arange(k, device=self.device, dtype=torch.long)

        # Bound transient screening & exact-verification VRAM for high-K banks (e.g. K=18,000)
        # while keeping pair detection 100% bit-identical to unchunked evaluation.
        b_total = self.banks
        max_screen_elems = 8_000_000
        bank_chunk = max(1, min(b_total, max_screen_elems // max(1, max_dirty * k)))
        pair_chunk = 131_072

        ok_b_list: list[Tensor] = []
        ok_i_list: list[Tensor] = []
        ok_j_list: list[Tensor] = []

        for b0 in range(0, b_total, bank_chunk):
            b1 = min(b_total, b0 + bank_chunk)
            ord_c = order[b0:b1]  # [Bc, M]
            da_c = dirty_active[b0:b1]  # [Bc, M]
            if not bool(da_c.any().item()):
                continue
            kc_c = kc_f[b0:b1]  # [Bc, K, D]
            bc_col = torch.arange(b1 - b0, device=self.device, dtype=torch.long)[:, None]
            kc_dirty_c = kc_c[bc_col, ord_c]  # [Bc, M, D]
            kn2_c = k_norm2[b0:b1]  # [Bc, K]
            dn2_c = kc_dirty_c.square().sum(-1)  # [Bc, M]
            dot_c = torch.bmm(kc_dirty_c, kc_c.transpose(1, 2))  # [Bc, M, K]
            kd_approx = dn2_c[:, :, None] + kn2_c[:, None, :] - 2.0 * dot_c
            screen = (
                da_c[:, :, None]
                & (self.mass[b0:b1, None, :] > 0)
                & (kd_approx < kt2 + 1e-3 * (dn2_c[:, :, None] + kn2_c[:, None, :]) + 1e-5)
                & (ord_c[:, :, None] != k_arange[None, None, :])
            )
            cb_local, cm, cj = torch.where(screen)
            del dot_c, kd_approx, screen
            if cb_local.numel() == 0:
                continue
            cb = cb_local + b0
            ci = ord_c[cb_local, cm]
            n_cand = cb.numel()
            for p0 in range(0, n_cand, pair_chunk):
                p1 = min(n_cand, p0 + pair_chunk)
                pb = cb[p0:p1]
                pi = ci[p0:p1]
                pj = cj[p0:p1]
                exact_kd = (kc_f[pb, pi] - kc_f[pb, pj]).square().sum(-1)
                exact_vd = (self.value_centers[pb, pi].float() - self.value_centers[pb, pj].float()).square().sum(-1)
                exact_ok = (exact_kd < kt2) & (exact_vd < vt2)
                if exact_ok.any():
                    ok_b_list.append(pb[exact_ok])
                    ok_i_list.append(pi[exact_ok])
                    ok_j_list.append(pj[exact_ok])

        self._clear_merge_pairs_for_slots(dirty_slots)

        if ok_b_list:
            self._add_merge_pairs(torch.cat(ok_b_list), torch.cat(ok_i_list), torch.cat(ok_j_list))

    def _initialize(self, banks, slots, keys, values, spatial, positions, source_order):
        self.key_centers[banks, slots] = keys.to(self.key_centers.dtype)
        self.value_centers[banks, slots] = values.to(self.value_centers.dtype)
        self.mass[banks, slots] = 1
        self.spatial_mean[banks, slots] = spatial
        self.spatial_covariance[banks, slots] = torch.eye(2, device=self.device)
        self.updated_at[banks, slots] = self.current_step
        self.source_positions[banks, slots] = positions.to(self.source_positions.dtype) if torch.is_tensor(positions) else positions
        self.source_order[banks, slots] = source_order.to(self.source_order.dtype) if torch.is_tensor(source_order) else source_order
        self.ever_used[banks, slots] = True
        self.generation[banks, slots] += 1
        if self.key_histograms.numel() > 0:
            self.key_histograms[banks, slots] = 0
            self.value_histograms[banks, slots] = 0
        self.residual_count[banks, slots] = 0
        if not self._defer_pair_refresh:
            self._refresh_pairs(banks, slots)

    def _assignment(self, keys, spatial):
        G = getattr(self.config, "assignment_layer_group", 1)
        if G == 1:
            score = -F.cosine_similarity(self.key_centers.float(), keys[:, None].float(), dim=-1)
            delta = spatial[None, None] - self.spatial_mean
            cov = self.spatial_covariance
            a = cov[..., 0, 0] + self.config.covariance_jitter
            d = cov[..., 1, 1] + self.config.covariance_jitter
            off = .5 * (cov[..., 0, 1] + cov[..., 1, 0])
            determinant = (a * d - off.square()).clamp_min(self.config.covariance_jitter ** 2)
            quadratic = (d * delta[..., 0].square() + a * delta[..., 1].square() - 2 * off * delta[..., 0] * delta[..., 1]) / determinant
            score += self.config.spatial_weight * quadratic.clamp_min(0).sqrt()
            score += self.config.idle_weight * (self.current_step - self.updated_at > self.config.idle_threshold)
            return score.masked_fill(self.mass <= 0, float("inf")).argmin(-1)
        else:
            b = self.banks
            L, H = self.num_layers, self.num_kv_heads
            num_groups = L // G
            rep_layers = torch.arange(G - 1, L, G, device=self.device)
            rep_banks = (rep_layers[:, None] * H + torch.arange(H, device=self.device)[None, :]).flatten()

            rep_keys = keys[rep_banks]
            rep_key_centers = self.key_centers[rep_banks].float()
            rep_mass = self.mass[rep_banks]

            score_rep = -F.cosine_similarity(rep_key_centers, rep_keys[:, None].float(), dim=-1)
            delta = spatial[None, None] - self.spatial_mean[rep_banks]
            cov = self.spatial_covariance[rep_banks]
            a = cov[..., 0, 0] + self.config.covariance_jitter
            d = cov[..., 1, 1] + self.config.covariance_jitter
            off = .5 * (cov[..., 0, 1] + cov[..., 1, 0])
            determinant = (a * d - off.square()).clamp_min(self.config.covariance_jitter ** 2)
            quadratic = (d * delta[..., 0].square() + a * delta[..., 1].square() - 2 * off * delta[..., 0] * delta[..., 1]) / determinant
            score_rep += self.config.spatial_weight * quadratic.clamp_min(0).sqrt()
            score_rep += self.config.idle_weight * (self.current_step - self.updated_at[rep_banks] > self.config.idle_threshold)

            rep_selected = score_rep.masked_fill(rep_mass <= 0, float("inf")).argmin(-1)
            rep_selected_2d = rep_selected.view(num_groups, H)
            selected_2d = rep_selected_2d.repeat_interleave(G, dim=0)
            selected = selected_2d.flatten()

            inactive = self.mass[torch.arange(b, device=self.device), selected] <= 0
            has_active = (self.mass > 0).any(dim=-1)
            needs_fallback = inactive & has_active
            if needs_fallback.any():
                fallback_slot = (self.mass > 0).long().argmax(-1)
                selected = torch.where(needs_fallback, fallback_slot, selected)
            return selected

    def _histogram_update(self, banks, slots, residual_keys, residual_values):
        groups = self.config.subspaces
        sub_dim = self.head_dim // groups
        g_idx = torch.arange(groups, device=self.device)[None]
        all_banks = banks is self._bank_indices
        for residual, books, hist in ((residual_keys, self.key_codebooks, self.key_histograms),
                                       (residual_values, self.value_codebooks, self.value_histograms)):
            split = residual.reshape(-1, groups, sub_dim)
            selected_books = books if all_banks else books[banks]
            code = (split[:, :, None] - selected_books).square().sum(-1).argmin(-1)
            # Each (bank,slot,subspace) occurs once in a streaming update.
            hist[banks[:, None], slots[:, None], g_idx, code] += 1
        self.residual_count[banks, slots] += 1

    def _histogram_update_batch(self, banks, slots_bt, residual_keys_btd, residual_values_btd, valid_bt=None):
        """Batched PQ quantization and integer scatter_add_ for [F, T] updates.

        Integer addition is associative and commutative, so batched accumulation is
        bit-identical to per-token `_histogram_update` calls.
        """
        f_banks, steps = slots_bt.shape
        if f_banks == 0 or steps == 0:
            return
        groups, codes = self.config.subspaces, self.config.codewords
        sub_dim = self.head_dim // groups
        k = self.config.prototypes
        all_banks = banks is None
        g_arange = torch.arange(groups, device=self.device, dtype=torch.long)
        if valid_bt is None:
            w_slot = torch.ones((f_banks, steps), device=self.device, dtype=self.residual_count.dtype)
            w_hist = torch.ones((f_banks, steps * groups), device=self.device, dtype=self.key_histograms.dtype)
        else:
            w_slot = valid_bt.to(self.residual_count.dtype)
            w_hist = valid_bt[:, :, None].expand(f_banks, steps, groups).reshape(f_banks, steps * groups).to(self.key_histograms.dtype)
        slot_g_base = (slots_bt[:, :, None] * groups + g_arange[None, None, :]) * codes  # [F, T, G]

        for residual, books, hist in (
            (residual_keys_btd, self.key_codebooks, self.key_histograms),
            (residual_values_btd, self.value_codebooks, self.value_histograms),
        ):
            sel_books = books if all_banks else books[banks]  # [F, G, C, d]
            # argmin_c ||x - c||^2 == argmin_c (||c||^2 - 2 x.c); avoids [F, T, G, C, d] temp
            # and avoids ||x||^2 cancellation while using fast cuBLAS batched GEMM.
            split = residual.reshape(f_banks, steps, groups, sub_dim).transpose(1, 2).reshape(f_banks * groups, steps, sub_dim)
            books_fg = sel_books.reshape(f_banks * groups, codes, sub_dim)
            bk_norm2 = books_fg.square().sum(-1)[:, None, :]  # [F*G, 1, C]
            dot = torch.bmm(split, books_fg.transpose(1, 2))  # [F*G, T, C]
            code = (bk_norm2 - 2.0 * dot).argmin(-1)
            code = code.reshape(f_banks, groups, steps).transpose(1, 2)  # [F, T, G]
            flat_idx = (slot_g_base + code).reshape(f_banks, steps * groups)
            if all_banks:
                hist.view(f_banks, k * groups * codes).scatter_add_(1, flat_idx, w_hist)
            else:
                hist_f = hist[banks]
                hist_f.view(f_banks, k * groups * codes).scatter_add_(1, flat_idx, w_hist)
                hist[banks] = hist_f

        if all_banks:
            self.residual_count.scatter_add_(1, slots_bt, w_slot)
        else:
            rc_f = self.residual_count[banks]
            rc_f.scatter_add_(1, slots_bt, w_slot)
            self.residual_count[banks] = rc_f

    def _record_residual_batch(self, slots_bt, residual_keys_btd, residual_values_btd, valid_bt=None):
        """Fast step-batched residual recording when all banks have fitted codebooks."""
        if self.config.residual_mode == "zero":
            return
        self._histogram_update_batch(None, slots_bt, residual_keys_btd, residual_values_btd, valid_bt)

    def _fit_codebooks(self, residuals):
        """Seeded mini-batch k-means, separately for each bank and subspace."""
        n, samples, _ = residuals.shape
        groups, codes = self.config.subspaces, self.config.codewords
        data = residuals.reshape(n, samples, groups, -1).transpose(1, 2)
        generator = torch.Generator(device="cpu").manual_seed(self.config.seed)
        order = torch.randperm(samples, generator=generator).to(self.device)
        centers = data[:, :, order[torch.arange(codes, device=self.device) % samples]].clone()
        counts = torch.zeros((n, groups, codes), device=self.device)
        for epoch in range(self.config.kmeans_epochs):
            order = torch.randperm(samples, generator=generator).to(self.device)
            for start in range(0, samples, self.config.kmeans_batch_size):
                batch = data[:, :, order[start:start + self.config.kmeans_batch_size]]
                assigned = (batch[:, :, :, None] - centers[:, :, None]).square().sum(-1).argmin(-1)
                additions = torch.zeros_like(centers)
                additions.scatter_add_(2, assigned[..., None].expand_as(batch), batch)
                batch_counts = torch.zeros_like(counts)
                batch_counts.scatter_add_(2, assigned, torch.ones_like(assigned, dtype=torch.float32))
                total = counts + batch_counts
                centers = torch.where(total[..., None] > 0,
                                      (centers * counts[..., None] + additions) / total.clamp_min(1)[..., None], centers)
                counts = total
        return centers

    def _record_residual(self, banks, slots, residual_keys, residual_values):
        if self.config.residual_mode == "zero":
            return
        ready = self.codebooks_ready[banks]
        if ready.any():
            if ready.all():
                self._histogram_update(banks, slots, residual_keys, residual_values)
                return
            self._histogram_update(banks[ready], slots[ready], residual_keys[ready], residual_values[ready])
        warming_banks, warming_slots = banks[~ready], slots[~ready]
        if warming_banks.numel() == 0:
            return
        offsets = self.warmup_count[warming_banks]
        self.warmup_keys[warming_banks, offsets] = residual_keys[~ready]
        self.warmup_values[warming_banks, offsets] = residual_values[~ready]
        self.warmup_slots[warming_banks, offsets] = warming_slots.to(self.warmup_slots.dtype)
        self.warmup_generations[warming_banks, offsets] = self.generation[warming_banks, warming_slots]
        self.warmup_count[warming_banks] += 1
        finished = warming_banks[self.warmup_count[warming_banks] >= self.config.warmup_residuals]
        if finished.numel() == 0:
            return
        end = self.config.warmup_residuals
        self.key_codebooks[finished] = self._fit_codebooks(self.warmup_keys[finished, :end])
        self.value_codebooks[finished] = self._fit_codebooks(self.warmup_values[finished, :end])
        self.codebooks_ready[finished] = True
        old_slots = self.warmup_slots[finished, :end]
        safe_slots = old_slots.clamp_min(0).long()
        valid = (
            (old_slots >= 0)
            & (self.warmup_generations[finished, :end] == self.generation[finished[:, None], safe_slots])
            & (self.mass[finished[:, None], safe_slots] > 0)
        )
        self._histogram_update_batch(
            finished,
            safe_slots,
            self.warmup_keys[finished, :end],
            self.warmup_values[finished, :end],
            valid,
        )
        if bool(self.codebooks_ready.all().item()):
            # Free post-warmup scratch buffers once all banks have fitted codebooks.
            self.warmup_keys = torch.empty((0, 0, self.head_dim), device=self.device, dtype=torch.float32)
            self.warmup_values = torch.empty((0, 0, self.head_dim), device=self.device, dtype=torch.float32)
            self.warmup_slots = torch.empty((0, 0), device=self.device, dtype=torch.int32)
            self.warmup_generations = torch.empty((0, 0), device=self.device, dtype=torch.int32)
        else:
            self.warmup_keys[finished] = 0
            self.warmup_values[finished] = 0
            self.warmup_slots[finished] = -1
            self.warmup_generations[finished] = -1

    def _merge(self, banks, first, second):
        old_a, old_b = self.mass[banks, first].float(), self.mass[banks, second].float()
        total = old_a + old_b
        weight = old_b / total
        mean_a, mean_b = self.spatial_mean[banks, first].clone(), self.spatial_mean[banks, second].clone()
        new_mean = torch.lerp(mean_a, mean_b, weight[:, None])
        da, db = mean_a - new_mean, mean_b - new_mean
        covariance = ((self.spatial_covariance[banks, first] + da[:, :, None] * da[:, None, :]) * old_a[:, None, None]
                      + (self.spatial_covariance[banks, second] + db[:, :, None] * db[:, None, :]) * old_b[:, None, None]) / total[:, None, None]
        self.key_centers[banks, first] = torch.lerp(
            self.key_centers[banks, first].float(), self.key_centers[banks, second].float(), weight[:, None]
        ).to(self.key_centers.dtype)
        self.value_centers[banks, first] = torch.lerp(
            self.value_centers[banks, first].float(), self.value_centers[banks, second].float(), weight[:, None]
        ).to(self.value_centers.dtype)
        self.spatial_mean[banks, first], self.spatial_covariance[banks, first] = new_mean, covariance
        self.mass[banks, first] += self.mass[banks, second]
        if self.key_histograms.numel() > 0:
            self.key_histograms[banks, first] += self.key_histograms[banks, second]
            self.value_histograms[banks, first] += self.value_histograms[banks, second]
            self.residual_count[banks, first] += self.residual_count[banks, second]
        newer = self.source_order[banks, second] > self.source_order[banks, first]
        self.source_positions[banks, first] = torch.where(newer[:, None], self.source_positions[banks, second], self.source_positions[banks, first])
        self.source_order[banks, first] = torch.maximum(self.source_order[banks, first], self.source_order[banks, second])
        self.updated_at[banks, first] = torch.maximum(self.updated_at[banks, first], self.updated_at[banks, second])
        # Preserve donor warm-up observations across a merge while warmup buffers are active.
        if self.warmup_slots.numel() > 0:
            transfer = ((self.warmup_slots[banks] == second[:, None].to(self.warmup_slots.dtype))
                        & (self.warmup_generations[banks] == self.generation[banks, second, None]))
            self.warmup_slots[banks] = torch.where(transfer, first[:, None].to(self.warmup_slots.dtype), self.warmup_slots[banks])
            self.warmup_generations[banks] = torch.where(transfer, self.generation[banks, first, None], self.warmup_generations[banks])
        self.mass[banks, second] = 0
        if not self.config.reseed_on_merge:
            self.ever_used[banks, second] = False
            if self.key_histograms.numel() > 0:
                self.key_histograms[banks, second] = 0
                self.value_histograms[banks, second] = 0
                self.residual_count[banks, second] = 0
        self._refresh_pairs(banks, second)
        self._refresh_pairs(banks, first)
        self.merges += banks.numel()

    def _maintenance(self, near_start, near_end):
        if self.config.maintenance_unit == "token" or self.current_step != self._last_decay_step:
            if self.config.maintenance_unit == "step":
                self._last_decay_step = self.current_step
            idle = (self.mass > 0) & (self.current_step - self.updated_at > self.config.idle_threshold)
            if idle.any():
                self.decays += int(idle.sum())
                self.mass[idle] = torch.floor(self.mass[idle].double() * (1 - self.config.decay_rate)).to(self.mass.dtype)
                # Remove zero-mass pairs; surviving decay changes no center.
                retired = idle & (self.mass == 0)
                if retired.any() and self._merge_pair_banks.numel() > 0:
                    self._clear_merge_pairs_for_slots(retired)
        # Canonical sorted sparse edges guarantee the first edge per bank is the exact
        # lexicographically smallest (first, second) pair with first < second.
        while self._merge_pair_banks.numel() > 0:
            eb = self._merge_pair_banks
            is_first = torch.ones(eb.numel(), device=self.device, dtype=torch.bool)
            if eb.numel() > 1:
                is_first[1:] = eb[1:] != eb[:-1]
            banks = eb[is_first].long()
            first = self._merge_pair_first[is_first].long()
            second = self._merge_pair_second[is_first].long()
            self._merge(banks, first, second)
        retired = self.ever_used & (self.mass == 0)
        if not retired.any():
            return
        available = torch.where(self.near_visual[near_start:near_end])[0] + near_start
        if available.numel() == 0:
            return
        available = available.flip(0)
        rank = retired.long().cumsum(-1) - 1
        r_b, r_s = torch.where(retired)
        seed = available[rank[r_b, r_s] % available.numel()]
        flat_near_k = self.near_keys.reshape(self.banks, self.num_near, self.head_dim)
        flat_near_v = self.near_values.reshape(self.banks, self.num_near, self.head_dim)
        prev_defer = self._defer_pair_refresh
        self._defer_pair_refresh = True
        try:
            self._initialize(
                r_b, r_s, flat_near_k[r_b, seed], flat_near_v[r_b, seed],
                self.near_spatial[seed], self.near_positions[seed], self.near_source_order[seed],
            )
        finally:
            self._defer_pair_refresh = prev_defer
        self._refresh_dirty_slots(retired)
        self.reseeds += r_b.numel()

    def _compute_inv_cov(self, cov: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        jitter = self.config.covariance_jitter
        a = cov[..., 0, 0] + jitter
        d = cov[..., 1, 1] + jitter
        off = 0.5 * (cov[..., 0, 1] + cov[..., 1, 0])
        det = (a * d - off.square()).clamp_min(jitter * jitter)
        return d / det, a / det, (-2.0 * off) / det

    def _run_steady_assign_update(
        self,
        kc_norm: Tensor,
        kc_norm2: Tensor,
        state8: Tensor,
        idle_pen: Tensor,
        keys_f: Tensor,
        vals_f: Tensor,
        k_norms: Tensor,
        sp_x: Tensor,
        sp_y: Tensor,
        *,
        compute_residuals: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Run steady-state assignment+EMA loop via TorchScript (+ CUDA Graph on CUDA)."""
        cfg = self.config
        b, k, d = self.banks, cfg.prototypes, self.head_dim
        vis_count = keys_f.shape[1]
        is_fp32 = self.key_centers.dtype == torch.float32
        use_graph = (
            self.device.type == "cuda"
            and vis_count >= 16
            and b * k >= 1024
            and not torch.cuda.is_current_stream_capturing()
        )
        if not use_graph:
            if is_fp32:
                return _jit_step_assign_and_update(
                    self.key_centers, self.value_centers, kc_norm, kc_norm2, state8, idle_pen,
                    keys_f, vals_f, k_norms, sp_x, sp_y,
                    cfg.key_rate, cfg.value_rate, cfg.spatial_rate, cfg.spatial_weight, cfg.covariance_jitter,
                    compute_residuals,
                )
            kc_f = self.key_centers.float()
            return _jit_step_assign_and_update_lowp(
                self.key_centers, self.value_centers, kc_f, kc_norm, kc_norm2, state8, idle_pen,
                keys_f, vals_f, k_norms, sp_x, sp_y,
                cfg.key_rate, cfg.value_rate, cfg.spatial_rate, cfg.spatial_weight, cfg.covariance_jitter,
                compute_residuals,
            )

        graph_key = (
            self.key_centers.data_ptr(),
            self.value_centers.data_ptr(),
            self.key_centers.dtype,
            b, k, d, vis_count,
            cfg.key_rate, cfg.value_rate, cfg.spatial_rate, cfg.spatial_weight, cfg.covariance_jitter,
            compute_residuals,
        )
        entry = _STEP_GRAPH_CACHE.get(self)
        valid_entry = (
            entry is not None
            and entry["key"] == graph_key
            and entry["kc_ref"]() is self.key_centers
            and entry["vc_ref"]() is self.value_centers
        )
        if not valid_entry:
            # Step 1 for this shape: run TorchScript directly to warm up cuBLAS/allocator.
            if is_fp32:
                out = _jit_step_assign_and_update(
                    self.key_centers, self.value_centers, kc_norm, kc_norm2, state8, idle_pen,
                    keys_f, vals_f, k_norms, sp_x, sp_y,
                    cfg.key_rate, cfg.value_rate, cfg.spatial_rate, cfg.spatial_weight, cfg.covariance_jitter,
                    compute_residuals,
                )
            else:
                kc_f = self.key_centers.float()
                out = _jit_step_assign_and_update_lowp(
                    self.key_centers, self.value_centers, kc_f, kc_norm, kc_norm2, state8, idle_pen,
                    keys_f, vals_f, k_norms, sp_x, sp_y,
                    cfg.key_rate, cfg.value_rate, cfg.spatial_rate, cfg.spatial_weight, cfg.covariance_jitter,
                    compute_residuals,
                )
            _STEP_GRAPH_CACHE[self] = {
                "key": graph_key,
                "kc_ref": weakref.ref(self.key_centers),
                "vc_ref": weakref.ref(self.value_centers),
                "graph": None,
            }
            return out

        if entry["graph"] is None:
            try:
                bufs = {
                    "kc_norm": kc_norm.clone(),
                    "kc_norm2": kc_norm2.clone(),
                    "state8": state8.clone(),
                    "idle_pen": idle_pen.clone(),
                    "keys_f": keys_f.clone(),
                    "vals_f": vals_f.clone(),
                    "k_norms": k_norms.clone(),
                    "sp_x": sp_x.clone(),
                    "sp_y": sp_y.clone(),
                }
                if not is_fp32:
                    bufs["kc_f"] = self.key_centers.float().clone()
                torch.cuda.synchronize(self.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    if is_fp32:
                        out_bufs = _jit_step_assign_and_update(
                            self.key_centers, self.value_centers,
                            bufs["kc_norm"], bufs["kc_norm2"], bufs["state8"], bufs["idle_pen"],
                            bufs["keys_f"], bufs["vals_f"], bufs["k_norms"], bufs["sp_x"], bufs["sp_y"],
                            cfg.key_rate, cfg.value_rate, cfg.spatial_rate, cfg.spatial_weight, cfg.covariance_jitter,
                            compute_residuals,
                        )
                    else:
                        out_bufs = _jit_step_assign_and_update_lowp(
                            self.key_centers, self.value_centers, bufs["kc_f"],
                            bufs["kc_norm"], bufs["kc_norm2"], bufs["state8"], bufs["idle_pen"],
                            bufs["keys_f"], bufs["vals_f"], bufs["k_norms"], bufs["sp_x"], bufs["sp_y"],
                            cfg.key_rate, cfg.value_rate, cfg.spatial_rate, cfg.spatial_weight, cfg.covariance_jitter,
                            compute_residuals,
                        )
                entry["graph"] = graph
                entry["bufs"] = bufs
                entry["out_bufs"] = out_bufs
            except RuntimeError:
                entry["graph"] = False

        if entry["graph"] is False:
            if is_fp32:
                return _jit_step_assign_and_update(
                    self.key_centers, self.value_centers, kc_norm, kc_norm2, state8, idle_pen,
                    keys_f, vals_f, k_norms, sp_x, sp_y,
                    cfg.key_rate, cfg.value_rate, cfg.spatial_rate, cfg.spatial_weight, cfg.covariance_jitter,
                    compute_residuals,
                )
            kc_f = self.key_centers.float()
            return _jit_step_assign_and_update_lowp(
                self.key_centers, self.value_centers, kc_f, kc_norm, kc_norm2, state8, idle_pen,
                keys_f, vals_f, k_norms, sp_x, sp_y,
                cfg.key_rate, cfg.value_rate, cfg.spatial_rate, cfg.spatial_weight, cfg.covariance_jitter,
                compute_residuals,
            )

        bufs = entry["bufs"]
        if not is_fp32:
            bufs["kc_f"].copy_(self.key_centers)
        bufs["kc_norm"].copy_(kc_norm)
        bufs["kc_norm2"].copy_(kc_norm2)
        bufs["state8"].copy_(state8)
        bufs["idle_pen"].copy_(idle_pen)
        bufs["keys_f"].copy_(keys_f)
        bufs["vals_f"].copy_(vals_f)
        bufs["k_norms"].copy_(k_norms)
        bufs["sp_x"].copy_(sp_x)
        bufs["sp_y"].copy_(sp_y)
        entry["graph"].replay()
        kc_norm2.copy_(bufs["kc_norm2"])
        state8.copy_(bufs["state8"])
        return entry["out_bufs"]

    def _compress_step_fast(self, keys: Tensor, values: Tensor, evictions: int) -> int:
        """Optimized exact step-mode absorption with zero per-token host syncs.

        Used when `maintenance_unit == "step"`, `assignment_layer_group == 1`, and
        `type(self)._assignment is ProtoKVMemory._assignment` (so subclass overrides
        continue to take the standard path).
        """
        cfg = self.config
        banks = self._bank_indices
        b, k, d = self.banks, cfg.prototypes, self.head_dim

        evicted_vis = self.near_visual[:evictions]
        if bool(evicted_vis.all().item()):
            vis_count = evictions
            keys_f = keys[:, :evictions].float().contiguous()
            vals_f = values[:, :evictions].float().contiguous()
            sp_all = self.near_spatial[:evictions]
            pos_all = self.near_positions[:evictions]
            ord_all = self.near_source_order[:evictions]
        else:
            vis_idx = torch.where(evicted_vis)[0]
            vis_count = int(vis_idx.numel())
            self.dropped_tokens += evictions - vis_count
            if vis_count == 0:
                return 0
            keys_f = keys[:, vis_idx].float().contiguous()
            vals_f = values[:, vis_idx].float().contiguous()
            sp_all = self.near_spatial[vis_idx]
            pos_all = self.near_positions[vis_idx]
            ord_all = self.near_source_order[vis_idx]

        # Single host checks once per step (instead of ~9 syncs per token).
        skip_residuals = cfg.residual_mode == "zero"
        has_empty = bool((self.mass <= 0).any().item())
        all_ready = True if skip_residuals else bool(self.codebooks_ready.all().item())
        can_batch_res = (
            type(self)._record_residual is ProtoKVMemory._record_residual
            or type(self)._record_residual is getattr(type(self), "_batched_record_residual_owner", None)
        )
        defer_anchor = (
            cfg.anchor_mode == "latest_absorbed"
            or vis_count <= 1
            or bool((ord_all[1:] >= ord_all[:-1]).all().item())
        )
        ema_values = cfg.value_update_mode == "ema"

        # Precompute step-local assignment invariants (zero persistent storage added).
        kc_f_init = self.key_centers.float()
        kc_norm2 = kc_f_init.square().sum(-1)  # [B, K]
        kc_norm = kc_norm2.sqrt()  # [B, K]
        inv_00, inv_11, inv_01 = self._compute_inv_cov(self.spatial_covariance)
        idle_pen = (self.current_step - self.updated_at > cfg.idle_threshold).float() * cfg.idle_weight
        k_norms = keys_f.norm(dim=-1)  # [B, V]
        sp_x = sp_all[:, 0].contiguous()
        sp_y = sp_all[:, 1].contiguous()
        dirty_slots = torch.zeros((b, k), device=self.device, dtype=torch.bool)

        key_rate, value_rate, spatial_rate = cfg.key_rate, cfg.value_rate, cfg.spatial_rate
        one_minus_sr = 1.0 - spatial_rate
        spatial_weight, jitter = cfg.spatial_weight, cfg.covariance_jitter
        jitter2 = jitter * jitter

        # Steady-state ultra-fast path: all banks full, codebooks ready (or PQ skipped), batchable residuals.
        if (not has_empty) and all_ready and can_batch_res and ema_values and defer_anchor:
            cov = self.spatial_covariance
            c01_sym = 0.5 * (cov[..., 0, 1] + cov[..., 1, 0])
            state8 = torch.stack(
                (self.spatial_mean[..., 0], self.spatial_mean[..., 1],
                 cov[..., 0, 0], c01_sym, cov[..., 1, 1],
                 inv_00, inv_11, inv_01),
                dim=-1,
            ).contiguous()

            slots_tb, res_k_tbd, res_v_tbd = self._run_steady_assign_update(
                kc_norm, kc_norm2, state8, idle_pen, keys_f, vals_f, k_norms, sp_x, sp_y,
                compute_residuals=(not skip_residuals),
            )

            # Flush deferred step-level metadata, spatial updates, histograms, and dirty merge-pair rows in bulk.
            slots_bt = slots_tb.transpose(0, 1).contiguous()  # [B, V]
            self.mass.scatter_add_(1, slots_bt, torch.ones_like(slots_bt, dtype=self.mass.dtype))
            dirty_slots.scatter_(1, slots_bt, True)
            self.updated_at[dirty_slots] = self.current_step

            # Write back updated spatial mean & covariance only on touched slots (preserves any untouched state).
            ds_st = state8[dirty_slots]
            self.spatial_mean[dirty_slots] = ds_st[:, :2]
            self.spatial_covariance[dirty_slots] = torch.stack(
                (ds_st[:, 2], ds_st[:, 3], ds_st[:, 3], ds_st[:, 4]), dim=-1
            ).reshape(-1, 2, 2)

            # Last hitting token index per (bank, slot) for exact anchor update.
            last_t = torch.full((b, k), -1, device=self.device, dtype=torch.long)
            t_idx = torch.arange(vis_count, device=self.device, dtype=torch.long)[None, :].expand(b, vis_count)
            last_t.scatter_reduce_(1, slots_bt, t_idx, reduce="amax", include_self=True)
            hit_b, hit_s = torch.where(last_t >= 0)
            hit_t = last_t[hit_b, hit_s]
            hit_pos = pos_all[hit_t].to(self.source_positions.dtype)
            hit_ord = ord_all[hit_t].to(self.source_order.dtype)
            if cfg.anchor_mode == "latest_absorbed":
                self.source_positions[hit_b, hit_s] = hit_pos
                self.source_order[hit_b, hit_s] = hit_ord
            else:
                newer = hit_ord > self.source_order[hit_b, hit_s]
                self.source_positions[hit_b, hit_s] = torch.where(newer[:, None], hit_pos, self.source_positions[hit_b, hit_s])
                self.source_order[hit_b, hit_s] = torch.maximum(self.source_order[hit_b, hit_s], hit_ord)

            if skip_residuals:
                self._record_residual_batch(slots_bt, res_k_tbd, res_v_tbd)
            else:
                self._record_residual_batch(
                    slots_bt,
                    res_k_tbd.transpose(0, 1).contiguous(),
                    res_v_tbd.transpose(0, 1).contiguous(),
                )
            self.assignment_decisions += vis_count * b
            self.absorbed_visual_tokens += vis_count
            self._refresh_dirty_slots(dirty_slots, key_norm2=kc_norm2)
            return vis_count

        # General step-mode path (during initial fill, warmup, running_mean, or custom _record_residual).
        self._defer_pair_refresh = True
        try:
            sm_x = self.spatial_mean[..., 0]
            sm_y = self.spatial_mean[..., 1]
            cov_00 = self.spatial_covariance[..., 0, 0]
            cov_01 = self.spatial_covariance[..., 0, 1]
            cov_10 = self.spatial_covariance[..., 1, 0]
            cov_11 = self.spatial_covariance[..., 1, 1]
            kc_dtype = self.key_centers.dtype
            vc_dtype = self.value_centers.dtype
            for t in range(vis_count):
                k_t = keys_f[:, t]
                v_t = vals_f[:, t]
                sx_t = sp_x[t]
                sy_t = sp_y[t]

                if has_empty:
                    inactive = self.mass <= 0
                    empty = inactive.any(-1)
                    any_empty = bool(empty.any().item())
                    if not any_empty:
                        has_empty = False
                else:
                    any_empty = False

                dot = torch.bmm(self.key_centers.float(), k_t.unsqueeze(-1)).squeeze(-1)
                score = -(dot / (kc_norm * k_norms[:, t:t + 1]).clamp_min(1e-8))
                dx = sx_t - sm_x
                dy = sy_t - sm_y
                quad = (inv_00 * dx.square() + inv_11 * dy.square() + inv_01 * (dx * dy)).clamp_min(0.0).sqrt()
                score.add_(quad, alpha=spatial_weight)
                score.add_(idle_pen)
                if any_empty:
                    score = score.masked_fill(inactive, float("inf"))
                selected = score.argmin(-1)

                if any_empty:
                    selected = torch.where(empty, inactive.long().argmax(-1), selected)
                    init_b = banks[empty]
                    init_s = selected[empty]
                    self._initialize(init_b, init_s, keys_f[empty, t], vals_f[empty, t],
                                     sp_all[t], pos_all[t], ord_all[t])
                    new_kn2 = self.key_centers[init_b, init_s].float().square().sum(-1)
                    kc_norm2[init_b, init_s] = new_kn2
                    kc_norm[init_b, init_s] = new_kn2.sqrt()
                    inv_unit = 1.0 / (1.0 + jitter)
                    inv_00[init_b, init_s] = inv_unit
                    inv_11[init_b, init_s] = inv_unit
                    inv_01[init_b, init_s] = 0.0
                    idle_pen[init_b, init_s] = 0.0
                    dirty_slots[init_b, init_s] = True
                    updating = banks[~empty]
                    slot = selected[~empty]
                else:
                    updating = banks
                    slot = selected

                n_upd = updating.numel()
                if n_upd:
                    ku = k_t if (updating is banks) else k_t[updating]
                    vu = v_t if (updating is banks) else v_t[updating]
                    new_kc = torch.lerp(self.key_centers[updating, slot].float(), ku, key_rate).to(kc_dtype)
                    self.key_centers[updating, slot] = new_kc
                    new_kc_f = new_kc.float()
                    new_kn2 = new_kc_f.square().sum(-1)
                    kc_norm2[updating, slot] = new_kn2
                    kc_norm[updating, slot] = new_kn2.sqrt()
                    if ema_values:
                        new_vc = torch.lerp(self.value_centers[updating, slot].float(), vu, value_rate).to(vc_dtype)
                    else:
                        step_size = (1.0 / (self.mass[updating, slot].float() + 1.0)).unsqueeze(-1)
                        new_vc = torch.lerp(self.value_centers[updating, slot].float(), vu, step_size).to(vc_dtype)
                    self.value_centers[updating, slot] = new_vc
                    self.mass[updating, slot] += 1
                    self.updated_at[updating, slot] = self.current_step
                    new_sx = torch.lerp(sm_x[updating, slot], sx_t.expand(n_upd), spatial_rate)
                    new_sy = torch.lerp(sm_y[updating, slot], sy_t.expand(n_upd), spatial_rate)
                    sm_x[updating, slot] = new_sx
                    sm_y[updating, slot] = new_sy
                    d0 = sx_t - new_sx
                    d1 = sy_t - new_sy
                    nc00 = one_minus_sr * cov_00[updating, slot] + spatial_rate * (d0 * d0)
                    nc11 = one_minus_sr * cov_11[updating, slot] + spatial_rate * (d1 * d1)
                    nc01 = one_minus_sr * cov_01[updating, slot] + spatial_rate * (d0 * d1)
                    cov_00[updating, slot] = nc00
                    cov_11[updating, slot] = nc11
                    cov_01[updating, slot] = nc01
                    cov_10[updating, slot] = nc01
                    ca = nc00 + jitter
                    cd = nc11 + jitter
                    cdet = (ca * cd - nc01.square()).clamp_min(jitter2)
                    inv_00[updating, slot] = cd / cdet
                    inv_11[updating, slot] = ca / cdet
                    inv_01[updating, slot] = (-2.0 * nc01) / cdet
                    idle_pen[updating, slot] = 0.0
                    pos_t = pos_all[t].to(self.source_positions.dtype)
                    ord_t = ord_all[t].to(self.source_order.dtype)
                    if cfg.anchor_mode == "latest_absorbed":
                        self.source_positions[updating, slot] = pos_t
                        self.source_order[updating, slot] = ord_t
                    else:
                        newer = ord_t > self.source_order[updating, slot]
                        self.source_positions[updating, slot] = torch.where(
                            newer[:, None], pos_t, self.source_positions[updating, slot]
                        )
                        self.source_order[updating, slot] = torch.maximum(self.source_order[updating, slot], ord_t)
                    if skip_residuals:
                        if type(self)._record_residual is not ProtoKVMemory._record_residual:
                            if can_batch_res:
                                empty_r = keys_f.new_empty((0, d))
                                self._record_residual(updating, slot, empty_r, empty_r)
                            else:
                                self._record_residual(updating, slot, ku - new_kc_f, vu - new_vc.float())
                    else:
                        rk = ku - new_kc_f
                        rv = vu - new_vc.float()
                        if all_ready and can_batch_res:
                            self._record_residual_batch(
                                slot[:, None],
                                rk[:, None, :],
                                rv[:, None, :],
                            ) if updating is banks else self._record_residual(updating, slot, rk, rv)
                        else:
                            self._record_residual(updating, slot, rk, rv)
                            if not all_ready:
                                all_ready = bool(self.codebooks_ready.all().item())
                    dirty_slots[updating, slot] = True
                    self.assignment_decisions += n_upd
                self.absorbed_visual_tokens += 1
        finally:
            self._defer_pair_refresh = False

        self._refresh_dirty_slots(dirty_slots, key_norm2=kc_norm2)
        return vis_count

    @torch.no_grad()
    def compress(self):
        evictions = max(0, self.num_near - self.config.near_tokens)
        if evictions == 0:
            return []
        keys = self.near_keys.reshape(self.banks, self.num_near, self.head_dim)
        values = self.near_values.reshape_as(keys)

        use_step_fast = (
            self.config.maintenance_unit == "step"
            and getattr(self.config, "assignment_layer_group", 1) == 1
            and type(self)._assignment is ProtoKVMemory._assignment
        )
        if use_step_fast:
            absorbed_in_call = self._compress_step_fast(keys, values, evictions)
            self.near_keys, self.near_values = self.near_keys[:, :, evictions:].clone(), self.near_values[:, :, evictions:].clone()
            for name in ("near_positions", "near_visual", "near_spatial", "near_source_order"):
                setattr(self, name, getattr(self, name)[evictions:].clone())
            if absorbed_in_call > 0:
                self._maintenance(0, self.num_near)
            return []

        visual = self.near_visual[:evictions].tolist()
        absorbed_in_call = 0
        defer_pairs = self.config.maintenance_unit == "step"
        dirty_slots = torch.zeros((self.banks, self.config.prototypes), device=self.device, dtype=torch.bool) if defer_pairs else None
        if defer_pairs:
            self._defer_pair_refresh = True
        try:
            for index, is_visual in enumerate(visual):
                if not is_visual:
                    self.dropped_tokens += 1
                    continue
                inactive = self.mass <= 0
                empty = inactive.any(-1)
                selected = self._assignment(keys[:, index], self.near_spatial[index])
                selected = torch.where(empty, inactive.long().argmax(-1), selected)
                banks = self._bank_indices
                if empty.any():
                    self._initialize(banks[empty], selected[empty], keys[empty, index], values[empty, index],
                                     self.near_spatial[index], self.near_positions[index], self.near_source_order[index])
                    if dirty_slots is not None:
                        dirty_slots[banks[empty], selected[empty]] = True
                updating = banks[~empty]
                slot = selected[~empty]
                if updating.numel():
                    self.key_centers[updating, slot] = torch.lerp(
                        self.key_centers[updating, slot].float(), keys[updating, index].float(), self.config.key_rate
                    ).to(self.key_centers.dtype)
                    if self.config.value_update_mode == "ema":
                        self.value_centers[updating, slot] = torch.lerp(
                            self.value_centers[updating, slot].float(), values[updating, index].float(), self.config.value_rate
                        ).to(self.value_centers.dtype)
                    elif self.config.value_update_mode == "running_mean":
                        step_size = (1.0 / (self.mass[updating, slot].float() + 1.0)).unsqueeze(-1)
                        self.value_centers[updating, slot] = torch.lerp(
                            self.value_centers[updating, slot].float(), values[updating, index].float(), step_size
                        ).to(self.value_centers.dtype)
                    self.mass[updating, slot] += 1
                    self.updated_at[updating, slot] = self.current_step
                    self.spatial_mean[updating, slot] = torch.lerp(self.spatial_mean[updating, slot], self.near_spatial[index].expand(updating.numel(), -1), self.config.spatial_rate)
                    delta = self.near_spatial[index] - self.spatial_mean[updating, slot]
                    self.spatial_covariance[updating, slot] = ((1 - self.config.spatial_rate) * self.spatial_covariance[updating, slot]
                                                              + self.config.spatial_rate * delta[:, :, None] * delta[:, None, :])
                    pos_i = self.near_positions[index].to(self.source_positions.dtype)
                    ord_i = self.near_source_order[index].to(self.source_order.dtype)
                    if self.config.anchor_mode == "latest_absorbed":
                        self.source_positions[updating, slot] = pos_i
                        self.source_order[updating, slot] = ord_i
                    else:
                        newer = ord_i > self.source_order[updating, slot]
                        self.source_positions[updating, slot] = torch.where(newer[:, None], pos_i, self.source_positions[updating, slot])
                        self.source_order[updating, slot] = torch.maximum(self.source_order[updating, slot], ord_i)
                    if self.config.residual_mode == "zero":
                        if type(self)._record_residual is not ProtoKVMemory._record_residual:
                            if type(self)._record_residual is getattr(type(self), "_batched_record_residual_owner", None):
                                empty_r = self.key_centers.new_empty((0, self.head_dim), dtype=torch.float32)
                                self._record_residual(updating, slot, empty_r, empty_r)
                            else:
                                self._record_residual(
                                    updating, slot,
                                    keys[updating, index].float() - self.key_centers[updating, slot].float(),
                                    values[updating, index].float() - self.value_centers[updating, slot].float(),
                                )
                    else:
                        self._record_residual(updating, slot, keys[updating, index].float() - self.key_centers[updating, slot].float(),
                                              values[updating, index].float() - self.value_centers[updating, slot].float())
                    if dirty_slots is not None:
                        dirty_slots[updating, slot] = True
                    else:
                        self._refresh_pairs(updating, slot)
                    self.assignment_decisions += updating.numel()
                self.absorbed_visual_tokens += 1
                absorbed_in_call += 1
                if self.config.maintenance_unit == "token":
                    # Simulate the near window after this particular oldest-token
                    # eviction, even when a whole frame was appended in one call.
                    self._maintenance(index + 1, min(self.num_near, index + 1 + self.config.near_tokens))
        finally:
            self._defer_pair_refresh = False
        if dirty_slots is not None and absorbed_in_call > 0:
            self._refresh_dirty_slots(dirty_slots)
        self.near_keys, self.near_values = self.near_keys[:, :, evictions:].clone(), self.near_values[:, :, evictions:].clone()
        for name in ("near_positions", "near_visual", "near_spatial", "near_source_order"):
            setattr(self, name, getattr(self, name)[evictions:].clone())
        if self.config.maintenance_unit == "step" and absorbed_in_call > 0:
            self._maintenance(0, self.num_near)
        return []

    @torch.no_grad()
    def materialize_near(self):
        near_positions = self.near_positions.expand(self.num_layers, self.num_kv_heads, self.num_near, 3)
        return self.near_keys, self.near_values, near_positions

    @torch.no_grad()
    def materialize_with_bias(self):
        b, k, s, d = self.banks, self.config.prototypes, self.config.pseudo_tokens, self.head_dim
        if self.config.residual_mode == "zero":
            far_keys = self.key_centers[:, :, None].expand(b, k, s, d).reshape(
                self.num_layers, self.num_kv_heads, k * s, d
            ).to(self.dtype)
            far_values = self.value_centers[:, :, None].expand(b, k, s, d).reshape_as(far_keys).to(self.dtype)
        else:
            active_residual = (self.mass > 0) & (self.residual_count > 0) & self.codebooks_ready[:, None]
            active_counts = active_residual.sum(-1)
            max_count = int(active_counts.max().item()) if b > 0 else 0
            if max_count == 0:
                far_keys = self.key_centers[:, :, None].expand(b, k, s, d).reshape(
                    self.num_layers, self.num_kv_heads, k * s, d
                ).to(self.dtype)
                far_values = self.value_centers[:, :, None].expand(b, k, s, d).reshape_as(far_keys).to(self.dtype)
            elif int(active_counts.min().item()) == k:
                # Steady-state fast path: all banks & slots have active residuals;
                # decode keys and values directly without argsort/gather/scatter or extra
                # 2*B peak-memory concatenation, then add centers in place.
                res_k = decode_residual_modes(
                    self.key_histograms, self.key_codebooks, s, self.config.beam_size, self.config.smoothing
                )
                res_k.add_(self.key_centers[:, :, None].float())
                far_keys = res_k.reshape(self.num_layers, self.num_kv_heads, k * s, d).to(self.dtype)
                del res_k
                res_v = decode_residual_modes(
                    self.value_histograms, self.value_codebooks, s, self.config.beam_size, self.config.smoothing
                )
                res_v.add_(self.value_centers[:, :, None].float())
                far_values = res_v.reshape_as(far_keys).to(self.dtype)
                del res_v
            else:
                residual_keys = torch.zeros((b, k, s, d), device=self.device)
                residual_values = torch.zeros_like(residual_keys)
                # Do not run expensive beam searches over empty/untrained prototypes.
                # Compact eligible slots per bank without changing their output order.
                banks = torch.where(active_counts > 0)[0]
                slots = torch.argsort(active_residual[banks].long(), dim=-1, descending=True, stable=True)[:, :max_count]
                valid = active_residual[banks[:, None], slots]
                mask = valid[:, :, None, None]
                for hist, books, target in (
                    (self.key_histograms, self.key_codebooks, residual_keys),
                    (self.value_histograms, self.value_codebooks, residual_values),
                ):
                    decoded = decode_residual_modes(
                        hist[banks[:, None], slots], books[banks], s, self.config.beam_size, self.config.smoothing
                    )
                    target[banks[:, None], slots] = decoded * mask
                residual_keys.add_(self.key_centers[:, :, None].float())
                residual_values.add_(self.value_centers[:, :, None].float())
                far_keys = residual_keys.reshape(self.num_layers, self.num_kv_heads, k * s, d).to(self.dtype)
                far_values = residual_values.reshape_as(far_keys).to(self.dtype)
        far_positions = self.source_positions[:, :, None].expand(b, k, s, 3).reshape(
            self.num_layers, self.num_kv_heads, k * s, 3
        ).to(self.near_positions.dtype)
        if self.config.mass_bias_mode == "split_log_mass":
            bias = (self.mass.float().clamp_min(1) / s).log().masked_fill(self.mass <= 0, -torch.inf)
        else:
            bias = self.mass.float().clamp_min(1).log().masked_fill(self.mass <= 0, -torch.inf)
        far_bias = bias[:, :, None].expand(b, k, s).reshape(self.num_layers, self.num_kv_heads, k * s)
        near_positions = self.near_positions.expand(self.num_layers, self.num_kv_heads, self.num_near, 3)
        return (torch.cat((self.near_keys, far_keys), 2), torch.cat((self.near_values, far_values), 2),
                torch.cat((near_positions, far_positions), 2),
                torch.cat((torch.zeros((self.num_layers, self.num_kv_heads, self.num_near), device=self.device), far_bias), 2))

    def materialize_raw(self):
        """For inspection only: attention must also apply materialize_with_bias."""
        return self.materialize_with_bias()[:3]

    def storage_bytes(self):
        return sum(value.numel() * value.element_size() for value in vars(self).values() if torch.is_tensor(value))

    def persistent_tensors(self):
        """Named persistent tensors for checkpoint/state-mutation auditing."""
        return {name: value for name, value in vars(self).items() if torch.is_tensor(value)}

    def stats(self):
        active = self.mass > 0
        active_per_bank = active.sum(-1)
        active_mass = self.mass[active]
        return {"near_tokens": self.num_near, "far_prototypes": self.num_prototypes,
                "active_prototypes_per_bank": active_per_bank.tolist(),
                "active_prototypes_min": int(active_per_bank.min()),
                "active_prototypes_max": int(active_per_bank.max()),
                "mass_min": int(active_mass.min()) if active_mass.numel() else 0,
                "mass_max": int(active_mass.max()) if active_mass.numel() else 0,
                "pseudo_tokens_per_prototype": self.config.pseudo_tokens,
                "context_tokens": self.num_near + self.num_prototypes * self.config.pseudo_tokens,
                "context_token_capacity": self.config.context_tokens,
                "storage_bytes": self.storage_bytes(), "ingested_tokens": self.ingested_tokens,
                "absorbed_visual_tokens": self.absorbed_visual_tokens, "dropped_tokens": self.dropped_tokens,
                "assignment_decisions": self.assignment_decisions, "merges": self.merges,
                "reseeds": self.reseeds, "decays": self.decays,
                "codebooks_ready_per_bank": self.codebooks_ready.tolist(),
                "codebooks_ready_banks": int(self.codebooks_ready.sum()),
                "warmup_residuals_per_bank": self.warmup_count.tolist(),
                "residual_observations_per_bank": self.residual_count.sum(-1).tolist(),
                "update_step": self.current_step,
                "maintenance_unit": self.config.maintenance_unit,
                "reseed_on_merge": self.config.reseed_on_merge,
                "mass_bias_mode": self.config.mass_bias_mode,
                "anchor_mode": self.config.anchor_mode,
                "ingest_mode": self.config.ingest_mode,
                "center_dtype": self.config.center_dtype,
                "near_capacity_includes_nonvisual_delimiters": True}


ProtoKVState = ProtoKVMemory
