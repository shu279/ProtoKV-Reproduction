"""Five choices for reproducing ProtoKV Algorithms 1–4.

These variants preserve the baseline code and change one or more settings
to explore alternative interpretations of arXiv:2606.26762v1.
1. Ingest-time KV & ``log_mass`` placement (Algorithm 4 is titled
   "Query-Time Pseudo-Token Decoding and Attention"):
   - ``ingest_near__query_log_mass``: Near-only during ingest; ``+log n_k`` at query.
   - ``ingest_protokv_zero__query_log_mass``: Near+Far during ingest with ZERO
     mass bias on active prototypes (``-inf`` on inactive); ``+log n_k`` ONLY at
     query time per literal Algorithm 4.
   - ``ingest_protokv_log__query_log_mass``: Frozen baseline
     (``+log n_k`` at both ingest and query).
2. ``reseed_on_merge`` (Algorithm 2 lines 14--18 literal recycling of merge-vacated
   donor slots vs ``reseed_on_merge=False``).
3. Time clock ``t`` unit (2-frame Qwen temporal-patch step vs 1-frame step, i.e.,
   incrementing ``t`` by ``time_step_stride=2`` per temporal patch so ``T_idle=120``
   literally means 120 frames).
4. SWA Attention Sink check (Xiao et al. 2024 is cited alongside SWA in §§1--2):
   retain ``0``, ``4``, or ``16`` initial visual sink tokens inside the exact same
   visual budget ``|M|``.
5. Merge threshold L2-norm audit (Algorithm 2 line 7: ``||c_i - c_j||_2 < 0.20``,
   ``||p_i - p_j||_2 < 0.25``): measure raw Qwen2.5-VL Key/Value & center L2 norms
   and exact pairwise merge-eligible counts under raw Euclidean distance vs
   unit-L2-normalized Euclidean distance (cosine-equivalent: ``cos_K > 0.980``,
   ``cos_V > 0.96875``), and evaluate the unit-normalized L2 merge interpretation.

All auxiliary runtime diagnostics live in plain Python dicts (``self._alg_aux`` /
``self._sink_aux``), never as direct Tensor attributes, so ``storage_bytes()``,
``persistent_tensors()``, ``state_digest()``, and ``stats()`` remain strictly
identical to unmodified ``ProtoKVMemory`` / ``MemoryState``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Any, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F
from transformers.cache_utils import DynamicCache

from .memory import MemoryConfig, MemoryState
from .protokv import ProtoKVConfig, ProtoKVMemory
from .protokv_diagnostics import InstrumentedProtoKVMemory
from .qwen_backend import StreamCursor
from .video_backend import PreparedVideo, QwenVideoBackend

VALID_MEMORY_KINDS = ("protokv", "swa")
VALID_INGEST_MODES = ("protokv", "near")
VALID_INGEST_BIAS_MODES = ("log_mass", "zero", "none")
VALID_QUERY_BIAS_MODES = ("log_mass", "split_log_mass", "zero", "none")
VALID_MERGE_METRICS = ("raw_l2", "unit_norm_l2")


@dataclass(frozen=True)
class PaperAlgVariantPolicy:
    """Configuration for a legitimate paper-faithful Alg. 1--4 interpretation.

    The default ``PaperAlgVariantPolicy()`` reproduces our frozen
    baseline (``ingest_protokv_log__query_log_mass``) bit-identically.
    """

    memory_kind: str = "protokv"
    ingest_mode: str = "protokv"
    ingest_bias_mode: str = "log_mass"
    query_bias_mode: str = "log_mass"
    reseed_on_merge: bool = False
    time_step_stride: int = 1
    swa_sink_tokens: int = 0
    merge_distance_metric: str = "raw_l2"

    def __post_init__(self) -> None:
        if self.memory_kind not in VALID_MEMORY_KINDS:
            raise ValueError(f"memory_kind must be one of {VALID_MEMORY_KINDS}, got {self.memory_kind!r}")
        if self.ingest_mode not in VALID_INGEST_MODES:
            raise ValueError(f"ingest_mode must be one of {VALID_INGEST_MODES}, got {self.ingest_mode!r}")
        if self.ingest_bias_mode not in VALID_INGEST_BIAS_MODES:
            raise ValueError(
                f"ingest_bias_mode must be one of {VALID_INGEST_BIAS_MODES}, got {self.ingest_bias_mode!r}"
            )
        if self.query_bias_mode not in VALID_QUERY_BIAS_MODES:
            raise ValueError(
                f"query_bias_mode must be one of {VALID_QUERY_BIAS_MODES}, got {self.query_bias_mode!r}"
            )
        if not isinstance(self.reseed_on_merge, bool):
            raise ValueError("reseed_on_merge must be a boolean")
        if not isinstance(self.time_step_stride, int) or isinstance(self.time_step_stride, bool) or self.time_step_stride < 1:
            raise ValueError("time_step_stride must be a positive integer")
        if not isinstance(self.swa_sink_tokens, int) or isinstance(self.swa_sink_tokens, bool) or self.swa_sink_tokens < 0:
            raise ValueError("swa_sink_tokens must be a nonnegative integer")
        if self.merge_distance_metric not in VALID_MERGE_METRICS:
            raise ValueError(
                f"merge_distance_metric must be one of {VALID_MERGE_METRICS}, got {self.merge_distance_metric!r}"
            )
        if self.memory_kind == "swa":
            if self.ingest_mode != "near" or self.ingest_bias_mode != "none" or self.query_bias_mode != "none":
                raise ValueError("SWA policies must set ingest_mode='near', ingest_bias_mode='none', query_bias_mode='none'")
            if self.merge_distance_metric != "raw_l2" or self.reseed_on_merge or self.time_step_stride != 1:
                raise ValueError("SWA policies do not use ProtoKV merge/reseed/clock options")
        else:
            if self.swa_sink_tokens != 0:
                raise ValueError("swa_sink_tokens is only valid when memory_kind='swa'")
            if self.ingest_mode == "near" and self.ingest_bias_mode != "none":
                raise ValueError("ingest_mode='near' must set ingest_bias_mode='none'")
            if self.ingest_mode == "protokv" and self.ingest_bias_mode not in ("log_mass", "zero"):
                raise ValueError("ingest_mode='protokv' must set ingest_bias_mode to 'log_mass' or 'zero'")
            if self.query_bias_mode not in ("log_mass", "split_log_mass", "zero"):
                raise ValueError("ProtoKV query_bias_mode must be 'log_mass', 'split_log_mass', or 'zero'")

    @property
    def is_baseline_noop(self) -> bool:
        """True iff this policy matches unmodified frozen ProtoKV bit-identically."""
        return (
            self.memory_kind == "protokv"
            and self.ingest_mode == "protokv"
            and self.ingest_bias_mode == "log_mass"
            and self.query_bias_mode == "log_mass"
            and self.reseed_on_merge is False
            and self.time_step_stride == 1
            and self.swa_sink_tokens == 0
            and self.merge_distance_metric == "raw_l2"
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VariantSpec:
    """Named paper-ambiguity audit arm."""

    name: str
    label: str
    axis: str
    description: str
    policy: PaperAlgVariantPolicy


def get_variant_specs() -> dict[str, VariantSpec]:
    """Return all canonical paper-interpretation audit arms."""
    specs = [
        # Axis 4: SWA Attention Sink Check (Xiao et al. 2024 cited in §§1-2)
        VariantSpec(
            name="swa_sink0",
            label="SWA (0 visual sinks, exact baseline)",
            axis="axis4_swa_sink",
            description="Sliding-Window Attention retaining the most recent |M| visual tokens (0 initial visual sinks).",
            policy=PaperAlgVariantPolicy(
                memory_kind="swa",
                ingest_mode="near",
                ingest_bias_mode="none",
                query_bias_mode="none",
                swa_sink_tokens=0,
            ),
        ),
        VariantSpec(
            name="swa_sink4",
            label="SWA (4 visual sinks + recent |M|-4)",
            axis="axis4_swa_sink",
            description="StreamingLLM-style SWA retaining the first 4 visual tokens as attention sinks + most recent |M|-4 tokens.",
            policy=PaperAlgVariantPolicy(
                memory_kind="swa",
                ingest_mode="near",
                ingest_bias_mode="none",
                query_bias_mode="none",
                swa_sink_tokens=4,
            ),
        ),
        VariantSpec(
            name="swa_sink16",
            label="SWA (16 visual sinks + recent |M|-16)",
            axis="axis4_swa_sink",
            description="StreamingLLM-style SWA retaining the first 16 visual tokens as attention sinks + most recent |M|-16 tokens.",
            policy=PaperAlgVariantPolicy(
                memory_kind="swa",
                ingest_mode="near",
                ingest_bias_mode="none",
                query_bias_mode="none",
                swa_sink_tokens=16,
            ),
        ),
        # Frozen Baseline & Axis 1: Ingest-time KV & log_mass placement (Alg. 4)
        VariantSpec(
            name="ingest_protokv_log__query_log_mass",
            label="ProtoKV Baseline (ingest=Near+Far+log_m, query=+log_m)",
            axis="axis1_ingest_bias",
            description="Frozen baseline: Near+Far with +log n_k during both streaming ingestion and query.",
            policy=PaperAlgVariantPolicy(
                memory_kind="protokv",
                ingest_mode="protokv",
                ingest_bias_mode="log_mass",
                query_bias_mode="log_mass",
                reseed_on_merge=False,
                time_step_stride=1,
                merge_distance_metric="raw_l2",
            ),
        ),
        VariantSpec(
            name="ingest_protokv_zero__query_log_mass",
            label="ProtoKV Alg.4 Literal (ingest=Near+Far zero-bias, query=+log_m)",
            axis="axis1_ingest_bias",
            description=(
                "NEW: Near+Far pseudo-tokens visible during ingestion with ZERO mass bias (0 active, -inf inactive), "
                "applying +log n_k ONLY at query time per literal Algorithm 4."
            ),
            policy=PaperAlgVariantPolicy(
                memory_kind="protokv",
                ingest_mode="protokv",
                ingest_bias_mode="zero",
                query_bias_mode="log_mass",
                reseed_on_merge=False,
                time_step_stride=1,
                merge_distance_metric="raw_l2",
            ),
        ),
        VariantSpec(
            name="ingest_near__query_log_mass",
            label="ProtoKV Near-Ingest (ingest=Near-only, query=Near+Far+log_m)",
            axis="axis1_ingest_bias",
            description="Near-only KV cache during frame ingestion; Near+Far with +log n_k at query time.",
            policy=PaperAlgVariantPolicy(
                memory_kind="protokv",
                ingest_mode="near",
                ingest_bias_mode="none",
                query_bias_mode="log_mass",
                reseed_on_merge=False,
                time_step_stride=1,
                merge_distance_metric="raw_l2",
            ),
        ),
        # Axis 2: reseed_on_merge=True (literal Alg. 2 lines 14-18)
        VariantSpec(
            name="reseed_on_merge_true",
            label="ProtoKV Literal Alg.2 (reseed_on_merge=True, raw L2)",
            axis="axis2_reseed_on_merge",
            description="Literal Algorithm 2 lines 14-18: immediately reseed merge-vacated donor slots from recent B_near.",
            policy=PaperAlgVariantPolicy(
                memory_kind="protokv",
                ingest_mode="protokv",
                ingest_bias_mode="log_mass",
                query_bias_mode="log_mass",
                reseed_on_merge=True,
                time_step_stride=1,
                merge_distance_metric="raw_l2",
            ),
        ),
        # Axis 3: Time clock t unit (1-frame step vs 2-frame temporal patch)
        VariantSpec(
            name="time_clock_frame_step",
            label="ProtoKV 1-Frame Clock (t += 2/patch, T_idle=120 frames)",
            axis="axis3_time_clock",
            description=(
                "Increment time clock t by frames_in_unit=2 per Qwen temporal patch so T_idle=120 "
                "literally equals 120 frames (60 temporal patches, 1/2 real-time scale vs patch-step clock)."
            ),
            policy=PaperAlgVariantPolicy(
                memory_kind="protokv",
                ingest_mode="protokv",
                ingest_bias_mode="log_mass",
                query_bias_mode="log_mass",
                reseed_on_merge=False,
                time_step_stride=2,
                merge_distance_metric="raw_l2",
            ),
        ),
        # Axis 5: Unit-normalized L2 merge distance interpretation
        VariantSpec(
            name="merge_unit_norm_l2",
            label="ProtoKV Unit-Norm L2 Merge (||c_i/||c_i|| - c_j/||c_j||||_2 < 0.20)",
            axis="axis5_merge_l2",
            description=(
                "Apply Algorithm 2 merge thresholds (0.20, 0.25) on unit-L2-normalized centers "
                "(equivalent to cos_K > 0.980, cos_V > 0.96875) with reseed_on_merge=False."
            ),
            policy=PaperAlgVariantPolicy(
                memory_kind="protokv",
                ingest_mode="protokv",
                ingest_bias_mode="log_mass",
                query_bias_mode="log_mass",
                reseed_on_merge=False,
                time_step_stride=1,
                merge_distance_metric="unit_norm_l2",
            ),
        ),
        VariantSpec(
            name="merge_unit_norm_l2__reseed_true",
            label="ProtoKV Unit-Norm L2 Merge + reseed_on_merge=True",
            axis="axis5_merge_l2",
            description=(
                "Combines unit-normalized L2 merge (so merges fire on real Qwen2.5-VL streams) "
                "with literal Algorithm 2 lines 14-18 reseed_on_merge=True."
            ),
            policy=PaperAlgVariantPolicy(
                memory_kind="protokv",
                ingest_mode="protokv",
                ingest_bias_mode="log_mass",
                query_bias_mode="log_mass",
                reseed_on_merge=True,
                time_step_stride=1,
                merge_distance_metric="unit_norm_l2",
            ),
        ),
    ]
    return {s.name: s for s in specs}


def resolve_variant(
    base_cfg: ProtoKVConfig,
    variant_name: str,
) -> tuple[ProtoKVConfig, PaperAlgVariantPolicy, VariantSpec]:
    """Resolve a named variant into (effective_protokv_cfg, policy, spec)."""
    specs = get_variant_specs()
    if variant_name not in specs:
        raise ValueError(f"Unknown variant {variant_name!r}; expected one of {sorted(specs)}")
    spec = specs[variant_name]
    pol = spec.policy
    if pol.memory_kind == "swa":
        return base_cfg, pol, spec
    eff_cfg = replace(
        base_cfg,
        ingest_mode=pol.ingest_mode,
        reseed_on_merge=pol.reseed_on_merge,
        mass_bias_mode="log_mass" if pol.query_bias_mode == "zero" else pol.query_bias_mode,
    )
    return eff_cfg, pol, spec


# ---------------------------------------------------------------------------
# Axis 4: SWA Attention Sink Memory (Xiao et al. 2024)

class AttentionSinkSWAMemory(MemoryState):
    """Budget-matched Sliding-Window Attention with ``k`` initial visual attention sinks.

    Retains the earliest ``sink_tokens`` visual tokens at the front of ``near_*``
    plus the most recent ``near_tokens - sink_tokens`` tokens, keeping total
    query-time visual context length strictly ``<= near_tokens`` and persistent
    storage bytes identical to unmodified ``MemoryState``.

    When ``sink_tokens == 0``, ``compress()`` delegates directly to
    ``MemoryState.compress()`` for 100% bit-identical baseline parity.
    """

    def __init__(
        self,
        config: MemoryConfig,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        feature_dim: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        *,
        sink_tokens: int = 0,
    ) -> None:
        if config.prototypes != 0:
            raise ValueError("AttentionSinkSWAMemory requires MemoryConfig(prototypes=0).")
        if not isinstance(sink_tokens, int) or isinstance(sink_tokens, bool) or sink_tokens < 0:
            raise ValueError("sink_tokens must be a nonnegative integer.")
        if config.near_tokens == 0 and sink_tokens != 0:
            raise ValueError("sink_tokens must be 0 when near_tokens == 0.")
        if config.near_tokens > 0 and sink_tokens >= config.near_tokens:
            raise ValueError(
                f"sink_tokens ({sink_tokens}) must be strictly smaller than near_tokens ({config.near_tokens})."
            )
        super().__init__(config, num_layers, num_kv_heads, head_dim, feature_dim, device=device, dtype=dtype)
        self._sink_aux: dict[str, Any] = {
            "sink_tokens": int(sink_tokens),
            "evicted_middle_tokens": 0,
            "sink_locked": False,
        }

    @property
    def sink_tokens(self) -> int:
        return int(self._sink_aux["sink_tokens"])

    def sink_stats(self) -> dict[str, Any]:
        s = self.sink_tokens
        retained_sinks = min(s, self.num_near)
        recent_count = max(0, self.num_near - retained_sinks)
        sink_max_pos_t = (
            int(self.near_positions[:retained_sinks, 0].max().item()) if retained_sinks > 0 else None
        )
        recent_min_pos_t = (
            int(self.near_positions[retained_sinks:, 0].min().item()) if recent_count > 0 else None
        )
        return {
            "sink_tokens_configured": s,
            "sink_tokens_retained": retained_sinks,
            "recent_tokens_retained": recent_count,
            "total_visual_tokens": int(self.num_near),
            "budget_tokens": int(self.config.near_tokens),
            "evicted_middle_tokens": int(self._sink_aux["evicted_middle_tokens"]),
            "sink_locked": bool(self._sink_aux["sink_locked"]),
            "sink_max_pos_t": sink_max_pos_t,
            "recent_min_pos_t": recent_min_pos_t,
        }

    def clone(self) -> "AttentionSinkSWAMemory":
        other = AttentionSinkSWAMemory(
            self.config,
            self.num_layers,
            self.num_kv_heads,
            self.head_dim,
            self.feature_dim,
            self.device,
            self.dtype,
            sink_tokens=self.sink_tokens,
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
        other._sink_aux = dict(self._sink_aux)
        return other

    @torch.no_grad()
    def compress(self, *args, **kwargs):
        s = self.sink_tokens
        if s == 0:
            return super().compress(*args, **kwargs)
        evictions = max(0, self.num_near - self.config.near_tokens)
        if evictions == 0:
            return []
        # Keep earliest `s` tokens (`[:s]`) and most recent `near_tokens - s` tokens (`[s + evictions:]`).
        tail_start = s + evictions
        self.near_keys = torch.cat((self.near_keys[:, :, :s], self.near_keys[:, :, tail_start:]), dim=2).clone()
        self.near_values = torch.cat((self.near_values[:, :, :s], self.near_values[:, :, tail_start:]), dim=2).clone()
        self.near_positions = torch.cat((self.near_positions[:s], self.near_positions[tail_start:]), dim=0).clone()
        self.near_visual = torch.cat((self.near_visual[:s], self.near_visual[tail_start:]), dim=0).clone()
        self.history_sum = torch.cat((self.history_sum[:s], self.history_sum[tail_start:]), dim=0).clone()
        self.history_count = torch.cat((self.history_count[:s], self.history_count[tail_start:]), dim=0).clone()
        self.dropped_tokens += evictions
        self._sink_aux["evicted_middle_tokens"] += evictions
        self._sink_aux["sink_locked"] = True
        return []


# ---------------------------------------------------------------------------
# Axis 5: Quantitative Raw KV & Pairwise Center L2-Norm Audit Helpers

def _summarize_1d_samples(values: Tensor, probs: Sequence[float] = (0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)) -> dict[str, Any]:
    if values.numel() == 0:
        return {
            "count": 0,
            "min": None,
            "mean": None,
            "max": None,
            **{f"p{int(round(p * 100)):02d}": None for p in probs},
        }
    flat = values.detach().float().reshape(-1)
    q_t = torch.tensor(list(probs), device=flat.device, dtype=torch.float32)
    qs = torch.quantile(flat, q_t).cpu().tolist()
    out: dict[str, Any] = {
        "count": int(flat.numel()),
        "min": float(flat.min().item()),
        "mean": float(flat.mean().item()),
        "max": float(flat.max().item()),
    }
    for p, val in zip(probs, qs):
        out[f"p{int(round(p * 100)):02d}"] = float(val)
    return out


@torch.no_grad()
def audit_protokv_merge_distances(
    memory: ProtoKVMemory,
    *,
    max_banks: int | None = None,
    row_chunk: int = 256,
    quantile_sample_pairs: int = 200_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Read-only exact audit of prototype center L2 norms & pairwise merge distances.

    Measures across all active prototype pairs ``(i < j)`` in each bank:
      - Prototype center L2 norms ``||c_k||_2``, ``||p_k||_2``.
      - Exact counts of pairs satisfying ``||c_i - c_j||_2 < eps_K``,
        ``||p_i - p_j||_2 < eps_V``, and both simultaneously under:
        (a) raw Euclidean distance (unmodified Alg. 2 literal), and
        (b) unit-L2-normalized Euclidean distance (cosine-equivalent).
      - Quantiles (min, p01, p05, p10, p25, p50, p75, p90, p99, max, mean) of
        pairwise distances under both metrics.

    Leaves ``memory`` 100% unmodified.
    """
    b = memory.banks
    eps_k = float(memory.config.merge_key_threshold)
    eps_v = float(memory.config.merge_value_threshold)
    kt2 = eps_k * eps_k
    vt2 = eps_v * eps_v

    if max_banks is not None and b > max_banks:
        bank_ids = torch.linspace(0, b - 1, steps=max_banks, dtype=torch.long).unique().tolist()
    else:
        bank_ids = list(range(b))

    active_mask = memory.mass > 0
    kc_all = memory.key_centers.detach().float()
    vc_all = memory.value_centers.detach().float()

    active_kc_norms = kc_all[active_mask].norm(dim=-1)
    active_vc_norms = vc_all[active_mask].norm(dim=-1)

    total_pairs = 0
    raw_k_hit = 0
    raw_v_hit = 0
    raw_both_hit = 0
    unit_k_hit = 0
    unit_v_hit = 0
    unit_both_hit = 0

    raw_k_min = float("inf")
    raw_v_min = float("inf")
    unit_k_min = float("inf")
    unit_v_min = float("inf")

    raw_k_sum = 0.0
    raw_v_sum = 0.0
    unit_k_sum = 0.0
    unit_v_sum = 0.0

    per_bank_sample_budget = max(16, quantile_sample_pairs // max(len(bank_ids), 1))
    gen = torch.Generator(device="cpu").manual_seed(seed)

    sample_raw_k: list[Tensor] = []
    sample_raw_v: list[Tensor] = []
    sample_unit_k: list[Tensor] = []
    sample_unit_v: list[Tensor] = []

    for bi in bank_ids:
        idx = torch.where(active_mask[bi])[0]
        m = int(idx.numel())
        if m < 2:
            continue
        k_sub = kc_all[bi, idx]  # [M, D]
        v_sub = vc_all[bi, idx]  # [M, D]
        ku_sub = F.normalize(k_sub, dim=-1, eps=1e-8)
        vu_sub = F.normalize(v_sub, dim=-1, eps=1e-8)

        k_n2 = k_sub.square().sum(-1)  # [M]
        v_n2 = v_sub.square().sum(-1)  # [M]
        ku_n2 = ku_sub.square().sum(-1)
        vu_n2 = vu_sub.square().sum(-1)

        bank_pairs = m * (m - 1) // 2
        total_pairs += bank_pairs

        # Exact upper-triangular pairwise evaluation in bounded row chunks.
        for r0 in range(0, m - 1, row_chunk):
            r1 = min(m - 1, r0 + row_chunk)
            c0 = r0 + 1
            kc_r = k_sub[r0:r1]          # [R, D]
            kc_c = k_sub[c0:]            # [C, D]
            vc_r = v_sub[r0:r1]
            vc_c = v_sub[c0:]
            kuc_r = ku_sub[r0:r1]
            kuc_c = ku_sub[c0:]
            vuc_r = vu_sub[r0:r1]
            vuc_c = vu_sub[c0:]

            # Valid upper-triangular mask: global row (r0 + i) < global col (c0 + j)
            row_ids = torch.arange(r0, r1, device=k_sub.device)[:, None]
            col_ids = torch.arange(c0, m, device=k_sub.device)[None, :]
            upper = row_ids < col_ids  # [R, C]

            # Raw squared L2 via exact GEMM + clamp_min(0)
            rk2 = (k_n2[r0:r1, None] + k_n2[None, c0:] - 2.0 * (kc_r @ kc_c.T)).clamp_min(0.0)
            rv2 = (v_n2[r0:r1, None] + v_n2[None, c0:] - 2.0 * (vc_r @ vc_c.T)).clamp_min(0.0)
            # Re-verify exact subtraction on any pair within 1% screening margin for strict float32 exactness
            rk_near = upper & (rk2 < kt2 + 1e-3 * (k_n2[r0:r1, None] + k_n2[None, c0:]) + 1e-5)
            if rk_near.any():
                ii, jj = torch.where(rk_near)
                rk2_exact = (kc_r[ii] - kc_c[jj]).square().sum(-1)
                rk2[ii, jj] = rk2_exact
            rv_near = upper & (rv2 < vt2 + 1e-3 * (v_n2[r0:r1, None] + v_n2[None, c0:]) + 1e-5)
            if rv_near.any():
                ii, jj = torch.where(rv_near)
                rv2_exact = (vc_r[ii] - vc_c[jj]).square().sum(-1)
                rv2[ii, jj] = rv2_exact

            rk_ok = upper & (rk2 < kt2)
            rv_ok = upper & (rv2 < vt2)
            raw_k_hit += int(rk_ok.sum().item())
            raw_v_hit += int(rv_ok.sum().item())
            raw_both_hit += int((rk_ok & rv_ok).sum().item())

            rk_d = rk2[upper].sqrt()
            rv_d = rv2[upper].sqrt()
            if rk_d.numel() > 0:
                raw_k_min = min(raw_k_min, float(rk_d.min().item()))
                raw_v_min = min(raw_v_min, float(rv_d.min().item()))
                raw_k_sum += float(rk_d.sum().item())
                raw_v_sum += float(rv_d.sum().item())

            # Unit-normalized squared L2
            uk2 = (ku_n2[r0:r1, None] + ku_n2[None, c0:] - 2.0 * (kuc_r @ kuc_c.T)).clamp_min(0.0)
            uv2 = (vu_n2[r0:r1, None] + vu_n2[None, c0:] - 2.0 * (vuc_r @ vuc_c.T)).clamp_min(0.0)
            uk_near = upper & (uk2 < kt2 + 1e-3 * (ku_n2[r0:r1, None] + ku_n2[None, c0:]) + 1e-5)
            if uk_near.any():
                ii, jj = torch.where(uk_near)
                uk2[ii, jj] = (kuc_r[ii] - kuc_c[jj]).square().sum(-1)
            uv_near = upper & (uv2 < vt2 + 1e-3 * (vu_n2[r0:r1, None] + vu_n2[None, c0:]) + 1e-5)
            if uv_near.any():
                ii, jj = torch.where(uv_near)
                uv2[ii, jj] = (vuc_r[ii] - vuc_c[jj]).square().sum(-1)

            uk_ok = upper & (uk2 < kt2)
            uv_ok = upper & (uv2 < vt2)
            unit_k_hit += int(uk_ok.sum().item())
            unit_v_hit += int(uv_ok.sum().item())
            unit_both_hit += int((uk_ok & uv_ok).sum().item())

            uk_d = uk2[upper].sqrt()
            uv_d = uv2[upper].sqrt()
            if uk_d.numel() > 0:
                unit_k_min = min(unit_k_min, float(uk_d.min().item()))
                unit_v_min = min(unit_v_min, float(uv_d.min().item()))
                unit_k_sum += float(uk_d.sum().item())
                unit_v_sum += float(uv_d.sum().item())

        # Deterministic uniform random sample of pairs in this bank for quantiles.
        if bank_pairs <= per_bank_sample_budget:
            tri_i, tri_j = torch.triu_indices(m, m, offset=1, device=k_sub.device)
        else:
            # Sample i != j uniformly by sampling pairs with replacement and deduplicating i < j
            n_draw = per_bank_sample_budget
            ri = torch.randint(0, m, (n_draw,), generator=gen).to(k_sub.device)
            rj = torch.randint(0, m - 1, (n_draw,), generator=gen).to(k_sub.device)
            rj = rj + (rj >= ri).long()
            tri_i = torch.minimum(ri, rj)
            tri_j = torch.maximum(ri, rj)
        sample_raw_k.append((k_sub[tri_i] - k_sub[tri_j]).norm(dim=-1).cpu())
        sample_raw_v.append((v_sub[tri_i] - v_sub[tri_j]).norm(dim=-1).cpu())
        sample_unit_k.append((ku_sub[tri_i] - ku_sub[tri_j]).norm(dim=-1).cpu())
        sample_unit_v.append((vu_sub[tri_i] - vu_sub[tri_j]).norm(dim=-1).cpu())

    def _concat_or_empty(parts: list[Tensor]) -> Tensor:
        return torch.cat(parts) if parts else torch.empty(0, dtype=torch.float32)

    raw_k_q = _summarize_1d_samples(_concat_or_empty(sample_raw_k))
    raw_v_q = _summarize_1d_samples(_concat_or_empty(sample_raw_v))
    unit_k_q = _summarize_1d_samples(_concat_or_empty(sample_unit_k))
    unit_v_q = _summarize_1d_samples(_concat_or_empty(sample_unit_v))
    if total_pairs > 0:
        raw_k_q["exact_min"] = raw_k_min
        raw_k_q["exact_mean"] = raw_k_sum / total_pairs
        raw_v_q["exact_min"] = raw_v_min
        raw_v_q["exact_mean"] = raw_v_sum / total_pairs
        unit_k_q["exact_min"] = unit_k_min
        unit_k_q["exact_mean"] = unit_k_sum / total_pairs
        unit_v_q["exact_min"] = unit_v_min
        unit_v_q["exact_mean"] = unit_v_sum / total_pairs

    return {
        "banks_audited": len(bank_ids),
        "total_banks": b,
        "active_prototypes_total": int(active_mask.sum().item()),
        "total_active_pairs_audited": int(total_pairs),
        "merge_key_threshold": eps_k,
        "merge_value_threshold": eps_v,
        "unit_norm_key_cosine_equiv": float(1.0 - 0.5 * kt2),
        "unit_norm_value_cosine_equiv": float(1.0 - 0.5 * vt2),
        "center_key_l2_norms": _summarize_1d_samples(active_kc_norms.cpu()),
        "center_value_l2_norms": _summarize_1d_samples(active_vc_norms.cpu()),
        "raw_l2": {
            "pairs_key_below_threshold": int(raw_k_hit),
            "pairs_value_below_threshold": int(raw_v_hit),
            "pairs_both_below_threshold": int(raw_both_hit),
            "frac_both_below_threshold": (raw_both_hit / total_pairs) if total_pairs > 0 else 0.0,
            "key_distance_quantiles": raw_k_q,
            "value_distance_quantiles": raw_v_q,
        },
        "unit_norm_l2": {
            "pairs_key_below_threshold": int(unit_k_hit),
            "pairs_value_below_threshold": int(unit_v_hit),
            "pairs_both_below_threshold": int(unit_both_hit),
            "frac_both_below_threshold": (unit_both_hit / total_pairs) if total_pairs > 0 else 0.0,
            "key_distance_quantiles": unit_k_q,
            "value_distance_quantiles": unit_v_q,
        },
        "recorded_merges": int(memory.merges),
        "recorded_reseeds": int(memory.reseeds),
        "recorded_decays": int(memory.decays),
    }


# ---------------------------------------------------------------------------
# Axes 1, 2, 3, 5: Thin Paper-Faithful ProtoKVMemory Subclass

class PaperAlgProtoKVMemory(InstrumentedProtoKVMemory):
    """Thin paper-interpretation wrapper over ``InstrumentedProtoKVMemory``.

    Leaves ``protokv.py`` 100% untouched. All auxiliary diagnostic buffers live
    in ``self._alg_aux`` (plain Python dict, zero direct Tensor attributes) so
    ``storage_bytes()``, ``persistent_tensors()``, ``state_digest()``, and
    ``stats()`` remain strictly identical to unmodified ``ProtoKVMemory``.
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
        *,
        policy: PaperAlgVariantPolicy | None = None,
        collect_l2_audit: bool = False,
        max_norm_samples: int = 8192,
    ) -> None:
        pol = policy or PaperAlgVariantPolicy()
        if pol.memory_kind != "protokv":
            raise ValueError("PaperAlgProtoKVMemory requires policy.memory_kind == 'protokv'")
        eff_cfg = replace(
            config,
            ingest_mode=pol.ingest_mode,
            reseed_on_merge=pol.reseed_on_merge,
            mass_bias_mode="log_mass" if pol.query_bias_mode == "zero" else pol.query_bias_mode,
        )
        super().__init__(eff_cfg, num_layers, num_kv_heads, head_dim, feature_dim, device=device, dtype=dtype)
        self.alg_policy = pol
        self._alg_aux: dict[str, Any] = {
            "collect_l2_audit": bool(collect_l2_audit),
            "max_norm_samples": int(max_norm_samples),
            "raw_kv_count": 0,
            "raw_k_sum": 0.0,
            "raw_v_sum": 0.0,
            "raw_k_min": float("inf"),
            "raw_k_max": 0.0,
            "raw_v_min": float("inf"),
            "raw_v_max": 0.0,
            "per_layer_k_sum": [0.0] * num_layers,
            "per_layer_v_sum": [0.0] * num_layers,
            "per_layer_count": [0] * num_layers,
            "raw_k_samples": [],
            "raw_v_samples": [],
            "unit_norm_merge_checks": 0,
            "unit_norm_pairs_added": 0,
        }

    @torch.no_grad()
    def append(self, keys, values, positions, is_visual, features_sum=None, features_count=None, spatial=None):
        super().append(keys, values, positions, is_visual, features_sum, features_count, spatial)
        if not self._alg_aux["collect_l2_audit"]:
            return
        vis = is_visual.to(keys.device)
        if not bool(vis.any().item()):
            return
        # Measure raw pre-RoPE visual Key/Value L2 norms (zero mutation).
        k_norms = keys[:, :, vis].detach().float().norm(dim=-1)  # [L, H, N_vis]
        v_norms = values[:, :, vis].detach().float().norm(dim=-1)
        count = int(k_norms.numel())
        self._alg_aux["raw_kv_count"] += count
        self._alg_aux["raw_k_sum"] += float(k_norms.sum().item())
        self._alg_aux["raw_v_sum"] += float(v_norms.sum().item())
        self._alg_aux["raw_k_min"] = min(self._alg_aux["raw_k_min"], float(k_norms.min().item()))
        self._alg_aux["raw_k_max"] = max(self._alg_aux["raw_k_max"], float(k_norms.max().item()))
        self._alg_aux["raw_v_min"] = min(self._alg_aux["raw_v_min"], float(v_norms.min().item()))
        self._alg_aux["raw_v_max"] = max(self._alg_aux["raw_v_max"], float(v_norms.max().item()))
        per_l_cnt = int(k_norms.shape[1] * k_norms.shape[2])
        k_l_sums = k_norms.sum(dim=(1, 2)).cpu().tolist()
        v_l_sums = v_norms.sum(dim=(1, 2)).cpu().tolist()
        for li in range(self.num_layers):
            self._alg_aux["per_layer_k_sum"][li] += float(k_l_sums[li])
            self._alg_aux["per_layer_v_sum"][li] += float(v_l_sums[li])
            self._alg_aux["per_layer_count"][li] += per_l_cnt
        # Keep bounded deterministic subsample for quantiles.
        cap = int(self._alg_aux["max_norm_samples"])
        if len(self._alg_aux["raw_k_samples"]) < cap:
            flat_k = k_norms.reshape(-1)
            flat_v = v_norms.reshape(-1)
            stride = max(1, flat_k.numel() // 128)
            take = min(cap - len(self._alg_aux["raw_k_samples"]), (flat_k.numel() + stride - 1) // stride)
            self._alg_aux["raw_k_samples"].extend(flat_k[::stride][:take].cpu().tolist())
            self._alg_aux["raw_v_samples"].extend(flat_v[::stride][:take].cpu().tolist())

    def raw_kv_norm_summary(self) -> dict[str, Any]:
        """Return summary of streamed raw pre-RoPE visual Key/Value L2 norms."""
        cnt = int(self._alg_aux["raw_kv_count"])
        if cnt == 0:
            return {"count": 0}
        k_samp = torch.tensor(self._alg_aux["raw_k_samples"], dtype=torch.float32)
        v_samp = torch.tensor(self._alg_aux["raw_v_samples"], dtype=torch.float32)
        k_q = _summarize_1d_samples(k_samp)
        v_q = _summarize_1d_samples(v_samp)
        k_q["exact_count"] = cnt
        k_q["exact_min"] = float(self._alg_aux["raw_k_min"])
        k_q["exact_mean"] = float(self._alg_aux["raw_k_sum"] / cnt)
        k_q["exact_max"] = float(self._alg_aux["raw_k_max"])
        v_q["exact_count"] = cnt
        v_q["exact_min"] = float(self._alg_aux["raw_v_min"])
        v_q["exact_mean"] = float(self._alg_aux["raw_v_sum"] / cnt)
        v_q["exact_max"] = float(self._alg_aux["raw_v_max"])
        per_layer_k_mean = [
            (self._alg_aux["per_layer_k_sum"][i] / self._alg_aux["per_layer_count"][i])
            if self._alg_aux["per_layer_count"][i] > 0 else None
            for i in range(self.num_layers)
        ]
        per_layer_v_mean = [
            (self._alg_aux["per_layer_v_sum"][i] / self._alg_aux["per_layer_count"][i])
            if self._alg_aux["per_layer_count"][i] > 0 else None
            for i in range(self.num_layers)
        ]
        return {
            "count": cnt,
            "raw_key_l2_norms": k_q,
            "raw_value_l2_norms": v_q,
            "per_layer_key_l2_mean": per_layer_k_mean,
            "per_layer_value_l2_mean": per_layer_v_mean,
        }

    def alg_stats(self) -> dict[str, Any]:
        return {
            "policy": self.alg_policy.to_dict(),
            "current_step": int(self.current_step),
            "merges": int(self.merges),
            "reseeds": int(self.reseeds),
            "decays": int(self.decays),
            "unit_norm_merge_checks": int(self._alg_aux["unit_norm_merge_checks"]),
            "unit_norm_pairs_added": int(self._alg_aux["unit_norm_pairs_added"]),
        }

    def audit_merge_distances(
        self,
        *,
        max_banks: int | None = None,
        row_chunk: int = 256,
        quantile_sample_pairs: int = 200_000,
        seed: int = 0,
    ) -> dict[str, Any]:
        """Run full read-only center + pairwise merge-distance audit + raw KV norms."""
        res = audit_protokv_merge_distances(
            self,
            max_banks=max_banks,
            row_chunk=row_chunk,
            quantile_sample_pairs=quantile_sample_pairs,
            seed=seed,
        )
        res["raw_input_kv_norms"] = self.raw_kv_norm_summary()
        return res

    # --- Axis 5: Unit-normalized L2 merge distance override ---

    def _refresh_pairs(self, banks, slots):
        if self.alg_policy.merge_distance_metric == "raw_l2":
            return super()._refresh_pairs(banks, slots)
        if banks.numel() == 0:
            return
        self._alg_aux["unit_norm_merge_checks"] += 1
        kt2 = self.config.merge_key_threshold ** 2
        vt2 = self.config.merge_value_threshold ** 2
        n = banks.numel()
        if kt2 <= 0.0 or vt2 <= 0.0:
            self._clear_merge_pairs_for_pairs(banks, slots)
            return
        kc_unit = F.normalize(self.key_centers.float(), dim=-1, eps=1e-8)
        kc_all = kc_unit if (banks is self._bank_indices) else kc_unit[banks]
        kc_slot = kc_unit[banks, slots]  # [N, D]
        mass_b = self.mass if (banks is self._bank_indices) else self.mass[banks]
        slot_active = mass_b[torch.arange(n, device=self.device), slots] > 0  # [N]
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
        vc_unit = F.normalize(self.value_centers.float(), dim=-1, eps=1e-8)
        exact_kd = (kc_unit[cand_b, cand_i] - kc_unit[cand_b, cand_j]).square().sum(-1)
        exact_vd = (vc_unit[cand_b, cand_i] - vc_unit[cand_b, cand_j]).square().sum(-1)
        exact_ok = (exact_kd < kt2) & (exact_vd < vt2)
        if exact_ok.any():
            nb = cand_b[exact_ok]
            self._alg_aux["unit_norm_pairs_added"] += int(nb.numel())
            self._add_merge_pairs(nb, cand_i[exact_ok], cand_j[exact_ok])

    def _refresh_dirty_slots(self, dirty_slots: Tensor, key_norm2: Tensor | None = None):
        if self.alg_policy.merge_distance_metric == "raw_l2":
            return super()._refresh_dirty_slots(dirty_slots, key_norm2=key_norm2)
        if not dirty_slots.any():
            return
        self._alg_aux["unit_norm_merge_checks"] += 1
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
        order = torch.argsort(dirty_slots.to(torch.int8), dim=-1, descending=True)[:, :max_dirty]
        dirty_valid = dirty_slots.gather(1, order)
        b_col = self._bank_indices[:, None]
        # IMPORTANT: ignore raw `key_norm2` passed from _compress_step_fast; normalize centers!
        kc_unit = F.normalize(self.key_centers.float(), dim=-1, eps=1e-8)
        vc_unit = F.normalize(self.value_centers.float(), dim=-1, eps=1e-8)
        k_norm2 = kc_unit.square().sum(-1)  # [B, K]
        dirty_active = dirty_valid & (self.mass[b_col, order] > 0)
        k_arange = torch.arange(k, device=self.device, dtype=torch.long)

        b_total = self.banks
        max_screen_elems = 8_000_000
        bank_chunk = max(1, min(b_total, max_screen_elems // max(1, max_dirty * k)))
        pair_chunk = 131_072

        ok_b_list: list[Tensor] = []
        ok_i_list: list[Tensor] = []
        ok_j_list: list[Tensor] = []

        for b0 in range(0, b_total, bank_chunk):
            b1 = min(b_total, b0 + bank_chunk)
            ord_c = order[b0:b1]
            da_c = dirty_active[b0:b1]
            if not bool(da_c.any().item()):
                continue
            kc_c = kc_unit[b0:b1]
            bc_col = torch.arange(b1 - b0, device=self.device, dtype=torch.long)[:, None]
            kc_dirty_c = kc_c[bc_col, ord_c]
            kn2_c = k_norm2[b0:b1]
            dn2_c = kc_dirty_c.square().sum(-1)
            dot_c = torch.bmm(kc_dirty_c, kc_c.transpose(1, 2))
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
                exact_kd = (kc_unit[pb, pi] - kc_unit[pb, pj]).square().sum(-1)
                exact_vd = (vc_unit[pb, pi] - vc_unit[pb, pj]).square().sum(-1)
                exact_ok = (exact_kd < kt2) & (exact_vd < vt2)
                if exact_ok.any():
                    ok_b_list.append(pb[exact_ok])
                    ok_i_list.append(pi[exact_ok])
                    ok_j_list.append(pj[exact_ok])

        self._clear_merge_pairs_for_slots(dirty_slots)
        if ok_b_list:
            ab = torch.cat(ok_b_list)
            self._alg_aux["unit_norm_pairs_added"] += int(ab.numel())
            self._add_merge_pairs(ab, torch.cat(ok_i_list), torch.cat(ok_j_list))


# ---------------------------------------------------------------------------
# Axes 1 & 3: Thin Video Backend Subclass (Zero Changes to video_backend.py)

class PaperAlgVideoBackend(QwenVideoBackend):
    """Thin ``QwenVideoBackend`` subclass supporting Axis 1 & Axis 3 interpretations.

    - Axis 1 (``ingest_bias_mode == "zero"``): during ``build_ingest_cache()``,
      materializes ``prefix + Near + Far`` pseudo-tokens with ``0.0`` bias on
      active prototypes and ``-inf`` on inactive slots, while ``build_cache()``
      continues to apply ``+log n_k`` at query time per literal Algorithm 4.
    - Axis 3 (``time_step_stride > 1``): during ``ingest_unit()``, increments
      ``memory.begin_frame((index + 1) * stride)`` so ``T_idle=120`` corresponds
      to 120 frames rather than 120 two-frame temporal patches.

    For unmodified ``ProtoKVMemory`` / ``MemoryState`` or baseline policies
    (``ingest_bias_mode == "log_mass"``, ``time_step_stride == 1``), both methods
    delegate directly to ``QwenVideoBackend`` for 100% bit-identical parity.
    """

    @torch.inference_mode()
    def build_ingest_cache(self, memory: Any, cursor: StreamCursor) -> DynamicCache:
        pol: PaperAlgVariantPolicy | None = getattr(memory, "alg_policy", None)
        if (
            pol is not None
            and pol.memory_kind == "protokv"
            and pol.ingest_mode == "protokv"
            and pol.ingest_bias_mode == "zero"
            and isinstance(memory, ProtoKVMemory)
        ):
            cache = self.build_cache(memory, cursor)
            bias = getattr(cache, self._BIAS_ATTRIBUTE, None)
            if bias is None:
                raise RuntimeError("Expected _protokv_log_mass bias attribute on ProtoKV cache.")
            prefix_len = int(cursor.prefix_positions.shape[0])
            near_len = int(memory.num_near)
            k = int(memory.config.prototypes)
            s = int(memory.config.pseudo_tokens)
            far_len = k * s
            far_raw = torch.zeros_like(memory.mass, dtype=torch.float32).masked_fill(
                memory.mass <= 0, -torch.inf,
            )
            far_bias = far_raw[:, :, None].expand(memory.banks, k, s).reshape(
                self.num_layers, self.num_kv_heads, far_len,
            )
            new_bias = bias.clone()
            new_bias[:, :, prefix_len + near_len : prefix_len + near_len + far_len] = far_bias
            setattr(cache, self._BIAS_ATTRIBUTE, new_bias)
            return cache
        return super().build_ingest_cache(memory, cursor)

    @torch.inference_mode()
    def ingest_unit(self, video: PreparedVideo, index: int, memory: Any, cursor: StreamCursor) -> dict:
        pol: PaperAlgVariantPolicy | None = getattr(memory, "alg_policy", None)
        stride = int(pol.time_step_stride) if pol is not None else 1
        if stride == 1:
            return super().ingest_unit(video, index, memory, cursor)
        if not 0 <= index < video.units:
            raise IndexError(index)
        tokens = video.tokens_per_unit
        start, end = index * tokens, (index + 1) * tokens
        ids = video.visual_ids[:, start:end].to(self.device)
        positions = video.visual_positions[start:end].to(self.device)
        patches = int(video.grid[0, 1] * video.grid[0, 2])
        grid = video.grid.clone().to(self.device)
        grid[0, 0] = 1
        pixels = video.pixels[index * patches : (index + 1) * patches].to(self.device, self.dtype)
        time_step = (index + 1) * stride
        if hasattr(memory, "begin_frame"):
            memory.begin_frame(time_step)
        out = self._forward(
            ids,
            positions,
            self.build_ingest_cache(memory, cursor),
            pixel_values_videos=pixels,
            video_grid_thw=grid,
        )
        keys, values = self._new_raw_kv(out.past_key_values, positions)
        memory.append(keys, values, positions, torch.ones(tokens, device=self.device, dtype=torch.bool))
        cursor.next_position = max(cursor.next_position, int(positions.max()) + 1)
        return {
            "unit": index,
            "visual_tokens": tokens,
            "next_position": cursor.next_position,
            "time_step": time_step,
        }


def make_variant_memory(
    variant_name: str,
    base_protokv_cfg: ProtoKVConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
    collect_l2_audit: bool = False,
) -> tuple[PaperAlgProtoKVMemory | AttentionSinkSWAMemory, ProtoKVConfig, PaperAlgVariantPolicy, VariantSpec]:
    """Factory creating the exact memory instance for any variant."""
    eff_cfg, pol, spec = resolve_variant(base_protokv_cfg, variant_name)
    budget = eff_cfg.context_tokens
    if pol.memory_kind == "swa":
        swa_cfg = MemoryConfig(near_tokens=budget, prototypes=0)
        mem: PaperAlgProtoKVMemory | AttentionSinkSWAMemory = AttentionSinkSWAMemory(
            swa_cfg,
            num_layers,
            num_kv_heads,
            head_dim,
            feature_dim=0,
            device=device,
            dtype=dtype,
            sink_tokens=pol.swa_sink_tokens,
        )
        return mem, eff_cfg, pol, spec
    mem = PaperAlgProtoKVMemory(
        eff_cfg,
        num_layers,
        num_kv_heads,
        head_dim,
        feature_dim=0,
        device=device,
        dtype=dtype,
        policy=pol,
        collect_l2_audit=collect_l2_audit,
    )
    return mem, eff_cfg, pol, spec
