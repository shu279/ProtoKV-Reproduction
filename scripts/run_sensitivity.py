"""Measure hyperparameter sensitivity, pseudo-token count and anchor choice."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from attention_prototype.checkpoint_guardrails import (
    append_launch_provenance,
    compute_effective_max_new_tokens,
    compute_run_identity,
    inspect_record_duplicates,
    validate_checkpoint_for_resume,
    write_checkpoint_atomic,
)
from attention_prototype.delayed_query_eval import (
    _exact_mcnemar_p,
    map_checkpoints_to_units,
    prepare_episode_frames,
    score_prediction,
)
from attention_prototype.delayed_query_manifests import (
    build_rvs_ego_manifest,
    build_rvs_movie_manifest,
)
from attention_prototype.experiment import ExperimentConfig, make_memory, synchronize
from attention_prototype.ovo import sha256
from attention_prototype.paper_eval_alignment import (
    INFINIPOT_V_MAX_FRAMES,
    INFINIPOT_V_RAW_TOKEN_CAP,
    RVS_QWEN_MAX_NEW_TOKENS,
    build_rvs_judge_messages,
    format_rvs_prompt,
    parse_rvs_judge_output,
)
from attention_prototype.protokv import ProtoKVConfig
from attention_prototype.protokv_diagnostics import (
    FarStateSnapshot,
    InstrumentedProtoKVMemory,
    evaluate_question_diagnosed,
    memory_storage_breakdown,
)
from attention_prototype.runtime import classify_generation_anomaly, state_digest
from attention_prototype.video_backend import PreparedVideo, QwenVideoBackend

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
FROZEN_BASELINE_24K_CONFIG = REPO_ROOT / "config" / "repro-baseline-24k.json"
ALT_MASS_BIAS_MODES: tuple[str, ...] = ("split_log_mass", "zero")
VALID_ANCHOR_POLICIES: tuple[str, ...] = ("most_recent", "average", "first")

# Paper reference values (arXiv:2606.26762v1, Qwen2.5-VL-7B, |M|=24k).
PAPER_TABLE7_DEFAULT_T0: dict[str, float] = {
    "rvs_ego": 61.0,
    "rvs_movie": 53.3,
}
PAPER_TABLE7_DELTAS_PP: dict[str, dict[str, float]] = {
    "alpha_beta_0p5x": {"rvs_ego": -0.3, "rvs_movie": -0.4},
    "alpha_beta_2x": {"rvs_ego": -0.5, "rvs_movie": -0.6},
    "lambda_sp_0p5x": {"rvs_ego": -0.4, "rvs_movie": -0.5},
    "lambda_sp_2x": {"rvs_ego": -0.8, "rvs_movie": -0.4},
    "lambda_idle_0p5x": {"rvs_ego": -0.2, "rvs_movie": -0.3},
    "lambda_idle_2x": {"rvs_ego": -0.3, "rvs_movie": -0.8},
    "gamma_0p5x": {"rvs_ego": -0.7, "rvs_movie": -0.2},
    "gamma_2x": {"rvs_ego": -0.8, "rvs_movie": -0.5},
    "t_idle_0p5x": {"rvs_ego": -0.2, "rvs_movie": -0.4},
    "t_idle_2x": {"rvs_ego": -0.9, "rvs_movie": -0.4},
}
PAPER_TABLE6_REF: dict[str, dict[str, float]] = {
    "split_1_5": {"t0": 61.2, "max_delay": 48.5},
    "default": {"t0": 61.0, "max_delay": 48.2},
    "split_1_2": {"t0": 60.6, "max_delay": 48.0},
    "split_3_1": {"t0": 61.0, "max_delay": 43.2},
    "s_4": {"t0": 57.7, "max_delay": 46.0},
    "s_16": {"t0": 58.8, "max_delay": 46.7},
}
PAPER_TABLE9_REF: dict[str, dict[str, float]] = {
    "anchor_first": {"t0": 57.2},
    "anchor_average": {"t0": 59.6},
    "default": {"t0": 61.0},
}


@dataclass(frozen=True)
class BenchmarkSpec:
    key: str
    dataset: str
    audit_key: str
    fps: float
    budget_tokens: int
    delays_seconds: tuple[float, ...]
    max_delay_seconds: float
    title: str
    source_manifest_candidates: tuple[str, ...]


BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "rvs_ego": BenchmarkSpec(
        key="rvs_ego",
        dataset="rvs_ego",
        audit_key="rvs_ego_30m",
        fps=0.5,
        budget_tokens=24000,
        delays_seconds=(0.0, 1800.0),
        max_delay_seconds=1800.0,
        title="RVS-Ego (24k, 0.5 fps, Delta=0 & 30m)",
        source_manifest_candidates=(
            "rvs_ego_36_strict.json",
            "rvs_ego_30m_strict36.json",
            "rvs_ego_36q.json",
            "rvs_ego_30m.json",
        ),
    ),
    "rvs_movie": BenchmarkSpec(
        key="rvs_movie",
        dataset="rvs_movie",
        audit_key="rvs_movie_15m",
        fps=1.0,
        budget_tokens=24000,
        delays_seconds=(0.0, 900.0),
        max_delay_seconds=900.0,
        title="RVS-Movie (24k, 1.0 fps, Delta=0 & 15m)",
        source_manifest_candidates=(
            "rvs_movie_28_strict.json",
            "rvs_movie_15m_strict28.json",
            "rvs_movie_28q.json",
            "rvs_movie_15m.json",
        ),
    ),
}


@dataclass(frozen=True)
class HparamArmSpec:
    arm_id: str
    label: str
    kind: str  # "protokv" or "swa"
    table_groups: tuple[str, ...]
    benchmarks: tuple[str, ...]
    param_group: str
    param_label: str
    perturbation_factor: str
    memory_overrides: dict[str, Any]
    anchor_policy: str = "most_recent"
    description: str = ""


def _make_arm_specs() -> dict[str, HparamArmSpec]:
    specs = [
        HparamArmSpec(
            arm_id="swa_24k",
            label="SWA 24k (W=24,000)",
            kind="swa",
            table_groups=("reference", "table6_split", "table6_s", "table7", "table9"),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Reference",
            param_label="SWA (W=24000)",
            perturbation_factor="baseline",
            memory_overrides={},
            description="Sliding-window exact KV cache reference at |M|=24,000.",
        ),
        HparamArmSpec(
            arm_id="default",
            label="ProtoKV Default (Table 5, W=6000, K=2250, S=8)",
            kind="protokv",
            table_groups=("table6_split", "table6_s", "table7", "table9"),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Default",
            param_label="Table 5 Default (1:3, S=8, most_recent)",
            perturbation_factor="1x",
            memory_overrides={},
            anchor_policy="most_recent",
            description="Unmodified Paper ProtoKV Table 5 default at |M|=24,000.",
        ),
        # --- Paper Table 7: 5 coefficients x {0.5x, 2x} ---
        HparamArmSpec(
            arm_id="alpha_beta_0p5x",
            label="alpha=beta = 0.025 (0.5x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (EMA)",
            param_label="alpha, beta (0.05)",
            perturbation_factor="0.5x",
            memory_overrides={"key_rate": 0.025, "value_rate": 0.025},
        ),
        HparamArmSpec(
            arm_id="alpha_beta_2x",
            label="alpha=beta = 0.10 (2x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (EMA)",
            param_label="alpha, beta (0.05)",
            perturbation_factor="2x",
            memory_overrides={"key_rate": 0.10, "value_rate": 0.10},
        ),
        HparamArmSpec(
            arm_id="lambda_sp_0p5x",
            label="lambda_sp = 0.05 (0.5x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (Assignment)",
            param_label="lambda_sp (0.1)",
            perturbation_factor="0.5x",
            memory_overrides={"spatial_weight": 0.05},
        ),
        HparamArmSpec(
            arm_id="lambda_sp_2x",
            label="lambda_sp = 0.20 (2x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (Assignment)",
            param_label="lambda_sp (0.1)",
            perturbation_factor="2x",
            memory_overrides={"spatial_weight": 0.20},
        ),
        HparamArmSpec(
            arm_id="lambda_idle_0p5x",
            label="lambda_idle = 0.005 (0.5x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (Assignment)",
            param_label="lambda_idle (0.01)",
            perturbation_factor="0.5x",
            memory_overrides={"idle_weight": 0.005},
        ),
        HparamArmSpec(
            arm_id="lambda_idle_2x",
            label="lambda_idle = 0.02 (2x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (Assignment)",
            param_label="lambda_idle (0.01)",
            perturbation_factor="2x",
            memory_overrides={"idle_weight": 0.02},
        ),
        HparamArmSpec(
            arm_id="gamma_0p5x",
            label="gamma = 0.025 (0.5x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (Maintenance)",
            param_label="gamma (0.05)",
            perturbation_factor="0.5x",
            memory_overrides={"decay_rate": 0.025},
        ),
        HparamArmSpec(
            arm_id="gamma_2x",
            label="gamma = 0.10 (2x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (Maintenance)",
            param_label="gamma (0.05)",
            perturbation_factor="2x",
            memory_overrides={"decay_rate": 0.10},
        ),
        HparamArmSpec(
            arm_id="t_idle_0p5x",
            label="T_idle = 60 (0.5x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (Maintenance)",
            param_label="T_idle (120)",
            perturbation_factor="0.5x",
            memory_overrides={"idle_threshold": 60},
        ),
        HparamArmSpec(
            arm_id="t_idle_2x",
            label="T_idle = 240 (2x)",
            kind="protokv",
            table_groups=("table7",),
            benchmarks=("rvs_ego", "rvs_movie"),
            param_group="Table 7 (Maintenance)",
            param_label="T_idle (120)",
            perturbation_factor="2x",
            memory_overrides={"idle_threshold": 240},
        ),
        # --- Paper Table 6: W:(K*S) split and S ---
        HparamArmSpec(
            arm_id="split_1_5",
            label="W:(K*S) = 1:5 (W=4000, K=2500, S=8)",
            kind="protokv",
            table_groups=("table6_split",),
            benchmarks=("rvs_ego",),
            param_group="Table 6 (Near:Far)",
            param_label="W:(K*S) = 1:5",
            perturbation_factor="1:5",
            memory_overrides={"near_tokens": 4000, "prototypes": 2500, "pseudo_tokens": 8},
        ),
        HparamArmSpec(
            arm_id="split_1_2",
            label="W:(K*S) = 1:2 (W=8000, K=2000, S=8)",
            kind="protokv",
            table_groups=("table6_split",),
            benchmarks=("rvs_ego",),
            param_group="Table 6 (Near:Far)",
            param_label="W:(K*S) = 1:2",
            perturbation_factor="1:2",
            memory_overrides={"near_tokens": 8000, "prototypes": 2000, "pseudo_tokens": 8},
        ),
        HparamArmSpec(
            arm_id="split_3_1",
            label="W:(K*S) = 3:1 (W=18000, K=750, S=8)",
            kind="protokv",
            table_groups=("table6_split",),
            benchmarks=("rvs_ego",),
            param_group="Table 6 (Near:Far)",
            param_label="W:(K*S) = 3:1",
            perturbation_factor="3:1",
            memory_overrides={"near_tokens": 18000, "prototypes": 750, "pseudo_tokens": 8},
        ),
        HparamArmSpec(
            arm_id="s_4",
            label="S = 4 (W=6000, K=4500, K*S=18000)",
            kind="protokv",
            table_groups=("table6_s",),
            benchmarks=("rvs_ego",),
            param_group="Table 6 (Pseudo-tokens)",
            param_label="S = 4",
            perturbation_factor="S=4",
            memory_overrides={"near_tokens": 6000, "prototypes": 4500, "pseudo_tokens": 4},
        ),
        HparamArmSpec(
            arm_id="s_16",
            label="S = 16 (W=6000, K=1125, K*S=18000)",
            kind="protokv",
            table_groups=("table6_s",),
            benchmarks=("rvs_ego",),
            param_group="Table 6 (Pseudo-tokens)",
            param_label="S = 16",
            perturbation_factor="S=16",
            memory_overrides={"near_tokens": 6000, "prototypes": 1125, "pseudo_tokens": 16},
        ),
        # --- Paper Table 9: RoPE Position Anchor ---
        HparamArmSpec(
            arm_id="anchor_first",
            label="RoPE Anchor: First absorbed",
            kind="protokv",
            table_groups=("table9",),
            benchmarks=("rvs_ego",),
            param_group="Table 9 (RoPE Anchor)",
            param_label="First absorbed",
            perturbation_factor="first",
            memory_overrides={},
            anchor_policy="first",
        ),
        HparamArmSpec(
            arm_id="anchor_average",
            label="RoPE Anchor: Average absorbed",
            kind="protokv",
            table_groups=("table9",),
            benchmarks=("rvs_ego",),
            param_group="Table 9 (RoPE Anchor)",
            param_label="Average absorbed",
            perturbation_factor="average",
            memory_overrides={},
            anchor_policy="average",
        ),
    ]
    return {s.arm_id: s for s in specs}


ARM_SPECS: dict[str, HparamArmSpec] = _make_arm_specs()


def build_default_job_list() -> list[tuple[str, str]]:
    """Return canonical ordered list of all 31 unique (benchmark, arm_id) jobs."""
    jobs: list[tuple[str, str]] = []
    for arm_id, spec in ARM_SPECS.items():
        for bench in spec.benchmarks:
            jobs.append((bench, arm_id))
    return jobs


def parse_job_spec(spec_str: str) -> tuple[str, str]:
    if ":" not in spec_str:
        raise ValueError(f"Job spec must be '<benchmark>:<arm_id>', got {spec_str!r}")
    bench, arm_id = spec_str.split(":", 1)
    if bench not in BENCHMARK_SPECS:
        raise ValueError(f"Unknown benchmark {bench!r}; valid: {sorted(BENCHMARK_SPECS)}")
    if arm_id not in ARM_SPECS:
        raise ValueError(f"Unknown arm {arm_id!r}; valid: {sorted(ARM_SPECS)}")
    if bench not in ARM_SPECS[arm_id].benchmarks:
        raise ValueError(f"Arm {arm_id!r} does not apply to benchmark {bench!r}")
    return bench, arm_id


def build_arm_config(
    benchmark: str,
    arm_id: str,
    *,
    base_config_path: Path = FROZEN_BASELINE_24K_CONFIG,
    device: str | None = None,
    max_new_tokens_override: int | None = None,
) -> tuple[ExperimentConfig, ProtoKVConfig, HparamArmSpec]:
    """Build and strictly validate (ExperimentConfig, ProtoKVConfig, HparamArmSpec)."""
    if benchmark not in BENCHMARK_SPECS:
        raise ValueError(f"Unknown benchmark {benchmark!r}")
    if arm_id not in ARM_SPECS:
        raise ValueError(f"Unknown arm_id {arm_id!r}")
    arm = ARM_SPECS[arm_id]
    if benchmark not in arm.benchmarks:
        raise ValueError(f"Arm {arm_id!r} is not configured for benchmark {benchmark!r}")

    raw = json.loads(Path(base_config_path).read_text(encoding="utf-8"))
    model_cfg = ExperimentConfig(**raw["model"])
    if device:
        model_cfg = replace(model_cfg, device=device)
    if max_new_tokens_override is not None:
        model_cfg = replace(model_cfg, max_new_tokens=int(max_new_tokens_override))

    base_mem = ProtoKVConfig(**raw["memory"])
    assert base_mem.context_tokens == 24000
    assert base_mem.ingest_mode == "protokv"
    assert base_mem.maintenance_unit == "step"
    assert base_mem.reseed_on_merge is False
    assert base_mem.anchor_mode == "latest_absorbed"
    assert base_mem.mass_bias_mode == "log_mass"

    if arm.kind == "swa":
        mem_cfg = base_mem
        model_cfg = replace(model_cfg, near_tokens=24000)
    else:
        mem_cfg = replace(base_mem, **arm.memory_overrides)
        assert mem_cfg.context_tokens == 24000, f"{arm_id} budget {mem_cfg.context_tokens} != 24000"
        assert mem_cfg.ingest_mode == "protokv"
        assert mem_cfg.maintenance_unit == "step"
        assert mem_cfg.reseed_on_merge is False
        assert mem_cfg.anchor_mode == "latest_absorbed"
        assert mem_cfg.mass_bias_mode == "log_mass"
        model_cfg = replace(model_cfg, near_tokens=mem_cfg.context_tokens, prototypes=mem_cfg.prototypes)

    return model_cfg, mem_cfg, arm


# ---------------------------------------------------------------------------
# Thin RoPE-anchor subclass for Paper Table 9 (protokv.py remains 100% untouched)

class AnchorModeProtoKVMemory(InstrumentedProtoKVMemory):
    """InstrumentedProtoKVMemory supporting Table 9 ``first`` / ``average`` / ``most_recent`` RoPE anchors.

    All auxiliary tensors live inside ``self._anchor_aux`` (a plain Python dict),
    keeping ``storage_bytes()``, ``persistent_tensors()``, and CUDA Graph acceleration
    strictly identical to unmodified ``ProtoKVMemory``.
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
        anchor_policy: str = "most_recent",
    ) -> None:
        if anchor_policy not in VALID_ANCHOR_POLICIES:
            raise ValueError(f"anchor_policy must be one of {VALID_ANCHOR_POLICIES}, got {anchor_policy!r}")
        super().__init__(config, num_layers, num_kv_heads, head_dim, feature_dim, device=device, dtype=dtype)
        b, k = self.banks, config.prototypes
        self._anchor_aux: dict[str, Any] = {
            "policy": anchor_policy,
            "birth_positions": torch.zeros((b, k, 3), device=self.device, dtype=self.source_positions.dtype),
            "birth_order": torch.full((b, k), -1, device=self.device, dtype=self.source_order.dtype),
            "pos_sum": torch.zeros((b, k, 3), device=self.device, dtype=torch.float64),
            "pos_count": torch.zeros((b, k), device=self.device, dtype=torch.long),
            "step_vis_pos": None,
        }

    @property
    def anchor_policy(self) -> str:
        return str(self._anchor_aux["policy"])

    def _initialize(self, banks, slots, keys, values, spatial, positions, source_order):
        super()._initialize(banks, slots, keys, values, spatial, positions, source_order)
        pos_t = positions.to(device=self.device, dtype=self.source_positions.dtype)
        ord_t = source_order.to(device=self.device, dtype=self.source_order.dtype) if torch.is_tensor(source_order) else int(source_order)
        self._anchor_aux["birth_positions"][banks, slots] = pos_t
        self._anchor_aux["birth_order"][banks, slots] = ord_t
        self._anchor_aux["pos_sum"][banks, slots] = pos_t.to(torch.float64)
        self._anchor_aux["pos_count"][banks, slots] = 1

    def _merge(self, banks, first, second):
        super()._merge(banks, first, second)
        pol = self.anchor_policy
        if pol == "first":
            bo1 = self._anchor_aux["birth_order"][banks, first]
            bo2 = self._anchor_aux["birth_order"][banks, second]
            earlier = (bo2 >= 0) & ((bo1 < 0) | (bo2 < bo1))
            self._anchor_aux["birth_positions"][banks, first] = torch.where(
                earlier[:, None],
                self._anchor_aux["birth_positions"][banks, second],
                self._anchor_aux["birth_positions"][banks, first],
            )
            self._anchor_aux["birth_order"][banks, first] = torch.where(earlier, bo2, bo1)
            self._anchor_aux["birth_positions"][banks, second] = 0
            self._anchor_aux["birth_order"][banks, second] = -1
            self.source_positions[banks, first] = self._anchor_aux["birth_positions"][banks, first]
            self.source_order[banks, first] = self._anchor_aux["birth_order"][banks, first]
        elif pol == "average":
            self._anchor_aux["pos_sum"][banks, first] += self._anchor_aux["pos_sum"][banks, second]
            self._anchor_aux["pos_count"][banks, first] += self._anchor_aux["pos_count"][banks, second]
            self._anchor_aux["pos_sum"][banks, second] = 0.0
            self._anchor_aux["pos_count"][banks, second] = 0
            cnt = self._anchor_aux["pos_count"][banks, first].clamp_min(1).unsqueeze(-1).to(torch.float64)
            avg_pos = torch.round(self._anchor_aux["pos_sum"][banks, first] / cnt).to(self.source_positions.dtype)
            self.source_positions[banks, first] = avg_pos

    def _record_residual(self, banks, slots, residual_keys, residual_values):
        super()._record_residual(banks, slots, residual_keys, residual_values)
        if self.anchor_policy != "average":
            return
        # Under config.anchor_mode == "latest_absorbed", source_positions[banks, slots] was just
        # set to the incoming token's RoPE position immediately before _record_residual().
        incoming_pos = self.source_positions[banks, slots].to(torch.float64)
        self._anchor_aux["pos_sum"][banks, slots] += incoming_pos
        self._anchor_aux["pos_count"][banks, slots] += 1
        cnt = self._anchor_aux["pos_count"][banks, slots].clamp_min(1).unsqueeze(-1).to(torch.float64)
        self.source_positions[banks, slots] = torch.round(
            self._anchor_aux["pos_sum"][banks, slots] / cnt
        ).to(self.source_positions.dtype)

    _batched_record_residual_owner = _record_residual

    def _record_residual_batch(self, slots_bt, residual_keys_btd, residual_values_btd, valid_bt=None):
        super()._record_residual_batch(slots_bt, residual_keys_btd, residual_values_btd, valid_bt)
        if self.anchor_policy != "average":
            return
        if valid_bt is not None:
            # Should not happen for normal compress(), but guard safely if ever invoked.
            return
        n_steps = int(slots_bt.shape[1])
        if n_steps == 0:
            return
        if n_steps == 1:
            slots_1 = slots_bt[:, 0]
            incoming_pos = self.source_positions[self._bank_indices, slots_1].to(torch.float64)
            self._anchor_aux["pos_sum"][self._bank_indices, slots_1] += incoming_pos
            self._anchor_aux["pos_count"][self._bank_indices, slots_1] += 1
            return
        vis_pos = self._anchor_aux.get("step_vis_pos")
        if vis_pos is None or int(vis_pos.shape[0]) != n_steps:
            raise RuntimeError(
                f"Average anchor batch mismatch: slots_bt has {n_steps} steps, "
                f"step_vis_pos has {None if vis_pos is None else int(vis_pos.shape[0])}"
            )
        pos_btd = vis_pos[None, :, :].expand(self.banks, n_steps, 3)
        self._anchor_aux["pos_sum"].scatter_add_(1, slots_bt[:, :, None].expand(self.banks, n_steps, 3), pos_btd)
        self._anchor_aux["pos_count"].scatter_add_(
            1, slots_bt, torch.ones((self.banks, n_steps), device=self.device, dtype=torch.long),
        )

    @torch.no_grad()
    def compress(self):
        pol = self.anchor_policy
        if pol == "most_recent":
            return super().compress()
        evictions = max(0, self.num_near - self.config.near_tokens)
        if pol == "average" and evictions > 0:
            evicted_vis = self.near_visual[:evictions]
            self._anchor_aux["step_vis_pos"] = self.near_positions[:evictions][evicted_vis].to(torch.float64)
        else:
            self._anchor_aux["step_vis_pos"] = None
        try:
            res = super().compress()
        finally:
            self._anchor_aux["step_vis_pos"] = None

        active = self.mass > 0
        if pol == "first":
            self.source_positions = torch.where(
                active[:, :, None], self._anchor_aux["birth_positions"], self.source_positions,
            )
            self.source_order = torch.where(
                active, self._anchor_aux["birth_order"], self.source_order,
            )
        elif pol == "average":
            cnt = self._anchor_aux["pos_count"].clamp_min(1).unsqueeze(-1).to(torch.float64)
            avg_pos = torch.round(self._anchor_aux["pos_sum"] / cnt).to(self.source_positions.dtype)
            self.source_positions = torch.where(active[:, :, None], avg_pos, self.source_positions)
        return res


def make_arm_memory(
    backend: QwenVideoBackend,
    cursor: Any,
    model_cfg: ExperimentConfig,
    mem_cfg: ProtoKVConfig,
    arm: HparamArmSpec,
) -> Any:
    if arm.kind == "swa":
        near_cfg = replace(model_cfg, near_tokens=mem_cfg.context_tokens)
        return make_memory(backend, cursor, near_cfg, "near")
    if arm.anchor_policy == "most_recent":
        return InstrumentedProtoKVMemory(
            mem_cfg, backend.num_layers, backend.num_kv_heads,
            backend.head_dim, device=backend.device, dtype=backend.dtype,
        )
    return AnchorModeProtoKVMemory(
        mem_cfg, backend.num_layers, backend.num_kv_heads,
        backend.head_dim, device=backend.device, dtype=backend.dtype,
        anchor_policy=arm.anchor_policy,
    )


# ---------------------------------------------------------------------------
# Manifest loading & Step-1 alignment hooks

def _apply_prompt_style(manifest: dict[str, Any], prompt_style: str) -> dict[str, Any]:
    """Apply the official Flash-VStream RVS prompt (no forced Y/N, max_new_tokens=128)."""
    if prompt_style == "legacy":
        return manifest
    out = dict(manifest)
    new_eps = []
    for ep in manifest["episodes"]:
        ep_c = dict(ep)
        new_qs = []
        for q in ep["questions"]:
            q_c = dict(q)
            q_c["prompt"] = format_rvs_prompt(str(q["question"]).strip(), style="flash_vstream_qwen")
            q_c["max_new_tokens"] = max(int(q_c.get("max_new_tokens", 16)), RVS_QWEN_MAX_NEW_TOKENS)
            new_qs.append(q_c)
        ep_c["questions"] = new_qs
        new_eps.append(ep_c)
    out["episodes"] = new_eps
    out["prompt_style"] = prompt_style
    return out


def _override_manifest_delays(manifest: dict[str, Any], delays_seconds: Sequence[float]) -> dict[str, Any]:
    delays = [float(d) for d in delays_seconds]
    out = dict(manifest)
    out["delays_seconds"] = delays
    new_eps = []
    for ep in manifest["episodes"]:
        ep_c = dict(ep)
        new_qs = []
        for q in ep["questions"]:
            q_c = dict(q)
            q_c["delays_seconds"] = delays
            new_qs.append(q_c)
        ep_c["questions"] = new_qs
        new_eps.append(ep_c)
    out["episodes"] = new_eps
    return out


def load_or_build_manifest(
    benchmark: str,
    *,
    manifest_path: Path | None = None,
    source_manifests_dir: Path | None = None,
    audit_decisions_path: Path | None = None,
    data_root: Path | None = None,
    protocol: str = "strict_binary",
    eval_delays: str = "endpoints",
    prompt_style: str = "official",
) -> dict[str, Any]:
    spec = BENCHMARK_SPECS[benchmark]
    manifest: dict[str, Any] | None = None

    if manifest_path is not None and Path(manifest_path).exists():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    elif source_manifests_dir is not None and protocol == "strict_binary":
        for cand in spec.source_manifest_candidates:
            p = Path(source_manifests_dir) / cand
            if p.exists():
                manifest = json.loads(p.read_text(encoding="utf-8"))
                break

    if manifest is None:
        if data_root is None:
            raise FileNotFoundError(
                f"No manifest found for {benchmark}; pass --manifest-* or --data-root"
            )
        dr = Path(data_root)
        include_oe = protocol == "official_3type"
        if benchmark == "rvs_movie":
            qa_path = dr / "rvs_movie" / "test_qa_movienet.json"
            frames_dir = dr / "rvs_movie" / "movienet_frames"
            manifest = build_rvs_movie_manifest(
                qa_path, frames_dir,
                delays_seconds=spec.delays_seconds,
                include_open_ended=include_oe,
            )
        else:
            qa_path = dr / "rvs_ego" / "test_qa_ego4d.json"
            ego_json = dr / "rvs_ego" / "rvs_ego.json"
            if not ego_json.exists():
                ego_json = dr / "rvs" / "ego" / "rvs_ego.json"
            frames_dir = dr / "rvs_ego" / "ego4d_frames"
            manifest = build_rvs_ego_manifest(
                qa_path, ego_json, frames_dir,
                delays_seconds=spec.delays_seconds,
                include_open_ended=include_oe,
            )

    if protocol == "strict_binary" and audit_decisions_path is not None and Path(audit_decisions_path).exists():
        audit = json.loads(Path(audit_decisions_path).read_text(encoding="utf-8"))
        strict_ids = {
            str(d["sample_id"])
            for d in audit[spec.audit_key]["decisions"]
            if d.get("audit_tier") == "strict_keep"
        }
        cur_ids = {str(q["sample_id"]) for ep in manifest["episodes"] for q in ep["questions"]}
        if cur_ids != strict_ids:
            new_eps = []
            for ep in manifest["episodes"]:
                kept = [dict(q) for q in ep["questions"] if str(q["sample_id"]) in strict_ids]
                if kept:
                    ep_c = dict(ep)
                    ep_c["questions"] = kept
                    new_eps.append(ep_c)
            manifest = {**manifest, "episodes": new_eps}
            manifest["total_questions"] = sum(len(ep["questions"]) for ep in new_eps)
            manifest["total_videos"] = len(new_eps)

    if eval_delays == "endpoints":
        manifest = _override_manifest_delays(manifest, (0.0, spec.max_delay_seconds))
    manifest = _apply_prompt_style(manifest, prompt_style)
    return manifest


# ---------------------------------------------------------------------------
# GPU Execution Engine (shared PreparedVideo + atomic per-video checkpoints)

def atomic_json(path: Path, value: Any) -> None:
    """Atomically write UTF-8 JSON regardless of process locale (prevents ASCII codec crashes)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as stream:
        tmp_path = Path(stream.name)
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    tmp_path.replace(path)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def compute_arm_identity(
    *,
    manifest_sha: str,
    benchmark: str,
    arm: HparamArmSpec,
    model_cfg: ExperimentConfig,
    mem_cfg: ProtoKVConfig,
    fps: float,
    raw_token_cap_mode: str,
    alt_mass_bias_modes: Sequence[str],
    max_new_tokens_override: int | None = None,
    episodes: Sequence[Mapping[str, Any]] | None = None,
    prompt_style: str | None = None,
) -> tuple[dict[str, Any], str]:
    tok_meta = (
        compute_effective_max_new_tokens(
            episodes,
            base_default=model_cfg.max_new_tokens,
            override=max_new_tokens_override,
        )
        if episodes is not None
        else {
            "base_default_max_new_tokens": int(model_cfg.max_new_tokens),
            "effective_max_new_tokens_values": [
                int(max_new_tokens_override) if max_new_tokens_override is not None else int(model_cfg.max_new_tokens)
            ],
        }
    )
    bspec = BENCHMARK_SPECS.get(benchmark)
    return compute_run_identity(
        runner="run_sensitivity",
        stage=benchmark,
        arm=arm.arm_id,
        mode=arm.arm_id,
        manifest_sha256=manifest_sha,
        episodes=episodes,
        delays=bspec.delays_seconds if (episodes is None and bspec is not None) else None,
        model_config=model_cfg,
        memory_config=mem_cfg,
        seed=model_cfg.seed,
        fps=float(fps),
        preprocessing_mode=raw_token_cap_mode,
        raw_token_cap=INFINIPOT_V_RAW_TOKEN_CAP if raw_token_cap_mode == "paper_49920" else None,
        resolution={"min_pixels": model_cfg.min_pixels, "max_pixels": model_cfg.max_pixels},
        budget_tokens=mem_cfg.context_tokens,
        prompt_style=prompt_style or "unknown",
        base_max_new_tokens=tok_meta["base_default_max_new_tokens"],
        effective_max_new_tokens=tok_meta["effective_max_new_tokens_values"],
        alt_mass_bias_modes=list(alt_mass_bias_modes) if arm.kind == "protokv" else [],
        extra_code_paths=[Path(__file__)],
        extra={
            "anchor_policy": arm.anchor_policy,
            "max_new_tokens_override": max_new_tokens_override,
        },
    )


@torch.inference_mode()
def run_prepared_video_arm(
    backend: QwenVideoBackend,
    episode: dict[str, Any],
    prepared: PreparedVideo,
    extraction_meta: dict[str, Any],
    schedule: dict[int, list[tuple[dict[str, Any], float, float]]],
    unit_end_times: Sequence[float],
    model_cfg: ExperimentConfig,
    mem_cfg: ProtoKVConfig,
    arm: HparamArmSpec,
    *,
    fps: float,
    alt_mass_bias_modes: Sequence[str] = ALT_MASS_BIAS_MODES,
    capture_attention: bool = True,
    max_new_tokens_override: int | None = None,
) -> dict[str, Any]:
    budget = 24000
    max_needed_unit = max(schedule.keys())

    gc.collect()
    if backend.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(backend.device)

    torch.manual_seed(model_cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(model_cfg.seed)

    cursor = backend.start_video(prepared)
    memory = make_arm_memory(backend, cursor, model_cfg, mem_cfg, arm)

    encode_sec = 0.0
    update_sec = 0.0
    t0_snapshots: dict[str, FarStateSnapshot] = {}
    t0_max_pos_t: dict[str, int] = {}
    records: list[dict[str, Any]] = []

    synchronize(backend.device)
    t_start = time.perf_counter()
    for unit_idx in range(max_needed_unit + 1):
        synchronize(backend.device)
        t0 = time.perf_counter()
        backend.ingest_unit(prepared, unit_idx, memory, cursor)
        synchronize(backend.device)
        t1 = time.perf_counter()
        memory.compress()
        synchronize(backend.device)
        t2 = time.perf_counter()
        encode_sec += t1 - t0
        update_sec += t2 - t1

        if (unit_idx + 1) % 150 == 0 or unit_idx == max_needed_unit:
            print(
                f"STREAM {episode['dataset']} {episode['video_id']} {arm.arm_id} "
                f"unit={unit_idx + 1}/{max_needed_unit + 1} (t={unit_end_times[unit_idx]:.1f}s) "
                f"elapsed={time.perf_counter() - t_start:.1f}s (enc={encode_sec:.1f}s upd={update_sec:.1f}s)",
                flush=True,
            )

        if unit_idx not in schedule:
            continue

        before_digest = state_digest(memory)
        before_stats = memory.stats()
        raw_keys, _, _ = memory.materialize_raw()
        query_visual_tokens = int(raw_keys.shape[2])
        del raw_keys
        if query_visual_tokens > budget:
            raise RuntimeError(f"Budget violated: {query_visual_tokens} > {budget} for {arm.arm_id}")

        prebuilt_cache = backend.build_cache(memory, cursor)
        storage_info = memory_storage_breakdown(memory, cursor)
        is_proto = isinstance(memory, InstrumentedProtoKVMemory)
        cur_max_pos_t = (
            memory.max_observed_pos_t()
            if is_proto
            else (int(memory.near_positions[:, 0].max().item()) if memory.num_near > 0 else -1)
        )
        mem_diag = (
            memory.diagnostic_summary(cursor)
            if is_proto
            else {
                "near_tokens": int(memory.num_near),
                "ingested_tokens": int(memory.ingested_tokens),
                "dropped_tokens": int(memory.dropped_tokens),
                "storage_breakdown": storage_info,
            }
        )
        cuda_peak = int(torch.cuda.max_memory_allocated(backend.device)) if backend.device.type == "cuda" else None

        for q, delay_sec, tq in schedule[unit_idx]:
            if float(unit_end_times[unit_idx]) > float(tq) + 1e-6:
                raise RuntimeError(f"Causal violation on {q['sample_id']}: {unit_end_times[unit_idx]} > {tq}")
            sid = str(q["sample_id"])
            is_t0 = math.isclose(delay_sec, 0.0, abs_tol=1e-9)
            if is_t0:
                t0_max_pos_t[sid] = cur_max_pos_t
                if is_proto:
                    t0_snapshots[sid] = memory.snapshot_far_state()

            snap = t0_snapshots.get(sid)
            ref_pos_t = t0_max_pos_t.get(sid, cur_max_pos_t)
            drift = memory.compare_to_snapshot(snap) if (is_proto and snap is not None and not is_t0) else None
            near_pre_t0_frac = (
                float((memory.near_positions[:, 0] <= ref_pos_t).float().mean().item())
                if memory.num_near > 0 else 0.0
            )
            choices = q.get("choices")
            q_max_new = (
                int(max_new_tokens_override)
                if max_new_tokens_override is not None
                else int(q.get("max_new_tokens", model_cfg.max_new_tokens))
            )

            eval_res = evaluate_question_diagnosed(
                backend, memory, cursor, q["prompt"],
                answer=q["answer"],
                choices=choices,
                max_new_tokens=q_max_new,
                repetition_penalty=model_cfg.repetition_penalty,
                mass_bias_mode_override=None,
                capture_attention=capture_attention,
                snapshot_t0=snap,
                max_pos_t_at_t0=ref_pos_t,
                prebuilt_cache=prebuilt_cache,
            )
            scored = score_prediction(
                eval_res["prediction"], q["answer"], q["scoring"],
                choices=choices, choice_prediction=eval_res["choice_prediction"],
            )

            alt_results: dict[str, Any] = {}
            if arm.kind == "protokv" and alt_mass_bias_modes:
                for alt_bias in alt_mass_bias_modes:
                    if alt_bias == mem_cfg.mass_bias_mode:
                        continue
                    alt_ev = evaluate_question_diagnosed(
                        backend, memory, cursor, q["prompt"],
                        answer=q["answer"],
                        choices=choices,
                        max_new_tokens=q_max_new,
                        repetition_penalty=model_cfg.repetition_penalty,
                        mass_bias_mode_override=alt_bias,
                        capture_attention=capture_attention,
                        snapshot_t0=snap,
                        max_pos_t_at_t0=ref_pos_t,
                        prebuilt_cache=prebuilt_cache,
                    )
                    alt_sc = score_prediction(
                        alt_ev["prediction"], q["answer"], q["scoring"],
                        choices=choices, choice_prediction=alt_ev["choice_prediction"],
                    )
                    alt_results[alt_bias] = {**alt_ev, **alt_sc}

            records.append({
                "dataset": episode["dataset"],
                "video_id": episode["video_id"],
                "sample_id": sid,
                "task": q["task"],
                "question_type_group": q.get("question_type_group"),
                "scoring": q["scoring"],
                "arm_id": arm.arm_id,
                "mode": arm.arm_id,
                "budget_tokens": budget,
                "delay_seconds": float(delay_sec),
                "delay_minutes": float(delay_sec / 60.0),
                "t0_seconds": float(q["t0_seconds"]),
                "query_time_seconds": float(tq),
                "checkpoint_unit": int(unit_idx),
                "checkpoint_end_seconds": float(unit_end_times[unit_idx]),
                "raw_visual_tokens_at_checkpoint": int((unit_idx + 1) * prepared.tokens_per_unit),
                "query_visual_context_tokens": query_visual_tokens,
                "fixed_prefix_tokens": int(cursor.prefix_keys.shape[2]),
                "persistent_memory_bytes": int(storage_info["persistent_total_bytes"]),
                "cuda_peak_allocated_bytes": cuda_peak,
                "near_pre_t0_token_frac": near_pre_t0_frac,
                "question": q["question"],
                "prompt": q["prompt"],
                "answer": q["answer"],
                "choices": choices,
                "is_synthetic_tail": bool(extraction_meta.get("is_synthetic_tail", False)),
                "ingestion_seconds_to_checkpoint": encode_sec + update_sec,
                "memory_update_seconds_to_checkpoint": update_sec,
                "memory_diagnostics": mem_diag,
                "drift_from_t0": drift,
                **eval_res,
                **scored,
                "alt_mass_bias_results": alt_results,
            })

        del prebuilt_cache
        if state_digest(memory) != before_digest or memory.stats() != before_stats:
            raise RuntimeError(f"Read-only QA checkpoint mutated persistent memory state for {arm.arm_id}!")

    return {
        "dataset": episode["dataset"],
        "video_id": episode["video_id"],
        "arm_id": arm.arm_id,
        "anchor_policy": arm.anchor_policy,
        "fps": float(fps),
        "budget_tokens": budget,
        "streamed_units": int(max_needed_unit + 1),
        "tokens_per_unit": int(prepared.tokens_per_unit),
        "total_encode_seconds": encode_sec,
        "total_memory_update_seconds": update_sec,
        "total_ingestion_seconds": encode_sec + update_sec,
        "max_persistent_memory_bytes": max((r["persistent_memory_bytes"] for r in records), default=0),
        "max_cuda_peak_allocated_bytes": max((r["cuda_peak_allocated_bytes"] or 0 for r in records), default=0),
        "extraction": extraction_meta,
        "prepared_metadata": {
            k: v for k, v in prepared.metadata.items()
            if k not in ("selected_frame_indices", "sampled_timestamps_seconds")
        },
        "model_config": asdict(model_cfg),
        "memory_config": asdict(mem_cfg),
        "records": records,
    }


def run_benchmark_jobs(
    *,
    jobs: Sequence[tuple[str, str]],
    manifests: Mapping[str, dict[str, Any]],
    output_dir: Path,
    raw_token_cap_mode: str = "constant_fps",
    alt_mass_bias_modes: Sequence[str] = ALT_MASS_BIAS_MODES,
    capture_attention: bool = True,
    video_ids: Sequence[str] | None = None,
    device: str | None = None,
    backend: QwenVideoBackend | None = None,
    verify_baseline_parity: bool = False,
    max_new_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Execute scheduled (benchmark, arm_id) jobs sharing PreparedVideo across arms per video."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    jobs_by_bench: dict[str, list[str]] = defaultdict(list)
    for bench, arm_id in jobs:
        if arm_id not in jobs_by_bench[bench]:
            jobs_by_bench[bench].append(arm_id)

    owned_backend = backend is None
    if backend is None:
        first_bench, first_arm = jobs[0]
        m_cfg0, _, _ = build_arm_config(first_bench, first_arm, device=device)
        backend = QwenVideoBackend.from_pretrained(
            m_cfg0.model_id,
            device=m_cfg0.device,
            dtype=m_cfg0.dtype,
            min_pixels=m_cfg0.min_pixels,
            max_pixels=m_cfg0.max_pixels,
            cache_dir=m_cfg0.cache_dir,
            revision=m_cfg0.revision,
        )

    try:
        summary_counts: dict[str, Any] = {}
        for bench, arm_ids in jobs_by_bench.items():
            manifest = manifests[bench]
            bspec = BENCHMARK_SPECS[bench]
            manifest_sha = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode("utf-8")).hexdigest()

            episodes = list(manifest["episodes"])
            if video_ids:
                wanted = set(video_ids)
                episodes = [ep for ep in episodes if ep["video_id"] in wanted]

            resolved: dict[str, tuple[ExperimentConfig, ProtoKVConfig, HparamArmSpec, str]] = {}
            for arm_id in arm_ids:
                m_cfg, mem_cfg, arm = build_arm_config(bench, arm_id, device=device)
                ident, digest = compute_arm_identity(
                    manifest_sha=manifest_sha,
                    benchmark=bench,
                    arm=arm,
                    model_cfg=m_cfg,
                    mem_cfg=mem_cfg,
                    fps=bspec.fps,
                    raw_token_cap_mode=raw_token_cap_mode,
                    alt_mass_bias_modes=alt_mass_bias_modes,
                    max_new_tokens_override=max_new_tokens_override,
                    episodes=episodes,
                    prompt_style=str(manifest.get("prompt_style", "unknown")),
                )
                resolved[arm_id] = (m_cfg, mem_cfg, arm, digest)
                atomic_json(output_dir / "configs" / f"{bench}__{arm_id}.json", ident)

            append_launch_provenance(
                output_dir / "launch_provenance.json",
                {
                    "benchmark": bench,
                    "arm_ids": list(arm_ids),
                    "active_video_ids": [str(ep["video_id"]) for ep in episodes],
                    "raw_token_cap_mode": raw_token_cap_mode,
                    "alt_mass_bias_modes": list(alt_mass_bias_modes),
                    "max_new_tokens_override": max_new_tokens_override,
                    "identity_sha256_by_arm": {a: resolved[a][3] for a in arm_ids},
                },
            )

            for ep in episodes:
                vid = str(ep["video_id"])
                safe_vid = _safe_name(vid)
                pending_arms = []
                for arm_id in arm_ids:
                    ckpt = output_dir / "checkpoints" / bench / arm_id / f"{safe_vid}.json"
                    existing = validate_checkpoint_for_resume(
                        ckpt,
                        resolved[arm_id][3],
                        expected_video_id=vid,
                        expected_mode=arm_id,
                    )
                    if existing is not None:
                        print(f"[RESUME] skip {bench} {vid} {arm_id}", flush=True)
                        continue
                    pending_arms.append(arm_id)

                if not pending_arms:
                    continue

                max_stream_sec = max(
                    float(q["t0_seconds"]) + max(float(d) for d in q["delays_seconds"])
                    for q in ep["questions"]
                )
                with tempfile.TemporaryDirectory(prefix=f"runner-{safe_vid}-") as tmp:
                    paths, timestamps, extraction_meta = prepare_episode_frames(
                        ep, Path(tmp), max_stream_seconds=max_stream_sec, fps=bspec.fps,
                    )
                    m0 = resolved[pending_arms[0]][0]
                    if raw_token_cap_mode == "paper_49920":
                        if len(paths) > INFINIPOT_V_MAX_FRAMES:
                            sel = np.linspace(0, len(paths) - 1, INFINIPOT_V_MAX_FRAMES).round().astype(int).tolist()
                            paths = [paths[i] for i in sel]
                            timestamps = [timestamps[i] for i in sel]
                        cap = INFINIPOT_V_RAW_TOKEN_CAP
                    else:
                        cap = max(500_000, len(paths) * 512)
                    prepared = backend.prepare_video(
                        paths, timestamps,
                        min_pixels=m0.min_pixels,
                        max_pixels=m0.max_pixels,
                        raw_token_cap=cap,
                        sample_fps=bspec.fps,
                    )
                    if raw_token_cap_mode == "constant_fps" and prepared.metadata["used_frames"] != len(paths):
                        raise RuntimeError("constant_fps streaming unexpectedly downsampled frames")

                    temporal_patch = int(backend.model.config.vision_config.temporal_patch_size)
                    schedule, unit_end_times = map_checkpoints_to_units(
                        prepared, ep["questions"], temporal_patch_size=temporal_patch, only_zero_delay=False,
                    )

                    for arm_id in pending_arms:
                        m_cfg, mem_cfg, arm, digest = resolved[arm_id]
                        res = run_prepared_video_arm(
                            backend, ep, prepared, extraction_meta, schedule, unit_end_times,
                            m_cfg, mem_cfg, arm,
                            fps=bspec.fps,
                            alt_mass_bias_modes=alt_mass_bias_modes,
                            capture_attention=capture_attention,
                            max_new_tokens_override=max_new_tokens_override,
                        )
                        res["benchmark"] = bench
                        ckpt = output_dir / "checkpoints" / bench / arm_id / f"{safe_vid}.json"
                        write_checkpoint_atomic(ckpt, res, identity_sha256=digest)
                        print(f"[SAVED] {ckpt}", flush=True)

                    if verify_baseline_parity and "default" in resolved:
                        m_cfg, mem_cfg, arm, _ = resolved["default"]
                        res_a = run_prepared_video_arm(
                            backend, ep, prepared, extraction_meta, schedule, unit_end_times,
                            m_cfg, mem_cfg, arm, fps=bspec.fps, alt_mass_bias_modes=(), capture_attention=False,
                        )
                        # Check AnchorModeProtoKVMemory(anchor_policy="most_recent") matches unmodified default.
                        arm_mr = replace(arm, anchor_policy="most_recent")
                        res_b = run_prepared_video_arm(
                            backend, ep, prepared, extraction_meta, schedule, unit_end_times,
                            m_cfg, mem_cfg, arm_mr, fps=bspec.fps, alt_mass_bias_modes=(), capture_attention=False,
                        )
                        max_nll_diff = max(
                            abs(float(a["nll"]) - float(b["nll"]))
                            for a, b in zip(res_a["records"], res_b["records"])
                        )
                        atomic_json(
                            output_dir / "parity_check.json",
                            {"benchmark": bench, "video_id": vid, "max_nll_diff": max_nll_diff},
                        )

            summary_counts[bench] = {"arms": arm_ids, "videos": len(episodes)}
        return summary_counts
    finally:
        if owned_backend:
            del backend
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Statistical Aggregation (10k video-cluster bootstrap CIs + paired tests)

def _delay_key(d: float) -> str:
    return f"{int(round(d))}s"


def _flatten_records_with_alt(records: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Split each checkpoint record into (log_mass, split_log_mass, zero) streams."""
    raw_dup_info = inspect_record_duplicates(records, mode_field="arm_id")
    if raw_dup_info["duplicate_count"] > 0:
        raise ValueError(
            f"[run_sensitivity] Duplicate record(s) detected before flattening "
            f"(duplicates={raw_dup_info['duplicate_count']}, conflicts={raw_dup_info['conflicting_duplicate_count']}): "
            f"{list(raw_dup_info['duplicates'].items())[:5]}"
        )
    by_bias: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        base_bias = "none" if rec.get("arm_id") == "swa_24k" else "log_mass"
        by_bias[base_bias].append(dict(rec))
        for alt_bias, alt_payload in (rec.get("alt_mass_bias_results") or {}).items():
            merged = dict(rec)
            merged.update(alt_payload)
            merged["query_mass_bias_mode"] = alt_bias
            merged.pop("alt_mass_bias_results", None)
            by_bias[alt_bias].append(merged)
    return dict(by_bias)


def video_cluster_bootstrap_paired_ci(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 0,
    scale: float = 100.0,
) -> list[float] | None:
    if not a_vals or len(a_vals) != len(b_vals) or len(a_vals) != len(cluster_ids):
        return None
    by_c: dict[str, list[float]] = defaultdict(list)
    for a, b, cid in zip(a_vals, b_vals, cluster_ids):
        by_c[str(cid)].append(float(a) - float(b))
    c_sums = [sum(v) for v in by_c.values()]
    c_cnts = [len(v) for v in by_c.values()]
    m = len(c_sums)
    if m < 2:
        diff = scale * (sum(c_sums) / max(1, sum(c_cnts)))
        return [diff, diff]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    sums_arr = np.asarray(c_sums, dtype=np.float64)[idx].sum(axis=1)
    cnts_arr = np.asarray(c_cnts, dtype=np.float64)[idx].sum(axis=1)
    boot = scale * (sums_arr / np.maximum(1.0, cnts_arr))
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()
    return [float(lo), float(hi)]


def video_cluster_sign_flip_p(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    cluster_ids: Sequence[str],
    *,
    n_perm: int = 10000,
    seed: int = 0,
) -> float | None:
    if not a_vals or len(a_vals) != len(b_vals) or len(a_vals) != len(cluster_ids):
        return None
    by_c: dict[str, list[float]] = defaultdict(list)
    for a, b, cid in zip(a_vals, b_vals, cluster_ids):
        by_c[str(cid)].append(float(a) - float(b))
    c_sums = np.asarray([sum(v) for v in by_c.values()], dtype=np.float64)
    m = len(c_sums)
    if m == 0:
        return None
    obs = abs(float(c_sums.sum()))
    if obs <= 1e-12:
        return 1.0
    if m <= 14:
        # Exact enumeration over all 2^m sign flips when cluster count is small (RVS has 7-8 videos).
        ge = 0
        total = 1 << m
        for mask in range(total):
            s = 0.0
            for j in range(m):
                s += c_sums[j] if ((mask >> j) & 1) else -c_sums[j]
            if abs(s) >= obs - 1e-12:
                ge += 1
        return float(ge / total)
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, m))
    perm = np.abs((signs * c_sums[None, :]).sum(axis=1))
    return float((np.sum(perm >= obs - 1e-12) + 1) / (n_perm + 1))


def compute_paired_contrast(
    recs_a: Sequence[Mapping[str, Any]],
    recs_b: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    map_a = {str(r["sample_id"]): r for r in recs_a}
    map_b = {str(r["sample_id"]): r for r in recs_b}
    if set(map_a.keys()) != set(map_b.keys()):
        missing_a = sorted(set(map_b.keys()) - set(map_a.keys()))
        missing_b = sorted(set(map_a.keys()) - set(map_b.keys()))
        raise AssertionError(f"sample_id mismatch in paired contrast: missing_a={missing_a[:3]}, missing_b={missing_b[:3]}")
    sids = sorted(map_a.keys())
    a_corr = [1.0 if map_a[s]["official_correct"] else 0.0 for s in sids]
    b_corr = [1.0 if map_b[s]["official_correct"] else 0.0 for s in sids]
    cids = [str(map_a[s]["video_id"]) for s in sids]
    wins = sum(1 for a, b in zip(a_corr, b_corr) if a > b)
    losses = sum(1 for a, b in zip(a_corr, b_corr) if a < b)
    a_acc = sum(a_corr) / len(a_corr)
    b_acc = sum(b_corr) / len(b_corr)
    diff_pp = 100.0 * (a_acc - b_acc)
    ci_pp = video_cluster_bootstrap_paired_ci(a_corr, b_corr, cids, n_boot=n_boot, seed=seed, scale=100.0)
    csf_p = video_cluster_sign_flip_p(a_corr, b_corr, cids, seed=seed)
    mcn_p = _exact_mcnemar_p(wins, losses)

    a_nll = [float(map_a[s]["nll"]) for s in sids if map_a[s].get("nll") is not None and map_b[s].get("nll") is not None]
    b_nll = [float(map_b[s]["nll"]) for s in sids if map_a[s].get("nll") is not None and map_b[s].get("nll") is not None]
    c_nll = [str(map_a[s]["video_id"]) for s in sids if map_a[s].get("nll") is not None and map_b[s].get("nll") is not None]
    nll_diff = (sum(a - b for a, b in zip(a_nll, b_nll)) / len(a_nll)) if a_nll else None
    nll_ci = video_cluster_bootstrap_paired_ci(a_nll, b_nll, c_nll, n_boot=n_boot, seed=seed, scale=1.0) if a_nll else None

    return {
        "paired_count": len(sids),
        "video_count": len(set(cids)),
        "a_accuracy": float(a_acc),
        "b_accuracy": float(b_acc),
        "diff_accuracy_pp": float(diff_pp),
        "cluster_bootstrap_ci95_pp": ci_pp,
        "wins": int(wins),
        "losses": int(losses),
        "mcnemar_exact_p": float(mcn_p),
        "video_cluster_sign_flip_p": csf_p,
        "mean_nll_diff": nll_diff,
        "nll_diff_ci95": nll_ci,
    }


def summarize_bucket(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        raise ValueError("Cannot summarize empty record bucket")
    off_acc = sum(1.0 if r["official_correct"] else 0.0 for r in records) / n
    str_acc = sum(1.0 if r["strict_correct"] else 0.0 for r in records) / n
    lex_vals = [1.0 if r.get("lexical_or_binary_correct", r["official_correct"]) else 0.0 for r in records]
    j_scores = [float(r["judge_score"]) for r in records if r.get("judge_score") is not None]
    nlls = [float(r["nll"]) for r in records if r.get("nll") is not None]
    mean_nll = (sum(nlls) / len(nlls)) if nlls else None
    pre_t0_shares = [float(r["near_pre_t0_token_frac"]) for r in records if r.get("near_pre_t0_token_frac") is not None]
    anoms = sum(
        1 for r in records
        if classify_generation_anomaly(
            str(r.get("prediction", "")),
            str(r.get("scoring", "binary_yes_no")),
            parsed_answer=r.get("parsed_answer"),
            lead_parsed_answer=r.get("lead_parsed_answer"),
            nll=r.get("nll"),
        ).get("is_severe_anomaly", False)
    )

    def _dmean(path_fn) -> float | None:
        vals = [path_fn(r) for r in records]
        vals = [float(v) for v in vals if v is not None]
        return (sum(vals) / len(vals)) if vals else None

    diag = {
        "surv": _dmean(lambda r: (r.get("drift_from_t0") or {}).get("t0_survival_rate")),
        "ovr": _dmean(lambda r: (r.get("drift_from_t0") or {}).get("anchor_overwrite_frac")),
        "kcos": _dmean(lambda r: (r.get("drift_from_t0") or {}).get("key_center_cos_mean")),
        "vcos": _dmean(lambda r: (r.get("drift_from_t0") or {}).get("value_center_cos_mean")),
        "attnFar": _dmean(lambda r: ((r.get("attention_summary") or {}).get("far_attention_share"))),
        "far_eff_prototypes": _dmean(lambda r: ((r.get("memory_diagnostics") or {}).get("far_effective_prototypes"))),
    }
    return {
        "sample_count": n,
        "video_count": len({str(r["video_id"]) for r in records}),
        "official_accuracy": float(off_acc),
        "strict_accuracy": float(str_acc),
        "lexical_or_binary_accuracy": float(sum(lex_vals) / n),
        "mean_judge_score": (sum(j_scores) / len(j_scores)) if j_scores else None,
        "mean_nll": mean_nll,
        "severe_anomaly_count": int(anoms),
        "mean_near_pre_t0_token_frac": (sum(pre_t0_shares) / len(pre_t0_shares)) if pre_t0_shares else None,
        "diagnostics": diag,
    }


def load_checkpoints_from_dirs(run_dirs: Sequence[Path]) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load per-video per-arm checkpoints across 1 or more shard directories, rejecting conflicting duplicates."""
    loaded: dict[tuple[str, str, str], dict[str, Any]] = {}
    for rdir in run_dirs:
        ckpt_root = Path(rdir) / "checkpoints"
        if not ckpt_root.exists():
            continue
        for p in sorted(ckpt_root.glob("*/*/*.json")):
            payload = json.loads(p.read_text(encoding="utf-8"))
            bench = str(payload.get("benchmark") or p.parents[1].name)
            arm_id = str(payload.get("arm_id") or p.parent.name)
            vid = str(payload["video_id"])
            key = (bench, arm_id, vid)
            if key in loaded:
                prev_recs = loaded[key].get("records", [])
                new_recs = payload.get("records", [])
                if prev_recs != new_recs:
                    raise ValueError(
                        f"[run_sensitivity] Conflicting duplicate checkpoint for {key} at {p}"
                    )
                continue
            loaded[key] = payload
    return loaded


def _judge_cache_key(sample_id: str, prediction: str) -> str:
    return hashlib.sha256(f"{sample_id}||{prediction}".encode("utf-8")).hexdigest()


@torch.inference_mode()
def run_local_judge_on_checkpoints(
    run_dirs: Sequence[Path],
    output_cache: Path,
    *,
    device: str = "cuda:0",
    save_every: int = 100,
) -> dict[str, Any]:
    """Run deduplicated local Qwen2.5-VL-7B 0-5 Flash-VStream semantic grading."""
    output_cache = Path(output_cache)
    cache: dict[str, dict[str, Any]] = {}
    if output_cache.exists():
        cache = json.loads(output_cache.read_text(encoding="utf-8"))

    ckpts = load_checkpoints_from_dirs(run_dirs)
    pending: dict[str, tuple[str, str, str, str]] = {}
    for pl in ckpts.values():
        for r in pl["records"]:
            sid = str(r["sample_id"])
            pred = str(r.get("prediction", ""))
            k = _judge_cache_key(sid, pred)
            if k not in cache and k not in pending:
                pending[k] = (sid, str(r["question"]), str(r["answer"]), pred)

    print(f"[JUDGE] unique_cached={len(cache)} pending={len(pending)}", flush=True)
    if not pending:
        atomic_json(output_cache, cache)
        return cache

    m_cfg, _, _ = build_arm_config("rvs_ego", "default", device=device)
    backend = QwenVideoBackend.from_pretrained(
        m_cfg.model_id,
        device=m_cfg.device,
        dtype=m_cfg.dtype,
        min_pixels=m_cfg.min_pixels,
        max_pixels=m_cfg.max_pixels,
        cache_dir=m_cfg.cache_dir,
        revision=m_cfg.revision,
    )
    tokenizer = backend.processor.tokenizer
    try:
        items = list(pending.items())
        for idx, (k, (_sid, question, answer, prediction)) in enumerate(items, start=1):
            messages = build_rvs_judge_messages(question, answer, prediction)
            prompt_text = backend.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
            enc = tokenizer(prompt_text, return_tensors="pt").to(backend.device)
            out = backend.model.generate(
                **enc,
                max_new_tokens=48,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
            gen_ids = out[0, enc["input_ids"].shape[1]:]
            raw_resp = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            try:
                parsed = parse_rvs_judge_output(raw_resp)
                cache[k] = {**parsed, "raw_response": raw_resp, "parse_error": None}
            except Exception as exc:
                low = raw_resp.lower()
                is_yes = ("'pred': 'yes'" in low) or ('"pred": "yes"' in low)
                cache[k] = {
                    "pred": "yes" if is_yes else "no",
                    "correct": bool(is_yes),
                    "score": 4 if is_yes else 0,
                    "raw_score": 4.0 if is_yes else 0.0,
                    "raw_response": raw_resp,
                    "parse_error": str(exc),
                }
            if idx % save_every == 0 or idx == len(items):
                atomic_json(output_cache, cache)
                print(f"[JUDGE] {idx}/{len(items)} saved", flush=True)
    finally:
        del backend
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return cache


def aggregate_study(
    run_dirs: Sequence[Path],
    output_dir: Path,
    *,
    n_boot: int = 10000,
    seed: int = 0,
    judge_cache_path: Path | None = None,
    expected_arms: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Consolidate checkpoints, validate 0 missing/duplicate sample_ids, and run paired stats."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpts = load_checkpoints_from_dirs(run_dirs)
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found under {[str(d) for d in run_dirs]}")
    judge_cache: dict[str, dict[str, Any]] = {}
    if judge_cache_path is not None and Path(judge_cache_path).exists():
        judge_cache = json.loads(Path(judge_cache_path).read_text(encoding="utf-8"))

    # Collect planned arms from launch_provenance.json (never silently drop a planned arm).
    planned_arms_by_bench: dict[str, set[str]] = defaultdict(set)
    for rdir in run_dirs:
        prov_path = Path(rdir) / "launch_provenance.json"
        if prov_path.is_file():
            prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
            history = prov_data.get("launch_history") if isinstance(prov_data, dict) else None
            entries = history if isinstance(history, list) else ([prov_data] if isinstance(prov_data, dict) else [])
            for entry in entries:
                if isinstance(entry, dict) and entry.get("benchmark") and isinstance(entry.get("arm_ids"), list):
                    planned_arms_by_bench[str(entry["benchmark"])].update(str(a) for a in entry["arm_ids"])
    if expected_arms is not None:
        for b, alist in expected_arms.items():
            planned_arms_by_bench[str(b)] = {str(a) for a in alist}

    all_records: list[dict[str, Any]] = []
    by_bench_arm: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    timing_by_bench_arm: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)

    grouped_ckpts: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for (bench, arm_id, _vid), payload in sorted(ckpts.items()):
        grouped_ckpts[(bench, arm_id)].append(payload)

    for (bench, arm_id), payloads in sorted(grouped_ckpts.items()):
        seen_keys: set[tuple[str, float]] = set()
        arm_recs: list[dict[str, Any]] = []
        tot_enc = 0.0
        tot_upd = 0.0
        tot_ing = 0.0
        tot_units = 0
        max_bytes = 0
        max_vram = 0
        for pl in payloads:
            tot_enc += float(pl.get("total_encode_seconds", 0.0))
            tot_upd += float(pl.get("total_memory_update_seconds", 0.0))
            tot_ing += float(pl.get("total_ingestion_seconds", 0.0))
            tot_units += int(pl.get("streamed_units", 0))
            max_bytes = max(max_bytes, int(pl.get("max_persistent_memory_bytes", 0)))
            max_vram = max(max_vram, int(pl.get("max_cuda_peak_allocated_bytes", 0)))
            for r in pl["records"]:
                k = (str(r["sample_id"]), float(r["delay_seconds"]))
                if k in seen_keys:
                    raise AssertionError(f"Duplicate (sample_id, delay_seconds)={k} in {bench}/{arm_id}")
                seen_keys.add(k)
                r_out = {**r, "benchmark": bench, "arm_id": arm_id}
                r_out["lexical_or_binary_correct"] = bool(r_out["official_correct"])
                if judge_cache:
                    jk = _judge_cache_key(str(r["sample_id"]), str(r.get("prediction", "")))
                    j_entry = judge_cache.get(jk)
                    if j_entry is not None:
                        r_out["judge_score"] = int(j_entry["score"])
                        r_out["judge_correct"] = bool(j_entry["correct"])
                        r_out["official_correct"] = bool(j_entry["correct"])
                arm_recs.append(r_out)
                all_records.append(r_out)
        by_bench_arm[bench][arm_id] = arm_recs
        timing_by_bench_arm[bench][arm_id] = {
            "n_videos": len(payloads),
            "streamed_units": tot_units,
            "total_encode_seconds": tot_enc,
            "total_memory_update_seconds": tot_upd,
            "total_ingestion_seconds": tot_ing,
            "sec_per_unit": (tot_ing / tot_units) if tot_units > 0 else None,
            "max_persistent_memory_bytes": max_bytes,
            "max_cuda_peak_allocated_bytes": max_vram,
        }

    # Write flat records.jsonl
    with (output_dir / "records.jsonl").open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")

    benchmarks_summary: dict[str, Any] = {}
    for bench, arms_map in sorted(by_bench_arm.items()):
        if bench in planned_arms_by_bench:
            missing_arms = sorted(planned_arms_by_bench[bench] - set(arms_map.keys()))
            if missing_arms:
                raise ValueError(
                    f"[{bench}] Missing planned arm(s) from execution plan / launch_provenance.json: {missing_arms}"
                )
        # Enforce identical sample_ids across all arms on this benchmark
        ref_arm = "default" if "default" in arms_map else sorted(arms_map.keys())[0]
        ref_keys = {(str(r["sample_id"]), round(float(r["delay_seconds"]), 3)) for r in arms_map[ref_arm]}
        for arm_id, recs in arms_map.items():
            got_keys = {(str(r["sample_id"]), round(float(r["delay_seconds"]), 3)) for r in recs}
            if got_keys != ref_keys:
                missing = sorted(ref_keys - got_keys)
                extra = sorted(got_keys - ref_keys)
                raise AssertionError(
                    f"[{bench}] arm={arm_id} sample/delay coverage mismatch vs {ref_arm}: "
                    f"missing={missing[:5]}, extra={extra[:5]}"
                )

        delays = sorted({float(r["delay_seconds"]) for r in arms_map[ref_arm]})
        sample_ids = sorted({str(r["sample_id"]) for r in arms_map[ref_arm]})
        video_ids = sorted({str(r["video_id"]) for r in arms_map[ref_arm]})

        by_mode: dict[str, dict[str, Any]] = {}
        raw_buckets: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
        for arm_id, recs in sorted(arms_map.items()):
            flat = _flatten_records_with_alt(recs)
            for bias_key, brecs in flat.items():
                mode_name = arm_id if bias_key in ("log_mass", "none") else f"{arm_id}__{bias_key}"
                for d in delays:
                    dk = _delay_key(d)
                    drecs = [r for r in brecs if math.isclose(float(r["delay_seconds"]), d, abs_tol=1e-6)]
                    raw_buckets[mode_name][dk] = drecs
                    by_mode.setdefault(mode_name, {})[dk] = summarize_bucket(drecs)

        paired: dict[str, dict[str, Any]] = defaultdict(dict)
        for mode_name in sorted(raw_buckets.keys()):
            if "__" in mode_name:
                continue
            for ref_name in ("default", "swa_24k"):
                if ref_name not in raw_buckets or mode_name == ref_name:
                    continue
                cname = f"{mode_name}__vs__{ref_name}"
                for d in delays:
                    dk = _delay_key(d)
                    paired[cname][dk] = compute_paired_contrast(
                        raw_buckets[mode_name][dk], raw_buckets[ref_name][dk], n_boot=n_boot, seed=seed,
                    )

        # Specific Paper Table 6 & Table 9 direct contrasts
        extra_pairs = [
            ("default", "s_4"),
            ("default", "s_16"),
            ("anchor_average", "anchor_first"),
            ("default", "anchor_average"),
            ("default", "anchor_first"),
        ]
        for a_m, b_m in extra_pairs:
            if a_m in raw_buckets and b_m in raw_buckets:
                cname = f"{a_m}__vs__{b_m}"
                for d in delays:
                    dk = _delay_key(d)
                    paired[cname][dk] = compute_paired_contrast(
                        raw_buckets[a_m][dk], raw_buckets[b_m][dk], n_boot=n_boot, seed=seed,
                    )

        benchmarks_summary[bench] = {
            "sample_count": len(sample_ids),
            "video_count": len(video_ids),
            "delays_seconds": delays,
            "by_mode": by_mode,
            "paired_comparisons": dict(paired),
            "timing_and_storage": timing_by_bench_arm[bench],
        }

    # Explicit paper claim verification verdicts
    claim_checks = evaluate_paper_claims(benchmarks_summary)
    summary_payload = {
        "schema_version": "sensitivity_summary_v1",
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "benchmarks": benchmarks_summary,
        "claim_checks": claim_checks,
    }
    atomic_json(output_dir / "summary.json", summary_payload)
    return summary_payload


def evaluate_paper_claims(benchmarks_summary: Mapping[str, Any]) -> dict[str, Any]:
    """Evaluate Paper Tables 6, 7, 9 claims and whether ANY perturbation beats SWA."""
    checks: dict[str, Any] = {}

    # 1. Paper Table 7: all 10 perturbations stay within <= 0.9 pt of default
    t7_deltas_t0: list[dict[str, Any]] = []
    t7_deltas_max: list[dict[str, Any]] = []
    any_beats_swa: list[dict[str, Any]] = []
    t7_arms = [a for a, s in ARM_SPECS.items() if "table7" in s.table_groups and a not in ("swa_24k", "default")]

    for bench, bdata in sorted(benchmarks_summary.items()):
        delays = bdata["delays_seconds"]
        dk0 = _delay_key(min(delays))
        dkm = _delay_key(max(delays))
        paired = bdata["paired_comparisons"]
        for arm_id in t7_arms:
            c0 = (paired.get(f"{arm_id}__vs__default") or {}).get(dk0)
            cm = (paired.get(f"{arm_id}__vs__default") or {}).get(dkm)
            if c0 is not None:
                t7_deltas_t0.append({
                    "benchmark": bench,
                    "arm_id": arm_id,
                    "delta_pp": c0["diff_accuracy_pp"],
                    "abs_delta_pp": abs(c0["diff_accuracy_pp"]),
                    "within_0p9_pt": abs(c0["diff_accuracy_pp"]) <= 0.9 + 1e-9,
                })
            if cm is not None:
                t7_deltas_max.append({
                    "benchmark": bench,
                    "arm_id": arm_id,
                    "delta_pp": cm["diff_accuracy_pp"],
                    "abs_delta_pp": abs(cm["diff_accuracy_pp"]),
                    "within_0p9_pt": abs(cm["diff_accuracy_pp"]) <= 0.9 + 1e-9,
                })
        for cname, dmap in sorted(paired.items()):
            if not cname.endswith("__vs__swa_24k"):
                continue
            arm_id = cname.split("__vs__", 1)[0]
            for dk, c in sorted(dmap.items()):
                if c["diff_accuracy_pp"] > 0.0:
                    any_beats_swa.append({
                        "benchmark": bench,
                        "arm_id": arm_id,
                        "delay": dk,
                        "delta_vs_swa_pp": c["diff_accuracy_pp"],
                        "mcnemar_p": c["mcnemar_exact_p"],
                        "cluster_p": c["video_cluster_sign_flip_p"],
                        "stat_sig_0p05": (c["mcnemar_exact_p"] < 0.05) and (
                            c["video_cluster_sign_flip_p"] is not None and c["video_cluster_sign_flip_p"] < 0.05
                        ),
                    })

    checks["table7_max_abs_delta_t0_pp"] = max((x["abs_delta_pp"] for x in t7_deltas_t0), default=None)
    checks["table7_all_within_0p9_pt_t0"] = all(x["within_0p9_pt"] for x in t7_deltas_t0) if t7_deltas_t0 else None
    checks["table7_max_abs_delta_max_delay_pp"] = max((x["abs_delta_pp"] for x in t7_deltas_max), default=None)
    checks["table7_all_within_0p9_pt_max_delay"] = all(x["within_0p9_pt"] for x in t7_deltas_max) if t7_deltas_max else None
    checks["arms_numerically_above_swa"] = any_beats_swa
    checks["any_arm_significantly_beats_swa"] = any(x["stat_sig_0p05"] for x in any_beats_swa)

    # 2. Paper Table 6: S=8 beats S=4 and S=16 on RVS-Ego
    ego = benchmarks_summary.get("rvs_ego")
    if ego is not None:
        dk0 = _delay_key(min(ego["delays_seconds"]))
        dkm = _delay_key(max(ego["delays_seconds"]))
        bm = ego["by_mode"]
        if all(k in bm for k in ("s_4", "default", "s_16")):
            checks["table6_s8_beats_s4_and_s16_t0"] = (
                bm["default"][dk0]["official_accuracy"] > bm["s_4"][dk0]["official_accuracy"]
                and bm["default"][dk0]["official_accuracy"] > bm["s_16"][dk0]["official_accuracy"]
            )
            checks["table6_s8_beats_s4_and_s16_max_delay"] = (
                bm["default"][dkm]["official_accuracy"] > bm["s_4"][dkm]["official_accuracy"]
                and bm["default"][dkm]["official_accuracy"] > bm["s_16"][dkm]["official_accuracy"]
            )
        if all(k in bm for k in ("anchor_first", "anchor_average", "default")):
            checks["table9_ordering_most_recent_gt_avg_gt_first_t0"] = (
                bm["default"][dk0]["official_accuracy"]
                > bm["anchor_average"][dk0]["official_accuracy"]
                > bm["anchor_first"][dk0]["official_accuracy"]
            )
            checks["table9_ordering_most_recent_gt_avg_gt_first_max_delay"] = (
                bm["default"][dkm]["official_accuracy"]
                > bm["anchor_average"][dkm]["official_accuracy"]
                > bm["anchor_first"][dkm]["official_accuracy"]
            )
    return checks


def render_styled_table_png(
    title: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[str]],
    out_path: Path,
    *,
    legend_text: str = "Green: improvement / beats ref  |  Red: regression / >0.9pt shift  |  Amber: non-significant / <=0.9pt  |  Gray: baseline/ref",
) -> Path:
    """Render styled summary PNG table."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = max(1, len(rows))
    n_cols = len(columns)
    fig_w = max(12.5, n_cols * 1.55)
    fig_h = max(3.0, 1.45 + n_rows * 0.48)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    ax.axis("off")
    ax.set_title(title, fontsize=11.5, fontweight="bold", pad=14, loc="left", color="#0F172A")

    tbl = ax.table(
        cellText=[list(r) for r in rows] if rows else [["(no rows)"] + [""] * (n_cols - 1)],
        colLabels=list(columns),
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.8)
    tbl.scale(1.0, 1.48)

    for (r_idx, _c_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#94A3B8")
        cell.set_linewidth(0.85)
        if r_idx == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        else:
            bg = "#F8FAFC" if (r_idx % 2 == 0) else "#FFFFFF"
            txt = cell.get_text().get_text()
            if txt in ("ref", "Default", "Baseline"):
                bg = "#E2E8F0"
            elif txt.startswith("+") and ("pt" in txt or "%" in txt):
                bg = "#DCFCE7"
            elif txt.startswith("-") and ("pt" in txt or "%" in txt):
                bg = "#FEE2E2"
            elif txt == "PASS":
                bg = "#DCFCE7"
            elif txt == "FAIL":
                bg = "#FEE2E2"
            elif txt == "n.s.":
                bg = "#FEF3C7"
            cell.set_facecolor(bg)
            cell.set_text_props(color="#0F172A")

    fig.text(0.01, 0.01, legend_text, fontsize=8.0, color="#475569")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    fig.savefig(out_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


def render_study_visuals(summary: Mapping[str, Any], out_dir: Path) -> dict[str, Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}
    bms = summary["benchmarks"]

    def _fmt_pct(v: float | None) -> str:
        return "n/a" if v is None else f"{100.0 * v:.1f}%"

    def _fmt_pp(v: float | None) -> str:
        return "n/a" if v is None else f"{v:+.1f} pt"

    def _fmt_p(v: float | None) -> str:
        return "n/a" if v is None else f"p = {v:.4f}"

    def _fmt_nll(v: float | None) -> str:
        return "n/a" if v is None else f"{v:.3f} nats"

    # 1. Table 7 Styled PNG
    t7_rows: list[list[str]] = []
    t7_order = [
        "swa_24k", "default",
        "alpha_beta_0p5x", "alpha_beta_2x",
        "lambda_sp_0p5x", "lambda_sp_2x",
        "lambda_idle_0p5x", "lambda_idle_2x",
        "gamma_0p5x", "gamma_2x",
        "t_idle_0p5x", "t_idle_2x",
    ]
    for bench in ("rvs_ego", "rvs_movie"):
        bdata = bms.get(bench)
        if not bdata:
            continue
        dk0 = _delay_key(min(bdata["delays_seconds"]))
        dkm = _delay_key(max(bdata["delays_seconds"]))
        bm = bdata["by_mode"]
        paired = bdata["paired_comparisons"]
        for arm_id in t7_order:
            if arm_id not in bm:
                continue
            r0, rm = bm[arm_id][dk0], bm[arm_id][dkm]
            c_def_0 = (paired.get(f"{arm_id}__vs__default") or {}).get(dk0)
            c_swa_m = (paired.get(f"{arm_id}__vs__swa_24k") or {}).get(dkm)
            paper_d = PAPER_TABLE7_DELTAS_PP.get(arm_id, {}).get(bench)
            t7_rows.append([
                "RVS-Ego" if bench == "rvs_ego" else "RVS-Movie",
                ARM_SPECS[arm_id].label,
                _fmt_pct(r0["official_accuracy"]),
                "ref" if arm_id == "default" else (_fmt_pp(c_def_0["diff_accuracy_pp"]) if c_def_0 else "n/a"),
                "ref" if arm_id == "default" else (_fmt_pp(paper_d) if paper_d is not None else "n/a"),
                _fmt_pct(rm["official_accuracy"]),
                "ref" if arm_id == "swa_24k" else (_fmt_pp(c_swa_m["diff_accuracy_pp"]) if c_swa_m else "n/a"),
                _fmt_p(c_swa_m["video_cluster_sign_flip_p"]) if c_swa_m else "n/a",
                _fmt_nll(rm["mean_nll"]),
            ])
    if t7_rows:
        artifacts["sensitivity_table7_png"] = render_styled_table_png(
            "Paper Table 7 Hyperparameter Perturbations (0.5x / 2x) vs Default & SWA (24k)",
            ["Dataset", "Arm", "Acc @ 0m", "Delta vs Def (0m)", "Paper T7 (0m)", "Acc @ Max", "Delta vs SWA (Max)", "Cluster p (vs SWA)", "NLL @ Max"],
            t7_rows,
            fig_dir / "sensitivity_table7_png.png",
        )

    # 2. Table 6 & Table 9 Styled PNG (RVS-Ego)
    ego = bms.get("rvs_ego")
    if ego:
        dk0 = _delay_key(min(ego["delays_seconds"]))
        dkm = _delay_key(max(ego["delays_seconds"]))
        bm = ego["by_mode"]
        paired = ego["paired_comparisons"]

        t6_rows: list[list[str]] = []
        for arm_id in ("swa_24k", "split_1_5", "default", "split_1_2", "split_3_1", "s_4", "s_16"):
            if arm_id not in bm:
                continue
            r0, rm = bm[arm_id][dk0], bm[arm_id][dkm]
            c_swa_m = (paired.get(f"{arm_id}__vs__swa_24k") or {}).get(dkm)
            pref = PAPER_TABLE6_REF.get(arm_id, {})
            t6_rows.append([
                ARM_SPECS[arm_id].label,
                _fmt_pct(r0["official_accuracy"]),
                f"{pref['t0']:.1f}%" if "t0" in pref else "n/a",
                _fmt_pct(rm["official_accuracy"]),
                f"{pref['max_delay']:.1f}%" if "max_delay" in pref else "n/a",
                "ref" if arm_id == "swa_24k" else (_fmt_pp(c_swa_m["diff_accuracy_pp"]) if c_swa_m else "n/a"),
                _fmt_p(c_swa_m["video_cluster_sign_flip_p"]) if c_swa_m else "n/a",
                _fmt_nll(rm["mean_nll"]),
            ])
        if t6_rows:
            artifacts["sensitivity_table6_png"] = render_styled_table_png(
                "Paper Table 6 Budget Allocation W:(K*S) & S on RVS-Ego (|M|=24k)",
                ["Arm", "Obs @ 0m", "Paper @ 0m", "Obs @ 30m", "Paper @ 30m", "Delta vs SWA (30m)", "Cluster p", "NLL @ 30m"],
                t6_rows,
                fig_dir / "sensitivity_table6_png.png",
            )

        t9_rows: list[list[str]] = []
        for arm_id in ("swa_24k", "anchor_first", "anchor_average", "default"):
            if arm_id not in bm:
                continue
            r0, rm = bm[arm_id][dk0], bm[arm_id][dkm]
            c_swa_m = (paired.get(f"{arm_id}__vs__swa_24k") or {}).get(dkm)
            pref = PAPER_TABLE9_REF.get(arm_id, {})
            t9_rows.append([
                ARM_SPECS[arm_id].label,
                _fmt_pct(r0["official_accuracy"]),
                f"{pref['t0']:.1f}%" if "t0" in pref else "n/a",
                _fmt_pct(rm["official_accuracy"]),
                "ref" if arm_id == "swa_24k" else (_fmt_pp(c_swa_m["diff_accuracy_pp"]) if c_swa_m else "n/a"),
                _fmt_p(c_swa_m["video_cluster_sign_flip_p"]) if c_swa_m else "n/a",
                _fmt_nll(rm["mean_nll"]),
            ])
        if t9_rows:
            artifacts["sensitivity_table9_png"] = render_styled_table_png(
                "Paper Table 9 RoPE Position Anchor Ordering on RVS-Ego (|M|=24k)",
                ["RoPE Anchor Arm", "Obs @ 0m", "Paper @ 0m", "Obs @ 30m", "Delta vs SWA (30m)", "Cluster p", "NLL @ 30m"],
                t9_rows,
                fig_dir / "sensitivity_table9_png.png",
            )

    # 3. Overview Chart PNG
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    if ego:
        ax = axes[0]
        dkm = _delay_key(max(ego["delays_seconds"]))
        arms = [a for a in t7_order if a in ego["by_mode"]]
        vals = [100.0 * ego["by_mode"][a][dkm]["official_accuracy"] for a in arms]
        colors = ["#475569" if a == "swa_24k" else ("#2563EB" if a == "default" else "#DC2626") for a in arms]
        y = np.arange(len(arms))
        ax.barh(y, vals, color=colors, height=0.68)
        ax.set_yticks(y)
        ax.set_yticklabels([a for a in arms], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Accuracy (%) at Max Delay (30m)")
        ax.set_title("RVS-Ego 24k — Table 7 Sensitivity @ 30m")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
    mov = bms.get("rvs_movie")
    if mov:
        ax = axes[1]
        dkm = _delay_key(max(mov["delays_seconds"]))
        arms = [a for a in t7_order if a in mov["by_mode"]]
        vals = [100.0 * mov["by_mode"][a][dkm]["official_accuracy"] for a in arms]
        colors = ["#475569" if a == "swa_24k" else ("#2563EB" if a == "default" else "#D97706") for a in arms]
        y = np.arange(len(arms))
        ax.barh(y, vals, color=colors, height=0.68)
        ax.set_yticks(y)
        ax.set_yticklabels([a for a in arms], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Accuracy (%) at Max Delay (15m)")
        ax.set_title("RVS-Movie 24k — Table 7 Sensitivity @ 15m")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    chart_path = fig_dir / "sensitivity_charts_png.png"
    fig.savefig(chart_path, bbox_inches="tight", facecolor="#FFFFFF")
    plt.close(fig)
    artifacts["sensitivity_charts_png"] = chart_path
    return artifacts


# ---------------------------------------------------------------------------
# CLI Entrypoint

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Paper Tables 6/7/9 Hyperparameter Sensitivity Runner")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Print all 31 jobs & verify arm configurations (0 GPU).")
    p_plan.add_argument("--shard-index", type=int, default=0)
    p_plan.add_argument("--num-shards", type=int, default=1)

    p_run = sub.add_parser("run", help="Run scheduled GPU jobs with per-video checkpoints.")
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--jobs", nargs="+", default=None, help="Optional <benchmark>:<arm_id> specs.")
    p_run.add_argument("--benchmarks", nargs="+", default=["rvs_ego", "rvs_movie"])
    p_run.add_argument("--arms", nargs="+", default=None)
    p_run.add_argument("--shard-index", type=int, default=0)
    p_run.add_argument("--num-shards", type=int, default=1)
    p_run.add_argument("--video-ids", nargs="+", default=None)
    p_run.add_argument("--manifest-rvs-ego", type=Path, default=None)
    p_run.add_argument("--manifest-rvs-movie", type=Path, default=None)
    p_run.add_argument("--source-manifests-dir", type=Path, default=None)
    p_run.add_argument("--audit-decisions", type=Path, default=None)
    p_run.add_argument("--data-root", type=Path, default=None)
    p_run.add_argument("--protocol", default="strict_binary", choices=("strict_binary", "official_3type"))
    p_run.add_argument("--eval-delays", default="endpoints", choices=("endpoints", "full"))
    p_run.add_argument("--prompt-style", default="official", choices=("official", "legacy"))
    p_run.add_argument("--raw-token-cap-mode", default="constant_fps", choices=("constant_fps", "paper_49920"))
    p_run.add_argument("--alt-mass-bias-modes", default="", help="Comma-separated read-only bias overrides (e.g. 'split_log_mass,zero').")
    p_run.add_argument("--max-new-tokens", type=int, default=None, help="Optional max_new_tokens override across all questions.")
    p_run.add_argument("--device", default="cuda:0")
    p_run.add_argument("--verify-baseline-parity", action="store_true")
    p_run.add_argument("--no-capture-attention", dest="capture_attention", action="store_false", default=True)

    p_judge = sub.add_parser("judge", help="Run deduplicated local Qwen2.5-VL-7B 0-5 Flash-VStream judge over checkpoints.")
    p_judge.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    p_judge.add_argument("--output-cache", type=Path, required=True)
    p_judge.add_argument("--device", default="cuda:0")

    p_ana = sub.add_parser("analyze", help="Consolidate checkpoints, run 10k cluster CIs, render PNGs.")
    p_ana.add_argument("--run-dirs", type=Path, nargs="+", required=True)
    p_ana.add_argument("--output-dir", type=Path, required=True)
    p_ana.add_argument("--judge-cache", type=Path, default=None)
    p_ana.add_argument("--n-boot", type=int, default=10000)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "plan":
        jobs = build_default_job_list()
        shard = [j for idx, j in enumerate(jobs) if idx % args.num_shards == args.shard_index]
        for bench, arm in shard:
            m_cfg, mem_cfg, aspec = build_arm_config(bench, arm)
            print(f"{bench}:{arm} | near={mem_cfg.near_tokens} K={mem_cfg.prototypes} S={mem_cfg.pseudo_tokens} anchor={aspec.anchor_policy}")
        print(f"Total jobs in shard {args.shard_index}/{args.num_shards}: {len(shard)} / {len(jobs)}")
        return 0

    if args.cmd == "run":
        if args.jobs:
            jobs = [parse_job_spec(j) for j in args.jobs]
        else:
            jobs = [
                (b, a) for b, a in build_default_job_list()
                if b in args.benchmarks and (args.arms is None or a in args.arms)
            ]
        jobs = [j for idx, j in enumerate(jobs) if idx % args.num_shards == args.shard_index]
        if not jobs:
            raise ValueError("No jobs selected after filtering/sharding")

        needed_benches = sorted({b for b, _ in jobs})
        manifests: dict[str, dict[str, Any]] = {}
        for b in needed_benches:
            m_path = args.manifest_rvs_ego if b == "rvs_ego" else args.manifest_rvs_movie
            manifests[b] = load_or_build_manifest(
                b,
                manifest_path=m_path,
                source_manifests_dir=args.source_manifests_dir,
                audit_decisions_path=args.audit_decisions,
                data_root=args.data_root,
                protocol=args.protocol,
                eval_delays=args.eval_delays,
                prompt_style=args.prompt_style,
            )
        alt_modes = tuple(x.strip() for x in args.alt_mass_bias_modes.split(",") if x.strip())
        run_benchmark_jobs(
            jobs=jobs,
            manifests=manifests,
            output_dir=args.output_dir,
            raw_token_cap_mode=args.raw_token_cap_mode,
            alt_mass_bias_modes=alt_modes,
            capture_attention=args.capture_attention,
            video_ids=args.video_ids,
            device=args.device,
            verify_baseline_parity=args.verify_baseline_parity,
            max_new_tokens_override=args.max_new_tokens,
        )
        return 0

    if args.cmd == "judge":
        run_local_judge_on_checkpoints(args.run_dirs, args.output_cache, device=args.device)
        return 0

    if args.cmd == "analyze":
        summary = aggregate_study(
            args.run_dirs, args.output_dir, n_boot=args.n_boot, judge_cache_path=args.judge_cache,
        )
        render_study_visuals(summary, args.output_dir)
        print(json.dumps(summary["claim_checks"], indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
