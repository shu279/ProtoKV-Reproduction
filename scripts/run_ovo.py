"""Evaluate OVO-Bench with and without a query delay (Table 1, Figure 3)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from attention_prototype.checkpoint_guardrails import (
    append_launch_provenance,
    build_expected_plan,
    compute_effective_max_new_tokens,
    compute_run_identity,
    inspect_record_duplicates,
    validate_checkpoint_for_resume,
    verify_plan_completeness,
    write_checkpoint_atomic,
)
from attention_prototype.delayed_query_eval import (
    _exact_mcnemar_p,
    map_checkpoints_to_units,
    score_prediction,
)
from attention_prototype.experiment import ExperimentConfig, make_memory, synchronize
from attention_prototype.memory import MemoryConfig, MemoryState
from attention_prototype.ovo import (
    category_for,
    extract_frames,
    render_question,
    sha256,
)
from attention_prototype.protokv import ProtoKVConfig
from attention_prototype.protokv_diagnostics import (
    FarStateSnapshot,
    InstrumentedProtoKVMemory,
    evaluate_question_diagnosed,
    memory_storage_breakdown,
)
from attention_prototype.runtime import (
    classify_generation_anomaly,
    environment,
    state_digest,
)

# ---------------------------------------------------------------------------
# Frozen Paper / Reproduction Constants

EXPECTED_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
EXPECTED_MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
DEFAULT_CONFIG_REL = "config/repro-baseline-4k.json"
DEFAULT_ALT_MASS_BIAS_MODES: tuple[str, ...] = ("split_log_mass", "zero")

BACKWARD_TASKS: tuple[str, ...] = ("EPM", "ASI", "HLD")
REALTIME_TASKS: tuple[str, ...] = ("OCR", "ACR", "ATR", "STU", "FPD", "OJR")
ALL_SUPPORTED_TASKS: tuple[str, ...] = BACKWARD_TASKS + REALTIME_TASKS

OVO_TASK_GROUPS: dict[str, str] = {
    "EPM": "event_recall",
    "ASI": "temporal_order",
    "HLD": "hallucination",
    "OCR": "realtime_perception",
    "ACR": "realtime_perception",
    "ATR": "realtime_perception",
    "STU": "realtime_perception",
    "FPD": "realtime_perception",
    "OJR": "realtime_perception",
}

# Paper reference numbers (ProtoKV.pdf, Qwen2.5-VL-7B, OVO-Bench 4k)
PAPER_TABLE1_REF = {
    "swa_acc_pct": 53.2,
    "protokv_acc_pct": 54.4,
    "delta_pp": 1.2,
    "source": "ProtoKV.pdf Table 1 (Qwen2.5-VL-7B, OVO-Bench, |M|=4k, Delta=0)",
}

PAPER_FIG3_REF = {
    "delays_min": [0.0, 5.0, 10.0, 15.0],
    "swa_approx_pct": [46.5, 38.0, 35.0, 33.5],
    "protokv_approx_pct": [48.5, 45.5, 44.5, 43.5],
    "source": "ProtoKV.pdf Fig. 3 (Qwen2.5-VL-7B, OVO-Bench backward-tracing, |M|=4k)",
}


@dataclass(frozen=True)
class AlignmentProfile:
    """Preprocessing, prompt, and SWA sink specification for an evaluation arm."""

    name: str
    prompt_style: str  # "legacy" or "official"
    fps: float
    min_pixels: int
    max_pixels: int
    raw_token_cap: int | None  # None = no cap (constant-fps streaming)
    max_frames: int | None
    sampling: str  # "timestamp_targets" or "qwen_video"
    swa_sink_tokens: int = 0
    max_new_tokens: int = 16


# Verified upstream profiles (InfiniPot-V@81a4dbe2 & OVO-Bench@c34093f9).
ALIGNMENT_PROFILES: dict[str, AlignmentProfile] = {
    "legacy_100352": AlignmentProfile(
        name="legacy_100352",
        prompt_style="legacy",
        fps=1.0,
        min_pixels=100352,
        max_pixels=100352,
        raw_token_cap=None,
        max_frames=None,
        sampling="timestamp_targets",
        swa_sink_tokens=0,
        max_new_tokens=16,
    ),
    "official_infinipotv": AlignmentProfile(
        name="official_infinipotv",
        prompt_style="official",
        fps=2.0,
        min_pixels=100352,
        max_pixels=100352,
        raw_token_cap=49920,
        max_frames=768,
        sampling="qwen_video",
        swa_sink_tokens=0,
        max_new_tokens=128,
    ),
    "official_infinipotv_sink4": AlignmentProfile(
        name="official_infinipotv_sink4",
        prompt_style="official",
        fps=2.0,
        min_pixels=100352,
        max_pixels=100352,
        raw_token_cap=49920,
        max_frames=768,
        sampling="qwen_video",
        swa_sink_tokens=4,
        max_new_tokens=128,
    ),
    "official_delayed_1fps": AlignmentProfile(
        name="official_delayed_1fps",
        prompt_style="official",
        fps=1.0,
        min_pixels=100352,
        max_pixels=100352,
        raw_token_cap=None,
        max_frames=None,
        sampling="timestamp_targets",
        swa_sink_tokens=0,
        max_new_tokens=128,
    ),
}


def atomic_json(path: Path, value: Any) -> None:
    """Write UTF-8 JSON atomically regardless of process locale."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)


# ---------------------------------------------------------------------------
# SWA Attention-Sink Thin Wrapper (Does NOT touch memory.py or protokv.py)

class SinkSWAMemory(MemoryState):
    """Exact sliding-window KV memory retaining the first ``sink_tokens`` visual tokens.

    Strictly bounded by ``config.near_tokens``: retains ``[:sink_tokens]`` plus the most
    recent ``near_tokens - sink_tokens`` tokens, evicting the middle window.
    """

    def __init__(
        self,
        config: MemoryConfig,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        feature_dim: int = 0,
        *,
        sink_tokens: int = 0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if sink_tokens < 0 or sink_tokens > config.near_tokens:
            raise ValueError(
                f"sink_tokens must be in [0, near_tokens={config.near_tokens}], got {sink_tokens}"
            )
        if config.prototypes != 0:
            raise ValueError("SinkSWAMemory is near-only and requires prototypes=0.")
        super().__init__(
            config,
            num_layers,
            num_kv_heads,
            head_dim,
            feature_dim,
            device=device,
            dtype=dtype,
        )
        self.sink_tokens = int(sink_tokens)

    @torch.no_grad()
    def compress(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        overflow = self.num_near - self.config.near_tokens
        if overflow <= 0:
            return {"evicted": 0, "absorbed": 0, "dropped": 0}
        if self.sink_tokens == 0:
            return super().compress(*args, **kwargs)
        s = self.sink_tokens
        keep_recent = self.config.near_tokens - s
        if keep_recent > 0:
            self.near_keys = torch.cat(
                (self.near_keys[:, :, :s], self.near_keys[:, :, -keep_recent:]), dim=2
            ).contiguous()
            self.near_values = torch.cat(
                (self.near_values[:, :, :s], self.near_values[:, :, -keep_recent:]), dim=2
            ).contiguous()
            self.near_positions = torch.cat(
                (self.near_positions[:s], self.near_positions[-keep_recent:]), dim=0
            ).contiguous()
            self.near_visual = torch.cat(
                (self.near_visual[:s], self.near_visual[-keep_recent:]), dim=0
            ).contiguous()
            self.history_sum = torch.cat(
                (self.history_sum[:s], self.history_sum[-keep_recent:]), dim=0
            ).contiguous()
            self.history_count = torch.cat(
                (self.history_count[:s], self.history_count[-keep_recent:]), dim=0
            ).contiguous()
        else:
            self.near_keys = self.near_keys[:, :, :s].contiguous()
            self.near_values = self.near_values[:, :, :s].contiguous()
            self.near_positions = self.near_positions[:s].contiguous()
            self.near_visual = self.near_visual[:s].contiguous()
            self.history_sum = self.history_sum[:s].contiguous()
            self.history_count = self.history_count[:s].contiguous()
        self.dropped_tokens += overflow
        return {"evicted": overflow, "absorbed": 0, "dropped": overflow}


# ---------------------------------------------------------------------------
# Frozen Paper Config Validation

def load_frozen_paper_config(
    config_path: Path | None = None,
    *,
    device: str | None = None,
    cache_dir: str | None = None,
    profile: AlignmentProfile | None = None,
) -> tuple[ExperimentConfig, ProtoKVConfig]:
    """Load and assert exact unmodified Paper ProtoKV Table 5 4k config."""
    cfg_path = Path(config_path) if config_path is not None else (REPO_ROOT / DEFAULT_CONFIG_REL)
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    model_cfg = ExperimentConfig(**raw["model"])
    mem_cfg = ProtoKVConfig(**raw["memory"])

    # Strict assertions: 100% unmodified Paper Table 5 4k configuration.
    assert model_cfg.model_id == EXPECTED_MODEL_ID, f"Unexpected model_id: {model_cfg.model_id}"
    assert model_cfg.revision == EXPECTED_MODEL_REVISION, f"Unexpected revision: {model_cfg.revision}"
    assert model_cfg.seed == 0
    assert math.isclose(model_cfg.repetition_penalty, 1.0, abs_tol=1e-9)
    assert mem_cfg.near_tokens == 1000, f"Expected W=1000, got {mem_cfg.near_tokens}"
    assert mem_cfg.prototypes == 375, f"Expected K=375, got {mem_cfg.prototypes}"
    assert mem_cfg.pseudo_tokens == 8, f"Expected S=8, got {mem_cfg.pseudo_tokens}"
    assert mem_cfg.context_tokens == 4000, f"Expected budget=4000, got {mem_cfg.context_tokens}"
    assert mem_cfg.residual_mode == "pq_beam", f"Expected PQ enabled, got {mem_cfg.residual_mode}"
    assert mem_cfg.mass_bias_mode == "log_mass", f"Expected log_mass, got {mem_cfg.mass_bias_mode}"
    assert mem_cfg.ingest_mode == "protokv", f"Expected ingest_mode='protokv', got {mem_cfg.ingest_mode}"
    assert mem_cfg.maintenance_unit == "step"
    assert mem_cfg.reseed_on_merge is False
    assert mem_cfg.anchor_mode == "latest_absorbed"

    if device is not None:
        model_cfg = replace(model_cfg, device=device)
    if cache_dir is not None:
        model_cfg = replace(model_cfg, cache_dir=cache_dir)
    if profile is not None:
        model_cfg = replace(
            model_cfg,
            min_pixels=profile.min_pixels,
            max_pixels=profile.max_pixels,
            max_new_tokens=profile.max_new_tokens,
        )
    model_cfg = replace(model_cfg, near_tokens=mem_cfg.context_tokens)
    return model_cfg, mem_cfg


# ---------------------------------------------------------------------------
# Prompt Formatting

def format_ovo_prompt(record: Mapping[str, Any], *, prompt_style: str = "official") -> tuple[str, str]:
    """Render an OVO-Bench MCQ prompt under either legacy or official JoeLeelyf/OVO-Bench formatting.

    Uses the ``paper_eval_alignment`` helper when available on the branch, and otherwise
    uses ``ovo.render_question`` with exact official JoeLeelyf/OVO-Bench whitespace.
    """
    if prompt_style == "legacy":
        return render_question(dict(record), exact_official_whitespace=False)
    if prompt_style == "official":
        try:
            from attention_prototype import paper_eval_alignment as pea  # type: ignore

            if hasattr(pea, "format_ovo_prompt"):
                return pea.format_ovo_prompt(record)
        except ImportError:
            pass
        return render_question(dict(record), exact_official_whitespace=True)
    raise ValueError(f"Unsupported prompt_style: {prompt_style!r}")


# ---------------------------------------------------------------------------
# OVO-Bench Data & Duration Audit

def probe_video_duration(video_path: Path) -> float:
    """Return video duration in seconds via ffprobe."""
    res = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=duration:format=duration",
            "-of",
            "json",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(res.stdout)
    streams = data.get("streams") or []
    dur_str = (streams[0].get("duration") if streams else None) or data.get("format", {}).get("duration")
    dur = float(dur_str)
    if not math.isfinite(dur) or dur <= 0:
        raise ValueError(f"Invalid duration {dur} for {video_path}")
    return dur


def load_or_probe_durations(
    annotations: Sequence[Mapping[str, Any]],
    videos_dir: Path,
    *,
    durations_path: Path | None = None,
    cache_out: Path | None = None,
) -> tuple[dict[str, float], list[str]]:
    """Load cached video durations and probe any missing available videos on disk."""
    durations: dict[str, float] = {}
    if durations_path is not None and Path(durations_path).is_file():
        raw = json.loads(Path(durations_path).read_text(encoding="utf-8"))
        durations.update({str(k): float(v) for k, v in raw.items()})

    unique_videos = sorted({str(r["video"]) for r in annotations if r.get("video")})
    missing_videos: list[str] = []
    probed_new = 0
    for rel in unique_videos:
        vpath = Path(videos_dir) / rel
        if not vpath.is_file():
            missing_videos.append(rel)
            continue
        if rel not in durations:
            durations[rel] = probe_video_duration(vpath)
            probed_new += 1

    if cache_out is not None and (probed_new > 0 or not Path(cache_out).exists()):
        atomic_json(Path(cache_out), durations)
    return durations, missing_videos


def audit_ovo_dataset(
    annotations: Sequence[Mapping[str, Any]],
    durations: Mapping[str, float],
    *,
    strict_audit_tiers: Mapping[int, str] | None = None,
    horizon_delays_seconds: Sequence[float] = (0.0, 60.0, 150.0, 300.0, 450.0, 600.0, 900.0),
) -> dict[str, Any]:
    """Audit task coverage, video duration distribution, and backward-tracing delay horizons."""
    all_tasks = Counter(str(r.get("task", "UNKNOWN")) for r in annotations)
    supported_rows = [r for r in annotations if r.get("task") in ALL_SUPPORTED_TASKS]
    backward_rows = [r for r in annotations if r.get("task") in BACKWARD_TASKS]
    realtime_rows = [r for r in annotations if r.get("task") in REALTIME_TASKS]

    present_durs = sorted(
        float(durations[v]) for v in {str(r["video"]) for r in supported_rows} if v in durations
    )
    bw_durs = sorted(
        float(durations[v]) for v in {str(r["video"]) for r in backward_rows} if v in durations
    )

    def _dur_summary(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"count": 0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "count": len(vals),
            "min_s": round(float(arr.min()), 2),
            "median_s": round(float(np.median(arr)), 2),
            "p90_s": round(float(np.percentile(arr, 90)), 2),
            "p95_s": round(float(np.percentile(arr, 95)), 2),
            "max_s": round(float(arr.max()), 2),
            "ge_300s": int((arr >= 300.0).sum()),
            "ge_600s": int((arr >= 600.0).sum()),
            "ge_900s": int((arr >= 900.0).sum()),
            "ge_1200s": int((arr >= 1200.0).sum()),
        }

    horizon_sweep: list[dict[str, Any]] = []
    for d in horizon_delays_seconds:
        raw_valid = [
            r
            for r in backward_rows
            if str(r["video"]) in durations and float(r["realtime"]) + float(d) <= float(durations[str(r["video"])]) + 1e-6
        ]
        strict_valid = (
            [r for r in raw_valid if strict_audit_tiers.get(int(r["id"])) == "strict_keep"]
            if strict_audit_tiers is not None
            else None
        )
        horizon_sweep.append({
            "delay_seconds": float(d),
            "delay_minutes": round(float(d) / 60.0, 2),
            "raw_questions": len(raw_valid),
            "raw_videos": len({str(r["video"]) for r in raw_valid}),
            "raw_by_task": dict(sorted(Counter(str(r["task"]) for r in raw_valid).items())),
            "strict_questions": len(strict_valid) if strict_valid is not None else None,
            "strict_videos": len({str(r["video"]) for r in strict_valid}) if strict_valid is not None else None,
            "strict_by_task": (
                dict(sorted(Counter(str(r["task"]) for r in strict_valid).items()))
                if strict_valid is not None
                else None
            ),
        })

    return {
        "total_annotations": len(annotations),
        "all_task_counts": dict(sorted(all_tasks.items())),
        "supported_annotations": len(supported_rows),
        "backward_annotations": len(backward_rows),
        "realtime_annotations": len(realtime_rows),
        "supported_video_durations": _dur_summary(present_durs),
        "backward_video_durations": _dur_summary(bw_durs),
        "backward_horizon_sweep": horizon_sweep,
    }


def load_strict_audit_tiers(audit_json_path: Path | None) -> dict[int, str] | None:
    """Load model-blind strict audit tiers (sample_id -> tier) if available."""
    if audit_json_path is None or not Path(audit_json_path).is_file():
        return None
    raw = json.loads(Path(audit_json_path).read_text(encoding="utf-8"))
    ovo_entries = raw.get("ovo_bench") or raw.get("ovo") or []
    tiers: dict[int, str] = {}
    for entry in ovo_entries:
        sid = entry.get("raw_id")
        if sid is None and isinstance(entry.get("sample_id"), str) and entry["sample_id"].startswith("ovo-"):
            sid = int(entry["sample_id"].split("-", 1)[1])
        if sid is not None and entry.get("tier"):
            tiers[int(sid)] = str(entry["tier"])
    return tiers or None


# ---------------------------------------------------------------------------
# Manifest Builders (Stages 1, 2, 3)

def _build_question_item(
    row: Mapping[str, Any],
    *,
    delays_seconds: Sequence[float],
    prompt_style: str,
    max_new_tokens: int = 16,
    strict_tier: str | None = None,
) -> dict[str, Any]:
    prompt, letter = format_ovo_prompt(row, prompt_style=prompt_style)
    choices = [chr(65 + i) for i in range(len(row["options"]))]
    task = str(row["task"])
    return {
        "sample_id": f"ovo-{int(row['id'])}",
        "raw_id": int(row["id"]),
        "task": task,
        "category": category_for(task),
        "question_type_group": OVO_TASK_GROUPS[task],
        "strict_audit_tier": strict_tier,
        "t0_seconds": float(row["realtime"]),
        "delays_seconds": [float(d) for d in delays_seconds],
        "question": str(row["question"]),
        "prompt": prompt,
        "answer": letter,
        "answer_text": str(row.get("answer", "")),
        "options": list(row["options"]),
        "choices": choices,
        "scoring": "ovo_multiple_choice",
        "max_new_tokens": int(max_new_tokens),
    }


def build_stage1_alignment_manifest(
    annotations: Sequence[Mapping[str, Any]],
    durations: Mapping[str, float],
    videos_dir: Path,
    *,
    per_task: int = 10,
    seed: int = 0,
    prompt_style: str = "official",
    strict_audit_tiers: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Build deterministic stratified Delta=0 manifest across all 9 backward+realtime tasks."""
    rng = random.Random(seed)
    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in annotations:
        task = str(r.get("task", ""))
        vid = str(r.get("video", ""))
        if task not in ALL_SUPPORTED_TASKS or vid not in durations:
            continue
        t0 = float(r["realtime"])
        if not math.isfinite(t0) or t0 < 0:
            continue
        by_task[task].append(r)

    chosen: list[Mapping[str, Any]] = []
    for task in sorted(ALL_SUPPORTED_TASKS):
        pool = sorted(by_task.get(task, []), key=lambda x: (float(x["realtime"]), int(x["id"])))
        if not pool:
            continue
        if len(pool) <= per_task:
            chosen.extend(pool)
        else:
            # Tertile-stratified sampling by query timestamp (model-blind).
            bins = [pool[i * len(pool) // 3 : (i + 1) * len(pool) // 3] for i in range(3)]
            bins = [b for b in bins if b]
            base_k, rem = divmod(per_task, len(bins))
            for idx, b in enumerate(bins):
                k = min(len(b), base_k + (1 if idx < rem else 0))
                chosen.extend(sorted(rng.sample(b, k), key=lambda x: int(x["id"])))

    return _package_episodes(
        chosen,
        durations=durations,
        videos_dir=videos_dir,
        stage="stage1_swa_align",
        delays_fn=lambda _r, _dur: [0.0],
        prompt_style=prompt_style,
        strict_audit_tiers=strict_audit_tiers,
        extra_meta={"per_task": per_task, "seed": seed},
    )


def build_stage2_table1_manifest(
    annotations: Sequence[Mapping[str, Any]],
    durations: Mapping[str, float],
    videos_dir: Path,
    *,
    tasks: Sequence[str] = ALL_SUPPORTED_TASKS,
    max_questions: int | None = None,
    seed: int = 0,
    prompt_style: str = "official",
    strict_audit_tiers: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Build official Delta=0 Table 1 manifest (all available backward+realtime tasks or stratified cap)."""
    allowed = set(tasks)
    pool = [
        r
        for r in annotations
        if str(r.get("task", "")) in allowed
        and str(r.get("video", "")) in durations
        and math.isfinite(float(r["realtime"]))
        and float(r["realtime"]) >= 0
    ]
    pool.sort(key=lambda x: (str(x["video"]), float(x["realtime"]), int(x["id"])))

    if max_questions is not None and len(pool) > max_questions:
        # Proportional task allocation (largest remainder), deterministic seeded sample.
        by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
        for r in pool:
            by_task[str(r["task"])].append(r)
        raw_alloc = {t: max_questions * len(v) / len(pool) for t, v in by_task.items()}
        alloc = {t: math.floor(val) for t, val in raw_alloc.items()}
        rem = max_questions - sum(alloc.values())
        for t in sorted(by_task, key=lambda k: (-(raw_alloc[k] - alloc[k]), k))[:rem]:
            alloc[t] += 1
        rng = random.Random(seed)
        chosen: list[Mapping[str, Any]] = []
        for t in sorted(by_task):
            ordered = sorted(by_task[t], key=lambda x: (float(x["realtime"]), int(x["id"])))
            chosen.extend(sorted(rng.sample(ordered, alloc[t]), key=lambda x: int(x["id"])))
        pool = chosen

    return _package_episodes(
        pool,
        durations=durations,
        videos_dir=videos_dir,
        stage="stage2_table1_d0",
        delays_fn=lambda _r, _dur: [0.0],
        prompt_style=prompt_style,
        strict_audit_tiers=strict_audit_tiers,
        extra_meta={"max_questions": max_questions, "seed": seed, "tasks": sorted(allowed)},
    )


def build_stage3_fig3_manifest(
    annotations: Sequence[Mapping[str, Any]],
    durations: Mapping[str, float],
    videos_dir: Path,
    *,
    min_intersection_delay_seconds: float = 300.0,
    candidate_delays_seconds: Sequence[float] = (0.0, 300.0, 600.0, 900.0),
    prompt_style: str = "official",
    strict_audit_tiers: Mapping[int, str] | None = None,
) -> dict[str, Any]:
    """Build Paper Appendix C.1 Fig. 3 backward-tracing delayed-query manifest.

    Includes every official backward-tracing (EPM, ASI, HLD) question satisfying
    ``t_0 + min_intersection_delay_seconds <= L``, and schedules each question at EVERY
    ``d in candidate_delays_seconds`` where ``t_0 + d <= L`` so a single pass over the
    0..5m videos simultaneously yields exact strict intersections for 0..5m, 0..10m, and 0..15m!
    """
    delays_sorted = sorted(float(d) for d in candidate_delays_seconds)
    if 0.0 not in delays_sorted:
        delays_sorted = [0.0] + delays_sorted

    eligible: list[Mapping[str, Any]] = []
    skipped_short = 0
    for r in annotations:
        if str(r.get("task", "")) not in BACKWARD_TASKS:
            continue
        vid = str(r.get("video", ""))
        if vid not in durations:
            continue
        dur = float(durations[vid])
        t0 = float(r["realtime"])
        if t0 + min_intersection_delay_seconds <= dur + 1e-6:
            eligible.append(r)
        else:
            skipped_short += 1

    def _delays_for_row(r: Mapping[str, Any], dur: float) -> list[float]:
        t0 = float(r["realtime"])
        return [d for d in delays_sorted if t0 + d <= dur + 1e-6]

    manifest = _package_episodes(
        eligible,
        durations=durations,
        videos_dir=videos_dir,
        stage="stage3_fig3_delay",
        delays_fn=_delays_for_row,
        prompt_style=prompt_style,
        strict_audit_tiers=strict_audit_tiers,
        extra_meta={
            "min_intersection_delay_seconds": float(min_intersection_delay_seconds),
            "candidate_delays_seconds": delays_sorted,
            "skipped_too_short": skipped_short,
        },
    )
    # Record exact intersection counts per delay horizon for full transparency.
    intersections: dict[str, dict[str, int]] = {}
    for d in delays_sorted:
        qs = [
            q
            for ep in manifest["episodes"]
            for q in ep["questions"]
            if d in q["delays_seconds"]
        ]
        vids = {
            ep["video_id"]
            for ep in manifest["episodes"]
            if any(d in q["delays_seconds"] for q in ep["questions"])
        }
        strict_qs = [q for q in qs if q.get("strict_audit_tier") == "strict_keep"]
        intersections[f"0_to_{d/60.0:g}m"] = {
            "max_delay_seconds": float(d),
            "raw_questions": len(qs),
            "raw_videos": len(vids),
            "strict_questions": len(strict_qs),
        }
    manifest["intersections"] = intersections
    return manifest


def _package_episodes(
    rows: Sequence[Mapping[str, Any]],
    *,
    durations: Mapping[str, float],
    videos_dir: Path,
    stage: str,
    delays_fn: Any,
    prompt_style: str,
    strict_audit_tiers: Mapping[int, str] | None,
    extra_meta: Mapping[str, Any],
) -> dict[str, Any]:
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        vid = str(r["video"])
        dur = float(durations[vid])
        delays = delays_fn(r, dur)
        tier = strict_audit_tiers.get(int(r["id"])) if strict_audit_tiers else None
        by_video[vid].append(
            _build_question_item(
                r,
                delays_seconds=delays,
                prompt_style=prompt_style,
                strict_tier=tier,
            )
        )

    episodes: list[dict[str, Any]] = []
    for vid in sorted(by_video):
        qs = sorted(by_video[vid], key=lambda q: (q["t0_seconds"], q["raw_id"]))
        episodes.append({
            "dataset": "ovo_bench",
            "video_id": vid,
            "video_duration_seconds": float(durations[vid]),
            "source": {
                "type": "video_file",
                "path": str(Path(videos_dir) / vid),
            },
            "questions": qs,
        })

    all_q = [q for ep in episodes for q in ep["questions"]]
    return {
        "stage": stage,
        "dataset": "ovo_bench",
        "prompt_style": prompt_style,
        "total_questions": len(all_q),
        "total_videos": len(episodes),
        "task_counts": dict(sorted(Counter(q["task"] for q in all_q).items())),
        "category_counts": dict(sorted(Counter(q["category"] for q in all_q).items())),
        **dict(extra_meta),
        "episodes": episodes,
    }


# ---------------------------------------------------------------------------
# Episode Evaluation (Profile-Aware Single-Pass & Sink-SWA Support)

def _make_swa_memory(
    backend: Any,
    budget: int,
    *,
    sink_tokens: int = 0,
) -> MemoryState:
    cfg = MemoryConfig(near_tokens=budget, prototypes=0)
    if sink_tokens > 0:
        return SinkSWAMemory(
            cfg,
            backend.num_layers,
            backend.num_kv_heads,
            backend.head_dim,
            feature_dim=0,
            sink_tokens=sink_tokens,
            device=backend.device,
            dtype=backend.dtype,
        )
    return MemoryState(
        cfg,
        backend.num_layers,
        backend.num_kv_heads,
        backend.head_dim,
        feature_dim=0,
        device=backend.device,
        dtype=backend.dtype,
    )


@torch.inference_mode()
def evaluate_episode_with_profile(
    backend: Any,
    episode: Mapping[str, Any],
    model_cfg: ExperimentConfig,
    memory_cfg: ProtoKVConfig,
    mode: str,
    profile: AlignmentProfile,
    *,
    alt_mass_bias_modes: Sequence[str] = (),
    capture_attention: bool = True,
    prepared_cache: dict[tuple[str, float, str], tuple[Any, dict[str, Any]]] | None = None,
    prefetched_frames: Mapping[tuple[str, float, str], tuple[list[Path], list[float], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Evaluate one OVO-Bench episode under a specific AlignmentProfile.

    - Supports modes: ``full_t0``, ``near`` (with optional ``profile.swa_sink_tokens``), ``protokv``.
    - Guarantees strict causality: no future frame ever enters a question's prefix.
    - When ``profile.raw_token_cap`` is None (constant-fps delayed streaming, e.g. Stage 3)
      or when the episode fits below ``raw_token_cap`` without downsampling, streams the
      entire episode in a SINGLE forward pass across all checkpoints.
    - When ``profile.sampling == 'qwen_video'`` and ``raw_token_cap`` would downsample a
      multi-question Delta=0 episode, evaluates each question on its exact causal prefix
      ``[0, t_0]`` so earlier questions are never affected by later timestamps!
    """
    if mode not in ("full_t0", "near", "protokv"):
        raise ValueError(f"Unsupported mode: {mode!r}")

    questions = list(episode["questions"])
    if not questions:
        raise ValueError(f"Episode {episode['video_id']} has no questions.")

    # Override prompt formatting according to profile.prompt_style (purely deterministic).
    styled_questions: list[dict[str, Any]] = []
    for q in questions:
        q_copy = dict(q)
        raw_rec = {
            "task": q["task"],
            "question": q["question"],
            "options": q["options"],
            "gt": ord(q["answer"]) - 65,
        }
        prompt, letter = format_ovo_prompt(raw_rec, prompt_style=profile.prompt_style)
        assert letter == q["answer"]
        q_copy["prompt"] = prompt
        q_copy["max_new_tokens"] = profile.max_new_tokens
        styled_questions.append(q_copy)

    is_delta0_only = all(
        all(math.isclose(float(d), 0.0, abs_tol=1e-9) for d in q["delays_seconds"])
        for q in styled_questions
    )
    video_path = Path(episode["source"]["path"])
    budget = memory_cfg.context_tokens

    # For Delta=0 under qwen_video + raw_token_cap with multiple distinct t0s, evaluate per-t0
    # group if the longest t0 might exceed raw_token_cap, guaranteeing zero retroactive downsampling.
    distinct_t0s = sorted({float(q["t0_seconds"]) for q in styled_questions})
    use_per_t0 = (
        is_delta0_only
        and profile.raw_token_cap is not None
        and len(distinct_t0s) > 1
        and (
            (max(distinct_t0s) * profile.fps > (profile.max_frames or 768))
            or (max(distinct_t0s) * profile.fps * 64 > profile.raw_token_cap)
        )
    )

    if use_per_t0:
        all_records: list[dict[str, Any]] = []
        total_encode = 0.0
        total_update = 0.0
        total_units = 0
        by_t0: dict[float, list[dict[str, Any]]] = defaultdict(list)
        for q in styled_questions:
            by_t0[float(q["t0_seconds"])].append(q)
        for t0_val in distinct_t0s:
            sub_ep = {**episode, "questions": by_t0[t0_val]}
            sub_res = _run_single_pass_episode(
                backend,
                sub_ep,
                video_path,
                model_cfg,
                memory_cfg,
                mode,
                profile,
                budget=budget,
                alt_mass_bias_modes=alt_mass_bias_modes,
                capture_attention=capture_attention,
                prepared_cache=prepared_cache,
                prefetched_frames=prefetched_frames,
            )
            all_records.extend(sub_res["records"])
            total_encode += float(sub_res["total_encode_seconds"])
            total_update += float(sub_res["total_memory_update_seconds"])
            total_units += int(sub_res["streamed_units"])
        return {
            "dataset": "ovo_bench",
            "video_id": episode["video_id"],
            "mode": mode,
            "profile": asdict(profile),
            "budget_tokens": budget,
            "streamed_units": total_units,
            "total_encode_seconds": total_encode,
            "total_memory_update_seconds": total_update,
            "total_ingestion_seconds": total_encode + total_update,
            "per_t0_isolated": True,
            "records": all_records,
        }

    return _run_single_pass_episode(
        backend,
        {**episode, "questions": styled_questions},
        video_path,
        model_cfg,
        memory_cfg,
        mode,
        profile,
        budget=budget,
        alt_mass_bias_modes=alt_mass_bias_modes,
        capture_attention=capture_attention,
        prepared_cache=prepared_cache,
        prefetched_frames=prefetched_frames,
    )


@torch.inference_mode()
def _run_single_pass_episode(
    backend: Any,
    episode: Mapping[str, Any],
    video_path: Path,
    model_cfg: ExperimentConfig,
    memory_cfg: ProtoKVConfig,
    mode: str,
    profile: AlignmentProfile,
    *,
    budget: int,
    alt_mass_bias_modes: Sequence[str],
    capture_attention: bool,
    prepared_cache: dict[tuple[str, float, str], tuple[Any, dict[str, Any]]] | None = None,
    prefetched_frames: Mapping[tuple[str, float, str], tuple[list[Path], list[float], dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    questions = episode["questions"]
    only_zero = mode == "full_t0"
    if only_zero:
        max_stream_seconds = max(float(q["t0_seconds"]) for q in questions)
    else:
        max_stream_seconds = max(
            float(q["t0_seconds"]) + max(float(d) for d in q["delays_seconds"])
            for q in questions
        )

    gc.collect()
    if backend.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(backend.device)

    safe_vid = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(episode["video_id"]))
    cache_key = (str(video_path), round(float(max_stream_seconds), 4), profile.name)
    with tempfile.TemporaryDirectory(prefix=f"runner-{safe_vid}-") as tmp:
        if prepared_cache is not None and cache_key in prepared_cache:
            prepared, extraction_meta = prepared_cache[cache_key]
        else:
            if prefetched_frames is not None and cache_key in prefetched_frames:
                paths, timestamps, extraction_meta = prefetched_frames[cache_key]
            else:
                allow_clamp = profile.sampling == "qwen_video"
                paths, timestamps, extraction_meta = extract_frames(
                    video_path,
                    Path(tmp) / "frames",
                    max_stream_seconds,
                    fps=profile.fps,
                    max_frames=profile.max_frames,
                    allow_query_after_end=allow_clamp,
                    sampling=profile.sampling,
                )
            if any(t > max_stream_seconds + 1e-6 for t in timestamps):
                raise RuntimeError("Causal extraction leaked a future frame!")

            raw_cap = (
                int(profile.raw_token_cap)
                if profile.raw_token_cap is not None
                else max(500_000, len(paths) * 512)
            )
            sample_fps = float(extraction_meta.get("sample_fps", profile.fps))
            prepared = backend.prepare_video(
                paths,
                timestamps,
                min_pixels=profile.min_pixels,
                max_pixels=profile.max_pixels,
                raw_token_cap=raw_cap,
                sample_fps=sample_fps,
            )
            if profile.raw_token_cap is None and prepared.metadata["used_frames"] != len(paths):
                raise RuntimeError("Constant-fps streaming unexpectedly downsampled frames.")
            if prepared_cache is not None:
                prepared_cache[cache_key] = (prepared, extraction_meta)

        temporal_patch = int(backend.model.config.vision_config.temporal_patch_size)
        schedule, unit_end_times = map_checkpoints_to_units(
            prepared, questions, temporal_patch_size=temporal_patch, only_zero_delay=only_zero
        )
        max_needed_unit = max(schedule.keys())

        cursor = backend.start_video(prepared)
        if mode == "protokv":
            memory: Any = InstrumentedProtoKVMemory(
                memory_cfg,
                backend.num_layers,
                backend.num_kv_heads,
                backend.head_dim,
                device=backend.device,
                dtype=backend.dtype,
            )
            effective_budget = budget
        elif mode == "near":
            memory = _make_swa_memory(backend, budget, sink_tokens=profile.swa_sink_tokens)
            effective_budget = budget
        else:  # full_t0
            full_cap = (max_needed_unit + 1) * prepared.tokens_per_unit + 16
            memory = make_memory(backend, cursor, model_cfg, "full", full_capacity=full_cap)
            effective_budget = full_cap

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

            if (unit_idx + 1) % 100 == 0 or unit_idx == max_needed_unit:
                print(
                    f"[ovo] STREAM {profile.name} {episode['video_id']} {mode} "
                    f"unit={unit_idx + 1}/{max_needed_unit + 1} "
                    f"(t={unit_end_times[unit_idx]:.1f}s) elapsed={time.perf_counter() - t_start:.1f}s",
                    flush=True,
                )

            if unit_idx not in schedule:
                continue

            before_digest = state_digest(memory)
            before_stats = memory.stats()
            raw_keys, _, _ = memory.materialize_raw()
            query_visual_tokens = int(raw_keys.shape[2])
            del raw_keys
            if mode in ("near", "protokv") and query_visual_tokens > budget:
                raise RuntimeError(f"Budget violated: {query_visual_tokens} > {budget} for mode {mode}")

            prebuilt_cache = backend.build_cache(memory, cursor)
            storage_info = memory_storage_breakdown(memory, cursor)
            cur_max_pos_t = (
                memory.max_observed_pos_t()
                if isinstance(memory, InstrumentedProtoKVMemory)
                else (int(memory.near_positions[:, 0].max().item()) if memory.num_near > 0 else -1)
            )
            mem_diag = (
                memory.diagnostic_summary(cursor)
                if isinstance(memory, InstrumentedProtoKVMemory)
                else {
                    "near_tokens": int(memory.num_near),
                    "ingested_tokens": int(memory.ingested_tokens),
                    "dropped_tokens": int(memory.dropped_tokens),
                    "sink_tokens": int(getattr(memory, "sink_tokens", 0)),
                    "storage_breakdown": storage_info,
                }
            )
            cuda_peak = (
                int(torch.cuda.max_memory_allocated(backend.device))
                if backend.device.type == "cuda"
                else None
            )

            for q, delay_sec, tq in schedule[unit_idx]:
                sid = str(q["sample_id"])
                is_t0 = math.isclose(delay_sec, 0.0, abs_tol=1e-9)
                if is_t0:
                    t0_max_pos_t[sid] = cur_max_pos_t
                    if isinstance(memory, InstrumentedProtoKVMemory):
                        t0_snapshots[sid] = memory.snapshot_far_state()

                snap = t0_snapshots.get(sid)
                ref_pos_t = t0_max_pos_t.get(sid, cur_max_pos_t)
                drift = (
                    memory.compare_to_snapshot(snap)
                    if (isinstance(memory, InstrumentedProtoKVMemory) and snap is not None and not is_t0)
                    else None
                )
                near_pre_t0_frac = (
                    float((memory.near_positions[:, 0] <= ref_pos_t).float().mean().item())
                    if memory.num_near > 0
                    else 0.0
                )

                choices = q.get("choices")
                q_max_new = int(q.get("max_new_tokens", profile.max_new_tokens))
                eval_res = evaluate_question_diagnosed(
                    backend,
                    memory,
                    cursor,
                    q["prompt"],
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
                    eval_res["prediction"],
                    q["answer"],
                    q["scoring"],
                    choices=choices,
                    choice_prediction=eval_res["choice_prediction"],
                )
                anomaly = classify_generation_anomaly(
                    eval_res["prediction"],
                    q["scoring"],
                    parsed_answer=scored.get("parsed_answer"),
                    lead_parsed_answer=scored.get("lead_parsed_answer"),
                    nll=eval_res.get("nll"),
                )

                alt_results: dict[str, Any] = {}
                if mode == "protokv" and alt_mass_bias_modes:
                    for alt_bias in alt_mass_bias_modes:
                        if alt_bias == memory_cfg.mass_bias_mode:
                            continue
                        alt_ev = evaluate_question_diagnosed(
                            backend,
                            memory,
                            cursor,
                            q["prompt"],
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
                            alt_ev["prediction"],
                            q["answer"],
                            q["scoring"],
                            choices=choices,
                            choice_prediction=alt_ev["choice_prediction"],
                        )
                        alt_anom = classify_generation_anomaly(
                            alt_ev["prediction"],
                            q["scoring"],
                            parsed_answer=alt_sc.get("parsed_answer"),
                            lead_parsed_answer=alt_sc.get("lead_parsed_answer"),
                            nll=alt_ev.get("nll"),
                        )
                        alt_results[alt_bias] = {**alt_ev, **alt_sc, "generation_anomaly": alt_anom}

                records.append({
                    "dataset": "ovo_bench",
                    "video_id": episode["video_id"],
                    "sample_id": sid,
                    "task": q["task"],
                    "category": q.get("category", category_for(q["task"])),
                    "question_type_group": q["question_type_group"],
                    "strict_audit_tier": q.get("strict_audit_tier"),
                    "mode": mode,
                    "profile_name": profile.name,
                    "budget_tokens": budget,
                    "effective_budget_tokens": effective_budget,
                    "swa_sink_tokens": profile.swa_sink_tokens if mode == "near" else 0,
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
                    "ingestion_seconds_to_checkpoint": encode_sec + update_sec,
                    "memory_update_seconds_to_checkpoint": update_sec,
                    "memory_diagnostics": mem_diag,
                    "drift_from_t0": drift,
                    "generation_anomaly": anomaly,
                    **eval_res,
                    **scored,
                    "alt_mass_bias_results": alt_results,
                })

            del prebuilt_cache
            if state_digest(memory) != before_digest or memory.stats() != before_stats:
                raise RuntimeError("Read-only QA checkpoint mutated persistent memory state!")

        return {
            "dataset": "ovo_bench",
            "video_id": episode["video_id"],
            "mode": mode,
            "profile": asdict(profile),
            "budget_tokens": budget,
            "effective_budget_tokens": effective_budget,
            "streamed_units": int(max_needed_unit + 1),
            "tokens_per_unit": int(prepared.tokens_per_unit),
            "total_encode_seconds": encode_sec,
            "total_memory_update_seconds": update_sec,
            "total_ingestion_seconds": encode_sec + update_sec,
            "extraction": extraction_meta,
            "prepared_metadata": {
                k: v
                for k, v in prepared.metadata.items()
                if k not in ("selected_frame_indices", "sampled_timestamps_seconds")
            },
            "model_config": asdict(model_cfg),
            "memory_config": asdict(memory_cfg),
            "records": records,
        }


def expand_checkpoint_records(payload: Mapping[str, Any], *, stage: str, arm: str) -> list[dict[str, Any]]:
    """Expand one per-video checkpoint JSON into flat records, separating unmodified baseline from diagnostics."""
    flat: list[dict[str, Any]] = []
    raw_records = list(payload.get("records", []))
    raw_dup_info = inspect_record_duplicates(raw_records)
    if raw_dup_info["conflicting_duplicate_count"] > 0:
        raise ValueError(
            f"[run_ovo] Conflicting duplicate raw record(s) in checkpoint: "
            f"{list(raw_dup_info['conflicts'].items())[:5]}"
        )
    for r in raw_records:
        base = dict(r)
        base["stage"] = stage
        base["arm"] = arm
        mode = str(base["mode"])
        if mode == "protokv":
            base["eval_mode"] = "protokv_log_mass"
            base["is_unmodified_paper_baseline"] = True
            base["is_query_only_override"] = False
            base["query_mass_bias_mode"] = "log_mass"
        elif mode == "near":
            base["eval_mode"] = "swa"
            base["is_unmodified_paper_baseline"] = True
            base["is_query_only_override"] = False
            base["query_mass_bias_mode"] = None
        else:
            base["eval_mode"] = mode
            base["is_unmodified_paper_baseline"] = True
            base["is_query_only_override"] = False
            base["query_mass_bias_mode"] = None
        alts = base.pop("alt_mass_bias_results", None) or {}
        flat.append(base)
        for alt_bias, alt_data in sorted(alts.items()):
            clone = dict(base)
            clone["mode"] = f"{mode}_{alt_bias}"
            clone["eval_mode"] = f"protokv_{alt_bias}"
            clone["is_unmodified_paper_baseline"] = False
            clone["is_query_only_override"] = True
            clone["query_mass_bias_mode"] = alt_bias
            for k, v in alt_data.items():
                clone[k] = v
            flat.append(clone)
    return flat


# ---------------------------------------------------------------------------
# Statistical Analysis (10k Video-Cluster Bootstrap, McNemar, Cluster Sign-Flip)

def video_cluster_bootstrap_single(
    values_by_video: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, float | int | None]:
    """Compute mean and 10k video-cluster bootstrap 95% CI."""
    videos = sorted(values_by_video.keys())
    all_vals = [v for vid in videos for v in values_by_video[vid]]
    if not all_vals:
        return {"mean": None, "ci95_low": None, "ci95_high": None, "n_videos": 0, "count": 0}
    mean_val = float(sum(all_vals) / len(all_vals))
    if len(videos) < 2:
        return {
            "mean": mean_val,
            "ci95_low": None,
            "ci95_high": None,
            "n_videos": len(videos),
            "count": len(all_vals),
        }
    rng = np.random.default_rng(seed)
    sums = np.array([sum(values_by_video[v]) for v in videos], dtype=np.float64)
    cnts = np.array([len(values_by_video[v]) for v in videos], dtype=np.float64)
    idx = rng.integers(0, len(videos), size=(n_boot, len(videos)))
    boot_means = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": mean_val,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "n_videos": len(videos),
        "count": len(all_vals),
    }


def video_cluster_paired_stats(
    recs_a: Mapping[str, Mapping[str, Any]],
    recs_b: Mapping[str, Mapping[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Paired accuracy & NLL comparison (A - B) with 10k video-cluster 95% CI, McNemar & sign-flip p."""
    common = sorted(set(recs_a.keys()) & set(recs_b.keys()))
    if not common:
        return {"count": 0, "n_videos": 0}

    diffs_by_vid: dict[str, list[float]] = defaultdict(list)
    nll_diffs_by_vid: dict[str, list[float]] = defaultdict(list)
    a_wins = 0
    b_wins = 0
    for sid in common:
        ra, rb = recs_a[sid], recs_b[sid]
        vid = str(ra["video_id"])
        oa = bool(ra["official_correct"])
        ob = bool(rb["official_correct"])
        diffs_by_vid[vid].append((1.0 if oa else 0.0) - (1.0 if ob else 0.0))
        if oa and not ob:
            a_wins += 1
        elif ob and not oa:
            b_wins += 1
        na, nb = ra.get("nll"), rb.get("nll")
        if na is not None and nb is not None and math.isfinite(float(na)) and math.isfinite(float(nb)):
            nll_diffs_by_vid[vid].append(float(na) - float(nb))

    videos = sorted(diffs_by_vid.keys())
    n_v = len(videos)
    sums = np.array([sum(diffs_by_vid[v]) for v in videos], dtype=np.float64)
    cnts = np.array([len(diffs_by_vid[v]) for v in videos], dtype=np.float64)
    obs_diff = float(sums.sum() / cnts.sum())

    ci_lo: float | None = None
    ci_hi: float | None = None
    cluster_p: float | None = None
    if n_v >= 2:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_v, size=(n_boot, n_v))
        boot_diffs = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
        lo_v, hi_v = np.percentile(boot_diffs, [2.5, 97.5])
        ci_lo, ci_hi = float(lo_v), float(hi_v)

        # Two-sided paired video-cluster sign-flip permutation test
        signs = rng.choice([-1.0, 1.0], size=(n_boot, n_v))
        perm_diffs = (signs * sums[None, :]).sum(axis=1) / cnts.sum()
        cluster_p = float((np.sum(np.abs(perm_diffs) >= abs(obs_diff) - 1e-12) + 1) / (n_boot + 1))

    nll_boot = (
        video_cluster_bootstrap_single(nll_diffs_by_vid, n_boot=n_boot, seed=seed + 1)
        if nll_diffs_by_vid
        else {}
    )
    return {
        "count": len(common),
        "n_videos": n_v,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "delta_acc_pp": obs_diff * 100.0,
        "delta_acc_ci95_low_pp": (ci_lo * 100.0) if ci_lo is not None else None,
        "delta_acc_ci95_high_pp": (ci_hi * 100.0) if ci_hi is not None else None,
        "mcnemar_p": _exact_mcnemar_p(a_wins, b_wins),
        "cluster_signflip_p": cluster_p,
        "delta_nll": nll_boot.get("mean"),
        "delta_nll_ci95_low": nll_boot.get("ci95_low"),
        "delta_nll_ci95_high": nll_boot.get("ci95_high"),
    }


def summarize_records_group(
    records: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Summarize accuracy, macro accuracies, NLL, anomalies, near_pre_t0_share, and memory stats."""
    if not records:
        return {"count": 0, "n_videos": 0}
    by_vid_off: dict[str, list[float]] = defaultdict(list)
    by_vid_str: dict[str, list[float]] = defaultdict(list)
    by_task: dict[str, list[bool]] = defaultdict(list)
    by_cat: dict[str, list[bool]] = defaultdict(list)
    nlls: list[float] = []
    pre_t0: list[float] = []
    mem_mib: list[float] = []
    vram_gib: list[float] = []
    surv: list[float] = []
    ovr: list[float] = []
    anomalies = 0

    for r in records:
        vid = str(r["video_id"])
        off = bool(r["official_correct"])
        st = bool(r["strict_correct"])
        by_vid_off[vid].append(1.0 if off else 0.0)
        by_vid_str[vid].append(1.0 if st else 0.0)
        by_task[str(r["task"])].append(off)
        by_cat[str(r.get("category", category_for(str(r["task"]))))].append(off)
        if r.get("nll") is not None and math.isfinite(float(r["nll"])):
            nlls.append(float(r["nll"]))
        if r.get("near_pre_t0_token_frac") is not None:
            pre_t0.append(float(r["near_pre_t0_token_frac"]))
        if r.get("persistent_memory_bytes"):
            mem_mib.append(float(r["persistent_memory_bytes"]) / (1024 ** 2))
        if r.get("cuda_peak_allocated_bytes"):
            vram_gib.append(float(r["cuda_peak_allocated_bytes"]) / (1024 ** 3))
        an = r.get("generation_anomaly")
        if isinstance(an, dict) and an.get("is_anomalous"):
            anomalies += 1
        dr = r.get("drift_from_t0") or {}
        if dr.get("surviving_same_gen_frac") is not None:
            surv.append(float(dr["surviving_same_gen_frac"]))
        if dr.get("surviving_anchor_overwritten_post_t0_frac") is not None:
            ovr.append(float(dr["surviving_anchor_overwritten_post_t0_frac"]))

    off_boot = video_cluster_bootstrap_single(by_vid_off, n_boot=n_boot, seed=2026)
    str_boot = video_cluster_bootstrap_single(by_vid_str, n_boot=n_boot, seed=2027)
    task_accs = {t: float(sum(v) / len(v)) for t, v in sorted(by_task.items())}
    cat_accs = {c: float(sum(v) / len(v)) for c, v in sorted(by_cat.items())}
    macro_task = float(sum(task_accs.values()) / len(task_accs)) if task_accs else None
    bw_task_accs = [task_accs[t] for t in BACKWARD_TASKS if t in task_accs]
    rt_task_accs = [task_accs[t] for t in REALTIME_TASKS if t in task_accs]
    bw_macro = float(sum(bw_task_accs) / len(bw_task_accs)) if bw_task_accs else None
    rt_macro = float(sum(rt_task_accs) / len(rt_task_accs)) if rt_task_accs else None
    cat_macros = [x for x in (bw_macro, rt_macro) if x is not None]
    macro_cat = float(sum(cat_macros) / len(cat_macros)) if cat_macros else None

    return {
        "count": len(records),
        "n_videos": len(by_vid_off),
        "official_accuracy": off_boot["mean"],
        "official_ci95_low": off_boot["ci95_low"],
        "official_ci95_high": off_boot["ci95_high"],
        "strict_accuracy": str_boot["mean"],
        "macro_task_accuracy": macro_task,
        "macro_category_accuracy": macro_cat,
        "backward_macro_accuracy": bw_macro,
        "realtime_macro_accuracy": rt_macro,
        "by_task_accuracy": task_accs,
        "by_category_accuracy": cat_accs,
        "mean_nll": float(sum(nlls) / len(nlls)) if nlls else None,
        "anomaly_count": anomalies,
        "mean_near_pre_t0_share": float(sum(pre_t0) / len(pre_t0)) if pre_t0 else None,
        "max_persistent_mib": max(mem_mib) if mem_mib else None,
        "max_peak_vram_gib": max(vram_gib) if vram_gib else None,
        "mean_surv_frac": float(sum(surv) / len(surv)) if surv else None,
        "mean_ovr_frac": float(sum(ovr) / len(ovr)) if ovr else None,
    }


def render_ovo_visuals(summary: Mapping[str, Any], out_dir: Path) -> dict[str, Path]:
    """Render styled summary table PNGs and Fig. 3 delay curve chart."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from attention_prototype.plot_table import render_styled_table_png

    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    artifacts: dict[str, Path] = {}

    # 1. Master Summary Styled Table (Stage 1 + Stage 2 + Stage 3)
    cols = [
        "Stage / Split",
        "Method / Arm",
        "N (V)",
        "Acc (%)",
        "95% CI (%)",
        "d vs SWA",
        "p (clus)",
        "vs Paper",
        "NLL",
        "Anom.",
        "Pre-t0",
    ]
    widths = [1.75, 2.00, 0.80, 0.72, 1.25, 0.88, 0.76, 0.88, 0.68, 0.55, 0.70]
    aligns = ["left", "left", "center", "right", "center", "right", "right", "right", "right", "right", "right"]
    rows: list[list[str]] = []
    styles: dict[tuple[int, int], str] = {}
    breaks: set[int] = set()

    def _fmt_pct(v: float | None) -> str:
        return f"{v * 100.0:.1f}%" if v is not None else "—"

    def _fmt_ci(lo: float | None, hi: float | None) -> str:
        return f"[{lo * 100.0:.1f}, {hi * 100.0:.1f}]" if (lo is not None and hi is not None) else "—"

    def _fmt_p(p: float | None) -> str:
        if p is None:
            return "—"
        return f"{p:.4f}" if p < 0.01 else f"{p:.3f}"

    for sec_idx, sec_key in enumerate(("stage1_rows", "stage2_rows", "stage3_rows")):
        sec_rows = summary.get(sec_key) or []
        if not sec_rows:
            continue
        if rows:
            breaks.add(len(rows))
        for item in sec_rows:
            r_idx = len(rows)
            d_swa = item.get("delta_vs_swa_pp")
            p_clus = item.get("cluster_p_vs_swa")
            d_pap = item.get("delta_vs_paper_pp")
            nll = item.get("mean_nll")
            pre = item.get("mean_near_pre_t0_share")
            rows.append([
                str(item["split_label"]),
                str(item["method_label"]),
                f"{item['count']} ({item['n_videos']})",
                _fmt_pct(item.get("official_accuracy")),
                _fmt_ci(item.get("official_ci95_low"), item.get("official_ci95_high")),
                f"{d_swa:+.1f} pt" if d_swa is not None else "ref",
                _fmt_p(p_clus),
                f"{d_pap:+.1f} pt" if d_pap is not None else "—",
                f"{nll:.3f}" if nll is not None else "—",
                str(item.get("anomaly_count", 0)),
                _fmt_pct(pre),
            ])
            if item.get("is_ref"):
                styles[(r_idx, 1)] = "ref"
            elif d_swa is not None:
                if p_clus is not None and p_clus < 0.05:
                    styles[(r_idx, 5)] = "good" if d_swa > 0 else "bad"
                elif abs(d_swa) >= 3.0:
                    styles[(r_idx, 5)] = "warn"

    if rows:
        tbl_png = fig_dir / "ovo_table.png"
        render_styled_table_png(
            out_path=tbl_png,
            title="OVO-Bench Pure Paper Reproduction (Table 1 Delta=0 & Fig. 3 Backward-Tracing)",
            subtitle="Qwen2.5-VL-7B, |M|=4k. Unmodified Paper ProtoKV (W=1000, K=375, S=8, PQ, log_mass) vs SWA. 10k video-cluster 95% CI.",
            columns=cols,
            rows=rows,
            col_widths=widths,
            col_aligns=aligns,
            cell_styles=styles,
            group_breaks=breaks,
            show_legend=True,
        )
        artifacts["ovo_table_png"] = tbl_png

    # 2. Fig. 3 Delay Curves Chart (Observed vs Paper Fig. 3 reference)
    s3_curves = summary.get("stage3_delay_curves") or {}
    if s3_curves:
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=180)
        ax.plot(
            PAPER_FIG3_REF["delays_min"],
            PAPER_FIG3_REF["swa_approx_pct"],
            color="#94a3b8",
            linestyle=":",
            marker="x",
            linewidth=1.6,
            label="Paper Fig. 3 SWA (approx.)",
        )
        ax.plot(
            PAPER_FIG3_REF["delays_min"],
            PAPER_FIG3_REF["protokv_approx_pct"],
            color="#fca5a5",
            linestyle=":",
            marker="x",
            linewidth=1.6,
            label="Paper Fig. 3 ProtoKV (approx.)",
        )
        style_map = {
            "swa": ("#334155", "--", "o", "Observed SWA 4k"),
            "protokv_log_mass": ("#dc2626", "-", "s", "Unmodified Paper ProtoKV (log_mass)"),
            "protokv_split_log_mass": ("#2563eb", "-.", "^", "Diag: ProtoKV (split_log_mass)"),
            "protokv_zero": ("#16a34a", "-.", "D", "Diag: ProtoKV (zero mass bias)"),
        }
        for em, pts in s3_curves.items():
            if em not in style_map or not pts:
                continue
            col, ls, mk, lbl = style_map[em]
            xs = [p["delay_minutes"] for p in pts]
            ys = [p["official_accuracy"] * 100.0 for p in pts]
            ax.plot(xs, ys, color=col, linestyle=ls, marker=mk, linewidth=2.0, markersize=6.0, label=lbl)
        ax.set_title("OVO-Bench Backward-Tracing Delay Sweep (|M|=4k): Observed vs Paper Fig. 3")
        ax.set_xlabel("Query Delay Delta (minutes)")
        ax.set_ylabel("Official Accuracy (%)")
        ax.set_ylim(0, 85)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.0, loc="best")
        fig.tight_layout()
        dc_png = fig_dir / "ovo_fig3_delay_curves.png"
        fig.savefig(dc_png, dpi=180)
        plt.close(fig)
        artifacts["ovo_fig3_delay_curves_png"] = dc_png

    return artifacts


# ---------------------------------------------------------------------------
# Runner Execution Helpers (Checkpointed GPU Execution)

def _identity_hash(
    manifest_path: Path,
    stage: str,
    arm: str,
    mode: str,
    profile: AlignmentProfile,
    model_cfg: ExperimentConfig,
    memory_cfg: ProtoKVConfig,
    alt_modes: Sequence[str],
    *,
    episodes: Sequence[Mapping[str, Any]] | None = None,
) -> str:
    tok_meta = (
        compute_effective_max_new_tokens(
            episodes,
            base_default=model_cfg.max_new_tokens,
            override=profile.max_new_tokens,
        )
        if episodes is not None
        else {"base_default_max_new_tokens": int(model_cfg.max_new_tokens), "effective_max_new_tokens_values": [int(profile.max_new_tokens)]}
    )
    _, digest = compute_run_identity(
        runner="run_ovo",
        stage=stage,
        arm=arm,
        mode=mode,
        manifest_path_or_dict=manifest_path,
        episodes=episodes,
        only_zero_delay=(mode == "full_t0"),
        model_config=model_cfg,
        memory_config=memory_cfg,
        seed=model_cfg.seed,
        fps=profile.fps,
        preprocessing_mode=f"{profile.sampling}__cap{profile.raw_token_cap}",
        raw_token_cap=profile.raw_token_cap,
        resolution={"min_pixels": profile.min_pixels, "max_pixels": profile.max_pixels},
        budget_tokens=memory_cfg.context_tokens,
        prompt_style=profile.prompt_style,
        base_max_new_tokens=tok_meta["base_default_max_new_tokens"],
        effective_max_new_tokens=tok_meta["effective_max_new_tokens_values"],
        alt_mass_bias_modes=list(alt_modes) if mode == "protokv" else [],
        extra_code_paths=[Path(__file__)],
        extra={
            "profile": asdict(profile),
            "swa_sink_tokens": profile.swa_sink_tokens if mode == "near" else 0,
        },
    )
    return digest


def run_manifest_arm(
    backend: Any,
    manifest_path: Path,
    *,
    stage: str,
    arm: str,
    modes: Sequence[str],
    profile: AlignmentProfile,
    output_dir: Path,
    config_path: Path | None = None,
    device: str | None = None,
    cache_dir: str | None = None,
    alt_mass_bias_modes: Sequence[str] = DEFAULT_ALT_MASS_BIAS_MODES,
    capture_attention: bool = True,
    max_videos: int | None = None,
) -> Path:
    """Execute one (stage, arm) manifest across requested modes with per-video atomic checkpoints."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    model_cfg, mem_cfg = load_frozen_paper_config(
        config_path, device=device, cache_dir=cache_dir, profile=profile
    )
    episodes = list(manifest["episodes"])
    if max_videos is not None:
        episodes = episodes[:max_videos]

    arm_dir = Path(output_dir) / stage / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    id_hashes = {
        m: _identity_hash(
            manifest_path, stage, arm, m, profile, model_cfg, mem_cfg, alt_mass_bias_modes,
            episodes=episodes,
        )
        for m in modes
    }

    import shutil

    def _prefetch_episode(ep: Mapping[str, Any]) -> tuple[Path | None, dict[tuple[str, float, str], tuple[list[Path], list[float], dict[str, Any]]]]:
        qs = ep["questions"]
        is_d0 = all(all(math.isclose(float(d), 0.0, abs_tol=1e-9) for d in q["delays_seconds"]) for q in qs)
        distinct_t0s = sorted({float(q["t0_seconds"]) for q in qs})
        use_per_t0 = (
            is_d0
            and profile.raw_token_cap is not None
            and len(distinct_t0s) > 1
            and (
                (max(distinct_t0s) * profile.fps > (profile.max_frames or 768))
                or (max(distinct_t0s) * profile.fps * 64 > profile.raw_token_cap)
            )
        )
        if use_per_t0:
            return None, {}
        max_s = max(float(q["t0_seconds"]) + max(float(d) for d in q["delays_seconds"]) for q in qs)
        vpath = Path(ep["source"]["path"])
        tmp_dir = Path(tempfile.mkdtemp(prefix="runner-pf-"))
        try:
            paths, ts, meta = extract_frames(
                vpath,
                tmp_dir / "frames",
                max_s,
                fps=profile.fps,
                max_frames=profile.max_frames,
                allow_query_after_end=(profile.sampling == "qwen_video"),
                sampling=profile.sampling,
            )
            key = (str(vpath), round(float(max_s), 4), profile.name)
            return tmp_dir, {key: (paths, ts, meta)}
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

    pending_eps: list[tuple[int, dict[str, Any], list[str]]] = []
    for ep_idx, ep in enumerate(episodes, start=1):
        vid = str(ep["video_id"])
        safe_vid = re.sub(r"[^A-Za-z0-9_.-]+", "_", vid)
        todo: list[str] = []
        for mode in modes:
            rec_dir = arm_dir / mode / "video_records"
            rec_dir.mkdir(parents=True, exist_ok=True)
            target = rec_dir / f"{safe_vid}__{mode}.json"
            if target.exists():
                validate_checkpoint_for_resume(
                    target,
                    id_hashes[mode],
                    expected_video_id=vid,
                    expected_mode=mode,
                )
            else:
                todo.append(mode)
        if todo:
            pending_eps.append((ep_idx, ep, todo))

    t_start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as pf_exec:
        inflight: dict[int, Future[Any]] = {}

        def _submit_pf(p_idx: int) -> None:
            if p_idx < len(pending_eps) and p_idx not in inflight:
                inflight[p_idx] = pf_exec.submit(_prefetch_episode, pending_eps[p_idx][1])

        for init_i in range(min(2, len(pending_eps))):
            _submit_pf(init_i)

        for p_idx, (ep_idx, ep, todo_modes) in enumerate(pending_eps):
            _submit_pf(p_idx + 2)
            vid = str(ep["video_id"])
            safe_vid = re.sub(r"[^A-Za-z0-9_.-]+", "_", vid)
            pf_dir: Path | None = None
            pf_map: dict[tuple[str, float, str], tuple[list[Path], list[float], dict[str, Any]]] = {}
            prepared_cache: dict[tuple[str, float, str], tuple[Any, dict[str, Any]]] = {}
            try:
                pf_dir, pf_map = inflight.pop(p_idx).result()
                for mode in todo_modes:
                    rec_dir = arm_dir / mode / "video_records"
                    target = rec_dir / f"{safe_vid}__{mode}.json"
                    t_m = time.perf_counter()
                    res = evaluate_episode_with_profile(
                        backend,
                        ep,
                        model_cfg,
                        mem_cfg,
                        mode,
                        profile,
                        alt_mass_bias_modes=alt_mass_bias_modes if mode == "protokv" else (),
                        capture_attention=capture_attention,
                        prepared_cache=prepared_cache,
                        prefetched_frames=pf_map,
                    )
                    write_checkpoint_atomic(
                        target,
                        {
                            "stage": stage,
                            "arm": arm,
                            **res,
                        },
                        identity_sha256=id_hashes[mode],
                    )
                    dt = time.perf_counter() - t_m
                    print(
                        f"[ovo] DONE {stage}/{arm} [{ep_idx}/{len(episodes)}] {vid} {mode} "
                        f"in {dt:.1f}s (total={(time.perf_counter()-t_start)/60:.1f}m)",
                        flush=True,
                    )
            finally:
                prepared_cache.clear()
                if pf_dir is not None:
                    shutil.rmtree(pf_dir, ignore_errors=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    # Consolidate arm records strictly from expected active episodes (never blindly glob).
    all_flat: list[dict[str, Any]] = []
    for mode in modes:
        rec_dir = arm_dir / mode / "video_records"
        expected_files = {
            f"{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(ep['video_id']))}__{mode}.json"
            for ep in episodes
        }
        disk_files = {p.name for p in rec_dir.glob("*.json")}
        unexpected = sorted(disk_files - expected_files)
        missing = sorted(expected_files - disk_files)
        if unexpected:
            raise ValueError(f"[run_ovo] Unexpected/stale checkpoint files in {rec_dir}: {unexpected[:5]}")
        if missing:
            raise ValueError(f"[run_ovo] Missing expected checkpoint files in {rec_dir}: {missing[:5]}")
        for fname in sorted(expected_files):
            payload = validate_checkpoint_for_resume(
                rec_dir / fname,
                id_hashes[mode],
                expected_mode=mode,
            )
            assert payload is not None
            all_flat.extend(expand_checkpoint_records(payload, stage=stage, arm=arm))

    diag_map = (
        {"protokv": [f"protokv_{b}" for b in alt_mass_bias_modes if b != mem_cfg.mass_bias_mode]}
        if ("protokv" in modes and alt_mass_bias_modes)
        else {}
    )
    expected_keys = build_expected_plan(
        manifest["episodes"],
        modes=modes,
        zero_delay_only_modes=("full_t0",),
        diagnostic_modes_by_base=diag_map,
        max_videos=max_videos,
    )
    completeness = verify_plan_completeness(
        all_flat,
        expected_keys,
        strict=True,
        context=f"run_ovo:{stage}/{arm}",
    )

    out_jsonl = arm_dir / "records.jsonl"
    tmp_jsonl = out_jsonl.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as fh:
        for row in all_flat:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(out_jsonl)
    append_launch_provenance(
        arm_dir / "arm_meta.json",
        {
            "stage": stage,
            "arm": arm,
            "modes": list(modes),
            "max_videos": int(max_videos) if max_videos is not None else None,
            "active_video_ids": [str(ep["video_id"]) for ep in episodes],
            "identity_sha256_by_mode": id_hashes,
            "completeness": completeness,
            "profile": asdict(profile),
            "manifest_path": str(manifest_path),
            "total_records": len(all_flat),
            "wall_seconds": round(time.perf_counter() - t_start, 2),
            "environment": environment(),
        },
    )
    return out_jsonl


# ---------------------------------------------------------------------------
# Analysis Pipeline

def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _validate_ovo_arm_records(arm_dir: Path, recs: Sequence[Mapping[str, Any]], *, stage_label: str) -> None:
    """Reject duplicate records and missing planned modes recorded in arm_meta.json."""
    dup_info = inspect_record_duplicates(recs, mode_field="eval_mode")
    if dup_info["duplicate_count"] > 0:
        raise ValueError(
            f"[run_ovo:{stage_label}/{arm_dir.name}] Duplicate record(s) detected "
            f"(duplicates={dup_info['duplicate_count']}, conflicts={dup_info['conflicting_duplicate_count']}): "
            f"{list(dup_info['duplicates'].items())[:5]}"
        )
    meta_path = arm_dir / "arm_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        planned_modes = meta.get("modes")
        if isinstance(planned_modes, list) and planned_modes:
            mode_to_eval = {"near": "swa", "protokv": "protokv_log_mass"}
            expected_eval_modes = {mode_to_eval.get(str(m), str(m)) for m in planned_modes}
            present_eval_modes = {str(r["eval_mode"]) for r in recs}
            missing_eval = sorted(expected_eval_modes - present_eval_modes)
            if missing_eval:
                raise ValueError(
                    f"[run_ovo:{stage_label}/{arm_dir.name}] Missing planned eval_modes from arm_meta.json: "
                    f"{missing_eval}"
                )


def analyze_output_dir(
    output_dir: Path,
    *,
    n_boot: int = 10000,
) -> dict[str, Any]:
    """Consolidate Stage 1, 2, 3 records and compute CIs, paired p-values, and Paper comparisons."""
    out_dir = Path(output_dir)
    stage1_rows: list[dict[str, Any]] = []
    stage2_rows: list[dict[str, Any]] = []
    stage3_rows: list[dict[str, Any]] = []
    stage3_curves: dict[str, list[dict[str, Any]]] = defaultdict(list)

    # --- Stage 1: Alignment arms ---
    s1_dir = out_dir / "stage1_swa_align"
    if s1_dir.exists():
        for arm_dir in sorted(p for p in s1_dir.iterdir() if p.is_dir() and (p / "records.jsonl").is_file()):
            arm = arm_dir.name
            recs = _load_jsonl(arm_dir / "records.jsonl")
            _validate_ovo_arm_records(arm_dir, recs, stage_label="stage1_swa_align")
            by_em: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in recs:
                by_em[str(r["eval_mode"])].append(r)
            swa_map = {str(r["sample_id"]): r for r in by_em.get("swa", [])}
            for em in sorted(by_em):
                st = summarize_records_group(by_em[em], n_boot=n_boot)
                paired = (
                    video_cluster_paired_stats(
                        {str(r["sample_id"]): r for r in by_em[em]}, swa_map, n_boot=n_boot
                    )
                    if (em != "swa" and swa_map)
                    else {}
                )
                acc_pct = st["official_accuracy"] * 100.0 if st.get("official_accuracy") is not None else None
                d_pap = (acc_pct - PAPER_TABLE1_REF["swa_acc_pct"]) if (acc_pct is not None and em == "swa") else None
                stage1_rows.append({
                    "stage": "stage1_swa_align",
                    "split_label": f"S1 Align ({arm})",
                    "method_label": f"{em}",
                    "eval_mode": em,
                    "is_ref": em == "swa",
                    "is_unmodified_paper_baseline": True,
                    **st,
                    "delta_vs_swa_pp": paired.get("delta_acc_pp"),
                    "mcnemar_p_vs_swa": paired.get("mcnemar_p"),
                    "cluster_p_vs_swa": paired.get("cluster_signflip_p"),
                    "delta_vs_paper_pp": d_pap,
                })

    # --- Stage 2: Table 1 Delta=0 ---
    s2_dir = out_dir / "stage2_table1_d0"
    if s2_dir.exists():
        for arm_dir in sorted(p for p in s2_dir.iterdir() if p.is_dir() and (p / "records.jsonl").is_file()):
            recs = _load_jsonl(arm_dir / "records.jsonl")
            _validate_ovo_arm_records(arm_dir, recs, stage_label="stage2_table1_d0")
            by_em = defaultdict(list)
            for r in recs:
                by_em[str(r["eval_mode"])].append(r)
            swa_map = {str(r["sample_id"]): r for r in by_em.get("swa", [])}
            order = ["swa", "protokv_log_mass", "protokv_split_log_mass", "protokv_zero", "full_t0"]
            for em in [m for m in order if m in by_em] + [m for m in sorted(by_em) if m not in order]:
                st = summarize_records_group(by_em[em], n_boot=n_boot)
                paired = (
                    video_cluster_paired_stats(
                        {str(r["sample_id"]): r for r in by_em[em]}, swa_map, n_boot=n_boot
                    )
                    if (em != "swa" and swa_map)
                    else {}
                )
                acc_pct = st["official_accuracy"] * 100.0 if st.get("official_accuracy") is not None else None
                ref_pct = PAPER_TABLE1_REF["swa_acc_pct"] if em == "swa" else (
                    PAPER_TABLE1_REF["protokv_acc_pct"] if em == "protokv_log_mass" else None
                )
                d_pap = (acc_pct - ref_pct) if (acc_pct is not None and ref_pct is not None) else None
                lbl_map = {
                    "swa": "SWA 4k (ref)",
                    "protokv_log_mass": "Unmodified Paper ProtoKV (log_mass)",
                    "protokv_split_log_mass": "Diag: ProtoKV (split_log_mass)",
                    "protokv_zero": "Diag: ProtoKV (zero bias)",
                    "full_t0": "Full KV (Delta=0)",
                }
                stage2_rows.append({
                    "stage": "stage2_table1_d0",
                    "split_label": "S2 Table 1 (Delta=0)",
                    "method_label": lbl_map.get(em, em),
                    "eval_mode": em,
                    "is_ref": em == "swa",
                    "is_unmodified_paper_baseline": em in ("swa", "protokv_log_mass", "full_t0"),
                    **st,
                    "delta_vs_swa_pp": paired.get("delta_acc_pp"),
                    "mcnemar_p_vs_swa": paired.get("mcnemar_p"),
                    "cluster_p_vs_swa": paired.get("cluster_signflip_p"),
                    "delta_vs_paper_pp": d_pap,
                })

    # --- Stage 3: Fig. 3 Backward-Tracing Delay Sweep ---
    s3_dir = out_dir / "stage3_fig3_delay"
    if s3_dir.exists():
        for arm_dir in sorted(p for p in s3_dir.iterdir() if p.is_dir() and (p / "records.jsonl").is_file()):
            recs = _load_jsonl(arm_dir / "records.jsonl")
            _validate_ovo_arm_records(arm_dir, recs, stage_label="stage3_fig3_delay")
            delays = sorted({float(r["delay_seconds"]) for r in recs})
            by_em_delay: dict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
            for r in recs:
                by_em_delay[(str(r["eval_mode"]), float(r["delay_seconds"]))].append(r)

            ems = sorted({str(r["eval_mode"]) for r in recs})
            order = ["swa", "protokv_log_mass", "protokv_split_log_mass", "protokv_zero"]
            ordered_ems = [m for m in order if m in ems] + [m for m in ems if m not in order]
            for d in delays:
                swa_map = {str(r["sample_id"]): r for r in by_em_delay.get(("swa", d), [])}
                for em in ordered_ems:
                    grp = by_em_delay.get((em, d), [])
                    if not grp:
                        continue
                    st = summarize_records_group(grp, n_boot=n_boot)
                    stage3_curves[em].append({
                        "delay_seconds": d,
                        "delay_minutes": d / 60.0,
                        "count": st["count"],
                        "n_videos": st["n_videos"],
                        "official_accuracy": st["official_accuracy"],
                    })
                    paired = (
                        video_cluster_paired_stats(
                            {str(r["sample_id"]): r for r in grp}, swa_map, n_boot=n_boot
                        )
                        if (em != "swa" and swa_map)
                        else {}
                    )
                    lbl_map = {
                        "swa": "SWA 4k (ref)",
                        "protokv_log_mass": "Unmodified Paper ProtoKV (log_mass)",
                        "protokv_split_log_mass": "Diag: ProtoKV (split_log_mass)",
                        "protokv_zero": "Diag: ProtoKV (zero bias)",
                    }
                    stage3_rows.append({
                        "stage": "stage3_fig3_delay",
                        "split_label": f"S3 Fig. 3 @{d/60.0:g}m (raw)",
                        "method_label": lbl_map.get(em, em),
                        "eval_mode": em,
                        "delay_seconds": d,
                        "is_ref": em == "swa",
                        "is_unmodified_paper_baseline": em in ("swa", "protokv_log_mass"),
                        **st,
                        "delta_vs_swa_pp": paired.get("delta_acc_pp"),
                        "mcnemar_p_vs_swa": paired.get("mcnemar_p"),
                        "cluster_p_vs_swa": paired.get("cluster_signflip_p"),
                        "delta_vs_paper_pp": None,
                    })

    summary = {

        "paper_table1_ref": PAPER_TABLE1_REF,
        "paper_fig3_ref": PAPER_FIG3_REF,
        "stage1_rows": stage1_rows,
        "stage2_rows": stage2_rows,
        "stage3_rows": stage3_rows,
        "stage3_delay_curves": dict(stage3_curves),
    }
    atomic_json(out_dir / "analysis_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# CLI

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify-data", help="Audit OVO-Bench annotations, video durations, and delay horizons")
    p_ver.add_argument("--annotations", type=Path, required=True)
    p_ver.add_argument("--videos-dir", type=Path, required=True)
    p_ver.add_argument("--durations", type=Path, default=None)
    p_ver.add_argument("--cache-durations-out", type=Path, default=None)
    p_ver.add_argument("--strict-audit-json", type=Path, default=None)
    p_ver.add_argument("--output", type=Path, default=None)

    p_man = sub.add_parser("build-manifests", help="Build Stage 1, 2, 3 manifests from OVO-Bench annotations")
    p_man.add_argument("--annotations", type=Path, required=True)
    p_man.add_argument("--videos-dir", type=Path, required=True)
    p_man.add_argument("--durations", type=Path, required=True)
    p_man.add_argument("--output-dir", type=Path, required=True)
    p_man.add_argument("--strict-audit-json", type=Path, default=None)
    p_man.add_argument("--stage1-per-task", type=int, default=10)
    p_man.add_argument("--stage2-max-questions", type=int, default=None)
    p_man.add_argument("--seed", type=int, default=0)

    p_run = sub.add_parser("run-arm", help="Run a single (stage, arm) evaluation on GPU")
    p_run.add_argument("--stage", required=True, choices=("stage1_swa_align", "stage2_table1_d0", "stage3_fig3_delay"))
    p_run.add_argument("--arm", required=True)
    p_run.add_argument("--profile", required=True, choices=sorted(ALIGNMENT_PROFILES))
    p_run.add_argument("--manifest", type=Path, required=True)
    p_run.add_argument("--modes", nargs="+", required=True, choices=("full_t0", "near", "protokv"))
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--config", type=Path, default=None)
    p_run.add_argument("--device", default="cuda:0")
    p_run.add_argument("--cache-dir", default="models/hf")
    p_run.add_argument("--alt-mass-bias", nargs="*", default=list(DEFAULT_ALT_MASS_BIAS_MODES))
    p_run.add_argument("--no-attention", action="store_true")
    p_run.add_argument("--max-videos", type=int, default=None)
    # Optional CLI overrides so preprocessing values can be passed cleanly without code edits
    p_run.add_argument("--fps-override", type=float, default=None)
    p_run.add_argument("--min-pixels-override", type=int, default=None)
    p_run.add_argument("--max-pixels-override", type=int, default=None)
    p_run.add_argument("--raw-token-cap-override", type=int, default=None)
    p_run.add_argument("--sink-tokens-override", type=int, default=None)

    p_ana = sub.add_parser("analyze", help="Compute CIs/p-values, render tables and charts")
    p_ana.add_argument("--output-dir", type=Path, required=True)
    p_ana.add_argument("--n-boot", type=int, default=10000)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "verify-data":
        ann = json.loads(args.annotations.read_text(encoding="utf-8"))
        durs, missing = load_or_probe_durations(
            ann, args.videos_dir, durations_path=args.durations, cache_out=args.cache_durations_out
        )
        tiers = load_strict_audit_tiers(args.strict_audit_json)
        report = audit_ovo_dataset(ann, durs, strict_audit_tiers=tiers)
        report["missing_videos_count"] = len(missing)
        report["missing_videos_sample"] = missing[:20]
        if args.output is not None:
            atomic_json(args.output, report)
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if args.command == "build-manifests":
        ann = json.loads(args.annotations.read_text(encoding="utf-8"))
        durs = json.loads(args.durations.read_text(encoding="utf-8"))
        tiers = load_strict_audit_tiers(args.strict_audit_json)
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        m1 = build_stage1_alignment_manifest(
            ann, durs, args.videos_dir, per_task=args.stage1_per_task, seed=args.seed, strict_audit_tiers=tiers
        )
        m2 = build_stage2_table1_manifest(
            ann, durs, args.videos_dir, max_questions=args.stage2_max_questions, seed=args.seed, strict_audit_tiers=tiers
        )
        m3 = build_stage3_fig3_manifest(
            ann, durs, args.videos_dir, strict_audit_tiers=tiers
        )
        atomic_json(out / "stage1_swa_align.json", m1)
        atomic_json(out / "stage2_table1_d0.json", m2)
        atomic_json(out / "stage3_fig3_delay.json", m3)
        print(json.dumps({
            "stage1": {"questions": m1["total_questions"], "videos": m1["total_videos"], "tasks": m1["task_counts"]},
            "stage2": {"questions": m2["total_questions"], "videos": m2["total_videos"], "tasks": m2["task_counts"]},
            "stage3": {"questions": m3["total_questions"], "videos": m3["total_videos"], "intersections": m3["intersections"]},
        }, indent=2, ensure_ascii=False))
        return

    if args.command == "run-arm":
        from attention_prototype.video_backend import QwenVideoBackend

        prof = ALIGNMENT_PROFILES[args.profile]
        if args.fps_override is not None:
            prof = replace(prof, fps=args.fps_override)
        if args.min_pixels_override is not None:
            prof = replace(prof, min_pixels=args.min_pixels_override)
        if args.max_pixels_override is not None:
            prof = replace(prof, max_pixels=args.max_pixels_override)
        if args.raw_token_cap_override is not None:
            prof = replace(prof, raw_token_cap=None if args.raw_token_cap_override <= 0 else args.raw_token_cap_override)
        if args.sink_tokens_override is not None:
            prof = replace(prof, swa_sink_tokens=args.sink_tokens_override)

        model_cfg, _ = load_frozen_paper_config(
            args.config, device=args.device, cache_dir=args.cache_dir, profile=prof
        )
        torch.manual_seed(model_cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(model_cfg.seed)
        backend = QwenVideoBackend.from_pretrained(
            model_cfg.model_id,
            device=model_cfg.device,
            dtype=model_cfg.dtype,
            min_pixels=model_cfg.min_pixels,
            max_pixels=model_cfg.max_pixels,
            cache_dir=model_cfg.cache_dir,
            revision=model_cfg.revision,
        )
        out_jsonl = run_manifest_arm(
            backend,
            args.manifest,
            stage=args.stage,
            arm=args.arm,
            modes=args.modes,
            profile=prof,
            output_dir=args.output_dir,
            config_path=args.config,
            device=args.device,
            cache_dir=args.cache_dir,
            alt_mass_bias_modes=tuple(args.alt_mass_bias),
            capture_attention=not args.no_attention,
            max_videos=args.max_videos,
        )
        print(f"[ovo] Consolidated: {out_jsonl}")
        return

    if args.command == "analyze":
        summary = analyze_output_dir(args.output_dir, n_boot=args.n_boot)
        artifacts = render_ovo_visuals(summary, args.output_dir)
        out = {
            "summary_path": str(args.output_dir / "analysis_summary.json"),
            "artifacts": {k: str(v) for k, v in artifacts.items()},
        }
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
