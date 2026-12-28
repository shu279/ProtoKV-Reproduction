"""Evaluate LLaVA-OneVision and ablate individual components on RVS-Ego (Table 2)."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from attention_prototype.checkpoint_guardrails import (
    append_launch_provenance,
    build_expected_plan,
    compute_effective_max_new_tokens,
    compute_run_identity,
    is_valid_sha256_hex,
    validate_checkpoint_for_resume,
    verify_plan_completeness,
    write_checkpoint_atomic,
)
from attention_prototype.delayed_query_eval import (
    _exact_mcnemar_p,
    _flatten_records_with_alt,
    _mean_or_none,
    map_checkpoints_to_units,
    prepare_episode_frames,
    score_prediction,
)
from attention_prototype.experiment import ExperimentConfig, make_memory, synchronize
from attention_prototype.llava_ov_backend import (
    DEFAULT_LLAVA_OV_MODEL_ID,
    DEFAULT_LLAVA_OV_RAW_TOKEN_CAP,
    LlavaOnevisionVideoBackend,
)
from attention_prototype.protokv import ProtoKVConfig
from attention_prototype.protokv_diagnostics import (
    FarStateSnapshot,
    InstrumentedProtoKVMemory,
    evaluate_question_diagnosed,
    memory_storage_breakdown,
)
from attention_prototype.runtime import (
    atomic_json,
    classify_generation_anomaly,
    state_digest,
)

EXPECTED_MODEL_ID = DEFAULT_LLAVA_OV_MODEL_ID
ALT_MASS_BIAS_MODES: tuple[str, ...] = ("split_log_mass", "zero")

BENCHMARK_SPECS: dict[str, dict[str, Any]] = {
    "ovo_59q": {
        "dataset": "ovo_bench",
        "subset_protocol": "strict_keep",
        "budget_label": "4k",
        "budget_tokens": 4000,
        "near_tokens": 1000,
        "prototypes": 375,
        "pseudo_tokens": 8,
        "fps": 0.5,
        "raw_token_cap": DEFAULT_LLAVA_OV_RAW_TOKEN_CAP,
        "delays_seconds": [0.0, 60.0, 150.0, 300.0],
        "ticks_minutes": [0, 1, 2.5, 5],
        "expected_questions": 59,
        "expected_videos": 45,
        "default_arms": ("swa", "protokv_full", "full_t0"),
        "title": "OVO-Bench 4k (LLaVA-OV-7B, 0.5 fps, 196 tok/f)",
    },
    "rvs_ego_36q": {
        "dataset": "rvs_ego",
        "subset_protocol": "strict_keep",
        "budget_label": "24k",
        "budget_tokens": 24000,
        "near_tokens": 6000,
        "prototypes": 2250,
        "pseudo_tokens": 8,
        "fps": 0.5,
        "raw_token_cap": DEFAULT_LLAVA_OV_RAW_TOKEN_CAP,
        "delays_seconds": [0.0, 300.0, 600.0, 1200.0, 1800.0],
        "ticks_minutes": [0, 5, 10, 20, 30],
        "expected_questions": 36,
        "expected_videos": 7,
        "default_arms": ("swa", "protokv_full", "no_residual", "no_mass_bias", "no_continuity"),
        "title": "RVS-Ego 24k Table 2 (LLaVA-OV-7B, 0.5 fps, 196 tok/f)",
    },
}

ARM_SPECS: dict[str, dict[str, Any]] = {
    "swa": {
        "mode": "near",
        "memory_overrides": {},
        "mass_bias_override": None,
        "alt_mass_bias_modes": (),
        "label": "SWA (Near Only)",
        "table2_role": "SWA (near only)",
        "description": "Sliding-window recent-only baseline matching total |M| context budget.",
    },
    "protokv_full": {
        "mode": "protokv",
        "memory_overrides": {},
        "mass_bias_override": None,
        "alt_mass_bias_modes": ALT_MASS_BIAS_MODES,
        "label": "ProtoKV (Full, Paper Default)",
        "table2_role": "ProtoKV (full)",
        "description": "Unmodified Paper ProtoKV (PQ beam residuals, lambda_sp=0.1, b_k=log m_k).",
    },
    "no_residual": {
        "mode": "protokv",
        "memory_overrides": {"residual_mode": "zero"},
        "mass_bias_override": None,
        "alt_mass_bias_modes": ALT_MASS_BIAS_MODES,
        "label": "ProtoKV w/o Residual (zero)",
        "table2_role": "w/o residual",
        "description": "Paper Table 2 ablation removing PQ residual decoding (residual_mode='zero').",
    },
    "no_mass_bias": {
        "mode": "protokv",
        "memory_overrides": {},
        "mass_bias_override": "zero",
        "alt_mass_bias_modes": (),
        "label": "ProtoKV w/o Mass Bias (b_k=0)",
        "table2_role": "w/o mass bias",
        "description": "Paper Table 2 ablation setting b_k=0 during both ingestion and readout (inactive=-inf).",
    },
    "no_continuity": {
        "mode": "protokv",
        "memory_overrides": {"spatial_weight": 0.0},
        "mass_bias_override": None,
        "alt_mass_bias_modes": ALT_MASS_BIAS_MODES,
        "label": "ProtoKV w/o Continuity (lambda_sp=0)",
        "table2_role": "w/o continuity",
        "description": "Paper Table 2 ablation removing 2D spatial Mahalanobis continuity (spatial_weight=0.0).",
    },
    "full_t0": {
        "mode": "full_t0",
        "memory_overrides": {},
        "mass_bias_override": None,
        "alt_mass_bias_modes": (),
        "label": "Full KV (Delta=0 Oracle)",
        "table2_role": "Full KV (0m oracle)",
        "description": "Uncompressed exact KV cache evaluated at Delta=0 only.",
    },
}

MODE_DISPLAY_LABELS: dict[str, str] = {
    "swa": "SWA (Near Only)",
    "protokv_full": "ProtoKV (Full, log_mass)",
    "protokv_full_split_log_mass": "ProtoKV (Full, RO split_log_mass)",
    "protokv_full_zero": "ProtoKV (Full, RO b_k=0)",
    "no_residual": "w/o Residual (log_mass)",
    "no_residual_split_log_mass": "w/o Residual (RO split_log_mass)",
    "no_residual_zero": "w/o Residual (RO b_k=0)",
    "no_mass_bias": "w/o Mass Bias (b_k=0)",
    "no_continuity": "w/o Continuity (lambda_sp=0)",
    "no_continuity_split_log_mass": "w/o Continuity (RO split_log_mass)",
    "no_continuity_zero": "w/o Continuity (RO b_k=0)",
    "full_t0": "Full KV (Delta=0 Oracle)",
}


def build_protokv_config(benchmark: str, arm: str) -> ProtoKVConfig:
    """Return exact unmodified Paper ProtoKVConfig for (benchmark, arm)."""
    if benchmark not in BENCHMARK_SPECS:
        raise ValueError(f"Unknown benchmark {benchmark!r}; expected one of {sorted(BENCHMARK_SPECS)}")
    if arm not in ARM_SPECS:
        raise ValueError(f"Unknown arm {arm!r}; expected one of {sorted(ARM_SPECS)}")
    spec = BENCHMARK_SPECS[benchmark]
    base = ProtoKVConfig(
        near_tokens=int(spec["near_tokens"]),
        prototypes=int(spec["prototypes"]),
        pseudo_tokens=int(spec["pseudo_tokens"]),
        maintenance_unit="step",
        reseed_on_merge=False,
        ingest_mode="protokv",
        mass_bias_mode="log_mass",
        anchor_mode="latest_absorbed",
        idle_threshold=120,
        decay_rate=0.05,
        seed=0,
    )
    cfg = replace(base, **ARM_SPECS[arm]["memory_overrides"])
    if cfg.context_tokens != int(spec["budget_tokens"]):
        raise RuntimeError(
            f"Budget mismatch for {benchmark}/{arm}: {cfg.context_tokens} != {spec['budget_tokens']}"
        )
    return cfg


def build_model_config(
    benchmark: str,
    *,
    model_id: str = EXPECTED_MODEL_ID,
    device: str = "cuda:0",
    dtype: str = "bfloat16",
    max_new_tokens: int = 32,
    cache_dir: str | None = None,
) -> ExperimentConfig:
    spec = BENCHMARK_SPECS[benchmark]
    return ExperimentConfig(
        model_id=model_id,
        revision=None,
        cache_dir=cache_dir,
        device=device,
        dtype=dtype,
        near_tokens=int(spec["budget_tokens"]),
        prototypes=int(spec["prototypes"]),
        max_new_tokens=int(max_new_tokens),
        repetition_penalty=1.0,
        seed=0,
    )


def rewrite_manifest_data_root(
    manifest: Mapping[str, Any],
    data_root: Path | None,
) -> dict[str, Any]:
    """Remap episode source paths to a local/VM ``data_root`` when provided."""
    out = json.loads(json.dumps(manifest))
    if data_root is None:
        return out
    root = Path(data_root)
    for ep in out.get("episodes", []):
        src = ep.get("source", {})
        for key in ("path", "primary_path", "tail_path"):
            raw = src.get(key)
            if not raw:
                continue
            p = Path(raw)
            if p.exists():
                continue
            parts = p.parts
            if "data" in parts:
                rel = Path(*parts[parts.index("data") + 1:])
                candidate = root / rel
                if candidate.exists():
                    src[key] = str(candidate)
                    continue
            # Direct dataset-subfolder fallback (ovo/..., rvs_ego/...)
            for marker in ("ovo", "rvs_ego", "rvs_movie", "mlvu"):
                if marker in parts:
                    rel = Path(*parts[parts.index(marker):])
                    candidate = root / rel
                    if candidate.exists():
                        src[key] = str(candidate)
                        break
    return out


def safe_video_filename(video_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(video_id))


def _delay_key(delay_sec: float) -> str:
    return f"{float(delay_sec):g}"


def _git_head(repo_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


@torch.inference_mode()
def run_llava_video_eval(
    backend: LlavaOnevisionVideoBackend,
    episode: Mapping[str, Any],
    model_cfg: ExperimentConfig,
    memory_cfg: ProtoKVConfig,
    arm: str,
    *,
    benchmark: str,
    fps: float = 0.5,
    raw_token_cap: int = DEFAULT_LLAVA_OV_RAW_TOKEN_CAP,
    capture_attention: bool = True,
    max_new_tokens_override: int | None = None,
    delays_override: Sequence[float] | None = None,
    pre_prepared: tuple[Any, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Stream one video causally through LLaVA-OV-7B at 0.5 fps / 196 tok/frame."""
    if arm not in ARM_SPECS:
        raise ValueError(f"Unsupported arm: {arm!r}")
    arm_spec = ARM_SPECS[arm]
    mode = str(arm_spec["mode"])
    budget = int(memory_cfg.context_tokens)
    questions = [dict(q) for q in episode["questions"]]
    if not questions:
        raise ValueError(f"Episode {episode['video_id']} has no questions.")
    if delays_override is not None:
        allowed = [float(d) for d in delays_override]
        for q in questions:
            q["delays_seconds"] = [d for d in q["delays_seconds"] if any(math.isclose(float(d), a, abs_tol=1e-6) for a in allowed)]
        questions = [q for q in questions if q["delays_seconds"]]
        if not questions:
            raise ValueError(f"Episode {episode['video_id']} has no questions matching delays_override={allowed}.")

    only_zero = mode == "full_t0"
    if only_zero:
        max_stream_seconds = max(float(q["t0_seconds"]) for q in questions)
    else:
        max_stream_seconds = max(
            float(q["t0_seconds"]) + max(float(d) for d in q["delays_seconds"])
            for q in questions
        )

    prev_override = backend.mass_bias_override
    backend.mass_bias_override = arm_spec["mass_bias_override"]
    try:
        gc.collect()
        if backend.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(backend.device)

        safe_id = safe_video_filename(str(episode["video_id"]))
        with tempfile.TemporaryDirectory(prefix=f"llava-ov-{safe_id}-") as tmp:
            if pre_prepared is not None:
                prepared, extraction_meta = pre_prepared
            else:
                paths, timestamps, extraction_meta = prepare_episode_frames(
                    dict(episode), Path(tmp), max_stream_seconds=max_stream_seconds, fps=fps,
                )
                prepared = backend.prepare_video(
                    paths,
                    timestamps,
                    raw_token_cap=raw_token_cap,
                    sample_fps=fps,
                )
            schedule, unit_end_times = map_checkpoints_to_units(
                prepared,
                questions,
                temporal_patch_size=1,
                only_zero_delay=only_zero,
            )
            max_needed_unit = max(schedule.keys())

            cursor = backend.start_video(prepared)
            effective_budget = budget
            if mode == "protokv":
                memory: Any = InstrumentedProtoKVMemory(
                    memory_cfg,
                    backend.num_layers,
                    backend.num_kv_heads,
                    backend.head_dim,
                    device=backend.device,
                    dtype=backend.dtype,
                )
            elif mode == "near":
                near_cfg = replace(model_cfg, near_tokens=budget)
                memory = make_memory(backend, cursor, near_cfg, "near")
            else:  # full_t0
                full_cap = (max_needed_unit + 1) * prepared.tokens_per_unit + 16
                effective_budget = full_cap
                memory = make_memory(backend, cursor, model_cfg, "full", full_capacity=full_cap)

            encode_sec = 0.0
            update_sec = 0.0
            t0_snapshots: dict[str, FarStateSnapshot] = {}
            t0_max_pos_t: dict[str, int] = {}
            records: list[dict[str, Any]] = []
            max_new = model_cfg.max_new_tokens if max_new_tokens_override is None else int(max_new_tokens_override)
            alt_modes: tuple[str, ...] = tuple(arm_spec["alt_mass_bias_modes"])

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
                        f"LLAVA_STREAM {benchmark} {episode['video_id']} {arm} "
                        f"frame={unit_idx + 1}/{max_needed_unit + 1} "
                        f"(t={unit_end_times[unit_idx]:.1f}s) elapsed={time.perf_counter() - t_start:.1f}s",
                        flush=True,
                    )

                if unit_idx not in schedule:
                    continue

                # Strict budget & read-only state-digest invariants.
                before_digest = state_digest(memory)
                before_stats = memory.stats()
                raw_keys, _, _ = memory.materialize_raw()
                query_visual_tokens = int(raw_keys.shape[2])
                del raw_keys
                if mode in ("near", "protokv") and query_visual_tokens > budget:
                    raise RuntimeError(f"Budget violated: {query_visual_tokens} > {budget} for arm {arm}")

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
                        "storage_breakdown": storage_info,
                    }
                )
                cuda_peak = (
                    int(torch.cuda.max_memory_allocated(backend.device))
                    if backend.device.type == "cuda" else None
                )

                for q, delay_sec, tq in schedule[unit_idx]:
                    if unit_end_times[unit_idx] > tq + 1e-6:
                        raise RuntimeError(
                            f"Future leak detected for {q['sample_id']}: unit_end={unit_end_times[unit_idx]} > tq={tq}"
                        )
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
                        if memory.num_near > 0 else 0.0
                    )

                    choices = q.get("choices")
                    q_max_new = max(int(q.get("max_new_tokens", max_new)), max_new)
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
                    if mode == "protokv" and alt_modes:
                        for alt_bias in alt_modes:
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
                            alt_results[alt_bias] = {**alt_ev, **alt_sc, "anomaly": alt_anom}

                    records.append({
                        "benchmark": benchmark,
                        "dataset": episode["dataset"],
                        "video_id": episode["video_id"],
                        "sample_id": sid,
                        "task": q["task"],
                        "question_type_group": q.get("question_type_group", q["task"]),
                        "arm": arm,
                        "mode": arm,
                        "backbone": "llava-onevision-qwen2-7b-ov-hf",
                        "model_id": model_cfg.model_id,
                        "fps": float(fps),
                        "tokens_per_frame": int(prepared.tokens_per_unit),
                        "budget_tokens": budget,
                        "effective_budget_tokens": effective_budget,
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
                        "anomaly": anomaly,
                        **eval_res,
                        **scored,
                        "alt_mass_bias_results": alt_results,
                    })

                del prebuilt_cache
                if state_digest(memory) != before_digest or memory.stats() != before_stats:
                    raise RuntimeError("Read-only QA checkpoint mutated persistent memory state!")

            return {
                "benchmark": benchmark,
                "dataset": episode["dataset"],
                "video_id": episode["video_id"],
                "arm": arm,
                "mode": mode,
                "mass_bias_override": arm_spec["mass_bias_override"],
                "fps": float(fps),
                "tokens_per_frame": int(prepared.tokens_per_unit),
                "budget_tokens": budget,
                "effective_budget_tokens": effective_budget,
                "streamed_units": int(max_needed_unit + 1),
                "total_encode_seconds": encode_sec,
                "total_memory_update_seconds": update_sec,
                "total_ingestion_seconds": encode_sec + update_sec,
                "extraction": extraction_meta,
                "prepared_metadata": {
                    k: v for k, v in prepared.metadata.items()
                    if k not in ("selected_frame_indices", "sampled_timestamps_seconds")
                },
                "model_config": asdict(model_cfg),
                "memory_config": asdict(memory_cfg),
                "records": records,
            }
    finally:
        backend.mass_bias_override = prev_override


def video_cluster_bootstrap_and_signflip(
    pairs_by_video: Mapping[str, Sequence[tuple[bool, bool]]],
    *,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute 10k video-cluster bootstrap 95% CI and cluster sign-flip p-value."""
    videos = sorted(pairs_by_video.keys())
    v_count = len(videos)
    if v_count == 0:
        return {
            "n_videos": 0,
            "ci95_low_pp": None,
            "ci95_high_pp": None,
            "cluster_sign_flip_p": None,
            "sign_flip_exact": False,
        }
    if v_count == 1:
        return {
            "n_videos": 1,
            "ci95_low_pp": None,
            "ci95_high_pp": None,
            "cluster_sign_flip_p": 1.0,
            "sign_flip_exact": True,
        }

    cluster_diffs = [sum(int(a) - int(b) for a, b in pairs_by_video[v]) for v in videos]
    cluster_sizes = [len(pairs_by_video[v]) for v in videos]
    obs_diff = sum(cluster_diffs) / max(1, sum(cluster_sizes))

    rng = random.Random(seed)
    boot_diffs: list[float] = []
    for _ in range(n_boot):
        num = 0
        den = 0
        for _ in range(v_count):
            idx = rng.randrange(v_count)
            num += cluster_diffs[idx]
            den += cluster_sizes[idx]
        if den > 0:
            boot_diffs.append(100.0 * num / den)
    boot_diffs.sort()
    ci_lo = boot_diffs[int(0.025 * len(boot_diffs))]
    ci_hi = boot_diffs[min(len(boot_diffs) - 1, int(0.975 * len(boot_diffs)))]

    total_n = max(1, sum(cluster_sizes))
    abs_obs = abs(obs_diff)
    if v_count <= 16:
        exact = True
        extreme = 0
        total_perms = 1 << v_count
        for signs in itertools.product((-1, 1), repeat=v_count):
            val = abs(sum(s * d for s, d in zip(signs, cluster_diffs)) / total_n)
            if val >= abs_obs - 1e-12:
                extreme += 1
        p_val = float(extreme / total_perms)
    else:
        exact = False
        extreme = 0
        for _ in range(n_perm):
            val = abs(sum((1 if rng.getrandbits(1) else -1) * d for d in cluster_diffs) / total_n)
            if val >= abs_obs - 1e-12:
                extreme += 1
        p_val = float((extreme + 1) / (n_perm + 1))

    return {
        "n_videos": v_count,
        "ci95_low_pp": float(ci_lo),
        "ci95_high_pp": float(ci_hi),
        "cluster_sign_flip_p": p_val,
        "sign_flip_exact": exact,
    }


def _summarize_mode_delay(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    official = sum(bool(r["official_correct"]) for r in rows)
    strict = sum(bool(r["strict_correct"]) for r in rows)
    nll_choices = [r["nll_choice_correct"] for r in rows if r.get("nll_choice_correct") is not None]
    nlls = sorted(
        float(r["nll"]) for r in rows
        if r.get("nll") is not None and math.isfinite(float(r["nll"]))
    )
    anomalies = [r.get("anomaly") or {} for r in rows]
    anomaly_count = sum(bool(a.get("is_severe_anomaly")) for a in anomalies)
    format_anomaly_count = sum(bool(a.get("is_format_anomaly")) for a in anomalies)
    empty_count = sum(bool(a.get("is_empty")) for a in anomalies)
    unparseable_count = sum(bool(a.get("has_no_valid_choice")) for a in anomalies)
    nll_spike_count = sum(bool(a.get("is_nll_spike")) for a in anomalies)

    return {
        "count": n,
        "unique_videos": len({str(r["video_id"]) for r in rows}),
        "official_correct_count": official,
        "strict_correct_count": strict,
        "official_accuracy": float(official / n),
        "strict_accuracy": float(strict / n),
        "nll_choice_accuracy": (
            float(sum(bool(x) for x in nll_choices) / len(nll_choices)) if nll_choices else None
        ),
        "mean_nll": float(sum(nlls) / len(nlls)) if nlls else None,
        "median_nll": float(nlls[len(nlls) // 2]) if nlls else None,
        "anomaly_count": anomaly_count,
        "anomaly_rate": float(anomaly_count / n),
        "format_anomaly_count": format_anomaly_count,
        "empty_count": empty_count,
        "unparseable_count": unparseable_count,
        "nll_spike_count": nll_spike_count,
        "mean_raw_visual_tokens": _mean_or_none([r.get("raw_visual_tokens_at_checkpoint") for r in rows]),
        "mean_query_visual_tokens": _mean_or_none([r.get("query_visual_context_tokens") for r in rows]),
        "max_query_visual_tokens": max(int(r.get("query_visual_context_tokens", 0)) for r in rows),
        "max_persistent_memory_bytes": max(int(r.get("persistent_memory_bytes", 0)) for r in rows),
        "max_cuda_peak_allocated_bytes": max(
            (int(r["cuda_peak_allocated_bytes"]) for r in rows if r.get("cuda_peak_allocated_bytes") is not None),
            default=None,
        ),
        "mean_ingestion_seconds": _mean_or_none([r.get("ingestion_seconds_to_checkpoint") for r in rows]),
        "mean_ttft_seconds": _mean_or_none([r.get("ttft_seconds") for r in rows]),
        "mean_e2e_latency_seconds": _mean_or_none([r.get("e2e_latency_seconds") for r in rows]),
    }


def _paired_contrast(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    seed: int = 0,
) -> dict[str, Any] | None:
    map_a = {str(r["sample_id"]): r for r in rows_a}
    map_b = {str(r["sample_id"]): r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return None
    both_ok = a_only = b_only = both_bad = 0
    pairs_by_vid: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    nll_diffs: list[float] = []
    for sid in common:
        ra, rb = map_a[sid], map_b[sid]
        oa, ob = bool(ra["official_correct"]), bool(rb["official_correct"])
        pairs_by_vid[str(ra["video_id"])].append((oa, ob))
        if oa and ob:
            both_ok += 1
        elif oa and not ob:
            a_only += 1
        elif not oa and ob:
            b_only += 1
        else:
            both_bad += 1
        if ra.get("nll") is not None and rb.get("nll") is not None:
            nll_diffs.append(float(ra["nll"]) - float(rb["nll"]))
    acc_a = (both_ok + a_only) / len(common)
    acc_b = (both_ok + b_only) / len(common)
    cluster_stats = video_cluster_bootstrap_and_signflip(
        pairs_by_vid, n_boot=n_boot, n_perm=n_perm, seed=seed,
    )
    return {
        "paired_count": len(common),
        "mode_accuracy": float(acc_a),
        "baseline_accuracy": float(acc_b),
        "diff_accuracy_pp": float((acc_a - acc_b) * 100.0),
        "both_correct": both_ok,
        "mode_only_correct": a_only,
        "baseline_only_correct": b_only,
        "both_wrong": both_bad,
        "mcnemar_p_value": _exact_mcnemar_p(a_only, b_only),
        "mean_nll_diff": _mean_or_none(nll_diffs),
        **cluster_stats,
    }


_REQUIRED_INPUT_HASH_KEYS: tuple[str, ...] = (
    "input_ids_sha256",
    "position_ids_sha256",
    "pixel_values_sha256",
)


def verify_input_hash_parity(
    video_payloads_by_arm: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    expected_arms: Sequence[str] | None = None,
    expected_video_ids: Sequence[str] | None = None,
    strict: bool = True,
) -> dict[str, Any]:
    """Strictly confirm all non-``full_t0`` arms consumed bit-identical preprocessed video tensors,
    while auditing ``full_t0`` separately (same expected videos, valid 64-hex hashes, 0 duplicates).
    """
    errors: list[str] = []
    if not video_payloads_by_arm:
        errors.append("video_payloads_by_arm is empty.")

    present_arms = sorted(str(a) for a in video_payloads_by_arm.keys())
    if expected_arms is not None:
        exp_arm_set = {str(a) for a in expected_arms}
        missing_arms = sorted(exp_arm_set - set(present_arms))
        extra_arms = sorted(set(present_arms) - exp_arm_set)
        if missing_arms:
            errors.append(f"Missing expected arms: {missing_arms}")
        if extra_arms:
            errors.append(f"Unexpected extra arms: {extra_arms}")

    non_full_arms = sorted(a for a in present_arms if a != "full_t0")
    if not non_full_arms:
        errors.append("No non-full_t0 arms present for cross-arm input hash parity check.")

    hashes_by_video: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    duplicate_videos: dict[str, list[str]] = defaultdict(list)
    invalid_hashes: list[dict[str, Any]] = []
    vids_by_arm: dict[str, set[str]] = {}

    for arm in non_full_arms:
        payloads = video_payloads_by_arm.get(arm) or []
        seen: set[str] = set()
        for p in payloads:
            vid = str(p["video_id"])
            if vid in seen:
                duplicate_videos[arm].append(vid)
                continue
            seen.add(vid)
            meta = p.get("prepared_metadata") or {}
            hmap: dict[str, str] = {}
            for key in _REQUIRED_INPUT_HASH_KEYS:
                val = meta.get(key)
                if not is_valid_sha256_hex(val):
                    invalid_hashes.append({"arm": arm, "video_id": vid, "key": key, "value": val})
                    hmap[key] = "" if val is None else str(val)
                else:
                    hmap[key] = val
            hashes_by_video[vid][arm] = hmap
        vids_by_arm[arm] = seen

    if duplicate_videos:
        errors.append(f"Duplicate videos detected in non-full_t0 arms: {dict(duplicate_videos)}")
    if invalid_hashes:
        errors.append(f"Missing/invalid 64-hex input hashes ({len(invalid_hashes)}): {invalid_hashes[:5]}")

    if expected_video_ids is not None:
        target_videos = sorted({str(v) for v in expected_video_ids})
    else:
        target_videos = sorted(hashes_by_video.keys())

    if not target_videos:
        errors.append("Zero target videos available for input hash parity check.")

    target_set = set(target_videos)
    missing_videos_by_arm: dict[str, list[str]] = {}
    extra_videos_by_arm: dict[str, list[str]] = {}
    for arm in non_full_arms:
        got = vids_by_arm.get(arm, set())
        miss = sorted(target_set - got)
        ext = sorted(got - target_set)
        if miss:
            missing_videos_by_arm[arm] = miss
        if ext:
            extra_videos_by_arm[arm] = ext
    if missing_videos_by_arm:
        errors.append(f"Missing videos on arm(s): {missing_videos_by_arm}")
    if extra_videos_by_arm:
        errors.append(f"Unexpected extra videos on arm(s): {extra_videos_by_arm}")

    mismatches: list[dict[str, Any]] = []
    for vid in target_videos:
        arm_map = hashes_by_video.get(vid, {})
        if not arm_map:
            continue
        ref_arm = next(iter(sorted(arm_map.keys())))
        ref_hash = arm_map[ref_arm]
        for arm, h in sorted(arm_map.items()):
            if h != ref_hash:
                mismatches.append({"video_id": vid, "ref_arm": ref_arm, "arm": arm, "ref": ref_hash, "got": h})
    if mismatches:
        errors.append(f"Input hash mismatches across arms ({len(mismatches)}): {mismatches[:3]}")

    # Audit full_t0 separately (streams only to max(t0), so valid hashes need not equal delayed arms).
    full_t0_audit: dict[str, Any] = {
        "present": "full_t0" in video_payloads_by_arm,
        "checked_videos": 0,
        "valid_hashes": True,
        "missing_videos": [],
        "extra_videos": [],
        "duplicate_videos": [],
        "invalid_hashes": [],
    }
    if "full_t0" in video_payloads_by_arm:
        ft_seen: set[str] = set()
        ft_dups: list[str] = []
        ft_invalid: list[dict[str, Any]] = []
        for p in video_payloads_by_arm["full_t0"]:
            vid = str(p["video_id"])
            if vid in ft_seen:
                ft_dups.append(vid)
                continue
            ft_seen.add(vid)
            meta = p.get("prepared_metadata") or {}
            for key in _REQUIRED_INPUT_HASH_KEYS:
                val = meta.get(key)
                if not is_valid_sha256_hex(val):
                    ft_invalid.append({"arm": "full_t0", "video_id": vid, "key": key, "value": val})
        ft_missing = sorted(target_set - ft_seen)
        ft_extra = sorted(ft_seen - target_set)
        ft_ok = not (ft_dups or ft_invalid or ft_missing or ft_extra)
        full_t0_audit = {
            "present": True,
            "checked_videos": len(ft_seen),
            "valid_hashes": ft_ok,
            "missing_videos": ft_missing,
            "extra_videos": ft_extra,
            "duplicate_videos": ft_dups,
            "invalid_hashes": ft_invalid,
        }
        if not ft_ok:
            errors.append(
                f"full_t0 separate audit failed: missing={ft_missing}, extra={ft_extra}, "
                f"duplicates={ft_dups}, invalid_hashes={len(ft_invalid)}"
            )

    all_match = len(errors) == 0
    result = {
        "checked_videos": len(target_videos),
        "checked_arms": non_full_arms,
        "all_match": all_match,
        "mismatches": mismatches,
        "errors": errors,
        "full_t0_audit": full_t0_audit,
    }
    if strict and not all_match:
        raise ValueError("Input hash parity audit failed: " + "; ".join(errors))
    return result


def aggregate_benchmark_records(
    benchmark: str,
    raw_records: Sequence[Mapping[str, Any]],
    *,
    video_payloads_by_arm: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    expected_sample_ids: set[str] | None = None,
    expected_keys: set[tuple[str, float, str]] | None = None,
    expected_arms: Sequence[str] | None = None,
    expected_video_ids: Sequence[str] | None = None,
    strict: bool = True,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
) -> dict[str, Any]:
    """Aggregate all records (including read-only alt mass-bias modes) for one benchmark."""
    expanded = _flatten_records_with_alt([dict(r) for r in raw_records])
    if strict and not expanded:
        raise ValueError(f"[{benchmark}] No records available to aggregate.")
    if expected_keys is not None:
        verify_plan_completeness(
            expanded,
            expected_keys,
            strict=strict,
            context=f"run_llava:{benchmark}",
        )

    modes = sorted({str(r["mode"]) for r in expanded})
    delays = sorted({float(r["delay_seconds"]) for r in expanded})

    if strict and expected_arms is not None:
        missing_arms = sorted(set(str(a) for a in expected_arms) - set(modes))
        if missing_arms:
            raise ValueError(f"[{benchmark}] Missing expected arms in records: {missing_arms}")

    coverage_audit: dict[str, Any] = {}
    by_mode: dict[str, dict[str, Any]] = {}
    for m in modes:
        by_mode[m] = {}
        coverage_audit[m] = {}
        for d in delays:
            dk = _delay_key(d)
            part = [
                r for r in expanded
                if str(r["mode"]) == m and math.isclose(float(r["delay_seconds"]), d, abs_tol=1e-9)
            ]
            if not part:
                continue
            sids = [str(r["sample_id"]) for r in part]
            dups = len(sids) - len(set(sids))
            missing = sorted(expected_sample_ids - set(sids)) if expected_sample_ids is not None else []
            extra = sorted(set(sids) - expected_sample_ids) if expected_sample_ids is not None else []
            coverage_audit[m][dk] = {
                "count": len(sids),
                "unique_sample_ids": len(set(sids)),
                "duplicate_sample_ids": dups,
                "missing_sample_ids": missing,
                "extra_sample_ids": extra,
            }
            if dups > 0:
                raise RuntimeError(f"[{benchmark}] Duplicate sample_ids in {m}@{dk}s: {dups}")
            if strict and missing:
                raise ValueError(f"[{benchmark}] Missing {len(missing)} sample_ids in {m}@{dk}s: {missing[:5]}")
            if strict and extra:
                raise ValueError(f"[{benchmark}] Unexpected {len(extra)} sample_ids in {m}@{dk}s: {extra[:5]}")
            entry = _summarize_mode_delay(part)
            entry["delay_seconds"] = d
            entry["delay_minutes"] = d / 60.0
            entry["by_task"] = {
                task: _summarize_mode_delay([r for r in part if str(r["task"]) == task])
                for task in sorted({str(r["task"]) for r in part})
            }
            by_mode[m][dk] = entry

    paired_vs_swa: dict[str, dict[str, Any]] = {}
    paired_vs_protokv: dict[str, dict[str, Any]] = {}
    for m in modes:
        if m != "swa" and "swa" in modes:
            paired_vs_swa[m] = {}
            for d in delays:
                dk = _delay_key(d)
                ra = [r for r in expanded if str(r["mode"]) == m and math.isclose(float(r["delay_seconds"]), d, abs_tol=1e-9)]
                rb = [r for r in expanded if str(r["mode"]) == "swa" and math.isclose(float(r["delay_seconds"]), d, abs_tol=1e-9)]
                if ra and rb:
                    paired_vs_swa[m][dk] = _paired_contrast(ra, rb, n_boot=n_boot, n_perm=n_perm, seed=0)
        if m != "protokv_full" and "protokv_full" in modes:
            paired_vs_protokv[m] = {}
            for d in delays:
                dk = _delay_key(d)
                ra = [r for r in expanded if str(r["mode"]) == m and math.isclose(float(r["delay_seconds"]), d, abs_tol=1e-9)]
                rb = [r for r in expanded if str(r["mode"]) == "protokv_full" and math.isclose(float(r["delay_seconds"]), d, abs_tol=1e-9)]
                if ra and rb:
                    paired_vs_protokv[m][dk] = _paired_contrast(ra, rb, n_boot=n_boot, n_perm=n_perm, seed=0)

    input_hash_audit = (
        verify_input_hash_parity(
            video_payloads_by_arm,
            expected_arms=expected_arms,
            expected_video_ids=expected_video_ids,
            strict=strict,
        )
        if video_payloads_by_arm is not None else None
    )

    return {
        "benchmark": benchmark,
        "spec": {k: (list(v) if isinstance(v, tuple) else v) for k, v in BENCHMARK_SPECS[benchmark].items()},
        "modes": modes,
        "delays_seconds": delays,
        "coverage_audit": coverage_audit,
        "input_hash_audit": input_hash_audit,
        "by_mode": by_mode,
        "paired_vs_swa": paired_vs_swa,
        "paired_vs_protokv_full": paired_vs_protokv,
    }


def render_llava_summary_table_png(
    summary: Mapping[str, Any],
    output_path: Path,
) -> Path | None:
    """Render styled visual summary table PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    headers = [
        "Benchmark & Budget",
        "Method / Ablation Arm",
        "Delay",
        "N (V)",
        "Accuracy (%)",
        "Delta vs SWA (pt)",
        "95% Cluster CI (pt)",
        "p (Cluster / McNemar)",
        "Mean NLL (nats)",
        "Anomalies",
    ]
    rows: list[list[str]] = []
    row_tones: list[str] = []  # "base" | "good" | "bad" | "caution"

    for bench, bdata in sorted((summary.get("benchmarks") or {}).items()):
        spec = bdata["spec"]
        bench_label = f"{bench} ({spec['budget_label']}, 0.5 fps)"
        delays = [float(d) for d in bdata["delays_seconds"]]
        key_delays = sorted({delays[0], delays[-1]}) if delays else []
        by_mode = bdata.get("by_mode") or {}
        vs_swa = bdata.get("paired_vs_swa") or {}
        ordered_modes = [
            m for m in (
                "full_t0",
                "swa",
                "protokv_full",
                "protokv_full_split_log_mass",
                "protokv_full_zero",
                "no_residual",
                "no_mass_bias",
                "no_continuity",
            )
            if m in by_mode
        ]
        for d in key_delays:
            dk = _delay_key(d)
            d_label = f"{d / 60.0:.1f} min" if (d % 60 != 0) else f"{int(d // 60)} min"
            for m in ordered_modes:
                entry = by_mode[m].get(dk)
                if not entry:
                    continue
                acc_str = f"{100.0 * entry['official_accuracy']:.1f}%"
                nll_str = f"{entry['mean_nll']:.3f} nats" if entry.get("mean_nll") is not None else "—"
                nv_str = f"{entry['count']} ({entry['unique_videos']})"
                anom_str = f"{entry['anomaly_count']}/{entry['count']}"
                if m == "swa":
                    delta_str, ci_str, p_str, tone = "0.0 pt (ref)", "—", "—", "base"
                elif m == "full_t0":
                    comp = (vs_swa.get(m) or {}).get(dk)
                    if comp:
                        delta_str = f"{comp['diff_accuracy_pp']:+.1f} pt"
                        ci_str = (
                            f"[{comp['ci95_low_pp']:+.1f}, {comp['ci95_high_pp']:+.1f}]"
                            if comp.get("ci95_low_pp") is not None else "—"
                        )
                        p_str = f"{comp['cluster_sign_flip_p']:.3f} / {comp['mcnemar_p_value']:.3f}"
                    else:
                        delta_str, ci_str, p_str = "—", "—", "—"
                    tone = "base"
                else:
                    comp = (vs_swa.get(m) or {}).get(dk)
                    if comp:
                        diff = float(comp["diff_accuracy_pp"])
                        delta_str = f"{diff:+.1f} pt"
                        lo, hi = comp.get("ci95_low_pp"), comp.get("ci95_high_pp")
                        ci_str = f"[{lo:+.1f}, {hi:+.1f}]" if (lo is not None and hi is not None) else "—"
                        pc = comp.get("cluster_sign_flip_p")
                        pm = comp.get("mcnemar_p_value")
                        p_str = f"{pc:.3f} / {pm:.3f}" if (pc is not None and pm is not None) else "—"
                        if lo is not None and lo > 0:
                            tone = "good"
                        elif hi is not None and hi < 0:
                            tone = "bad"
                        elif diff <= -5.0 or entry["anomaly_count"] > 0:
                            tone = "bad"
                        else:
                            tone = "caution"
                    else:
                        delta_str, ci_str, p_str, tone = "—", "—", "—", "caution"
                rows.append([
                    bench_label,
                    MODE_DISPLAY_LABELS.get(m, m),
                    d_label,
                    nv_str,
                    acc_str,
                    delta_str,
                    ci_str,
                    p_str,
                    nll_str,
                    anom_str,
                ])
                row_tones.append(tone)

    if not rows:
        return None

    fig_h = max(3.6, 1.55 + 0.42 * len(rows))
    fig, ax = plt.subplots(figsize=(18.5, fig_h), dpi=180)
    ax.axis("off")
    ax.set_title(
        "LLaVA-OneVision-7B Pure ProtoKV vs SWA & Table 2 Ablations (0.5 fps, 196 tok/frame)",
        fontsize=12.5,
        fontweight="bold",
        pad=14,
        loc="left",
        color="#111827",
    )

    col_widths = [0.13, 0.17, 0.06, 0.06, 0.08, 0.09, 0.12, 0.11, 0.09, 0.07]
    table = ax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=col_widths,
        loc="upper center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    table.scale(1.0, 1.55)

    tone_colors = {
        "good": "#dcfce7",
        "bad": "#fee2e2",
        "caution": "#fef3c7",
        "base": "#f3f4f6",
    }

    for (r_idx, c_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#9ca3af")
        cell.set_linewidth(0.75)
        if r_idx == 0:
            cell.set_facecolor("#1f2937")
            cell.get_text().set_color("#ffffff")
            cell.get_text().set_weight("bold")
        else:
            zebra = "#ffffff" if (r_idx % 2 == 1) else "#f9fafb"
            if c_idx in (5, 6):
                cell.set_facecolor(tone_colors[row_tones[r_idx - 1]])
            else:
                cell.set_facecolor(zebra)
            if c_idx in (0, 1):
                cell.get_text().set_ha("left")
                cell.PAD = 0.04

    legend_text = (
        "Color Legend (Delta vs SWA / 95% CI):  "
        "[Green] Statistically significant gain (CI95 low > 0)   |   "
        "[Red] Statistically significant regression (CI95 high < 0) or severe drop/anomaly   |   "
        "[Amber] Non-significant / inconclusive   |   "
        "[Gray] SWA / Oracle reference"
    )
    fig.text(0.015, 0.02, legend_text, fontsize=8.3, color="#374151")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.96))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def render_llava_delay_chart_png(
    summary: Mapping[str, Any],
    output_path: Path,
) -> Path | None:
    """Render delay-sweep curves (OVO-Bench 4k + RVS-Ego 24k Table 2) as PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return None

    benchmarks = list((summary.get("benchmarks") or {}).items())
    if not benchmarks:
        return None

    colors = {
        "swa": "#374151",
        "protokv_full": "#dc2626",
        "protokv_full_split_log_mass": "#f97316",
        "protokv_full_zero": "#a855f7",
        "no_residual": "#2563eb",
        "no_mass_bias": "#7c3aed",
        "no_continuity": "#059669",
        "full_t0": "#111827",
    }
    markers = {
        "swa": "s",
        "protokv_full": "o",
        "protokv_full_split_log_mass": "^",
        "protokv_full_zero": "v",
        "no_residual": "D",
        "no_mass_bias": "P",
        "no_continuity": "X",
        "full_t0": "*",
    }

    fig, axes = plt.subplots(1, len(benchmarks), figsize=(7.5 * len(benchmarks), 4.8), dpi=160)
    if len(benchmarks) == 1:
        axes = [axes]

    for ax, (bench, bdata) in zip(axes, benchmarks):
        by_mode = bdata.get("by_mode") or {}
        delays = [float(d) for d in bdata.get("delays_seconds") or []]
        for mode_name in (
            "swa",
            "protokv_full",
            "no_residual",
            "no_mass_bias",
            "no_continuity",
            "protokv_full_split_log_mass",
            "protokv_full_zero",
            "full_t0",
        ):
            if mode_name not in by_mode:
                continue
            xs, ys = [], []
            for d in delays:
                entry = by_mode[mode_name].get(_delay_key(d))
                if entry:
                    xs.append(d / 60.0)
                    ys.append(100.0 * float(entry["official_accuracy"]))
            if not xs:
                continue
            ls = "--" if ("split" in mode_name or mode_name.endswith("_zero")) else "-"
            ax.plot(
                xs,
                ys,
                label=MODE_DISPLAY_LABELS.get(mode_name, mode_name),
                color=colors.get(mode_name, "#6b7280"),
                marker=markers.get(mode_name, "o"),
                linestyle=ls,
                linewidth=2.0 if mode_name in ("swa", "protokv_full") else 1.5,
                markersize=6.5,
            )
        ax.set_title(bdata["spec"]["title"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Query Delay (minutes)")
        ax.set_ylabel("Official Accuracy (%)")
        ax.set_ylim(0, 100)
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.legend(fontsize=7.8, loc="best")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def aggregate_study(
    output_dir: Path,
    *,
    benchmarks: Sequence[str],
    manifests: Mapping[str, Path],
    expected_arms: Mapping[str, Sequence[str]] | None = None,
    max_videos: int | None = None,
    delays_override: Sequence[float] | None = None,
    strict: bool = True,
    vm_metadata: Mapping[str, Any] | None = None,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
) -> dict[str, Any]:
    """Strictly aggregate per-video JSON checkpoints from the expected manifest/plan
    into summary.json, records.jsonl, provenance.json, and PNGs.

    Never blindly globs ``*.json``: rejects missing arms, missing videos,
    unexpected/stale JSON files, and incomplete/duplicate sample_ids.
    """
    benchmarks_summary: dict[str, Any] = {}
    all_records: list[dict[str, Any]] = []

    for bench in benchmarks:
        bench_dir = output_dir / "raw" / bench
        if not bench_dir.exists():
            raise FileNotFoundError(f"[{bench}] Missing raw benchmark directory: {bench_dir}")

        mdata: dict[str, Any] | None = None
        if bench in manifests and manifests[bench].exists():
            mdata = json.loads(manifests[bench].read_text(encoding="utf-8"))
        elif strict:
            raise FileNotFoundError(f"[{bench}] Manifest is required for strict plan aggregation.")

        present_arm_dirs = sorted(p.name for p in bench_dir.iterdir() if p.is_dir())
        unknown_arms = [a for a in present_arm_dirs if a not in ARM_SPECS]
        if strict and unknown_arms:
            raise ValueError(f"[{bench}] Unexpected/unknown arm directories in {bench_dir}: {unknown_arms}")

        if expected_arms is not None and bench in expected_arms:
            target_arms = list(expected_arms[bench])
        else:
            # Resolve planned arms from launch_provenance.json or explicit benchmark default_arms;
            # NEVER infer expected arms from observed present_arm_dirs.
            prov_arms: list[str] | None = None
            prov_path = output_dir / "launch_provenance.json"
            if prov_path.is_file():
                prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
                history = prov_data.get("launch_history") if isinstance(prov_data, dict) else None
                entries = history if isinstance(history, list) else ([prov_data] if isinstance(prov_data, dict) else [])
                for entry in reversed(entries):
                    if isinstance(entry, dict) and entry.get("benchmark") == bench and isinstance(entry.get("arms"), list):
                        prov_arms = [str(a) for a in entry["arms"]]
                        break
            if prov_arms is not None:
                target_arms = prov_arms
            else:
                default_arms = list(BENCHMARK_SPECS[bench]["default_arms"])
                if "full_t0" in present_arm_dirs and "full_t0" not in default_arms:
                    default_arms.append("full_t0")
                target_arms = default_arms

        missing_arm_dirs = sorted(set(target_arms) - set(present_arm_dirs))
        extra_arm_dirs = sorted(set(present_arm_dirs) - set(target_arms))
        if strict and missing_arm_dirs:
            raise ValueError(f"[{bench}] Missing expected arm directories: {missing_arm_dirs}")
        if strict and extra_arm_dirs:
            raise ValueError(f"[{bench}] Unexpected/stale arm directories: {extra_arm_dirs}")

        episodes = list(mdata.get("episodes", [])) if mdata is not None else []
        if max_videos is not None:
            episodes = episodes[: int(max_videos)]
        expected_vids = [str(ep["video_id"]) for ep in episodes]
        expected_filenames = {f"{safe_video_filename(vid)}.json": vid for vid in expected_vids}

        raw_records: list[dict[str, Any]] = []
        payloads_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for arm in target_arms:
            arm_dir = bench_dir / arm
            if not arm_dir.is_dir():
                raise ValueError(f"[{bench}] Missing expected arm directory: {arm_dir}")
            disk_json_names = sorted(p.name for p in arm_dir.glob("*.json"))
            if mdata is not None:
                unexpected_files = sorted(set(disk_json_names) - set(expected_filenames.keys()))
                missing_files = sorted(set(expected_filenames.keys()) - set(disk_json_names))
                if strict and unexpected_files:
                    raise ValueError(
                        f"[{bench}/{arm}] Unexpected/stale JSON files in {arm_dir}: {unexpected_files}"
                    )
                if strict and missing_files:
                    raise ValueError(
                        f"[{bench}/{arm}] Missing expected video checkpoint(s) in {arm_dir}: {missing_files}"
                    )
                files_to_load = [arm_dir / fname for fname in sorted(expected_filenames.keys()) if (arm_dir / fname).exists()]
            else:
                files_to_load = [arm_dir / fname for fname in disk_json_names]

            for json_file in files_to_load:
                payload = json.loads(json_file.read_text(encoding="utf-8"))
                payloads_by_arm[arm].append(payload)
                for rec in payload.get("records", []):
                    raw_records.append(rec)
                    all_records.append(rec)

        expected_keys: set[tuple[str, float, str]] | None = None
        expected_ids: set[str] | None = None
        if mdata is not None:
            expected_ids = {
                str(q["sample_id"])
                for ep in episodes
                for q in ep.get("questions", [])
            }
            diag_map: dict[str, list[str]] = {}
            for arm in target_arms:
                # Derive expected read-only diagnostic arms strictly from ARM_SPECS plan,
                # NEVER inferring from observed records in loaded payloads.
                planned_alts = tuple(ARM_SPECS.get(arm, {}).get("alt_mass_bias_modes", ()))
                if planned_alts:
                    diag_map[arm] = [f"{arm}_{ak}" for ak in planned_alts]
            expected_keys = build_expected_plan(
                episodes,
                modes=target_arms,
                delays_override=delays_override,
                zero_delay_only_modes=("full_t0",),
                diagnostic_modes_by_base=diag_map,
            )

        benchmarks_summary[bench] = aggregate_benchmark_records(
            bench,
            raw_records,
            video_payloads_by_arm=payloads_by_arm,
            expected_sample_ids=expected_ids if not any(
                len({tuple(q.get("delays_seconds", [])) for ep in episodes for q in ep.get("questions", [])}) > 1
                for _ in (0,)
            ) else None,
            expected_keys=expected_keys,
            expected_arms=target_arms,
            expected_video_ids=expected_vids if mdata is not None else None,
            strict=strict,
            n_boot=n_boot,
            n_perm=n_perm,
        )

    records_path = output_dir / "records.jsonl"
    tmp_jsonl = records_path.with_suffix(".jsonl.tmp")
    with tmp_jsonl.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_jsonl.replace(records_path)

    sanity_path = output_dir / "sanity_parity_llava_ov.json"
    sanity_report = json.loads(sanity_path.read_text(encoding="utf-8")) if sanity_path.exists() else None

    summary_payload: dict[str, Any] = {

        "study": "llava_ov_cross_backbone_repro",
        "model_id": EXPECTED_MODEL_ID,
        "fps": 0.5,
        "tokens_per_frame": 196,
        "git_commit": _git_head(REPO_ROOT),
        "sanity_parity": sanity_report,
        "benchmarks": benchmarks_summary,
    }
    atomic_json(output_dir / "summary.json", summary_payload)

    table_png = render_llava_summary_table_png(
        summary_payload, output_dir / "figures" / "fig_llava_ov_summary_table.png",
    )
    chart_png = render_llava_delay_chart_png(
        summary_payload, output_dir / "figures" / "fig_llava_ov_delay_sweep.png",
    )

    provenance = {

        "study": "llava_ov_cross_backbone_repro",
        "git_commit": _git_head(REPO_ROOT),
        "model_id": EXPECTED_MODEL_ID,
        "dtype": "bfloat16",
        "fps": 0.5,
        "tokens_per_frame": 196,
        "raw_token_cap": DEFAULT_LLAVA_OV_RAW_TOKEN_CAP,
        "benchmarks_included": list(benchmarks_summary.keys()),
        "total_records": len(all_records),
        "sanity_parity": sanity_report,
        "table_png": str(table_png.relative_to(output_dir)) if table_png else None,
        "chart_png": str(chart_png.relative_to(output_dir)) if chart_png else None,
        "vm_metadata": dict(vm_metadata or {}),
    }
    atomic_json(output_dir / "provenance.json", provenance)
    return summary_payload


def _cmd_sanity_parity(args: argparse.Namespace) -> None:
    manifest = rewrite_manifest_data_root(
        json.loads(Path(args.manifest).read_text(encoding="utf-8")),
        Path(args.data_root) if args.data_root else None,
    )
    episode = manifest["episodes"][0]
    question = episode["questions"][0]["prompt"]
    backend = LlavaOnevisionVideoBackend.from_pretrained(
        args.model_id, device=args.device, dtype=args.dtype, cache_dir=args.cache_dir,
    )
    with tempfile.TemporaryDirectory(prefix="llava-parity-") as tmp:
        paths, timestamps, _ = prepare_episode_frames(
            episode, Path(tmp), max_stream_seconds=min(12.0, float(episode["questions"][0]["t0_seconds"])), fps=0.5,
        )
        paths = paths[: int(args.max_frames)]
        timestamps = timestamps[: int(args.max_frames)]
        report = backend.verify_full_kv_parity(
            paths, timestamps, question, max_new_tokens=int(args.max_new_tokens),
        )
    report["video_id"] = episode["video_id"]
    report["sample_id"] = episode["questions"][0]["sample_id"]
    report["model_id"] = args.model_id
    report["dtype"] = args.dtype
    out_path = Path(args.output_dir) / "sanity_parity_llava_ov.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(out_path, report)
    print(json.dumps(report, indent=2), flush=True)
    if report["max_kv_diff"] >= args.tol or report["max_last_logits_diff"] >= args.tol:
        raise SystemExit(
            f"Full KV parity FAILED: max_kv_diff={report['max_kv_diff']:.3e}, "
            f"max_last_logits_diff={report['max_last_logits_diff']:.3e} (tol={args.tol})"
        )


def _prepare_episode_bundle(
    backend: LlavaOnevisionVideoBackend,
    episode: Mapping[str, Any],
    *,
    fps: float,
    raw_token_cap: int,
    delays_override: Sequence[float] | None = None,
    only_zero_all_arms: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Extract and preprocess one video ONCE on CPU for sharing across all arms."""
    questions = [dict(q) for q in episode["questions"]]
    if delays_override is not None:
        allowed = [float(d) for d in delays_override]
        for q in questions:
            q["delays_seconds"] = [
                d for d in q["delays_seconds"]
                if any(math.isclose(float(d), a, abs_tol=1e-6) for a in allowed)
            ]
        questions = [q for q in questions if q["delays_seconds"]]
    if only_zero_all_arms:
        max_stream_seconds = max(float(q["t0_seconds"]) for q in questions)
    else:
        max_stream_seconds = max(
            float(q["t0_seconds"]) + max(float(d) for d in q["delays_seconds"])
            for q in questions
        )
    safe_id = safe_video_filename(str(episode["video_id"]))
    with tempfile.TemporaryDirectory(prefix=f"llava-prep-{safe_id}-") as tmp:
        paths, timestamps, extraction_meta = prepare_episode_frames(
            dict(episode), Path(tmp), max_stream_seconds=max_stream_seconds, fps=fps,
        )
        prepared = backend.prepare_video(
            paths,
            timestamps,
            raw_token_cap=raw_token_cap,
            sample_fps=fps,
        )
    return prepared, extraction_meta


def _cmd_run(args: argparse.Namespace) -> None:
    bench = args.benchmark
    spec = BENCHMARK_SPECS[bench]
    arms = list(args.arms) if args.arms else list(spec["default_arms"])
    manifest = rewrite_manifest_data_root(
        json.loads(Path(args.manifest).read_text(encoding="utf-8")),
        Path(args.data_root) if args.data_root else None,
    )
    episodes = manifest["episodes"]
    if args.max_videos is not None:
        episodes = episodes[: int(args.max_videos)]
    delays_override = [float(x) for x in args.delays] if args.delays else None

    backend = LlavaOnevisionVideoBackend.from_pretrained(
        args.model_id, device=args.device, dtype=args.dtype, cache_dir=args.cache_dir,
    )
    model_cfg = build_model_config(
        bench,
        model_id=args.model_id,
        device=args.device,
        dtype=args.dtype,
        max_new_tokens=int(args.max_new_tokens),
        cache_dir=args.cache_dir,
    )
    output_dir = Path(args.output_dir)
    mem_cfgs = {arm: build_protokv_config(bench, arm) for arm in arms}
    for arm in arms:
        (output_dir / "raw" / bench / arm).mkdir(parents=True, exist_ok=True)

    tok_meta = compute_effective_max_new_tokens(
        episodes,
        base_default=model_cfg.max_new_tokens,
        override=int(args.max_new_tokens),
    )
    arm_identities: dict[str, str] = {}
    for arm in arms:
        arm_spec = ARM_SPECS[arm]
        _, digest = compute_run_identity(
            runner="run_llava",
            stage=bench,
            arm=arm,
            mode=str(arm_spec["mode"]),
            manifest_path_or_dict=Path(args.manifest),
            episodes=episodes,
            delays_override=delays_override,
            only_zero_delay=(str(arm_spec["mode"]) == "full_t0"),
            model_config=model_cfg,
            memory_config=mem_cfgs[arm],
            seed=model_cfg.seed,
            fps=float(args.fps),
            preprocessing_mode="llava_ov_constant_fps",
            raw_token_cap=int(spec["raw_token_cap"]),
            resolution={"tokens_per_frame": 196},
            budget_tokens=int(spec["budget_tokens"]),
            prompt_style="manifest_default",
            base_max_new_tokens=tok_meta["base_default_max_new_tokens"],
            effective_max_new_tokens=tok_meta["effective_max_new_tokens_values"],
            alt_mass_bias_modes=arm_spec["alt_mass_bias_modes"],
            extra_code_paths=[Path(__file__)],
            extra={"mass_bias_override": arm_spec["mass_bias_override"]},
        )
        arm_identities[arm] = digest

    append_launch_provenance(
        output_dir / "launch_provenance.json",
        {
            "benchmark": bench,
            "manifest": str(args.manifest),
            "arms": arms,
            "max_videos": int(args.max_videos) if args.max_videos is not None else None,
            "active_video_ids": [str(ep["video_id"]) for ep in episodes],
            "delays_override": delays_override,
            "fps": float(args.fps),
            "model_id": args.model_id,
            "dtype": args.dtype,
            "overwrite": bool(args.overwrite),
            "identity_sha256_by_arm": arm_identities,
            **tok_meta,
            "git_commit": _git_head(REPO_ROOT),
        },
    )

    # Determine pending (episode, arms_needed) with strict identity validation on resume.
    pending: list[tuple[int, dict[str, Any], list[str]]] = []
    for idx, ep in enumerate(episodes):
        vid = str(ep["video_id"])
        needed = []
        for arm in arms:
            out_file = output_dir / "raw" / bench / arm / f"{safe_video_filename(vid)}.json"
            if out_file.exists() and not args.overwrite:
                validate_checkpoint_for_resume(
                    out_file,
                    arm_identities[arm],
                    expected_video_id=vid,
                    expected_mode=arm,
                )
                print(f"SKIP {bench}/{arm} [{idx + 1}/{len(episodes)}] {vid} (verified cached)", flush=True)
            else:
                needed.append(arm)
        if needed:
            pending.append((idx, ep, needed))

    prefetch_workers = max(1, int(getattr(args, "prefetch_workers", 4)))
    max_inflight = min(len(pending), prefetch_workers)
    with ThreadPoolExecutor(max_workers=prefetch_workers) as pool:
        futures: dict[int, Future[tuple[Any, dict[str, Any]]]] = {}
        next_submit = 0

        def _submit(pos: int) -> None:
            _, ep_i, needed_i = pending[pos]
            only_zero = all(ARM_SPECS[a]["mode"] == "full_t0" for a in needed_i)
            futures[pos] = pool.submit(
                _prepare_episode_bundle,
                backend,
                ep_i,
                fps=float(args.fps),
                raw_token_cap=int(spec["raw_token_cap"]),
                delays_override=delays_override,
                only_zero_all_arms=only_zero,
            )

        while next_submit < max_inflight:
            _submit(next_submit)
            next_submit += 1

        for pos, (idx, ep, needed_arms) in enumerate(pending):
            vid = str(ep["video_id"])
            bundle = futures.pop(pos).result()
            if next_submit < len(pending):
                _submit(next_submit)
                next_submit += 1
            for arm in needed_arms:
                out_file = output_dir / "raw" / bench / arm / f"{safe_video_filename(vid)}.json"
                print(f"START {bench}/{arm} [{idx + 1}/{len(episodes)}] {vid}", flush=True)
                res = run_llava_video_eval(
                    backend,
                    ep,
                    model_cfg,
                    mem_cfgs[arm],
                    arm,
                    benchmark=bench,
                    fps=float(args.fps),
                    raw_token_cap=int(spec["raw_token_cap"]),
                    capture_attention=not args.no_attention_diag,
                    max_new_tokens_override=int(args.max_new_tokens),
                    delays_override=delays_override,
                    pre_prepared=bundle,
                )
                write_checkpoint_atomic(out_file, res, identity_sha256=arm_identities[arm])
                print(
                    f"DONE {bench}/{arm} [{idx + 1}/{len(episodes)}] {vid} "
                    f"records={len(res['records'])} ingest_s={res['total_ingestion_seconds']:.1f}",
                    flush=True,
                )
            del bundle
            gc.collect()


def _cmd_aggregate(args: argparse.Namespace) -> None:
    manifests = {}
    for pair in args.manifests or []:
        bench, path = pair.split("=", 1)
        manifests[bench] = Path(path)
    vm_meta = json.loads(Path(args.vm_metadata).read_text(encoding="utf-8")) if args.vm_metadata else None
    expected_arms_map: dict[str, list[str]] | None = None
    if getattr(args, "expected_arms", None):
        expected_arms_map = {}
        for pair in args.expected_arms:
            b, a_csv = pair.split("=", 1)
            expected_arms_map[b] = [x.strip() for x in a_csv.split(",") if x.strip()]
    summary = aggregate_study(
        Path(args.output_dir),
        benchmarks=args.benchmarks,
        manifests=manifests,
        expected_arms=expected_arms_map,
        max_videos=getattr(args, "max_videos", None),
        delays_override=[float(x) for x in args.delays] if getattr(args, "delays", None) else None,
        vm_metadata=vm_meta,
        n_boot=int(args.n_boot),
        n_perm=int(args.n_perm),
    )
    print(json.dumps({b: list(v["by_mode"].keys()) for b, v in summary["benchmarks"].items()}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LLaVA-OneVision-7B ProtoKV reproduction runner.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_san = sub.add_parser("sanity-parity", help="1-video Full KV parity check vs HF model.generate.")
    p_san.add_argument("--manifest", required=True)
    p_san.add_argument("--output-dir", required=True)
    p_san.add_argument("--data-root", default=None)
    p_san.add_argument("--model-id", default=EXPECTED_MODEL_ID)
    p_san.add_argument("--device", default="cuda:0")
    p_san.add_argument("--dtype", default="bfloat16")
    p_san.add_argument("--cache-dir", default=None)
    p_san.add_argument("--max-frames", type=int, default=4)
    p_san.add_argument("--max-new-tokens", type=int, default=8)
    p_san.add_argument("--tol", type=float, default=1e-3)
    p_san.set_defaults(func=_cmd_sanity_parity)

    p_run = sub.add_parser("run", help="Run checkpointed LLaVA-OV-7B evaluation for a benchmark.")
    p_run.add_argument("--benchmark", required=True, choices=sorted(BENCHMARK_SPECS))
    p_run.add_argument("--manifest", required=True)
    p_run.add_argument("--output-dir", required=True)
    p_run.add_argument("--data-root", default=None)
    p_run.add_argument("--arms", nargs="+", choices=sorted(ARM_SPECS), default=None)
    p_run.add_argument("--delays", nargs="+", type=float, default=None)
    p_run.add_argument("--model-id", default=EXPECTED_MODEL_ID)
    p_run.add_argument("--device", default="cuda:0")
    p_run.add_argument("--dtype", default="bfloat16")
    p_run.add_argument("--cache-dir", default=None)
    p_run.add_argument("--fps", type=float, default=0.5)
    p_run.add_argument("--max-new-tokens", type=int, default=32)
    p_run.add_argument("--max-videos", type=int, default=None)
    p_run.add_argument("--prefetch-workers", type=int, default=4)
    p_run.add_argument("--no-attention-diag", action="store_true")
    p_run.add_argument("--overwrite", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_agg = sub.add_parser("aggregate", help="Aggregate raw outputs, stats, and styled PNGs.")
    p_agg.add_argument("--output-dir", required=True)
    p_agg.add_argument("--benchmarks", nargs="+", choices=sorted(BENCHMARK_SPECS), default=["ovo_59q", "rvs_ego_36q"])
    p_agg.add_argument("--manifests", nargs="*", help="bench=path pairs for strict sample_id checks")
    p_agg.add_argument("--expected-arms", nargs="*", default=None, help="bench=arm1,arm2,... pairs for strict arm checks")
    p_agg.add_argument("--max-videos", type=int, default=None)
    p_agg.add_argument("--delays", nargs="+", type=float, default=None)
    p_agg.add_argument("--vm-metadata", default=None)
    p_agg.add_argument("--n-boot", type=int, default=10_000)
    p_agg.add_argument("--n-perm", type=int, default=10_000)
    p_agg.set_defaults(func=_cmd_aggregate)


    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
