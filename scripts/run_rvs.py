"""Evaluate RVS-Ego and RVS-Movie with the three retrospective question types."""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

import numpy as np
import torch

from attention_prototype.checkpoint_guardrails import (
    append_launch_provenance,
    build_expected_plan,
    compute_effective_max_new_tokens,
    compute_run_identity,
    find_record_outcome_conflicts,
    hash_manifest_content,
    inspect_record_duplicates,
    validate_checkpoint_for_resume,
    verify_plan_completeness,
    write_checkpoint_atomic,
)
from attention_prototype.delayed_query_audit import (
    audit_question,
    exact_mcnemar_p,
    video_cluster_bootstrap_ci,
    video_cluster_sign_flip_p,
)
from attention_prototype.delayed_query_eval import (
    map_checkpoints_to_units,
    prepare_episode_frames,
    run_video_delayed_eval,
    score_prediction,
)
from attention_prototype.delayed_query_manifests import (
    OPEN_ENDED_PROMPT as LEGACY_OPEN_ENDED_PROMPT,
)
from attention_prototype.delayed_query_manifests import (
    YES_NO_PROMPT as LEGACY_YES_NO_PROMPT,
)
from attention_prototype.delayed_query_manifests import (
    build_rvs_ego_manifest,
    build_rvs_movie_manifest,
)
from attention_prototype.experiment import ExperimentConfig, make_memory, synchronize
from attention_prototype.ovo import sha256
from attention_prototype.protokv import ProtoKVConfig
from attention_prototype.protokv_diagnostics import (
    FarStateSnapshot,
    InstrumentedProtoKVMemory,
    evaluate_question_diagnosed,
    memory_storage_breakdown,
)
from attention_prototype.runtime import environment, state_digest
from attention_prototype.rvs_open_ended import (
    audit_open_ended_question,
    format_text_only_chat,
    generate_text_only_greedy,
    score_open_ended_lexical,
)
from attention_prototype.video_backend import QwenVideoBackend

try:
    from attention_prototype import paper_eval_alignment as _STEP1_ALIGN
except Exception:
    _STEP1_ALIGN = None

# ---------------------------------------------------------------------------
# Constants: Paper Appendix C.1 / Table 1 / Fig. 3 / Table 6 reference specs

RVS_RETROSPECTIVE_3TYPES: tuple[str, ...] = (
    "Whether Something Happened(Y/N)",
    "Order Judging(Y/N)",
    "What event order",
)

RVS_EGO_DELAYS_SECONDS: tuple[float, ...] = (0.0, 600.0, 1200.0, 1800.0)
RVS_MOVIE_DELAYS_SECONDS: tuple[float, ...] = (0.0, 300.0, 600.0, 900.0)

# Paper Table 1 / Table 6 / Fig. 3 reference numbers for Qwen2.5-VL-7B (24k)
PAPER_REFERENCE_METRICS: dict[str, dict[str, float]] = {
    "rvs_ego": {
        "swa_0m_table1_pct": 58.4,
        "protokv_0m_table1_pct": 59.4,
        "protokv_0m_table6_pct": 61.0,
        "protokv_30m_fig3_pct": 48.2,
    },
    "rvs_movie": {
        "swa_0m_table1_pct": 52.0,
    },
}

# Official Flash-VStream prompts & 0-5 judge rubric (verified from IVGSZ/Flash-VStream@8f6bde2f
# Flash-VStream-Qwen/inference_mcq_vqa.py L229-232, L343; eval_activitynet_qa.py L41-73, L240)
OFFICIAL_FLASH_VSTREAM_QA_PROMPT = getattr(
    _STEP1_ALIGN,
    "RVS_OFFICIAL_PROMPT",
    "Answer the following open-ended question based on the video. {question}",
)

OFFICIAL_FLASH_VSTREAM_YN_PROMPT = getattr(
    _STEP1_ALIGN,
    "RVS_OFFICIAL_YN_PROMPT",
    OFFICIAL_FLASH_VSTREAM_QA_PROMPT,
)

OFFICIAL_FLASH_VSTREAM_MAX_NEW_TOKENS = int(
    getattr(_STEP1_ALIGN, "RVS_MAX_NEW_TOKENS", 128)
)

INFINIPOT_V_RAW_TOKEN_CAP = int(
    getattr(_STEP1_ALIGN, "INFINIPOT_RAW_TOKEN_CAP", 49920)
)
INFINIPOT_V_MAX_FRAMES = int(
    getattr(_STEP1_ALIGN, "INFINIPOT_MAX_FRAMES", 768)
)

FLASH_VSTREAM_JUDGE_SYSTEM_PROMPT = getattr(
    _STEP1_ALIGN,
    "RVS_JUDGE_SYSTEM_PROMPT",
    (
        "You are an intelligent chatbot designed for evaluating the correctness of generative "
        "outputs for question-answer pairs. "
        "Your task is to compare the predicted answer with the correct answer and determine if "
        "they match meaningfully. Here's how you can accomplish the task:\n"
        "------\n"
        "##INSTRUCTIONS:\n"
        "- Focus on the meaningful match between the predicted answer and the correct answer.\n"
        "- Consider synonyms or paraphrases as valid matches.\n"
        "- Evaluate the correctness of the prediction compared to the answer."
    ),
)

FLASH_VSTREAM_JUDGE_USER_TEMPLATE = getattr(
    _STEP1_ALIGN,
    "RVS_JUDGE_USER_TEMPLATE",
    (
        "Please evaluate the following video-based question-answer pair:\n\n"
        "Question: {question}\n"
        "Correct Answer: {answer}\n"
        "Predicted Answer: {pred}\n\n"
        "Provide your evaluation only as a yes/no and score where the score is an integer "
        "value between 0 and 5, with 5 indicating the highest meaningful match. "
        "Please generate the response in the form of a Python dictionary string with keys "
        "'pred' and 'score', where value of 'pred' is a string of 'yes' or 'no' and value of "
        "'score' is in INTEGER, not STRING.\n"
        "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python "
        "dictionary string. For example, your response should look like this: "
        "{{'pred': 'yes', 'score': 4}}."
    ),
)

FLASH_VSTREAM_JUDGE_PROMPT_SHA256 = hashlib.sha256(
    (FLASH_VSTREAM_JUDGE_SYSTEM_PROMPT + "\n---\n" + FLASH_VSTREAM_JUDGE_USER_TEMPLATE).encode("utf-8")
).hexdigest()


# ---------------------------------------------------------------------------
# Atomic JSON helpers

def atomic_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            for r in rows:
                stream.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


# ---------------------------------------------------------------------------
# 1. Manifest construction: Paper Appendix C.1 3-type retrospective union

def format_rvs_prompt(
    question: str,
    *,
    task: str,
    prompt_style: str = "official_flash_vstream",
) -> tuple[str, int]:
    """Return (formatted_prompt, max_new_tokens) for the requested prompt style."""
    is_binary = task.endswith("(Y/N)")
    if prompt_style == "legacy":
        if is_binary:
            return LEGACY_YES_NO_PROMPT.format(question=question), 8
        return LEGACY_OPEN_ENDED_PROMPT.format(question=question), 64
    if prompt_style == "official_flash_vstream":
        if is_binary:
            return OFFICIAL_FLASH_VSTREAM_YN_PROMPT.format(question=question), OFFICIAL_FLASH_VSTREAM_MAX_NEW_TOKENS
        return OFFICIAL_FLASH_VSTREAM_QA_PROMPT.format(question=question), OFFICIAL_FLASH_VSTREAM_MAX_NEW_TOKENS
    raise ValueError(f"Unsupported prompt_style: {prompt_style}")


def annotate_3type_union_manifest(
    manifest: dict[str, Any],
    *,
    prompt_style: str = "official_flash_vstream",
    max_new_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Annotate a 3-type RVS manifest with prompt_style and model-blind audit tiers.

    Preserves 100% of Paper Appendix C.1 3-type retrospective union questions while
    attaching deterministic ``audit_tier`` metadata so downstream analysis can
    simultaneously report:
      - ``union_3type`` (all 3 retrospective types, Paper Appendix C.1)
      - ``strict_audited`` (model-blind delay-invariant subset)
      - Per-task-type breakdowns (Whether Happened / Order Judging / What event order)
    """
    dataset = str(manifest["dataset"])
    out = json.loads(json.dumps(manifest))
    out["prompt_style"] = prompt_style
    out["retrospective_types"] = list(RVS_RETROSPECTIVE_3TYPES)

    audit_tier_counts: Counter[str] = Counter()
    task_counts: Counter[str] = Counter()

    for ep in out["episodes"]:
        vid = ep["video_id"]
        for q in ep["questions"]:
            task = str(q["task"])
            if task not in RVS_RETROSPECTIVE_3TYPES:
                raise ValueError(f"Unexpected non-retrospective RVS task: {task}")
            is_binary = task.endswith("(Y/N)")
            prompt, default_max_new = format_rvs_prompt(
                q["question"], task=task, prompt_style=prompt_style,
            )
            q["prompt"] = prompt
            q["prompt_style"] = prompt_style
            q["is_binary"] = is_binary
            q["max_new_tokens"] = (
                int(max_new_tokens_override)
                if max_new_tokens_override is not None
                else int(default_max_new)
            )
            q["scoring"] = "binary_yes_no" if is_binary else "open_ended"
            if is_binary and not q.get("choices"):
                q["choices"] = ["Yes", "No"]

            # Model-blind delay-invariance audit annotation (never drops questions here)
            audit_input = {
                "dataset": dataset,
                "sample_id": q["sample_id"],
                "video_id": vid,
                "task": task,
                "t0_seconds": q["t0_seconds"],
                "question": q["question"],
                "answer": q.get("raw_answer", q["answer"]),
                "raw_meta": q.get("raw_meta") or {},
            }
            if is_binary:
                verdict = audit_question(audit_input)
                tier = str(verdict.get("audit_tier", "exclude"))
                ultra = bool(verdict.get("ultra_strict_keep", False))
                reasons = list(verdict.get("reasons", []))
            else:
                verdict = audit_open_ended_question(audit_input)
                tier = str(verdict.get("audit_tier", "exclude"))
                ultra = bool(verdict.get("ultra_strict_keep", False))
                reasons = list(verdict.get("reasons", []))

            q["audit_tier"] = tier
            q["ultra_strict_keep"] = ultra
            q["audit_reasons"] = reasons
            audit_tier_counts[tier] += 1
            task_counts[task] += 1

    out["audit_tier_counts"] = dict(sorted(audit_tier_counts.items()))
    out["task_counts"] = dict(sorted(task_counts.items()))
    return out


def build_rvs_3type_manifests(
    *,
    rvs_movie_qa: Path | None = None,
    rvs_movie_frames: Path | None = None,
    rvs_movie_delays: Sequence[float] = RVS_MOVIE_DELAYS_SECONDS,
    rvs_movie_frame_index: Mapping[str, Sequence[str]] | None = None,
    rvs_ego_qa: Path | None = None,
    rvs_ego_json: Path | None = None,
    rvs_ego_frames: Path | None = None,
    rvs_ego_delays: Sequence[float] = RVS_EGO_DELAYS_SECONDS,
    rvs_ego_frame_counts: Mapping[str, int] | None = None,
    prompt_style: str = "official_flash_vstream",
    max_new_tokens_override: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Build Paper Appendix C.1 3-type retrospective union manifests for RVS-Movie & RVS-Ego."""
    manifests: dict[str, dict[str, Any]] = {}
    if rvs_movie_qa is not None and rvs_movie_frames is not None:
        raw_movie = build_rvs_movie_manifest(
            rvs_movie_qa,
            rvs_movie_frames,
            delays_seconds=rvs_movie_delays,
            include_open_ended=True,
            native_fps=1.0,
            frame_index=rvs_movie_frame_index,
        )
        # Ensure raw_meta is populated on open-ended items too for auditability
        manifests["rvs_movie"] = annotate_3type_union_manifest(
            raw_movie,
            prompt_style=prompt_style,
            max_new_tokens_override=max_new_tokens_override,
        )

    if rvs_ego_qa is not None and rvs_ego_json is not None and rvs_ego_frames is not None:
        raw_ego = build_rvs_ego_manifest(
            rvs_ego_qa,
            rvs_ego_json,
            rvs_ego_frames,
            delays_seconds=rvs_ego_delays,
            include_open_ended=True,
            frame_counts_by_video_id=rvs_ego_frame_counts,
        )
        manifests["rvs_ego"] = annotate_3type_union_manifest(
            raw_ego,
            prompt_style=prompt_style,
            max_new_tokens_override=max_new_tokens_override,
        )
    return manifests


# ---------------------------------------------------------------------------
# 2. Config loader (100% unmodified Paper ProtoKV 24k from repro-baseline-24k.json)

def load_unmodified_paper_24k_configs(
    config_path: Path,
    *,
    device: str | None = None,
    min_pixels_override: int | None = None,
    max_pixels_override: int | None = None,
    max_new_tokens_override: int | None = None,
) -> tuple[ExperimentConfig, ProtoKVConfig]:
    """Load frozen repro-baseline-24k.json without mutating ProtoKV algorithm params."""
    raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
    model_cfg = ExperimentConfig(**raw["model"])
    if device is not None:
        model_cfg = replace(model_cfg, device=device)
    if min_pixels_override is not None:
        model_cfg = replace(model_cfg, min_pixels=int(min_pixels_override))
    if max_pixels_override is not None:
        model_cfg = replace(model_cfg, max_pixels=int(max_pixels_override))
    if max_new_tokens_override is not None:
        model_cfg = replace(model_cfg, max_new_tokens=int(max_new_tokens_override))

    mem_cfg = ProtoKVConfig(**raw["memory"])
    # Guardrail: verify unmodified Paper Table 5 24k baseline parameters
    if (
        mem_cfg.near_tokens != 6000
        or mem_cfg.prototypes != 2250
        or mem_cfg.pseudo_tokens != 8
        or mem_cfg.mass_bias_mode != "log_mass"
        or mem_cfg.residual_mode != "pq_beam"
    ):
        raise ValueError(
            f"Config {config_path} does not match unmodified Paper ProtoKV 24k Table 5 spec: "
            f"W={mem_cfg.near_tokens}, K={mem_cfg.prototypes}, S={mem_cfg.pseudo_tokens}, "
            f"mass_bias={mem_cfg.mass_bias_mode}, residual={mem_cfg.residual_mode}"
        )
    model_cfg = replace(model_cfg, near_tokens=mem_cfg.context_tokens)
    return model_cfg, mem_cfg


# ---------------------------------------------------------------------------
# 3. Streaming evaluation wrapper supporting InfiniPot-V 49,920 cap at Delta=0

@torch.inference_mode()
def run_video_eval_with_preprocessing(
    backend: QwenVideoBackend,
    episode: dict[str, Any],
    model_cfg: ExperimentConfig,
    memory_cfg: ProtoKVConfig,
    mode: str,
    *,
    fps: float,
    preprocessing_mode: str = "constant_fps_uncapped",
    raw_token_cap: int = INFINIPOT_V_RAW_TOKEN_CAP,
    alt_mass_bias_modes: Sequence[str] = (),
    capture_attention: bool = True,
) -> dict[str, Any]:
    """Run single-video evaluation under either constant-fps or InfiniPot-V 49,920 cap.

    For ``constant_fps_uncapped``, delegates directly to ``run_video_delayed_eval``
    so earlier visual tokens and RoPE positions stay strictly invariant across delays.
    For ``infinipot_49920``, enforces ``raw_token_cap`` (default 49,920 per Paper C.2 /
    InfiniPot-V) during ``prepare_video`` while keeping causal frame selection <= max_stream_seconds.
    """
    if preprocessing_mode == "constant_fps_uncapped":
        return run_video_delayed_eval(
            backend,
            episode,
            model_cfg,
            memory_cfg,
            mode,
            fps=fps,
            alt_mass_bias_modes=alt_mass_bias_modes,
            capture_attention=capture_attention,
        )

    if preprocessing_mode != "infinipot_49920":
        raise ValueError(f"Unsupported preprocessing_mode: {preprocessing_mode}")

    budget = memory_cfg.context_tokens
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

    safe_prefix_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(episode["video_id"]))
    with tempfile.TemporaryDirectory(prefix=f"i87-{safe_prefix_id}-") as tmp:
        paths, timestamps, extraction_meta = prepare_episode_frames(
            episode, Path(tmp), max_stream_seconds=max_stream_seconds, fps=fps,
        )
        # InfiniPot-V / qwen_vl_utils caps frames at max_frames=768 (384 temporal units)
        if len(paths) > INFINIPOT_V_MAX_FRAMES:
            idx = np.linspace(0, len(paths) - 1, INFINIPOT_V_MAX_FRAMES).round().astype(int).tolist()
            paths = [paths[i] for i in idx]
            timestamps = [timestamps[i] for i in idx]
            extraction_meta["infinipot_capped_frames"] = len(paths)
        prepared = backend.prepare_video(
            paths,
            timestamps,
            min_pixels=model_cfg.min_pixels,
            max_pixels=model_cfg.max_pixels,
            raw_token_cap=int(raw_token_cap),
            sample_fps=fps,
        )
        temporal_patch = int(backend.model.config.vision_config.temporal_patch_size)
        schedule, unit_end_times = map_checkpoints_to_units(
            prepared, questions, temporal_patch_size=temporal_patch, only_zero_delay=only_zero,
        )
        max_needed_unit = max(schedule.keys())

        cursor = backend.start_video(prepared)
        if mode == "protokv":
            memory: Any = InstrumentedProtoKVMemory(
                memory_cfg, backend.num_layers, backend.num_kv_heads,
                backend.head_dim, device=backend.device, dtype=backend.dtype,
            )
        elif mode == "near":
            near_cfg = replace(model_cfg, near_tokens=budget)
            memory = make_memory(backend, cursor, near_cfg, "near")
        elif mode == "full_t0":
            full_cap = (max_needed_unit + 1) * prepared.tokens_per_unit + 16
            memory = make_memory(backend, cursor, model_cfg, "full", full_capacity=full_cap)
        else:
            raise ValueError(f"Unsupported mode: {mode}")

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

            if unit_idx not in schedule:
                continue

            before_digest = state_digest(memory)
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
            cuda_peak = int(torch.cuda.max_memory_allocated(backend.device)) if backend.device.type == "cuda" else None

            for q, delay_sec, tq in schedule[unit_idx]:
                sid = str(q["sample_id"])
                is_t0 = math.isclose(delay_sec, 0.0, abs_tol=1e-9)
                if is_t0:
                    t0_max_pos_t[sid] = cur_max_pos_t
                    if isinstance(memory, InstrumentedProtoKVMemory):
                        t0_snapshots[sid] = memory.snapshot_far_state()
                snap = t0_snapshots.get(sid)
                ref_pos_t = t0_max_pos_t.get(sid, cur_max_pos_t)
                near_pre_t0_frac = (
                    float((memory.near_positions[:, 0] <= ref_pos_t).float().mean().item())
                    if memory.num_near > 0 else 0.0
                )
                choices = q.get("choices")
                q_max_new = int(q.get("max_new_tokens", model_cfg.max_new_tokens))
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
                if mode == "protokv" and alt_mass_bias_modes:
                    for alt_bias in alt_mass_bias_modes:
                        if alt_bias == memory_cfg.mass_bias_mode:
                            continue
                        alt_ev = evaluate_question_diagnosed(
                            backend, memory, cursor, q["prompt"],
                            answer=q["answer"],
                            choices=choices,
                            max_new_tokens=q_max_new,
                            repetition_penalty=model_cfg.repetition_penalty,
                            mass_bias_mode_override=alt_bias,
                            capture_attention=False,
                            snapshot_t0=snap,
                            max_pos_t_at_t0=ref_pos_t,
                        )
                        alt_scored = score_prediction(
                            alt_ev["prediction"], q["answer"], q["scoring"],
                            choices=choices, choice_prediction=alt_ev["choice_prediction"],
                        )
                        alt_results[alt_bias] = {
                            "prediction": alt_ev["prediction"],
                            "answer_nll": alt_ev.get("answer_nll", alt_ev.get("nll")),
                            "choice_prediction": alt_ev["choice_prediction"],
                            **alt_scored,
                        }

                after_digest = state_digest(memory)
                if after_digest != before_digest:
                    raise RuntimeError(f"Query mutated memory state for {sid} at unit {unit_idx}")

                records.append({
                    "dataset": episode["dataset"],
                    "video_id": episode["video_id"],
                    "mode": mode,
                    "sample_id": sid,
                    "task": q["task"],
                    "question_type_group": q["question_type_group"],
                    "is_binary": bool(q.get("is_binary", str(q["task"]).endswith("(Y/N)"))),
                    "audit_tier": q.get("audit_tier", "unknown"),
                    "ultra_strict_keep": bool(q.get("ultra_strict_keep", False)),
                    "prompt_style": q.get("prompt_style", "unknown"),
                    "preprocessing_mode": preprocessing_mode,
                    "t0_seconds": float(q["t0_seconds"]),
                    "delay_seconds": float(delay_sec),
                    "tq_seconds": float(tq),
                    "unit_idx": int(unit_idx),
                    "unit_end_seconds": float(unit_end_times[unit_idx]),
                    "question": q["question"],
                    "answer": q["answer"],
                    "prediction": eval_res["prediction"],
                    "answer_nll": eval_res.get("answer_nll", eval_res.get("nll")),
                    "choice_prediction": eval_res["choice_prediction"],
                    "choice_nlls": eval_res.get("choice_nlls"),
                    "query_visual_tokens": query_visual_tokens,
                    "near_pre_t0_share": near_pre_t0_frac,
                    "cuda_peak_bytes": cuda_peak,
                    "storage_breakdown": storage_info,
                    "alt_mass_bias": alt_results,
                    **scored,
                })

        return {
            "dataset": episode["dataset"],
            "video_id": episode["video_id"],
            "mode": mode,
            "preprocessing_mode": preprocessing_mode,
            "raw_token_cap": int(raw_token_cap),
            "prepared_metadata": prepared.metadata,
            "extraction_metadata": extraction_meta,
            "encode_seconds": encode_sec,
            "update_seconds": update_sec,
            "wall_seconds": time.perf_counter() - t_start,
            "records": records,
        }


# ---------------------------------------------------------------------------
# 4. Official Flash-VStream 0-5 Rubric Judge Parser & Calibration Audit

def parse_flash_vstream_judge_output(raw_text: str) -> dict[str, Any]:
    """Parse Flash-VStream 0-5 judge output: ``{'pred': 'yes'/'no', 'score': 0..5}``.

    Handles Python dict literals, JSON objects, and regex fallbacks cleanly.
    """
    text = raw_text.strip()
    pred_str: str | None = None
    score_val: int | None = None
    parse_mode = "failed"

    # Attempt 1: extract {...} and ast.literal_eval / json.loads
    brace_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
    if brace_match:
        snippet = brace_match.group(0)
        for loader, label in ((ast.literal_eval, "python_dict"), (json.loads, "json")):
            try:
                obj = loader(snippet)
                if isinstance(obj, dict):
                    p = obj.get("pred")
                    s = obj.get("score")
                    if p is not None:
                        p_low = str(p).strip().lower()
                        if p_low in ("yes", "no"):
                            pred_str = p_low
                    if s is not None:
                        s_int = int(round(float(s)))
                        if 0 <= s_int <= 5:
                            score_val = s_int
                    if pred_str is not None and score_val is not None:
                        parse_mode = label
                        break
            except Exception:
                continue

    # Attempt 2: regex fallback
    if pred_str is None:
        m_pred = re.search(r"['\"]?pred['\"]?\s*[:=]\s*['\"]?(yes|no)\b", text, re.IGNORECASE)
        if m_pred:
            pred_str = m_pred.group(1).lower()
            parse_mode = "regex"
    if score_val is None:
        m_score = re.search(r"['\"]?score['\"]?\s*[:=]\s*['\"]?([0-5])\b", text, re.IGNORECASE)
        if m_score:
            score_val = int(m_score.group(1))
            parse_mode = "regex"

    # Official Flash-VStream convention: pred == 'yes' (typically score >= 3)
    if pred_str is not None:
        is_correct = pred_str == "yes"
    elif score_val is not None:
        is_correct = score_val >= 3
        pred_str = "yes" if is_correct else "no"
    else:
        is_correct = False

    return {
        "judge_pred": pred_str,
        "judge_score": score_val,
        "judge_correct": bool(is_correct),
        "judge_parse_ok": pred_str is not None and score_val is not None,
        "judge_parse_mode": parse_mode,
        "judge_raw_text": text,
    }


def make_judge_cache_key(question: str, answer: str, prediction: str) -> str:
    payload = json.dumps(
        {
            "prompt_sha256": FLASH_VSTREAM_JUDGE_PROMPT_SHA256,
            "question": question.strip(),
            "answer": answer.strip(),
            "prediction": prediction.strip(),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def judge_single_flash_vstream(
    backend: QwenVideoBackend,
    *,
    question: str,
    answer: str,
    prediction: str,
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Grade one (question, answer, prediction) triple with local Qwen2.5-VL-7B."""
    key = make_judge_cache_key(question, answer, prediction)
    if key in cache:
        return dict(cache[key])

    user_text = FLASH_VSTREAM_JUDGE_USER_TEMPLATE.format(
        question=question.strip(),
        answer=answer.strip(),
        pred=prediction.strip(),
    )
    prompt = format_text_only_chat(
        user_text,
        system_prompt=FLASH_VSTREAM_JUDGE_SYSTEM_PROMPT,
    )
    raw = generate_text_only_greedy(
        backend, prompt, max_new_tokens=48,
    )
    raw_text = str(raw["prediction"]) if isinstance(raw, dict) else str(raw)
    parsed = parse_flash_vstream_judge_output(raw_text)
    cache[key] = parsed
    return dict(parsed)


def compute_calibration_audit(
    audited_items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Compute FP rate, FN rate, precision, recall, and calibrated accuracy
    from manual/rule spot-check audit entries.

    Each entry must have boolean ``judge_correct`` and ``manual_correct``.
    """
    tp = fp = tn = fn = 0
    for item in audited_items:
        jc = bool(item["judge_correct"])
        mc = bool(item["manual_correct"])
        if jc and mc:
            tp += 1
        elif jc and not mc:
            fp += 1
        elif not jc and not mc:
            tn += 1
        else:
            fn += 1

    n = tp + fp + tn + fn
    pos_pred = tp + fp
    pos_true = tp + fn
    neg_true = tn + fp

    fp_rate = (fp / neg_true) if neg_true > 0 else 0.0
    fn_rate = (fn / pos_true) if pos_true > 0 else 0.0
    false_discovery_rate = (fp / pos_pred) if pos_pred > 0 else 0.0
    precision = (tp / pos_pred) if pos_pred > 0 else 0.0
    recall = (tp / pos_true) if pos_true > 0 else 0.0
    agreement = ((tp + tn) / n) if n > 0 else 0.0

    return {
        "n_audited": n,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "fp_rate": fp_rate,
        "fn_rate": fn_rate,
        "false_discovery_rate": false_discovery_rate,
        "precision": precision,
        "recall": recall,
        "agreement_rate": agreement,
        "judge_positive_rate": (pos_pred / n) if n > 0 else 0.0,
        "manual_positive_rate": (pos_true / n) if n > 0 else 0.0,
    }


def build_stratified_spot_check_sample(
    records: Sequence[Mapping[str, Any]],
    *,
    max_items: int = 40,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Build a balanced stratified spot-check sample of open-ended predictions."""
    oe = [r for r in records if not bool(r.get("is_binary", str(r.get("task", "")).endswith("(Y/N)")))]
    pos = [r for r in oe if bool(r.get("judge_correct"))]
    neg = [r for r in oe if not bool(r.get("judge_correct"))]
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)
    half = max_items // 2
    selected = pos[:half] + neg[: max_items - min(half, len(pos))]
    if len(selected) < max_items:
        rem = pos[half:] + neg[max_items - min(half, len(pos)) :]
        selected.extend(rem[: max_items - len(selected)])
    out = []
    for r in selected:
        out.append({
            "dataset": r.get("dataset"),
            "mode": r.get("mode"),
            "delay_seconds": r.get("delay_seconds"),
            "sample_id": r.get("sample_id"),
            "video_id": r.get("video_id"),
            "task": r.get("task"),
            "question": r.get("question"),
            "answer": r.get("answer"),
            "prediction": r.get("prediction"),
            "judge_correct": bool(r.get("judge_correct", False)),
            "judge_score": r.get("judge_score"),
            "lexical_token_f1": r.get("lexical_token_f1"),
            "lexical_rouge_l_f1": r.get("lexical_rouge_l_f1"),
            "manual_correct": None,
            "audit_note": "",
        })
    return out


# ---------------------------------------------------------------------------
# 5. Record flattening & THREE-track statistical aggregation

_ALT_STRIP_EXACT_FIELDS: frozenset[str] = frozenset({
    "prediction",
    "answer_nll",
    "nll",
    "choice_prediction",
    "choice_nlls",
    "strict_correct",
    "official_correct",
    "parsed_answer",
    "lead_parsed_answer",
    "nll_choice_correct",
    "token_f1",
    "rouge_l_f1",
    "exact_match",
    "normalized_exact",
    "degenerate_repetition",
    "generation_anomaly",
    "anomaly",
    "attention_diagnostics",
    "attention_summary",
    "ttft_seconds",
    "e2e_latency_seconds",
    "generated_ids",
    "alt_mass_bias",
    "alt_mass_bias_results",
})

_ALT_STRIP_PREFIXES: tuple[str, ...] = ("judge_", "lexical_")


def _strip_answer_dependent_fields(record: Mapping[str, Any]) -> dict[str, Any]:
    """Copy only shared input/context metadata, stripping answer/judge/lexical fields."""
    return {
        k: v
        for k, v in record.items()
        if k not in _ALT_STRIP_EXACT_FIELDS and not k.startswith(_ALT_STRIP_PREFIXES)
    }


def expand_records_with_diagnostics(
    records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Expand records so unmodified Paper ProtoKV (log_mass) and read-only
    diagnostics (split_log_mass, zero) are clearly separated mode rows.

    Guarantees:
      - Separates raw input duplicate inspection from nested-diagnostic
        de-duplication:
        * Conflicting raw duplicates (same ``(mode, delay_seconds, sample_id)``
          with differing predictions/scores/correctness/NLL) immediately raise
          ``ValueError`` mentioning both ``duplicate`` and ``conflict``.
        * Identical raw duplicates are NEVER silently dropped (all raw rows are
          preserved so downstream completeness verification detects
          ``duplicate_count > 0`` and fails strictly).
      - When a top-level diagnostic row (``protokv_diag_*``) coexists with a
        parent row's nested ``alt_mass_bias`` / ``alt_mass_bias_results``, no
        synthetic duplicate is emitted AND both are cross-checked; any
        contradiction raises ``ValueError``.
      - Zero inheritance of answer-dependent / ``judge_*`` / ``lexical_*`` /
        ``degenerate_repetition`` / ``token_f1`` fields from base ``protokv``.
      - Recomputes lexical metrics from each diagnostic arm's own prediction.
      - Preserves explicit valid ``judge_*`` fields if carried by the alt entry itself.
      - Never mutates input record dicts.
    """
    raw_dup_info = inspect_record_duplicates(records)
    if raw_dup_info["conflicting_duplicate_count"] > 0:
        sample = list(raw_dup_info["conflicts"].items())[:5]
        raise ValueError(
            f"Conflicting duplicate raw record(s) detected before expansion "
            f"({raw_dup_info['conflicting_duplicate_count']} conflicting key(s)): {sample}"
        )

    raw_rows_by_key: dict[tuple[str, float, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        key = (
            str(r["mode"]),
            round(float(r.get("delay_seconds", 0.0)), 3),
            str(r["sample_id"]),
        )
        raw_rows_by_key[key].append(r)

    generated_diag_keys: set[tuple[str, float, str]] = set()
    expanded: list[dict[str, Any]] = []

    for r in records:
        base = dict(r)
        alt_res = r.get("alt_mass_bias_results")
        alt_leg = r.get("alt_mass_bias")
        alt_map: dict[str, Mapping[str, Any]] = {}
        if isinstance(alt_res, Mapping):
            for k, v in alt_res.items():
                if isinstance(v, Mapping):
                    alt_map[str(k)] = v
        if isinstance(alt_leg, Mapping):
            for k, v in alt_leg.items():
                if not isinstance(v, Mapping):
                    continue
                ks = str(k)
                if ks in alt_map:
                    nested_diffs = find_record_outcome_conflicts(
                        alt_map[ks], v, allow_post_judge_enrichment_on_b=False
                    )
                    if nested_diffs:
                        raise ValueError(
                            f"Conflicting duplicate nested diagnostic entries on "
                            f"({base['mode']}, {round(float(base.get('delay_seconds', 0.0)), 3)}, {base['sample_id']}) "
                            f"between alt_mass_bias_results[{ks!r}] and alt_mass_bias[{ks!r}]: {'; '.join(nested_diffs)}"
                        )
                else:
                    alt_map[ks] = v

        base.setdefault("is_unmodified_paper_baseline", base.get("mode") == "protokv")
        base.setdefault("is_diagnostic_override", False)
        if "alt_mass_bias" in base:
            base["alt_mass_bias"] = {}
        if "alt_mass_bias_results" in base:
            base["alt_mass_bias_results"] = {}

        # Preserve EVERY raw input row so identical raw duplicates reach completeness checks.
        expanded.append(base)

        if base.get("mode") == "protokv" and alt_map:
            for alt_mode, alt_vals in alt_map.items():
                diag_mode = f"protokv_diag_{alt_mode}"
                diag_key = (
                    diag_mode,
                    round(float(base.get("delay_seconds", 0.0)), 3),
                    str(base["sample_id"]),
                )
                if diag_key in raw_rows_by_key:
                    for existing_diag in raw_rows_by_key[diag_key]:
                        diffs = find_record_outcome_conflicts(
                            alt_vals,
                            existing_diag,
                            allow_post_judge_enrichment_on_b=True,
                        )
                        if diffs:
                            raise ValueError(
                                f"Conflicting duplicate/nested diagnostic record for key {diag_key}: "
                                f"expanded top-level row contradicts nested {alt_mode!r} entry "
                                f"({'; '.join(diffs)})"
                            )
                    continue
                if diag_key in generated_diag_keys:
                    continue

                alt_row = _strip_answer_dependent_fields(base)
                alt_row["mode"] = diag_mode
                alt_row["is_unmodified_paper_baseline"] = False
                alt_row["is_diagnostic_override"] = True
                alt_row["diagnostic_mass_bias_mode"] = alt_mode
                alt_row["alt_mass_bias"] = {}
                alt_row["alt_mass_bias_results"] = {}
                for k, v in alt_vals.items():
                    alt_row[k] = v

                is_bin = bool(alt_row.get("is_binary", str(alt_row.get("task", "")).endswith("(Y/N)")))
                if not is_bin and "prediction" in alt_row and "answer" in alt_row:
                    lex = score_open_ended_lexical(str(alt_row["prediction"]), str(alt_row["answer"]))
                    tok_f1 = float(lex.get("token_f1", 0.0))
                    alt_row["lexical_token_f1"] = tok_f1
                    alt_row["token_f1"] = tok_f1
                    alt_row["lexical_rouge_l_f1"] = float(lex.get("rouge_l_f1", 0.0))
                    alt_row["lexical_exact"] = bool(lex.get("exact_match", lex.get("normalized_exact", False)))
                    alt_row["degenerate_repetition"] = bool(lex.get("degenerate_repetition", False))

                expanded.append(alt_row)
                generated_diag_keys.add(diag_key)
    return expanded


def compute_unified_correctness(
    rec: Mapping[str, Any],
    *,
    allow_unjudged_fallback: bool = False,
) -> bool:
    """Primary unified correctness for 3-type retrospective union:
    - Binary (Whether Something Happened / Order Judging): exact yes/no match
    - Open-ended (What event order): Flash-VStream 0-5 judge correctness.
      In judged mode (default ``allow_unjudged_fallback=False``), unjudged
      open-ended rows raise ``ValueError`` instead of silently coercing to
      ``False`` or lexical fallback.
    """
    is_bin = bool(rec.get("is_binary", str(rec.get("task", "")).endswith("(Y/N)")))
    if is_bin:
        return bool(rec.get("strict_correct", rec.get("official_correct", False)))
    if "judge_correct" in rec and rec["judge_correct"] is not None:
        return bool(rec["judge_correct"])
    if allow_unjudged_fallback:
        return bool(rec.get("official_correct", False))
    raise ValueError(
        f"Unjudged open-ended record encountered in judged mode: "
        f"mode={rec.get('mode')!r}, sample_id={rec.get('sample_id')!r}, "
        f"delay_seconds={rec.get('delay_seconds')!r} (missing judge_correct)."
    )


def summarize_bucket_3tracks(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 0,
    allow_unjudged_fallback: bool = False,
) -> dict[str, Any]:
    """Summarize a bucket of records across all three transparent metric tracks."""
    if not rows:
        return {"n": 0, "n_videos": 0}

    n = len(rows)
    by_vid: dict[str, list[float]] = defaultdict(list)
    uni_flags: list[float] = []
    for r in rows:
        flag = 1.0 if compute_unified_correctness(r, allow_unjudged_fallback=allow_unjudged_fallback) else 0.0
        uni_flags.append(flag)
        by_vid[str(r["video_id"])].append(flag)
    vids = sorted(by_vid)
    uni_mean = float(np.mean(uni_flags))
    uni_ci = video_cluster_bootstrap_ci(by_vid, n_boot=n_boot, seed=seed)

    bin_rows = [r for r in rows if bool(r.get("is_binary", str(r.get("task", "")).endswith("(Y/N)")))]
    oe_rows = [r for r in rows if not bool(r.get("is_binary", str(r.get("task", "")).endswith("(Y/N)")))]

    # Track (a): Exact binary/yes-no accuracy
    bin_acc = (
        float(np.mean([1.0 if bool(r.get("strict_correct", False)) else 0.0 for r in bin_rows]))
        if bin_rows else None
    )
    bin_unparsed = (
        sum(1 for r in bin_rows if r.get("parsed_answer") is None)
        if bin_rows else 0
    )

    # Track (b): Flash-VStream 0-5 rubric accuracy & mean 0-5 score on open-ended (and all judged)
    oe_judged = [r for r in oe_rows if r.get("judge_correct") is not None]
    if oe_rows and len(oe_judged) != len(oe_rows) and not allow_unjudged_fallback:
        raise ValueError(
            f"Unjudged open-ended rows in bucket: {len(oe_rows) - len(oe_judged)}/{len(oe_rows)} missing judge_correct."
        )
    oe_judge_acc = (
        float(np.mean([1.0 if bool(r["judge_correct"]) else 0.0 for r in oe_judged]))
        if oe_judged else None
    )
    oe_scores = [float(r["judge_score"]) for r in oe_judged if r.get("judge_score") is not None]
    oe_mean_score = float(np.mean(oe_scores)) if oe_scores else None
    oe_f1s = [float(r["lexical_token_f1"]) for r in oe_rows if r.get("lexical_token_f1") is not None]
    oe_mean_f1 = float(np.mean(oe_f1s)) if oe_f1s else None

    # Track (c): Teacher-forced Answer NLL + per-task-type breakdown
    def _get_nll(rec: Mapping[str, Any]) -> float | None:
        val = rec.get("answer_nll")
        if val is None:
            val = rec.get("nll")
        if val is not None and math.isfinite(float(val)):
            return float(val)
        return None

    nlls = [v for r in rows if (v := _get_nll(r)) is not None]
    mean_nll = float(np.mean(nlls)) if nlls else None

    pre_t0 = [
        float(val)
        for r in rows
        if (val := r.get("near_pre_t0_share", r.get("near_pre_t0_token_frac"))) is not None
    ]
    mean_pre_t0 = float(np.mean(pre_t0)) if pre_t0 else None

    per_task: dict[str, dict[str, Any]] = {}
    for task_name in RVS_RETROSPECTIVE_3TYPES:
        t_rows = [r for r in rows if str(r.get("task")) == task_name]
        if not t_rows:
            continue
        t_flags = [
            1.0 if compute_unified_correctness(r, allow_unjudged_fallback=allow_unjudged_fallback) else 0.0
            for r in t_rows
        ]
        t_nlls = [v for r in t_rows if (v := _get_nll(r)) is not None]
        t_scores = [float(r["judge_score"]) for r in t_rows if r.get("judge_score") is not None]
        per_task[task_name] = {
            "n": len(t_rows),
            "acc": float(np.mean(t_flags)),
            "mean_nll": float(np.mean(t_nlls)) if t_nlls else None,
            "mean_judge_score": float(np.mean(t_scores)) if t_scores else None,
        }

    return {
        "n": n,
        "n_videos": len(vids),
        "union_3type_acc": uni_mean,
        "union_3type_ci95_low": uni_ci["ci95_low"],
        "union_3type_ci95_high": uni_ci["ci95_high"],
        "binary_n": len(bin_rows),
        "binary_exact_acc": bin_acc,
        "binary_unparsed_count": bin_unparsed,
        "open_ended_n": len(oe_rows),
        "open_ended_judge_acc": oe_judge_acc,
        "open_ended_mean_score_0_5": oe_mean_score,
        "open_ended_mean_token_f1": oe_mean_f1,
        "mean_answer_nll": mean_nll,
        "mean_near_pre_t0_share": mean_pre_t0,
        "per_task": per_task,
    }


def compute_paired_contrast_vs_swa(
    cand_rows: Sequence[Mapping[str, Any]],
    swa_rows: Sequence[Mapping[str, Any]],
    *,
    n_boot: int = 10000,
    seed: int = 0,
    allow_unjudged_fallback: bool = False,
) -> dict[str, Any]:
    """Compute paired video-cluster delta, 95% CI, McNemar p, and cluster sign-flip p."""
    cand_by_id = {str(r["sample_id"]): r for r in cand_rows}
    swa_by_id = {str(r["sample_id"]): r for r in swa_rows}
    common = sorted(set(cand_by_id) & set(swa_by_id))
    if not common:
        return {"n_paired": 0}

    vids = [str(cand_by_id[s]["video_id"]) for s in common]
    c_flags = [
        1.0 if compute_unified_correctness(cand_by_id[s], allow_unjudged_fallback=allow_unjudged_fallback) else 0.0
        for s in common
    ]
    s_flags = [
        1.0 if compute_unified_correctness(swa_by_id[s], allow_unjudged_fallback=allow_unjudged_fallback) else 0.0
        for s in common
    ]
    diffs = [c - s for c, s in zip(c_flags, s_flags)]
    diffs_by_vid: dict[str, list[float]] = defaultdict(list)
    for v, df in zip(vids, diffs):
        diffs_by_vid[v].append(df)

    a_only = sum(1 for c, s in zip(c_flags, s_flags) if c > 0.5 and s < 0.5)
    b_only = sum(1 for c, s in zip(c_flags, s_flags) if s > 0.5 and c < 0.5)
    ci_dict = video_cluster_bootstrap_ci(diffs_by_vid, n_boot=n_boot, seed=seed)
    sign_flip_p = video_cluster_sign_flip_p(diffs_by_vid)
    mcnemar_p = exact_mcnemar_p(a_only, b_only)

    nll_diffs = []
    for s in common:
        cn = cand_by_id[s].get("answer_nll", cand_by_id[s].get("nll"))
        sn = swa_by_id[s].get("answer_nll", swa_by_id[s].get("nll"))
        if cn is not None and sn is not None and math.isfinite(float(cn)) and math.isfinite(float(sn)):
            nll_diffs.append(float(cn) - float(sn))

    return {
        "n_paired": len(common),
        "n_videos": len(set(vids)),
        "delta_acc": float(np.mean(diffs)),
        "delta_ci95_low": ci_dict["ci95_low"],
        "delta_ci95_high": ci_dict["ci95_high"],
        "cand_only_correct": a_only,
        "swa_only_correct": b_only,
        "mcnemar_p": float(mcnemar_p),
        "cluster_sign_flip_p": float(sign_flip_p),
        "delta_nll": float(np.mean(nll_diffs)) if nll_diffs else None,
    }


def verify_record_completeness(
    records: Sequence[Mapping[str, Any]],
    expected_sample_ids: Sequence[str] = (),
    expected_modes: Sequence[str] = (),
    expected_delays_by_mode: Mapping[str, Sequence[float]] | None = None,
    *,
    expected_keys: set[tuple[str, float, str]] | None = None,
    strict: bool = False,
    context: str = "run_rvs",
) -> dict[str, Any]:
    """Verify 0 missing, 0 extra, and 0 duplicate (mode, delay_seconds, sample_id) records."""
    if expected_keys is None:
        delays_map = expected_delays_by_mode or {}
        expected_keys = {
            (str(mode), round(float(d), 3), str(sid))
            for mode in expected_modes
            for d in delays_map.get(mode, ())
            for sid in expected_sample_ids
        }
    report = verify_plan_completeness(
        records,
        expected_keys,
        strict=strict,
        context=context,
    )
    return {
        **report,
        "total_records": len(records),
    }


# ---------------------------------------------------------------------------
# 6. Styled Visual Summary Table PNG & Delay-Curve Plot

def render_styled_summary_table_png(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    title: str,
    subtitle: str,
    output_path: Path,
    cell_tones: Sequence[Sequence[str]] | None = None,
) -> Path:
    """Render a publication-grade styled table PNG:
    1. Explicit vertical & horizontal borders + outer frame
    2. Shaded header background with high-contrast bold text
    3. Alternating zebra-stripe row shading
    4. Generous padding with zero clipping
    5. Human-readable headers
    6. Consistent green/red/amber/gray tone coding + visible legend
    7. Unified precision & units
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_rows = len(rows)
    n_cols = len(headers)
    col_chars = [max(len(str(headers[c])), *(len(str(r[c])) for r in rows)) if rows else len(str(headers[c])) for c in range(n_cols)]
    total_chars = max(1, sum(col_chars))
    col_widths = [max(0.06, (c + 3) / (total_chars + 3 * n_cols)) for c in col_chars]
    width_sum = sum(col_widths)
    col_widths = [w / width_sum for w in col_widths]

    fig_w = max(12.0, min(22.0, total_chars * 0.13 + 2.5))
    fig_h = max(3.6, 1.8 + 0.48 * (n_rows + 1))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    ax.axis("off")

    tone_bg = {
        "green": "#E6F4EA",
        "red": "#FCE8E6",
        "amber": "#FEF7E0",
        "gray": "#F1F3F4",
        "neutral": None,
    }
    tone_fg = {
        "green": "#137333",
        "red": "#C5221F",
        "amber": "#B06000",
        "gray": "#3C4043",
        "neutral": "#202124",
    }

    table = ax.table(
        cellText=rows,
        colLabels=headers,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.65)

    for (r_idx, c_idx), cell in table.get_celld().items():
        cell.set_edgecolor("#BDC1C6")
        cell.set_linewidth(0.8)
        if r_idx == 0:
            cell.set_facecolor("#1A365D")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
            cell.set_linewidth(1.1)
        else:
            zebra = "#FFFFFF" if (r_idx % 2 == 1) else "#F8F9FA"
            tone = (
                cell_tones[r_idx - 1][c_idx]
                if cell_tones is not None and r_idx - 1 < len(cell_tones) and c_idx < len(cell_tones[r_idx - 1])
                else "neutral"
            )
            bg = tone_bg.get(tone) or zebra
            fg = tone_fg.get(tone, "#202124")
            cell.set_facecolor(bg)
            cell.set_text_props(color=fg, fontweight="bold" if tone in ("green", "red") else "normal")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.97, color="#1A202C")
    ax.set_title(subtitle, fontsize=9.5, color="#4A5568", pad=10)
    legend_text = (
        "Color Legend:  Green = Statistically significant gain vs SWA  |  "
        "Red = Regression / collapse  |  Amber = Non-significant / caution  |  Gray = Reference / baseline"
    )
    fig.text(0.5, 0.02, legend_text, ha="center", fontsize=8.5, color="#4A5568")
    plt.tight_layout(rect=[0.01, 0.05, 0.99, 0.92])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    return output_path


def render_delay_curves_png(
    summary: Mapping[str, Any],
    *,
    output_path: Path,
) -> Path:
    """Plot RVS-Ego & RVS-Movie 3-type retrospective union delay curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    datasets = [ds for ds in ("rvs_ego", "rvs_movie") if ds in summary.get("datasets", {})]
    if not datasets:
        datasets = list(summary.get("datasets", {}).keys())
    ncols = max(1, len(datasets))
    fig, axes = plt.subplots(1, ncols, figsize=(7.0 * ncols, 4.8), dpi=160)
    if ncols == 1:
        axes = [axes]

    mode_styles = {
        "near": ("SWA 24k (Baseline)", "#4A5568", "o", "-"),
        "protokv": ("Unmodified Paper ProtoKV 24k (log_mass, PQ)", "#D62728", "s", "-"),
        "protokv_diag_split_log_mass": ("Diag Read-Only: split_log_mass", "#2B6CB0", "^", "--"),
        "protokv_diag_zero": ("Diag Read-Only: zero bias", "#38A169", "d", ":"),
    }

    for ax, ds in zip(axes, datasets):
        ds_info = summary["datasets"][ds]
        union_buckets = ds_info.get("subsets", {}).get("union_3type", {})
        for mode, (label, color, marker, ls) in mode_styles.items():
            if mode not in union_buckets:
                continue
            pts = sorted(
                ((float(d_str) / 60.0, stats) for d_str, stats in union_buckets[mode].items()),
                key=lambda x: x[0],
            )
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1]["union_3type_acc"] * 100.0 for p in pts]
            ax.plot(xs, ys, label=label, color=color, marker=marker, linestyle=ls, linewidth=2.0)

        # Reference lines from Paper Table 1 / Fig. 3
        ref = PAPER_REFERENCE_METRICS.get(ds, {})
        if "swa_0m_table1_pct" in ref:
            ax.axhline(ref["swa_0m_table1_pct"], color="#718096", linestyle=":", alpha=0.7,
                       label=f"Paper Table 1 SWA (0m): {ref['swa_0m_table1_pct']:.1f}%")
        if "protokv_0m_table1_pct" in ref:
            ax.axhline(ref["protokv_0m_table1_pct"], color="#E53E3E", linestyle=":", alpha=0.6,
                       label=f"Paper Table 1 ProtoKV (0m): {ref['protokv_0m_table1_pct']:.1f}%")

        ax.set_title(f"{ds.upper().replace('_', '-')} (3-Type Retrospective Union, 24k)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Query Delay Δ (minutes)", fontsize=10)
        ax.set_ylabel("3-Type Union Accuracy (%)", fontsize=10)
        ax.set_ylim(0, 100)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("RVS Official 3-Type Retrospective Union reproduction", fontsize=12.5, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


# ---------------------------------------------------------------------------
# 7. CLI Subcommands

def cmd_build_manifests(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifests = build_rvs_3type_manifests(
        rvs_movie_qa=Path(args.rvs_movie_qa) if args.rvs_movie_qa else None,
        rvs_movie_frames=Path(args.rvs_movie_frames) if args.rvs_movie_frames else None,
        rvs_movie_delays=args.rvs_movie_delays,
        rvs_ego_qa=Path(args.rvs_ego_qa) if args.rvs_ego_qa else None,
        rvs_ego_json=Path(args.rvs_ego_json) if args.rvs_ego_json else None,
        rvs_ego_frames=Path(args.rvs_ego_frames) if args.rvs_ego_frames else None,
        rvs_ego_delays=args.rvs_ego_delays,
        prompt_style=args.prompt_style,
        max_new_tokens_override=args.max_new_tokens,
    )
    summary = {}
    for ds, man in manifests.items():
        out_path = out_dir / f"{ds}_3type_{args.prompt_style}.json"
        atomic_json(out_path, man)
        summary[ds] = {
            "path": str(out_path),
            "total_questions": man["total_questions"],
            "total_videos": man["total_videos"],
            "delays_seconds": man["delays_seconds"],
            "task_counts": man["task_counts"],
            "audit_tier_counts": man["audit_tier_counts"],
            "prompt_style": man["prompt_style"],
        }
    atomic_json(out_dir / f"manifests_summary_{args.prompt_style}.json", summary)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _run_manifest_modes(
    *,
    manifest_path: Path,
    config_path: Path,
    output_dir: Path,
    modes: Sequence[str],
    fps: float,
    preprocessing_mode: str,
    raw_token_cap: int,
    alt_mass_bias: Sequence[str],
    device: str | None,
    min_pixels: int | None,
    max_pixels: int | None,
    max_new_tokens: int | None,
    max_videos: int | None,
    capture_attention: bool = False,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    rec_dir = output_dir / "video_records"
    rec_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    model_cfg, memory_cfg = load_unmodified_paper_24k_configs(
        config_path,
        device=device,
        min_pixels_override=min_pixels,
        max_pixels_override=max_pixels,
        max_new_tokens_override=max_new_tokens,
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

    episodes = manifest["episodes"]
    if max_videos is not None:
        episodes = episodes[: int(max_videos)]

    tok_meta = compute_effective_max_new_tokens(
        episodes,
        base_default=model_cfg.max_new_tokens,
        override=max_new_tokens,
    )
    identity_by_mode: dict[str, str] = {}
    for mode in modes:
        _, id_sha = compute_run_identity(
            runner="run_rvs",
            mode=mode,
            manifest_path_or_dict=manifest_path,
            episodes=episodes,
            only_zero_delay=(mode == "full_t0"),
            model_config=model_cfg,
            memory_config=memory_cfg,
            seed=model_cfg.seed,
            fps=fps,
            preprocessing_mode=preprocessing_mode,
            raw_token_cap=raw_token_cap,
            resolution={"min_pixels": model_cfg.min_pixels, "max_pixels": model_cfg.max_pixels},
            budget_tokens=memory_cfg.context_tokens,
            prompt_style=str(manifest.get("prompt_style", "unknown")),
            base_max_new_tokens=tok_meta["base_default_max_new_tokens"],
            effective_max_new_tokens=tok_meta["effective_max_new_tokens_values"],
            alt_mass_bias_modes=alt_mass_bias if mode == "protokv" else (),
            extra_code_paths=[Path(__file__)],
        )
        identity_by_mode[mode] = id_sha

    all_records: list[dict[str, Any]] = []
    t0_all = time.perf_counter()

    for mode in modes:
        mode_sha = identity_by_mode[mode]
        for ep in episodes:
            vid = str(ep["video_id"])
            safe_vid = re.sub(r"[^A-Za-z0-9_.-]+", "_", vid)
            ckpt = rec_dir / f"{mode}__{safe_vid}.json"
            existing = validate_checkpoint_for_resume(
                ckpt,
                mode_sha,
                expected_video_id=vid,
                expected_mode=mode,
            )
            if existing is not None:
                payload = existing
                print(f"RESUME {manifest['dataset']} {mode} {vid} ({len(payload['records'])} recs)", flush=True)
            else:
                print(f"RUN {manifest['dataset']} {mode} {vid} ({len(ep['questions'])} Qs, preproc={preprocessing_mode})", flush=True)
                payload = run_video_eval_with_preprocessing(
                    backend,
                    ep,
                    model_cfg,
                    memory_cfg,
                    mode,
                    fps=fps,
                    preprocessing_mode=preprocessing_mode,
                    raw_token_cap=raw_token_cap,
                    alt_mass_bias_modes=alt_mass_bias if mode == "protokv" else (),
                    capture_attention=capture_attention,
                )
                # Ensure prompt_style/audit_tier/is_binary metadata is present on every record
                q_by_sid = {str(q["sample_id"]): q for q in ep["questions"]}
                for rec in payload["records"]:
                    qmeta = q_by_sid.get(str(rec["sample_id"]), {})
                    rec.setdefault("is_binary", bool(qmeta.get("is_binary", str(rec.get("task", "")).endswith("(Y/N)"))))
                    rec.setdefault("audit_tier", qmeta.get("audit_tier", "unknown"))
                    rec.setdefault("ultra_strict_keep", bool(qmeta.get("ultra_strict_keep", False)))
                    rec.setdefault("prompt_style", qmeta.get("prompt_style", manifest.get("prompt_style", "unknown")))
                    rec.setdefault("preprocessing_mode", preprocessing_mode)
                write_checkpoint_atomic(ckpt, payload, identity_sha256=mode_sha)
            all_records.extend(payload["records"])

    expected_keys = build_expected_plan(
        manifest["episodes"],
        modes=modes,
        zero_delay_only_modes=("full_t0",),
        max_videos=max_videos,
    )
    completeness = verify_plan_completeness(
        all_records,
        expected_keys,
        strict=True,
        context=f"run_rvs:{manifest['dataset']}",
    )

    atomic_jsonl(output_dir / "records.jsonl", all_records)
    manifest_sha = sha256(manifest_path)
    plan_delays = sorted({
        round(float(d), 3)
        for ep in episodes
        for q in ep.get("questions", [])
        for d in q.get("delays_seconds", [0.0])
    })
    active_video_ids = [str(ep["video_id"]) for ep in episodes]
    planned_diag_modes = (
        [
            f"protokv_diag_{a}"
            for a in alt_mass_bias
            if str(a) != str(memory_cfg.mass_bias_mode)
        ]
        if "protokv" in modes
        else []
    )
    execution_plan = {
        "schema_version": "execution_plan_v1",
        "dataset": manifest["dataset"],
        "manifest_path": str(manifest_path),
        "manifest_resolved_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha,
        "modes": list(modes),
        "alt_mass_bias": list(alt_mass_bias),
        "diagnostic_modes": planned_diag_modes,
        "max_videos": int(max_videos) if max_videos is not None else None,
        "active_video_ids": active_video_ids,
        "delays_seconds": plan_delays,
        "zero_delay_only_modes": ["full_t0"],
        "source_run_dir": str(output_dir),
    }
    atomic_json(output_dir / "execution_plan.json", execution_plan)

    prov = {
        "status": "completed",
        "dataset": manifest["dataset"],
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha,
        "config_path": str(config_path),
        "modes": list(modes),
        "max_videos": int(max_videos) if max_videos is not None else None,
        "active_video_ids": active_video_ids,
        "delays_seconds": plan_delays,
        "diagnostic_modes": planned_diag_modes,
        "execution_plan": execution_plan,
        "fps": float(fps),
        "preprocessing_mode": preprocessing_mode,
        "raw_token_cap": int(raw_token_cap),
        "alt_mass_bias": list(alt_mass_bias),
        "identity_sha256_by_mode": identity_by_mode,
        **tok_meta,
        "completeness": completeness,
        "model": asdict(model_cfg),
        "memory": asdict(memory_cfg),
        "total_records": len(all_records),
        "wall_seconds": time.perf_counter() - t0_all,
        "environment": environment(),
    }
    append_launch_provenance(output_dir / "run_provenance.json", prov)
    return prov


def cmd_stage1_align(args: argparse.Namespace) -> None:
    prov = _run_manifest_modes(
        manifest_path=Path(args.manifest),
        config_path=Path(args.config),
        output_dir=Path(args.output),
        modes=args.modes,
        fps=args.fps,
        preprocessing_mode=args.preprocessing_mode,
        raw_token_cap=args.raw_token_cap,
        alt_mass_bias=(),
        device=args.device,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        max_new_tokens=args.max_new_tokens,
        max_videos=args.max_videos,
        capture_attention=args.capture_attention,
    )
    print(json.dumps({"stage": "stage1_align", "total_records": prov["total_records"], "wall_seconds": prov["wall_seconds"]}, indent=2))


def cmd_stage2_sweep(args: argparse.Namespace) -> None:
    prov = _run_manifest_modes(
        manifest_path=Path(args.manifest),
        config_path=Path(args.config),
        output_dir=Path(args.output),
        modes=args.modes,
        fps=args.fps,
        preprocessing_mode=args.preprocessing_mode,
        raw_token_cap=args.raw_token_cap,
        alt_mass_bias=args.alt_mass_bias,
        device=args.device,
        min_pixels=args.min_pixels,
        max_pixels=args.max_pixels,
        max_new_tokens=args.max_new_tokens,
        max_videos=args.max_videos,
        capture_attention=args.capture_attention,
    )
    print(json.dumps({"stage": "stage2_sweep", "total_records": prov["total_records"], "wall_seconds": prov["wall_seconds"]}, indent=2))


def _normalize_diag_mode_names(raw_names: Sequence[str], *, base_bias: str = "log_mass") -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_names:
        name = str(item).strip()
        if not name or name == base_bias:
            continue
        norm = name if name.startswith("protokv_diag_") else f"protokv_diag_{name}"
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _extract_execution_plan_from_dir(source_dir: Path) -> tuple[dict[str, Any] | None, dict[str, Any] | None, str | None]:
    """Load sidecar execution_plan.json / run_provenance.json (never inferring from records)."""
    plan_path = source_dir / "execution_plan.json"
    prov_path = source_dir / "run_provenance.json"
    judge_meta_path = source_dir / "judge_metadata.json"

    prov_data: dict[str, Any] | None = None
    if prov_path.is_file():
        try:
            loaded = json.loads(prov_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Unreadable run_provenance.json at {prov_path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid run_provenance.json at {prov_path}: expected JSON object.")
        prov_data = loaded

    if plan_path.is_file():
        try:
            plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Unreadable execution_plan.json at {plan_path}: {exc}") from exc
        if not isinstance(plan_data, dict):
            raise ValueError(f"Invalid execution_plan.json at {plan_path}: expected JSON object.")
        if prov_data is not None:
            p_sha = prov_data.get("manifest_sha256")
            e_sha = plan_data.get("manifest_sha256")
            if p_sha and e_sha and str(p_sha) != str(e_sha):
                raise ValueError(
                    f"Sidecar plan conflict in {source_dir}: execution_plan.json manifest_sha256 "
                    f"({e_sha}) != run_provenance.json manifest_sha256 ({p_sha})."
                )
        return plan_data, prov_data, "sidecar_execution_plan"

    if prov_data is not None:
        embedded = prov_data.get("execution_plan")
        if isinstance(embedded, dict):
            return dict(embedded), prov_data, "sidecar_run_provenance"
        base_bias = str((prov_data.get("memory") or {}).get("mass_bias_mode", "log_mass"))
        raw_modes = prov_data.get("modes")
        modes_list = [str(m) for m in raw_modes] if isinstance(raw_modes, list) else None
        raw_alts = prov_data.get("alt_mass_bias")
        alts_list = [str(a) for a in raw_alts] if isinstance(raw_alts, list) else []
        raw_diags = prov_data.get("diagnostic_modes")
        if isinstance(raw_diags, list):
            diag_modes = _normalize_diag_mode_names(raw_diags, base_bias=base_bias)
        elif modes_list and "protokv" in modes_list and alts_list:
            diag_modes = _normalize_diag_mode_names(alts_list, base_bias=base_bias)
        else:
            diag_modes = []
        synthesized = {
            "schema_version": "execution_plan_v1",
            "dataset": prov_data.get("dataset"),
            "manifest_path": prov_data.get("manifest_path"),
            "manifest_sha256": prov_data.get("manifest_sha256"),
            "modes": modes_list,
            "alt_mass_bias": alts_list,
            "diagnostic_modes": diag_modes,
            "max_videos": prov_data.get("max_videos"),
            "active_video_ids": prov_data.get("active_video_ids"),
            "delays_seconds": prov_data.get("delays_seconds"),
            "zero_delay_only_modes": prov_data.get("zero_delay_only_modes", ["full_t0"]),
            "source_run_dir": str(prov_data.get("source_run_dir", source_dir)),
        }
        return synthesized, prov_data, "sidecar_run_provenance"

    if judge_meta_path.is_file():
        try:
            jmeta = json.loads(judge_meta_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Unreadable judge_metadata.json at {judge_meta_path}: {exc}") from exc
        if isinstance(jmeta, dict) and isinstance(jmeta.get("execution_plan"), dict):
            return dict(jmeta["execution_plan"]), None, "sidecar_judge_metadata"

    return None, None, None


def cmd_judge(args: argparse.Namespace) -> None:
    run_dir = Path(args.run_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = Path(args.judge_cache)
    cache: dict[str, dict[str, Any]] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )

    raw_records = [
        json.loads(line)
        for line in (run_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    raw_dup_info = inspect_record_duplicates(raw_records)
    if raw_dup_info["duplicate_count"] > 0:
        raise ValueError(
            f"Duplicate raw record(s) detected in {run_dir / 'records.jsonl'} before judging "
            f"(duplicates={raw_dup_info['duplicate_count']}, "
            f"conflicts={raw_dup_info['conflicting_duplicate_count']}): "
            f"{list(raw_dup_info['duplicates'].items())[:5]}"
        )
    expanded = expand_records_with_diagnostics(raw_records)
    source_plan, source_prov, source_plan_origin = _extract_execution_plan_from_dir(run_dir)

    model_cfg, _ = load_unmodified_paper_24k_configs(Path(args.config), device=args.device)
    backend = QwenVideoBackend.from_pretrained(
        model_cfg.model_id,
        device=model_cfg.device,
        dtype=model_cfg.dtype,
        min_pixels=model_cfg.min_pixels,
        max_pixels=model_cfg.max_pixels,
        cache_dir=model_cfg.cache_dir,
        revision=model_cfg.revision,
    )

    t0 = time.perf_counter()
    judged_count = 0
    for rec in expanded:
        is_bin = bool(rec.get("is_binary", str(rec.get("task", "")).endswith("(Y/N)")))
        if is_bin and not args.judge_binary_too:
            continue
        lex = score_open_ended_lexical(str(rec.get("prediction", "")), str(rec.get("answer", "")))
        rec["lexical_token_f1"] = lex.get("token_f1", 0.0)
        rec["lexical_rouge_l_f1"] = lex.get("rouge_l_f1", 0.0)
        rec["lexical_exact"] = bool(lex.get("exact_match", lex.get("normalized_exact", False)))
        rec["degenerate_repetition"] = bool(lex.get("degenerate_repetition", False))

        jres = judge_single_flash_vstream(
            backend,
            question=str(rec["question"]),
            answer=str(rec["answer"]),
            prediction=str(rec.get("prediction", "")),
            cache=cache,
        )
        rec.update(jres)
        judged_count += 1
        if judged_count % 50 == 0:
            atomic_json(cache_path, cache)
            print(f"JUDGED {judged_count} records (cache={len(cache)})", flush=True)

    atomic_json(cache_path, cache)
    atomic_jsonl(out_dir / "judged_records.jsonl", expanded)
    spot = build_stratified_spot_check_sample(expanded, max_items=args.max_spot_checks, seed=0)
    atomic_json(out_dir / "spot_check_calibration.json", spot)

    propagated_plan: dict[str, Any] | None = None
    if source_plan is not None:
        propagated_plan = {
            **source_plan,
            "source_run_dir": str(run_dir),
            "judge_output_dir": str(out_dir),
            "propagated_from": source_plan_origin,
        }
        atomic_json(out_dir / "execution_plan.json", propagated_plan)

    if source_prov is not None and out_dir.resolve() != run_dir.resolve():
        propagated_prov = {
            **source_prov,
            "source_run_dir": str(run_dir),
            "judge_output_dir": str(out_dir),
            "execution_plan": propagated_plan,
        }
        atomic_json(out_dir / "run_provenance.json", propagated_prov)

    meta = {
        "source_run_dir": str(run_dir),
        "judge_output_dir": str(out_dir),
        "execution_plan_propagated": propagated_plan is not None,
        "execution_plan": propagated_plan,
        "judge_model_id": model_cfg.model_id,
        "judge_model_revision": model_cfg.revision,
        "judge_prompt_sha256": FLASH_VSTREAM_JUDGE_PROMPT_SHA256,
        "judged_records": judged_count,
        "cache_size": len(cache),
        "wall_seconds": time.perf_counter() - t0,
    }
    atomic_json(out_dir / "judge_metadata.json", meta)
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_analyze(args: argparse.Namespace) -> None:
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {

        "paper_reference_metrics": PAPER_REFERENCE_METRICS,
        "datasets": {},
        "calibration_audit": None,
    }

    if args.calibration_audit_json and Path(args.calibration_audit_json).exists():
        raw_cal = json.loads(Path(args.calibration_audit_json).read_text(encoding="utf-8"))
        items = raw_cal.get("items", raw_cal) if isinstance(raw_cal, dict) else raw_cal
        filled = [x for x in items if x.get("manual_correct") is not None]
        if filled:
            summary["calibration_audit"] = compute_calibration_audit(filled)

    table_headers = [
        "Dataset",
        "Subset",
        "Method",
        "Delay (min)",
        "N / V",
        "3-Type Union Acc",
        "Delta vs SWA",
        "p (McNemar / Clust)",
        "Binary Exact",
        "OE 0-5 Judge / Score",
        "Mean NLL (nats)",
    ]
    table_rows: list[list[str]] = []
    table_tones: list[list[str]] = []

    for spec in args.dataset_spec:
        # Format: dataset_name=judged_records.jsonl:manifest.json (manifest is REQUIRED)
        if "=" not in spec:
            raise ValueError(
                f"Invalid --dataset-spec {spec!r}: expected 'dataset=records.jsonl:manifest.json'."
            )
        ds_name, rest = spec.split("=", 1)
        if ":" not in rest:
            raise ValueError(
                f"[{ds_name}] Missing manifest path in --dataset-spec {spec!r}; "
                "manifest is required for plan completeness verification."
            )
        rec_raw, man_raw = rest.rsplit(":", 1)
        if not rec_raw.strip():
            raise ValueError(f"[{ds_name}] Empty records path in --dataset-spec {spec!r}.")
        if not man_raw.strip():
            raise ValueError(
                f"[{ds_name}] Empty manifest path in --dataset-spec {spec!r}; "
                "manifest is required for plan completeness verification."
            )
        rec_path = Path(rec_raw)
        man_path = Path(man_raw)
        if not rec_path.is_file():
            raise ValueError(f"[{ds_name}] Records path does not exist or is not a file: {rec_path}")
        if not man_path.is_file():
            raise ValueError(
                f"[{ds_name}] Manifest path does not exist or is not a file: {man_path}"
            )
        try:
            man = json.loads(man_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"[{ds_name}] Unreadable or invalid manifest JSON at {man_path}: {exc}") from exc
        if not isinstance(man, dict) or not isinstance(man.get("episodes"), list) or not man["episodes"]:
            raise ValueError(
                f"[{ds_name}] Invalid manifest at {man_path}: expected JSON object with non-empty 'episodes' list."
            )
        actual_manifest_sha = hash_manifest_content(man_path)

        raw_recs = [
            json.loads(line)
            for line in rec_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not raw_recs:
            raise ValueError(f"[{ds_name}] Records file is empty: {rec_path}")

        man_dataset = man.get("dataset")
        recs = expand_records_with_diagnostics(raw_recs)

        allow_unjudged = bool(getattr(args, "allow_unjudged_fallback", False))
        sidecar_plan, _sidecar_prov, sidecar_origin = _extract_execution_plan_from_dir(rec_path.parent)

        max_vids = getattr(args, "max_videos", None)
        if sidecar_plan is not None:
            # Verify manifest SHA256, dataset, target videos, and delays against sidecar execution plan.
            plan_sha = sidecar_plan.get("manifest_sha256")
            if plan_sha and str(plan_sha) != actual_manifest_sha:
                raise ValueError(
                    f"[{ds_name}] Manifest SHA256 mismatch against sidecar {sidecar_origin}: "
                    f"supplied {man_path} ({actual_manifest_sha}) != expected {plan_sha}."
                )
            plan_ds = sidecar_plan.get("dataset")
            if plan_ds is not None and man_dataset is not None and str(plan_ds) != str(man_dataset):
                raise ValueError(
                    f"[{ds_name}] Manifest dataset mismatch against sidecar {sidecar_origin}: "
                    f"manifest has {man_dataset!r} != plan {plan_ds!r}."
                )
            if max_vids is None and sidecar_plan.get("max_videos") is not None:
                max_vids = int(sidecar_plan["max_videos"])

            active_eps = list(man["episodes"][: int(max_vids)]) if max_vids is not None else list(man["episodes"])
            plan_vids = sidecar_plan.get("active_video_ids")
            if isinstance(plan_vids, list):
                actual_vids = [str(ep["video_id"]) for ep in active_eps]
                expected_vids = [str(v) for v in plan_vids]
                if actual_vids != expected_vids:
                    raise ValueError(
                        f"[{ds_name}] Target video_ids mismatch against sidecar {sidecar_origin}: "
                        f"manifest active videos {actual_vids[:5]} != plan videos {expected_vids[:5]}."
                    )
            plan_delays = sidecar_plan.get("delays_seconds")
            if isinstance(plan_delays, list) and plan_delays:
                expected_delays = sorted({round(float(d), 3) for d in plan_delays})
                actual_delays = sorted({
                    round(float(d), 3)
                    for ep in active_eps
                    for q in ep.get("questions", [])
                    for d in q.get("delays_seconds", [0.0])
                })
                if actual_delays != expected_delays:
                    raise ValueError(
                        f"[{ds_name}] Delays mismatch against sidecar {sidecar_origin}: "
                        f"manifest delays {actual_delays} != plan delays {expected_delays}."
                    )

        # Each question must stay in its original video cluster in every arm.
        video_by_sample: dict[str, str] = {}
        active = man["episodes"] if max_vids is None else man["episodes"][:int(max_vids)]
        for ep in active:
            vid = ep.get("video_id")
            if vid is None or not str(vid).strip():
                raise ValueError(f"[{ds_name}] Missing video_id in manifest episode.")
            for q in ep["questions"]:
                sid = str(q["sample_id"])
                if sid in video_by_sample:
                    raise ValueError(f"[{ds_name}] Duplicate sample_id in manifest: {sid!r}.")
                video_by_sample[sid] = str(vid)

        expected_dataset = str(man_dataset if man_dataset is not None else ds_name)
        for row in recs:
            sid = str(row["sample_id"])
            if row.get("dataset") is None or str(row["dataset"]) != expected_dataset:
                raise ValueError(
                    f"[{ds_name}] Manifest dataset mismatch for sample {sid!r}: "
                    f"expected {expected_dataset!r}, got {row.get('dataset')!r}."
                )
            if sid not in video_by_sample:
                raise ValueError(f"[{ds_name}] Unexpected sample_id {sid!r} outside the active manifest.")
            if row.get("video_id") is None or str(row["video_id"]) != video_by_sample[sid]:
                raise ValueError(
                    f"[{ds_name}] Manifest video_id mismatch for sample {sid!r}: "
                    f"expected {video_by_sample[sid]!r}, got {row.get('video_id')!r}."
                )

        # NEVER infer base_modes or diag_modes from observed records.
        # Precedence: (a) explicit CLI --expected-modes (+ optional --expected-diagnostics),
        #             (b) sidecar execution_plan.json / run_provenance.json,
        #             (c) manifest explicit modes, or explicit legacy 2-arm default ["near", "protokv"].
        expected_modes_cli = getattr(args, "expected_modes", None)
        expected_diags_cli = getattr(args, "expected_diagnostics", None)
        prov_modes = (
            [str(m) for m in sidecar_plan["modes"]]
            if (sidecar_plan is not None and isinstance(sidecar_plan.get("modes"), list) and sidecar_plan["modes"])
            else None
        )
        prov_diag_modes = (
            _normalize_diag_mode_names(sidecar_plan["diagnostic_modes"])
            if (sidecar_plan is not None and isinstance(sidecar_plan.get("diagnostic_modes"), list))
            else (
                _normalize_diag_mode_names(sidecar_plan["alt_mass_bias"])
                if (sidecar_plan is not None and isinstance(sidecar_plan.get("alt_mass_bias"), list))
                else []
            )
        )

        if expected_modes_cli:
            base_modes = [str(m) for m in expected_modes_cli]
            if expected_diags_cli is not None:
                diag_modes = _normalize_diag_mode_names(expected_diags_cli)
            elif sidecar_plan is not None:
                diag_modes = prov_diag_modes
            else:
                diag_modes = []
            plan_source = (
                f"cli_expected_modes+{sidecar_origin}" if sidecar_plan is not None else "cli_expected_modes"
            )
        elif sidecar_plan is not None:
            if not prov_modes:
                raise ValueError(
                    f"[{ds_name}] Sidecar {sidecar_origin} in {rec_path.parent} has missing/empty 'modes'; "
                    "cannot treat an unknown execution plan as verified. Pass --expected-modes explicitly."
                )
            base_modes = prov_modes
            diag_modes = (
                _normalize_diag_mode_names(expected_diags_cli)
                if expected_diags_cli is not None
                else prov_diag_modes
            )
            plan_source = str(sidecar_origin)
        elif isinstance(man.get("modes"), list) and man["modes"]:
            base_modes = [str(m) for m in man["modes"]]
            if expected_diags_cli is not None:
                diag_modes = _normalize_diag_mode_names(expected_diags_cli)
            else:
                man_diags = man.get("diagnostic_modes") or man.get("alt_mass_bias") or ()
                diag_modes = _normalize_diag_mode_names(man_diags) if isinstance(man_diags, list) else []
            plan_source = "manifest_modes"
        else:
            # Explicit legacy standard 2-arm comparison default (single-method runs require
            # explicit --expected-modes or sidecar execution_plan/run_provenance).
            base_modes = ["near", "protokv"]
            diag_modes = (
                _normalize_diag_mode_names(expected_diags_cli)
                if expected_diags_cli is not None
                else []
            )
            plan_source = "legacy_default_2arm_plan"

        diag_map = {"protokv": diag_modes} if ("protokv" in base_modes and diag_modes) else {}
        expected_keys = build_expected_plan(
            man["episodes"],
            modes=base_modes,
            zero_delay_only_modes=("full_t0",),
            diagnostic_modes_by_base=diag_map,
            max_videos=max_vids,
        )
        completeness = verify_record_completeness(
            recs,
            expected_keys=expected_keys,
            strict=True,
            context=f"run_rvs:analyze:{ds_name}",
        )
        completeness["plan_source"] = plan_source
        completeness["manifest_path"] = str(man_path)
        completeness["manifest_sha256"] = actual_manifest_sha
        completeness["expected_base_modes"] = list(base_modes)
        completeness["expected_diagnostic_modes"] = list(diag_modes)

        ds_out: dict[str, Any] = {
            "records_path": str(rec_path),
            "completeness": completeness,
            "subsets": {},
            "paired_vs_swa": {},
        }

        subset_filters = {
            "union_3type": lambda r: True,
            "strict_audited": lambda r: str(r.get("audit_tier")) == "strict_keep",
        }
        for sub_name, pred_fn in subset_filters.items():
            sub_recs = [r for r in recs if pred_fn(r)]
            by_mode_delay: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
            for r in sub_recs:
                by_mode_delay[str(r["mode"])][f"{float(r['delay_seconds']):.1f}"].append(r)

            ds_out["subsets"][sub_name] = {}
            ds_out["paired_vs_swa"][sub_name] = {}
            for mode in sorted(by_mode_delay):
                ds_out["subsets"][sub_name][mode] = {}
                for d_str in sorted(by_mode_delay[mode], key=float):
                    ds_out["subsets"][sub_name][mode][d_str] = summarize_bucket_3tracks(
                        by_mode_delay[mode][d_str],
                        n_boot=args.n_boot,
                        seed=args.seed,
                        allow_unjudged_fallback=allow_unjudged,
                    )

            # Paired contrasts vs SWA ("near")
            if "near" in by_mode_delay:
                for mode in sorted(by_mode_delay):
                    if mode == "near":
                        continue
                    ds_out["paired_vs_swa"][sub_name][mode] = {}
                    for d_str in sorted(by_mode_delay[mode], key=float):
                        if d_str in by_mode_delay["near"]:
                            ds_out["paired_vs_swa"][sub_name][mode][d_str] = compute_paired_contrast_vs_swa(
                                by_mode_delay[mode][d_str],
                                by_mode_delay["near"][d_str],
                                n_boot=args.n_boot,
                                seed=args.seed,
                                allow_unjudged_fallback=allow_unjudged,
                            )

            # Populate styled summary table rows for union_3type endpoints & key delays
            if sub_name == "union_3type":
                for mode in ("full_t0", "near", "protokv", "protokv_diag_split_log_mass", "protokv_diag_zero"):
                    if mode not in ds_out["subsets"][sub_name]:
                        continue
                    for d_str in sorted(ds_out["subsets"][sub_name][mode], key=float):
                        st = ds_out["subsets"][sub_name][mode][d_str]
                        pair = ds_out["paired_vs_swa"][sub_name].get(mode, {}).get(d_str)
                        d_min = float(d_str) / 60.0
                        if st["union_3type_ci95_low"] is not None and st["union_3type_ci95_high"] is not None:
                            acc_str = f"{st['union_3type_acc'] * 100.0:.1f}% [{st['union_3type_ci95_low']*100.0:.1f}, {st['union_3type_ci95_high']*100.0:.1f}]"
                        else:
                            acc_str = f"{st['union_3type_acc'] * 100.0:.1f}%"
                        if pair and pair.get("n_paired", 0) > 0:
                            delta_pt = pair["delta_acc"] * 100.0
                            delta_str = f"{delta_pt:+.1f} pt"
                            p_str = f"{pair['mcnemar_p']:.4f} / {pair['cluster_sign_flip_p']:.3f}"
                            sig = pair["mcnemar_p"] < 0.05
                            tone = "green" if (sig and delta_pt > 0) else ("red" if (sig and delta_pt < 0) else "amber")
                        else:
                            delta_str = "Ref"
                            p_str = "-"
                            tone = "gray"
                        bin_str = f"{st['binary_exact_acc'] * 100.0:.1f}%" if st["binary_exact_acc"] is not None else "-"
                        oe_str = (
                            f"{st['open_ended_judge_acc'] * 100.0:.1f}% / {st['open_ended_mean_score_0_5']:.2f}"
                            if st["open_ended_judge_acc"] is not None and st["open_ended_mean_score_0_5"] is not None
                            else "-"
                        )
                        nll_str = f"{st['mean_answer_nll']:.3f}" if st["mean_answer_nll"] is not None else "-"
                        label_map = {
                            "full_t0": "Full KV (0m)",
                            "near": "SWA 24k",
                            "protokv": "Paper ProtoKV 24k (log_mass)",
                            "protokv_diag_split_log_mass": "Diag: split_log_mass",
                            "protokv_diag_zero": "Diag: zero bias",
                        }
                        table_rows.append([
                            ds_name.upper().replace("_", "-"),
                            "3-Type Union",
                            label_map.get(mode, mode),
                            f"{d_min:.0f} min",
                            f"{st['n']} / {st['n_videos']}",
                            acc_str,
                            delta_str,
                            p_str,
                            bin_str,
                            oe_str,
                            nll_str,
                        ])
                        row_tones = ["neutral"] * len(table_headers)
                        row_tones[6] = tone
                        table_tones.append(row_tones)

        summary["datasets"][ds_name] = ds_out

    atomic_json(out_dir / "summary.json", summary)

    # Render figures & styled table PNG
    curves_png = render_delay_curves_png(summary, output_path=out_dir / "rvs_delay_curves.png")
    if table_rows:
        render_styled_summary_table_png(
            table_headers,
            table_rows,
            title="RVS-Ego & RVS-Movie Official 3-Type Retrospective Union (24k)",
            subtitle="Unmodified Paper ProtoKV (W=6000, K=2250, S=8, PQ, log_mass) vs SWA 24k | Local Qwen 0-5 Judge",
            output_path=out_dir / "rvs_summary_table.png",
            cell_tones=table_tones,
        )

    print(json.dumps({"output_dir": str(out_dir), "table_rows": len(table_rows), "curves_png": str(curves_png)}, indent=2))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="RVS-Ego & RVS-Movie Official 3-Type reproduction")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_bm = sub.add_parser("build-manifests", help="Build Paper Appendix C.1 3-type retrospective union manifests")
    p_bm.add_argument("--rvs-movie-qa", type=str, default=None)
    p_bm.add_argument("--rvs-movie-frames", type=str, default=None)
    p_bm.add_argument("--rvs-movie-delays", type=float, nargs="+", default=list(RVS_MOVIE_DELAYS_SECONDS))
    p_bm.add_argument("--rvs-ego-qa", type=str, default=None)
    p_bm.add_argument("--rvs-ego-json", type=str, default=None)
    p_bm.add_argument("--rvs-ego-frames", type=str, default=None)
    p_bm.add_argument("--rvs-ego-delays", type=float, nargs="+", default=list(RVS_EGO_DELAYS_SECONDS))
    p_bm.add_argument("--prompt-style", choices=["legacy", "official_flash_vstream"], default="official_flash_vstream")
    p_bm.add_argument("--max-new-tokens", type=int, default=None)
    p_bm.add_argument("--output-dir", type=str, required=True)
    p_bm.set_defaults(func=cmd_build_manifests)

    for sub_name, fn, default_modes, default_alt in (
        ("stage1-align", cmd_stage1_align, ["full_t0", "near"], []),
        ("stage2-sweep", cmd_stage2_sweep, ["near", "protokv"], ["split_log_mass", "zero"]),
    ):
        ps = sub.add_parser(sub_name, help=f"Run {sub_name}")
        ps.add_argument("--manifest", type=str, required=True)
        ps.add_argument("--config", type=str, default=str(REPO_ROOT / "config/repro-baseline-24k.json"))
        ps.add_argument("--output", type=str, required=True)
        ps.add_argument("--modes", nargs="+", default=default_modes)
        ps.add_argument("--fps", type=float, required=True)
        ps.add_argument("--preprocessing-mode", choices=["constant_fps_uncapped", "infinipot_49920"], default="constant_fps_uncapped")
        ps.add_argument("--raw-token-cap", type=int, default=INFINIPOT_V_RAW_TOKEN_CAP)
        ps.add_argument("--alt-mass-bias", nargs="*", default=default_alt)
        ps.add_argument("--device", type=str, default=None)
        ps.add_argument("--min-pixels", type=int, default=None)
        ps.add_argument("--max-pixels", type=int, default=None)
        ps.add_argument("--max-new-tokens", type=int, default=None)
        ps.add_argument("--max-videos", type=int, default=None)
        ps.add_argument("--capture-attention", action="store_true", help="Enable eager attention diagnostics (slower)")
        ps.set_defaults(func=fn)

    p_j = sub.add_parser("judge", help="Grade predictions with official Flash-VStream 0-5 rubric via local Qwen judge")
    p_j.add_argument("--run-dir", type=str, required=True)
    p_j.add_argument("--output-dir", type=str, required=True)
    p_j.add_argument("--judge-cache", type=str, required=True)
    p_j.add_argument("--config", type=str, default=str(REPO_ROOT / "config/repro-baseline-24k.json"))
    p_j.add_argument("--device", type=str, default=None)
    p_j.add_argument("--judge-binary-too", action="store_true")
    p_j.add_argument("--max-spot-checks", type=int, default=40)
    p_j.set_defaults(func=cmd_judge)

    p_a = sub.add_parser("analyze", help="Aggregate 3-track metrics, CIs, calibration audit, plots")
    p_a.add_argument("--dataset-spec", nargs="+", required=True, help="dataset=judged_records.jsonl:manifest.json (manifest required)")
    p_a.add_argument("--output-dir", type=str, required=True)
    p_a.add_argument("--calibration-audit-json", type=str, default=None)
    p_a.add_argument("--n-boot", type=int, default=10000)
    p_a.add_argument("--seed", type=int, default=0)
    p_a.add_argument("--max-videos", type=int, default=None)
    p_a.add_argument("--expected-modes", nargs="+", default=None)
    p_a.add_argument("--expected-diagnostics", nargs="*", default=None)
    p_a.add_argument("--allow-unjudged-fallback", action="store_true")
    p_a.set_defaults(func=cmd_analyze)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
