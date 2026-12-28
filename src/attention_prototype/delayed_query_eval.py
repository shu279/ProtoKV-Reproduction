"""Stream video once and evaluate questions from a read-only checkpoint."""
from __future__ import annotations

import gc
import math
import re
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Sequence

import torch

from .experiment import ExperimentConfig, make_memory, synchronize
from .ovo import extract_frames
from .protokv import ProtoKVConfig, ProtoKVMemory
from .protokv_diagnostics import (
    FarStateSnapshot,
    InstrumentedProtoKVMemory,
    evaluate_question_diagnosed,
    memory_storage_breakdown,
)
from .runtime import state_digest
from .video_backend import PreparedVideo, QwenVideoBackend

SUPPORTED_MODES = ("near", "protokv", "near_byte_matched", "full_t0")


def compute_byte_matched_near_tokens(
    memory_cfg: ProtoKVConfig,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype = torch.bfloat16,
) -> int:
    """Return the exact near-only token window whose persistent bytes match ProtoKVMemory."""
    proto = ProtoKVMemory(memory_cfg, num_layers, num_kv_heads, head_dim, device="cpu", dtype=dtype)
    # Account for full near_tokens allocated in proto at steady state.
    elem = torch.empty(0, dtype=dtype).element_size()
    per_near_token_kv = 2 * num_layers * num_kv_heads * head_dim * elem
    per_near_token_meta_proto = 3 * 8 + 1 + 2 * 4 + 8  # pos(i64x3) + visual(bool) + spatial(f32x2) + order(i64)
    proto_steady_bytes = proto.storage_bytes() + memory_cfg.near_tokens * (per_near_token_kv + per_near_token_meta_proto)
    per_near_token_meta_exact = 3 * 8 + 1 + 4  # pos(i64x3) + visual(bool) + history_count(f32); feature_dim=0
    return int(round(proto_steady_bytes / (per_near_token_kv + per_near_token_meta_exact)))


def parse_choice_letter(prediction: str, valid_letters: Sequence[str] = ("A", "B", "C", "D")) -> str | None:
    match = re.fullmatch(
        r"\s*(?:(?:the\s+)?(?:answer|option)(?:\s+is)?\s*:?\s*)?"
        r"(?:([A-Z])|\(([A-Z])\)|\[([A-Z])\])\s*[.]?\s*",
        prediction,
        re.IGNORECASE,
    )
    if match:
        letter = next(g.upper() for g in match.groups() if g)
        return letter if letter in valid_letters else None
    # Also accept leading "A." or "A:" when model adds brief explanation, tracked separately by strict check.
    return None


def parse_yes_no(prediction: str) -> str | None:
    text = prediction.strip()
    if not text:
        return None
    m = re.match(
        r"^(?:the\s+answer\s+is\s*:?\s*|answer\s*:?\s*)?(yes|no)\b",
        text,
        re.IGNORECASE,
    )
    if m:
        return "Yes" if m.group(1).lower() == "yes" else "No"
    has_yes = bool(re.search(r"\byes\b", text, re.IGNORECASE))
    has_no = bool(re.search(r"\bno\b", text, re.IGNORECASE))
    if has_yes and not has_no:
        return "Yes"
    if has_no and not has_yes:
        return "No"
    return None


def _token_f1(prediction: str, answer: str) -> float:
    p_toks = re.findall(r"\w+", prediction.lower())
    a_toks = re.findall(r"\w+", answer.lower())
    if not p_toks or not a_toks:
        return 0.0
    common = Counter(p_toks) & Counter(a_toks)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_toks)
    rec = overlap / len(a_toks)
    return float(2.0 * prec * rec / (prec + rec))


def score_prediction(
    prediction: str,
    answer: str,
    scoring: str,
    *,
    choices: Sequence[str] | None = None,
    choice_prediction: str | None = None,
) -> dict[str, Any]:
    if scoring in ("ovo_multiple_choice", "mlvu_multiple_choice"):
        valid = list(choices) if choices else ["A", "B", "C", "D"]
        parsed = parse_choice_letter(prediction, valid)
        # Fallback letter extraction for verbose answers (e.g. "A. blue shirt")
        m_lead = re.match(r"^\s*(?:\(?([A-Z])\)?[\.\):])\s*", prediction)
        lead_letter = m_lead.group(1).upper() if m_lead and m_lead.group(1).upper() in valid else parsed
        official = answer in prediction if scoring == "ovo_multiple_choice" else (lead_letter == answer)
        return {
            "scoring": scoring,
            "parsed_answer": parsed,
            "lead_parsed_answer": lead_letter,
            "strict_correct": parsed == answer,
            "official_correct": bool(official),
            "nll_choice_correct": (choice_prediction == answer) if choice_prediction is not None else None,
        }
    if scoring == "binary_yes_no":
        parsed = parse_yes_no(prediction)
        gt = "Yes" if answer.strip().lower().startswith("yes") else "No"
        return {
            "scoring": scoring,
            "parsed_answer": parsed,
            "strict_correct": parsed == gt,
            "official_correct": parsed == gt,
            "nll_choice_correct": (choice_prediction == gt) if choice_prediction is not None else None,
        }
    if scoring == "open_ended":
        f1 = _token_f1(prediction, answer)
        norm_p = re.sub(r"[^\w\s]", "", prediction.lower()).strip()
        norm_a = re.sub(r"[^\w\s]", "", answer.lower()).strip()
        exact = bool(norm_p == norm_a)
        contains = bool(norm_a and norm_a in norm_p)
        return {
            "scoring": scoring,
            "parsed_answer": prediction.strip(),
            "token_f1": f1,
            "strict_correct": exact,
            "official_correct": contains or f1 >= 0.5,
            "nll_choice_correct": None,
        }
    raise ValueError(f"Unsupported scoring type: {scoring}")


def select_causal_frame_subset(
    frame_paths: Sequence[Path],
    frame_timestamps: Sequence[float],
    *,
    max_seconds: float,
    target_fps: float,
) -> tuple[list[Path], list[float]]:
    """Causally sample frames at fixed target_fps up to max_seconds (no future frames)."""
    if len(frame_paths) != len(frame_timestamps) or not frame_paths:
        raise ValueError("Nonempty equal-length frame_paths and frame_timestamps required.")
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("target_fps must be finite and positive.")
    eligible = [i for i, t in enumerate(frame_timestamps) if t <= max_seconds + 1e-6]
    if not eligible:
        raise ValueError(f"No frames at or before {max_seconds}s")
    e_ts = [float(frame_timestamps[i]) for i in eligible]
    max_t = e_ts[-1]
    step = 1.0 / target_fps
    selected_idx: list[int] = []
    seen: set[int] = set()
    n_targets = int(math.floor((max_t - e_ts[0]) * target_fps + 1e-9)) + 1
    cursor = 0
    for k in range(n_targets):
        target = e_ts[0] + k * step
        while cursor + 1 < len(e_ts) and e_ts[cursor + 1] <= target + 1e-6:
            cursor += 1
        orig_i = eligible[cursor]
        if orig_i not in seen:
            seen.add(orig_i)
            selected_idx.append(orig_i)
    paths = [Path(frame_paths[i]) for i in selected_idx]
    ts = [float(frame_timestamps[i]) for i in selected_idx]
    if any(t > max_seconds + 1e-6 for t in ts):
        raise RuntimeError("Causal sampling leaked a future frame.")
    return paths, ts


def prepare_episode_frames(
    episode: dict[str, Any],
    work_dir: Path,
    *,
    max_stream_seconds: float,
    fps: float,
) -> tuple[list[Path], list[float], dict[str, Any]]:
    """Resolve or extract strictly causal frames up to max_stream_seconds."""
    source = episode["source"]
    src_type = source["type"]
    if src_type == "frame_dir":
        frame_dir = Path(source["path"])
        entries = source.get("frames")
        if entries is not None:
            raw_paths = [frame_dir / name for name in entries]
            raw_ts = [float(t) for t in source["timestamps"]]
        else:
            native_fps = float(source.get("native_fps", 1.0))
            pattern = source.get("glob", "*.jpg")
            found = sorted(frame_dir.glob(pattern))
            if not found:
                raise FileNotFoundError(f"No frames matching {pattern} in {frame_dir}")
            raw_paths = found
            raw_ts = [i / native_fps for i in range(len(found))]
        paths, ts = select_causal_frame_subset(
            raw_paths, raw_ts, max_seconds=max_stream_seconds, target_fps=fps,
        )
        return paths, ts, {
            "source_type": "frame_dir",
            "source_path": str(frame_dir),
            "total_available_frames": len(raw_paths),
            "selected_frames": len(paths),
            "fps": fps,
            "is_synthetic_tail": False,
        }

    if src_type == "video_file":
        video_path = Path(source["path"])
        paths, ts, meta = extract_frames(
            video_path, work_dir / "frames", max_stream_seconds,
            fps=fps, max_frames=None, allow_query_after_end=False, sampling="timestamp_targets",
        )
        return paths, ts, {
            "source_type": "video_file",
            "source_path": str(video_path),
            "selected_frames": len(paths),
            "fps": fps,
            "is_synthetic_tail": False,
            **meta,
        }

    if src_type == "concat_video_tail":
        primary_path = Path(source["primary_path"])
        primary_end = float(source["primary_duration_seconds"])
        p_paths, p_ts, p_meta = extract_frames(
            primary_path, work_dir / "primary_frames", primary_end,
            fps=fps, max_frames=None, allow_query_after_end=True, sampling="timestamp_targets",
        )
        tail_needed = max(0.0, max_stream_seconds - primary_end)
        paths = list(p_paths)
        ts = list(p_ts)
        tail_meta: dict[str, Any] = {}
        if tail_needed > 1e-6:
            tail_path = Path(source["tail_path"])
            tail_offset = float(source.get("tail_start_seconds", 0.0))
            if tail_offset != 0.0:
                raise ValueError("tail_start_seconds must be 0.0 for direct extract_frames.")
            t_paths, t_ts, t_meta = extract_frames(
                tail_path, work_dir / "tail_frames", tail_needed,
                fps=fps, max_frames=None, allow_query_after_end=False, sampling="timestamp_targets",
            )
            base_t = ts[-1] + (1.0 / fps)
            t0_tail = t_ts[0]
            for tp, tt in zip(t_paths, t_ts):
                shifted = base_t + (tt - t0_tail)
                if shifted <= max_stream_seconds + 1e-6:
                    paths.append(tp)
                    ts.append(shifted)
            tail_meta = {"tail_path": str(tail_path), "tail_frames": len(paths) - len(p_paths), **t_meta}
        return paths, ts, {
            "source_type": "concat_video_tail",
            "primary_path": str(primary_path),
            "primary_duration_seconds": primary_end,
            "primary_frames": len(p_paths),
            "selected_frames": len(paths),
            "fps": fps,
            "is_synthetic_tail": True,
            "tail_meta": tail_meta,
            "primary_meta": p_meta,
        }

    raise ValueError(f"Unsupported episode source type: {src_type}")


def seconds_to_microseconds(t_sec: float) -> int:
    """Convert a finite timestamp or duration in seconds to integer microseconds.

    Canonical conversion and rounding rule:
      1. Reject booleans and non-finite values (NaN, +/-inf).
      2. Scale ``float(t_sec)`` by ``1_000_000`` and round to nearest integer
         via Python's built-in ``round(...)`` (round-half-to-even), returning
         an exact ``int`` microsecond count.
      3. Causal checkpoint eligibility is evaluated strictly in integer
         microseconds: ``unit_end_us <= query_us``, where
         ``unit_end_us = seconds_to_microseconds(end_t)`` and
         ``query_us = seconds_to_microseconds(t0) + seconds_to_microseconds(d)``,
         with zero floating-point slack (no ``+ 1e-6`` tolerance).
    """
    if isinstance(t_sec, bool):
        raise ValueError(f"Timestamp/duration must be a real number in seconds, got bool: {t_sec!r}")
    val = float(t_sec)
    if not math.isfinite(val):
        raise ValueError(f"Timestamp/duration must be finite seconds, got {t_sec!r}")
    return int(round(val * 1_000_000))


def map_checkpoints_to_units(
    prepared: PreparedVideo,
    questions: Sequence[dict[str, Any]],
    *,
    temporal_patch_size: int = 2,
    only_zero_delay: bool = False,
) -> tuple[dict[int, list[tuple[dict[str, Any], float, float]]], list[float]]:
    """Map every (question, delay) pair to the latest strictly causal temporal unit.

    Causal eligibility uses exact integer-microsecond semantics via
    :func:`seconds_to_microseconds`: unit ``u`` is eligible iff
    ``seconds_to_microseconds(unit_end_times[u]) <= seconds_to_microseconds(t0) + seconds_to_microseconds(d)``
    (zero floating-point tolerance / ``+ 1e-6`` slack).
    """
    if int(temporal_patch_size) <= 0:
        raise ValueError(f"temporal_patch_size must be positive, got {temporal_patch_size!r}")
    sampled_ts = [float(t) for t in prepared.metadata["sampled_timestamps_seconds"]]
    n_units = int(prepared.units)
    if not sampled_ts or n_units <= 0:
        raise ValueError("Cannot map checkpoints: prepared video contains zero temporal units/frames.")
    unit_end_times: list[float] = []
    for u in range(n_units):
        last_frame_idx = min((u + 1) * temporal_patch_size - 1, len(sampled_ts) - 1)
        unit_end_times.append(sampled_ts[last_frame_idx])
    unit_end_times_us = [seconds_to_microseconds(end_t) for end_t in unit_end_times]

    schedule: dict[int, list[tuple[dict[str, Any], float, float]]] = defaultdict(list)
    for q in questions:
        t0 = float(q["t0_seconds"])
        t0_us = seconds_to_microseconds(t0)
        delays = [0.0] if only_zero_delay else [float(d) for d in q["delays_seconds"]]
        for d in delays:
            tq = t0 + d
            query_us = t0_us + seconds_to_microseconds(d)
            # Strictly causal in exact integer microseconds: unit_end_us <= query_us (zero slack).
            valid_units = [u for u, end_us in enumerate(unit_end_times_us) if end_us <= query_us]
            if not valid_units:
                raise ValueError(
                    f"No causal unit available for {q['sample_id']} at tq={tq}s (query_us={query_us}) "
                    f"(earliest unit_end_seconds={unit_end_times[0]}s, unit_end_us={unit_end_times_us[0]}; "
                    "strict causality requires unit_end_us <= query_us)."
                )
            unit_idx = valid_units[-1]
            schedule[unit_idx].append((q, d, tq))
    return dict(schedule), unit_end_times


@torch.inference_mode()
def run_video_delayed_eval(
    backend: QwenVideoBackend,
    episode: dict[str, Any],
    model_cfg: ExperimentConfig,
    memory_cfg: ProtoKVConfig,
    mode: str,
    *,
    fps: float,
    alt_mass_bias_modes: Sequence[str] = (),
    capture_attention: bool = True,
    max_new_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Stream one video forward once and evaluate all scheduled (question, delay) checkpoints."""
    if mode not in SUPPORTED_MODES:
        raise ValueError(f"Unsupported mode: {mode}")
    budget = memory_cfg.context_tokens
    questions = episode["questions"]
    if not questions:
        raise ValueError(f"Episode {episode['video_id']} has no questions.")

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
    with tempfile.TemporaryDirectory(prefix=f"dq-{safe_prefix_id}-") as tmp:
        paths, timestamps, extraction_meta = prepare_episode_frames(
            episode, Path(tmp), max_stream_seconds=max_stream_seconds, fps=fps,
        )
        # Keep raw_token_cap generous so constant-fps streaming NEVER retroactively downsamples!
        estimated_tokens_cap = max(500_000, len(paths) * 512)
        prepared = backend.prepare_video(
            paths, timestamps,
            min_pixels=model_cfg.min_pixels,
            max_pixels=model_cfg.max_pixels,
            raw_token_cap=estimated_tokens_cap,
            sample_fps=fps,
        )
        if prepared.metadata["used_frames"] != len(paths):
            raise RuntimeError("Streaming preparation unexpectedly downsampled constant-fps frames.")

        temporal_patch = int(backend.model.config.vision_config.temporal_patch_size)
        schedule, unit_end_times = map_checkpoints_to_units(
            prepared, questions, temporal_patch_size=temporal_patch, only_zero_delay=only_zero,
        )
        max_needed_unit = max(schedule.keys())

        cursor = backend.start_video(prepared)
        effective_budget = budget
        if mode == "protokv":
            memory: Any = InstrumentedProtoKVMemory(
                memory_cfg, backend.num_layers, backend.num_kv_heads,
                backend.head_dim, device=backend.device, dtype=backend.dtype,
            )
        elif mode == "near":
            near_cfg = replace(model_cfg, near_tokens=budget)
            memory = make_memory(backend, cursor, near_cfg, "near")
        elif mode == "near_byte_matched":
            matched_near = compute_byte_matched_near_tokens(
                memory_cfg, backend.num_layers, backend.num_kv_heads, backend.head_dim, dtype=backend.dtype,
            )
            effective_budget = matched_near
            near_cfg = replace(model_cfg, near_tokens=matched_near)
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
                    f"STREAM {episode['dataset']} {episode['video_id']} {mode} "
                    f"unit={unit_idx + 1}/{max_needed_unit + 1} "
                    f"(t={unit_end_times[unit_idx]:.1f}s) elapsed={time.perf_counter() - t_start:.1f}s",
                    flush=True,
                )

            if unit_idx not in schedule:
                continue

            # Hard budget and read-only checks at this checkpoint.
            before_digest = state_digest(memory)
            before_stats = memory.stats()
            raw_keys, _, _ = memory.materialize_raw()
            query_visual_tokens = int(raw_keys.shape[2])
            del raw_keys
            if mode in ("near", "protokv") and query_visual_tokens > budget:
                raise RuntimeError(f"Budget violated: {query_visual_tokens} > {budget} for mode {mode}")
            if mode == "near_byte_matched" and query_visual_tokens > effective_budget:
                raise RuntimeError(f"Byte-matched budget violated: {query_visual_tokens} > {effective_budget}")

            # Build reusable query cache ONCE for all questions at this checkpoint.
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
                q_max_new = int(q.get("max_new_tokens", max_new))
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

                # Optional read-only alternate mass-bias mode evaluations (zero extra ingestion cost!).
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
                    "question_type_group": q["question_type_group"],
                    "mode": mode,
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
                    **eval_res,
                    **scored,
                    "alt_mass_bias_results": alt_results,
                })

            del prebuilt_cache
            if state_digest(memory) != before_digest or memory.stats() != before_stats:
                raise RuntimeError("Read-only QA checkpoint mutated persistent memory state!")

        return {
            "dataset": episode["dataset"],
            "video_id": episode["video_id"],
            "mode": mode,
            "fps": fps,
            "budget_tokens": budget,
            "effective_budget_tokens": effective_budget,
            "streamed_units": int(max_needed_unit + 1),
            "tokens_per_unit": int(prepared.tokens_per_unit),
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


def _exact_mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value without scipy."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n, doubled and capped at 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def _roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def _flatten_records_with_alt(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand read-only alternate mass-bias mode evaluations into virtual mode records."""
    expanded: list[dict[str, Any]] = []
    for r in records:
        expanded.append(r)
        alts = r.get("alt_mass_bias_results") or {}
        for alt_bias, alt_data in alts.items():
            clone = dict(r)
            clone["mode"] = f"{r['mode']}_{alt_bias}"
            for k, v in alt_data.items():
                clone[k] = v
            clone["alt_mass_bias_results"] = {}
            expanded.append(clone)
    return expanded


def _mean_or_none(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(sum(clean) / len(clean)) if clean else None
