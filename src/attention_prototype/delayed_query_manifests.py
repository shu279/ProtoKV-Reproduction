"""Deterministic manifest builders for multi-dataset delayed-query verification.

Builds strictly causal, retrospective-only evaluation manifests for:
- OVO-Bench (backward-tracing: EPM, ASI, HLD)
- RVS-Movie (Flash-VStream online MovieNet clips: Whether Something Happened, Order Judging, optional What event order)
- RVS-Ego (Flash-VStream online Ego4D 50-60 min clips: Whether Something Happened, Order Judging, optional What event order)
- MLVU (Needle QA, Action Count, Action Order, PlotQA, with optional explicitly-tagged post-clip distractor tail)

Selection depends only on native task taxonomy, video duration validity
(t0 + max_delay <= L), and fixed random seeds -- never on model outputs.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from .delayed_query_audit import apply_delay_audit_to_manifest, compute_power_profile
from .ovo import render_question
from .runtime import atomic_json

OVO_TASK_GROUPS = {
    "EPM": "event_recall",
    "ASI": "temporal_order",
    "HLD": "hallucination",
}

RVS_TASK_GROUPS = {
    "Whether Something Happened(Y/N)": "event_recall",
    "Order Judging(Y/N)": "temporal_order",
    "What event order": "multi_event_reasoning",
}

MLVU_TASK_GROUPS = {
    "findNeedle": "fine_grained_detail",
    "count": "counting",
    "order": "temporal_order",
    "plotQA": "multi_event_reasoning",
}

YES_NO_PROMPT = (
    "Answer the following question based on the video.\n"
    "Question: {question}\n"
    "Respond only with Yes or No. Do not include any additional text or explanation."
)

OPEN_ENDED_PROMPT = (
    "Answer the following open-ended question concisely based on the video.\n"
    "Question: {question}"
)

MLVU_MCQ_PROMPT = """
Question: {question}
Options:
{options}

Respond only with the letter corresponding to your chosen option (e.g., A, B, C, D).
Do not include any additional text or explanation in your response.
"""


def _parse_clean_yn(answer: str) -> str | None:
    s = answer.strip().lower()
    if s.startswith("yes"):
        return "Yes"
    if s.startswith("no"):
        return "No"
    return None


def build_ovo_manifest(
    annotations_path: Path,
    durations_path: Path,
    videos_dir: Path,
    *,
    delays_seconds: Sequence[float] = (0.0, 60.0, 150.0, 300.0),
    tasks: Sequence[str] = ("EPM", "ASI", "HLD"),
    max_questions: int | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Build strict intersection OVO-Bench backward-tracing delayed-query manifest."""
    rows = json.loads(Path(annotations_path).read_text())
    durations = json.loads(Path(durations_path).read_text())
    delays = [float(d) for d in delays_seconds]
    max_delay = max(delays)

    valid: list[dict[str, Any]] = []
    skipped_short = 0
    for r in rows:
        task = r.get("task")
        if task not in tasks:
            continue
        vid = r["video"]
        if vid not in durations:
            continue
        dur = float(durations[vid])
        t0 = float(r["realtime"])
        if t0 + max_delay <= dur + 1e-6:
            valid.append(r)
        else:
            skipped_short += 1

    if max_questions is not None and len(valid) > max_questions:
        rng = random.Random(seed)
        valid = sorted(rng.sample(valid, max_questions), key=lambda x: int(x["id"]))
    else:
        valid.sort(key=lambda x: (x["video"], float(x["realtime"]), int(x["id"])))

    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        prompt, letter = render_question(r)
        choices = [chr(65 + i) for i in range(len(r["options"]))]
        by_video[r["video"]].append({
            "sample_id": f"ovo-{int(r['id'])}",
            "raw_id": int(r["id"]),
            "task": r["task"],
            "question_type_group": OVO_TASK_GROUPS[r["task"]],
            "t0_seconds": float(r["realtime"]),
            "delays_seconds": delays,
            "question": r["question"],
            "prompt": prompt,
            "answer": letter,
            "answer_text": r["answer"],
            "options": r["options"],
            "choices": choices,
            "scoring": "ovo_multiple_choice",
            "max_new_tokens": 16,
        })

    episodes = []
    for vid in sorted(by_video):
        episodes.append({
            "dataset": "ovo_bench",
            "video_id": vid,
            "video_duration_seconds": float(durations[vid]),
            "source": {
                "type": "video_file",
                "path": str(Path(videos_dir) / vid),
            },
            "questions": sorted(by_video[vid], key=lambda q: (q["t0_seconds"], q["raw_id"])),
        })

    return {
        "dataset": "ovo_bench",
        "delays_seconds": delays,
        "seed": seed,
        "total_questions": len(valid),
        "total_videos": len(episodes),
        "skipped_too_short": skipped_short,
        "task_counts": dict(sorted(Counter(r["task"] for r in valid).items())),
        "episodes": episodes,
    }


def _shot_sort_key(path: Path) -> tuple[int, int, str]:
    m = re.search(r"shot_(\d+)_img_(\d+)", path.name)
    if m:
        return (int(m.group(1)), int(m.group(2)), path.name)
    m2 = re.search(r"(\d+)", path.stem)
    return (int(m2.group(1)) if m2 else 0, 0, path.name)


def _resolve_movienet_frames(frame_root: Path, video_id: str) -> list[Path]:
    direct = frame_root / video_id
    if direct.is_dir():
        frames = sorted(direct.glob("*.jpg"), key=_shot_sort_key)
        if frames:
            return frames
    # Fallback: stitch scene-prefix directories belonging to the same movie range.
    parts = video_id.split("_")
    if len(parts) == 3:
        imdb, start_s, end_s = parts[0], int(parts[1]), int(parts[2])
        seen: dict[str, Path] = {}
        for sub in sorted(frame_root.glob(f"{imdb}_*")):
            if not sub.is_dir():
                continue
            sp = sub.name.split("_")
            if len(sp) == 3 and sp[0] == imdb:
                s0, s1 = int(sp[1]), int(sp[2])
                if s0 >= start_s and s1 <= end_s:
                    for img in sub.glob("*.jpg"):
                        seen[img.name] = img
        if seen:
            return sorted(seen.values(), key=_shot_sort_key)
    raise FileNotFoundError(f"Could not locate MovieNet frames for {video_id} under {frame_root}")


def build_rvs_movie_manifest(
    qa_path: Path,
    frame_root: Path,
    *,
    delays_seconds: Sequence[float] = (0.0, 150.0, 300.0, 600.0, 900.0),
    include_open_ended: bool = False,
    native_fps: float = 1.0,
    frame_index: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Build strict intersection RVS-Movie delayed-query manifest (1 keyframe = 1s per Flash-VStream)."""
    rows = json.loads(Path(qa_path).read_text())
    delays = [float(d) for d in delays_seconds]
    max_delay = max(delays)
    allowed_types = {"Whether Something Happened(Y/N)", "Order Judging(Y/N)"}
    if include_open_ended:
        allowed_types.add("What event order")

    # Resolve frames once per video_id (from live frame_root or pre-extracted frame_index)
    video_ids = sorted({r["video_id"] for r in rows if r.get("answer_type") in allowed_types})
    frame_map: dict[str, list[Path]] = {}
    name_to_idx: dict[str, dict[str, int]] = {}
    for vid in video_ids:
        if frame_index is not None:
            if vid not in frame_index or not frame_index[vid]:
                raise FileNotFoundError(f"Could not locate MovieNet frames for {vid} in frame_index")
            base_dir = Path(frame_root) / vid
            frames = [base_dir / name for name in frame_index[vid]]
        else:
            frames = _resolve_movienet_frames(Path(frame_root), vid)
        frame_map[vid] = frames
        name_to_idx[vid] = {p.name: idx for idx, p in enumerate(frames)}

    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_short = 0
    skipped_ambiguous_yn = 0
    for r in rows:
        atype = r.get("answer_type")
        if atype not in allowed_types:
            continue
        vid = r["video_id"]
        frames = frame_map[vid]
        dur_sec = (len(frames) - 1) / native_fps
        end_name = str(r.get("end_time", ""))
        start_name = str(r.get("start_time", ""))
        if end_name and end_name in name_to_idx[vid]:
            t0_sec = name_to_idx[vid][end_name] / native_fps
        elif start_name and start_name in name_to_idx[vid]:
            # Final segments in test_qa_movienet.json omit end_time; their query
            # endpoint is start_idx + gt_duration (clamped to clip end).
            end_idx = min(name_to_idx[vid][start_name] + int(r["gt_duration"]), len(frames) - 1)
            t0_sec = end_idx / native_fps
        else:
            skipped_short += 1
            continue
        if t0_sec + max_delay > dur_sec + 1e-6:
            skipped_short += 1
            continue

        if atype.endswith("(Y/N)"):
            yn = _parse_clean_yn(r["answer"])
            if yn is None:
                skipped_ambiguous_yn += 1
                continue
            q_item = {
                "sample_id": f"rvsmovie-{r['id']}",
                "raw_id": str(r["id"]),
                "task": atype,
                "question_type_group": RVS_TASK_GROUPS[atype],
                "t0_seconds": float(t0_sec),
                "delays_seconds": delays,
                "question": r["question"],
                "prompt": YES_NO_PROMPT.format(question=r["question"]),
                "answer": yn,
                "raw_answer": r["answer"],
                "choices": ["Yes", "No"],
                "scoring": "binary_yes_no",
                "max_new_tokens": 8,
                "raw_meta": {
                    "start_time": r.get("start_time"),
                    "end_time": r.get("end_time"),
                    "gt_duration": r.get("gt_duration"),
                    "duration": r.get("duration"),
                    "answer": r.get("answer"),
                },
            }
        else:
            q_item = {
                "sample_id": f"rvsmovie-{r['id']}",
                "raw_id": str(r["id"]),
                "task": atype,
                "question_type_group": RVS_TASK_GROUPS[atype],
                "t0_seconds": float(t0_sec),
                "delays_seconds": delays,
                "question": r["question"],
                "prompt": OPEN_ENDED_PROMPT.format(question=r["question"]),
                "answer": r["answer"],
                "raw_answer": r["answer"],
                "choices": None,
                "scoring": "open_ended",
                "max_new_tokens": 48,
            }
        by_video[vid].append(q_item)

    episodes = []
    total_q = 0
    task_counts: Counter[str] = Counter()
    for vid in sorted(by_video):
        frames = frame_map[vid]
        qs = sorted(by_video[vid], key=lambda q: (q["t0_seconds"], q["raw_id"]))
        total_q += len(qs)
        for q in qs:
            task_counts[q["task"]] += 1
        episodes.append({
            "dataset": "rvs_movie",
            "video_id": vid,
            "video_duration_seconds": float((len(frames) - 1) / native_fps),
            "source": {
                "type": "frame_dir",
                "path": str(frames[0].parent),
                "frames": [str(p.relative_to(frames[0].parent)) if p.parent == frames[0].parent else str(p) for p in frames],
                "timestamps": [float(i / native_fps) for i in range(len(frames))],
                "native_fps": native_fps,
            },
            "questions": qs,
        })

    return {
        "dataset": "rvs_movie",
        "delays_seconds": delays,
        "total_questions": total_q,
        "total_videos": len(episodes),
        "skipped_too_short": skipped_short,
        "skipped_ambiguous_yn": skipped_ambiguous_yn,
        "task_counts": dict(sorted(task_counts.items())),
        "episodes": episodes,
    }


def _numeric_frame_key(path: Path) -> tuple[int, str]:
    m = re.search(r"(\d+)", path.stem)
    return (int(m.group(1)) if m else 0, path.name)


def build_rvs_ego_manifest(
    qa_path: Path,
    rvs_ego_json_path: Path,
    frame_root: Path,
    *,
    delays_seconds: Sequence[float] = (0.0, 300.0, 600.0, 1200.0, 1800.0),
    include_open_ended: bool = False,
    frame_counts_by_video_id: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build strict intersection RVS-Ego delayed-query manifest over the 10 continuous Ego4D streams."""
    rows = json.loads(Path(qa_path).read_text())
    vid_meta = json.loads(Path(rvs_ego_json_path).read_text())
    delays = [float(d) for d in delays_seconds]
    max_delay = max(delays)
    allowed_types = {"Whether Something Happened(Y/N)", "Order Judging(Y/N)"}
    if include_open_ended:
        allowed_types.add("What event order")

    # Identify the longest cumulative clip folder for each original Ego4D video.
    longest_by_orig: dict[str, dict[str, Any]] = {}
    for v in vid_meta:
        orig = v["original_video"]
        if orig not in longest_by_orig or v["end_time"] > longest_by_orig[orig]["end_time"]:
            longest_by_orig[orig] = v

    frames_by_orig: dict[str, tuple[list[Path], float, float]] = {}
    for orig, meta in sorted(longest_by_orig.items()):
        vdir = Path(frame_root) / meta["video_id"]
        if frame_counts_by_video_id is not None:
            cnt = int(frame_counts_by_video_id.get(meta["video_id"], 0))
            if cnt < 2:
                raise FileNotFoundError(
                    f"Missing or insufficient frame count for RVS-Ego {meta['video_id']} (for {orig}): {cnt}"
                )
            frames = [vdir / f"{i + 1:06d}.jpg" for i in range(cnt)]
        else:
            if not vdir.is_dir():
                raise FileNotFoundError(f"Missing RVS-Ego longest prefix dir: {vdir} (for {orig})")
            frames = sorted(vdir.glob("*.jpg"), key=_numeric_frame_key)
            if len(frames) < 2:
                raise ValueError(f"Too few frames in {vdir}: {len(frames)}")
        span_sec = float(meta["end_time"] - meta["start_time"])
        # Derive exact empirical native fps from extracted frame count & clip span (typically 1.0 fps).
        native_fps = (len(frames) - 1) / span_sec if span_sec > 0 else 1.0
        frames_by_orig[orig] = (frames, span_sec, native_fps)

    by_orig: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_short = 0
    skipped_ambiguous_yn = 0
    for r in rows:
        atype = r.get("answer_type")
        if atype not in allowed_types:
            continue
        orig = r["video_name"]
        if orig not in frames_by_orig:
            continue
        frames, span_sec, _ = frames_by_orig[orig]
        t0_sec = float(r["end_time"])
        if t0_sec + max_delay > span_sec + 1e-6:
            skipped_short += 1
            continue
        if atype.endswith("(Y/N)"):
            yn = _parse_clean_yn(r["answer"])
            if yn is None:
                skipped_ambiguous_yn += 1
                continue
            q_item = {
                "sample_id": f"rvsego-{r['id']}",
                "raw_id": str(r["id"]),
                "task": atype,
                "question_type_group": RVS_TASK_GROUPS[atype],
                "t0_seconds": t0_sec,
                "delays_seconds": delays,
                "question": r["question"],
                "prompt": YES_NO_PROMPT.format(question=r["question"]),
                "answer": yn,
                "raw_answer": r["answer"],
                "choices": ["Yes", "No"],
                "scoring": "binary_yes_no",
                "max_new_tokens": 8,
                "raw_meta": {
                    "video_id": r.get("video_id"),
                    "start_time": r.get("start_time"),
                    "end_time": r.get("end_time"),
                    "gt_duration": r.get("gt_duration"),
                    "duration": r.get("duration"),
                    "answer": r.get("answer"),
                },
            }
        else:
            q_item = {
                "sample_id": f"rvsego-{r['id']}",
                "raw_id": str(r["id"]),
                "task": atype,
                "question_type_group": RVS_TASK_GROUPS[atype],
                "t0_seconds": t0_sec,
                "delays_seconds": delays,
                "question": r["question"],
                "prompt": OPEN_ENDED_PROMPT.format(question=r["question"]),
                "answer": r["answer"],
                "raw_answer": r["answer"],
                "choices": None,
                "scoring": "open_ended",
                "max_new_tokens": 48,
            }
        by_orig[orig].append(q_item)

    episodes = []
    total_q = 0
    task_counts: Counter[str] = Counter()
    for orig in sorted(by_orig):
        frames, span_sec, native_fps = frames_by_orig[orig]
        qs = sorted(by_orig[orig], key=lambda q: (q["t0_seconds"], q["raw_id"]))
        total_q += len(qs)
        for q in qs:
            task_counts[q["task"]] += 1
        episodes.append({
            "dataset": "rvs_ego",
            "video_id": orig,
            "longest_prefix_id": longest_by_orig[orig]["video_id"],
            "video_duration_seconds": span_sec,
            "source": {
                "type": "frame_dir",
                "path": str(frames[0].parent),
                "frames": [p.name for p in frames],
                "timestamps": [float(i * span_sec / (len(frames) - 1)) for i in range(len(frames))],
                "native_fps": native_fps,
            },
            "questions": qs,
        })

    return {
        "dataset": "rvs_ego",
        "delays_seconds": delays,
        "total_questions": total_q,
        "total_videos": len(episodes),
        "skipped_too_short": skipped_short,
        "skipped_ambiguous_yn": skipped_ambiguous_yn,
        "task_counts": dict(sorted(task_counts.items())),
        "episodes": episodes,
    }


def build_mlvu_manifest(
    json_dir: Path,
    video_root: Path,
    *,
    per_task: int | None = 15,
    delays_seconds: Sequence[float] = (0.0, 150.0, 300.0, 600.0),
    tail_video_path: Path | None = None,
    min_duration: float = 240.0,
    max_duration: float = 720.0,
    seed: int = 0,
    require_video_exists: bool = True,
    deduplicate_question_candidates: bool = False,
    pin_sample_ids: Sequence[str] | None = None,
    available_videos_by_subdir: Mapping[str, set[str] | frozenset[str] | Sequence[str]] | None = None,
    pre_audit_mode: str = "none",
) -> dict[str, Any]:
    """Build stratified 4-task MLVU manifest (Needle, Count, Order, PlotQA) with optional synthetic tail.

    Args:
      per_task: Maximum videos per task, or ``None`` for all eligible unique videos.
      require_video_exists: If True (default), keep only videos present on disk under ``video_root``
        (or listed in ``available_videos_by_subdir``). If False, allow building download-ready
        expansion manifests directly from official MLVU JSON metadata while recording
        ``video_available_locally`` on every episode.
      deduplicate_question_candidates: If True, skip secondary synthetic haystack clips whose
        normalized ``(question, sorted_candidates)`` duplicates an already-selected item.
      pin_sample_ids: Optional existing sample_ids (e.g. previously audited on-disk items) to
        prioritize first within each task before sampling additional expansion videos.
      pre_audit_mode: Optional ``"strict"`` / ``"ultra_strict"`` pre-filter applied *before*
        ``per_task`` sampling so an expanded ``per_task=40`` manifest yields exactly 40 clean
        items per task without reducing count post-hoc (strictly model-blind!).
    """
    from .delayed_query_audit import audit_question

    if pre_audit_mode not in ("none", "strict", "ultra_strict"):
        raise ValueError(f"Unsupported pre_audit_mode: {pre_audit_mode}")

    task_files = [
        ("2_needle.json", "needle", "findNeedle"),
        ("4_count.json", "count", "count"),
        ("5_order.json", "order", "order"),
        ("1_plotQA.json", "plotQA", "plotQA"),
    ]
    delays = [float(d) for d in delays_seconds]
    if max(delays) > 0 and tail_video_path is None:
        raise ValueError("tail_video_path is required when MLVU delays include > 0s.")

    pinned = set(pin_sample_ids or ())
    rng = random.Random(seed)
    episodes = []
    task_counts: Counter[str] = Counter()
    total_q = 0
    local_count = 0
    missing_local_videos: list[str] = []
    dedup_skipped = 0
    pre_audit_excluded: list[dict[str, Any]] = []

    for json_name, subdir, expected_qtype in task_files:
        rows = json.loads((Path(json_dir) / json_name).read_text())
        avail_set = (
            set(available_videos_by_subdir.get(subdir, ()))
            if available_videos_by_subdir is not None
            else None
        )
        eligible: list[tuple[int, dict[str, Any], Path, bool]] = []
        seen_vids: set[str] = set()
        seen_qc: set[tuple[str, tuple[str, ...]]] = set()

        # First pass: index rows by sample_id so pinned items claim their video & question key first.
        indexed_rows = list(enumerate(rows))
        if pinned:
            indexed_rows.sort(
                key=lambda pair: (0 if f"mlvu-{subdir}-{pair[0]}" in pinned else 1, pair[0])
            )

        for idx, r in indexed_rows:
            dur = float(r.get("duration", 0.0))
            vpath = Path(video_root) / subdir / r["video"]
            is_local = (r["video"] in avail_set) if avail_set is not None else vpath.exists()
            if require_video_exists and not is_local:
                continue
            if not (min_duration <= dur <= max_duration):
                continue
            if r["video"] in seen_vids:
                continue  # 1 question per unique video for statistical independence
            cands = r.get("candidates") or []
            if r.get("answer") not in cands or len(cands) < 2:
                continue
            sid = f"mlvu-{subdir}-{idx}"
            qtype = r.get("question_type", expected_qtype)

            if pre_audit_mode != "none":
                ans_idx = list(cands).index(r["answer"])
                dec = audit_question({
                    "dataset": "mlvu",
                    "sample_id": sid,
                    "video_id": f"{subdir}/{r['video']}",
                    "task": qtype,
                    "t0_seconds": dur,
                    "question": r["question"],
                    "answer": chr(65 + ans_idx),
                    "answer_text": r["answer"],
                    "options": cands,
                })
                ok = (dec["audit_tier"] == "strict_keep") if pre_audit_mode == "strict" else bool(dec["ultra_strict_keep"])
                if not ok:
                    seen_vids.add(r["video"])
                    pre_audit_excluded.append({
                        "sample_id": sid,
                        "video_id": f"{subdir}/{r['video']}",
                        "task": qtype,
                        "audit_tier": dec["audit_tier"],
                        "reasons": dec["reasons"],
                    })
                    continue

            if deduplicate_question_candidates:
                qc_key = (
                    re.sub(r"\s+", " ", str(r["question"]).strip().lower()),
                    tuple(sorted(str(c).strip().lower() for c in cands)),
                )
                if qc_key in seen_qc:
                    dedup_skipped += 1
                    continue
                seen_qc.add(qc_key)

            seen_vids.add(r["video"])
            eligible.append((idx, r, vpath, is_local))

        eligible.sort(key=lambda x: (x[1]["video"], x[0]))
        if per_task is None or len(eligible) <= per_task:
            chosen = sorted(eligible, key=lambda x: x[0])
        elif pinned:
            pinned_items = [x for x in eligible if f"mlvu-{subdir}-{x[0]}" in pinned]
            unpinned_items = [x for x in eligible if f"mlvu-{subdir}-{x[0]}" not in pinned]
            need = max(0, per_task - len(pinned_items))
            extra = rng.sample(unpinned_items, min(need, len(unpinned_items)))
            chosen = sorted(pinned_items[:per_task] + extra, key=lambda x: x[0])
        else:
            chosen = sorted(rng.sample(eligible, per_task), key=lambda x: x[0])

        for idx, r, vpath, is_local in chosen:
            cands = list(r["candidates"])
            ans_idx = cands.index(r["answer"])
            letter = chr(65 + ans_idx)
            choices = [chr(65 + i) for i in range(len(cands))]
            formatted_opts = "; ".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(cands)) + ";"
            prompt = MLVU_MCQ_PROMPT.format(question=r["question"], options=formatted_opts)
            qtype = r.get("question_type", expected_qtype)
            dur = float(r["duration"])
            if is_local:
                local_count += 1
            else:
                missing_local_videos.append(f"{subdir}/{r['video']}")
            source: dict[str, Any]
            if max(delays) > 0:
                source = {
                    "type": "concat_video_tail",
                    "primary_path": str(vpath),
                    "primary_duration_seconds": dur,
                    "tail_path": str(tail_video_path),
                    "tail_start_seconds": 0.0,
                }
            else:
                source = {
                    "type": "video_file",
                    "path": str(vpath),
                }
            episodes.append({
                "dataset": "mlvu",
                "video_id": f"{subdir}/{r['video']}",
                "video_duration_seconds": dur,
                "video_available_locally": bool(is_local),
                "source": source,
                "questions": [{
                    "sample_id": f"mlvu-{subdir}-{idx}",
                    "raw_id": idx,
                    "task": qtype,
                    "question_type_group": MLVU_TASK_GROUPS.get(qtype, qtype),
                    "t0_seconds": dur,
                    "delays_seconds": delays,
                    "question": r["question"],
                    "prompt": prompt,
                    "answer": letter,
                    "answer_text": r["answer"],
                    "options": cands,
                    "choices": choices,
                    "scoring": "mlvu_multiple_choice",
                    "max_new_tokens": 16,
                }],
            })
            task_counts[qtype] += 1
            total_q += 1

    sample_to_video = {
        str(q["sample_id"]): str(ep["video_id"])
        for ep in episodes
        for q in ep["questions"]
    }
    return {
        "dataset": "mlvu",
        "delays_seconds": delays,
        "seed": seed,
        "is_synthetic_tail": max(delays) > 0,
        "tail_video_path": str(tail_video_path) if tail_video_path else None,
        "total_questions": total_q,
        "total_videos": len(episodes),
        "videos_available_locally": local_count,
        "videos_requiring_download": len(missing_local_videos),
        "missing_local_videos": sorted(missing_local_videos),
        "deduplicated_question_candidates": bool(deduplicate_question_candidates),
        "dedup_skipped_count": dedup_skipped,
        "pre_audit_mode": pre_audit_mode,
        "pre_audit_excluded_count": len(pre_audit_excluded),
        "pre_audit_excluded": pre_audit_excluded,
        "task_counts": dict(sorted(task_counts.items())),
        "power_profile": compute_power_profile(sample_to_video),
        "episodes": episodes,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="dataset", required=True)

    p_ovo = sub.add_parser("ovo")
    p_ovo.add_argument("--annotations", type=Path, required=True)
    p_ovo.add_argument("--durations", type=Path, required=True)
    p_ovo.add_argument("--videos", type=Path, required=True)
    p_ovo.add_argument("--delays", nargs="+", type=float, default=[0.0, 60.0, 150.0, 300.0])
    p_ovo.add_argument("--max-questions", type=int, default=None)
    p_ovo.add_argument("--seed", type=int, default=0)
    p_ovo.add_argument("--output", type=Path, required=True)

    p_mov = sub.add_parser("rvs-movie")
    p_mov.add_argument("--qa", type=Path, required=True)
    p_mov.add_argument("--frames", type=Path, required=True)
    p_mov.add_argument("--delays", nargs="+", type=float, default=[0.0, 150.0, 300.0, 600.0, 900.0])
    p_mov.add_argument("--include-open-ended", action="store_true")
    p_mov.add_argument("--output", type=Path, required=True)

    p_ego = sub.add_parser("rvs-ego")
    p_ego.add_argument("--qa", type=Path, required=True)
    p_ego.add_argument("--rvs-ego-json", type=Path, required=True)
    p_ego.add_argument("--frames", type=Path, required=True)
    p_ego.add_argument("--delays", nargs="+", type=float, default=[0.0, 300.0, 600.0, 1200.0, 1800.0])
    p_ego.add_argument("--include-open-ended", action="store_true")
    p_ego.add_argument("--output", type=Path, required=True)

    p_mlvu = sub.add_parser("mlvu")
    p_mlvu.add_argument("--json-dir", type=Path, required=True)
    p_mlvu.add_argument("--videos", type=Path, required=True)
    p_mlvu.add_argument("--per-task", type=str, default="15", help="Max videos per task, or 'all' for full eligible pool.")
    p_mlvu.add_argument("--delays", nargs="+", type=float, default=[0.0])
    p_mlvu.add_argument("--tail-video", type=Path, default=None)
    p_mlvu.add_argument("--min-duration", type=float, default=240.0)
    p_mlvu.add_argument("--max-duration", type=float, default=720.0)
    p_mlvu.add_argument("--seed", type=int, default=0)
    p_mlvu.add_argument("--allow-missing-videos", action="store_true")
    p_mlvu.add_argument("--deduplicate-questions", action="store_true")
    p_mlvu.add_argument("--output", type=Path, required=True)

    for sub_p in (p_ovo, p_mov, p_ego, p_mlvu):
        sub_p.add_argument(
            "--audit-mode",
            choices=["none", "strict", "ultra_strict"],
            default="none",
            help="Apply deterministic model-blind delay-invariance filtering to the generated manifest.",
        )
        sub_p.add_argument(
            "--revise-repairable-prompts",
            action="store_true",
            help="When --audit-mode != none, retain repairable wording items (e.g. MLVU shifting end-of-video wording) with disambiguated prompt text.",
        )

    args = parser.parse_args(argv)
    if args.dataset == "ovo":
        manifest = build_ovo_manifest(
            args.annotations, args.durations, args.videos,
            delays_seconds=args.delays, max_questions=args.max_questions, seed=args.seed,
        )
    elif args.dataset == "rvs-movie":
        manifest = build_rvs_movie_manifest(
            args.qa, args.frames, delays_seconds=args.delays, include_open_ended=args.include_open_ended,
        )
    elif args.dataset == "rvs-ego":
        manifest = build_rvs_ego_manifest(
            args.qa, args.rvs_ego_json, args.frames,
            delays_seconds=args.delays, include_open_ended=args.include_open_ended,
        )
    elif args.dataset == "mlvu":
        per_task_val = None if str(args.per_task).strip().lower() == "all" else int(args.per_task)
        manifest = build_mlvu_manifest(
            args.json_dir, args.videos, per_task=per_task_val, delays_seconds=args.delays,
            tail_video_path=args.tail_video, min_duration=args.min_duration,
            max_duration=args.max_duration, seed=args.seed,
            require_video_exists=not args.allow_missing_videos,
            deduplicate_question_candidates=args.deduplicate_questions,
            pre_audit_mode=(
                args.audit_mode
                if (per_task_val is not None and not args.revise_repairable_prompts)
                else "none"
            ),
        )
    else:
        raise ValueError(args.dataset)
    if args.audit_mode != "none":
        manifest = apply_delay_audit_to_manifest(
            manifest,
            audit_mode=args.audit_mode,
            revise_repairable_prompts=args.revise_repairable_prompts,
        )
    atomic_json(args.output, manifest)
    print(json.dumps({
        "dataset": manifest["dataset"],
        "audit_mode": args.audit_mode,
        "total_questions": manifest["total_questions"],
        "total_videos": manifest["total_videos"],
        "task_counts": manifest["task_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
