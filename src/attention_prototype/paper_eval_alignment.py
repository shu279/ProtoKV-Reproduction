"""Official upstream evaluation alignment helpers for pure ProtoKV reproduction.

Provides verified, self-contained, side-effect-free utilities audited directly
against the four public upstream repositories referenced by ProtoKV
(arXiv:2606.26762v1, Appendix C.1-C.2, Tables 1/3/5/10, Figure 3):

1. aiha-lab/InfiniPot-V @ 81a4dbe2e74660a8148cc2a6cee1148a9a268479
2. JoeLeelyf/OVO-Bench  @ c34093f9a072d93f9e1c6b923446dfba71f4528e
3. IVGSZ/Flash-VStream  @ 8f6bde2f397f4846505df4d03364d97617fc02ee
4. JUNJIE99/MLVU        @ bc1a68d1efbcdb949a20a83677e1e8b4ec9f3e79

The experiment guide distinguishes reference settings from variants.
"""
from __future__ import annotations

import ast
import inspect
import math
import re
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Upstream provenance (exact URLs and 40-character commit IDs)

UPSTREAM_REFS: dict[str, dict[str, str]] = {
    "infinipot_v": {
        "repo": "https://github.com/aiha-lab/InfiniPot-V",
        "commit": "81a4dbe2e74660a8148cc2a6cee1148a9a268479",
        "files": "qwen_inference_ovu.py, dataset_utils.py, kvcache_utils.py, scripts/run_ovu.sh",
    },
    "ovo_bench": {
        "repo": "https://github.com/JoeLeelyf/OVO-Bench",
        "commit": "c34093f9a072d93f9e1c6b923446dfba71f4528e",
        "files": "constant.py, inference.py, score.py, utils/OVOBench.py, utils/OVOBenchScore.py, models/QWen2VL.py",
    },
    "flash_vstream": {
        "repo": "https://github.com/IVGSZ/Flash-VStream",
        "commit": "8f6bde2f397f4846505df4d03364d97617fc02ee",
        "files": "Flash-VStream-Qwen/inference_mcq_vqa.py, Flash-VStream-Qwen/eval_activitynet_qa.py, Flash-VStream-Qwen/qwen_vl_utils/vision_process.py",
    },
    "mlvu": {
        "repo": "https://github.com/JUNJIE99/MLVU",
        "commit": "bc1a68d1efbcdb949a20a83677e1e8b4ec9f3e79",
        "files": "evaluation/multiple_choice_evaluation/choice_bench.py, data/1_plotQA.json..7_topic_reasoning.json",
    },
    "protokv_paper": {
        "repo": "https://arxiv.org/abs/2606.26762",
        "commit": "arXiv:2606.26762v1",
        "files": "Table 1, Figure 3, Table 2-3, Table 5-7, Appendix C.1-C.2, Table 9-10",
    },
}


# ---------------------------------------------------------------------------
# InfiniPot-V / Qwen2(.5)-VL 49,920-token & LLaVA-OV preprocessing presets

QWEN_IMAGE_FACTOR = 28
QWEN_MAX_ASPECT_RATIO = 200
INFINIPOT_V_DEFAULT_PIXELS = 128 * 28 * 28  # 100,352 (qwen_inference_ovu.py L36)
INFINIPOT_V_RAW_TOKEN_CAP = 49_920  # ProtoKV.pdf Appendix C.2 (384 units * 130)
INFINIPOT_V_MAX_FRAMES = 768  # InfiniPot-V scripts/run_ovu.sh L6, README.md L50
INFINIPOT_V_MIN_FRAMES = 4  # qwen_vl_utils/vision_process.py L25
INFINIPOT_V_FPS = 2.0  # qwen_vl_utils/vision_process.py L24
INFINIPOT_V_MAX_NEW_TOKENS = 300  # qwen_inference_ovu.py L34

INFINIPOT_V_QWEN_PRESET: dict[str, Any] = {
    "fps": INFINIPOT_V_FPS,
    "min_frames": INFINIPOT_V_MIN_FRAMES,
    "max_frames": INFINIPOT_V_MAX_FRAMES,
    "frame_factor": 2,
    "min_pixels": INFINIPOT_V_DEFAULT_PIXELS,
    "max_pixels": INFINIPOT_V_DEFAULT_PIXELS,
    "raw_token_cap": INFINIPOT_V_RAW_TOKEN_CAP,
    "patch_size": 14,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
    "max_new_tokens": INFINIPOT_V_MAX_NEW_TOKENS,
    "do_sample": False,
    "repetition_penalty": 1.0,
}

LLAVA_OV_PAPER_PRESET: dict[str, Any] = {
    "fps": 0.5,
    "tokens_per_frame": 196,
    "spatial_grid_hw": (14, 14),
    "raw_token_cap": None,
    "conv_template": "qwen_1_5",
    "do_sample": False,
    "temperature": 0.0,
}


def round_by_factor(number: float, factor: int) -> int:
    """Return the closest integer to ``number`` divisible by ``factor``."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    return round(number / factor) * factor


def ceil_by_factor(number: float, factor: int) -> int:
    """Return the smallest integer >= ``number`` divisible by ``factor``."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    return math.ceil(number / factor) * factor


def floor_by_factor(number: float, factor: int) -> int:
    """Return the largest integer <= ``number`` divisible by ``factor``."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    return math.floor(number / factor) * factor


def smart_resize_qwen(
    height: int,
    width: int,
    *,
    factor: int = QWEN_IMAGE_FACTOR,
    min_pixels: int = INFINIPOT_V_DEFAULT_PIXELS,
    max_pixels: int = INFINIPOT_V_DEFAULT_PIXELS,
) -> tuple[int, int]:
    """Pure-Python match to ``qwen_vl_utils.vision_process.smart_resize``."""
    if height < 1 or width < 1:
        raise ValueError(f"Expected positive image dimensions, got ({height}, {width})")
    if factor < 1:
        raise ValueError(f"factor must be positive, got {factor}")
    if min_pixels < 1 or max_pixels < min_pixels:
        raise ValueError(f"Expected 0 < min_pixels <= max_pixels, got ({min_pixels}, {max_pixels})")
    if max(height, width) / min(height, width) > QWEN_MAX_ASPECT_RATIO:
        raise ValueError(
            f"Aspect ratio exceeds {QWEN_MAX_ASPECT_RATIO}: {max(height, width) / min(height, width):.2f}"
        )
    h_bar = max(factor, round_by_factor(height, factor))
    w_bar = max(factor, round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, floor_by_factor(height / beta, factor))
        w_bar = max(factor, floor_by_factor(width / beta, factor))
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = ceil_by_factor(height * beta, factor)
        w_bar = ceil_by_factor(width * beta, factor)
    return int(h_bar), int(w_bar)


@dataclass(frozen=True)
class FrameBudgetPlan:
    """Deterministic InfiniPot-V / Qwen2(.5)-VL sampling and token-cap plan."""

    num_source_frames: int
    source_fps: float
    resized_height: int
    resized_width: int
    tokens_per_unit: int
    unbounded_nframes: int
    nframes_after_max_frames: int
    nframes_final: int
    padding_frames: int
    temporal_units: int
    raw_visual_tokens: int
    raw_token_cap: int
    effective_fps: float
    capped_by_max_frames: bool
    capped_by_raw_token_cap: bool
    selected_indices: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["selected_indices"] = list(self.selected_indices)
        return d


def compute_infinipot_frame_budget(
    num_source_frames: int,
    source_fps: float,
    height: int,
    width: int,
    *,
    fps: float = INFINIPOT_V_FPS,
    min_frames: int = INFINIPOT_V_MIN_FRAMES,
    max_frames: int = INFINIPOT_V_MAX_FRAMES,
    frame_factor: int = 2,
    min_pixels: int = INFINIPOT_V_DEFAULT_PIXELS,
    max_pixels: int = INFINIPOT_V_DEFAULT_PIXELS,
    raw_token_cap: int = INFINIPOT_V_RAW_TOKEN_CAP,
    patch_size: int = 14,
    spatial_merge_size: int = 2,
    temporal_patch_size: int = 2,
) -> FrameBudgetPlan:
    """Compute exact InfiniPot-V / Qwen2(.5)-VL frame count, resize, and 49,920-token cap.

    Follows ``qwen_vl_utils.vision_process.fetch_video`` (``fps=2.0``,
    ``min_frames=4``, ``max_frames=768``, even ``frame_factor=2``,
    ``min_pixels=max_pixels=128*28*28``) and additionally enforces ProtoKV
    Appendix C.2's hard ``raw_token_cap=49,920`` ceiling so aspect ratios that
    round up under ``min_pixels`` (e.g., square 224x224 -> 336x336 = 144 tok/unit)
    never exceed 49,920 visual tokens.
    """
    if num_source_frames < 1:
        raise ValueError("num_source_frames must be >= 1")
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("source_fps must be positive and finite")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive and finite")
    if min_frames < 1 or max_frames < min_frames:
        raise ValueError("Expected 1 <= min_frames <= max_frames")
    if raw_token_cap < 1:
        raise ValueError("raw_token_cap must be >= 1")

    factor = patch_size * spatial_merge_size
    rh, rw = smart_resize_qwen(
        height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels
    )
    tokens_per_unit = (rh // factor) * (rw // factor)
    max_units_by_cap = raw_token_cap // tokens_per_unit
    if max_units_by_cap < 1:
        raise ValueError(
            f"Single temporal unit ({tokens_per_unit} tokens) exceeds raw_token_cap={raw_token_cap}"
        )
    max_frames_by_cap = max_units_by_cap * temporal_patch_size

    raw_target = num_source_frames / source_fps * fps
    unbounded = max(1, round_by_factor(raw_target, frame_factor))

    nframes = unbounded
    if nframes < min_frames:
        nframes = ceil_by_factor(min_frames, frame_factor)
    capped_by_max_frames = nframes > max_frames
    if capped_by_max_frames:
        nframes = floor_by_factor(max_frames, frame_factor)
    nframes_after_max_frames = min(nframes, num_source_frames)
    if nframes_after_max_frames >= frame_factor:
        nframes_after_max_frames = floor_by_factor(nframes_after_max_frames, frame_factor)
    nframes_after_max_frames = max(1, nframes_after_max_frames)

    capped_by_raw_token_cap = nframes_after_max_frames > max_frames_by_cap
    nframes_final = min(nframes_after_max_frames, max_frames_by_cap)
    if nframes_final >= frame_factor:
        nframes_final = floor_by_factor(nframes_final, frame_factor)
    nframes_final = max(1, nframes_final)

    padding_frames = (-nframes_final) % temporal_patch_size
    temporal_units = (nframes_final + padding_frames) // temporal_patch_size
    raw_visual_tokens = temporal_units * tokens_per_unit
    if raw_visual_tokens > raw_token_cap:
        raise RuntimeError(
            f"Internal error: computed raw_visual_tokens={raw_visual_tokens} > {raw_token_cap}"
        )

    if nframes_final == 1:
        indices = (0,)
    else:
        indices = tuple(
            int(x) for x in np.linspace(0, num_source_frames - 1, nframes_final).round().astype(int)
        )
    effective_fps = float(nframes_final / num_source_frames * source_fps)

    return FrameBudgetPlan(
        num_source_frames=num_source_frames,
        source_fps=float(source_fps),
        resized_height=rh,
        resized_width=rw,
        tokens_per_unit=tokens_per_unit,
        unbounded_nframes=unbounded,
        nframes_after_max_frames=nframes_after_max_frames,
        nframes_final=nframes_final,
        padding_frames=padding_frames,
        temporal_units=temporal_units,
        raw_visual_tokens=raw_visual_tokens,
        raw_token_cap=raw_token_cap,
        effective_fps=effective_fps,
        capped_by_max_frames=capped_by_max_frames,
        capped_by_raw_token_cap=capped_by_raw_token_cap,
        selected_indices=indices,
    )


def get_rope_index_compat(
    model: Any,
    input_ids: Tensor,
    *,
    video_grid_thw: Tensor | None = None,
    image_grid_thw: Tensor | None = None,
    second_per_grid_ts: Sequence[float] | Tensor | None = None,
    attention_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Call ``model.get_rope_index`` safely on both Qwen2-VL and Qwen2.5-VL.

    ``Qwen2.5-VL`` accepts ``second_per_grid_ts`` while ``Qwen2-VL`` (used in
    ProtoKV Paper Table 3 & Table 10) does not accept that keyword argument
    (verified in ``InfiniPot-V/qwen_inference_ovu.py`` L221 & L315).
    """
    inner = getattr(model, "model", model)
    fn = getattr(inner, "get_rope_index", None)
    if fn is None:
        fn = getattr(model, "get_rope_index", None)
    if fn is None:
        raise AttributeError("Provided model exposes no get_rope_index method.")

    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    kwargs: dict[str, Any] = {}
    if video_grid_thw is not None:
        kwargs["video_grid_thw"] = video_grid_thw
    if image_grid_thw is not None:
        kwargs["image_grid_thw"] = image_grid_thw
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask
    if second_per_grid_ts is not None and (accepts_var_kw or "second_per_grid_ts" in params):
        kwargs["second_per_grid_ts"] = second_per_grid_ts
    return fn(input_ids, **kwargs)


# ---------------------------------------------------------------------------
# OVO-Bench official prompts, parsers & 3-category macro scoring
# Source: JoeLeelyf/OVO-Bench @ c34093f9a072d93f9e1c6b923446dfba71f4528e

OVO_BACKWARD_TASKS: tuple[str, ...] = ("EPM", "ASI", "HLD")
OVO_REALTIME_TASKS: tuple[str, ...] = ("OCR", "ACR", "ATR", "STU", "FPD", "OJR")
OVO_FORWARD_TASKS: tuple[str, ...] = ("REC", "SSR", "CRR")
OVO_ALL_TASKS: tuple[str, ...] = OVO_BACKWARD_TASKS + OVO_REALTIME_TASKS + OVO_FORWARD_TASKS
OVO_MAX_NEW_TOKENS = 128  # OVO-Bench/models/QWen2VL.py L78

# Verbatim from OVO-Bench/constant.py L6-13 (note trailing space on L11!)
OVO_BR_PROMPT_TEMPLATE_OFFICIAL = (
    "\nQuestion: {}\n"
    "Options:\n"
    "{}\n\n"
    "Respond only with the letter corresponding to your chosen option (e.g., A, B, C). \n"
    "Do not include any additional text or explanation in your response.\n"
)

# Verbatim from OVO-Bench/constant.py L24-32
OVO_REC_PROMPT_TEMPLATE_OFFICIAL = (
    "\nYou're watching a video in which people may perform a certain type of action repetively. \n"
    "The person performing this kind of action are referred to as 'they' in the following statement.\n"
    "You're task is to count how many times have different people in the video perform this kind of action in total.\n"
    "One complete motion counts as one. \n"
    "Now, answer the following question: {}\n"
    "Provide your answer as a single number (e.g., 0, 1, 2, 3\u2026) indicating the total count.\n"
    "Do not include any additional text or explanation in your response.\n"
)

# Verbatim from OVO-Bench/constant.py L43-50
OVO_SSR_PROMPT_TEMPLATE_OFFICIAL = (
    "\nYou're watching a tutorial video which contain a sequential of steps. \n"
    "The following is one step from the whole procedures: \n"
    "{}\n"
    "Your task is to determine if the man or woman in the video is currently performing this step.\n"
    "Answer only with \u201cYes\u201d or \u201cNo\u201d.\n"
    "Do not include any additional text or explanation in your response.\n"
)

# Verbatim from OVO-Bench/constant.py L53-60
OVO_CRR_PROMPT_TEMPLATE_OFFICIAL = (
    "\nYou're responsible of answering questions based on the video content. \n"
    "The following question are relevant to the latest frames, i.e. the end of the video.\n"
    "{}\n"
    "Decide whether existing visual content, especially latest frames, i.e. frames that near the end of the video, provide enough information for answering the question.\n"
    "Answer only with \u201cYes\u201d or \u201cNo\u201d.\n"
    "Do not include any additional text or explanation in your response.\n"
)


def ovo_category_for(task: str) -> str:
    if task in OVO_BACKWARD_TASKS:
        return "backward"
    if task in OVO_REALTIME_TASKS:
        return "realtime"
    if task in OVO_FORWARD_TASKS:
        return "forward"
    raise ValueError(f"Unknown OVO-Bench task: {task!r}")


def format_ovo_prompt(
    record: Mapping[str, Any],
    *,
    forward_index: int = 0,
    exact_official_whitespace: bool = True,
) -> tuple[str, str]:
    """Render official OVO-Bench prompt and ground-truth string for all 12 tasks.

    Matches ``OVO-Bench/utils/OVOBench.py`` L126-141 and ``constant.py`` L6-60.
    """
    task = str(record["task"])
    if task in OVO_BACKWARD_TASKS or task in OVO_REALTIME_TASKS:
        options = record.get("options")
        gt_idx = record.get("gt")
        question = record.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("OVO BR record requires a nonempty question string.")
        if not isinstance(options, list) or not 2 <= len(options) <= 26:
            raise ValueError("OVO BR record requires 2-26 options.")
        if (
            not isinstance(gt_idx, int)
            or isinstance(gt_idx, bool)
            or not 0 <= gt_idx < len(options)
        ):
            raise ValueError("OVO BR record requires integer zero-based gt index.")
        formatted_opts = "; ".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options)) + ";"
        tmpl = OVO_BR_PROMPT_TEMPLATE_OFFICIAL
        if not exact_official_whitespace:
            tmpl = tmpl.replace("(e.g., A, B, C). \n", "(e.g., A, B, C).\n")
        return tmpl.format(question, formatted_opts), chr(65 + gt_idx)

    if task == "REC":
        activity = str(record["activity"])
        question = "How many times did they " + activity + "?"
        test_info = record["test_info"][forward_index]
        return OVO_REC_PROMPT_TEMPLATE_OFFICIAL.format(question), str(test_info["count"])

    if task == "SSR":
        test_info = record["test_info"][forward_index]
        step = str(test_info["step"])
        gt = "No" if int(test_info["type"]) == 0 else "Yes"
        return OVO_SSR_PROMPT_TEMPLATE_OFFICIAL.format(step), gt

    if task == "CRR":
        test_info = record["test_info"][forward_index]
        question = str(record["question"])
        gt = "No" if int(test_info["type"]) == 0 else "Yes"
        return OVO_CRR_PROMPT_TEMPLATE_OFFICIAL.format(question), gt

    raise ValueError(f"Unknown OVO-Bench task: {task!r}")


def parse_mcq_letter(
    prediction: str,
    valid_letters: Sequence[str] = ("A", "B", "C", "D"),
) -> str | None:
    """Strict whole-answer MCQ letter parser (never credits ambiguous multi-letter text)."""
    valid = {str(x).upper() for x in valid_letters}
    match = re.fullmatch(
        r"\s*(?:(?:the\s+)?(?:answer|option|best\s+option)(?:\s+is)?\s*:?\s*)?"
        r"(?:([A-Z])|\(([A-Z])\)|\[([A-Z])\])\s*[.]?\s*",
        prediction,
        re.IGNORECASE,
    )
    if not match:
        return None
    letter = next(g.upper() for g in match.groups() if g)
    return letter if letter in valid else None


def score_ovo_response(
    response: str | None,
    ground_truth: str,
    task: str,
    *,
    valid_letters: Sequence[str] = ("A", "B", "C", "D", "E"),
) -> dict[str, Any]:
    """Score one OVO-Bench prediction with exact upstream rules + strict diagnostic.

    Upstream rules (``OVO-Bench/utils/OVOBenchScore.py`` L13-69):
    - Backward / Real-time: ``int(ground_truth in response)`` (case-sensitive).
    - REC: ``"".join(re.findall(r'\\d+', response)) == str(ground_truth)``.
    - SSR / CRR: exact ``"Y"``/``"N"`` match or ``ground_truth in response``.
    """
    category = ovo_category_for(task)
    if response is None:
        return {
            "task": task,
            "category": category,
            "official_correct": False,
            "strict_correct": False,
            "parsed_answer": None,
        }

    if task in OVO_BACKWARD_TASKS or task in OVO_REALTIME_TASKS:
        official = ground_truth in response
        parsed = parse_mcq_letter(response, valid_letters=valid_letters)
        return {
            "task": task,
            "category": category,
            "official_correct": bool(official),
            "strict_correct": parsed == ground_truth,
            "parsed_answer": parsed,
        }

    if task == "REC":
        digits = "".join(re.findall(r"\d+", response))
        official = digits == str(ground_truth)
        return {
            "task": task,
            "category": category,
            "official_correct": bool(official),
            "strict_correct": response.strip() == str(ground_truth),
            "parsed_answer": digits or None,
        }

    # SSR / CRR
    gt_norm = "Yes" if str(ground_truth).strip().lower().startswith("y") else "No"
    if (response == "N" and gt_norm == "No") or (response == "Y" and gt_norm == "Yes"):
        official = True
    else:
        official = gt_norm in response
    parsed_yn = parse_binary_yes_no(response)
    return {
        "task": task,
        "category": category,
        "official_correct": bool(official),
        "strict_correct": parsed_yn == gt_norm,
        "parsed_answer": parsed_yn,
    }


def aggregate_ovo_scores(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate OVO-Bench scores following ``OVOBenchScore.py`` L82-134.

    Computes per-task accuracy, per-category unweighted task macro-average,
    and official 3-category overall average when all three categories are present.
    """
    by_task: dict[str, list[bool]] = defaultdict(list)
    by_task_strict: dict[str, list[bool]] = defaultdict(list)
    for row in records:
        t = str(row["task"])
        ovo_category_for(t)
        by_task[t].append(bool(row["official_correct"]))
        by_task_strict[t].append(bool(row.get("strict_correct", row["official_correct"])))

    task_stats: dict[str, dict[str, Any]] = {}
    for t in sorted(by_task):
        vals = by_task[t]
        svals = by_task_strict[t]
        task_stats[t] = {
            "category": ovo_category_for(t),
            "count": len(vals),
            "official_accuracy": sum(vals) / len(vals),
            "strict_accuracy": sum(svals) / len(svals),
        }

    categories: dict[str, dict[str, Any]] = {}
    for cat_name, cat_tasks in (
        ("backward", OVO_BACKWARD_TASKS),
        ("realtime", OVO_REALTIME_TASKS),
        ("forward", OVO_FORWARD_TASKS),
    ):
        present = [t for t in cat_tasks if t in task_stats]
        if present:
            cat_count = sum(task_stats[t]["count"] for t in present)
            categories[cat_name] = {
                "count": cat_count,
                "tasks_present": present,
                "official_task_macro_accuracy": sum(
                    task_stats[t]["official_accuracy"] for t in present
                ) / len(present),
                "strict_task_macro_accuracy": sum(
                    task_stats[t]["strict_accuracy"] for t in present
                ) / len(present),
            }

    total_count = sum(len(v) for v in by_task.values())
    micro_acc = (
        sum(sum(v) for v in by_task.values()) / total_count if total_count else None
    )
    three_cat = (
        sum(categories[c]["official_task_macro_accuracy"] for c in ("backward", "realtime", "forward")) / 3.0
        if all(c in categories for c in ("backward", "realtime", "forward"))
        else None
    )
    present_cat_macro = (
        sum(c["official_task_macro_accuracy"] for c in categories.values()) / len(categories)
        if categories
        else None
    )
    return {
        "total_count": total_count,
        "micro_official_accuracy": micro_acc,
        "official_three_category_avg": three_cat,
        "present_category_macro_avg": present_cat_macro,
        "categories": categories,
        "tasks": task_stats,
    }


# ---------------------------------------------------------------------------
# MLVU official 7-task MCQ prompts, parsers & M-Avg scoring
# Sources: aiha-lab/InfiniPot-V @ 81a4dbe2 (Table 3/10) & JUNJIE99/MLVU @ bc1a68d1

MLVU_TABLE10_TASKS: tuple[dict[str, Any], ...] = (
    {"key": "order", "json_file": "5_order.json", "subdir": "order", "question_type": "order", "paper_abbr": "Order", "official_dev_count": 259},
    {"key": "count", "json_file": "4_count.json", "subdir": "count", "question_type": "count", "paper_abbr": "Count", "official_dev_count": 206},
    {"key": "anomaly_reco", "json_file": "6_anomaly_reco.json", "subdir": "anomaly_reco", "question_type": "anomaly_reco", "paper_abbr": "AR", "official_dev_count": 200},
    {"key": "needle", "json_file": "2_needle.json", "subdir": "needle", "question_type": "findNeedle", "paper_abbr": "Needle", "official_dev_count": 355},
    {"key": "plotQA", "json_file": "1_plotQA.json", "subdir": "plotQA", "question_type": "plotQA", "paper_abbr": "PlotQA", "official_dev_count": 539},
    {"key": "ego", "json_file": "3_ego.json", "subdir": "ego", "question_type": "ego", "paper_abbr": "Ego", "official_dev_count": 352},
    {"key": "topic_reasoning", "json_file": "7_topic_reasoning.json", "subdir": "topic_reasoning", "question_type": "topic_reasoning", "paper_abbr": "TR", "official_dev_count": 264},
)

MLVU_OFFICIAL_SYSTEM_PROMPT = (
    "Carefully watch this video and pay attention to every detail. "
    "Based on your observations, select the best option that accurately addresses the question."
)
MLVU_OFFICIAL_ASSISTANT_PREFILL = "Best Option: ("


def normalize_mlvu_task_key(task_name: str) -> str:
    """Map MLVU task aliases (``findNeedle``, ``AR``, ``TR``, etc.) to canonical keys."""
    raw = str(task_name).strip()
    aliases = {
        "order": "order",
        "action order": "order",
        "count": "count",
        "action count": "count",
        "anomaly_reco": "anomaly_reco",
        "ar": "anomaly_reco",
        "anomaly recognition": "anomaly_reco",
        "needle": "needle",
        "findneedle": "needle",
        "needle qa": "needle",
        "plotqa": "plotQA",
        "ego": "ego",
        "ego reasoning": "ego",
        "topic_reasoning": "topic_reasoning",
        "tr": "topic_reasoning",
        "topic reasoning": "topic_reasoning",
    }
    key = aliases.get(raw.lower())
    if key is None:
        raise ValueError(f"Unknown MLVU MCQ task: {task_name!r}")
    return key


def format_mlvu_prompt(
    question: str,
    candidates: Sequence[str],
    *,
    style: str = "infinipot_v",
) -> dict[str, str | None]:
    """Format an MLVU MCQ prompt using verified upstream templates.

    Styles:
    - ``"infinipot_v"`` (default, used by ProtoKV Table 3 & Table 10): exact match
      to ``InfiniPot-V/dataset_utils.py`` L168-183 (standard Qwen system prompt,
      no assistant prefill).
    - ``"mlvu_official"``: exact match to ``JUNJIE99/MLVU/evaluation/multiple_choice_evaluation/choice_bench.py``
      L79-90 & L163-167 (custom system prompt + ``Only give the best option.`` +
      assistant prefill ``"Best Option: ("``).
    - ``"legacy"``: matches our prior ``delayed_query_manifests.py`` L57-64 for
      controlled A/B prompt diagnostics.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("MLVU question must be a nonempty string.")
    if not candidates or not 2 <= len(candidates) <= 26:
        raise ValueError("MLVU candidates must contain 2-26 options.")

    if style == "infinipot_v":
        lines = [f"Question: {question}", "Options:"]
        for idx, cand in enumerate(candidates):
            lines.append(f"({chr(ord('A') + idx)}) {cand}")
        if len(candidates) == 4:
            lines.append("Respond with only the letter (A, B, C or D) of the correct option.")
        else:
            lines.append("Please answer with the letter for the correct option.")
        return {
            "system_prompt": None,
            "user_prompt": "\n".join(lines),
            "assistant_prefill": None,
        }

    if style == "mlvu_official":
        lines = [f"Question: {question}", "Options:"]
        for idx, cand in enumerate(candidates):
            lines.append(f"({chr(ord('A') + idx)}) {cand}")
        base_q = "\n".join(lines)
        return {
            "system_prompt": MLVU_OFFICIAL_SYSTEM_PROMPT,
            "user_prompt": base_q + "\nOnly give the best option.",
            "assistant_prefill": MLVU_OFFICIAL_ASSISTANT_PREFILL,
        }

    if style == "legacy":
        formatted_opts = "; ".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(candidates)) + ";"
        user_prompt = (
            f"\nQuestion: {question}\n"
            f"Options:\n"
            f"{formatted_opts}\n\n"
            "Respond only with the letter corresponding to your chosen option (e.g., A, B, C, D).\n"
            "Do not include any additional text or explanation in your response.\n"
        )
        return {
            "system_prompt": None,
            "user_prompt": user_prompt,
            "assistant_prefill": None,
        }

    raise ValueError(f"Unsupported MLVU prompt style: {style!r}")


def parse_mlvu_answer(
    response: str,
    *,
    style: str = "infinipot_v",
    valid_letters: Sequence[str] = ("A", "B", "C", "D"),
) -> str | None:
    """Parse MLVU MCQ answer using exact upstream extraction rules.

    - ``"infinipot_v"``: matches ``InfiniPot-V/dataset_utils.py`` L225-249
      (strips literal ``"Answer"`` then takes first ``[\\(\\ \\[]*([A-D])[\\)\\.\\ \\]]*`` match).
    - ``"mlvu_official"``: matches ``JUNJIE99/MLVU/.../choice_bench.py`` L105-119
      (character before ``")"`` if present, else stripped uppercase letter).
    - ``"strict"``: unambiguous whole-answer letter only via ``parse_mcq_letter``.
    """
    valid = [str(x).upper() for x in valid_letters]
    if not response:
        return None

    if style == "infinipot_v":
        cleaned = response.replace("Answer", "")
        max_letter = max(valid)
        pattern = rf"[\(\ \[]*([A-{max_letter}])[\)\.\ \]]*"
        matches = re.findall(pattern, cleaned)
        if matches:
            cand = matches[0].strip().strip("()")
            if cand in valid:
                return cand
        return None

    if style == "mlvu_official":
        pred = response.strip()
        if ")" in pred:
            idx = pred.index(")")
            pred = pred[idx - 1 : idx] if idx > 0 else ""
        pred = pred.strip().upper()
        return pred if pred in valid else None

    if style == "strict":
        return parse_mcq_letter(response, valid_letters=valid)

    raise ValueError(f"Unsupported MLVU parse style: {style!r}")


def aggregate_mlvu_scores(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute per-task accuracy and official MLVU unweighted macro-average ``M-Avg``."""
    by_task: dict[str, list[bool]] = defaultdict(list)
    for row in records:
        key = normalize_mlvu_task_key(str(row["task"]))
        by_task[key].append(bool(row["correct"]))

    task_stats: dict[str, dict[str, Any]] = {}
    for entry in MLVU_TABLE10_TASKS:
        k = entry["key"]
        if k in by_task:
            vals = by_task[k]
            task_stats[k] = {
                "paper_abbr": entry["paper_abbr"],
                "count": len(vals),
                "correct": sum(vals),
                "accuracy": sum(vals) / len(vals),
            }

    total_q = sum(v["count"] for v in task_stats.values())
    total_correct = sum(v["correct"] for v in task_stats.values())
    m_avg = (
        sum(v["accuracy"] for v in task_stats.values()) / len(task_stats)
        if task_stats
        else None
    )
    return {
        "total_count": total_q,
        "tasks_present": list(task_stats.keys()),
        "all_seven_tasks_present": len(task_stats) == 7,
        "m_avg": m_avg,
        "micro_accuracy": (total_correct / total_q) if total_q else None,
        "tasks": task_stats,
    }


# ---------------------------------------------------------------------------
# Flash-VStream / RVS official prompts, 3-type retrospective filter & 0-5 judge
# Source: IVGSZ/Flash-VStream @ 8f6bde2f397f4846505df4d03364d97617fc02ee

RVS_RETROSPECTIVE_ANSWER_TYPES: tuple[str, ...] = (
    "Whether Something Happened(Y/N)",
    "Order Judging(Y/N)",
    "What event order",
)
_RVS_RETROSPECTIVE_LOWER = {t.lower() for t in RVS_RETROSPECTIVE_ANSWER_TYPES}

RVS_FLASH_VSTREAM_QWEN_PREFIX = "Answer the following open-ended question based on the video. "
RVS_QWEN_MAX_NEW_TOKENS = 128  # Flash-VStream-Qwen/inference_mcq_vqa.py L343
RVS_LLAVA_MAX_NEW_TOKENS = 1024  # Flash-VStream-LLaVA/.../model_msvd_qa_featuresloader.py L153
RVS_JUDGE_MODEL = "gpt-3.5-turbo-0125"  # Flash-VStream-Qwen/eval_activitynet_qa.py L42
RVS_JUDGE_TEMPERATURE = 0.002  # Flash-VStream-Qwen/eval_activitynet_qa.py L68

# Verbatim from Flash-VStream-Qwen/eval_activitynet_qa.py L45-54
RVS_JUDGE_SYSTEM_PROMPT = (
    "You are an intelligent chatbot designed for evaluating the correctness of generative outputs for question-answer pairs. "
    "Your task is to compare the predicted answer with the correct answer and determine if they match meaningfully. Here's how you can accomplish the task:"
    "------"
    "##INSTRUCTIONS: "
    "- Focus on the meaningful match between the predicted answer and the correct answer.\n"
    "- Consider synonyms or paraphrases as valid matches.\n"
    "- Evaluate the correctness of the prediction compared to the answer."
)


def is_rvs_retrospective(answer_type: str | None) -> bool:
    """Return True iff ``answer_type`` belongs to ProtoKV Appendix C.1's 3 retrospective RVS types."""
    if not answer_type:
        return False
    norm = re.sub(r"\s+", " ", str(answer_type).strip()).lower()
    if norm in _RVS_RETROSPECTIVE_LOWER:
        return True
    # Also accept ProtoKV paper prose forms ("whether something happened", "order judging", "what-event-order")
    compact = norm.replace("-", " ").replace("(y/n)", "").strip()
    return compact in {"whether something happened", "order judging", "what event order"}


def format_rvs_prompt(question: str, *, style: str = "flash_vstream_qwen") -> str:
    """Format an RVS-Ego / RVS-Movie prompt using verified upstream conventions.

    Styles:
    - ``"flash_vstream_qwen"`` (default): exact match to
      ``Flash-VStream-Qwen/inference_mcq_vqa.py`` L230-231 for ALL RVS types.
    - ``"flash_vstream_llava"``: exact match to
      ``Flash-VStream-LLaVA/.../model_msvd_qa_featuresloader.py`` L69 (raw question).
    - ``"legacy_binary"`` / ``"legacy_open_ended"``: matches our prior
      ``delayed_query_manifests.py`` L46-55 for controlled A/B alignment tests.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("RVS question must be a nonempty string.")
    if style == "flash_vstream_qwen":
        return RVS_FLASH_VSTREAM_QWEN_PREFIX + question
    if style == "flash_vstream_llava":
        return question
    if style == "legacy_binary":
        return (
            "Answer the following question based on the video.\n"
            f"Question: {question}\n"
            "Respond only with Yes or No. Do not include any additional text or explanation."
        )
    if style == "legacy_open_ended":
        return (
            "Answer the following open-ended question concisely based on the video.\n"
            f"Question: {question}"
        )
    raise ValueError(f"Unsupported RVS prompt style: {style!r}")


def build_rvs_judge_messages(
    question: str,
    correct_answer: str,
    predicted_answer: str,
) -> list[dict[str, str]]:
    """Build exact verbatim Flash-VStream ``gpt-3.5-turbo-0125`` 0-5 judge messages.

    Matches ``Flash-VStream-Qwen/eval_activitynet_qa.py`` L43-67 character-for-character.
    """
    user_content = (
        "Please evaluate the following video-based question-answer pair:\n\n"
        f"Question: {question}\n"
        f"Correct Answer: {correct_answer}\n"
        f"Predicted Answer: {predicted_answer}\n\n"
        "Provide your evaluation only as a yes/no and score where the score is an integer value between 0 and 5, with 5 indicating the highest meaningful match. "
        "Please generate the response in the form of a Python dictionary string with keys 'pred' and 'score', where value of 'pred' is  a string of 'yes' or 'no' and value of 'score' is in INTEGER, not STRING."
        "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only provide the Python dictionary string. "
        "For example, your response should look like this: {'pred': 'yes', 'score': 4.8}."
    )
    return [
        {"role": "system", "content": RVS_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def parse_rvs_judge_output(raw_response: str) -> dict[str, Any]:
    """Parse Flash-VStream 0-5 judge dict ``{'pred': 'yes'|'no', 'score': 0..5}``.

    Mirrors ``eval_activitynet_qa.py`` L72 & L215-241 (``ast.literal_eval``,
    ``int(score)``, ``'yes' in pred.lower()``) with resilient dict-substring extraction.
    """
    if not isinstance(raw_response, str) or not raw_response.strip():
        raise ValueError("Empty judge response.")
    text = raw_response.strip()
    parsed: Any = None
    try:
        parsed = ast.literal_eval(text)
    except (SyntaxError, ValueError):
        match = re.search(r"\{[^{}]*'pred'[^{}]*\}", text, re.DOTALL) or re.search(
            r'\{[^{}]*"pred"[^{}]*\}', text, re.DOTALL
        )
        if not match:
            raise ValueError(f"Could not extract judge dictionary from: {raw_response!r}")
        parsed = ast.literal_eval(match.group(0))

    if not isinstance(parsed, dict) or "pred" not in parsed or "score" not in parsed:
        raise ValueError(f"Judge response missing 'pred'/'score' keys: {parsed!r}")

    pred_str = str(parsed["pred"]).strip().lower()
    if "yes" in pred_str:
        norm_pred = "yes"
        correct = True
    elif "no" in pred_str:
        norm_pred = "no"
        correct = False
    else:
        raise ValueError(f"Unrecognized judge pred value: {parsed['pred']!r}")

    raw_score = float(parsed["score"])
    if not math.isfinite(raw_score) or not 0.0 <= raw_score <= 5.0:
        raise ValueError(f"Judge score out of [0, 5] range: {parsed['score']!r}")
    int_score = int(raw_score)  # Matches eval_activitynet_qa.py L240: score = int(score_match)
    return {
        "pred": norm_pred,
        "correct": correct,
        "score": int_score,
        "raw_score": raw_score,
    }


def parse_binary_yes_no(prediction: str) -> str | None:
    """Parse Yes/No answers cleanly for binary RVS and OVO SSR/CRR diagnostics."""
    text = prediction.strip()
    if not text:
        return None
    if re.search(r"\b(?:yes\s+or\s+no|no\s+or\s+yes)\b", text, re.IGNORECASE):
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


# ---------------------------------------------------------------------------
# SWA & Attention Sink Helper
# Source: InfiniPot-V/kvcache_utils.py L80-93, L228-233 & Xiao et al. (2024)

@dataclass(frozen=True)
class SWAConfig:
    """Sliding-Window Attention configuration under a fixed visual token budget.

    Verified against ``InfiniPot-V/kvcache_utils.py`` L80-93 & L228-231:
    upstream SWA preserves all system prefix tokens up to ``<|vision_start|>``
    (``preserve_system_prefix=True``) and retains the most recent
    ``total_visual_budget`` visual tokens (``sink_visual_tokens=0``).
    Setting ``sink_visual_tokens > 0`` enables Xiao et al. (2024) initial-visual
    attention-sink ablations while keeping total visual tokens strictly
    ``<= total_visual_budget``.
    """

    total_visual_budget: int
    sink_visual_tokens: int = 0
    preserve_system_prefix: bool = True

    def __post_init__(self) -> None:
        if self.total_visual_budget < 1:
            raise ValueError("total_visual_budget must be >= 1")
        if self.sink_visual_tokens < 0:
            raise ValueError("sink_visual_tokens must be >= 0")
        if self.sink_visual_tokens > self.total_visual_budget:
            raise ValueError("sink_visual_tokens cannot exceed total_visual_budget")

    @property
    def recent_visual_budget(self) -> int:
        return self.total_visual_budget - self.sink_visual_tokens


def select_swa_visual_indices(
    num_visual_tokens: int,
    total_visual_budget: int,
    *,
    sink_visual_tokens: int = 0,
) -> list[int]:
    """Return sorted visual token indices kept by SWA (optional initial sink + recent)."""
    cfg = SWAConfig(total_visual_budget=total_visual_budget, sink_visual_tokens=sink_visual_tokens)
    if num_visual_tokens < 0:
        raise ValueError("num_visual_tokens must be >= 0")
    if num_visual_tokens <= cfg.total_visual_budget:
        return list(range(num_visual_tokens))
    sink = list(range(cfg.sink_visual_tokens))
    recent_count = cfg.recent_visual_budget
    recent = (
        list(range(num_visual_tokens - recent_count, num_visual_tokens))
        if recent_count > 0
        else []
    )
    return sink + recent


def apply_swa_to_visual_kv(
    keys: Tensor,
    values: Tensor,
    positions: Tensor,
    total_visual_budget: int,
    *,
    sink_visual_tokens: int = 0,
) -> tuple[Tensor, Tensor, Tensor]:
    """Slice ``[L, H, T, D]`` visual KV and ``[T, 3]`` or ``[L, H, T, 3]`` positions to SWA budget."""
    if keys.ndim != 4 or values.shape != keys.shape:
        raise ValueError("keys and values must share shape [L, H, T, D].")
    num_tokens = int(keys.shape[2])
    indices = select_swa_visual_indices(
        num_tokens, total_visual_budget, sink_visual_tokens=sink_visual_tokens
    )
    idx_t = torch.tensor(indices, device=keys.device, dtype=torch.long)
    new_k = keys.index_select(2, idx_t)
    new_v = values.index_select(2, idx_t)
    if positions.ndim == 2 and positions.shape[0] == num_tokens:
        new_pos = positions.index_select(0, idx_t.to(positions.device))
    elif positions.ndim == 4 and positions.shape[2] == num_tokens:
        new_pos = positions.index_select(2, idx_t.to(positions.device))
    else:
        raise ValueError(
            f"positions must have shape [T, 3] or [L, H, T, 3] matching T={num_tokens}, got {tuple(positions.shape)}"
        )
    return new_k, new_v, new_pos
