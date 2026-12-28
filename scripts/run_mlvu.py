"""Evaluate offline MLVU with Qwen2-VL and Qwen2.5-VL (Tables 3 and 10)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import inspect
import json
import math
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
from transformers import (
    AutoConfig,
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLForConditionalGeneration,
)
from transformers.cache_utils import DynamicCache
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

REPO_ROOT = Path(__file__).resolve().parents[1]
REPO_SRC = REPO_ROOT / "src"
SCRIPTS_DIR = Path(__file__).resolve().parent
for _p in (str(REPO_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import attention_prototype.delayed_query_eval as dqe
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
from attention_prototype.delayed_query_audit import assert_uniform_sample_ids
from attention_prototype.delayed_query_eval import (
    _exact_mcnemar_p,
    prepare_episode_frames,
    run_video_delayed_eval,
    score_prediction,
)
from attention_prototype.experiment import ExperimentConfig, synchronize
from attention_prototype.ovo import extract_frames
from attention_prototype.protokv import ProtoKVConfig
from attention_prototype.protokv_diagnostics import evaluate_question_diagnosed
from attention_prototype.qwen_backend import StreamCursor
from attention_prototype.runtime import classify_generation_anomaly, environment
from attention_prototype.video_backend import (
    PreparedVideo,
    QwenVideoBackend,
    tensor_digest,
)

# ---------------------------------------------------------------------------
# Reference Constants (ProtoKV Paper arXiv:2606.26762v1 Table 3 & Table 10)

PAPER_TABLE3_REFERENCE: dict[str, dict[str, float]] = {
    "protokv_3k": {"mlvu_avg_pct": 67.0},
    "protokv_6k": {"mlvu_avg_pct": 68.9},
}

# Paper Table 10 per-task accuracy (%) on MLVU (Qwen2-VL-7B, |M|=6k unless noted)
PAPER_TABLE10_REFERENCE: dict[str, dict[str, Any]] = {
    "order": {"paper_label": "Order", "paper_pct": 54.8},
    "count": {"paper_label": "Count", "paper_pct": 36.9},
    "anomaly_reco": {"paper_label": "AR", "paper_pct": 68.5},
    "findNeedle": {"paper_label": "Needle", "paper_pct": 79.7},
    "plotQA": {"paper_label": "PlotQA", "paper_pct": 74.4},
    "ego": {"paper_label": "Ego", "paper_pct": 65.9},
    "topic_reasoning": {"paper_label": "TR", "paper_pct": 86.3},
}

DEFAULT_RAW_TOKEN_CAP = 49920
DEFAULT_MIN_PIXELS = 100352
DEFAULT_MAX_PIXELS = 100352
DEFAULT_FPS = 2.0
DEFAULT_MIN_FRAMES = 4
DEFAULT_MAX_FRAMES = 768
DEFAULT_MAX_NEW_TOKENS = 300
DEFAULT_ALT_MASS_BIAS_MODES: tuple[str, ...] = ("split_log_mass", "zero")

BACKBONE_SPECS: dict[str, dict[str, Any]] = {
    "qwen2_vl_7b": {
        "model_id": "Qwen/Qwen2-VL-7B-Instruct",
        "revision": "eed13092ef92e448dd6875b2a00151bd3f7db0ac",
        "display_name": "Qwen2-VL-7B (Table 3/10)",
        "short_tag": "qwen2-vl-7b",
    },
    "qwen25_vl_7b": {
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "display_name": "Qwen2.5-VL-7B (SVU Main)",
        "short_tag": "qwen25-vl-7b",
    },
}

# Exact 1:3 Near:Far split with S=8 pseudo-tokens per prototype
BUDGET_SPECS: dict[str, dict[str, int]] = {
    "3k": {
        "budget_tokens": 3000,
        "near_tokens": 750,
        "prototypes": 281,
        "pseudo_tokens": 8,
        "protokv_context_tokens": 750 + 281 * 8,  # 2,998
        "swa_near_tokens": 3000,
    },
    "6k": {
        "budget_tokens": 6000,
        "near_tokens": 1500,
        "prototypes": 562,
        "pseudo_tokens": 8,
        "protokv_context_tokens": 1500 + 562 * 8,  # 5,996
        "swa_near_tokens": 6000,
    },
}

SUPPORTED_MODES: tuple[str, ...] = (
    "full_kv",
    "swa_3k",
    "swa_6k",
    "protokv_3k",
    "protokv_6k",
)

MODE_LABELS: dict[str, str] = {
    "full_kv": "Full KV (Δ=0)",
    "swa_3k": "SWA (3k)",
    "swa_6k": "SWA (6k)",
    "protokv_3k": "Paper ProtoKV (3k, log_mass)",
    "protokv_6k": "Paper ProtoKV (6k, log_mass)",
    "protokv_3k__alt_split_log_mass": "Diag: ProtoKV 3k (q=split)",
    "protokv_3k__alt_zero": "Diag: ProtoKV 3k (q=zero)",
    "protokv_6k__alt_split_log_mass": "Diag: ProtoKV 6k (q=split)",
    "protokv_6k__alt_zero": "Diag: ProtoKV 6k (q=zero)",
}

# Exact InfiniPot-V MLVU prompt (aiha-lab/InfiniPot-V@81a4dbe2 dataset_utils.py L168-183)
# Used by ProtoKV Paper Table 3 & Table 10.
OFFICIAL_MLVU_PROMPT = (
    "Question: {question}\n"
    "Options:\n"
    "{options}\n"
    "Respond with only the letter (A, B, C or D) of the correct option."
)

# Legacy repository MLVU prompt (for controlled A/B comparison if requested)
LEGACY_MLVU_PROMPT = (
    "\nQuestion: {question}\n"
    "Options:\n"
    "{options}\n\n"
    "Respond only with the letter corresponding to your chosen option (e.g., A, B, C, D).\n"
    "Do not include any additional text or explanation in your response.\n"
)


def parse_infinipot_mlvu_answer(prediction: str, valid_letters: Sequence[str] = ("A", "B", "C", "D")) -> str | None:
    """Exact InfiniPot-V MLVU letter parser (strip 'Answer', first [\\(\\[ ]*([A-D])[\\)\\. \\]]*)."""
    cleaned = prediction.replace("Answer", "").strip()
    m = re.search(r"[\(\s\[]*([A-D])[\)\.\s\]]*", cleaned)
    if m:
        letter = m.group(1).upper()
        if letter in valid_letters:
            return letter
    return None


def score_mlvu_infinipot(
    prediction: str,
    answer: str,
    *,
    choices: Sequence[str] | None = None,
    choice_prediction: str | None = None,
) -> dict[str, Any]:
    """Score MLVU MCQ using exact InfiniPot-V parser alongside strict parser."""
    base = score_prediction(
        prediction, answer, "mlvu_multiple_choice",
        choices=choices, choice_prediction=choice_prediction,
    )
    valid = list(choices) if choices else ["A", "B", "C", "D"]
    ip_letter = parse_infinipot_mlvu_answer(prediction, valid)
    base["infinipot_parsed_answer"] = ip_letter
    base["official_correct"] = bool(ip_letter == answer)
    return base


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


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def format_mlvu_prompt(
    question: str,
    options: Sequence[str],
    *,
    prompt_style: str = "official",
) -> str:
    """Render an MLVU multiple-choice prompt in official or legacy format."""
    if prompt_style == "official":
        opt_block = "\n".join(f"({chr(65 + i)}) {opt}" for i, opt in enumerate(options))
        return OFFICIAL_MLVU_PROMPT.format(question=question, options=opt_block)
    if prompt_style == "legacy":
        opt_block = "; ".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options)) + ";"
        return LEGACY_MLVU_PROMPT.format(question=question, options=opt_block)
    raise ValueError(f"Unsupported prompt_style: {prompt_style!r}")


def make_unmodified_protokv_config(
    budget_key: str,
    *,
    maintenance_unit: str = "step",
    reseed_on_merge: bool = False,
    anchor_mode: str = "latest_absorbed",
    seed: int = 0,
) -> ProtoKVConfig:
    """Construct exact unmodified Paper ProtoKVConfig for 3k or 6k budget."""
    if budget_key not in BUDGET_SPECS:
        raise ValueError(f"Unknown budget_key {budget_key!r}; expected one of {sorted(BUDGET_SPECS)}")
    spec = BUDGET_SPECS[budget_key]
    cfg = ProtoKVConfig(
        near_tokens=spec["near_tokens"],
        prototypes=spec["prototypes"],
        pseudo_tokens=spec["pseudo_tokens"],
        subspaces=8,
        codewords=16,
        beam_size=32,
        key_rate=0.05,
        value_rate=0.05,
        spatial_rate=0.05,
        spatial_weight=0.1,
        idle_weight=0.01,
        idle_threshold=120,
        decay_rate=0.05,
        merge_key_threshold=0.20,
        merge_value_threshold=0.25,
        warmup_residuals=256,
        reservoir_size=512,
        seed=seed,
        maintenance_unit=maintenance_unit,
        reseed_on_merge=reseed_on_merge,
        mass_bias_mode="log_mass",
        anchor_mode=anchor_mode,
        ingest_mode="protokv",
        value_update_mode="ema",
        residual_mode="pq_beam",
        assignment_layer_group=1,
        center_dtype="float32",
    )
    assert cfg.context_tokens == spec["protokv_context_tokens"]
    return cfg


def make_experiment_config(
    backbone_key: str,
    *,
    near_tokens: int = 3000,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
    device: str = "auto",
    dtype: str = "auto",
    cache_dir: str | None = None,
    seed: int = 0,
) -> ExperimentConfig:
    if backbone_key not in BACKBONE_SPECS:
        raise ValueError(f"Unknown backbone {backbone_key!r}; expected one of {sorted(BACKBONE_SPECS)}")
    spec = BACKBONE_SPECS[backbone_key]
    return ExperimentConfig(
        model_id=spec["model_id"],
        revision=spec["revision"],
        device=device,
        dtype=dtype,
        near_tokens=near_tokens,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        cache_dir=cache_dir,
        seed=seed,
        repetition_penalty=1.0,
    )


# ---------------------------------------------------------------------------
# Dual-Backbone Qwen2-VL & Qwen2.5-VL Video Backend (no core file edits!)

class OfflineQwenVideoBackend(QwenVideoBackend):
    """QwenVideoBackend subclass supporting both Qwen2-VL-7B and Qwen2.5-VL-7B.

    Handles the two API differences in ``transformers 4.57.3``:
      1. Model class dispatch: ``Qwen2VLForConditionalGeneration`` for
         ``model_type == 'qwen2_vl'`` vs ``Qwen2_5_VLForConditionalGeneration``
         for ``model_type == 'qwen2_5_vl'``.
      2. ``get_rope_index`` signature: ``Qwen2VLModel.get_rope_index`` does not
         accept ``second_per_grid_ts``, whereas ``Qwen2_5_VLModel`` does.
    """

    def __init__(self, model: Any, processor: Any, *args: Any, **kwargs: Any) -> None:
        super().__init__(model, processor, *args, **kwargs)
        sig = inspect.signature(self.model.model.get_rope_index)
        self._supports_second_per_grid_ts = "second_per_grid_ts" in sig.parameters

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        device: str = "auto",
        dtype: str = "auto",
        min_pixels: int = DEFAULT_MIN_PIXELS,
        max_pixels: int = DEFAULT_MAX_PIXELS,
        cache_dir: str | Path | None = None,
        selected_layers: Sequence[int] | None = None,
        selected_heads: Sequence[int] | None = None,
        revision: str | None = None,
    ) -> "OfflineQwenVideoBackend":
        if device == "auto":
            device = (
                "cuda:0" if torch.cuda.is_available()
                else ("mps" if torch.backends.mps.is_available() else "cpu")
            )
        if dtype == "auto":
            dtype = (
                "bfloat16" if device.startswith("cuda") and torch.cuda.is_bf16_supported()
                else ("float16" if device.startswith(("cuda", "mps")) else "float32")
            )
        dtypes = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
        if dtype not in dtypes:
            raise ValueError(f"Unsupported dtype: {dtype}")
        if min_pixels <= 0 or max_pixels < min_pixels:
            raise ValueError("Expected 0 < min_pixels <= max_pixels.")

        kwargs: dict[str, Any] = {}
        if cache_dir is not None:
            kwargs["cache_dir"] = str(cache_dir)
        if revision is not None:
            kwargs["revision"] = revision

        auto_cfg = AutoConfig.from_pretrained(model_id, **kwargs)
        model_type = getattr(auto_cfg, "model_type", "")
        if model_type == "qwen2_vl":
            model_cls = Qwen2VLForConditionalGeneration
        elif model_type == "qwen2_5_vl":
            model_cls = Qwen2_5_VLForConditionalGeneration
        else:
            raise ValueError(
                f"Unsupported model_type {model_type!r} for {model_id!r}; "
                "expected 'qwen2_vl' or 'qwen2_5_vl'."
            )

        processor = AutoProcessor.from_pretrained(
            model_id, min_pixels=min_pixels, max_pixels=max_pixels, **kwargs,
        )
        model = model_cls.from_pretrained(
            model_id, torch_dtype=dtypes[dtype], attn_implementation="eager", **kwargs,
        ).to(device)
        return cls(model, processor, selected_layers, selected_heads)

    @torch.inference_mode()
    def prepare_video(
        self,
        paths: list[Path],
        timestamps: list[float],
        *,
        min_pixels: int,
        max_pixels: int,
        raw_token_cap: int = DEFAULT_RAW_TOKEN_CAP,
        sample_fps: float | None = None,
        max_frames: int = DEFAULT_MAX_FRAMES,
    ) -> PreparedVideo:
        if not paths or len(paths) != len(timestamps):
            raise ValueError("Expected one timestamp per input frame")
        if any(not math.isfinite(t) for t in timestamps) or any(
            b <= a for a, b in zip(timestamps, timestamps[1:])
        ):
            raise ValueError("Frame timestamps must be finite and strictly increasing")
        if raw_token_cap < 1:
            raise ValueError("Raw token cap must be positive")

        patch = self.model.config.vision_config.patch_size
        merge = self.model.config.vision_config.spatial_merge_size
        temporal = self.model.config.vision_config.temporal_patch_size
        with Image.open(paths[0]) as image:
            h, w = smart_resize(
                image.height, image.width,
                factor=patch * merge,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
            )
        per_unit = h * w // (patch * merge) ** 2
        max_units = raw_token_cap // per_unit
        if max_units < 1:
            raise ValueError("A single temporal patch exceeds the raw token cap")
        limit = min(max_units * temporal, max(temporal, (max_frames // temporal) * temporal))
        chosen = list(range(len(paths)))
        if len(chosen) > limit:
            chosen = np.linspace(0, len(paths) - 1, limit).round().astype(int).tolist()
        sampled_times = [timestamps[i] for i in chosen]

        frames = []
        for i in chosen:
            with Image.open(paths[i]) as source:
                rgb = torch.from_numpy(np.asarray(source.convert("RGB")).copy()).permute(2, 0, 1)
                frames.append(
                    resize(rgb, [h, w], interpolation=InterpolationMode.BICUBIC, antialias=True).float()
                )
        padded = (-len(frames)) % temporal
        frames.extend([frames[-1]] * padded)

        fps = (
            (len(chosen) - 1) / (sampled_times[-1] - sampled_times[0])
            if len(chosen) > 1
            else 2.0
        )
        if sample_fps is not None:
            if not math.isfinite(sample_fps) or sample_fps <= 0:
                raise ValueError("Sample fps must be positive and finite")
            fps = sample_fps * len(chosen) / len(paths)

        messages = [{"role": "user", "content": [{"type": "video", "video": "unused.mp4"}]}]
        template = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False,
        )
        prefix = template.split("<|video_pad|>")[0]
        if "<|vision_start|>" not in prefix:
            raise ValueError("Unexpected video chat template")

        inputs = self.processor(
            text=[prefix + "<|video_pad|>"],
            videos=[torch.stack(frames)],
            return_tensors="pt",
            do_sample_frames=False,
            do_resize=False,
            fps=fps,
        )
        ids, grid = inputs["input_ids"], inputs["video_grid_thw"]
        visual = ids[0] == self.model.config.video_token_id
        start = int(torch.where(visual)[0][0])
        if not visual[start:].all() or int(visual.sum()) > raw_token_cap:
            raise ValueError("Unexpected video token layout or raw token cap exceeded")

        rope_kwargs: dict[str, Any] = {
            "video_grid_thw": grid,
            "attention_mask": torch.ones_like(ids),
        }
        if self._supports_second_per_grid_ts:
            rope_kwargs["second_per_grid_ts"] = inputs.get("second_per_grid_ts", [temporal / fps])
        positions, _ = self.model.model.get_rope_index(ids, **rope_kwargs)
        positions = positions[:, 0].T.contiguous()
        pixels = inputs["pixel_values_videos"]

        return PreparedVideo(
            ids[:, :start],
            positions[:start],
            ids[:, start:],
            positions[start:],
            pixels,
            grid,
            {
                "input_frames": len(paths),
                "used_frames": len(chosen),
                "padding_frames": padded,
                "selected_frame_indices": chosen,
                "sampled_timestamps_seconds": sampled_times,
                "effective_fps": fps,
                "resized_hw": [h, w],
                "video_grid_thw": grid.tolist(),
                "raw_visual_tokens": int(visual.sum()),
                "raw_visual_token_cap": raw_token_cap,
                "second_per_grid_ts": (
                    [float(x) for x in inputs.get("second_per_grid_ts", [temporal / fps])]
                    if self._supports_second_per_grid_ts
                    else None
                ),
                "model_type": getattr(self.model.config, "model_type", None),
                "input_ids_sha256": tensor_digest(ids),
                "position_ids_sha256": tensor_digest(positions),
                "pixel_values_sha256": tensor_digest(pixels),
                "preprocessing": (
                    "InfiniPot-V native Qwen video patches (49,920 raw visual token cap); "
                    "offline Δ=0, question excluded."
                ),
            },
        )


# ---------------------------------------------------------------------------
# Fast Chunked Full KV Evaluation (mathematically exact Δ=0, ~10x faster)

@torch.inference_mode()
def run_offline_full_kv_chunked(
    backend: OfflineQwenVideoBackend,
    episode: Mapping[str, Any],
    prepared: PreparedVideo,
    extraction_meta: Mapping[str, Any],
    *,
    model_cfg: ExperimentConfig,
    fps: float,
    chunk_units: int = 8,
    max_new_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Run exact Δ=0 Full KV via incremental DynamicCache chunking (no redundant RoPE re-rotation)."""
    if chunk_units < 1:
        raise ValueError("chunk_units must be >= 1")
    if backend.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(backend.device)

    t_start = time.perf_counter()
    # 1. Prefix prefill directly into DynamicCache
    prefix_ids = prepared.prefix_ids.to(backend.device)
    prefix_pos = prepared.prefix_positions.to(backend.device)
    out = backend._forward(prefix_ids, prefix_pos, cache=None)
    cache = out.past_key_values
    next_pos = int(prefix_pos.max()) + 1

    # 2. Stream visual units in chunks directly onto DynamicCache
    tokens_per_unit = prepared.tokens_per_unit
    patches_per_unit = int(prepared.grid[0, 1] * prepared.grid[0, 2])
    total_units = prepared.units
    for start_u in range(0, total_units, chunk_units):
        end_u = min(start_u + chunk_units, total_units)
        n_u = end_u - start_u
        ids = prepared.visual_ids[:, start_u * tokens_per_unit : end_u * tokens_per_unit].to(backend.device)
        pos = prepared.visual_positions[start_u * tokens_per_unit : end_u * tokens_per_unit].to(backend.device)
        grid = prepared.grid.clone().to(backend.device)
        grid[0, 0] = n_u
        pixels = prepared.pixels[start_u * patches_per_unit : end_u * patches_per_unit].to(
            backend.device, backend.dtype,
        )
        out = backend._forward(
            ids, pos, cache=cache, pixel_values_videos=pixels, video_grid_thw=grid,
        )
        cache = out.past_key_values
        next_pos = max(next_pos, int(pos.max()) + 1)

    synchronize(backend.device)
    encode_sec = time.perf_counter() - t_start

    # Dummy cursor & memory for evaluate_question_diagnosed (prebuilt_cache already holds prefix + full visual KV)
    empty_kv = torch.empty((backend.num_layers, backend.num_kv_heads, 0, backend.head_dim),
                           device=backend.device, dtype=backend.dtype)
    dummy_cursor = StreamCursor(
        prefix_keys=empty_kv,
        prefix_values=empty_kv,
        prefix_positions=torch.empty((0, 3), device=backend.device, dtype=torch.long),
        next_position=next_pos,
    )
    from attention_prototype.experiment import make_memory

    dummy_memory = make_memory(backend, dummy_cursor, model_cfg, mode="full", full_capacity=max(1, int(prepared.visual_ids.shape[1])))
    raw_visual_tokens = int(prepared.visual_ids.shape[1])
    prefix_tokens = int(prefix_ids.shape[1])
    kv_bytes = sum(
        int(cache[i][0].numel() * cache[i][0].element_size() + cache[i][1].numel() * cache[i][1].element_size())
        for i in range(backend.num_layers)
    )
    cuda_peak = int(torch.cuda.max_memory_allocated(backend.device)) if backend.device.type == "cuda" else None

    records: list[dict[str, Any]] = []
    for q in episode["questions"]:
        choices = q.get("choices")
        q_max_new = int(max_new_tokens_override if max_new_tokens_override is not None else q.get("max_new_tokens", 16))
        eval_res = evaluate_question_diagnosed(
            backend,
            dummy_memory,
            dummy_cursor,
            q["prompt"],
            answer=q["answer"],
            choices=choices,
            max_new_tokens=q_max_new,
            repetition_penalty=model_cfg.repetition_penalty,
            mass_bias_mode_override=None,
            capture_attention=False,
            prebuilt_cache=cache,
        )
        scored = score_mlvu_infinipot(
            eval_res["prediction"],
            q["answer"],
            choices=choices,
            choice_prediction=eval_res["choice_prediction"],
        )
        records.append({
            "dataset": episode["dataset"],
            "video_id": episode["video_id"],
            "sample_id": str(q["sample_id"]),
            "task": q["task"],
            "question_type_group": q["question_type_group"],
            "mode": "full_kv",
            "budget_tokens": raw_visual_tokens,
            "effective_budget_tokens": raw_visual_tokens,
            "delay_seconds": 0.0,
            "delay_minutes": 0.0,
            "t0_seconds": float(q["t0_seconds"]),
            "query_time_seconds": float(q["t0_seconds"]),
            "checkpoint_unit": int(total_units - 1),
            "checkpoint_end_seconds": float(episode["video_duration_seconds"]),
            "raw_visual_tokens_at_checkpoint": raw_visual_tokens,
            "query_visual_context_tokens": raw_visual_tokens,
            "fixed_prefix_tokens": prefix_tokens,
            "persistent_memory_bytes": kv_bytes,
            "cuda_peak_allocated_bytes": cuda_peak,
            "near_pre_t0_token_frac": 1.0,
            "question": q["question"],
            "prompt": q["prompt"],
            "answer": q["answer"],
            "choices": choices,
            "is_synthetic_tail": False,
            "ingestion_seconds_to_checkpoint": encode_sec,
            "memory_update_seconds_to_checkpoint": 0.0,
            "memory_diagnostics": {"near_tokens": raw_visual_tokens, "ingested_tokens": raw_visual_tokens},
            "drift_from_t0": None,
            **eval_res,
            **scored,
            "alt_mass_bias_results": {},
        })

    del cache
    return {
        "dataset": episode["dataset"],
        "video_id": episode["video_id"],
        "mode": "full_kv",
        "fps": fps,
        "budget_tokens": raw_visual_tokens,
        "effective_budget_tokens": raw_visual_tokens,
        "streamed_units": total_units,
        "tokens_per_unit": tokens_per_unit,
        "total_encode_seconds": encode_sec,
        "total_memory_update_seconds": 0.0,
        "total_ingestion_seconds": encode_sec,
        "extraction": dict(extraction_meta),
        "prepared_metadata": {
            k: v for k, v in prepared.metadata.items()
            if k not in ("selected_frame_indices", "sampled_timestamps_seconds")
        },
        "model_config": asdict(model_cfg),
        "memory_config": None,
        "records": records,
    }


@torch.inference_mode()
def run_offline_swa_fast(
    backend: OfflineQwenVideoBackend,
    episode: Mapping[str, Any],
    prepared: PreparedVideo,
    extraction_meta: Mapping[str, Any],
    *,
    model_cfg: ExperimentConfig,
    near_tokens: int,
    mode_name: str,
    fps: float,
    max_new_tokens_override: int | None = None,
) -> dict[str, Any]:
    """Run exact unit-by-unit SWA (prefix + latest near_tokens visual KV) without redundant RoPE re-rotation."""
    if near_tokens < 1:
        raise ValueError("near_tokens must be >= 1")
    if backend.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(backend.device)

    t_start = time.perf_counter()
    prefix_ids = prepared.prefix_ids.to(backend.device)
    prefix_pos = prepared.prefix_positions.to(backend.device)
    prefix_len = int(prefix_ids.shape[1])
    out = backend._forward(prefix_ids, prefix_pos, cache=None)
    cache = out.past_key_values
    next_pos = int(prefix_pos.max()) + 1

    tokens_per_unit = prepared.tokens_per_unit
    patches_per_unit = int(prepared.grid[0, 1] * prepared.grid[0, 2])
    total_units = prepared.units
    for u in range(total_units):
        ids = prepared.visual_ids[:, u * tokens_per_unit : (u + 1) * tokens_per_unit].to(backend.device)
        pos = prepared.visual_positions[u * tokens_per_unit : (u + 1) * tokens_per_unit].to(backend.device)
        grid = prepared.grid.clone().to(backend.device)
        grid[0, 0] = 1
        pixels = prepared.pixels[u * patches_per_unit : (u + 1) * patches_per_unit].to(
            backend.device, backend.dtype,
        )
        out = backend._forward(
            ids, pos, cache=cache, pixel_values_videos=pixels, video_grid_thw=grid,
        )
        cache = out.past_key_values
        next_pos = max(next_pos, int(pos.max()) + 1)

        # Truncate visual KV to the latest `near_tokens` while preserving exact prefix KV & original RoPE
        cur_vis = cache.get_seq_length() - prefix_len
        if cur_vis > near_tokens:
            trimmed = DynamicCache()
            for layer in range(backend.num_layers):
                k_l, v_l = cache[layer][0], cache[layer][1]
                k_keep = torch.cat((k_l[:, :, :prefix_len, :], k_l[:, :, -near_tokens:, :]), dim=2)
                v_keep = torch.cat((v_l[:, :, :prefix_len, :], v_l[:, :, -near_tokens:, :]), dim=2)
                trimmed.update(k_keep, v_keep, layer)
            cache = trimmed

    synchronize(backend.device)
    encode_sec = time.perf_counter() - t_start

    empty_kv = torch.empty((backend.num_layers, backend.num_kv_heads, 0, backend.head_dim),
                           device=backend.device, dtype=backend.dtype)
    dummy_cursor = StreamCursor(
        prefix_keys=empty_kv,
        prefix_values=empty_kv,
        prefix_positions=torch.empty((0, 3), device=backend.device, dtype=torch.long),
        next_position=next_pos,
    )
    from attention_prototype.experiment import make_memory

    dummy_memory = make_memory(backend, dummy_cursor, model_cfg, mode="near")
    raw_visual_tokens = int(prepared.visual_ids.shape[1])
    retained_vis = int(cache.get_seq_length() - prefix_len)
    if retained_vis > near_tokens:
        raise RuntimeError(f"SWA budget violated: {retained_vis} > {near_tokens}")
    kv_bytes = sum(
        int(cache[i][0].numel() * cache[i][0].element_size() + cache[i][1].numel() * cache[i][1].element_size())
        for i in range(backend.num_layers)
    )
    cuda_peak = int(torch.cuda.max_memory_allocated(backend.device)) if backend.device.type == "cuda" else None

    records: list[dict[str, Any]] = []
    for q in episode["questions"]:
        choices = q.get("choices")
        q_max_new = int(max_new_tokens_override if max_new_tokens_override is not None else q.get("max_new_tokens", DEFAULT_MAX_NEW_TOKENS))
        eval_res = evaluate_question_diagnosed(
            backend,
            dummy_memory,
            dummy_cursor,
            q["prompt"],
            answer=q["answer"],
            choices=choices,
            max_new_tokens=q_max_new,
            repetition_penalty=model_cfg.repetition_penalty,
            mass_bias_mode_override=None,
            capture_attention=False,
            prebuilt_cache=cache,
        )
        scored = score_mlvu_infinipot(
            eval_res["prediction"],
            q["answer"],
            choices=choices,
            choice_prediction=eval_res["choice_prediction"],
        )
        records.append({
            "dataset": episode["dataset"],
            "video_id": episode["video_id"],
            "sample_id": str(q["sample_id"]),
            "task": q["task"],
            "question_type_group": q["question_type_group"],
            "mode": mode_name,
            "budget_tokens": near_tokens,
            "effective_budget_tokens": near_tokens,
            "delay_seconds": 0.0,
            "delay_minutes": 0.0,
            "t0_seconds": float(q["t0_seconds"]),
            "query_time_seconds": float(q["t0_seconds"]),
            "checkpoint_unit": int(total_units - 1),
            "checkpoint_end_seconds": float(episode["video_duration_seconds"]),
            "raw_visual_tokens_at_checkpoint": raw_visual_tokens,
            "query_visual_context_tokens": retained_vis,
            "fixed_prefix_tokens": prefix_len,
            "persistent_memory_bytes": kv_bytes,
            "cuda_peak_allocated_bytes": cuda_peak,
            "near_pre_t0_token_frac": 1.0,
            "question": q["question"],
            "prompt": q["prompt"],
            "answer": q["answer"],
            "choices": choices,
            "is_synthetic_tail": False,
            "ingestion_seconds_to_checkpoint": encode_sec,
            "memory_update_seconds_to_checkpoint": 0.0,
            "memory_diagnostics": {"near_tokens": retained_vis, "ingested_tokens": raw_visual_tokens},
            "drift_from_t0": None,
            **eval_res,
            **scored,
            "alt_mass_bias_results": {},
        })

    del cache
    return {
        "dataset": episode["dataset"],
        "video_id": episode["video_id"],
        "mode": mode_name,
        "fps": fps,
        "budget_tokens": near_tokens,
        "effective_budget_tokens": near_tokens,
        "streamed_units": total_units,
        "tokens_per_unit": tokens_per_unit,
        "total_encode_seconds": encode_sec,
        "total_memory_update_seconds": 0.0,
        "total_ingestion_seconds": encode_sec,
        "extraction": dict(extraction_meta),
        "prepared_metadata": {
            k: v for k, v in prepared.metadata.items()
            if k not in ("selected_frame_indices", "sampled_timestamps_seconds")
        },
        "model_config": asdict(model_cfg),
        "memory_config": None,
        "records": records,
    }


# ---------------------------------------------------------------------------
# Pure Offline MLVU (Δ=0, NO synthetic tail!) Manifest Builder & Resolver

def _candidate_video_paths(raw_path: str, data_root: Path, staging_root: Path | None = None) -> list[Path]:
    p = Path(raw_path)
    cands: list[Path] = []
    roots = [data_root, Path.cwd()]
    if staging_root is not None:
        roots.append(staging_root)
    if p.is_absolute():
        cands.append(p)
    else:
        s = raw_path.replace("\\", "/")
        rewrites = [
            ("data/mlvu/MLVU/video/", "data/mlvu/video/"),
            ("data/mlvu/video/", "data/mlvu/MLVU/video/"),
        ]
        for root in roots:
            cands.append(root / s)
            for old, new in rewrites:
                if s.startswith(old):
                    cands.append(root / (new + s[len(old):]))
            if s.startswith("data/"):
                tail = s[len("data/"):]
                cands.append(root / tail)
                for old, new in rewrites:
                    if s.startswith(old):
                        cands.append(root / (new[len("data/"):] + s[len(old):]))
    seen: set[str] = set()
    unique: list[Path] = []
    for c in cands:
        key = str(c)
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return unique


def resolve_video_path(raw_path: str, data_root: Path, staging_root: Path | None = None) -> Path | None:
    for cand in _candidate_video_paths(raw_path, data_root, staging_root=staging_root):
        if cand.exists():
            return cand
    return None


def build_offline_mlvu_manifest(
    source_manifest: Mapping[str, Any],
    *,
    data_root: Path,
    staging_root: Path | None = None,
    prompt_style: str = "official",
    tasks: Sequence[str] | None = None,
    max_per_task: int | None = None,
    require_all_files: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Convert an MLVU manifest into a pure offline Δ=0 (no synthetic tail) manifest."""
    allowed_tasks = set(tasks) if tasks else None
    per_task_seen: Counter[str] = Counter()
    resolved_episodes: list[dict[str, Any]] = []
    missing_files: list[str] = []
    task_counts: Counter[str] = Counter()

    for ep in source_manifest["episodes"]:
        qs = ep["questions"]
        if allowed_tasks is not None:
            qs = [q for q in qs if q["task"] in allowed_tasks]
        if not qs:
            continue
        primary_task = qs[0]["task"]
        if max_per_task is not None and per_task_seen[primary_task] >= max_per_task:
            continue

        src = ep["source"]
        raw_path = src["primary_path"] if src["type"] == "concat_video_tail" else src["path"]
        resolved = resolve_video_path(raw_path, data_root, staging_root=staging_root)
        if resolved is None:
            missing_files.append(f"{ep['video_id']} ({raw_path})")
            if require_all_files:
                continue

        new_qs = []
        for q in qs:
            options = q.get("options") or []
            prompt = format_mlvu_prompt(q["question"], options, prompt_style=prompt_style) if options else q["prompt"]
            new_q = dict(q)
            new_q["delays_seconds"] = [0.0]
            new_q["prompt"] = prompt
            new_q["scoring"] = "mlvu_multiple_choice"
            new_q["max_new_tokens"] = DEFAULT_MAX_NEW_TOKENS
            new_qs.append(new_q)
            task_counts[new_q["task"]] += 1

        new_ep = {
            "dataset": "mlvu",
            "video_id": ep["video_id"],
            "video_duration_seconds": float(ep["video_duration_seconds"]),
            "source": {
                "type": "video_file",
                "path": str(resolved) if resolved is not None else str(raw_path),
            },
            "questions": new_qs,
        }
        resolved_episodes.append(new_ep)
        per_task_seen[primary_task] += 1

    if require_all_files and missing_files:
        raise FileNotFoundError(
            f"Missing {len(missing_files)} MLVU video file(s); first 5: {missing_files[:5]}"
        )

    offline_manifest = {
        "dataset": "mlvu",
        "protocol": f"offline_mlvu_delta0_{prompt_style}",
        "delays_seconds": [0.0],
        "is_synthetic_tail": False,
        "prompt_style": prompt_style,
        "total_videos": len(resolved_episodes),
        "total_questions": sum(len(ep["questions"]) for ep in resolved_episodes),
        "task_counts": dict(sorted(task_counts.items())),
        "episodes": resolved_episodes,
    }
    preflight = {
        "total_videos": offline_manifest["total_videos"],
        "total_questions": offline_manifest["total_questions"],
        "task_counts": offline_manifest["task_counts"],
        "missing_count": len(missing_files),
        "missing_files": missing_files,
        "is_synthetic_tail": False,
        "prompt_style": prompt_style,
    }
    return offline_manifest, preflight


# ---------------------------------------------------------------------------
# Ephemeral Frame Cache & Checkpointed GPU Runner

class _EphemeralFrameStore:
    """Decode each episode's frames ONCE and reuse across all modes, then delete."""

    def __init__(self, tmp_root: Path, *, fps: float) -> None:
        self.tmp_root = tmp_root
        self.fps = fps
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[list[Path], list[float], dict[str, Any], Path]] = {}

    def extract(self, episode: Mapping[str, Any]) -> tuple[list[Path], list[float], dict[str, Any]]:
        vid = str(episode["video_id"])
        with self._lock:
            if vid in self._cache:
                paths, ts, meta, _ = self._cache[vid]
                return paths, ts, meta
        ep_dir = self.tmp_root / f"ep_{_safe_name(vid)}_{threading.get_ident()}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        max_sec = max(float(q["t0_seconds"]) for q in episode["questions"])
        # Match InfiniPot-V (qwen_vl_utils): sample at target fps capped to max_frames (even, >=4)
        eff_fps = self.fps
        if max_sec > 0 and max_sec * self.fps > DEFAULT_MAX_FRAMES:
            eff_fps = DEFAULT_MAX_FRAMES / max_sec
        src = episode["source"]
        if src["type"] == "video_file":
            # Offline MLVU JSON durations can round up by <0.5s vs ffprobe; clamp cleanly to actual video end.
            paths, ts, fmeta = extract_frames(
                Path(src["path"]), ep_dir / "frames", max_sec,
                fps=eff_fps, max_frames=None, allow_query_after_end=True, sampling="timestamp_targets",
            )
            meta = {
                "source_type": "video_file",
                "source_path": str(src["path"]),
                "selected_frames": len(paths),
                "fps": eff_fps,
                "is_synthetic_tail": False,
                **fmeta,
            }
        else:
            paths, ts, meta = prepare_episode_frames(
                dict(episode), ep_dir, max_stream_seconds=max_sec, fps=eff_fps,
            )
        with self._lock:
            self._cache[vid] = (paths, ts, meta, ep_dir)
        return paths, ts, meta

    def release(self, video_id: str) -> None:
        with self._lock:
            entry = self._cache.pop(video_id, None)
        if entry is not None:
            shutil.rmtree(entry[3], ignore_errors=True)


def _checkpoint_path(out_dir: Path, backbone_key: str, mode: str, video_id: str) -> Path:
    return out_dir / backbone_key / mode / "videos" / f"{_safe_name(video_id)}.json"


def _expand_alt_mass_bias_records(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Expand read-only alt_mass_bias_results into clearly labeled diagnostic rows."""
    raw_dup_info = inspect_record_duplicates(records)
    if raw_dup_info["conflicting_duplicate_count"] > 0:
        raise ValueError(
            f"Conflicting duplicate raw record(s) detected before expansion: "
            f"{list(raw_dup_info['conflicts'].items())[:5]}"
        )
    expanded: list[dict[str, Any]] = []
    for rec in records:
        expanded.append(dict(rec))
        alt_map = rec.get("alt_mass_bias_results") or {}
        for alt_mode, alt_val in alt_map.items():
            diag = dict(rec)
            diag["mode"] = f"{rec['mode']}__alt_{alt_mode}"
            diag["is_diagnostic_override"] = True
            diag["diagnostic_query_mass_bias_mode"] = alt_mode
            for k in (
                "prediction", "nll", "choice_prediction", "choice_probs",
                "parsed_answer", "lead_parsed_answer", "strict_correct",
                "official_correct", "nll_choice_correct",
            ):
                if k in alt_val:
                    diag[k] = alt_val[k]
            diag["alt_mass_bias_results"] = {}
            expanded.append(diag)
    return expanded


def run_backbone_evaluation(
    *,
    backbone_key: str,
    manifest: Mapping[str, Any],
    output_dir: Path,
    modes: Sequence[str],
    fps: float,
    min_pixels: int,
    max_pixels: int,
    raw_token_cap: int,
    alt_mass_bias_modes: Sequence[str] = DEFAULT_ALT_MASS_BIAS_MODES,
    maintenance_unit: str = "step",
    reseed_on_merge: bool = False,
    anchor_mode: str = "latest_absorbed",
    full_kv_chunk_units: int = 8,
    device: str = "auto",
    dtype: str = "auto",
    cache_dir: str | None = None,
    backend: OfflineQwenVideoBackend | None = None,
    capture_attention: bool = False,
) -> dict[str, Any]:
    """Run all requested modes for one backbone with per-video resumable checkpoints."""
    for m in modes:
        if m not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode {m!r}; expected one of {SUPPORTED_MODES}")

    episodes = list(manifest["episodes"])
    backbone_dir = output_dir / backbone_key
    backbone_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(backbone_dir / "manifest_offline.json", manifest)

    # Compute canonical identity_sha256 per mode for strict resume validation.
    tok_meta = compute_effective_max_new_tokens(episodes, base_default=DEFAULT_MAX_NEW_TOKENS, override=None)
    identity_by_mode: dict[str, str] = {}
    for m in modes:
        if m == "full_kv":
            m_cfg_id = make_experiment_config(
                backbone_key, near_tokens=raw_token_cap,
                min_pixels=min_pixels, max_pixels=max_pixels,
                device=device, dtype=dtype, cache_dir=cache_dir,
            )
            mem_cfg_id: Any = None
            b_tokens = raw_token_cap
            alts_id: Sequence[str] = ()
        else:
            b_key = "3k" if m.endswith("_3k") else "6k"
            b_spec = BUDGET_SPECS[b_key]
            is_proto = m.startswith("protokv_")
            mem_cfg_id = make_unmodified_protokv_config(
                b_key,
                maintenance_unit=maintenance_unit,
                reseed_on_merge=reseed_on_merge,
                anchor_mode=anchor_mode,
            ) if is_proto else None
            b_tokens = b_spec["protokv_context_tokens"] if is_proto else b_spec["swa_near_tokens"]
            m_cfg_id = make_experiment_config(
                backbone_key,
                near_tokens=b_spec["swa_near_tokens"] if not is_proto else b_tokens,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                device=device,
                dtype=dtype,
                cache_dir=cache_dir,
            )
            alts_id = alt_mass_bias_modes if is_proto else ()
        _, mode_sha = compute_run_identity(
            runner="run_mlvu",
            stage=backbone_key,
            mode=m,
            manifest_path_or_dict=manifest,
            episodes=episodes,
            delays=[0.0],
            model_config=m_cfg_id,
            memory_config=mem_cfg_id,
            seed=m_cfg_id.seed,
            fps=fps,
            preprocessing_mode="infinipot_49920_offline",
            raw_token_cap=raw_token_cap,
            resolution={"min_pixels": min_pixels, "max_pixels": max_pixels},
            budget_tokens=b_tokens,
            prompt_style=str(manifest.get("prompt_style", "official")),
            base_max_new_tokens=tok_meta["base_default_max_new_tokens"],
            effective_max_new_tokens=tok_meta["effective_max_new_tokens_values"],
            alt_mass_bias_modes=alts_id,
            extra_code_paths=[Path(__file__)],
            extra={"backbone_key": backbone_key, "full_kv_chunk_units": full_kv_chunk_units},
        )
        identity_by_mode[m] = mode_sha

    append_launch_provenance(
        backbone_dir / "run_provenance.json",
        {
            "backbone_key": backbone_key,
            "model_id": BACKBONE_SPECS[backbone_key]["model_id"],
            "modes": list(modes),
            "fps": float(fps),
            "min_pixels": int(min_pixels),
            "max_pixels": int(max_pixels),
            "raw_token_cap": int(raw_token_cap),
            "alt_mass_bias_modes": list(alt_mass_bias_modes),
            "active_video_ids": [str(ep["video_id"]) for ep in episodes],
            "identity_sha256_by_mode": identity_by_mode,
            **tok_meta,
            "environment": environment(),
        },
    )

    # Validate existing checkpoints strictly; never reuse stale, corrupt, or legacy unhashed files.
    pending_episodes = []
    for ep in episodes:
        vid = str(ep["video_id"])
        needs_work = False
        for m in modes:
            ckpt = _checkpoint_path(output_dir, backbone_key, m, vid)
            existing = validate_checkpoint_for_resume(
                ckpt,
                identity_by_mode[m],
                expected_video_id=vid,
                expected_mode=m,
            )
            if existing is None:
                needs_work = True
        if needs_work:
            pending_episodes.append(ep)

    if pending_episodes:
        own_backend = backend is None
        if backend is None:
            model_cfg_init = make_experiment_config(
                backbone_key,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                device=device,
                dtype=dtype,
                cache_dir=cache_dir,
            )
            backend = OfflineQwenVideoBackend.from_pretrained(
                model_cfg_init.model_id,
                device=model_cfg_init.device,
                dtype=model_cfg_init.dtype,
                min_pixels=min_pixels,
                max_pixels=max_pixels,
                cache_dir=cache_dir,
                revision=model_cfg_init.revision,
            )

        tmp_root = Path(tempfile.mkdtemp(prefix=f"mlvu_{backbone_key}_"))
        frame_store = _EphemeralFrameStore(tmp_root, fps=fps)
        t_run_start = time.perf_counter()

        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures: dict[int, Future] = {}
                for idx in range(min(2, len(pending_episodes))):
                    futures[idx] = pool.submit(frame_store.extract, pending_episodes[idx])

                for idx, ep in enumerate(pending_episodes):
                    if idx + 2 < len(pending_episodes):
                        futures[idx + 2] = pool.submit(frame_store.extract, pending_episodes[idx + 2])
                    paths, ts, ext_meta = futures.pop(idx).result()
                    vid = str(ep["video_id"])
                    t_ep = time.perf_counter()

                    # Prepare video ONCE per episode and share across all modes!
                    prepared = backend.prepare_video(
                        paths, ts,
                        min_pixels=min_pixels,
                        max_pixels=max_pixels,
                        raw_token_cap=raw_token_cap,
                        sample_fps=fps,
                    )

                    mode_times: list[str] = []
                    for mode in modes:
                        ckpt = _checkpoint_path(output_dir, backbone_key, mode, vid)
                        if validate_checkpoint_for_resume(
                            ckpt,
                            identity_by_mode[mode],
                            expected_video_id=vid,
                            expected_mode=mode,
                        ) is not None:
                            continue
                        t_m = time.perf_counter()

                        if mode == "full_kv":
                            m_cfg = make_experiment_config(
                                backbone_key, near_tokens=raw_token_cap,
                                min_pixels=min_pixels, max_pixels=max_pixels,
                                device=device, dtype=dtype, cache_dir=cache_dir,
                            )
                            res = run_offline_full_kv_chunked(
                                backend, ep, prepared, ext_meta,
                                model_cfg=m_cfg, fps=fps, chunk_units=full_kv_chunk_units,
                            )
                        else:
                            b_key = "3k" if mode.endswith("_3k") else "6k"
                            b_spec = BUDGET_SPECS[b_key]
                            is_proto = mode.startswith("protokv_")
                            mem_cfg = make_unmodified_protokv_config(
                                b_key,
                                maintenance_unit=maintenance_unit,
                                reseed_on_merge=reseed_on_merge,
                                anchor_mode=anchor_mode,
                            )
                            m_cfg = make_experiment_config(
                                backbone_key,
                                near_tokens=b_spec["swa_near_tokens"] if not is_proto else mem_cfg.context_tokens,
                                min_pixels=min_pixels,
                                max_pixels=max_pixels,
                                device=device,
                                dtype=dtype,
                                cache_dir=cache_dir,
                            )
                            if not is_proto:
                                res = run_offline_swa_fast(
                                    backend, ep, prepared, ext_meta,
                                    model_cfg=m_cfg,
                                    near_tokens=b_spec["swa_near_tokens"],
                                    mode_name=mode,
                                    fps=fps,
                                )
                            else:
                                # Temporarily patch prepare_episode_frames & prepare_video to reuse decoded frames
                                sel_idx = prepared.metadata["selected_frame_indices"]
                                used_paths = [paths[i] for i in sel_idx]
                                used_ts = [ts[i] for i in sel_idx]
                                orig_prep_frames = dqe.prepare_episode_frames
                                orig_prep_video = backend.prepare_video
                                try:
                                    dqe.prepare_episode_frames = lambda *_a, **_kw: (used_paths, used_ts, dict(ext_meta))
                                    backend.prepare_video = lambda *_a, **_kw: prepared
                                    res = run_video_delayed_eval(
                                        backend,
                                        dict(ep),
                                        model_cfg=m_cfg,
                                        memory_cfg=mem_cfg,
                                        mode="protokv",
                                        fps=fps,
                                        alt_mass_bias_modes=alt_mass_bias_modes,
                                        capture_attention=capture_attention,
                                    )
                                finally:
                                    dqe.prepare_episode_frames = orig_prep_frames
                                    backend.prepare_video = orig_prep_video

                                # Re-score with exact InfiniPot-V MLVU parser for strict consistency
                                for r in res["records"]:
                                    sc = score_mlvu_infinipot(
                                        r["prediction"], r["answer"],
                                        choices=r.get("choices"),
                                        choice_prediction=r.get("choice_prediction"),
                                    )
                                    r.update(sc)
                                    for alt_k, alt_v in (r.get("alt_mass_bias_results") or {}).items():
                                        alt_sc = score_mlvu_infinipot(
                                            alt_v["prediction"], r["answer"],
                                            choices=r.get("choices"),
                                            choice_prediction=alt_v.get("choice_prediction"),
                                        )
                                        alt_v.update(alt_sc)

                            # Tag canonical mode name (swa_3k, swa_6k, protokv_3k, protokv_6k)
                            res["mode"] = mode
                            for r in res["records"]:
                                r["mode"] = mode
                                r["backbone"] = backbone_key
                                r["model_id"] = m_cfg.model_id
                                r["budget_label"] = b_key
                                r["is_diagnostic_override"] = False

                        if mode == "full_kv":
                            for r in res["records"]:
                                r["backbone"] = backbone_key
                                r["model_id"] = BACKBONE_SPECS[backbone_key]["model_id"]
                                r["budget_label"] = "full"
                                r["is_diagnostic_override"] = False

                        res["backbone"] = backbone_key
                        res["checkpoint_sha256"] = hashlib.sha256(
                            json.dumps(res["records"], sort_keys=True, ensure_ascii=False).encode("utf-8")
                        ).hexdigest()
                        write_checkpoint_atomic(ckpt, res, identity_sha256=identity_by_mode[mode])
                        mode_times.append(f"{mode}={time.perf_counter() - t_m:.1f}s")
                        gc.collect()
                        if backend.device.type == "cuda":
                            torch.cuda.empty_cache()

                    frame_store.release(vid)
                    elapsed_total = time.perf_counter() - t_run_start
                    eta_min = (elapsed_total / (idx + 1)) * (len(pending_episodes) - idx - 1) / 60.0
                    print(
                        f"[mlvu] {backbone_key} [{idx + 1}/{len(pending_episodes)}] {vid} "
                        f"raw_tok={prepared.visual_ids.shape[1]} ({', '.join(mode_times)}; "
                        f"ep={time.perf_counter() - t_ep:.1f}s; ETA={eta_min:.1f}m)",
                        flush=True,
                    )
        finally:
            shutil.rmtree(tmp_root, ignore_errors=True)
            if own_backend and backend is not None:
                del backend
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    return consolidate_backbone_records(
        output_dir,
        backbone_key,
        manifest,
        modes,
        alt_mass_bias_modes=alt_mass_bias_modes,
    )


def consolidate_backbone_records(
    output_dir: Path,
    backbone_key: str,
    manifest: Mapping[str, Any],
    modes: Sequence[str],
    *,
    alt_mass_bias_modes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Consolidate all per-video checkpoints into records.jsonl and assert 0 missing/duplicate sample_id."""
    if alt_mass_bias_modes is None:
        prov_path = output_dir / backbone_key / "run_provenance.json"
        if prov_path.is_file():
            prov_data = json.loads(prov_path.read_text(encoding="utf-8"))
            raw_alts = prov_data.get("alt_mass_bias_modes")
            planned_alts: tuple[str, ...] = tuple(str(a) for a in raw_alts) if isinstance(raw_alts, list) else ()
        else:
            planned_alts = tuple(DEFAULT_ALT_MASS_BIAS_MODES)
    else:
        planned_alts = tuple(str(a) for a in alt_mass_bias_modes)
    expected_sids = sorted(
        str(q["sample_id"]) for ep in manifest["episodes"] for q in ep["questions"]
    )
    expected_ckpt_names = {f"{_safe_name(ep['video_id'])}.json" for ep in manifest["episodes"]}
    all_rows: list[dict[str, Any]] = []
    timing_by_mode: dict[str, dict[str, Any]] = {}
    diag_modes_by_base: dict[str, list[str]] = {}

    for mode in modes:
        mode_ckpt_dir = output_dir / backbone_key / "checkpoints" / mode
        if mode_ckpt_dir.exists():
            disk_names = {p.name for p in mode_ckpt_dir.glob("*.json")}
            unexpected = sorted(disk_names - expected_ckpt_names)
            if unexpected:
                raise ValueError(
                    f"[run_mlvu] Unexpected/stale checkpoint JSON(s) in {mode_ckpt_dir}: {unexpected[:5]}"
                )
        mode_rows: list[dict[str, Any]] = []
        tot_units = 0
        tot_ingest = 0.0
        tot_update = 0.0
        for ep in manifest["episodes"]:
            ckpt = _checkpoint_path(output_dir, backbone_key, mode, ep["video_id"])
            if not ckpt.exists():
                raise FileNotFoundError(f"Missing checkpoint: {ckpt}")
            data = json.loads(ckpt.read_text(encoding="utf-8"))
            tot_units += int(data.get("streamed_units", 0))
            tot_ingest += float(data.get("total_ingestion_seconds", 0.0))
            tot_update += float(data.get("total_memory_update_seconds", 0.0))
            mode_rows.extend(data["records"])

        seen_sids = [str(r["sample_id"]) for r in mode_rows]
        if len(seen_sids) != len(set(seen_sids)):
            raise RuntimeError(f"Duplicate sample_id detected in {backbone_key}/{mode}")
        if sorted(seen_sids) != expected_sids:
            missing = set(expected_sids) - set(seen_sids)
            extra = set(seen_sids) - set(expected_sids)
            raise RuntimeError(
                f"Sample ID mismatch in {backbone_key}/{mode}: missing={len(missing)}, extra={len(extra)}"
            )
        timing_by_mode[mode] = {
            "videos": len(manifest["episodes"]),
            "total_streamed_units": tot_units,
            "total_ingestion_seconds": round(tot_ingest, 2),
            "total_memory_update_seconds": round(tot_update, 2),
            "sec_per_unit": round(tot_ingest / max(1, tot_units), 4),
        }
        expanded_mode_rows = _expand_alt_mass_bias_records(mode_rows)
        if mode.startswith("protokv_") and planned_alts:
            diag_modes_by_base[mode] = [f"{mode}__alt_{b}" for b in planned_alts if b != "log_mass"]
        all_rows.extend(expanded_mode_rows)

    expected_keys = build_expected_plan(
        manifest["episodes"],
        modes=modes,
        delays_override=[0.0],
        zero_delay_only_modes=tuple(modes),
        diagnostic_modes_by_base=diag_modes_by_base,
    )
    verify_plan_completeness(
        all_rows,
        expected_keys,
        strict=True,
        context=f"run_mlvu:{backbone_key}",
    )

    # Verify uniform sample_ids across all modes
    assert_uniform_sample_ids(all_rows)

    records_path = output_dir / backbone_key / "records.jsonl"
    tmp = records_path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for row in all_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(records_path)

    summary = {
        "backbone": backbone_key,
        "model_id": BACKBONE_SPECS[backbone_key]["model_id"],
        "modes": list(modes),
        "expected_questions": len(expected_sids),
        "total_records_including_diagnostics": len(all_rows),
        "uniform_sample_ids": True,
        "timing_summary_by_mode": timing_by_mode,
        "records_path": str(records_path),
    }
    atomic_json(output_dir / backbone_key / "consolidation_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Statistical Analysis (10k Video-Cluster Bootstrap 95% CIs + Paired Tests)

def video_cluster_bootstrap_ci(
    rows: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute accuracy (%) and 10k video-cluster bootstrap 95% CI."""
    if not rows:
        return {"n": 0, "videos": 0, "acc_pct": 0.0, "ci_low_pct": 0.0, "ci_high_pct": 0.0}
    by_vid: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        by_vid[str(r["video_id"])].append(1.0 if r["official_correct"] else 0.0)
    vids = sorted(by_vid)
    obs = 100.0 * sum(sum(v) for v in by_vid.values()) / sum(len(v) for v in by_vid.values())
    if len(vids) == 1:
        return {"n": len(rows), "videos": 1, "acc_pct": obs, "ci_low_pct": obs, "ci_high_pct": obs}

    rng = np.random.default_rng(seed)
    counts = np.array([len(by_vid[v]) for v in vids], dtype=np.float64)
    hits = np.array([sum(by_vid[v]) for v in vids], dtype=np.float64)
    idx = rng.integers(0, len(vids), size=(n_resamples, len(vids)))
    boot = 100.0 * hits[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n": len(rows),
        "videos": len(vids),
        "acc_pct": float(obs),
        "ci_low_pct": float(lo),
        "ci_high_pct": float(hi),
    }


def paired_video_cluster_comparison(
    rows_a: Sequence[Mapping[str, Any]],
    rows_b: Sequence[Mapping[str, Any]],
    *,
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired accuracy delta (A - B), 10k video-cluster 95% CI, McNemar p, cluster sign-flip p."""
    map_a = {str(r["sample_id"]): r for r in rows_a}
    map_b = {str(r["sample_id"]): r for r in rows_b}
    common = sorted(set(map_a) & set(map_b))
    if not common:
        return {
            "paired_n": 0, "videos": 0, "delta_pp": 0.0,
            "ci_low_pp": 0.0, "ci_high_pp": 0.0,
            "mcnemar_p": 1.0, "cluster_perm_p": 1.0,
            "a_only": 0, "b_only": 0, "mean_nll_diff": None,
        }

    a_only = b_only = 0
    by_vid_diff: dict[str, list[float]] = defaultdict(list)
    nll_diffs: list[float] = []
    for sid in common:
        ra, rb = map_a[sid], map_b[sid]
        oa = 1.0 if ra["official_correct"] else 0.0
        ob = 1.0 if rb["official_correct"] else 0.0
        if oa and not ob:
            a_only += 1
        elif ob and not oa:
            b_only += 1
        by_vid_diff[str(ra["video_id"])].append(oa - ob)
        if ra.get("nll") is not None and rb.get("nll") is not None:
            nll_diffs.append(float(ra["nll"]) - float(rb["nll"]))

    vids = sorted(by_vid_diff)
    counts = np.array([len(by_vid_diff[v]) for v in vids], dtype=np.float64)
    diffs = np.array([sum(by_vid_diff[v]) for v in vids], dtype=np.float64)
    obs_delta = 100.0 * float(diffs.sum() / counts.sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vids), size=(n_resamples, len(vids)))
    boot = 100.0 * diffs[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])

    # Exact-style Monte Carlo two-sided video-cluster sign-flip permutation p-value
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, len(vids)))
    perm_stats = 100.0 * (signs * diffs[None, :]).sum(axis=1) / counts.sum()
    cluster_p = float((np.abs(perm_stats) >= abs(obs_delta) - 1e-12).mean())

    return {
        "paired_n": len(common),
        "videos": len(vids),
        "delta_pp": obs_delta,
        "ci_low_pp": float(lo),
        "ci_high_pp": float(hi),
        "mcnemar_p": float(_exact_mcnemar_p(a_only, b_only)),
        "cluster_perm_p": cluster_p,
        "a_only": a_only,
        "b_only": b_only,
        "mean_nll_diff": float(np.mean(nll_diffs)) if nll_diffs else None,
    }


def analyze_mlvu_runs(
    output_dir: Path,
    *,
    backbones: Sequence[str],
    n_resamples: int = 10000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute complete statistical analysis across backbones, budgets, and tasks."""
    results_by_backbone: dict[str, Any] = {}
    headline_rows: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []

    for bb in backbones:
        rec_path = output_dir / bb / "records.jsonl"
        if not rec_path.exists():
            continue
        rows = [json.loads(line) for line in rec_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        by_mode: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_mode[str(r["mode"])].append(r)

        mode_stats: dict[str, Any] = {}
        tasks_present = sorted({str(r["task"]) for r in rows})
        for mode, mrows in sorted(by_mode.items()):
            ov = video_cluster_bootstrap_ci(mrows, n_resamples=n_resamples, seed=seed)
            nlls = [float(r["nll"]) for r in mrows if r.get("nll") is not None]
            anomalies = sum(
                1 for r in mrows
                if classify_generation_anomaly(
                    str(r.get("prediction", "")),
                    "mlvu_multiple_choice",
                    parsed_answer=r.get("infinipot_parsed_answer") or r.get("parsed_answer"),
                    lead_parsed_answer=r.get("lead_parsed_answer"),
                    nll=r.get("nll"),
                )["is_severe_anomaly"]
            )
            strict_acc = 100.0 * sum(1 for r in mrows if r.get("strict_correct")) / max(1, len(mrows))
            by_task = {}
            for t in tasks_present:
                trows = [r for r in mrows if r["task"] == t]
                t_ci = video_cluster_bootstrap_ci(trows, n_resamples=n_resamples, seed=seed)
                ref = PAPER_TABLE10_REFERENCE.get(t, {})
                by_task[t] = {
                    **t_ci,
                    "paper_table10_pct": ref.get("paper_pct"),
                    "delta_vs_paper_pp": (
                        round(t_ci["acc_pct"] - ref["paper_pct"], 2)
                        if ref.get("paper_pct") is not None else None
                    ),
                }

            # Paired comparisons vs matched SWA and vs Full KV
            vs_swa = None
            if mode.startswith("protokv_3k") and "swa_3k" in by_mode:
                vs_swa = paired_video_cluster_comparison(mrows, by_mode["swa_3k"], n_resamples=n_resamples, seed=seed)
            elif mode.startswith("protokv_6k") and "swa_6k" in by_mode:
                vs_swa = paired_video_cluster_comparison(mrows, by_mode["swa_6k"], n_resamples=n_resamples, seed=seed)

            vs_full = None
            if mode != "full_kv" and "full_kv" in by_mode:
                vs_full = paired_video_cluster_comparison(mrows, by_mode["full_kv"], n_resamples=n_resamples, seed=seed)

            paper_t3 = None
            if mode == "protokv_3k":
                paper_t3 = PAPER_TABLE3_REFERENCE["protokv_3k"]["mlvu_avg_pct"]
            elif mode == "protokv_6k":
                paper_t3 = PAPER_TABLE3_REFERENCE["protokv_6k"]["mlvu_avg_pct"]

            mode_stats[mode] = {
                "label": MODE_LABELS.get(mode, mode),
                "is_diagnostic_override": bool("__alt_" in mode),
                "overall": {
                    **ov,
                    "strict_acc_pct": float(strict_acc),
                    "mean_nll": float(np.mean(nlls)) if nlls else None,
                    "anomaly_count": int(anomalies),
                    "paper_table3_pct": paper_t3,
                    "delta_vs_paper_table3_pp": (
                        round(ov["acc_pct"] - paper_t3, 2) if paper_t3 is not None else None
                    ),
                },
                "by_task": by_task,
                "vs_swa": vs_swa,
                "vs_full_kv": vs_full,
            }

            headline_rows.append({
                "backbone": BACKBONE_SPECS[bb]["display_name"],
                "backbone_key": bb,
                "mode": mode,
                "method_label": MODE_LABELS.get(mode, mode),
                "is_diagnostic": bool("__alt_" in mode),
                "n_questions": ov["n"],
                "n_videos": ov["videos"],
                "acc_pct": round(ov["acc_pct"], 2),
                "ci_low_pct": round(ov["ci_low_pct"], 2),
                "ci_high_pct": round(ov["ci_high_pct"], 2),
                "delta_vs_swa_pp": round(vs_swa["delta_pp"], 2) if vs_swa else None,
                "p_vs_swa_cluster": round(vs_swa["cluster_perm_p"], 4) if vs_swa else None,
                "delta_vs_full_pp": round(vs_full["delta_pp"], 2) if vs_full else None,
                "p_vs_full_cluster": round(vs_full["cluster_perm_p"], 4) if vs_full else None,
                "paper_table3_pct": paper_t3,
                "mean_nll": round(float(np.mean(nlls)), 3) if nlls else None,
                "anomalies": int(anomalies),
            })

            for t in tasks_present:
                td = by_task[t]
                task_rows.append({
                    "backbone": BACKBONE_SPECS[bb]["display_name"],
                    "backbone_key": bb,
                    "mode": mode,
                    "method_label": MODE_LABELS.get(mode, mode),
                    "is_diagnostic": bool("__alt_" in mode),
                    "task": t,
                    "paper_task_label": PAPER_TABLE10_REFERENCE.get(t, {}).get("paper_label", t),
                    "n_questions": td["n"],
                    "acc_pct": round(td["acc_pct"], 2),
                    "ci_low_pct": round(td["ci_low_pct"], 2),
                    "ci_high_pct": round(td["ci_high_pct"], 2),
                    "paper_table10_pct": td["paper_table10_pct"],
                    "delta_vs_paper_pp": td["delta_vs_paper_pp"],
                })

        results_by_backbone[bb] = {
            "display_name": BACKBONE_SPECS[bb]["display_name"],
            "model_id": BACKBONE_SPECS[bb]["model_id"],
            "tasks": tasks_present,
            "modes": mode_stats,
        }

    summary = {

        "protocol": "offline_mlvu_delta0_table3_table10_repro",
        "n_bootstrap_resamples": n_resamples,
        "seed": seed,
        "paper_table3_reference": PAPER_TABLE3_REFERENCE,
        "paper_table10_reference": PAPER_TABLE10_REFERENCE,
        "backbones": results_by_backbone,
        "headline_rows": headline_rows,
        "task_rows": task_rows,
    }
    atomic_json(output_dir / "analysis_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Styled Visual Summary Table PNG & Comparison Chart

def render_styled_summary_table_png(summary: Mapping[str, Any], out_path: Path) -> Path:
    """Render a styled summary table PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    headers = [
        "Backbone",
        "Method",
        "Accuracy (%)",
        "95% CI (%)",
        "vs SWA (pt)",
        "p (vs SWA)",
        "vs Full KV (pt)",
        "Paper T3 (%)",
        "Mean NLL (nats)",
        "Anomalies",
    ]
    rows_data = summary.get("headline_rows") or []
    cell_text: list[list[str]] = []
    cell_colors: list[list[str]] = []

    for r_idx, row in enumerate(rows_data):
        base_bg = "#F8FAFC" if r_idx % 2 == 0 else "#FFFFFF"
        if row.get("is_diagnostic"):
            base_bg = "#FFFBEB"

        d_swa = row.get("delta_vs_swa_pp")
        p_swa = row.get("p_vs_swa_cluster")
        d_full = row.get("delta_vs_full_pp")
        p_t3 = row.get("paper_table3_pct")
        nll = row.get("mean_nll")

        swa_str = f"{d_swa:+.1f} pt" if d_swa is not None else "—"
        p_str = f"p = {p_swa:.4f}" if p_swa is not None else "—"
        full_str = f"{d_full:+.1f} pt" if d_full is not None else "—"
        t3_str = f"{p_t3:.1f}%" if p_t3 is not None else "—"
        nll_str = f"{nll:.3f}" if nll is not None else "—"

        cell_text.append([
            str(row["backbone"]),
            str(row["method_label"]),
            f"{row['acc_pct']:.1f}%",
            f"[{row['ci_low_pct']:.1f}%, {row['ci_high_pct']:.1f}%]",
            swa_str,
            p_str,
            full_str,
            t3_str,
            nll_str,
            str(row["anomalies"]),
        ])

        row_cols = [base_bg] * len(headers)
        if row["mode"] == "full_kv" or row["mode"].startswith("swa_"):
            row_cols[1] = "#F1F5F9"
        if d_swa is not None and p_swa is not None:
            if p_swa < 0.05 and d_swa > 0:
                row_cols[4] = "#DCFCE7"
            elif p_swa < 0.05 and d_swa < 0:
                row_cols[4] = "#FEE2E2"
            else:
                row_cols[4] = "#FEF3C7"
        if row["anomalies"] > 0:
            row_cols[9] = "#FEE2E2"
        cell_colors.append(row_cols)

    n_rows = max(1, len(cell_text))
    fig_h = max(3.2, 1.4 + 0.42 * (n_rows + 1))
    fig, ax = plt.subplots(figsize=(18.5, fig_h), dpi=180)
    ax.axis("off")

    if not cell_text:
        cell_text = [["—"] * len(headers)]
        cell_colors = [["#FFFFFF"] * len(headers)]

    col_widths = [0.15, 0.19, 0.08, 0.12, 0.08, 0.09, 0.09, 0.07, 0.08, 0.05]
    table = ax.table(
        cellText=cell_text,
        colLabels=headers,
        cellColours=cell_colors,
        colColours=["#1E293B"] * len(headers),
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8.8)
    table.scale(1.0, 1.55)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#CBD5E1")
        cell.set_linewidth(0.8)
        if r == 0:
            cell.get_text().set_color("#FFFFFF")
            cell.get_text().set_weight("bold")
            cell.set_edgecolor("#0F172A")
        elif c in (0, 1):
            cell.get_text().set_ha("left")

    ax.set_title(
        "Offline MLVU (Δ=0, |M|=3k/6k) Pure Paper Reproduction — Summary Table",
        fontsize=12.5, fontweight="bold", pad=12, color="#0F172A",
    )
    fig.text(
        0.5, 0.01,
        "Legend: Green = significant gain vs SWA (p<0.05) | Red = significant regression / anomalies | "
        "Amber = non-significant vs SWA or read-only diagnostic | Gray = Reference baseline (Full KV / SWA)",
        ha="center", fontsize=8.2, color="#334155",
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def render_task_comparison_png(summary: Mapping[str, Any], out_path: Path) -> Path:
    """Render per-task accuracy bar chart vs Paper Table 10 reference values."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bbs = [bb for bb in summary.get("backbones", {}) if summary["backbones"][bb]["modes"]]
    if not bbs:
        fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
        ax.text(0.5, 0.5, "No backbone results available", ha="center", va="center")
        ax.axis("off")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        return out_path

    fig, axes = plt.subplots(1, len(bbs), figsize=(8.0 * len(bbs), 5.2), dpi=170, squeeze=False)
    plot_modes = [
        ("full_kv", "#475569", "Full KV"),
        ("swa_3k", "#94A3B8", "SWA 3k"),
        ("swa_6k", "#64748B", "SWA 6k"),
        ("protokv_3k", "#2563EB", "ProtoKV 3k"),
        ("protokv_6k", "#1D4ED8", "ProtoKV 6k"),
    ]

    for ax, bb in zip(axes[0], bbs):
        bdata = summary["backbones"][bb]
        tasks = bdata["tasks"]
        x = np.arange(len(tasks))
        present = [(m, col, lbl) for m, col, lbl in plot_modes if m in bdata["modes"]]
        w = 0.78 / max(1, len(present))
        for i, (m, col, lbl) in enumerate(present):
            ys = [bdata["modes"][m]["by_task"][t]["acc_pct"] for t in tasks]
            offset = (i - (len(present) - 1) / 2.0) * w
            ax.bar(x + offset, ys, width=w * 0.92, color=col, label=lbl, edgecolor="#1E293B", linewidth=0.5)

        # Overlay Paper Table 10 reference markers
        ref_ys = [PAPER_TABLE10_REFERENCE.get(t, {}).get("paper_pct") for t in tasks]
        ref_xs = [xi for xi, y in zip(x, ref_ys) if y is not None]
        ref_vals = [y for y in ref_ys if y is not None]
        if ref_xs:
            ax.scatter(
                ref_xs, ref_vals, color="#DC2626", marker="D", s=55, zorder=5,
                label="Paper Table 10 Ref",
            )

        ax.set_xticks(x)
        ax.set_xticklabels([PAPER_TABLE10_REFERENCE.get(t, {}).get("paper_label", t) for t in tasks], fontsize=9.5)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Official Accuracy (%)", fontsize=10)
        ax.set_title(f"{bdata['display_name']} — Offline MLVU (Δ=0)", fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.0, loc="upper right", ncol=2)

    fig.suptitle("Offline MLVU Task-by-Task Accuracy vs Paper Table 10", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# CLI Entrypoint

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def _add_common_manifest_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--data-root", type=Path, default=Path("."))
        p.add_argument("--staging-root", type=Path, default=None)
        p.add_argument("--prompt-style", choices=["official", "legacy"], default="official")
        p.add_argument("--tasks", nargs="+", default=None)
        p.add_argument("--max-per-task", type=int, default=None)

    p_pre = sub.add_parser("preflight", help="Verify MLVU video files and offline Δ=0 manifest.")
    _add_common_manifest_args(p_pre)
    p_pre.add_argument("--allow-missing", action="store_true")

    p_run = sub.add_parser("run", help="Execute offline MLVU Δ=0 GPU evaluation.")
    _add_common_manifest_args(p_run)
    p_run.add_argument("--output-dir", type=Path, required=True)
    p_run.add_argument("--backbones", nargs="+", choices=list(BACKBONE_SPECS), default=list(BACKBONE_SPECS))
    p_run.add_argument("--modes", nargs="+", choices=list(SUPPORTED_MODES), default=list(SUPPORTED_MODES))
    p_run.add_argument("--fps", type=float, default=DEFAULT_FPS)
    p_run.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    p_run.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    p_run.add_argument("--raw-token-cap", type=int, default=DEFAULT_RAW_TOKEN_CAP)
    p_run.add_argument("--alt-mass-bias-modes", nargs="*", default=list(DEFAULT_ALT_MASS_BIAS_MODES))
    p_run.add_argument("--maintenance-unit", choices=["step", "token"], default="step")
    p_run.add_argument("--reseed-on-merge", action="store_true")
    p_run.add_argument("--anchor-mode", choices=["latest_absorbed", "max_order"], default="latest_absorbed")
    p_run.add_argument("--full-kv-chunk-units", type=int, default=8)
    p_run.add_argument("--device", default="auto")
    p_run.add_argument("--dtype", default="auto")
    p_run.add_argument("--cache-dir", default=None)

    p_ana = sub.add_parser("analyze", help="Compute statistics, CIs, paired tests, and figures.")
    p_ana.add_argument("--output-dir", type=Path, required=True)
    p_ana.add_argument("--backbones", nargs="+", choices=list(BACKBONE_SPECS), default=list(BACKBONE_SPECS))
    p_ana.add_argument("--n-resamples", type=int, default=10000)
    p_ana.add_argument("--seed", type=int, default=0)


    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.cmd == "preflight":
        src_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        _, report = build_offline_mlvu_manifest(
            src_manifest,
            data_root=args.data_root,
            staging_root=args.staging_root,
            prompt_style=args.prompt_style,
            tasks=args.tasks,
            max_per_task=args.max_per_task,
            require_all_files=not args.allow_missing,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    if args.cmd == "run":
        src_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        offline_manifest, preflight = build_offline_mlvu_manifest(
            src_manifest,
            data_root=args.data_root,
            staging_root=args.staging_root,
            prompt_style=args.prompt_style,
            tasks=args.tasks,
            max_per_task=args.max_per_task,
            require_all_files=True,
        )
        args.output_dir.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output_dir / "environment.json", environment())
        atomic_json(args.output_dir / "preflight.json", preflight)

        summaries = {}
        for bb in args.backbones:
            summaries[bb] = run_backbone_evaluation(
                backbone_key=bb,
                manifest=offline_manifest,
                output_dir=args.output_dir,
                modes=args.modes,
                fps=args.fps,
                min_pixels=args.min_pixels,
                max_pixels=args.max_pixels,
                raw_token_cap=args.raw_token_cap,
                alt_mass_bias_modes=args.alt_mass_bias_modes,
                maintenance_unit=args.maintenance_unit,
                reseed_on_merge=args.reseed_on_merge,
                anchor_mode=args.anchor_mode,
                full_kv_chunk_units=args.full_kv_chunk_units,
                device=args.device,
                dtype=args.dtype,
                cache_dir=args.cache_dir,
            )
        print(json.dumps(summaries, indent=2, ensure_ascii=False))
        return

    if args.cmd == "analyze":
        summary = analyze_mlvu_runs(
            args.output_dir,
            backbones=args.backbones,
            n_resamples=args.n_resamples,
            seed=args.seed,
        )
        fig_dir = args.output_dir / "figures"
        table_png = render_styled_summary_table_png(summary, fig_dir / "mlvu_styled_summary_table.png")
        task_png = render_task_comparison_png(summary, fig_dir / "mlvu_task_comparison.png")
        print(json.dumps({
            "summary_path": str(args.output_dir / "analysis_summary.json"),
            "table_png": str(table_png),
            "task_png": str(task_png),
            "headline_rows": len(summary["headline_rows"]),
        }, indent=2, ensure_ascii=False))
        return


if __name__ == "__main__":
    main()
