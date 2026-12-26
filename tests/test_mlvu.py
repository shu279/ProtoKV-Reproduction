"""Unit tests for Pure Offline MLVU Table 3 & Table 10 Reproduction."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import (
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
    Qwen2VLConfig,
    Qwen2VLForConditionalGeneration,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_mlvu as mod


class _DummyTokenizer:
    """Minimal deterministic tokenizer for CPU unit tests."""

    def __init__(self, vocab_size: int = 1000) -> None:
        self.vocab_size = vocab_size
        self._map: dict[str, int] = {"A": 65, "B": 66, "C": 67, "D": 68}

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str = "pt") -> dict[str, Any]:
        if text in self._map:
            ids = [self._map[text]]
        else:
            ids = [10 + (ord(ch) % 200) for ch in text[:12]] or [11]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        rev = {v: k for k, v in self._map.items()}
        vals = ids.tolist() if hasattr(ids, "tolist") else list(ids)
        return "".join(rev.get(int(i), "A") for i in vals)


class _DummyProcessor:
    """Minimal Qwen2-VL / Qwen2.5-VL video processor for tiny dummy configs."""

    def __init__(self, video_token_id: int, *, include_second_per_grid_ts: bool) -> None:
        self.tokenizer = _DummyTokenizer()
        self.video_token_id = video_token_id
        self.include_second_per_grid_ts = include_second_per_grid_ts

    def apply_chat_template(
        self, messages: Any, tokenize: bool = False, add_generation_prompt: bool = False,
    ) -> str:
        return "<|im_start|>user\n<|vision_start|><|video_pad|><|vision_end|><|im_end|>\n"

    def __call__(
        self,
        *,
        text: list[str],
        videos: list[torch.Tensor],
        return_tensors: str = "pt",
        do_sample_frames: bool = False,
        do_resize: bool = False,
        fps: float = 1.0,
    ) -> dict[str, Any]:
        vid = videos[0]  # [T, C, H, W]
        t_frames, _, h, w = vid.shape
        patch, merge, temporal = 14, 2, 2
        grid_t = t_frames // temporal
        grid_h = h // patch
        grid_w = w // patch
        n_vis_tokens = grid_t * (grid_h // merge) * (grid_w // merge)
        prefix = [1, 2, 3, 4]
        ids = torch.tensor([prefix + [self.video_token_id] * n_vis_tokens], dtype=torch.long)
        n_patches = grid_t * grid_h * grid_w
        # Qwen2-VL / Qwen2.5-VL patch feature dim = C * temporal * patch * patch = 3 * 2 * 14 * 14 = 1176
        pixels = torch.randn((n_patches, 3 * temporal * patch * patch), dtype=torch.float32) * 0.1
        out: dict[str, Any] = {
            "input_ids": ids,
            "video_grid_thw": torch.tensor([[grid_t, grid_h, grid_w]], dtype=torch.long),
            "pixel_values_videos": pixels,
        }
        if self.include_second_per_grid_ts:
            out["second_per_grid_ts"] = [temporal / max(fps, 1e-3)]
        return out


def _make_dummy_qwen2_vl() -> tuple[Qwen2VLForConditionalGeneration, _DummyProcessor]:
    torch.manual_seed(0)
    cfg = Qwen2VLConfig(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 1000,
            "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
            "layer_types": ["full_attention", "full_attention"],
        },
        vision_config={
            "depth": 2,
            "embed_dim": 32,
            "hidden_size": 64,
            "num_heads": 4,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
        },
        video_token_id=900,
        image_token_id=901,
        vision_start_token_id=902,
        vision_end_token_id=903,
    )
    model = Qwen2VLForConditionalGeneration(cfg).eval()
    model.generation_config.eos_token_id = 999
    return model, _DummyProcessor(900, include_second_per_grid_ts=False)


def _make_dummy_qwen25_vl() -> tuple[Qwen2_5_VLForConditionalGeneration, _DummyProcessor]:
    torch.manual_seed(0)
    cfg = Qwen2_5_VLConfig(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 1000,
            "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
            "layer_types": ["full_attention", "full_attention"],
        },
        vision_config={
            "depth": 2,
            "hidden_size": 32,
            "out_hidden_size": 64,
            "intermediate_size": 64,
            "num_heads": 4,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 28,
            "fullatt_block_indexes": [0, 1],
        },
        video_token_id=900,
        image_token_id=901,
        vision_start_token_id=902,
        vision_end_token_id=903,
    )
    model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    model.generation_config.eos_token_id = 999
    return model, _DummyProcessor(900, include_second_per_grid_ts=True)


def _write_dummy_frames(tmp_path: Path, count: int = 6) -> tuple[list[Path], list[float]]:
    paths = []
    for i in range(count):
        p = tmp_path / f"f_{i:03d}.png"
        arr = np.full((28, 28, 3), fill_value=(i * 30) % 255, dtype=np.uint8)
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths, [float(i * 2.0) for i in range(count)]


def test_budget_configs_exact_unmodified_paper_specs() -> None:
    cfg3 = mod.make_unmodified_protokv_config("3k")
    assert cfg3.near_tokens == 750
    assert cfg3.prototypes == 281
    assert cfg3.pseudo_tokens == 8
    assert cfg3.context_tokens == 2998
    assert cfg3.mass_bias_mode == "log_mass"
    assert cfg3.residual_mode == "pq_beam"
    assert cfg3.ingest_mode == "protokv"

    cfg6 = mod.make_unmodified_protokv_config("6k")
    assert cfg6.near_tokens == 1500
    assert cfg6.prototypes == 562
    assert cfg6.pseudo_tokens == 8
    assert cfg6.context_tokens == 5996
    assert cfg6.mass_bias_mode == "log_mass"
    assert cfg6.residual_mode == "pq_beam"


def test_build_offline_mlvu_manifest_strips_synthetic_tail_and_formats_prompt(tmp_path: Path) -> None:
    vdir = tmp_path / "data" / "mlvu" / "MLVU" / "video" / "order"
    vdir.mkdir(parents=True)
    vfile = vdir / "sample_01.mp4"
    vfile.write_bytes(b"fake-mp4")

    src_manifest = {
        "dataset": "mlvu",
        "delays_seconds": [0.0, 150.0, 300.0, 600.0],
        "is_synthetic_tail": True,
        "episodes": [
            {
                "dataset": "mlvu",
                "video_id": "order/sample_01.mp4",
                "video_duration_seconds": 300.0,
                "source": {
                    "type": "concat_video_tail",
                    "primary_path": "data/mlvu/MLVU/video/order/sample_01.mp4",
                    "primary_duration_seconds": 300.0,
                    "tail_path": "data/ovo/videos/tail.mp4",
                },
                "questions": [
                    {
                        "sample_id": "mlvu-order-0",
                        "raw_id": 0,
                        "task": "order",
                        "question_type_group": "temporal_order",
                        "t0_seconds": 300.0,
                        "delays_seconds": [0.0, 150.0, 300.0, 600.0],
                        "question": "Which happened first?",
                        "prompt": "old prompt",
                        "answer": "B",
                        "options": ["Cook", "Walk", "Sleep", "Read"],
                        "choices": ["A", "B", "C", "D"],
                        "scoring": "mlvu_multiple_choice",
                        "max_new_tokens": 16,
                    }
                ],
            }
        ],
    }

    offline, preflight = mod.build_offline_mlvu_manifest(
        src_manifest, data_root=tmp_path, prompt_style="official",
    )
    assert offline["is_synthetic_tail"] is False
    assert offline["delays_seconds"] == [0.0]
    assert preflight["total_videos"] == 1
    assert preflight["missing_count"] == 0
    ep = offline["episodes"][0]
    assert ep["source"]["type"] == "video_file"
    assert Path(ep["source"]["path"]) == vfile
    q = ep["questions"][0]
    assert q["delays_seconds"] == [0.0]
    assert "(A) Cook" in q["prompt"]
    assert "Respond with only the letter (A, B, C or D) of the correct option." in q["prompt"]
    assert q["max_new_tokens"] == 300
    assert mod.parse_infinipot_mlvu_answer("Answer: (B) Walk") == "B"
    assert mod.parse_infinipot_mlvu_answer("C.") == "C"


@pytest.mark.parametrize("backbone_type", ["qwen2_vl", "qwen2_5_vl"])
def test_dual_backbone_prepare_and_chunked_full_kv_parity(
    tmp_path: Path, backbone_type: str,
) -> None:
    if backbone_type == "qwen2_vl":
        model, proc = _make_dummy_qwen2_vl()
        bb_key = "qwen2_vl_7b"
    else:
        model, proc = _make_dummy_qwen25_vl()
        bb_key = "qwen25_vl_7b"

    backend = mod.OfflineQwenVideoBackend(model, proc)
    paths, ts = _write_dummy_frames(tmp_path, count=6)
    prepared = backend.prepare_video(
        paths, ts, min_pixels=28 * 28, max_pixels=28 * 28, raw_token_cap=49920, sample_fps=0.5,
    )
    assert prepared.units == 3
    assert prepared.visual_ids.shape[1] == 3
    assert prepared.visual_positions.shape == (3, 3)

    episode = {
        "dataset": "mlvu",
        "video_id": "order/dummy.mp4",
        "video_duration_seconds": 10.0,
        "source": {"type": "video_file", "path": str(paths[0])},
        "questions": [
            {
                "sample_id": "mlvu-order-0",
                "task": "order",
                "question_type_group": "temporal_order",
                "t0_seconds": 10.0,
                "delays_seconds": [0.0],
                "question": "Which?",
                "prompt": mod.format_mlvu_prompt("Which?", ["X", "Y", "Z", "W"]),
                "answer": "A",
                "options": ["X", "Y", "Z", "W"],
                "choices": ["A", "B", "C", "D"],
                "scoring": "mlvu_multiple_choice",
                "max_new_tokens": 4,
            }
        ],
    }

    m_cfg = mod.make_experiment_config(bb_key, near_tokens=100, min_pixels=28 * 28, max_pixels=28 * 28, device="cpu", dtype="float32")
    # Compare chunked Full KV vs unit-by-unit Full KV via run_video_delayed_eval
    chunked_res = mod.run_offline_full_kv_chunked(
        backend, episode, prepared, {"source_type": "video_file"}, model_cfg=m_cfg, fps=0.5, chunk_units=2,
    )
    orig_prep_frames = mod.dqe.prepare_episode_frames
    orig_prep_video = backend.prepare_video
    try:
        mod.dqe.prepare_episode_frames = lambda *_a, **_kw: (paths, ts, {"source_type": "video_file"})
        backend.prepare_video = lambda *_a, **_kw: prepared
        unit_res = mod.run_video_delayed_eval(
            backend, episode,
            model_cfg=m_cfg,
            memory_cfg=mod.make_unmodified_protokv_config("3k"),
            mode="full_t0",
            fps=0.5,
            capture_attention=False,
        )
    finally:
        mod.dqe.prepare_episode_frames = orig_prep_frames
        backend.prepare_video = orig_prep_video

    c_rec = chunked_res["records"][0]
    u_rec = unit_res["records"][0]
    assert c_rec["prediction"] == u_rec["prediction"]
    assert abs(float(c_rec["nll"]) - float(u_rec["nll"])) < 1e-4

    # Also verify fast SWA parity vs unit-by-unit ExactMemory (near_tokens=2)
    m_cfg_swa = mod.make_experiment_config(
        bb_key, near_tokens=2, min_pixels=28 * 28, max_pixels=28 * 28, device="cpu", dtype="float32",
    )
    swa_fast = mod.run_offline_swa_fast(
        backend, episode, prepared, {"source_type": "video_file"},
        model_cfg=m_cfg_swa, near_tokens=2, mode_name="swa_3k", fps=0.5,
    )
    try:
        mod.dqe.prepare_episode_frames = lambda *_a, **_kw: (paths, ts, {"source_type": "video_file"})
        backend.prepare_video = lambda *_a, **_kw: prepared
        swa_ref = mod.run_video_delayed_eval(
            backend, episode,
            model_cfg=m_cfg_swa,
            memory_cfg=mod.ProtoKVConfig(near_tokens=1, prototypes=1, pseudo_tokens=1),
            mode="near",
            fps=0.5,
            capture_attention=False,
        )
    finally:
        mod.dqe.prepare_episode_frames = orig_prep_frames
        backend.prepare_video = orig_prep_video

    sf_rec = swa_fast["records"][0]
    sr_rec = swa_ref["records"][0]
    assert sf_rec["query_visual_context_tokens"] == 2
    assert sf_rec["prediction"] == sr_rec["prediction"]
    assert abs(float(sf_rec["nll"]) - float(sr_rec["nll"])) < 1e-4


def test_analysis_and_styled_png_rendering(tmp_path: Path) -> None:
    out_dir = tmp_path / "run_out"
    bb_dir = out_dir / "qwen2_vl_7b"
    bb_dir.mkdir(parents=True)

    rows = []
    for i in range(12):
        task = ["count", "findNeedle", "order", "plotQA"][i % 4]
        vid = f"{task}/vid_{i}.mp4"
        sid = f"mlvu-{task}-{i}"
        for mode, acc_pattern in [
            ("full_kv", i % 4 != 0),
            ("swa_3k", i % 2 == 0),
            ("protokv_3k", i % 3 != 0),
            ("protokv_3k__alt_split_log_mass", i % 2 == 1),
        ]:
            rows.append({
                "backbone": "qwen2_vl_7b",
                "mode": mode,
                "video_id": vid,
                "sample_id": sid,
                "task": task,
                "official_correct": bool(acc_pattern),
                "strict_correct": bool(acc_pattern),
                "parsed_answer": "A" if acc_pattern else "B",
                "infinipot_parsed_answer": "A" if acc_pattern else "B",
                "prediction": "A" if acc_pattern else "B",
                "nll": 0.4 if acc_pattern else 1.5,
            })

    (bb_dir / "records.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8",
    )

    summary = mod.analyze_mlvu_runs(out_dir, backbones=["qwen2_vl_7b"], n_resamples=500, seed=0)
    assert len(summary["headline_rows"]) == 4
    assert len(summary["task_rows"]) == 16
    p3 = summary["backbones"]["qwen2_vl_7b"]["modes"]["protokv_3k"]
    assert p3["overall"]["paper_table3_pct"] == 67.0
    assert p3["overall"]["anomaly_count"] == 0
    assert p3["vs_swa"] is not None
    assert p3["vs_full_kv"] is not None

    table_png = mod.render_styled_summary_table_png(summary, out_dir / "figures" / "table.png")
    task_png = mod.render_task_comparison_png(summary, out_dir / "figures" / "tasks.png")
    assert table_png.exists() and table_png.stat().st_size > 1000
    assert task_png.exists() and task_png.stat().st_size > 1000
