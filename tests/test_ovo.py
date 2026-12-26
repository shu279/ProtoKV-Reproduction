"""Unit tests for OVO-Bench pure reproduction runner."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_ovo as runner

from attention_prototype.memory import MemoryConfig


def _sample_annotations() -> list[dict]:
    rows = []
    idx = 1
    # 9 supported tasks across short, medium, and long videos
    video_specs = [
        ("v_short.mp4", 120.0),
        ("v_med.mp4", 400.0),
        ("v_long10.mp4", 700.0),
        ("v_long15.mp4", 1100.0),
    ]
    for task in runner.ALL_SUPPORTED_TASKS:
        for vid, dur in video_specs:
            t0 = min(60.0, dur - 10.0)
            rows.append({
                "id": idx,
                "video": vid,
                "task": task,
                "realtime": t0,
                "question": f"Sample question {idx} for {task}?",
                "options": ["Option zero", "Option one", "Option two", "Option three"],
                "gt": idx % 4,
                "answer": f"Option {idx % 4}",
            })
            idx += 1
    # Add an unsupported forward task to ensure it is excluded cleanly
    rows.append({
        "id": 9999,
        "video": "v_short.mp4",
        "task": "REC",
        "realtime": 30.0,
        "question": "Forward task?",
        "options": ["A", "B"],
        "gt": 0,
        "answer": "A",
    })
    return rows


def _sample_durations() -> dict[str, float]:
    return {
        "v_short.mp4": 120.0,
        "v_med.mp4": 400.0,
        "v_long10.mp4": 700.0,
        "v_long15.mp4": 1100.0,
    }


def test_load_frozen_paper_config_strict_table5() -> None:
    model_cfg, mem_cfg = runner.load_frozen_paper_config()
    assert model_cfg.model_id == runner.EXPECTED_MODEL_ID
    assert model_cfg.revision == runner.EXPECTED_MODEL_REVISION
    assert model_cfg.near_tokens == 4000
    assert mem_cfg.near_tokens == 1000
    assert mem_cfg.prototypes == 375
    assert mem_cfg.pseudo_tokens == 8
    assert mem_cfg.context_tokens == 4000
    assert mem_cfg.residual_mode == "pq_beam"
    assert mem_cfg.mass_bias_mode == "log_mass"
    assert mem_cfg.ingest_mode == "protokv"
    assert mem_cfg.maintenance_unit == "step"
    assert mem_cfg.reseed_on_merge is False
    assert mem_cfg.anchor_mode == "latest_absorbed"


def test_sink_swa_memory_retains_initial_sinks_and_recent_tokens() -> None:
    cfg = MemoryConfig(near_tokens=6, prototypes=0)
    mem = runner.SinkSWAMemory(cfg, num_layers=1, num_kv_heads=1, head_dim=4, sink_tokens=2)
    keys = torch.arange(10 * 4, dtype=torch.float32).view(1, 1, 10, 4)
    vals = keys.clone()
    pos = torch.stack([torch.arange(10), torch.zeros(10, dtype=torch.long), torch.zeros(10, dtype=torch.long)], dim=-1)
    vis = torch.ones(10, dtype=torch.bool)
    mem.append(keys, vals, pos, vis)
    out = mem.compress()
    assert out["dropped"] == 4
    assert mem.num_near == 6
    assert mem.dropped_tokens == 4
    # Must retain first 2 sink tokens [0, 1] and last 4 recent tokens [6, 7, 8, 9]
    kept_t = mem.near_positions[:, 0].tolist()
    assert kept_t == [0, 1, 6, 7, 8, 9]


def test_sink_swa_memory_zero_sink_matches_standard_swa() -> None:
    cfg = MemoryConfig(near_tokens=4, prototypes=0)
    mem = runner.SinkSWAMemory(cfg, num_layers=1, num_kv_heads=1, head_dim=2, sink_tokens=0)
    keys = torch.randn(1, 1, 7, 2)
    pos = torch.stack([torch.arange(7), torch.zeros(7, dtype=torch.long), torch.zeros(7, dtype=torch.long)], dim=-1)
    mem.append(keys, keys, pos, torch.ones(7, dtype=torch.bool))
    mem.compress()
    assert mem.near_positions[:, 0].tolist() == [3, 4, 5, 6]


def test_audit_and_manifest_builders_all_three_stages(tmp_path: Path) -> None:
    ann = _sample_annotations()
    durs = _sample_durations()
    tiers = {r["id"]: ("strict_keep" if r["task"] in ("EPM", "ASI") else "exclude") for r in ann if r["task"] in runner.BACKWARD_TASKS}

    audit = runner.audit_ovo_dataset(ann, durs, strict_audit_tiers=tiers)
    assert audit["supported_annotations"] == 36
    assert audit["backward_annotations"] == 12
    assert audit["realtime_annotations"] == 24
    sweep = {row["delay_minutes"]: row for row in audit["backward_horizon_sweep"]}
    # t0=60s: 0m -> all 4 videos (12Q), 5m (360s) -> med/long10/long15 (9Q), 10m (660s) -> long10/long15 (6Q), 15m (960s) -> long15 (3Q)
    assert sweep[0.0]["raw_questions"] == 12
    assert sweep[5.0]["raw_questions"] == 9
    assert sweep[5.0]["strict_questions"] == 6
    assert sweep[10.0]["raw_questions"] == 6
    assert sweep[15.0]["raw_questions"] == 3

    m1 = runner.build_stage1_alignment_manifest(ann, durs, tmp_path, per_task=2, seed=0, strict_audit_tiers=tiers)
    assert m1["total_questions"] == 18
    assert set(m1["task_counts"].keys()) == set(runner.ALL_SUPPORTED_TASKS)

    m2 = runner.build_stage2_table1_manifest(ann, durs, tmp_path, max_questions=None, seed=0, strict_audit_tiers=tiers)
    assert m2["total_questions"] == 36
    m2_sub = runner.build_stage2_table1_manifest(ann, durs, tmp_path, max_questions=18, seed=0, strict_audit_tiers=tiers)
    assert m2_sub["total_questions"] == 18

    m3 = runner.build_stage3_fig3_manifest(ann, durs, tmp_path, strict_audit_tiers=tiers)
    assert m3["total_questions"] == 9
    assert m3["intersections"]["0_to_5m"]["raw_questions"] == 9
    assert m3["intersections"]["0_to_5m"]["strict_questions"] == 6
    assert m3["intersections"]["0_to_10m"]["raw_questions"] == 6
    assert m3["intersections"]["0_to_15m"]["raw_questions"] == 3


def test_expand_and_analyze_and_render_visuals(tmp_path: Path) -> None:
    # Build synthetic Stage 2 and Stage 3 records to test full analysis & styled table PNG pipeline
    s2_arm = tmp_path / "stage2_table1_d0" / "official_infinipotv"
    s2_arm.mkdir(parents=True)
    s3_arm = tmp_path / "stage3_fig3_delay" / "official_infinipotv"
    s3_arm.mkdir(parents=True)

    s2_rows = []
    for i in range(12):
        vid = f"vid_{i % 4}.mp4"
        sid = f"ovo-{i}"
        s2_rows.append({
            "stage": "stage2_table1_d0",
            "arm": "official_infinipotv",
            "video_id": vid,
            "sample_id": sid,
            "task": "EPM" if i % 2 == 0 else "OCR",
            "category": "backward" if i % 2 == 0 else "realtime",
            "mode": "near",
            "eval_mode": "swa",
            "delay_seconds": 0.0,
            "official_correct": i % 2 == 0,
            "strict_correct": i % 2 == 0,
            "nll": 0.9,
            "near_pre_t0_token_frac": 1.0,
            "generation_anomaly": {"is_anomalous": False},
        })
        s2_rows.append({
            "stage": "stage2_table1_d0",
            "arm": "official_infinipotv",
            "video_id": vid,
            "sample_id": sid,
            "task": "EPM" if i % 2 == 0 else "OCR",
            "category": "backward" if i % 2 == 0 else "realtime",
            "mode": "protokv",
            "eval_mode": "protokv_log_mass",
            "delay_seconds": 0.0,
            "official_correct": i % 3 != 0,
            "strict_correct": i % 3 != 0,
            "nll": 1.1,
            "near_pre_t0_token_frac": 1.0,
            "generation_anomaly": {"is_anomalous": False},
        })
    (s2_arm / "records.jsonl").write_text("\n".join(json.dumps(r) for r in s2_rows) + "\n", encoding="utf-8")

    s3_rows = []
    for d in (0.0, 300.0):
        for i in range(8):
            vid = f"vid_{i % 4}.mp4"
            sid = f"ovo-{100 + i}"
            for em, ok in (("swa", i % 2 == 0), ("protokv_log_mass", i % 2 == 0 or (d == 300.0 and i == 1))):
                s3_rows.append({
                    "stage": "stage3_fig3_delay",
                    "arm": "official_infinipotv",
                    "video_id": vid,
                    "sample_id": sid,
                    "task": "EPM",
                    "category": "backward",
                    "mode": "near" if em == "swa" else "protokv",
                    "eval_mode": em,
                    "delay_seconds": d,
                    "official_correct": ok,
                    "strict_correct": ok,
                    "nll": 1.0,
                    "near_pre_t0_token_frac": 1.0 if d == 0.0 else 0.0,
                    "generation_anomaly": {"is_anomalous": False},
                })
    (s3_arm / "records.jsonl").write_text("\n".join(json.dumps(r) for r in s3_rows) + "\n", encoding="utf-8")

    summary = runner.analyze_output_dir(tmp_path, n_boot=500)
    assert len(summary["stage2_rows"]) == 2
    assert len(summary["stage3_rows"]) == 4
    artifacts = runner.render_ovo_visuals(summary, tmp_path)
    assert "ovo_table_png" in artifacts
    assert "ovo_fig3_delay_curves_png" in artifacts
    for key, p in artifacts.items():
        assert "/" not in key
        assert p.is_file() and p.stat().st_size > 1000
