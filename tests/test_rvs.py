"""CPU unit tests for RVS-Ego & RVS-Movie Official 3-Type
Retrospective Union reproduction runner.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_rvs as mod


def test_load_unmodified_paper_24k_configs() -> None:
    cfg_path = REPO_ROOT / "config" / "repro-baseline-24k.json"
    model_cfg, mem_cfg = mod.load_unmodified_paper_24k_configs(cfg_path)
    assert mem_cfg.near_tokens == 6000
    assert mem_cfg.prototypes == 2250
    assert mem_cfg.pseudo_tokens == 8
    assert mem_cfg.context_tokens == 24000
    assert mem_cfg.mass_bias_mode == "log_mass"
    assert mem_cfg.residual_mode == "pq_beam"
    assert mem_cfg.ingest_mode == "protokv"
    assert model_cfg.near_tokens == 24000


def test_format_rvs_prompt_legacy_vs_official() -> None:
    p_leg_bin, t_leg_bin = mod.format_rvs_prompt("Did X happen?", task="Whether Something Happened(Y/N)", prompt_style="legacy")
    p_leg_oe, t_leg_oe = mod.format_rvs_prompt("What happened before X?", task="What event order", prompt_style="legacy")
    p_off_oe, t_off_oe = mod.format_rvs_prompt("What happened before X?", task="What event order", prompt_style="official_flash_vstream")
    assert "Respond only with Yes or No" in p_leg_bin
    assert t_leg_bin == 8
    assert t_leg_oe == 64
    assert t_off_oe >= 64
    assert "What happened before X?" in p_off_oe
    assert p_off_oe != p_leg_oe


def test_build_rvs_3type_manifests_preserves_all_3_types_and_annotates_audit(tmp_path: Path) -> None:
    # Synthetic RVS-Movie dataset with all 3 retrospective types + 1 non-retrospective type
    frames_dir = tmp_path / "movienet_frames" / "tt0000001_0000_0005"
    frames_dir.mkdir(parents=True)
    frame_names = [f"shot_0001_img_{i:04d}.jpg" for i in range(1200)]
    qa_rows = [
        {
            "id": "1",
            "video_id": "tt0000001_0000_0005",
            "answer_type": "Whether Something Happened(Y/N)",
            "question": "Did the man enter the room?",
            "answer": "Yes",
            "start_time": "shot_0001_img_0000.jpg",
            "end_time": "shot_0001_img_0100.jpg",
            "gt_duration": 100,
        },
        {
            "id": "2",
            "video_id": "tt0000001_0000_0005",
            "answer_type": "Order Judging(Y/N)",
            "question": "Did A happen before B?",
            "answer": "No",
            "start_time": "shot_0001_img_0000.jpg",
            "end_time": "shot_0001_img_0150.jpg",
            "gt_duration": 150,
        },
        {
            "id": "3",
            "video_id": "tt0000001_0000_0005",
            "answer_type": "What event order",
            "question": "What happened before the man opened the door?",
            "answer": "He picked up the key.",
            "start_time": "shot_0001_img_0000.jpg",
            "end_time": "shot_0001_img_0200.jpg",
            "gt_duration": 200,
        },
        {
            "id": "4",
            "video_id": "tt0000001_0000_0005",
            "answer_type": "Scene Summary",
            "question": "Summarize the scene.",
            "answer": "A man walks around.",
            "start_time": "shot_0001_img_0000.jpg",
            "end_time": "shot_0001_img_0200.jpg",
            "gt_duration": 200,
        },
    ]
    qa_path = tmp_path / "test_qa_movienet.json"
    qa_path.write_text(json.dumps(qa_rows), encoding="utf-8")

    manifests = mod.build_rvs_3type_manifests(
        rvs_movie_qa=qa_path,
        rvs_movie_frames=tmp_path / "movienet_frames",
        rvs_movie_delays=(0.0, 300.0, 600.0, 900.0),
        rvs_movie_frame_index={"tt0000001_0000_0005": frame_names},
        prompt_style="official_flash_vstream",
    )
    mov = manifests["rvs_movie"]
    assert mov["total_questions"] == 3
    assert set(mov["task_counts"].keys()) == set(mod.RVS_RETROSPECTIVE_3TYPES)
    qs = mov["episodes"][0]["questions"]
    assert all("audit_tier" in q and "is_binary" in q for q in qs)
    assert sum(1 for q in qs if q["is_binary"]) == 2
    assert sum(1 for q in qs if not q["is_binary"]) == 1


def test_parse_flash_vstream_judge_output_variants() -> None:
    p1 = mod.parse_flash_vstream_judge_output("{'pred': 'yes', 'score': 4}")
    assert p1["judge_parse_ok"] is True
    assert p1["judge_correct"] is True
    assert p1["judge_score"] == 4

    p2 = mod.parse_flash_vstream_judge_output('Here is my answer: {"pred": "no", "score": 1}')
    assert p2["judge_parse_ok"] is True
    assert p2["judge_correct"] is False
    assert p2["judge_score"] == 1

    p3 = mod.parse_flash_vstream_judge_output("pred: yes, score: 3")
    assert p3["judge_parse_ok"] is True
    assert p3["judge_correct"] is True
    assert p3["judge_score"] == 3

    p4 = mod.parse_flash_vstream_judge_output("unparseable gibberish")
    assert p4["judge_parse_ok"] is False
    assert p4["judge_correct"] is False


def test_calibration_audit_fp_fn_rates() -> None:
    items = [
        {"judge_correct": True, "manual_correct": True},   # TP
        {"judge_correct": True, "manual_correct": True},   # TP
        {"judge_correct": True, "manual_correct": False},  # FP
        {"judge_correct": False, "manual_correct": False}, # TN
        {"judge_correct": False, "manual_correct": True},  # FN
    ]
    cal = mod.compute_calibration_audit(items)
    assert cal["n_audited"] == 5
    assert cal["tp"] == 2 and cal["fp"] == 1 and cal["tn"] == 1 and cal["fn"] == 1
    assert cal["fp_rate"] == pytest.approx(0.5)
    assert cal["fn_rate"] == pytest.approx(1 / 3)
    assert cal["precision"] == pytest.approx(2 / 3)
    assert cal["recall"] == pytest.approx(2 / 3)


def test_expand_diagnostics_completeness_and_3track_summary(tmp_path: Path) -> None:
    raw = [
        {
            "dataset": "rvs_ego",
            "video_id": "v1",
            "mode": "near",
            "sample_id": "q1",
            "task": "Whether Something Happened(Y/N)",
            "is_binary": True,
            "audit_tier": "strict_keep",
            "delay_seconds": 0.0,
            "strict_correct": True,
            "official_correct": True,
            "parsed_answer": "Yes",
            "answer_nll": 0.4,
            "near_pre_t0_share": 1.0,
        },
        {
            "dataset": "rvs_ego",
            "video_id": "v1",
            "mode": "near",
            "sample_id": "q2",
            "task": "What event order",
            "is_binary": False,
            "audit_tier": "strict_keep",
            "delay_seconds": 0.0,
            "strict_correct": False,
            "official_correct": False,
            "judge_correct": True,
            "judge_score": 4,
            "lexical_token_f1": 0.5,
            "answer_nll": 1.2,
            "near_pre_t0_share": 1.0,
        },
        {
            "dataset": "rvs_ego",
            "video_id": "v1",
            "mode": "protokv",
            "sample_id": "q1",
            "task": "Whether Something Happened(Y/N)",
            "is_binary": True,
            "audit_tier": "strict_keep",
            "delay_seconds": 0.0,
            "strict_correct": False,
            "official_correct": False,
            "parsed_answer": "No",
            "answer_nll": 0.9,
            "near_pre_t0_share": 0.5,
            "alt_mass_bias": {
                "split_log_mass": {"strict_correct": True, "official_correct": True, "parsed_answer": "Yes", "answer_nll": 0.5},
            },
        },
        {
            "dataset": "rvs_ego",
            "video_id": "v1",
            "mode": "protokv",
            "sample_id": "q2",
            "task": "What event order",
            "is_binary": False,
            "audit_tier": "strict_keep",
            "delay_seconds": 0.0,
            "strict_correct": False,
            "official_correct": False,
            "judge_correct": False,
            "judge_score": 1,
            "lexical_token_f1": 0.1,
            "answer_nll": 1.8,
            "near_pre_t0_share": 0.5,
            "alt_mass_bias": {
                "split_log_mass": {"strict_correct": False, "official_correct": False, "judge_correct": True, "judge_score": 4, "answer_nll": 1.1},
            },
        },
    ]
    exp = mod.expand_records_with_diagnostics(raw)
    assert len(exp) == 6
    modes = {r["mode"] for r in exp}
    assert modes == {"near", "protokv", "protokv_diag_split_log_mass"}

    comp = mod.verify_record_completeness(
        exp,
        expected_sample_ids=["q1", "q2"],
        expected_modes=["near", "protokv", "protokv_diag_split_log_mass"],
        expected_delays_by_mode={"near": [0.0], "protokv": [0.0], "protokv_diag_split_log_mass": [0.0]},
    )
    assert comp["ok"] is True

    near_rows = [r for r in exp if r["mode"] == "near"]
    pkv_rows = [r for r in exp if r["mode"] == "protokv"]
    st = mod.summarize_bucket_3tracks(near_rows, n_boot=200, seed=0)
    assert st["n"] == 2
    assert st["union_3type_acc"] == pytest.approx(1.0)
    assert st["binary_exact_acc"] == pytest.approx(1.0)
    assert st["open_ended_judge_acc"] == pytest.approx(1.0)
    assert st["open_ended_mean_score_0_5"] == pytest.approx(4.0)
    assert st["mean_answer_nll"] == pytest.approx(0.8)

    paired = mod.compute_paired_contrast_vs_swa(pkv_rows, near_rows, n_boot=200, seed=0)
    assert paired["n_paired"] == 2
    assert paired["delta_acc"] == pytest.approx(-1.0)

    png_path = mod.render_styled_summary_table_png(
        ["Dataset", "Method", "Acc"],
        [["RVS-EGO", "SWA 24k", "100.0%"]],
        title="Test Table",
        subtitle="Unit test",
        output_path=tmp_path / "test_table.png",
        cell_tones=[["neutral", "neutral", "gray"]],
    )
    assert png_path.exists() and png_path.stat().st_size > 1000
