"""Independent 26-case CPU regression suite for evaluation reliability guardrails.

Tests evaluation reliability failure modes using purely synthetic in-memory / tmp_path
fixtures (zero model weights, zero GPU, zero external datasets):
  (A) Tests 1-4:   expand_records_with_diagnostics & judged-mode integrity (run_rvs)
  (B) Tests 5-9:   Canonical identity_sha256 resume validation & append-only provenance
  (C) Tests 10-14: Strict aggregation completeness & anti-globbing
  (D) Tests 15-16: Strict causal map_checkpoints_to_units (delayed_query_eval.py)
  (E) Tests 17-18: Strict LLaVA verify_input_hash_parity (run_llava)
  (F) Tests 19-26: Raw/nested duplicate conflict detection, execution-plan propagation,
                   manifest validation, no mode inference, exact integer-microsecond timing
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(SRC_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from attention_prototype.delayed_query_eval import (
    map_checkpoints_to_units,
    seconds_to_microseconds,
)
import run_rvs as rvs_runner
import run_llava as llava_runner


VALID_SHA_A = "a" * 64
VALID_SHA_B = "b" * 64
VALID_SHA_C = "c" * 64
VALID_SHA_D = "d" * 64
VALID_SHA_E = "e" * 64
VALID_SHA_F = "f" * 64


def _make_open_ended_record(
    *,
    mode: str = "protokv",
    sample_id: str = "q_oe_1",
    delay_seconds: float = 0.0,
    prediction: str = "He picked up the key.",
    answer: str = "He picked up the key.",
    alt_key: str | None = "alt_mass_bias_results",
    alt_payload: dict[str, Any] | None = None,
    include_judge: bool = True,
    judge_correct: bool = True,
    judge_score: int = 5,
    lexical_f1: float = 0.95,
    degenerate_repetition: bool = False,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "dataset": "rvs_ego",
        "video_id": "v1",
        "mode": mode,
        "sample_id": sample_id,
        "task": "What event order",
        "is_binary": False,
        "audit_tier": "strict_keep",
        "delay_seconds": delay_seconds,
        "question": "What happened before opening the door?",
        "answer": answer,
        "prediction": prediction,
        "answer_nll": 0.75,
        "strict_correct": False,
        "official_correct": False,
        "near_pre_t0_share": 0.5,
        "lexical_token_f1": lexical_f1,
        "lexical_rouge_l_f1": lexical_f1,
        "lexical_exact": lexical_f1 >= 0.99,
        "token_f1": lexical_f1,
        "degenerate_repetition": degenerate_repetition,
    }
    if include_judge:
        rec.update({
            "judge_pred": "yes" if judge_correct else "no",
            "judge_score": judge_score,
            "judge_correct": judge_correct,
            "judge_parse_ok": True,
            "judge_parse_mode": "python_dict",
            "judge_raw_text": f"{{'pred': '{'yes' if judge_correct else 'no'}', 'score': {judge_score}}}",
        })
    if alt_key is not None and alt_payload is not None:
        rec[alt_key] = alt_payload
    return rec


def _make_llava_payload(
    *,
    benchmark: str = "rvs_ego_36q",
    arm: str = "swa",
    video_id: str = "vid_0",
    sample_ids: tuple[str, ...] = ("s_0",),
    delays: tuple[float, ...] = (0.0, 6.0),
    hashes: dict[str, Any] | None = None,
    identity_sha256: str | None = VALID_SHA_A,
) -> dict[str, Any]:
    if hashes is None:
        hashes = {
            "input_ids_sha256": VALID_SHA_A,
            "position_ids_sha256": VALID_SHA_B,
            "pixel_values_sha256": VALID_SHA_C,
        }
    records = []
    for sid in sample_ids:
        for d in delays:
            records.append({
                "benchmark": benchmark,
                "dataset": "rvs_ego",
                "video_id": video_id,
                "sample_id": sid,
                "task": "Order Judging(Y/N)",
                "question_type_group": "binary",
                "arm": arm,
                "mode": arm,
                "delay_seconds": float(d),
                "delay_minutes": float(d / 60.0),
                "t0_seconds": 4.0,
                "query_time_seconds": float(4.0 + d),
                "checkpoint_unit": 2,
                "checkpoint_end_seconds": 4.0,
                "raw_visual_tokens_at_checkpoint": 12,
                "query_visual_context_tokens": 8,
                "fixed_prefix_tokens": 4,
                "persistent_memory_bytes": 1024,
                "cuda_peak_allocated_bytes": None,
                "near_pre_t0_token_frac": 0.5,
                "question": "Did A happen before B?",
                "prompt": "Did A happen before B?",
                "answer": "Yes",
                "choices": ["Yes", "No"],
                "prediction": "Yes",
                "nll": 0.4,
                "official_correct": True,
                "strict_correct": True,
                "nll_choice_correct": True,
                "parsed_answer": "Yes",
                "lead_parsed_answer": "Yes",
                "anomaly": {
                    "is_severe_anomaly": False,
                    "is_format_anomaly": False,
                    "is_empty": False,
                    "has_no_valid_choice": False,
                    "is_nll_spike": False,
                },
                "alt_mass_bias_results": {},
            })
    payload: dict[str, Any] = {
        "benchmark": benchmark,
        "dataset": "rvs_ego",
        "video_id": video_id,
        "arm": arm,
        "mode": "near" if arm == "swa" else ("full_t0" if arm == "full_t0" else "protokv"),
        "fps": 0.5,
        "tokens_per_frame": 196,
        "budget_tokens": 24000,
        "effective_budget_tokens": 24000,
        "streamed_units": 6,
        "total_encode_seconds": 1.0,
        "total_memory_update_seconds": 0.2,
        "total_ingestion_seconds": 1.2,
        "prepared_metadata": dict(hashes),
        "records": records,
    }
    if identity_sha256 is not None:
        payload["identity_sha256"] = identity_sha256
    return payload


# ===========================================================================
# (A) Tests 1-4: expand_records_with_diagnostics & judged-mode integrity (run_rvs)
# ===========================================================================

def test_01_expand_alt_mass_bias_results_does_not_inherit_judge_or_lexical_fields() -> None:
    base = _make_open_ended_record(
        prediction="He picked up the key.",
        answer="He picked up the key.",
        alt_key="alt_mass_bias_results",
        alt_payload={
            "split_log_mass": {
                "prediction": "Completely unrelated giraffe swimming in ocean.",
                "answer_nll": 2.4,
                "strict_correct": False,
                "official_correct": False,
            },
            "zero": {
                "prediction": "error error error error error error error error error error",
                "answer_nll": 3.1,
                "strict_correct": False,
                "official_correct": False,
            },
        },
        include_judge=True,
        judge_correct=True,
        judge_score=5,
        lexical_f1=1.0,
        degenerate_repetition=False,
    )

    expanded = rvs_runner.expand_records_with_diagnostics([base])
    by_mode = {r["mode"]: r for r in expanded}
    assert set(by_mode.keys()) == {"protokv", "protokv_diag_split_log_mass", "protokv_diag_zero"}

    # Base retains its valid judge & lexical scores.
    assert by_mode["protokv"]["judge_correct"] is True
    assert by_mode["protokv"]["judge_score"] == 5

    for diag_mode in ("protokv_diag_split_log_mass", "protokv_diag_zero"):
        row = by_mode[diag_mode]
        for jkey in ("judge_correct", "judge_score", "judge_pred", "judge_parse_ok", "judge_parse_mode", "judge_raw_text"):
            assert row.get(jkey) is None, f"{diag_mode} leaked base field {jkey}={row.get(jkey)!r}"
        # Must NOT inherit base's lexical_f1=1.0 / token_f1=1.0 / lexical_exact=True.
        assert row.get("lexical_exact") is False
        assert float(row.get("lexical_token_f1", 1.0)) < 0.25
        if "token_f1" in row:
            assert float(row["token_f1"]) < 0.25

    assert by_mode["protokv_diag_zero"]["degenerate_repetition"] is True


def test_02_expand_legacy_alt_mass_bias_strips_stale_fields_and_recomputes_lexical() -> None:
    base = _make_open_ended_record(
        prediction="bad bad bad bad bad bad bad bad bad bad",
        answer="He picked up the key.",
        alt_key="alt_mass_bias",
        alt_payload={
            "split_log_mass": {
                "prediction": "He picked up the key.",
                "answer_nll": 0.35,
                "strict_correct": False,
                "official_correct": False,
            },
        },
        include_judge=True,
        judge_correct=False,
        judge_score=0,
        lexical_f1=0.0,
        degenerate_repetition=True,
    )

    expanded = rvs_runner.expand_records_with_diagnostics([base])
    diag = [r for r in expanded if r["mode"] == "protokv_diag_split_log_mass"][0]

    for jkey in ("judge_correct", "judge_score", "judge_pred", "judge_parse_ok", "judge_parse_mode", "judge_raw_text"):
        assert diag.get(jkey) is None, f"Legacy alt_mass_bias leaked {jkey}={diag.get(jkey)!r}"
    assert diag["lexical_token_f1"] == pytest.approx(1.0)
    assert diag["lexical_rouge_l_f1"] == pytest.approx(1.0)
    assert diag["lexical_exact"] is True
    assert diag["degenerate_repetition"] is False
    if "token_f1" in diag:
        assert diag["token_f1"] == pytest.approx(1.0)


def test_03_expand_records_with_diagnostics_is_idempotent() -> None:
    base = _make_open_ended_record(
        alt_key="alt_mass_bias_results",
        alt_payload={
            "split_log_mass": {"prediction": "He took the key.", "answer_nll": 0.6, "strict_correct": False, "official_correct": False},
            "zero": {"prediction": "Nothing.", "answer_nll": 1.8, "strict_correct": False, "official_correct": False},
        },
    )

    exp1 = rvs_runner.expand_records_with_diagnostics([base])
    exp2 = rvs_runner.expand_records_with_diagnostics(exp1)
    assert len(exp1) == 3
    assert len(exp2) == 3
    keys = [(r["mode"], float(r["delay_seconds"]), r["sample_id"]) for r in exp2]
    assert len(keys) == len(set(keys))

    # Also test mixed already-expanded input where base still carries alt_mass_bias alongside an existing diag row.
    pre_expanded_diag = dict(exp1[1])
    mixed = rvs_runner.expand_records_with_diagnostics([base, pre_expanded_diag])
    mixed_keys = [(r["mode"], float(r["delay_seconds"]), r["sample_id"]) for r in mixed]
    assert len(mixed_keys) == len(set(mixed_keys)) == 3


def test_04_partially_judged_preserves_valid_and_rejects_unjudged_in_judged_mode() -> None:
    base = _make_open_ended_record(
        alt_key="alt_mass_bias_results",
        alt_payload={
            "split_log_mass": {
                "prediction": "He picked up a red box.",
                "answer_nll": 1.1,
                "strict_correct": False,
                "official_correct": False,
            },
            "zero": {
                "prediction": "He opened the window.",
                "answer_nll": 1.5,
                "strict_correct": False,
                "official_correct": False,
                "judge_pred": "no",
                "judge_score": 1,
                "judge_correct": False,
                "judge_parse_ok": True,
            },
        },
        include_judge=True,
        judge_correct=True,
        judge_score=4,
    )

    expanded = rvs_runner.expand_records_with_diagnostics([base])
    by_mode = {r["mode"]: r for r in expanded}

    assert by_mode["protokv"]["judge_correct"] is True
    assert by_mode["protokv"]["judge_score"] == 4
    assert by_mode["protokv_diag_zero"]["judge_correct"] is False
    assert by_mode["protokv_diag_zero"]["judge_score"] == 1
    assert by_mode["protokv_diag_split_log_mass"].get("judge_correct") is None

    # In judged mode (default), unjudged open-ended rows must NEVER silently coerce to False or lexical fallback.
    with pytest.raises(ValueError, match="(?i)unjudged|judge_correct"):
        rvs_runner.compute_unified_correctness(by_mode["protokv_diag_split_log_mass"])

    with pytest.raises(ValueError, match="(?i)unjudged|judge_correct"):
        rvs_runner.summarize_bucket_3tracks(
            [by_mode["protokv"], by_mode["protokv_diag_split_log_mass"]],
            n_boot=50,
            seed=0,
        )


# ===========================================================================
# (B) Tests 5-9: Canonical identity_sha256 resume validation & provenance
# ===========================================================================

def _base_identity_kwargs(tmp_path: Path) -> dict[str, Any]:
    manifest = {
        "dataset": "rvs_ego",
        "prompt_style": "official_flash_vstream",
        "episodes": [
            {
                "video_id": "v1",
                "questions": [
                    {
                        "sample_id": "q1",
                        "t0_seconds": 10.0,
                        "delays_seconds": [0.0, 600.0],
                        "prompt": "What happened?",
                        "answer": "Yes",
                        "scoring": "binary_yes_no",
                        "max_new_tokens": 128,
                    },
                ],
            },
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    return {
        "runner": "run_rvs",
        "mode": "protokv",
        "manifest_path_or_dict": mpath,
        "episodes": manifest["episodes"],
        "delays": [0.0, 600.0],
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "model_revision": "cc594898137f460bfe9f0759e9844b3ce807cfb5",
        "memory_config": {"near_tokens": 6000, "prototypes": 2250, "pseudo_tokens": 8, "mass_bias_mode": "log_mass"},
        "seed": 0,
        "fps": 0.5,
        "preprocessing_mode": "constant_fps_uncapped",
        "resolution": {"min_pixels": 100352, "max_pixels": 100352},
        "budget_tokens": 24000,
        "prompt_style": "official_flash_vstream",
        "base_max_new_tokens": 16,
        "effective_max_new_tokens": 128,
        "alt_mass_bias_modes": ["split_log_mass", "zero"],
        "code_version": {"delayed_query_eval.py": VALID_SHA_A, "protokv.py": VALID_SHA_B},
    }


def test_05_same_config_resume_reuses_checkpoint_cleanly(tmp_path: Path) -> None:
    from attention_prototype import checkpoint_guardrails as cg

    kw = _base_identity_kwargs(tmp_path)
    spec, digest = cg.compute_run_identity(**kw)
    assert len(digest) == 64

    ckpt_path = tmp_path / "checkpoints" / "protokv__v1.json"
    payload = {"video_id": "v1", "mode": "protokv", "records": [{"sample_id": "q1", "delay_seconds": 0.0}]}
    cg.write_checkpoint_atomic(ckpt_path, payload, identity_sha256=digest, identity_spec=spec)

    # Recompute identity with identical config and validate resume.
    _, digest2 = cg.compute_run_identity(**kw)
    assert digest2 == digest
    reused = cg.validate_checkpoint_for_resume(ckpt_path, digest2, expected_video_id="v1", expected_mode="protokv")
    assert reused is not None
    assert reused["identity_sha256"] == digest
    assert reused["records"] == payload["records"]


def test_06_changed_config_fields_fail_loudly_on_resume(tmp_path: Path) -> None:
    from attention_prototype import checkpoint_guardrails as cg

    base_kw = _base_identity_kwargs(tmp_path)
    spec, base_digest = cg.compute_run_identity(**base_kw)
    ckpt_path = tmp_path / "protokv__v1.json"
    cg.write_checkpoint_atomic(
        ckpt_path,
        {"video_id": "v1", "mode": "protokv", "records": []},
        identity_sha256=base_digest,
        identity_spec=spec,
    )

    alt_manifest = tmp_path / "manifest_v2.json"
    alt_manifest.write_text(json.dumps({"dataset": "rvs_ego", "episodes": base_kw["episodes"], "extra": 1}), encoding="utf-8")

    mutations: list[tuple[str, dict[str, Any]]] = [
        ("fps", {"fps": 1.0}),
        ("effective_max_new_tokens", {"effective_max_new_tokens": 64}),
        ("base_max_new_tokens", {"base_max_new_tokens": 32}),
        ("alt_mass_bias_modes", {"alt_mass_bias_modes": ["zero"]}),
        ("delays", {"delays": [0.0, 300.0, 600.0]}),
        ("preprocessing_mode", {"preprocessing_mode": "infinipot_49920"}),
        ("manifest_sha256", {"manifest_path_or_dict": alt_manifest}),
        ("memory_config", {"memory_config": {**base_kw["memory_config"], "decay_rate": 0.10}}),
        ("model_revision", {"model_revision": "deadbeef1234567890"}),
        ("code_version", {"code_version": {"delayed_query_eval.py": VALID_SHA_C, "protokv.py": VALID_SHA_B}}),
    ]

    for label, patch in mutations:
        mutated_kw = {**base_kw, **patch}
        _, mutated_digest = cg.compute_run_identity(**mutated_kw)
        assert mutated_digest != base_digest, f"Changing {label} failed to change identity_sha256"
        with pytest.raises(ValueError, match="(?i)mismatch|identity_sha256"):
            cg.validate_checkpoint_for_resume(ckpt_path, mutated_digest)


def test_07_corrupt_json_checkpoint_refuses_silent_reuse(tmp_path: Path) -> None:
    from attention_prototype import checkpoint_guardrails as cg

    bad_json = tmp_path / "corrupt.json"
    bad_json.write_text('{"video_id": "v1", "records": [', encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)corrupt|json|invalid"):
        cg.validate_checkpoint_for_resume(bad_json, VALID_SHA_A)

    non_dict = tmp_path / "list.json"
    non_dict.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)corrupt|object|dict"):
        cg.validate_checkpoint_for_resume(non_dict, VALID_SHA_A)


def test_08_legacy_checkpoint_without_identity_sha256_is_rejected(tmp_path: Path) -> None:
    from attention_prototype import checkpoint_guardrails as cg

    legacy_ckpt = tmp_path / "legacy.json"
    legacy_ckpt.write_text(
        json.dumps({"video_id": "v1", "mode": "protokv", "records": [{"sample_id": "q1"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="(?i)legacy|missing|identity_sha256"):
        cg.validate_checkpoint_for_resume(legacy_ckpt, VALID_SHA_A)


def test_09_rvs_max_new_tokens_distinct_and_append_only_provenance(tmp_path: Path) -> None:
    from attention_prototype import checkpoint_guardrails as cg

    episodes = [
        {
            "video_id": "v1",
            "questions": [
                {"sample_id": "q1", "max_new_tokens": 128},
                {"sample_id": "q2", "max_new_tokens": 128},
            ],
        },
    ]
    tok_meta = cg.compute_effective_max_new_tokens(episodes, base_default=16, override=None)
    assert tok_meta["base_default_max_new_tokens"] == 16
    assert tok_meta["effective_max_new_tokens_values"] == [128]
    assert tok_meta["effective_max_new_tokens_max"] == 128
    assert tok_meta["override_max_new_tokens"] is None

    # Verify append-only provenance preserves prior launches instead of overwriting.
    prov_path = tmp_path / "run_provenance.json"
    h1 = cg.append_launch_provenance(
        prov_path,
        {
            "launch_tag": "launch_1",
            "identity_sha256": VALID_SHA_A,
            **tok_meta,
        },
    )
    h2 = cg.append_launch_provenance(
        prov_path,
        {
            "launch_tag": "launch_2",
            "identity_sha256": VALID_SHA_B,
            **tok_meta,
        },
    )
    assert len(h1) == 1
    assert len(h2) == 2
    assert [e["launch_tag"] for e in h2] == ["launch_1", "launch_2"]
    assert [e["launch_index"] for e in h2] == [0, 1]
    saved = json.loads(prov_path.read_text(encoding="utf-8"))
    assert len(saved["launch_history"]) == 2
    assert saved["base_default_max_new_tokens"] == 16
    assert saved["effective_max_new_tokens_max"] == 128


# ===========================================================================
# (C) Tests 10-14: Strict aggregation completeness & anti-globbing
# ===========================================================================

def test_10_strict_aggregation_missing_one_question_raises() -> None:
    from attention_prototype import checkpoint_guardrails as cg

    expected = {("swa", 0.0, "q1"), ("swa", 0.0, "q2")}
    partial = [{"mode": "swa", "delay_seconds": 0.0, "sample_id": "q1"}]
    with pytest.raises(ValueError, match="(?i)missing|incomplete"):
        cg.verify_plan_completeness(partial, expected, strict=True)

    # Also verify run_llava.aggregate_benchmark_records raises loudly on missing sample_id.
    p = _make_llava_payload(arm="swa", video_id="v0", sample_ids=("q1",), delays=(0.0,))
    with pytest.raises((ValueError, RuntimeError), match="(?i)missing|incomplete"):
        llava_runner.aggregate_benchmark_records(
            "rvs_ego_36q",
            p["records"],
            expected_sample_ids={"q1", "q2"},
            n_boot=20,
            n_perm=20,
        )

    # Also verify run_rvs.verify_record_completeness raises when strict=True.
    with pytest.raises(ValueError, match="(?i)missing|incomplete"):
        rvs_runner.verify_record_completeness(
            partial,
            expected_sample_ids=["q1", "q2"],
            expected_modes=["swa"],
            expected_delays_by_mode={"swa": [0.0]},
            strict=True,
        )


def test_11_strict_aggregation_missing_entire_arm_raises(tmp_path: Path) -> None:
    from attention_prototype import checkpoint_guardrails as cg

    expected = {("swa", 0.0, "q1"), ("protokv_full", 0.0, "q1")}
    only_swa = [{"mode": "swa", "delay_seconds": 0.0, "sample_id": "q1"}]
    with pytest.raises(ValueError, match="(?i)missing|arm|mode"):
        cg.verify_plan_completeness(only_swa, expected, strict=True)

    # Verify run_llava.aggregate_study raises when an expected arm directory is missing.
    manifest = {
        "episodes": [
            {
                "video_id": "vid_0",
                "questions": [{"sample_id": "s_0", "delays_seconds": [0.0]}],
            },
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    swa_dir = tmp_path / "raw" / "rvs_ego_36q" / "swa"
    swa_dir.mkdir(parents=True)
    (swa_dir / "vid_0.json").write_text(
        json.dumps(_make_llava_payload(arm="swa", video_id="vid_0", sample_ids=("s_0",), delays=(0.0,))),
        encoding="utf-8",
    )
    with pytest.raises((ValueError, RuntimeError, FileNotFoundError), match="(?i)missing|arm|incomplete"):
        llava_runner.aggregate_study(
            tmp_path,
            benchmarks=["rvs_ego_36q"],
            manifests={"rvs_ego_36q": mpath},
            expected_arms={"rvs_ego_36q": ["swa", "protokv_full"]},
            n_boot=20,
            n_perm=20,
        )


def test_12_strict_aggregation_duplicate_row_raises() -> None:
    from attention_prototype import checkpoint_guardrails as cg

    expected = {("swa", 0.0, "q1")}
    dups = [
        {"mode": "swa", "delay_seconds": 0.0, "sample_id": "q1"},
        {"mode": "swa", "delay_seconds": 0.0, "sample_id": "q1"},
    ]
    with pytest.raises(ValueError, match="(?i)duplicate"):
        cg.verify_plan_completeness(dups, expected, strict=True)

    with pytest.raises(ValueError, match="(?i)duplicate"):
        rvs_runner.verify_record_completeness(
            dups,
            expected_sample_ids=["q1"],
            expected_modes=["swa"],
            expected_delays_by_mode={"swa": [0.0]},
            strict=True,
        )


def test_13_llava_aggregate_study_rejects_unexpected_stale_json(tmp_path: Path) -> None:
    manifest = {
        "episodes": [
            {
                "video_id": "vid_0",
                "questions": [{"sample_id": "s_0", "delays_seconds": [0.0, 6.0]}],
            },
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    for arm in ("swa", "protokv_full"):
        arm_dir = tmp_path / "raw" / "rvs_ego_36q" / arm
        arm_dir.mkdir(parents=True)
        (arm_dir / "vid_0.json").write_text(
            json.dumps(_make_llava_payload(arm=arm, video_id="vid_0", sample_ids=("s_0",), delays=(0.0, 6.0))),
            encoding="utf-8",
        )

    # Plant an unexpected stale JSON file in raw/rvs_ego_36q/swa/.
    stale_file = tmp_path / "raw" / "rvs_ego_36q" / "swa" / "stale_vid_999.json"
    stale_file.write_text(
        json.dumps(_make_llava_payload(arm="swa", video_id="stale_vid_999", sample_ids=("s_999",), delays=(0.0, 6.0))),
        encoding="utf-8",
    )

    with pytest.raises((ValueError, RuntimeError), match="(?i)unexpected|stale|extra"):
        llava_runner.aggregate_study(
            tmp_path,
            benchmarks=["rvs_ego_36q"],
            manifests={"rvs_ego_36q": mpath},
            expected_arms={"rvs_ego_36q": ["swa", "protokv_full"]},
            n_boot=20,
            n_perm=20,
        )


def test_14_plan_completeness_handles_subsets_heterogeneous_delays_full_t0_and_diagnostics() -> None:
    from attention_prototype import checkpoint_guardrails as cg

    episodes = [
        {
            "video_id": "v1",
            "questions": [
                {"sample_id": "ovo_1", "delays_seconds": [0.0, 300.0, 600.0]},
                {"sample_id": "ovo_2", "delays_seconds": [0.0, 300.0]},  # Heterogeneous OVO delay!
            ],
        },
        {
            "video_id": "v2",
            "questions": [
                {"sample_id": "ovo_3", "delays_seconds": [0.0, 300.0]},
            ],
        },
        {
            "video_id": "v3_excluded_by_max_videos",
            "questions": [
                {"sample_id": "ovo_4", "delays_seconds": [0.0, 300.0]},
            ],
        },
    ]

    expected = cg.build_expected_plan(
        episodes,
        modes=["full_t0", "near", "protokv"],
        delays_override=[0.0, 300.0, 600.0],
        zero_delay_only_modes=("full_t0",),
        diagnostic_modes_by_base={"protokv": ("protokv_diag_split_log_mass", "protokv_diag_zero")},
        max_videos=2,
    )

    # Check exact expected counts:
    # full_t0: 3 questions x 1 delay (0.0) = 3
    # near, protokv, diag_split, diag_zero: each has (ovo_1: 3 delays, ovo_2: 2 delays, ovo_3: 2 delays) = 7
    assert len(expected) == 3 + 4 * 7

    records = [
        {"mode": mode, "delay_seconds": delay, "sample_id": sid}
        for (mode, delay, sid) in sorted(expected)
    ]
    report = cg.verify_plan_completeness(records, expected, strict=True)
    assert report["ok"] is True
    assert report["missing_count"] == 0
    assert report["extra_count"] == 0
    assert report["duplicate_count"] == 0


# ===========================================================================
# (D) Tests 15-16: Strict causal map_checkpoints_to_units
# ===========================================================================

def test_15_map_checkpoints_to_units_rejects_non_causal_future_frame() -> None:
    # 0.5 fps, temporal_patch_size=2 -> Unit 0 spans frames [0.0s, 2.0s] (unit_end=2.0s).
    # A query at tq=1.0s MUST NOT select unit 0 because frame 1 at 2.0s is in the future!
    prepared = SimpleNamespace(
        units=2,
        metadata={"sampled_timestamps_seconds": [0.0, 2.0, 4.0, 6.0]},
    )
    questions = [{"sample_id": "q_early", "t0_seconds": 1.0, "delays_seconds": [0.0]}]

    with pytest.raises(ValueError, match="(?i)causal|no causal unit"):
        map_checkpoints_to_units(prepared, questions, temporal_patch_size=2)


def test_16_map_checkpoints_to_units_exact_boundaries_and_no_dropped_questions() -> None:
    # Case 1: tq == 0.0 with single-frame unit [0.0] (both patch=1 and patch=2 padded).
    prep_single = SimpleNamespace(units=1, metadata={"sampled_timestamps_seconds": [0.0]})
    for patch in (1, 2):
        sched, ends = map_checkpoints_to_units(
            prep_single,
            [{"sample_id": "q0", "t0_seconds": 0.0, "delays_seconds": [0.0]}],
            temporal_patch_size=patch,
        )
        assert ends == [0.0]
        assert list(sched.keys()) == [0]
        assert len(sched[0]) == 1

    # Case 2: [0.0, 2.0] and [4.0, 6.0] units with exact boundary timestamps 2.0, 3.999, 6.0.
    prep_multi = SimpleNamespace(units=2, metadata={"sampled_timestamps_seconds": [0.0, 2.0, 4.0, 6.0]})
    qs = [
        {"sample_id": "q_exact_2", "t0_seconds": 2.0, "delays_seconds": [0.0]},
        {"sample_id": "q_before_4", "t0_seconds": 3.999, "delays_seconds": [0.0]},
        {"sample_id": "q_exact_6", "t0_seconds": 2.0, "delays_seconds": [4.0]},
    ]
    sched, ends = map_checkpoints_to_units(prep_multi, qs, temporal_patch_size=2)
    assert ends == [2.0, 6.0]

    assigned = {q["sample_id"]: u for u, items in sched.items() for (q, _d, _tq) in items}
    assert assigned == {"q_exact_2": 0, "q_before_4": 0, "q_exact_6": 1}
    total_scheduled = sum(len(items) for items in sched.values())
    assert total_scheduled == len(qs)
    for u, items in sched.items():
        for _q, _d, tq in items:
            assert ends[u] <= tq + 1e-6


# ===========================================================================
# (E) Tests 17-18: Strict LLaVA verify_input_hash_parity (run_llava)
# ===========================================================================

def test_17_verify_input_hash_parity_fails_loudly_on_invalid_cases() -> None:
    good_swa_v1 = _make_llava_payload(arm="swa", video_id="v1")
    good_pkv_v1 = _make_llava_payload(arm="protokv_full", video_id="v1")
    good_swa_v2 = _make_llava_payload(arm="swa", video_id="v2")

    # 1. Empty payload map
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity({})

    # 2. Only full_t0 (zero non-full_t0 arms)
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity({"full_t0": [_make_llava_payload(arm="full_t0", video_id="v1")]})

    # 3. Missing expected arm
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity(
            {"swa": [good_swa_v1]},
            expected_arms=["swa", "protokv_full"],
            expected_video_ids=["v1"],
        )

    # 4. Missing video on one arm
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity(
            {"swa": [good_swa_v1, good_swa_v2], "protokv_full": [good_pkv_v1]},
            expected_arms=["swa", "protokv_full"],
            expected_video_ids=["v1", "v2"],
        )

    # 5. Duplicate video in one arm
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity(
            {"swa": [good_swa_v1, good_swa_v1], "protokv_full": [good_pkv_v1]},
        )

    # 6. Missing hash key
    missing_key_hashes = {"input_ids_sha256": VALID_SHA_A, "position_ids_sha256": VALID_SHA_B}
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity({
            "swa": [_make_llava_payload(arm="swa", video_id="v1", hashes=missing_key_hashes)],
            "protokv_full": [_make_llava_payload(arm="protokv_full", video_id="v1", hashes=missing_key_hashes)],
        })

    # 7. Empty string hashes on both arms
    empty_hashes = {"input_ids_sha256": "", "position_ids_sha256": "", "pixel_values_sha256": ""}
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity({
            "swa": [_make_llava_payload(arm="swa", video_id="v1", hashes=empty_hashes)],
            "protokv_full": [_make_llava_payload(arm="protokv_full", video_id="v1", hashes=empty_hashes)],
        })

    # 8. Both-None hashes on both arms
    none_hashes = {"input_ids_sha256": None, "position_ids_sha256": None, "pixel_values_sha256": None}
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity({
            "swa": [_make_llava_payload(arm="swa", video_id="v1", hashes=none_hashes)],
            "protokv_full": [_make_llava_payload(arm="protokv_full", video_id="v1", hashes=none_hashes)],
        })

    # 9. Hash mismatch between arms
    mismatched_hashes = {
        "input_ids_sha256": VALID_SHA_A,
        "position_ids_sha256": VALID_SHA_B,
        "pixel_values_sha256": VALID_SHA_D,
    }
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity({
            "swa": [good_swa_v1],
            "protokv_full": [_make_llava_payload(arm="protokv_full", video_id="v1", hashes=mismatched_hashes)],
        })


def test_18_verify_input_hash_parity_passes_only_complete_valid_and_audits_full_t0_separately() -> None:
    full_t0_hashes = {
        "input_ids_sha256": VALID_SHA_D,
        "position_ids_sha256": VALID_SHA_E,
        "pixel_values_sha256": VALID_SHA_F,
    }
    payloads = {
        "swa": [
            _make_llava_payload(arm="swa", video_id="v1"),
            _make_llava_payload(arm="swa", video_id="v2"),
        ],
        "protokv_full": [
            _make_llava_payload(arm="protokv_full", video_id="v1"),
            _make_llava_payload(arm="protokv_full", video_id="v2"),
        ],
        "full_t0": [
            _make_llava_payload(arm="full_t0", video_id="v1", delays=(0.0,), hashes=full_t0_hashes),
            _make_llava_payload(arm="full_t0", video_id="v2", delays=(0.0,), hashes=full_t0_hashes),
        ],
    }

    audit = llava_runner.verify_input_hash_parity(
        payloads,
        expected_arms=["swa", "protokv_full", "full_t0"],
        expected_video_ids=["v1", "v2"],
    )
    assert audit["all_match"] is True
    assert audit["checked_videos"] == 2
    assert audit["mismatches"] == []
    assert audit["full_t0_audit"]["present"] is True
    assert audit["full_t0_audit"]["checked_videos"] == 2
    assert audit["full_t0_audit"]["valid_hashes"] is True

    # Invalid full_t0 (missing video or invalid hash) must fail loudly!
    bad_full_t0 = {
        **payloads,
        "full_t0": [_make_llava_payload(arm="full_t0", video_id="v1", delays=(0.0,), hashes=full_t0_hashes)],
    }
    with pytest.raises(ValueError):
        llava_runner.verify_input_hash_parity(
            bad_full_t0,
            expected_arms=["swa", "protokv_full", "full_t0"],
            expected_video_ids=["v1", "v2"],
        )


# ===========================================================================
# (F) Tests 19-26: Raw/nested duplicate conflict detection, execution-plan
#     propagation, manifest validation, no mode inference, exact microsecond timing
# ===========================================================================

def _make_rvs_manifest_and_rows(
    tmp_path: Path,
    *,
    modes: tuple[str, ...] = ("near", "protokv"),
    delays: tuple[float, ...] = (0.0, 1800.0),
) -> tuple[Path, list[dict[str, Any]]]:
    questions = [
        {"sample_id": sid, "t0_seconds": 5.0, "delays_seconds": list(delays)}
        for sid in ("s1", "s2")
    ]
    manifest_obj = {
        "dataset": "rvs_ego",
        "delays_seconds": list(delays),
        "episodes": [{"video_id": "v1", "questions": questions}],
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest_obj), encoding="utf-8")
    rows = [
        {
            "dataset": "rvs_ego",
            "video_id": "v1",
            "sample_id": q["sample_id"],
            "mode": mode,
            "delay_seconds": d,
            "task": "Order Judging(Y/N)",
            "is_binary": True,
            "audit_tier": "strict_keep",
            "strict_correct": True,
            "official_correct": True,
            "parsed_answer": "Yes",
            "prediction": "Yes",
            "answer": "Yes",
            "answer_nll": 0.1,
            "near_pre_t0_share": 0.5,
        }
        for mode in modes
        for d in delays
        for q in questions
    ]
    return manifest_path, rows


@pytest.mark.parametrize("position", ["first", "last"])
def test_19_rvs_conflicting_raw_duplicates_hard_stop_in_both_orders(tmp_path: Path, position: str) -> None:
    man_path, rows = _make_rvs_manifest_and_rows(tmp_path)
    conflict = dict(
        rows[-1],
        strict_correct=False,
        official_correct=False,
        parsed_answer="No",
        prediction="No",
        answer_nll=2.0,
    )
    rows.insert(0 if position == "first" else len(rows), conflict)
    rec_path = tmp_path / "judged_records.jsonl"
    rec_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    out_dir = tmp_path / f"out_{position}"
    args = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={rec_path}:{man_path}",
        "--expected-modes", "near", "protokv",
        "--output-dir", str(out_dir),
        "--n-boot", "20",
    ])
    with pytest.raises(ValueError) as exc_info:
        rvs_runner.cmd_analyze(args)
    msg = str(exc_info.value).lower()
    assert "duplicate" in msg and "conflict" in msg
    assert not (out_dir / "summary.json").exists()

    # Also verify conflicting duplicates on diagnostic rows hard-stop before expansion.
    diag_a = dict(rows[1], mode="protokv_diag_zero", prediction="Yes", strict_correct=True, official_correct=True, answer_nll=0.2)
    diag_b = dict(diag_a, prediction="No", strict_correct=False, official_correct=False, answer_nll=1.9)
    with pytest.raises(ValueError) as exc_diag:
        rvs_runner.expand_records_with_diagnostics([diag_a, diag_b])
    msg_d = str(exc_diag.value).lower()
    assert "duplicate" in msg_d and "conflict" in msg_d


def test_20_rvs_identical_raw_duplicates_preserved_and_rejected_strictly(tmp_path: Path) -> None:
    man_path, rows = _make_rvs_manifest_and_rows(tmp_path)
    rows.append(dict(rows[-1]))  # 9 rows instead of 8 (identical duplicate)

    expanded = rvs_runner.expand_records_with_diagnostics(rows)
    assert len(expanded) == 9  # NEVER silently dropped!

    report = rvs_runner.verify_record_completeness(
        expanded,
        expected_sample_ids=["s1", "s2"],
        expected_modes=["near", "protokv"],
        expected_delays_by_mode={"near": [0.0, 1800.0], "protokv": [0.0, 1800.0]},
        strict=False,
    )
    assert report["ok"] is False
    assert report["duplicate_count"] == 1
    assert report["actual_count"] == 9
    assert report["expected_count"] == 8

    rec_path = tmp_path / "records.jsonl"
    rec_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out_dir = tmp_path / "out_dup"
    args = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={rec_path}:{man_path}",
        "--output-dir", str(out_dir),
        "--n-boot", "20",
    ])
    with pytest.raises(ValueError, match="(?i)duplicate"):
        rvs_runner.cmd_analyze(args)
    assert not (out_dir / "summary.json").exists()


def test_21_nested_vs_expanded_diagnostic_contradiction_rejected_while_post_judge_allowed() -> None:
    base = _make_open_ended_record(
        alt_key="alt_mass_bias_results",
        alt_payload={
            "split_log_mass": {
                "prediction": "Clouds drifted.",
                "answer_nll": 2.5,
                "strict_correct": False,
                "official_correct": False,
            },
        },
    )
    exp = rvs_runner.expand_records_with_diagnostics([base])
    diag_row = [r for r in exp if r["mode"] == "protokv_diag_split_log_mass"][0]

    # Legitimate post-judge open-ended fields on preexisting top-level diag row must be accepted cleanly.
    judged_diag = dict(
        diag_row,
        judge_pred="yes",
        judge_score=4,
        judge_correct=True,
        judge_parse_ok=True,
        judge_parse_mode="python_dict",
        judge_raw_text="{'pred': 'yes', 'score': 4}",
    )
    mixed_ok = rvs_runner.expand_records_with_diagnostics([base, judged_diag])
    assert len(mixed_ok) == 2
    assert {r["mode"] for r in mixed_ok} == {"protokv", "protokv_diag_split_log_mass"}

    # Contradictory prediction between nested alt and preexisting top-level diag row must raise ValueError.
    bad_pred_diag = dict(judged_diag, prediction="A car drove away.")
    with pytest.raises(ValueError, match="(?i)conflict"):
        rvs_runner.expand_records_with_diagnostics([base, bad_pred_diag])

    # Contradictory NLL must also raise ValueError.
    bad_nll_diag = dict(judged_diag, answer_nll=0.1)
    with pytest.raises(ValueError, match="(?i)conflict"):
        rvs_runner.expand_records_with_diagnostics([base, bad_nll_diag])

    # Binary row with contradictory official_correct/strict_correct must raise ValueError.
    bin_base = {
        "dataset": "rvs_ego",
        "video_id": "v1",
        "sample_id": "q_bin",
        "mode": "protokv",
        "delay_seconds": 0.0,
        "task": "Order Judging(Y/N)",
        "is_binary": True,
        "answer": "Yes",
        "prediction": "Yes",
        "strict_correct": True,
        "official_correct": True,
        "answer_nll": 0.2,
        "alt_mass_bias": {
            "zero": {
                "prediction": "No",
                "answer_nll": 1.1,
                "strict_correct": False,
                "official_correct": False,
            },
        },
    }
    bad_bin_diag = {
        **{k: v for k, v in bin_base.items() if k != "alt_mass_bias"},
        "mode": "protokv_diag_zero",
        "prediction": "No",
        "answer_nll": 1.1,
        "strict_correct": True,
        "official_correct": True,
    }
    with pytest.raises(ValueError, match="(?i)conflict"):
        rvs_runner.expand_records_with_diagnostics([bin_base, bad_bin_diag])


def test_22_cmd_judge_propagates_execution_plan_to_separate_output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from attention_prototype import checkpoint_guardrails as cg

    run_dir = tmp_path / "run_stage2"
    judge_dir = tmp_path / "judged_stage2"
    analysis_dir = tmp_path / "analysis_stage2"
    run_dir.mkdir(parents=True)

    man_path, rows = _make_rvs_manifest_and_rows(tmp_path, modes=("near", "protokv"))
    # Add nested diagnostic on protokv rows and an open-ended question to exercise judging too.
    man_obj = json.loads(man_path.read_text(encoding="utf-8"))
    man_obj["episodes"][0]["questions"].append({
        "sample_id": "s_oe",
        "t0_seconds": 5.0,
        "delays_seconds": [0.0, 1800.0],
    })
    man_path.write_text(json.dumps(man_obj), encoding="utf-8")
    for mode in ("near", "protokv"):
        for d in (0.0, 1800.0):
            rec = _make_open_ended_record(
                mode=mode,
                sample_id="s_oe",
                delay_seconds=d,
                include_judge=False,
                alt_key="alt_mass_bias_results" if mode == "protokv" else None,
                alt_payload=(
                    {"split_log_mass": {"prediction": "He walked away.", "answer_nll": 1.4, "strict_correct": False, "official_correct": False}}
                    if mode == "protokv"
                    else None
                ),
            )
            rows.append(rec)
    for r in rows:
        if r["mode"] == "protokv" and r.get("is_binary"):
            r["alt_mass_bias_results"] = {
                "split_log_mass": {"prediction": "Yes", "answer_nll": 0.2, "strict_correct": True, "official_correct": True}
            }

    (run_dir / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    man_sha = cg.hash_manifest_content(man_path)
    plan = {
        "schema_version": "execution_plan_v1",
        "dataset": "rvs_ego",
        "manifest_path": str(man_path),
        "manifest_sha256": man_sha,
        "modes": ["near", "protokv"],
        "alt_mass_bias": ["split_log_mass"],
        "diagnostic_modes": ["protokv_diag_split_log_mass"],
        "max_videos": None,
        "active_video_ids": ["v1"],
        "delays_seconds": [0.0, 1800.0],
        "zero_delay_only_modes": ["full_t0"],
    }
    (run_dir / "execution_plan.json").write_text(json.dumps(plan), encoding="utf-8")
    (run_dir / "run_provenance.json").write_text(json.dumps({**plan, "status": "completed"}), encoding="utf-8")

    monkeypatch.setattr(rvs_runner.QwenVideoBackend, "from_pretrained", lambda *a, **kw: object())
    monkeypatch.setattr(
        rvs_runner,
        "judge_single_flash_vstream",
        lambda backend, *, question, answer, prediction, cache: {
            "judge_pred": "yes",
            "judge_score": 4,
            "judge_correct": True,
            "judge_parse_ok": True,
            "judge_parse_mode": "python_dict",
            "judge_raw_text": "{'pred': 'yes', 'score': 4}",
        },
    )

    j_args = rvs_runner.build_arg_parser().parse_args([
        "judge",
        "--run-dir", str(run_dir),
        "--output-dir", str(judge_dir),
        "--judge-cache", str(tmp_path / "judge_cache.json"),
        "--device", "cpu",
    ])
    rvs_runner.cmd_judge(j_args)

    assert (judge_dir / "execution_plan.json").is_file()
    assert (judge_dir / "run_provenance.json").is_file()
    j_plan = json.loads((judge_dir / "execution_plan.json").read_text(encoding="utf-8"))
    assert j_plan["manifest_sha256"] == man_sha
    assert j_plan["modes"] == ["near", "protokv"]
    assert j_plan["diagnostic_modes"] == ["protokv_diag_split_log_mass"]
    assert j_plan["active_video_ids"] == ["v1"]

    # cmd_analyze WITHOUT --expected-modes must pick up propagated execution_plan.json and pass!
    a_args = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={judge_dir / 'judged_records.jsonl'}:{man_path}",
        "--output-dir", str(analysis_dir),
        "--n-boot", "20",
    ])
    rvs_runner.cmd_analyze(a_args)
    summary = json.loads((analysis_dir / "summary.json").read_text(encoding="utf-8"))
    comp = summary["datasets"]["rvs_ego"]["completeness"]
    assert comp["ok"] is True
    assert comp["plan_source"] == "sidecar_execution_plan"
    assert comp["expected_count"] == 18  # 3 Qs x 2 delays x 3 modes (near, protokv, diag)

    # Removing the diagnostic rows from judged_records.jsonl must now FAIL loudly!
    judged_rows = [
        json.loads(l) for l in (judge_dir / "judged_records.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    without_diag = [r for r in judged_rows if r["mode"] != "protokv_diag_split_log_mass"]
    (judge_dir / "judged_records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in without_diag), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)missing|protokv_diag_split_log_mass"):
        rvs_runner.cmd_analyze(a_args)


def test_23_cmd_analyze_detects_missing_nonexistent_unreadable_and_wrong_manifest(tmp_path: Path) -> None:
    man_path, rows = _make_rvs_manifest_and_rows(tmp_path)
    rec_path = tmp_path / "records.jsonl"
    rec_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    # 1. Omitted manifest in --dataset-spec
    args_omitted = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={rec_path}",
        "--output-dir", str(tmp_path / "o1"),
        "--n-boot", "20",
    ])
    with pytest.raises(ValueError, match="(?i)manifest"):
        rvs_runner.cmd_analyze(args_omitted)

    # 2. Nonexistent manifest path
    args_missing = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={rec_path}:{tmp_path / 'does_not_exist.json'}",
        "--output-dir", str(tmp_path / "o2"),
        "--n-boot", "20",
    ])
    with pytest.raises(ValueError, match="(?i)manifest"):
        rvs_runner.cmd_analyze(args_missing)

    # 3. Unreadable / invalid JSON manifest
    bad_man = tmp_path / "bad_manifest.json"
    bad_man.write_text("{not-json", encoding="utf-8")
    args_bad = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={rec_path}:{bad_man}",
        "--output-dir", str(tmp_path / "o3"),
        "--n-boot", "20",
    ])
    with pytest.raises(ValueError, match="(?i)manifest"):
        rvs_runner.cmd_analyze(args_bad)

    # 4. Wrong manifest SHA256 against sidecar execution_plan.json
    other_man = tmp_path / "other_manifest.json"
    other_man.write_text(
        json.dumps({
            "dataset": "rvs_ego",
            "delays_seconds": [0.0, 1800.0],
            "episodes": [{"video_id": "v1", "questions": [{"sample_id": "s1", "t0_seconds": 5.0, "delays_seconds": [0.0, 1800.0]}]}],
        }),
        encoding="utf-8",
    )
    (tmp_path / "execution_plan.json").write_text(
        json.dumps({
            "dataset": "rvs_ego",
            "manifest_sha256": "0" * 64,
            "modes": ["near", "protokv"],
            "active_video_ids": ["v1"],
        }),
        encoding="utf-8",
    )
    args_wrong = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={rec_path}:{other_man}",
        "--output-dir", str(tmp_path / "o4"),
        "--n-boot", "20",
    ])
    with pytest.raises(ValueError, match="(?i)sha256|mismatch"):
        rvs_runner.cmd_analyze(args_wrong)


def test_24_cmd_analyze_never_infers_modes_explicit_1arm_vs_legacy_2arm_default(tmp_path: Path) -> None:
    man_path, near_only = _make_rvs_manifest_and_rows(tmp_path, modes=("near",))
    rec_path = tmp_path / "near_only.jsonl"
    rec_path.write_text("".join(json.dumps(r) + "\n" for r in near_only), encoding="utf-8")

    # 1. Without provenance or --expected-modes, legacy default 2-arm ["near", "protokv"] rejects missing protokv!
    args_default = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={rec_path}:{man_path}",
        "--output-dir", str(tmp_path / "out_fail"),
        "--n-boot", "20",
    ])
    with pytest.raises(ValueError, match="(?i)missing_modes=.*protokv"):
        rvs_runner.cmd_analyze(args_default)

    # 2. Explicit 1-arm --expected-modes near succeeds with plan_source="cli_expected_modes".
    out_1arm = tmp_path / "out_1arm"
    args_1arm = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={rec_path}:{man_path}",
        "--expected-modes", "near",
        "--output-dir", str(out_1arm),
        "--n-boot", "20",
    ])
    rvs_runner.cmd_analyze(args_1arm)
    comp_1arm = json.loads((out_1arm / "summary.json").read_text(encoding="utf-8"))["datasets"]["rvs_ego"]["completeness"]
    assert comp_1arm["ok"] is True
    assert comp_1arm["plan_source"] == "cli_expected_modes"

    # 3. Legacy 2-arm control (near + protokv) succeeds with plan_source="legacy_default_2arm_plan".
    man2_dir = tmp_path / "legacy_2arm"
    man2_dir.mkdir()
    man2_path, two_arm_rows = _make_rvs_manifest_and_rows(man2_dir, modes=("near", "protokv"))
    rec2_path = man2_dir / "records.jsonl"
    rec2_path.write_text("".join(json.dumps(r) + "\n" for r in two_arm_rows), encoding="utf-8")
    args_2arm = rvs_runner.build_arg_parser().parse_args([
        "analyze",
        "--dataset-spec", f"rvs_ego={rec2_path}:{man2_path}",
        "--output-dir", str(man2_dir / "out"),
        "--n-boot", "20",
    ])
    rvs_runner.cmd_analyze(args_2arm)
    comp_2arm = json.loads((man2_dir / "out" / "summary.json").read_text(encoding="utf-8"))["datasets"]["rvs_ego"]["completeness"]
    assert comp_2arm["ok"] is True
    assert comp_2arm["plan_source"] == "legacy_default_2arm_plan"

    # 4. Sidecar provenance with empty/unknown modes must NEVER be treated as ok=True.
    (tmp_path / "run_provenance.json").write_text(json.dumps({"modes": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="(?i)modes|unknown"):
        rvs_runner.cmd_analyze(args_default)


def test_25_exact_microsecond_causal_boundaries_minus1_zero_plus1() -> None:
    assert seconds_to_microseconds(0.0) == 0
    assert seconds_to_microseconds(1.999999) == 1_999_999
    assert seconds_to_microseconds(2.0) == 2_000_000
    assert seconds_to_microseconds(2.000001) == 2_000_001
    with pytest.raises(ValueError):
        seconds_to_microseconds(float("nan"))
    with pytest.raises(ValueError):
        seconds_to_microseconds(float("inf"))
    with pytest.raises(ValueError):
        seconds_to_microseconds(True)  # type: ignore[arg-type]

    prepared = SimpleNamespace(units=2, metadata={"sampled_timestamps_seconds": [1.0, 2.0]})
    for query_us, expected_unit in ((1_999_999, 0), (2_000_000, 1), (2_000_001, 1)):
        sched, _ = map_checkpoints_to_units(
            prepared,
            [{"sample_id": f"q_{query_us}", "t0_seconds": query_us / 1_000_000, "delays_seconds": [0.0]}],
            temporal_patch_size=1,
        )
        assert list(sched.keys()) == [expected_unit]

    # Exact integer-microsecond addition avoids IEEE-754 float sum loss (0.1 + 0.7 == 0.7999999999999999 < 0.8).
    prep_fp = SimpleNamespace(units=2, metadata={"sampled_timestamps_seconds": [0.4, 0.8]})
    sched_fp, _ = map_checkpoints_to_units(
        prep_fp,
        [{"sample_id": "q_0p1_0p7", "t0_seconds": 0.1, "delays_seconds": [0.7]}],
        temporal_patch_size=1,
    )
    assert list(sched_fp.keys()) == [1]


def test_26_llava_aggregate_study_never_infers_arms_when_protokv_missing(tmp_path: Path) -> None:
    manifest = {
        "episodes": [
            {
                "video_id": "vid_0",
                "questions": [{"sample_id": "s_0", "delays_seconds": [0.0]}],
            },
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    swa_dir = tmp_path / "raw" / "rvs_ego_36q" / "swa"
    swa_dir.mkdir(parents=True)
    (swa_dir / "vid_0.json").write_text(
        json.dumps(_make_llava_payload(arm="swa", video_id="vid_0", sample_ids=("s_0",), delays=(0.0,))),
        encoding="utf-8",
    )
    # Without expected_arms or launch_provenance.json, aggregate_study must NOT infer ["swa"] as complete!
    with pytest.raises(ValueError, match="(?i)missing expected arm|protokv_full"):
        llava_runner.aggregate_study(
            tmp_path,
            benchmarks=["rvs_ego_36q"],
            manifests={"rvs_ego_36q": mpath},
            n_boot=20,
            n_perm=20,
        )


@pytest.mark.parametrize("case", ["control", "wrong_video", "mixed_datasets"])
def test_rvs_row_matches_manifest_video_and_dataset(tmp_path: Path, case: str) -> None:
    manifest_path, rows = _make_rvs_manifest_and_rows(tmp_path, delays=(0.0,))
    man = json.loads(manifest_path.read_text())
    second = man["episodes"][0]["questions"].pop()
    man["episodes"].append({"video_id": "v2", "questions": [second]})
    manifest_path.write_text(json.dumps(man))
    for row in rows:
        if row["sample_id"] == second["sample_id"]:
            row["video_id"] = "v2"
    (tmp_path / "execution_plan.json").write_text(json.dumps({
        "dataset": "rvs_ego", "active_video_ids": ["v1", "v2"],
        "modes": ["near", "protokv"], "delays_seconds": [0.0],
        "manifest_sha256": rvs_runner.hash_manifest_content(manifest_path),
    }))
    assert rows[-1]["video_id"] == "v2" and rows[-1]["mode"] == "protokv"
    if case == "wrong_video":
        rows[-1]["video_id"] = "v1"
    elif case == "mixed_datasets":
        rows[-1]["dataset"] = "rvs_movie"

    data = tmp_path / "judged_records.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in rows))
    out = tmp_path / "out"
    args = rvs_runner.build_arg_parser().parse_args([
        "analyze", "--dataset-spec", f"rvs_ego={data}:{manifest_path}",
        "--output-dir", str(out), "--n-boot", "20",
    ])
    if case == "control":
        rvs_runner.cmd_analyze(args)
        result = json.loads((out / "summary.json").read_text())["datasets"]["rvs_ego"]
        assert result["completeness"]["ok"]
        for mode in ("near", "protokv"):
            assert result["subsets"]["union_3type"][mode]["0.0"]["n_videos"] == 2
    else:
        reason = "video_id mismatch" if case == "wrong_video" else "dataset mismatch"
        with pytest.raises(ValueError, match=reason):
            rvs_runner.cmd_analyze(args)
        assert not (out / "summary.json").exists()
