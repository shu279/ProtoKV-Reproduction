"""Independent 18-case CPU regression suite for evaluation reliability guardrails.

Tests evaluation reliability failure modes using purely synthetic in-memory / tmp_path
fixtures (zero model weights, zero GPU, zero external datasets):
  (A) Tests 1-4:  expand_records_with_diagnostics & judged-mode integrity (run_rvs)
  (B) Tests 5-9:  Canonical identity_sha256 resume validation & append-only provenance
  (C) Tests 10-14: Strict aggregation completeness & anti-globbing
  (D) Tests 15-16: Strict causal map_checkpoints_to_units (delayed_query_eval.py)
  (E) Tests 17-18: Strict LLaVA verify_input_hash_parity (run_llava)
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

from attention_prototype.delayed_query_eval import map_checkpoints_to_units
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
