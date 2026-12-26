"""Comprehensive CPU unit tests for official upstream evaluation alignment ."""
from __future__ import annotations

import pytest
import torch

from attention_prototype.paper_eval_alignment import (
    INFINIPOT_V_DEFAULT_PIXELS,
    INFINIPOT_V_MAX_FRAMES,
    INFINIPOT_V_QWEN_PRESET,
    INFINIPOT_V_RAW_TOKEN_CAP,
    LLAVA_OV_PAPER_PRESET,
    MLVU_OFFICIAL_ASSISTANT_PREFILL,
    MLVU_OFFICIAL_SYSTEM_PROMPT,
    MLVU_TABLE10_TASKS,
    OVO_ALL_TASKS,
    OVO_MAX_NEW_TOKENS,
    RVS_JUDGE_MODEL,
    RVS_JUDGE_TEMPERATURE,
    RVS_QWEN_MAX_NEW_TOKENS,
    RVS_RETROSPECTIVE_ANSWER_TYPES,
    UPSTREAM_REFS,
    SWAConfig,
    aggregate_mlvu_scores,
    aggregate_ovo_scores,
    apply_swa_to_visual_kv,
    build_rvs_judge_messages,
    compute_infinipot_frame_budget,
    format_mlvu_prompt,
    format_ovo_prompt,
    format_rvs_prompt,
    get_rope_index_compat,
    is_rvs_retrospective,
    normalize_mlvu_task_key,
    ovo_category_for,
    parse_binary_yes_no,
    parse_mcq_letter,
    parse_mlvu_answer,
    parse_rvs_judge_output,
    score_ovo_response,
    select_swa_visual_indices,
    smart_resize_qwen,
)


def test_upstream_refs_and_presets_integrity():
    assert set(UPSTREAM_REFS) == {
        "infinipot_v",
        "ovo_bench",
        "flash_vstream",
        "mlvu",
        "protokv_paper",
    }
    for key in ("infinipot_v", "ovo_bench", "flash_vstream", "mlvu"):
        sha = UPSTREAM_REFS[key]["commit"]
        assert len(sha) == 40 and all(c in "0123456789abcdef" for c in sha)
    assert INFINIPOT_V_DEFAULT_PIXELS == 100_352
    assert INFINIPOT_V_RAW_TOKEN_CAP == 49_920
    assert INFINIPOT_V_MAX_FRAMES == 768
    assert INFINIPOT_V_QWEN_PRESET["fps"] == 2.0
    assert LLAVA_OV_PAPER_PRESET["fps"] == 0.5
    assert LLAVA_OV_PAPER_PRESET["tokens_per_frame"] == 196


def test_smart_resize_qwen_matches_transformers_and_infinipot_pixels():
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

    for h, w in [(1080, 1920), (720, 1280), (480, 640), (512, 512), (224, 224), (1080, 2560)]:
        ours = smart_resize_qwen(
            h, w, factor=28, min_pixels=INFINIPOT_V_DEFAULT_PIXELS, max_pixels=INFINIPOT_V_DEFAULT_PIXELS
        )
        ref = smart_resize(
            h, w, factor=28, min_pixels=INFINIPOT_V_DEFAULT_PIXELS, max_pixels=INFINIPOT_V_DEFAULT_PIXELS
        )
        assert ours == ref


def test_compute_infinipot_frame_budget_standard_and_49920_cap():
    # 16:9 10-minute video at 30 fps -> capped at 768 frames (384 units * 120 tok = 46,080 <= 49,920)
    plan_16_9 = compute_infinipot_frame_budget(18_000, 30.0, 1080, 1920)
    assert (plan_16_9.resized_height, plan_16_9.resized_width) == (224, 420)
    assert plan_16_9.tokens_per_unit == 120
    assert plan_16_9.nframes_final == 768
    assert plan_16_9.temporal_units == 384
    assert plan_16_9.raw_visual_tokens == 46_080
    assert plan_16_9.capped_by_max_frames is True
    assert plan_16_9.capped_by_raw_token_cap is False
    assert len(plan_16_9.selected_indices) == 768
    assert plan_16_9.selected_indices[0] == 0
    assert plan_16_9.selected_indices[-1] == 17_999

    # Square 224x224 rounds up to 336x336 (144 tok/unit): 384*144=55,296 > 49,920,
    # so raw_token_cap MUST clamp units to 49920 // 144 = 346 units (692 frames)!
    plan_sq = compute_infinipot_frame_budget(18_000, 30.0, 224, 224)
    assert plan_sq.tokens_per_unit == 144
    assert plan_sq.capped_by_raw_token_cap is True
    assert plan_sq.temporal_units == 346
    assert plan_sq.nframes_final == 692
    assert plan_sq.raw_visual_tokens == 346 * 144 == 49_824 <= INFINIPOT_V_RAW_TOKEN_CAP

    # Short 1-second video at 30 fps -> min_frames=4 enforced
    plan_short = compute_infinipot_frame_budget(30, 30.0, 480, 640)
    assert plan_short.nframes_final == 4
    assert plan_short.temporal_units == 2
    assert plan_short.raw_visual_tokens == 2 * 117

    # Single-frame edge case -> temporal padding = 1
    plan_one = compute_infinipot_frame_budget(1, 1.0, 480, 640)
    assert plan_one.nframes_final == 1
    assert plan_one.padding_frames == 1
    assert plan_one.temporal_units == 1
    assert plan_one.to_dict()["selected_indices"] == [0]


def test_get_rope_index_compat_qwen2_vs_qwen2_5():
    seen_q2: dict[str, object] = {}
    seen_q25: dict[str, object] = {}

    class DummyQwen2VLInner:
        def get_rope_index(self, input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None):
            seen_q2.update(video_grid_thw=video_grid_thw, attention_mask=attention_mask)
            return torch.zeros((3, 1, input_ids.shape[1]), dtype=torch.long), torch.zeros((1, 1))

    class DummyQwen25VLInner:
        def get_rope_index(
            self,
            input_ids,
            image_grid_thw=None,
            video_grid_thw=None,
            second_per_grid_ts=None,
            attention_mask=None,
        ):
            seen_q25.update(second_per_grid_ts=second_per_grid_ts)
            return torch.ones((3, 1, input_ids.shape[1]), dtype=torch.long), torch.zeros((1, 1))

    class Wrap:
        def __init__(self, inner):
            self.model = inner

    ids = torch.zeros((1, 5), dtype=torch.long)
    grid = torch.tensor([[1, 2, 2]])
    pos2, _ = get_rope_index_compat(
        Wrap(DummyQwen2VLInner()), ids, video_grid_thw=grid, second_per_grid_ts=[1.0]
    )
    assert pos2.shape == (3, 1, 5) and "video_grid_thw" in seen_q2

    pos25, _ = get_rope_index_compat(
        Wrap(DummyQwen25VLInner()), ids, video_grid_thw=grid, second_per_grid_ts=[1.0]
    )
    assert pos25.sum().item() == 15
    assert seen_q25["second_per_grid_ts"] == [1.0]


def test_ovo_prompts_all_12_tasks_and_exact_whitespace():
    assert len(OVO_ALL_TASKS) == 12
    assert OVO_MAX_NEW_TOKENS == 128

    br_rec = {
        "task": "EPM",
        "question": "Which object did I pick up?",
        "options": ["Cup", "Plate", "Spoon"],
        "gt": 1,
    }
    prompt_exact, gt = format_ovo_prompt(br_rec, exact_official_whitespace=True)
    assert gt == "B"
    assert "A. Cup; B. Plate; C. Spoon;" in prompt_exact
    assert "(e.g., A, B, C). \n" in prompt_exact  # Verbatim constant.py L11 trailing space

    prompt_clean, _ = format_ovo_prompt(br_rec, exact_official_whitespace=False)
    assert "(e.g., A, B, C).\n" in prompt_clean

    # Forward tasks: REC, SSR, CRR
    rec_prompt, rec_gt = format_ovo_prompt(
        {"task": "REC", "activity": "jump rope", "test_info": [{"count": 4}]}, forward_index=0
    )
    assert "How many times did they jump rope?" in rec_prompt
    assert rec_gt == "4"

    ssr_prompt, ssr_gt = format_ovo_prompt(
        {"task": "SSR", "test_info": [{"step": "Boil water", "type": 1}, {"step": "Serve", "type": 0}]},
        forward_index=1,
    )
    assert "Serve" in ssr_prompt and ssr_gt == "No"

    crr_prompt, crr_gt = format_ovo_prompt(
        {"task": "CRR", "question": "What color is the car?", "test_info": [{"type": 1}]},
        forward_index=0,
    )
    assert "What color is the car?" in crr_prompt and crr_gt == "Yes"

    with pytest.raises(ValueError):
        ovo_category_for("INVALID")


def test_ovo_scoring_and_three_category_macro_aggregation():
    # Official BR uses case-sensitive substring; strict rejects ambiguous prose
    s_verbose = score_ovo_response("I think option B is correct.", "B", "EPM")
    assert s_verbose["official_correct"] is True
    assert s_verbose["strict_correct"] is False

    s_clean = score_ovo_response("B.", "B", "ASI")
    assert s_clean["official_correct"] is True
    assert s_clean["strict_correct"] is True

    s_rec = score_ovo_response("Total count is 3 times.", "3", "REC")
    assert s_rec["official_correct"] is True
    assert s_rec["strict_correct"] is False

    s_ssr = score_ovo_response("Y", "Yes", "SSR")
    assert s_ssr["official_correct"] is True

    s_none = score_ovo_response(None, "A", "HLD")
    assert s_none["official_correct"] is False

    records = [
        {"task": "EPM", "official_correct": True, "strict_correct": True},
        {"task": "EPM", "official_correct": False, "strict_correct": False},
        {"task": "ASI", "official_correct": True, "strict_correct": True},  # backward macro = (0.5 + 1.0)/2 = 0.75
        {"task": "OCR", "official_correct": True, "strict_correct": True},  # realtime macro = 1.0
        {"task": "REC", "official_correct": False, "strict_correct": False},  # forward macro = 0.0
    ]
    agg = aggregate_ovo_scores(records)
    assert agg["categories"]["backward"]["official_task_macro_accuracy"] == pytest.approx(0.75)
    assert agg["categories"]["realtime"]["official_task_macro_accuracy"] == pytest.approx(1.0)
    assert agg["categories"]["forward"]["official_task_macro_accuracy"] == pytest.approx(0.0)
    assert agg["official_three_category_avg"] == pytest.approx((0.75 + 1.0 + 0.0) / 3.0)


def test_mlvu_7_tasks_prompts_parsers_and_m_avg():
    assert len(MLVU_TABLE10_TASKS) == 7
    assert sum(t["official_dev_count"] for t in MLVU_TABLE10_TASKS) == 2175
    assert normalize_mlvu_task_key("findNeedle") == "needle"
    assert normalize_mlvu_task_key("AR") == "anomaly_reco"
    assert normalize_mlvu_task_key("TR") == "topic_reasoning"

    p_inf = format_mlvu_prompt("What happened?", ["Run", "Walk", "Jump", "Sit"], style="infinipot_v")
    assert p_inf["system_prompt"] is None
    assert p_inf["assistant_prefill"] is None
    assert "(A) Run\n(B) Walk\n(C) Jump\n(D) Sit\n" in p_inf["user_prompt"]
    assert p_inf["user_prompt"].endswith(
        "Respond with only the letter (A, B, C or D) of the correct option."
    )

    p_off = format_mlvu_prompt("What happened?", ["Run", "Walk", "Jump", "Sit"], style="mlvu_official")
    assert p_off["system_prompt"] == MLVU_OFFICIAL_SYSTEM_PROMPT
    assert p_off["assistant_prefill"] == MLVU_OFFICIAL_ASSISTANT_PREFILL
    assert p_off["user_prompt"].endswith("Only give the best option.")

    # InfiniPot-V parser strips "Answer" so the leading 'A' in "Answer: (C)" is NOT misparsed as 'A'!
    assert parse_mlvu_answer("Answer: (C) Jump", style="infinipot_v") == "C"
    assert parse_mlvu_answer("B", style="infinipot_v") == "B"
    assert parse_mlvu_answer("C) Jump", style="mlvu_official") == "C"
    assert parse_mlvu_answer("Answer: C", style="strict") == "C"
    assert parse_mcq_letter("Option (D).") == "D"
    assert parse_mcq_letter("A or B") is None

    # Official M-Avg is unweighted macro-average across tasks (not micro-average!)
    recs = [
        {"task": "findNeedle", "correct": True},
        {"task": "findNeedle", "correct": True},
        {"task": "findNeedle", "correct": True},  # 1.0
        {"task": "count", "correct": False},  # 0.0
    ]
    agg = aggregate_mlvu_scores(recs)
    assert agg["all_seven_tasks_present"] is False
    assert agg["m_avg"] == pytest.approx(0.5)
    assert agg["micro_accuracy"] == pytest.approx(0.75)


def test_rvs_retrospective_filter_prompts_and_judge_rubric():
    assert len(RVS_RETROSPECTIVE_ANSWER_TYPES) == 3
    assert RVS_JUDGE_MODEL == "gpt-3.5-turbo-0125"
    assert RVS_JUDGE_TEMPERATURE == pytest.approx(0.002)
    assert RVS_QWEN_MAX_NEW_TOKENS == 128

    for t in (
        "Whether Something Happened(Y/N)",
        "Order Judging(Y/N)",
        "What event order",
        "whether something happened",
        "what-event-order",
    ):
        assert is_rvs_retrospective(t) is True
    for excluded in ("Scene Summary", "Current Action", None, ""):
        assert is_rvs_retrospective(excluded) is False

    q = "Did the person wash the vegetables before turning on the stove?"
    assert format_rvs_prompt(q, style="flash_vstream_qwen") == (
        "Answer the following open-ended question based on the video. " + q
    )
    assert format_rvs_prompt(q, style="flash_vstream_llava") == q

    msgs = build_rvs_judge_messages(q, "Yes, they washed them first.", "Yes.")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "system" and "meaningful match" in msgs[0]["content"]
    assert msgs[1]["role"] == "user"
    assert f"Question: {q}" in msgs[1]["content"]
    assert "{'pred': 'yes', 'score': 4.8}" in msgs[1]["content"]

    parsed_int = parse_rvs_judge_output("{'pred': 'yes', 'score': 5}")
    assert parsed_int == {"pred": "yes", "correct": True, "score": 5, "raw_score": 5.0}

    # Matches upstream eval_activitynet_qa.py L240 int(score) truncation
    parsed_float = parse_rvs_judge_output("Output: {'pred': 'no', 'score': 1.8}")
    assert parsed_float == {"pred": "no", "correct": False, "score": 1, "raw_score": 1.8}

    with pytest.raises(ValueError):
        parse_rvs_judge_output("{'pred': 'yes', 'score': 9}")

    assert parse_binary_yes_no("Yes, it happened earlier.") == "Yes"
    assert parse_binary_yes_no("The answer is: No.") == "No"
    assert parse_binary_yes_no("Yes or no, unclear") is None


def test_swa_config_and_visual_sink_helper():
    # Default InfiniPot-V SWA: 0 visual sink tokens -> strictly last |M| visual tokens
    assert select_swa_visual_indices(10, 4, sink_visual_tokens=0) == [6, 7, 8, 9]
    assert select_swa_visual_indices(3, 4, sink_visual_tokens=0) == [0, 1, 2]

    # Xiao et al. (2024) sink=2 + recent=2 under total visual budget=4
    assert select_swa_visual_indices(10, 4, sink_visual_tokens=2) == [0, 1, 8, 9]
    assert SWAConfig(total_visual_budget=4000, sink_visual_tokens=16).recent_visual_budget == 3984

    keys = torch.arange(2 * 2 * 10 * 4, dtype=torch.float32).reshape(2, 2, 10, 4)
    vals = keys + 100.0
    pos_2d = torch.arange(30, dtype=torch.long).reshape(10, 3)
    nk, nv, np2 = apply_swa_to_visual_kv(keys, vals, pos_2d, 4, sink_visual_tokens=2)
    assert nk.shape == (2, 2, 4, 4)
    assert nv.shape == (2, 2, 4, 4)
    assert torch.equal(np2, pos_2d[torch.tensor([0, 1, 8, 9])])

    pos_4d = pos_2d[None, None].expand(2, 2, 10, 3).clone()
    _, _, np4 = apply_swa_to_visual_kv(keys, vals, pos_4d, 4, sink_visual_tokens=0)
    assert np4.shape == (2, 2, 4, 3)
    assert torch.equal(np4[0, 0], pos_2d[6:])

    with pytest.raises(ValueError):
        SWAConfig(total_visual_budget=4, sink_visual_tokens=5)
