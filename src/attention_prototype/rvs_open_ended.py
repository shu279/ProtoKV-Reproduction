"""Question filters, lexical metrics and local generation for RVS."""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

import torch
from torch.nn import functional as F

from .delayed_query_audit import (
    ALLOWED_AUDIT_FIELDS,
    RVS_EGO_CYCLIC_LOOP_VIDEOS,
)

OPEN_ENDED_MAX_NEW_TOKENS = 64

# ProtoKV Appendix C.1 retrospective vs. clip-level descriptive open-ended RVS tasks.
RVS_RETROSPECTIVE_OPEN_ENDED_TASKS = frozenset({"What event order"})
RVS_NON_RETROSPECTIVE_OPEN_ENDED_TASKS = frozenset({"Scene Summary", "Action Caption"})

# ---------------------------------------------------------------------------
# Strictly model-blind deterministic regex rules for open-ended RVS auditing

_BINARY_YES_NO_EXACT_RE = re.compile(r"^\s*(?:yes|no)[.!\s]*$", re.IGNORECASE)
_BINARY_YES_NO_LEAD_RE = re.compile(r"^\s*(?:yes|no)\b[,.\s]", re.IGNORECASE)
_YES_NO_QUESTION_LEAD_RE = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|has|have|had|can|could)\b",
    re.IGNORECASE,
)

_NEGATIVE_ABSENCE_GT_RE = re.compile(
    r"(?:^\s*(?:"
    r"no|none|nothing|nobody|nowhere|neither|never|n/?a|"
    r"not\s+(?:shown|visible|mentioned|applicable|available|present|seen|discernible)|"
    r"it'?s\s+not\s+(?:discernible|visible|clear|shown)|"
    r"unable\s+to\s+answer|cannot\s+(?:be\s+determined|tell|say|answer)|"
    r"there\s+(?:is|are|was|were)\s+no\b|"
    r"no\s+(?:one|preceding|visible)\b|"
    r"(?:he|she|they|it|the\s+\w+)\s+(?:does|did)\s+not\b"
    r")\b|\bno\s+preceding\s+action\b|\bnot\s+discernible\s+from\s+this\s+image\b)",
    re.IGNORECASE,
)

_CUMULATIVE_COUNT_RE = re.compile(
    r"(?:^\s*how\s+many\b|\bhow\s+many\s+times\b|\btotal\s+number\s+of\b|\bcount\s+of\b|\bnumber\s+of\s+times\b)",
    re.IGNORECASE,
)

_SHIFTING_GLOBAL_ENDPOINT_RE = re.compile(
    r"\b(?:"
    r"entire|whole\s+(?:movie|video|film|clip)|"
    r"throughout\s+the\s+(?:movie|video|film|clip)|"
    r"ultimately|climax|"
    r"final\s+(?:confrontation|scene|outcome|ending|event|action|step|moment|destination)|"
    r"conclude|conclusion|"
    r"at\s+the\s+end|by\s+the\s+end|in\s+the\s+end|end\s+of\s+the\s+(?:video|movie|film|clip)|"
    r"last\s+(?:thing|event|action|scene|step|place|object|item|person)|"
    r"most\s+recent(?:ly)?|currently|right\s+now|so\s+far|up\s+to\s+now|"
    r"what\s+happens\s+next|what\s+will\s+happen|"
    r"overall\s+(?:summary|theme|plot)|central\s+theme|"
    r"summarize\s+the\s+(?:video|movie|film|clip|entire|whole)|"
    r"main\s+(?:plot|theme)\s+of\s+the\s+(?:video|movie|film)"
    r")\b",
    re.IGNORECASE,
)

_HABITUAL_GENERALIZATION_RE = re.compile(
    r"\b(?:usually|typically|generally|often|always|normally)\b",
    re.IGNORECASE,
)

_SPECULATIVE_FUTURE_RE = re.compile(
    r"\b(?:is\s+likely|likely\s+to|will\s+likely|can\s+be\s+assumed)\b",
    re.IGNORECASE,
)

_UNBOUNDED_SEQUENCE_OR_SUMMARY_RE = re.compile(
    r"(?:"
    r"\b(?:describe|list|summarize)\s+(?:all\s+(?:the\s+)?)?(?:events|actions|scenes|everything)\s+(?:that\s+(?:happened|occurred|take\s+place)\s+)?in\s+(?:the|this)\s+(?:video|movie|clip)\b|"
    r"\bwhat\s+(?:is|was)\s+the\s+(?:chronological\s+|exact\s+)?(?:order|sequence)\s+of\s+(?:all\s+)?(?:the\s+)?(?:events|actions|scenes)\s+in\s+(?:the|this)\s+(?:video|movie|clip)\b|"
    r"\bwhat\s+events\s+(?:happened|occurred|took\s+place)\s+in\s+(?:the|this)\s+(?:video|movie|clip)\b|"
    r"\bwhat\s+happens\s+in\s+(?:the|this)\s+(?:video|movie|clip)\??\s*$"
    r")",
    re.IGNORECASE,
)

# Anchors that tie an open-ended question to a specific completed event/item
# rather than the shifting present or unbounded end of the stream.
_EVENT_ANCHOR_RE = re.compile(
    r"\b(?:"
    r"before\b|after\b|following\b|preced(?:e|es|ed|ing)\b|prior\s+to\b|"
    r"between\b|when\b|while\b|during\b|right\s+after\b|immediately\s+after\b|"
    r"at\s+the\s+(?:beginning|start)\b|first\b|initially\b|"
    r"the\s+following\s+events\b|these\s+events\b"
    r")",
    re.IGNORECASE,
)

_PRESENT_MUTABLE_LOCATION_RE = re.compile(
    r"(?:^\s*where\s+(?:is|are)\b|\bwhere\s+(?:is|are)\s+the\b)",
    re.IGNORECASE,
)

_PRESENT_MUTABLE_ACTIVITY_RE = re.compile(
    r"^\s*what\s+(?:is|are)\s+(?:the\s+\w+|he|she|they|i|someone)\s+(?:currently\s+)?(?:doing|holding|carrying|wearing|looking\s+at)\b",
    re.IGNORECASE,
)

_CLIP_LOCAL_WORDING_RE = re.compile(
    r"\b(?:in\s+this\s+clip|in\s+the\s+clip|in\s+this\s+scene|in\s+these\s+frames|frames\s+provided|in\s+the\s+shown\s+clip|in\s+this\s+segment)\b",
    re.IGNORECASE,
)

_ARTICLES_RE = re.compile(r"\b(?:a|an|the)\b", re.IGNORECASE)

# ---------------------------------------------------------------------------
# Deterministic local LLM judge prompt (method-blind & delay-blind)

JUDGE_SYSTEM_PROMPT = (
    "You are a strict, impartial video QA grader. "
    "Grade the predicted answer against the reference ground-truth answer using ONLY "
    "the question, the reference answer, and the predicted answer. "
    "Do not invent extra facts not supported by the reference answer."
)

JUDGE_USER_PROMPT_TEMPLATE = (
    "Evaluate whether the Predicted Answer is semantically correct with respect to the Reference Answer.\n"
    "Grading rules:\n"
    "1. Mark Verdict: Correct (Score 4 or 5) ONLY if the Predicted Answer matches the core factual content of the Reference Answer.\n"
    "2. If the question asks about event order or temporal sequence (before/after/first/next/order), the predicted temporal order MUST match the Reference Answer; reversing or scrambling the order MUST be Verdict: Incorrect (Score 0 or 1).\n"
    "3. Generic, evasive, empty, repetitive, or contradictory answers MUST be Verdict: Incorrect (Score 0 or 1).\n"
    "4. Concise paraphrases or synonymous phrasing with the same factual meaning and order are acceptable (Score 4 or 5).\n"
    "5. Use Score 0 (completely wrong/irrelevant/empty), 1 (wrong key fact or wrong order), "
    "2 (minor overlap but factually incorrect/incomplete), 3 (partially right but missing essential detail -> Incorrect), "
    "4 (correct with minor omission or phrasing difference -> Correct), 5 (fully accurate and consistent -> Correct).\n\n"
    "Question: {question}\n"
    "Reference Answer: {reference_answer}\n"
    "Predicted Answer: {prediction}\n\n"
    "Respond strictly in this exact 3-line format:\n"
    "Verdict: Correct or Incorrect\n"
    "Score: <integer 0-5>\n"
    "Reason: <one concise sentence>"
)

JUDGE_PROMPT_SHA256 = hashlib.sha256(
    (JUDGE_SYSTEM_PROMPT + "\n---\n" + JUDGE_USER_PROMPT_TEMPLATE).encode("utf-8")
).hexdigest()


def format_text_only_chat(
    user_text: str,
    *,
    system_prompt: str = "You are a helpful assistant.",
) -> str:
    """Exact Qwen2.5-VL-Instruct ChatML text-only template (zero vision tokens)."""
    return (
        f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


# ---------------------------------------------------------------------------
# 1. Model-blind open-ended delay-invariance audit

def _starts_at_zero_for_rvs(dataset: str, t0: float, raw_meta: Mapping[str, Any]) -> bool:
    if dataset == "rvs_movie":
        start_idx = raw_meta.get("start_frame_idx")
        if start_idx is not None:
            return int(start_idx) == 0
        gt_dur = raw_meta.get("gt_duration")
        if gt_dur is not None:
            return abs(float(t0) - float(gt_dur)) <= 5.0
        return True
    if dataset == "rvs_ego":
        start_time = float(raw_meta.get("start_time", 0.0))
        return start_time <= 1e-6
    raise ValueError(f"Unsupported dataset for RVS open-ended audit: {dataset}")


def audit_open_ended_question(item: Mapping[str, Any]) -> dict[str, Any]:
    """Audit a single RVS-Movie or RVS-Ego open-ended question strictly model-blind.

    Only fields listed in ``ALLOWED_AUDIT_FIELDS`` are read, ensuring model
    predictions, NLLs, lexical overlaps, and judge outputs can never influence
    selection.

    Returns a deterministic verdict record containing:
      - ``audit_tier``: ``"strict_keep"`` | ``"exclude"``
      - ``ultra_strict_keep``: stricter sensitivity tier (also excludes cyclic
        Ego4D loop videos and clip-local phrasing)
      - ``broad_subsegment_keep``: diagnostic sensitivity tier allowing
        ``start_time > 0`` when all other invariance rules pass (never primary)
      - ``temporal_scope_clear``, ``gt_invariant_under_delay``,
        ``meets_protokv_c1_condition``
      - ``reasons``: non-empty list of deterministic rule codes for every item
    """
    safe = {k: item[k] for k in ALLOWED_AUDIT_FIELDS if k in item}
    dataset = str(safe["dataset"])
    if dataset not in ("rvs_movie", "rvs_ego"):
        raise ValueError(f"Unsupported dataset for RVS open-ended audit: {dataset}")

    sample_id = str(safe["sample_id"])
    video_id = str(safe["video_id"])
    task = str(safe["task"])
    t0 = float(safe["t0_seconds"])
    question = str(safe["question"]).strip()
    answer = str(safe.get("answer", "")).strip()
    raw = safe.get("raw_meta") or {}

    reasons: list[str] = []
    blocking_reasons: list[str] = []
    non_subseg_blocking: list[str] = []
    temporal_scope_clear = True
    gt_invariant = True

    # Rule 0: open-ended retrospective task & non-empty non-binary answer check
    if task.endswith("(Y/N)"):
        reasons.append("OE_BINARY_TASK_NOT_OPEN_ENDED")
        blocking_reasons.append("OE_BINARY_TASK_NOT_OPEN_ENDED")
        non_subseg_blocking.append("OE_BINARY_TASK_NOT_OPEN_ENDED")
        gt_invariant = False
    elif task in RVS_NON_RETROSPECTIVE_OPEN_ENDED_TASKS:
        # Scene Summary & Action Caption describe the current/overall clip rather
        # than an anchored completed past event (excluded by ProtoKV Appendix C.1).
        reasons.append("OE_NON_RETROSPECTIVE_SCENE_OR_CAPTION_TASK")
        blocking_reasons.append("OE_NON_RETROSPECTIVE_SCENE_OR_CAPTION_TASK")
        non_subseg_blocking.append("OE_NON_RETROSPECTIVE_SCENE_OR_CAPTION_TASK")
        temporal_scope_clear = False
        gt_invariant = False

    if not answer:
        reasons.append("OE_EMPTY_OR_MISSING_ANSWER")
        blocking_reasons.append("OE_EMPTY_OR_MISSING_ANSWER")
        non_subseg_blocking.append("OE_EMPTY_OR_MISSING_ANSWER")
        gt_invariant = False
    elif _BINARY_YES_NO_EXACT_RE.match(answer) or (
        _YES_NO_QUESTION_LEAD_RE.search(question) and _BINARY_YES_NO_LEAD_RE.search(answer)
    ):
        reasons.append("OE_BINARY_ANSWER_IN_OPEN_ENDED")
        blocking_reasons.append("OE_BINARY_ANSWER_IN_OPEN_ENDED")
        non_subseg_blocking.append("OE_BINARY_ANSWER_IN_OPEN_ENDED")
        gt_invariant = False

    # Rule 1: negative / absence GT can flip once (t0, t0 + Delta] is appended
    if answer and _NEGATIVE_ABSENCE_GT_RE.search(answer):
        reasons.append("OE_NEGATIVE_OR_ABSENCE_GT")
        blocking_reasons.append("OE_NEGATIVE_OR_ABSENCE_GT")
        non_subseg_blocking.append("OE_NEGATIVE_OR_ABSENCE_GT")
        gt_invariant = False

    # Rule 2: temporal prefix start_time == 0
    starts_at_0 = _starts_at_zero_for_rvs(dataset, t0, raw)
    if not starts_at_0:
        reasons.append("RVS_SUBSEGMENT_START_GT_0")
        blocking_reasons.append("RVS_SUBSEGMENT_START_GT_0")
        temporal_scope_clear = False
        if dataset == "rvs_ego":
            gt_invariant = False

    # Rule 3: cumulative counting over [0, t_q] is not delay-invariant on same-stream footage
    if _CUMULATIVE_COUNT_RE.search(question) or "count" in task.lower():
        reasons.append("OE_CUMULATIVE_COUNT")
        blocking_reasons.append("OE_CUMULATIVE_COUNT")
        non_subseg_blocking.append("OE_CUMULATIVE_COUNT")
        gt_invariant = False

    # Rule 4: shifting global scope / endpoint / climax / summary references
    if _SHIFTING_GLOBAL_ENDPOINT_RE.search(question):
        reasons.append("OE_SHIFTING_GLOBAL_OR_ENDPOINT_SCOPE")
        blocking_reasons.append("OE_SHIFTING_GLOBAL_OR_ENDPOINT_SCOPE")
        non_subseg_blocking.append("OE_SHIFTING_GLOBAL_OR_ENDPOINT_SCOPE")
        temporal_scope_clear = False
        gt_invariant = False

    # Rule 4b: habitual generalizations ("usually", "typically") shift over longer streams
    if _HABITUAL_GENERALIZATION_RE.search(question):
        reasons.append("OE_HABITUAL_OR_GENERALIZED_SCOPE")
        blocking_reasons.append("OE_HABITUAL_OR_GENERALIZED_SCOPE")
        non_subseg_blocking.append("OE_HABITUAL_OR_GENERALIZED_SCOPE")
        temporal_scope_clear = False
        gt_invariant = False

    # Rule 4c: speculative future / assumption prompts ("is likely", "can be assumed")
    if _SPECULATIVE_FUTURE_RE.search(question):
        reasons.append("OE_SPECULATIVE_OR_FUTURE_INFERENCE")
        blocking_reasons.append("OE_SPECULATIVE_OR_FUTURE_INFERENCE")
        non_subseg_blocking.append("OE_SPECULATIVE_OR_FUTURE_INFERENCE")
        gt_invariant = False

    # Rule 5: unbounded full-video event enumeration / summary without anchored events
    has_anchor = bool(_EVENT_ANCHOR_RE.search(question))
    if _UNBOUNDED_SEQUENCE_OR_SUMMARY_RE.search(question) and not has_anchor:
        reasons.append("OE_UNBOUNDED_FULL_VIDEO_SEQUENCE_OR_SUMMARY")
        blocking_reasons.append("OE_UNBOUNDED_FULL_VIDEO_SEQUENCE_OR_SUMMARY")
        non_subseg_blocking.append("OE_UNBOUNDED_FULL_VIDEO_SEQUENCE_OR_SUMMARY")
        temporal_scope_clear = False
        gt_invariant = False

    # Rule 6: present-tense mutable location or activity without a past-event anchor
    if (_PRESENT_MUTABLE_LOCATION_RE.search(question) or _PRESENT_MUTABLE_ACTIVITY_RE.search(question)) and not has_anchor:
        reasons.append("OE_PRESENT_MUTABLE_STATE")
        blocking_reasons.append("OE_PRESENT_MUTABLE_STATE")
        non_subseg_blocking.append("OE_PRESENT_MUTABLE_STATE")
        temporal_scope_clear = False
        gt_invariant = False

    # Non-blocking flags (retained in strict_keep, excluded in ultra_strict_keep)
    has_clip_local = bool(_CLIP_LOCAL_WORDING_RE.search(question))
    if has_clip_local:
        reasons.append("OE_CLIP_LOCAL_WORDING")

    is_cyclic_ego = (dataset == "rvs_ego") and (video_id in RVS_EGO_CYCLIC_LOOP_VIDEOS)
    if is_cyclic_ego:
        reasons.append("RVS_EGO_CYCLIC_REPEATED_ACTIVITY")

    if blocking_reasons:
        audit_tier = "exclude"
        ultra_strict_keep = False
    else:
        audit_tier = "strict_keep"
        ultra_strict_keep = (not has_clip_local) and (not is_cyclic_ego)
        if not reasons:
            reasons.append("OE_STRICT_KEEP")
        else:
            reasons.append("OE_STRICT_KEEP_WITH_SENSITIVITY_FLAG")

    broad_subsegment_keep = (len(non_subseg_blocking) == 0)
    meets_c1 = temporal_scope_clear and gt_invariant and (audit_tier == "strict_keep")

    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "video_id": video_id,
        "task": task,
        "t0_seconds": t0,
        "question": question,
        "answer": answer,
        "audit_tier": audit_tier,
        "ultra_strict_keep": ultra_strict_keep,
        "broad_subsegment_keep": broad_subsegment_keep,
        "temporal_scope_clear": temporal_scope_clear,
        "gt_invariant_under_delay": gt_invariant,
        "meets_protokv_c1_condition": meets_c1,
        "reasons": reasons,
    }


def normalize_open_ended_text(text: str, *, remove_articles: bool = True) -> str:
    """Deterministic SQuAD/VideoQA-style normalization."""
    s = text.lower()
    s = re.sub(r"[^\w\s]", " ", s)
    if remove_articles:
        s = _ARTICLES_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _tokenize_norm(text: str, *, remove_articles: bool = True) -> list[str]:
    norm = normalize_open_ended_text(text, remove_articles=remove_articles)
    return norm.split() if norm else []


def _lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Exact Longest Common Subsequence length (O(min(m, n)) space)."""
    if not seq_a or not seq_b:
        return 0
    # Ensure seq_b is shorter for O(min(m, n)) memory
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    prev = [0] * (len(seq_b) + 1)
    for tok_a in seq_a:
        curr = [0] * (len(seq_b) + 1)
        for j, tok_b in enumerate(seq_b, 1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = curr[j - 1] if curr[j - 1] >= prev[j] else prev[j]
        prev = curr
    return prev[-1]


def detect_degenerate_repetition(prediction: str) -> bool:
    """Flag empty outputs or Qwen repetition/collapse loops (e.g. 'addCriterion')."""
    text = prediction.strip()
    if not text:
        return False
    if "addcriterion" in text.lower():
        return True
    toks = re.findall(r"\w+", text.lower())
    if len(toks) >= 12:
        ngrams = [tuple(toks[i:i + 4]) for i in range(len(toks) - 3)]
        most_common = Counter(ngrams).most_common(1)[0][1]
        if most_common >= 3:
            return True
    if len(toks) >= 8 and len(set(toks)) <= 2:
        return True
    return False


def score_open_ended_lexical(prediction: str, reference: str) -> dict[str, Any]:
    """Compute strictly deterministic reference-overlap & order-aware metrics."""
    pred_clean = prediction.strip()
    ref_clean = reference.strip()

    norm_pred = normalize_open_ended_text(pred_clean, remove_articles=True)
    norm_ref = normalize_open_ended_text(ref_clean, remove_articles=True)
    raw_norm_pred = normalize_open_ended_text(pred_clean, remove_articles=False)
    raw_norm_ref = normalize_open_ended_text(ref_clean, remove_articles=False)

    p_toks = norm_pred.split() if norm_pred else []
    r_toks = norm_ref.split() if norm_ref else []

    exact = float(bool(norm_ref) and norm_pred == norm_ref)
    if not norm_ref:
        substring = 0.0
    elif len(norm_ref) >= 2:
        substring = float((norm_ref in norm_pred) or (bool(raw_norm_ref) and raw_norm_ref in raw_norm_pred))
    else:
        substring = float(norm_ref in p_toks)

    # Bag-of-words token F1
    if p_toks and r_toks:
        common = Counter(p_toks) & Counter(r_toks)
        overlap = sum(common.values())
        tok_prec = overlap / len(p_toks)
        tok_rec = overlap / len(r_toks)
        tok_f1 = (2.0 * tok_prec * tok_rec / (tok_prec + tok_rec)) if overlap > 0 else 0.0
    else:
        tok_prec = tok_rec = tok_f1 = 0.0

    # Sequence-order-sensitive ROUGE-L F1 (LCS)
    if p_toks and r_toks:
        lcs = _lcs_length(p_toks, r_toks)
        rl_prec = lcs / len(p_toks)
        rl_rec = lcs / len(r_toks)
        rl_f1 = (2.0 * rl_prec * rl_rec / (rl_prec + rl_rec)) if lcs > 0 else 0.0
    else:
        rl_prec = rl_rec = rl_f1 = 0.0

    lexical_pass = bool(substring >= 1.0 or tok_f1 >= 0.5)
    return {
        "normalized_prediction": norm_pred,
        "normalized_reference": norm_ref,
        "exact_match": float(exact),
        "substring_match": float(substring),
        "token_precision": float(tok_prec),
        "token_recall": float(tok_rec),
        "token_f1": float(tok_f1),
        "rouge_l_precision": float(rl_prec),
        "rouge_l_recall": float(rl_rec),
        "rouge_l_f1": float(rl_f1),
        "lexical_pass": lexical_pass,
        "empty_prediction": len(pred_clean) == 0,
        "degenerate_repetition": detect_degenerate_repetition(pred_clean),
        "prediction_word_count": len(re.findall(r"\w+", pred_clean)),
        "reference_word_count": len(re.findall(r"\w+", ref_clean)),
    }


# ---------------------------------------------------------------------------
# 4. Deterministic text-only Blind Text baseline & local Qwen2.5-VL judge

@torch.inference_mode()
def generate_text_only_greedy(
    backend: Any,
    chat_prompt_text: str,
    *,
    max_new_tokens: int = 64,
    answer_for_nll: str | None = None,
    candidate_texts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run deterministic greedy text-only inference (zero video, seed=0) on QwenVideoBackend."""
    prompt_ids = backend._tokenize(chat_prompt_text)
    prompt_len = int(prompt_ids.shape[1])
    positions = backend._text_positions(prompt_len, 0, backend.device)
    out = backend._forward(prompt_ids, positions, cache=None)
    first_logits = out.logits[:, -1].float()
    first_log_probs = F.log_softmax(first_logits, dim=-1)

    generated_ids: list[int] = []
    if max_new_tokens > 0:
        eos = backend.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        cur_out = out
        next_pos = prompt_len
        for step_idx in range(max_new_tokens):
            token = cur_out.logits[:, -1].argmax(-1, keepdim=True)
            tid = int(token.item())
            if tid in eos_ids:
                break
            generated_ids.append(tid)
            if step_idx + 1 < max_new_tokens:
                step_pos = backend._text_positions(1, next_pos, backend.device)
                cur_out = backend._forward(token, step_pos, cur_out.past_key_values)
                next_pos += 1
        prediction = backend.processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    else:
        prediction = ""

    def _score_text_candidate(cand: str) -> float:
        cand_ids = backend._tokenize(cand)
        if cand_ids.shape[1] == 0:
            raise ValueError(f"Empty tokenization for candidate: {cand!r}")
        if cand_ids.shape[1] == 1:
            return float(-first_log_probs[0, int(cand_ids[0, 0].item())].item())
        teacher_ids = torch.cat((prompt_ids, cand_ids), dim=1)
        t_pos = backend._text_positions(teacher_ids.shape[1], 0, backend.device)
        t_out = backend._forward(teacher_ids, t_pos, cache=None)
        logits = t_out.logits[0, prompt_len - 1:-1].float()
        return float(F.cross_entropy(logits, cand_ids[0]).item())

    nll = _score_text_candidate(answer_for_nll) if answer_for_nll else None
    cand_nlls: dict[str, float] | None = None
    cand_probs: dict[str, float] | None = None
    if candidate_texts:
        cand_nlls = {c: _score_text_candidate(c) for c in candidate_texts}
        min_v = min(cand_nlls.values())
        ws = {c: math.exp(-(v - min_v)) for c, v in cand_nlls.items()}
        z = sum(ws.values())
        cand_probs = {c: float(w / z) for c, w in ws.items()}

    return {
        "prediction": prediction,
        "generated_ids": generated_ids,
        "nll": nll,
        "candidate_nlls": cand_nlls,
        "candidate_probs": cand_probs,
    }
