"""Question eligibility, pairing and video-level uncertainty."""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

# Deterministic regex rules (model-blind, text/metadata only)
_HOW_MANY_RE = re.compile(r"^\s*how\s+many\b", re.IGNORECASE)
_PRESENT_WHERE_RE = re.compile(r"^\s*where\s+(?:is|are)\b", re.IGNORECASE)
_NUMERIC_WORD_SET = {
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen", "twenty",
}
_OVO_ANCHORED_OR_ATTR_RE = re.compile(
    r"\b(?:before\s+i\s+picked|when\s+i\b|color\b|in\s+what\s+location\s+did\s+i\s+see|did\s+i\s+cut)\b",
    re.IGNORECASE,
)
_ORDER_CUE_RE = re.compile(
    r"\b(?:before|after|precede|precedes|preceded|followed\s+by|prior\s+to)\b",
    re.IGNORECASE,
)
_RVS_SHIFTING_SCOPE_RE = re.compile(
    r"\b(?:entire|throughout\s+the\s+(?:movie|video)|ultimately|final\s+(?:climax|confrontation)|does\s+the\s+climax|conclude|at\s+the\s+end)\b",
    re.IGNORECASE,
)
_RVS_CLIP_LOCAL_RE = re.compile(
    r"\b(?:in\s+this\s+clip|in\s+the\s+clip|in\s+this\s+scene|frames\s+provided|in\s+these\s+frames)\b",
    re.IGNORECASE,
)
_MLVU_SHIFTING_END_RE = re.compile(
    r"\b(?:at\s+the\s+end(?:\s+of\s+the\s+(?:video|clip))?|end\s+of\s+the\s+(?:video|clip))\b",
    re.IGNORECASE,
)
_MLVU_UNDERSPECIFIED_ENTITY_RE = re.compile(
    r"^\s*what\s+is\s+the\s+(?:woman|man|person)'s\s+appearance\??\s*$",
    re.IGNORECASE,
)
# Verified Ego4D distractor tail (742355b3, 0..600s) shows outdoor plant watering with a garden hose.
# Exclude MLVU items whose question or answer choices semantically overlap with plant/flower watering.
_MLVU_DISTRACTOR_TAIL_OVERLAP_RE = re.compile(
    r"\b(?:garden\s+hose|water(?:ing)?\s+(?:the\s+)?(?:plants?|flowers?|yard|lawn))\b",
    re.IGNORECASE,
)
# Ego4D continuous single-loop activity videos where identical micro-action pairs
# (shuffle<->play cards, open/flip<->write notebook) repeat throughout the 60-min stream.
RVS_EGO_CYCLIC_LOOP_VIDEOS = frozenset({
    "2bb31b69-fcda-4f54-8338-f590944df999",  # 60 min continuous poker hands
    "cbfeb6c8-ec1f-4884-bcbf-14d7764c4a36",  # 60 min continuous writing/page-flipping in notebook
})

# Only metadata keys permitted as input -- enforces strict model-blindness.
ALLOWED_AUDIT_FIELDS = frozenset({
    "dataset",
    "sample_id",
    "video_id",
    "task",
    "t0_seconds",
    "question",
    "answer",
    "answer_text",
    "options",
    "raw_meta",
})


def _all_numeric_options(options: Sequence[str] | None) -> bool:
    if not options:
        return False
    for opt in options:
        tok = str(opt).strip().lower()
        if not (tok.isdigit() or tok in _NUMERIC_WORD_SET):
            return False
    return True


def _resolve_ovo_answer_text(item: Mapping[str, Any]) -> str:
    if item.get("answer_text"):
        return str(item["answer_text"]).strip()
    raw = item.get("raw_meta") or {}
    if raw.get("answer"):
        return str(raw["answer"]).strip()
    opts = item.get("options") or raw.get("options") or []
    ans = str(item.get("answer", "")).strip().upper()
    if len(ans) == 1 and "A" <= ans <= "Z":
        idx = ord(ans) - 65
        if 0 <= idx < len(opts):
            return str(opts[idx]).strip()
    return ans


def audit_question(item: Mapping[str, Any]) -> dict[str, Any]:
    """Audit a single question record strictly from annotation metadata (model-blind).

    Returns a dictionary containing:
      - sample_id, dataset, video_id, task, t0_seconds
      - audit_tier: 'strict_keep' | 'monotonic_yes_only' | 'exclude'
      - ultra_strict_keep: bool (stricter sensitivity tier)
      - broad_clean_order_keep: bool (for RVS-Movie multi-segment Order Judging sensitivity)
      - temporal_scope_clear: bool
      - gt_invariant_under_delay: bool
      - meets_protokv_c1_condition: bool
      - reasons: list[str]
      - revised_question: str | None (suggested wording fix when repairable without visual ambiguity)
    """
    # Strip anything outside ALLOWED_AUDIT_FIELDS to guarantee model-blind execution.
    safe = {k: item[k] for k in ALLOWED_AUDIT_FIELDS if k in item}
    dataset = str(safe["dataset"])
    sample_id = str(safe["sample_id"])
    video_id = str(safe["video_id"])
    task = str(safe["task"])
    t0 = float(safe["t0_seconds"])
    question = str(safe["question"]).strip()
    answer = str(safe["answer"]).strip()
    raw = safe.get("raw_meta") or {}
    options = safe.get("options") or raw.get("options")

    reasons: list[str] = []
    temporal_scope_clear = True
    gt_invariant = True
    ultra_strict = False
    broad_clean_order = False
    audit_tier = "strict_keep"
    revised_question: str | None = None

    if dataset == "ovo_bench":
        if task == "HLD":
            reasons.append("HLD_FUTURE_REVEAL")
            temporal_scope_clear = False
            gt_invariant = False
            audit_tier = "exclude"
        elif task == "EPM":
            ans_txt = _resolve_ovo_answer_text(safe)
            if ans_txt.lower() in {"no", "nothing", "none"}:
                reasons.append("EPM_NEGATIVE_EXISTENCE")
                gt_invariant = False
            if _HOW_MANY_RE.search(question) or _all_numeric_options(options):
                reasons.append("EPM_CUMULATIVE_COUNT")
                gt_invariant = False
            if _PRESENT_WHERE_RE.search(question):
                reasons.append("EPM_PRESENT_MUTABLE_LOCATION")
                temporal_scope_clear = False
                gt_invariant = False
            if reasons:
                audit_tier = "exclude"
            else:
                audit_tier = "strict_keep"
                ultra_strict = bool(_OVO_ANCHORED_OR_ATTR_RE.search(question))
                if not ultra_strict:
                    reasons.append("EPM_PAST_EPISODIC_KEEP_CHECK_REUSE")
        elif task == "ASI":
            audit_tier = "strict_keep"
            ultra_strict = True
        else:
            reasons.append(f"UNKNOWN_OVO_TASK:{task}")
            audit_tier = "exclude"
            gt_invariant = False

    elif dataset == "rvs_movie":
        gt_dur = float(raw.get("gt_duration", t0))
        starts_at_0 = abs(t0 - gt_dur) <= 5.0
        if task == "Whether Something Happened(Y/N)":
            if answer == "No":
                reasons.append("RVS_NEGATIVE_EXISTENCE")
                gt_invariant = False
            if _RVS_SHIFTING_SCOPE_RE.search(question):
                reasons.append("RVS_SHIFTING_GLOBAL_SCOPE")
                temporal_scope_clear = False
                gt_invariant = False
            if not starts_at_0:
                reasons.append("RVS_SUBSEGMENT_START_GT_0")
                temporal_scope_clear = False
            if _ORDER_CUE_RE.search(question) and answer == "Yes":
                reasons.append("RVS_MISLABELED_ORDER_IN_WHETHER")
            if answer == "No" or _RVS_SHIFTING_SCOPE_RE.search(question) or not starts_at_0:
                audit_tier = "exclude"
            else:
                # GT=Yes positive existence is monotonic under delay, but cannot be pooled
                # into a balanced Yes/No accuracy score after excluding GT=No.
                audit_tier = "monotonic_yes_only"
                reasons.append("RVS_MONOTONIC_YES_RECALL_ONLY")
        elif task == "Order Judging(Y/N)":
            if not _ORDER_CUE_RE.search(question):
                reasons.append("RVS_NOT_ORDER_QUESTION")
                gt_invariant = False
                temporal_scope_clear = False
            if _RVS_SHIFTING_SCOPE_RE.search(question):
                reasons.append("RVS_SHIFTING_GLOBAL_SCOPE")
                temporal_scope_clear = False
                gt_invariant = False
            if not starts_at_0:
                reasons.append("RVS_SUBSEGMENT_START_GT_0")
                temporal_scope_clear = False
            if not _ORDER_CUE_RE.search(question) or _RVS_SHIFTING_SCOPE_RE.search(question):
                audit_tier = "exclude"
            elif not starts_at_0:
                audit_tier = "exclude"
                broad_clean_order = True
            else:
                audit_tier = "strict_keep"
                ultra_strict = True
                broad_clean_order = True
        else:
            reasons.append(f"UNAUDITED_RVS_TASK:{task}")
            audit_tier = "exclude"
            gt_invariant = False

    elif dataset == "rvs_ego":
        start_time = float(raw.get("start_time", 0.0))
        starts_at_0 = start_time <= 1e-6
        if task == "Whether Something Happened(Y/N)":
            if answer == "No":
                reasons.append("RVS_NEGATIVE_EXISTENCE")
                gt_invariant = False
            if not starts_at_0:
                reasons.append("RVS_SUBSEGMENT_START_GT_0")
                temporal_scope_clear = False
            if _RVS_SHIFTING_SCOPE_RE.search(question) or _RVS_CLIP_LOCAL_RE.search(question):
                reasons.append("RVS_SHIFTING_OR_CLIP_LOCAL_SCOPE")
                temporal_scope_clear = False
            if answer == "No" or not starts_at_0 or _RVS_SHIFTING_SCOPE_RE.search(question):
                audit_tier = "exclude"
            else:
                audit_tier = "monotonic_yes_only"
                reasons.append("RVS_MONOTONIC_YES_RECALL_ONLY")
        elif task == "Order Judging(Y/N)":
            if not _ORDER_CUE_RE.search(question):
                reasons.append("RVS_NOT_ORDER_QUESTION")
                gt_invariant = False
                temporal_scope_clear = False
            if _RVS_SHIFTING_SCOPE_RE.search(question):
                reasons.append("RVS_SHIFTING_GLOBAL_SCOPE")
                temporal_scope_clear = False
                gt_invariant = False
            if not starts_at_0:
                reasons.append("RVS_SUBSEGMENT_START_GT_0")
                temporal_scope_clear = False
                gt_invariant = False
            if _RVS_CLIP_LOCAL_RE.search(question):
                reasons.append("RVS_CLIP_LOCAL_WORDING")
            if video_id in RVS_EGO_CYCLIC_LOOP_VIDEOS:
                reasons.append("RVS_EGO_CYCLIC_REPEATED_ACTIVITY")
            if not starts_at_0 or not _ORDER_CUE_RE.search(question) or _RVS_SHIFTING_SCOPE_RE.search(question):
                audit_tier = "exclude"
            else:
                audit_tier = "strict_keep"
                broad_clean_order = True
                ultra_strict = (
                    video_id not in RVS_EGO_CYCLIC_LOOP_VIDEOS
                    and not bool(_RVS_CLIP_LOCAL_RE.search(question))
                )
        else:
            reasons.append(f"UNAUDITED_RVS_TASK:{task}")
            audit_tier = "exclude"
            gt_invariant = False

    elif dataset == "mlvu":
        # Visual verification of the held-out Ego4D distractor tail (742355b3, 0..600s)
        # confirmed it exclusively shows outdoor plant watering with a garden hose.
        # Check shifting endpoint wording, underspecified entity references, and any
        # semantic overlap between the question/options and plant/flower watering.
        mlvu_text_blob = question + " " + " ".join(str(o) for o in (options or ()))
        if _MLVU_SHIFTING_END_RE.search(question):
            reasons.append("MLVU_SHIFTING_END_REFERENCE")
            temporal_scope_clear = False
            gt_invariant = False
            audit_tier = "exclude"
            revised_question = _MLVU_SHIFTING_END_RE.sub(
                "At the end of the main video (before any unrelated outdoor garden-watering footage)",
                question,
            )
        if _MLVU_UNDERSPECIFIED_ENTITY_RE.search(question):
            reasons.append("MLVU_UNDERSPECIFIED_ENTITY")
            temporal_scope_clear = False
            audit_tier = "exclude"
        if _MLVU_DISTRACTOR_TAIL_OVERLAP_RE.search(mlvu_text_blob):
            reasons.append("MLVU_DISTRACTOR_TAIL_OVERLAP")
            gt_invariant = False
            audit_tier = "exclude"
        if not reasons:
            audit_tier = "strict_keep"
            ultra_strict = True
    else:
        raise ValueError(f"Unsupported dataset for delay audit: {dataset}")

    meets_c1 = temporal_scope_clear and gt_invariant and (audit_tier in ("strict_keep", "monotonic_yes_only"))
    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "video_id": video_id,
        "task": task,
        "t0_seconds": t0,
        "question": question,
        "answer": answer,
        "audit_tier": audit_tier,
        "ultra_strict_keep": ultra_strict,
        "broad_clean_order_keep": broad_clean_order,
        "temporal_scope_clear": temporal_scope_clear,
        "gt_invariant_under_delay": gt_invariant,
        "meets_protokv_c1_condition": meets_c1,
        "reasons": reasons,
        "revised_question": revised_question,
    }


def audit_question_set(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Audit a collection of questions and return per-question verdicts and aggregate counts."""
    decisions = [audit_question(item) for item in items]
    tier_counts = dict(sorted(Counter(d["audit_tier"] for d in decisions).items()))
    reason_counts = dict(sorted(Counter(r for d in decisions for r in d["reasons"]).items()))
    by_task: dict[str, dict[str, int]] = {}
    for d in decisions:
        t = d["task"]
        by_task.setdefault(t, Counter())
        by_task[t][d["audit_tier"]] += 1
    return {
        "total_questions": len(decisions),
        "tier_counts": tier_counts,
        "strict_keep_count": sum(1 for d in decisions if d["audit_tier"] == "strict_keep"),
        "ultra_strict_keep_count": sum(1 for d in decisions if d["ultra_strict_keep"]),
        "broad_clean_order_keep_count": sum(1 for d in decisions if d["broad_clean_order_keep"]),
        "monotonic_yes_only_count": sum(1 for d in decisions if d["audit_tier"] == "monotonic_yes_only"),
        "exclude_count": sum(1 for d in decisions if d["audit_tier"] == "exclude"),
        "reason_counts": reason_counts,
        "by_task": {t: dict(sorted(c.items())) for t, c in sorted(by_task.items())},
        "decisions": decisions,
    }


def filter_records_by_sample_ids(
    records: Sequence[Mapping[str, Any]],
    allowed_sample_ids: set[str] | frozenset[str],
) -> list[dict[str, Any]]:
    """Filter evaluation records to an exact pre-registered sample_id set across all modes/delays."""
    return [dict(r) for r in records if str(r["sample_id"]) in allowed_sample_ids]


def apply_delay_audit_to_manifest(
    manifest: Mapping[str, Any],
    *,
    audit_mode: str = "strict",
    revise_repairable_prompts: bool = False,
) -> dict[str, Any]:
    """Filter a delayed-query manifest using strictly model-blind audit rules.

    Preserves the input manifest untouched (returns a new dictionary) and records
    every kept and excluded question with deterministic rule codes.

    Args:
      manifest: Output dictionary from ``delayed_query_manifests.build_*_manifest``.
      audit_mode: ``"none"`` (no filtering), ``"strict"`` (balanced delay-invariant
        ``strict_keep`` set), or ``"ultra_strict"`` (stricter sensitivity tier).
      revise_repairable_prompts: If True, questions flagged solely with a repairable
        wording issue (``revised_question is not None``, e.g., ``mlvu-plotQA-22``)
        have their ``question`` and ``prompt`` updated and are retained instead of
        excluded. Default is False so original prompt wording stays uniform.
    """
    if audit_mode not in ("none", "strict", "ultra_strict"):
        raise ValueError(f"Unsupported audit_mode: {audit_mode}")
    if audit_mode == "none":
        return dict(manifest)

    dataset = str(manifest["dataset"])
    all_decisions: list[dict[str, Any]] = []
    excluded_records: list[dict[str, Any]] = []
    revised_records: list[dict[str, Any]] = []
    new_episodes: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()
    total_q = 0

    for ep in manifest["episodes"]:
        kept_qs: list[dict[str, Any]] = []
        for q in ep["questions"]:
            audit_input = {
                "dataset": dataset,
                "sample_id": q["sample_id"],
                "video_id": ep["video_id"],
                "task": q["task"],
                "t0_seconds": q["t0_seconds"],
                "question": q["question"],
                "answer": q["answer"],
                "answer_text": q.get("answer_text"),
                "options": q.get("options"),
                "raw_meta": q.get("raw_meta") or {},
            }
            dec = audit_question(audit_input)
            all_decisions.append(dec)

            repaired = False
            if (
                revise_repairable_prompts
                and dec["audit_tier"] == "exclude"
                and dec["revised_question"] is not None
                and dec["reasons"] == ["MLVU_SHIFTING_END_REFERENCE"]
            ):
                repaired = True

            if audit_mode == "strict":
                keep = (dec["audit_tier"] == "strict_keep") or repaired
            else:
                keep = bool(dec["ultra_strict_keep"]) or repaired

            if not keep:
                excluded_records.append({
                    "sample_id": dec["sample_id"],
                    "video_id": dec["video_id"],
                    "task": dec["task"],
                    "audit_tier": dec["audit_tier"],
                    "reasons": dec["reasons"],
                })
                dec["kept"] = False
                dec["revised"] = False
                continue

            dec["kept"] = True
            dec["revised"] = repaired
            q_out = dict(q)
            q_out["audit"] = {
                "audit_mode": audit_mode,
                "audit_tier": "revised_keep" if repaired else dec["audit_tier"],
                "ultra_strict_keep": True if repaired else dec["ultra_strict_keep"],
                "reasons": dec["reasons"],
                "revised": repaired,
            }
            if repaired:
                old_q = q_out["question"]
                new_q = str(dec["revised_question"])
                q_out["original_question"] = old_q
                q_out["question"] = new_q
                if isinstance(q_out.get("prompt"), str):
                    q_out["prompt"] = q_out["prompt"].replace(old_q, new_q, 1)
                revised_records.append({
                    "sample_id": dec["sample_id"],
                    "original_question": old_q,
                    "revised_question": new_q,
                    "reasons": dec["reasons"],
                })
            kept_qs.append(q_out)
            task_counts[str(q_out["task"])] += 1
            total_q += 1

        if kept_qs:
            ep_out = dict(ep)
            ep_out["questions"] = kept_qs
            new_episodes.append(ep_out)

    sample_to_video = {
        str(q["sample_id"]): str(ep["video_id"])
        for ep in new_episodes
        for q in ep["questions"]
    }
    out = dict(manifest)
    out["episodes"] = new_episodes
    out["total_questions"] = total_q
    out["total_videos"] = len(new_episodes)
    out["task_counts"] = dict(sorted(task_counts.items()))
    out["power_profile"] = compute_power_profile(sample_to_video)
    out["delay_audit"] = {
        "audit_mode": audit_mode,
        "revise_repairable_prompts": revise_repairable_prompts,
        "original_total_questions": len(all_decisions),
        "kept_questions": total_q,
        "excluded_questions_count": len(excluded_records),
        "revised_questions_count": len(revised_records),
        "reason_counts": dict(sorted(Counter(r for d in all_decisions for r in d["reasons"]).items())),
        "excluded_questions": excluded_records,
        "revised_questions": revised_records,
        "all_decisions": [
            {
                "sample_id": d["sample_id"],
                "video_id": d["video_id"],
                "task": d["task"],
                "t0_seconds": d["t0_seconds"],
                "audit_tier": d["audit_tier"],
                "ultra_strict_keep": d["ultra_strict_keep"],
                "broad_clean_order_keep": d["broad_clean_order_keep"],
                "temporal_scope_clear": d["temporal_scope_clear"],
                "gt_invariant_under_delay": d["gt_invariant_under_delay"],
                "meets_protokv_c1_condition": d["meets_protokv_c1_condition"],
                "kept": bool(d.get("kept", False)),
                "revised": bool(d.get("revised", False)),
                "reasons": list(d["reasons"]),
            }
            for d in all_decisions
        ],
    }
    return out


# ---------------------------------------------------------------------------
# Standardized Evaluation & Reporting Pipeline

def _mean_or_none(vals: Sequence[float | None]) -> float | None:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(sum(clean) / len(clean)) if clean else None


def _median_or_none(vals: Sequence[float | None]) -> float | None:
    clean = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    if not clean:
        return None
    mid = len(clean) // 2
    if len(clean) % 2 == 1:
        return float(clean[mid])
    return float(0.5 * (clean[mid - 1] + clean[mid]))


def exact_mcnemar_p(a_only: int, b_only: int) -> float:
    """Exact two-sided binomial McNemar p-value for paired discordant counts."""
    n = int(a_only) + int(b_only)
    if n == 0:
        return 1.0
    k = min(int(a_only), int(b_only))
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return float(min(1.0, 2.0 * tail))


def compute_roc_auc(labels: Sequence[int], scores: Sequence[float]) -> float | None:
    """Exact Mann-Whitney / trapezoidal ROC-AUC with mid-rank tie handling."""
    pos = [float(s) for y, s in zip(labels, scores) if int(y) == 1 and math.isfinite(float(s))]
    neg = [float(s) for y, s in zip(labels, scores) if int(y) == 0 and math.isfinite(float(s))]
    if not pos or not neg:
        return None
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return float(wins / (len(pos) * len(neg)))


def video_cluster_bootstrap_ci(
    values_by_video: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 10000,
    seed: int = 0,
) -> dict[str, float | int | None]:
    """Video-cluster bootstrap 95% CI accounting for multiple questions per video."""
    videos = sorted(k for k, v in values_by_video.items() if len(v) > 0)
    if len(videos) < 2:
        return {
            "ci95_low": None,
            "ci95_high": None,
            "n_videos": len(videos),
            "n_boot": int(n_boot),
        }
    rng = random.Random(seed)
    vid_sums = [float(sum(values_by_video[v])) for v in videos]
    vid_lens = [len(values_by_video[v]) for v in videos]
    means: list[float] = []
    n_vid = len(videos)
    randrange = rng.randrange
    for _ in range(n_boot):
        s = 0.0
        n = 0
        for _ in range(n_vid):
            idx = randrange(n_vid)
            s += vid_sums[idx]
            n += vid_lens[idx]
        if n > 0:
            means.append(s / n)
    means.sort()
    return {
        "ci95_low": float(means[int(0.025 * len(means))]),
        "ci95_high": float(means[min(len(means) - 1, int(0.975 * len(means)))]),
        "n_videos": n_vid,
        "n_boot": int(n_boot),
    }


def video_cluster_sign_flip_p(
    diffs_by_video: Mapping[str, Sequence[float]],
    *,
    n_perm: int = 10000,
    seed: int = 0,
) -> float:
    """Two-sided cluster-level paired sign-flip permutation p-value over video sums."""
    vid_sums = [float(sum(diffs_by_video[k])) for k in sorted(diffs_by_video) if len(diffs_by_video[k]) > 0]
    obs = abs(sum(vid_sums))
    if obs < 1e-12 or not vid_sums:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = 0.0
        for x in vid_sums:
            s += x if rng.random() < 0.5 else -x
        if abs(s) >= obs - 1e-12:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def compute_power_profile(
    sample_to_video: Mapping[str, str],
    *,
    discordant_rate: float = 0.25,
    icc: float = 0.15,
    z_alpha_two_sided: float = 1.959963984540054,
    z_beta: float = 0.8416212335729143,
) -> dict[str, float | int | None]:
    """Compute cluster-adjusted precision and minimum detectable effect (MDE) profile.

    Uses Kish's cluster design effect:
      DEFF = 1 + ((sum(m_i^2) / N) - 1) * icc
    where m_i is the number of questions in video i and N = sum(m_i).
    """
    n_q = len(sample_to_video)
    if n_q == 0:
        return {
            "n_questions": 0,
            "n_videos": 0,
            "mean_questions_per_video": None,
            "max_questions_per_video": 0,
            "assumed_icc": float(icc),
            "kish_design_effect": None,
            "effective_sample_size": 0.0,
            "single_prop_ci95_half_width_pp": None,
            "paired_diff_ci95_half_width_pp": None,
            "paired_mde_80_power_pp": None,
            "assumed_discordant_rate": float(discordant_rate),
        }
    counts = Counter(sample_to_video.values())
    n_vid = len(counts)
    sizes = list(counts.values())
    mean_m = n_q / n_vid
    max_m = max(sizes)
    m_eff_cluster = sum(m * m for m in sizes) / n_q
    deff = 1.0 + max(0.0, m_eff_cluster - 1.0) * float(icc)
    n_eff = n_q / deff
    # Worst-case single proportion SE (p=0.5) and paired diff SE (Var(d) <= discordant_rate)
    se_prop = math.sqrt(0.25 / n_eff)
    se_paired = math.sqrt(float(discordant_rate) / n_eff)
    return {
        "n_questions": n_q,
        "n_videos": n_vid,
        "mean_questions_per_video": round(mean_m, 4),
        "max_questions_per_video": max_m,
        "assumed_icc": float(icc),
        "kish_design_effect": round(deff, 4),
        "effective_sample_size": round(n_eff, 2),
        "single_prop_ci95_half_width_pp": round(z_alpha_two_sided * se_prop * 100.0, 2),
        "paired_diff_ci95_half_width_pp": round(z_alpha_two_sided * se_paired * 100.0, 2),
        "paired_mde_80_power_pp": round((z_alpha_two_sided + z_beta) * se_paired * 100.0, 2),
        "assumed_discordant_rate": float(discordant_rate),
    }


def _expand_alt_mass_bias_records(
    records: Sequence[Mapping[str, Any]],
    *,
    mode_key: str = "mode",
) -> list[dict[str, Any]]:
    """Expand read-only alt_mass_bias_results into separate virtual mode records."""
    expanded: list[dict[str, Any]] = []
    for r in records:
        base = dict(r)
        alts = base.get("alt_mass_bias_results") or {}
        expanded.append(base)
        for alt_bias, alt_data in alts.items():
            clone = dict(base)
            clone[mode_key] = f"{base[mode_key]}_{alt_bias}"
            for k, v in alt_data.items():
                clone[k] = v
            clone["alt_mass_bias_results"] = {}
            expanded.append(clone)
    return expanded


def assert_uniform_sample_ids(
    records: Sequence[Mapping[str, Any]],
    expected_sample_ids: set[str] | frozenset[str] | Sequence[str] | None = None,
    *,
    mode_key: str = "mode",
    allow_t0_only_modes: Sequence[str] = ("full_t0",),
    label: str = "eval",
) -> dict[str, Any]:
    """Enforce identical sample_id coverage with zero duplicates across all modes & delays.

    Non-oracle modes must all share the exact same set of delays and the exact same
    ``sample_id`` set at every delay. Modes in ``allow_t0_only_modes`` (e.g., ``full_t0``)
    may appear only at delay ``0.0``, where they must still match the exact same
    ``sample_id`` set.
    """
    if not records:
        raise ValueError(f"[{label}] No evaluation records provided.")

    by_md_list: dict[tuple[str, float], list[str]] = defaultdict(list)
    sample_to_video: dict[str, str] = {}
    for r in records:
        mode = str(r[mode_key])
        dl = round(float(r.get("delay_seconds", 0.0)), 6)
        sid = str(r["sample_id"])
        by_md_list[(mode, dl)].append(sid)
        if "video_id" in r:
            vid = str(r["video_id"])
            if sid in sample_to_video and sample_to_video[sid] != vid:
                raise ValueError(
                    f"[{label}] Inconsistent video_id for sample_id={sid}: "
                    f"{sample_to_video[sid]} vs {vid}"
                )
            sample_to_video[sid] = vid

    # Check duplicates within any (mode, delay)
    for (mode, dl), sids in sorted(by_md_list.items()):
        if len(sids) != len(set(sids)):
            dups = sorted(sid for sid, c in Counter(sids).items() if c > 1)
            raise ValueError(
                f"[{label}] Duplicate sample_ids for mode={mode}, delay={dl}: "
                f"{len(dups)} duplicates (e.g. {dups[:5]})"
            )

    if expected_sample_ids is not None:
        ref_ids = {str(s) for s in expected_sample_ids}
        if not ref_ids:
            raise ValueError(f"[{label}] expected_sample_ids must be non-empty.")
    else:
        first_key = sorted(by_md_list.keys())[0]
        ref_ids = set(by_md_list[first_key])

    delays_by_mode: dict[str, list[float]] = defaultdict(list)
    for (mode, dl), sids in sorted(by_md_list.items()):
        seen = set(sids)
        if seen != ref_ids:
            missing = sorted(ref_ids - seen)
            extra = sorted(seen - ref_ids)
            raise ValueError(
                f"[{label}] Non-uniform sample_id set for mode={mode}, delay={dl}: "
                f"missing={len(missing)} ({missing[:5]}), extra={len(extra)} ({extra[:5]})"
            )
        delays_by_mode[mode].append(dl)

    t0_only = set(allow_t0_only_modes)
    non_t0_delays = {
        mode: sorted(dls) for mode, dls in delays_by_mode.items() if mode not in t0_only
    }
    if non_t0_delays:
        ref_delays = next(iter(non_t0_delays.values()))
        for mode, dls in sorted(non_t0_delays.items()):
            if dls != ref_delays:
                raise ValueError(
                    f"[{label}] Mode {mode!r} has delays {dls} != reference delays {ref_delays}"
                )
    for mode in sorted(t0_only & set(delays_by_mode)):
        if delays_by_mode[mode] != [0.0]:
            raise ValueError(
                f"[{label}] t0-only mode {mode!r} has non-zero delays {delays_by_mode[mode]}"
            )

    sorted_ids = sorted(ref_ids)
    digest = hashlib.sha256(json.dumps(sorted_ids).encode("utf-8")).hexdigest()
    return {
        "label": label,
        "uniform": True,
        "sample_count": len(sorted_ids),
        "video_count": len(set(sample_to_video.values())),
        "modes": sorted(delays_by_mode.keys()),
        "delays_by_mode": {k: sorted(v) for k, v in sorted(delays_by_mode.items())},
        "sample_ids_sha256": digest,
    }
