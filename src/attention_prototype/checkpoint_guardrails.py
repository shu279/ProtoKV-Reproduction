"""Shared checkpoint identity, resume validation, provenance, and plan completeness guardrails.

Used across evaluation runners to enforce:
  1. Canonical ``identity_sha256`` covering manifest content, active video IDs,
     question set, delays, model + revision, memory config, seed, fps,
     preprocessing, resolution, budget, prompt style, base & effective
     ``max_new_tokens``, diagnostic arms, and relevant module code SHA256.
  2. Strict resume validation (atomic writes; fail loudly on identity mismatch,
     corrupt JSON, or legacy checkpoints lacking ``identity_sha256``).
  3. Append-only per-launch provenance history (never overwriting prior launches).
  4. Strict manifest/plan completeness verification (missing rows, missing arms,
     duplicates, unexpected/stale rows, heterogeneous per-question delays,
     ``--max-videos``/``--delays`` subsets, 0m-only ``full_t0``, and diagnostic arms).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Mapping, Sequence


_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

_CORE_CODE_FILES: tuple[str, ...] = (
    "protokv.py",
    "protokv_backend.py",
    "protokv_diagnostics.py",
    "video_backend.py",
    "llava_ov_backend.py",
    "delayed_query_eval.py",
    "checkpoint_guardrails.py",
)


class CheckpointValidationError(ValueError):
    """Raised when a checkpoint cannot be safely reused on resume."""


class PlanCompletenessError(ValueError):
    """Raised when aggregated records fail strict manifest/plan completeness checks."""


def is_valid_sha256_hex(value: Any) -> bool:
    """Return True iff ``value`` is a lowercase 64-character hex SHA256 digest."""
    return isinstance(value, str) and bool(_SHA256_HEX_RE.match(value))


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def _to_plain(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_plain(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _to_plain(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_to_plain(v) for v in obj]
    if isinstance(obj, set):
        return sorted(_to_plain(v) for v in obj)
    return str(obj)


def hash_file_sha256(path: Path | str) -> str:
    """Compute SHA256 hex digest of a file on disk."""
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_manifest_content(manifest_path_or_dict: Path | str | Mapping[str, Any]) -> str:
    """Compute deterministic SHA256 of manifest content (file bytes or canonical JSON dict)."""
    if isinstance(manifest_path_or_dict, Mapping):
        return hashlib.sha256(_canonical_json_bytes(_to_plain(manifest_path_or_dict))).hexdigest()
    p = Path(manifest_path_or_dict)
    if p.is_file():
        return hash_file_sha256(p)
    raise FileNotFoundError(f"Manifest path does not exist: {p}")


def compute_code_version(extra_paths: Sequence[Path | str] = ()) -> dict[str, str]:
    """Return mapping of relevant source/runner file names to SHA256 content digests."""
    pkg_dir = Path(__file__).resolve().parent
    hashes: dict[str, str] = {}
    for name in _CORE_CODE_FILES:
        p = pkg_dir / name
        if p.is_file():
            hashes[name] = hash_file_sha256(p)
    for raw in extra_paths:
        p = Path(raw).resolve()
        if p.is_file():
            hashes[p.name] = hash_file_sha256(p)
    return dict(sorted(hashes.items()))


def compute_effective_max_new_tokens(
    episodes: Sequence[Mapping[str, Any]],
    *,
    base_default: int,
    override: int | None = None,
) -> dict[str, Any]:
    """Return distinct base default vs effective question-level ``max_new_tokens`` summary."""
    base_int = int(base_default)
    eff_vals: set[int] = set()
    for ep in episodes:
        for q in ep.get("questions", []):
            if override is not None:
                eff_vals.add(int(override))
            else:
                eff_vals.add(int(q.get("max_new_tokens", base_int)))
    if not eff_vals:
        eff_vals.add(int(override) if override is not None else base_int)
    sorted_vals = sorted(eff_vals)
    return {
        "base_default_max_new_tokens": base_int,
        "override_max_new_tokens": int(override) if override is not None else None,
        "effective_max_new_tokens_values": sorted_vals,
        "effective_max_new_tokens_min": sorted_vals[0],
        "effective_max_new_tokens_max": sorted_vals[-1],
    }


def canonicalize_question_set(
    episodes: Sequence[Mapping[str, Any]],
    *,
    delays_override: Sequence[float] | None = None,
    only_zero_delay: bool = False,
) -> dict[str, Any]:
    """Summarize and hash the exact active (video_ids, questions, delays) set."""
    video_ids = [str(ep["video_id"]) for ep in episodes]
    allowed_delays = [float(d) for d in delays_override] if delays_override is not None else None

    canonical_questions: list[dict[str, Any]] = []
    all_delays: set[float] = set()
    for ep in episodes:
        vid = str(ep["video_id"])
        for q in ep.get("questions", []):
            if only_zero_delay:
                q_delays = [0.0]
            else:
                raw_delays = [float(d) for d in q.get("delays_seconds", [0.0])]
                if allowed_delays is not None:
                    q_delays = [
                        d for d in raw_delays
                        if any(math.isclose(d, a, abs_tol=1e-6) for a in allowed_delays)
                    ]
                else:
                    q_delays = raw_delays
                if not q_delays:
                    continue
            rounded_delays = sorted({round(float(d), 3) for d in q_delays})
            all_delays.update(rounded_delays)
            canonical_questions.append({
                "video_id": vid,
                "sample_id": str(q["sample_id"]),
                "t0_seconds": round(float(q.get("t0_seconds", 0.0)), 6),
                "delays_seconds": rounded_delays,
                "prompt": str(q.get("prompt", "")),
                "answer": str(q.get("answer", "")),
                "scoring": str(q.get("scoring", "")),
                "max_new_tokens": q.get("max_new_tokens"),
            })

    canonical_questions.sort(key=lambda x: (x["video_id"], x["sample_id"]))
    q_sha = hashlib.sha256(_canonical_json_bytes(canonical_questions)).hexdigest()
    sids_sha = hashlib.sha256(
        _canonical_json_bytes([(q["video_id"], q["sample_id"], q["delays_seconds"]) for q in canonical_questions])
    ).hexdigest()
    return {
        "video_ids": video_ids,
        "video_count": len(video_ids),
        "question_count": len(canonical_questions),
        "delays_seconds": sorted(all_delays),
        "question_set_sha256": q_sha,
        "sample_ids_sha256": sids_sha,
    }


def compute_run_identity(
    *,
    runner: str,
    mode: str,
    manifest_path_or_dict: Path | str | Mapping[str, Any] | None = None,
    manifest_sha256: str | None = None,
    episodes: Sequence[Mapping[str, Any]] | None = None,
    video_ids: Sequence[str] | None = None,
    delays: Sequence[float] | None = None,
    delays_override: Sequence[float] | None = None,
    only_zero_delay: bool = False,
    model_id: str | None = None,
    model_revision: str | None = None,
    model_config: Any = None,
    memory_config: Any = None,
    seed: int | None = None,
    fps: float | None = None,
    preprocessing_mode: str | None = None,
    raw_token_cap: int | None = None,
    resolution: Mapping[str, Any] | None = None,
    budget_tokens: int | None = None,
    prompt_style: str | None = None,
    base_max_new_tokens: int | None = None,
    effective_max_new_tokens: Any = None,
    alt_mass_bias_modes: Sequence[str] = (),
    code_version: Mapping[str, str] | None = None,
    extra_code_paths: Sequence[Path | str] = (),
    stage: str | None = None,
    arm: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any], str]:
    """Compute canonical ``(identity_spec, identity_sha256)`` for checkpoint validation."""
    if manifest_sha256 is None and manifest_path_or_dict is not None:
        manifest_sha256 = hash_manifest_content(manifest_path_or_dict)

    q_summary: dict[str, Any] | None = None
    if episodes is not None:
        q_summary = canonicalize_question_set(
            episodes,
            delays_override=delays_override,
            only_zero_delay=only_zero_delay,
        )

    eff_video_ids = (
        [str(v) for v in video_ids]
        if video_ids is not None
        else (q_summary["video_ids"] if q_summary is not None else [])
    )

    if delays is not None:
        eff_delays = sorted({round(float(d), 3) for d in delays})
    elif delays_override is not None:
        eff_delays = sorted({round(float(d), 3) for d in delays_override})
    elif q_summary is not None:
        eff_delays = q_summary["delays_seconds"]
    else:
        eff_delays = []

    model_dict = _to_plain(model_config) if model_config is not None else {}
    if model_id is None and isinstance(model_dict, dict):
        model_id = model_dict.get("model_id")
    if model_revision is None and isinstance(model_dict, dict):
        model_revision = model_dict.get("revision")
    if seed is None and isinstance(model_dict, dict):
        seed = model_dict.get("seed")
    if base_max_new_tokens is None and isinstance(model_dict, dict) and "max_new_tokens" in model_dict:
        base_max_new_tokens = int(model_dict["max_new_tokens"])
    if resolution is None and isinstance(model_dict, dict):
        res_tmp = {}
        for rk in ("min_pixels", "max_pixels"):
            if rk in model_dict:
                res_tmp[rk] = model_dict[rk]
        resolution = res_tmp or None

    if code_version is None:
        eff_code_version = compute_code_version(extra_paths=extra_code_paths)
    else:
        eff_code_version = {str(k): str(v) for k, v in sorted(code_version.items())}

    identity_spec: dict[str, Any] = {
        "schema_version": "checkpoint_identity_v1",
        "runner": str(runner),
        "stage": stage,
        "arm": arm,
        "mode": str(mode),
        "manifest_sha256": manifest_sha256,
        "video_ids": eff_video_ids,
        "question_set": q_summary,
        "delays_seconds": eff_delays,
        "model_id": model_id,
        "model_revision": model_revision,
        "model_config": model_dict,
        "memory_config": _to_plain(memory_config),
        "seed": seed,
        "fps": round(float(fps), 6) if fps is not None else None,
        "preprocessing_mode": preprocessing_mode,
        "raw_token_cap": int(raw_token_cap) if raw_token_cap is not None else None,
        "resolution": _to_plain(resolution),
        "budget_tokens": int(budget_tokens) if budget_tokens is not None else None,
        "prompt_style": prompt_style,
        "base_max_new_tokens": int(base_max_new_tokens) if base_max_new_tokens is not None else None,
        "effective_max_new_tokens": _to_plain(effective_max_new_tokens),
        "alt_mass_bias_modes": sorted(str(x) for x in alt_mass_bias_modes),
        "code_version": eff_code_version,
        "extra": _to_plain(extra) if extra else {},
    }
    digest = hashlib.sha256(_canonical_json_bytes(identity_spec)).hexdigest()
    return identity_spec, digest


def atomic_write_json(path: Path | str, payload: Any) -> Path:
    """Atomically write UTF-8 JSON with fsync + os.replace and allow_nan=False."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False, allow_nan=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def write_checkpoint_atomic(
    path: Path | str,
    payload: Mapping[str, Any],
    *,
    identity_sha256: str,
    identity_spec: Mapping[str, Any] | None = None,
) -> Path:
    """Stamp ``identity_sha256`` onto a checkpoint payload and write it atomically."""
    if not is_valid_sha256_hex(identity_sha256):
        raise ValueError(f"identity_sha256 must be a valid 64-hex SHA256 digest, got {identity_sha256!r}")
    out = dict(payload)
    out["identity_sha256"] = identity_sha256
    if identity_spec is not None:
        out["identity_spec"] = dict(identity_spec)
    return atomic_write_json(path, out)


def validate_checkpoint_for_resume(
    path: Path | str,
    expected_identity_sha256: str,
    *,
    allow_legacy_unhashed: bool = False,
    expected_video_id: str | None = None,
    expected_mode: str | None = None,
    mode_keys: Sequence[str] = ("mode", "arm", "variant", "arm_id"),
) -> dict[str, Any] | None:
    """Validate an existing checkpoint file for safe resume.

    Returns ``None`` if ``path`` does not exist.
    Returns the parsed checkpoint dict if and only if:
      - JSON is valid and decodes to a dict containing a ``records`` list (when present)
      - ``identity_sha256`` is a valid 64-hex string matching ``expected_identity_sha256``
        (unless ``allow_legacy_unhashed=True`` and ``identity_sha256`` is absent)
      - optional ``expected_video_id`` / ``expected_mode`` match.
    Otherwise raises ``CheckpointValidationError`` (subclass of ``ValueError``).
    """
    ckpt = Path(path)
    if not ckpt.exists():
        return None
    if not is_valid_sha256_hex(expected_identity_sha256):
        raise ValueError(f"expected_identity_sha256 must be a valid 64-hex SHA256, got {expected_identity_sha256!r}")

    try:
        raw_text = ckpt.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception as exc:
        raise CheckpointValidationError(f"Corrupt checkpoint JSON at {ckpt}: {exc}") from exc

    if not isinstance(data, dict):
        raise CheckpointValidationError(
            f"Corrupt checkpoint at {ckpt}: expected JSON object/dict, got {type(data).__name__}"
        )

    if "records" in data and not isinstance(data["records"], list):
        raise CheckpointValidationError(
            f"Corrupt checkpoint at {ckpt}: 'records' must be a list, got {type(data['records']).__name__}"
        )

    found_sha = data.get("identity_sha256")
    if found_sha is None or found_sha == "":
        if not allow_legacy_unhashed:
            raise CheckpointValidationError(
                f"Legacy checkpoint missing identity_sha256 at {ckpt}; refusing silent reuse. "
                "Re-run in a clean output dir or pass explicit overwrite."
            )
    else:
        if not is_valid_sha256_hex(found_sha):
            raise CheckpointValidationError(
                f"Invalid identity_sha256 format in checkpoint {ckpt}: {found_sha!r}"
            )
        if found_sha != expected_identity_sha256:
            raise CheckpointValidationError(
                f"Checkpoint identity_sha256 mismatch at {ckpt}: "
                f"found {found_sha} != expected {expected_identity_sha256}. "
                "Refusing to reuse stale checkpoint across changed config/code/manifest."
            )

    if expected_video_id is not None:
        found_vid = data.get("video_id")
        if found_vid is not None and str(found_vid) != str(expected_video_id):
            raise CheckpointValidationError(
                f"Checkpoint video_id mismatch at {ckpt}: found {found_vid!r} != expected {expected_video_id!r}"
            )

    if expected_mode is not None:
        found_modes = [str(data[k]) for k in mode_keys if data.get(k) is not None]
        if found_modes and str(expected_mode) not in found_modes:
            raise CheckpointValidationError(
                f"Checkpoint mode mismatch at {ckpt}: found {found_modes!r}, expected {expected_mode!r}"
            )

    return data


def append_launch_provenance(
    path: Path | str,
    entry: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Append a launch record to an append-only provenance history (JSON or JSONL).

    Never overwrites or drops prior launches. For ``.json`` files, preserves
    top-level fields of the latest launch alongside ``launch_history`` (full list).
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    if target.suffix == ".jsonl":
        history: list[dict[str, Any]] = []
        if target.exists():
            for line in target.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    history.append(json.loads(line))
        new_entry = {
            "launch_index": len(history),
            "recorded_at_utc": now_utc,
            **_to_plain(entry),
        }
        history.append(new_entry)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for row in history:
                    fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, target)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return history

    history = []
    if target.exists():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and isinstance(existing.get("launch_history"), list):
            history = list(existing["launch_history"])
        elif isinstance(existing, dict):
            legacy = dict(existing)
            legacy.setdefault("launch_index", 0)
            history = [legacy]
        elif isinstance(existing, list):
            history = list(existing)

    new_entry = {
        "launch_index": len(history),
        "recorded_at_utc": now_utc,
        **_to_plain(entry),
    }
    history.append(new_entry)
    combined = {
        **new_entry,
        "launch_count": len(history),
        "launch_history": history,
    }
    atomic_write_json(target, combined)
    return history


def build_expected_plan(
    episodes: Sequence[Mapping[str, Any]],
    *,
    modes: Sequence[str],
    delays_override: Sequence[float] | None = None,
    zero_delay_only_modes: Sequence[str] = ("full_t0",),
    diagnostic_modes_by_base: Mapping[str, Sequence[str]] | None = None,
    max_videos: int | None = None,
) -> set[tuple[str, float, str]]:
    """Build exact expected ``(mode, round(delay_seconds, 3), sample_id)`` key set from a manifest."""
    active_eps = list(episodes[: int(max_videos)]) if max_videos is not None else list(episodes)
    zero_only_set = {str(m) for m in zero_delay_only_modes}
    diag_map = diagnostic_modes_by_base or {}
    allowed_delays = [float(d) for d in delays_override] if delays_override is not None else None

    expected: set[tuple[str, float, str]] = set()
    for base_mode in modes:
        base_str = str(base_mode)
        expanded_modes = [base_str] + [str(dm) for dm in diag_map.get(base_str, ())]
        is_zero_only = base_str in zero_only_set
        for ep in active_eps:
            for q in ep.get("questions", []):
                sid = str(q["sample_id"])
                if is_zero_only:
                    q_delays = [0.0]
                else:
                    raw_delays = [float(d) for d in q.get("delays_seconds", [0.0])]
                    if allowed_delays is not None:
                        q_delays = [
                            d for d in raw_delays
                            if any(math.isclose(d, a, abs_tol=1e-6) for a in allowed_delays)
                        ]
                    else:
                        q_delays = raw_delays
                for d in q_delays:
                    d_key = round(float(d), 3)
                    for m_name in expanded_modes:
                        expected.add((m_name, d_key, sid))
    return expected


_CONFLICT_EXACT_FIELDS: tuple[str, ...] = (
    "video_id",
    "dataset",
    "task",
    "answer",
    "prediction",
    "parsed_answer",
    "lead_parsed_answer",
    "choice_prediction",
    "strict_correct",
    "official_correct",
    "nll_choice_correct",
    "judge_correct",
    "judge_pred",
    "judge_score",
    "judge_parse_ok",
    "lexical_exact",
    "degenerate_repetition",
)

_CONFLICT_FLOAT_FIELDS: tuple[str, ...] = (
    "token_f1",
    "lexical_token_f1",
    "lexical_rouge_l_f1",
)


def _extract_record_nll(rec: Mapping[str, Any]) -> float | None:
    val = rec.get("answer_nll")
    if val is None:
        val = rec.get("nll")
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def find_record_outcome_conflicts(
    rec_a: Mapping[str, Any],
    rec_b: Mapping[str, Any],
    *,
    allow_post_judge_enrichment_on_b: bool = False,
) -> list[str]:
    """Return human-readable conflict descriptions between two records for the same key.

    When ``allow_post_judge_enrichment_on_b=False`` (raw duplicate check), any
    disagreement on predictions, scores, correctness, NLL, or nested diagnostic
    entries is reported as a conflict.

    When ``allow_post_judge_enrichment_on_b=True`` (nested diagnostic payload
    ``rec_a`` vs preexisting expanded top-level diagnostic row ``rec_b``),
    legitimate post-judge fields added to ``rec_b`` (e.g. ``judge_*`` or
    recomputed ``lexical_*`` absent from ``rec_a``) are allowed, while any
    contradiction on ``prediction``, NLL, choice/parsed answer, judge fields,
    or (for binary or unjudged rows) ``strict_correct``/``official_correct`` is
    reported as a conflict.
    """
    diffs: list[str] = []

    is_binary = bool(
        rec_b.get(
            "is_binary",
            rec_a.get("is_binary", str(rec_b.get("task", rec_a.get("task", ""))).endswith("(Y/N)")),
        )
    )
    b_is_judged_open_ended = (not is_binary) and (rec_b.get("judge_correct") is not None)

    for field in _CONFLICT_EXACT_FIELDS:
        a_present = field in rec_a and rec_a[field] is not None
        b_present = field in rec_b and rec_b[field] is not None
        if allow_post_judge_enrichment_on_b:
            if not a_present or not b_present:
                continue
            if b_is_judged_open_ended and field in ("official_correct", "strict_correct"):
                continue
        else:
            if not a_present and not b_present:
                continue
        if rec_a.get(field) != rec_b.get(field):
            diffs.append(f"{field}: {rec_a.get(field)!r} != {rec_b.get(field)!r}")

    nll_a = _extract_record_nll(rec_a)
    nll_b = _extract_record_nll(rec_b)
    if allow_post_judge_enrichment_on_b:
        if nll_a is not None and nll_b is not None and not math.isclose(nll_a, nll_b, rel_tol=1e-6, abs_tol=1e-6):
            diffs.append(f"answer_nll: {nll_a!r} != {nll_b!r}")
    else:
        if (nll_a is None) != (nll_b is None) or (
            nll_a is not None and nll_b is not None and not math.isclose(nll_a, nll_b, rel_tol=1e-6, abs_tol=1e-6)
        ):
            diffs.append(f"answer_nll: {nll_a!r} != {nll_b!r}")

    for field in _CONFLICT_FLOAT_FIELDS:
        va = rec_a.get(field)
        vb = rec_b.get(field)
        if allow_post_judge_enrichment_on_b:
            if va is None or vb is None:
                continue
        else:
            if va is None and vb is None:
                continue
        if (va is None) != (vb is None):
            diffs.append(f"{field}: {va!r} != {vb!r}")
        elif va is not None and vb is not None:
            fa, fb = float(va), float(vb)
            if not (math.isfinite(fa) and math.isfinite(fb) and math.isclose(fa, fb, rel_tol=1e-6, abs_tol=1e-6)):
                diffs.append(f"{field}: {va!r} != {vb!r}")

    if not allow_post_judge_enrichment_on_b:
        alt_a = rec_a.get("alt_mass_bias_results") or rec_a.get("alt_mass_bias") or {}
        alt_b = rec_b.get("alt_mass_bias_results") or rec_b.get("alt_mass_bias") or {}
        if isinstance(alt_a, Mapping) and isinstance(alt_b, Mapping):
            if set(alt_a.keys()) != set(alt_b.keys()):
                diffs.append(f"alt_mass_bias keys: {sorted(alt_a.keys())!r} != {sorted(alt_b.keys())!r}")
            else:
                for ak in sorted(alt_a.keys()):
                    va_alt = alt_a[ak]
                    vb_alt = alt_b[ak]
                    if isinstance(va_alt, Mapping) and isinstance(vb_alt, Mapping):
                        sub_diffs = find_record_outcome_conflicts(
                            va_alt, vb_alt, allow_post_judge_enrichment_on_b=False
                        )
                        for sd in sub_diffs:
                            diffs.append(f"alt[{ak}].{sd}")
                    elif va_alt != vb_alt:
                        diffs.append(f"alt[{ak}]: {va_alt!r} != {vb_alt!r}")

    return diffs


def inspect_record_duplicates(
    records: Sequence[Mapping[str, Any]],
    *,
    mode_field: str = "mode",
    delay_field: str = "delay_seconds",
    sample_id_field: str = "sample_id",
) -> dict[str, Any]:
    """Detect both identical and conflicting duplicate canonical keys in ``records``."""
    grouped: dict[tuple[str, float, str], list[Mapping[str, Any]]] = {}
    for rec in records:
        key = (
            str(rec[mode_field]),
            round(float(rec.get(delay_field, 0.0)), 3),
            str(rec[sample_id_field]),
        )
        grouped.setdefault(key, []).append(rec)

    duplicates: dict[str, int] = {}
    conflicts: dict[str, list[str]] = {}
    for key, grp in sorted(grouped.items()):
        if len(grp) <= 1:
            continue
        label = f"{key[0]}|{key[1]}|{key[2]}"
        duplicates[label] = len(grp)
        ref = grp[0]
        key_diffs: list[str] = []
        for idx, other in enumerate(grp[1:], start=1):
            diffs = find_record_outcome_conflicts(ref, other, allow_post_judge_enrichment_on_b=False)
            if diffs:
                key_diffs.append(f"row#{idx}: " + "; ".join(diffs))
        if key_diffs:
            conflicts[label] = key_diffs

    return {
        "duplicate_count": len(duplicates),
        "conflicting_duplicate_count": len(conflicts),
        "duplicates": duplicates,
        "conflicts": conflicts,
    }


def verify_plan_completeness(
    records: Sequence[Mapping[str, Any]],
    expected_keys: set[tuple[str, float, str]] | Sequence[tuple[str, float, str]],
    *,
    mode_field: str = "mode",
    delay_field: str = "delay_seconds",
    sample_id_field: str = "sample_id",
    strict: bool = True,
    context: str = "",
) -> dict[str, Any]:
    """Verify exact 1-to-1 completeness between observed records and expected plan keys."""
    expected_set: set[tuple[str, float, str]] = {
        (str(m), round(float(d), 3), str(sid)) for (m, d, sid) in expected_keys
    }
    if not expected_set:
        raise PlanCompletenessError(f"{context + ': ' if context else ''}Expected plan key set is empty.")

    counts: Counter[tuple[str, float, str]] = Counter()
    present_modes: set[str] = set()
    for r in records:
        mode = str(r[mode_field])
        delay = round(float(r.get(delay_field, 0.0)), 3)
        sid = str(r[sample_id_field])
        counts[(mode, delay, sid)] += 1
        present_modes.add(mode)

    dup_info = inspect_record_duplicates(
        records,
        mode_field=mode_field,
        delay_field=delay_field,
        sample_id_field=sample_id_field,
    )

    expected_modes = sorted({m for (m, _, _) in expected_set})
    missing_modes = [m for m in expected_modes if m not in present_modes]
    missing = sorted(k for k in expected_set if counts.get(k, 0) == 0)
    extra = sorted(k for k in counts if k not in expected_set)
    duplicates = {f"{m}|{d}|{s}": c for (m, d, s), c in sorted(counts.items()) if c > 1}
    conflicts = dup_info["conflicts"]

    ok = (len(missing) == 0) and (len(extra) == 0) and (len(duplicates) == 0) and (len(conflicts) == 0)
    report: dict[str, Any] = {
        "ok": ok,
        "expected_count": len(expected_set),
        "actual_count": len(records),
        "expected_modes": expected_modes,
        "present_modes": sorted(present_modes),
        "missing_modes": missing_modes,
        "missing_count": len(missing),
        "extra_count": len(extra),
        "duplicate_count": len(duplicates),
        "conflicting_duplicate_count": len(conflicts),
        "missing_sample": [f"{m}|{d}|{s}" for (m, d, s) in missing[:10]],
        "extra_sample": [f"{m}|{d}|{s}" for (m, d, s) in extra[:10]],
        "duplicates_sample": dict(list(duplicates.items())[:10]),
        "conflicting_duplicates_sample": dict(list(conflicts.items())[:10]),
    }

    if strict and not ok:
        parts: list[str] = []
        if conflicts:
            parts.append(f"conflicting duplicates={len(conflicts)} (e.g. {list(conflicts.items())[:3]})")
        if missing_modes:
            parts.append(f"missing_modes={missing_modes}")
        if missing:
            parts.append(f"missing={len(missing)} (e.g. {report['missing_sample'][:3]})")
        if extra:
            parts.append(f"extra/unexpected={len(extra)} (e.g. {report['extra_sample'][:3]})")
        if duplicates:
            parts.append(f"duplicates={len(duplicates)} (e.g. {list(duplicates.items())[:3]})")
        prefix = f"[{context}] " if context else ""
        raise PlanCompletenessError(f"{prefix}Plan completeness check failed: " + ", ".join(parts))

    return report
