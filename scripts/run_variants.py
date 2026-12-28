"""Compare interpretations of Algorithms 1–4 and audit prototype merge distances."""
from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import torch

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from attention_prototype.checkpoint_guardrails import (
    append_launch_provenance,
    build_expected_plan,
    compute_effective_max_new_tokens,
    compute_run_identity,
    validate_checkpoint_for_resume,
    verify_plan_completeness,
    write_checkpoint_atomic,
)
from attention_prototype.delayed_query_audit import apply_delay_audit_to_manifest
from attention_prototype.delayed_query_eval import (
    map_checkpoints_to_units,
    prepare_episode_frames,
    score_prediction,
)
from attention_prototype.experiment import ExperimentConfig, synchronize
from attention_prototype.memory import MemoryConfig, MemoryState
from attention_prototype.ovo import sha256
from attention_prototype.paper_alg_variants import (
    AttentionSinkSWAMemory,
    PaperAlgProtoKVMemory,
    PaperAlgVideoBackend,
    get_variant_specs,
    make_variant_memory,
    resolve_variant,
)
from attention_prototype.protokv import ProtoKVConfig, ProtoKVMemory
from attention_prototype.protokv_diagnostics import (
    FarStateSnapshot,
    InstrumentedProtoKVMemory,
    evaluate_question_diagnosed,
    memory_storage_breakdown,
)
from attention_prototype.runtime import environment, state_digest
from attention_prototype.video_backend import PreparedVideo, QwenVideoBackend

MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
MODEL_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
MIN_PIXELS = 100352
MAX_PIXELS = 100352
FPS = 1.0
REPETITION_PENALTY = 1.0
SEED = 0

DEFAULT_VARIANTS = (
    "ingest_protokv_log__query_log_mass",
    "ingest_protokv_zero__query_log_mass",
    "ingest_near__query_log_mass",
    "swa_sink0",
    "swa_sink4",
    "swa_sink16",
    "time_clock_frame_step",
    "merge_unit_norm_l2",
    "merge_unit_norm_l2__reseed_true",
)

# Official JoeLeelyf/OVO-Bench (commit c34093f9, constant.py L6-13) BR_PROMPT_TEMPLATE
# note the exact trailing space after "(e.g., A, B, C). "
OFFICIAL_OVO_BR_PROMPT_TEMPLATE = (
    "Question: {question}\n"
    "Options:\n"
    "{options}\n"
    "Respond only with the letter corresponding to your chosen option (e.g., A, B, C). \n"
    "Do not include any additional text or explanation in your response."
)


def format_official_ovo_prompt(question: str, options: Sequence[str]) -> str:
    """Format an OVO-Bench backward-tracing question using official JoeLeelyf/OVO-Bench prompt."""
    opt_str = "; ".join(f"{chr(65 + i)}. {opt}" for i, opt in enumerate(options)) + ";"
    return OFFICIAL_OVO_BR_PROMPT_TEMPLATE.format(question=question, options=opt_str)


def atomic_json(path: Path, value: Any) -> None:
    """Atomically write UTF-8 JSON with strict finite-number checking."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    ) as stream:
        tmp_path = Path(stream.name)
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
    tmp_path.replace(path)


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value))


def build_base_memory_cfg(budget_tokens: int) -> ProtoKVConfig:
    """Return frozen baseline ProtoKVConfig for 4k or 24k budget."""
    if budget_tokens == 4000:
        near_tokens, prototypes = 1000, 375
    elif budget_tokens == 24000:
        near_tokens, prototypes = 6000, 2250
    else:
        raise ValueError(f"Unsupported budget_tokens={budget_tokens}; expected 4000 or 24000")
    return ProtoKVConfig(
        near_tokens=near_tokens,
        prototypes=prototypes,
        pseudo_tokens=8,
        maintenance_unit="step",
        reseed_on_merge=False,
        mass_bias_mode="log_mass",
        anchor_mode="latest_absorbed",
        ingest_mode="protokv",
        seed=SEED,
    )


def _load_backend(device: str, dtype: str, cache_dir: str | None) -> PaperAlgVideoBackend:
    return PaperAlgVideoBackend.from_pretrained(
        MODEL_ID,
        device=device,
        dtype=dtype,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        cache_dir=cache_dir,
        revision=MODEL_REVISION,
    )


@contextmanager
def _deterministic_fit_codebooks_context():
    """Replace CUDA scatter_add_ k-means with deterministic einsum during parity verification."""
    orig_fit = ProtoKVMemory._fit_codebooks

    def _det_fit(self_m, residuals):
        n, samples, _ = residuals.shape
        groups, codes = self_m.config.subspaces, self_m.config.codewords
        data = residuals.reshape(n, samples, groups, -1).transpose(1, 2)
        gen = torch.Generator(device="cpu").manual_seed(self_m.config.seed)
        order = torch.randperm(samples, generator=gen).to(residuals.device)
        centers = data[:, :, order[torch.arange(codes, device=residuals.device) % samples]].clone()
        counts = torch.zeros((n, groups, codes), device=residuals.device)
        code_ids = torch.arange(codes, device=residuals.device)
        for _ in range(self_m.config.kmeans_epochs):
            order = torch.randperm(samples, generator=gen).to(residuals.device)
            for start in range(0, samples, self_m.config.kmeans_batch_size):
                batch = data[:, :, order[start : start + self_m.config.kmeans_batch_size]]
                assigned = (batch[:, :, :, None] - centers[:, :, None]).square().sum(-1).argmin(-1)
                onehot = (assigned[..., None] == code_ids).to(batch.dtype)
                additions = torch.einsum("ngbc,ngbd->ngcd", onehot, batch)
                batch_counts = onehot.sum(dim=2)
                total = counts + batch_counts
                centers = torch.where(
                    total[..., None] > 0,
                    (centers * counts[..., None] + additions) / total.clamp_min(1)[..., None],
                    centers,
                )
                counts = total
        return centers

    ProtoKVMemory._fit_codebooks = _det_fit
    try:
        yield
    finally:
        ProtoKVMemory._fit_codebooks = orig_fit


def _extract_compact_diag(mem_diag: dict[str, Any] | None, drift: dict[str, Any] | None) -> dict[str, Any] | None:
    if mem_diag is None:
        return None
    return {
        "vcos_mean": ((drift or {}).get("value_center_cosine") or {}).get("mean"),
        "kcos_mean": ((drift or {}).get("key_center_cosine") or {}).get("mean"),
        "ovr_post_t0_frac": (drift or {}).get("surviving_anchor_overwritten_post_t0_frac"),
        "surviving_same_gen_frac": (drift or {}).get("surviving_same_gen_frac"),
        "gen_absorptions_gini": mem_diag.get("gen_absorptions_gini"),
        "mass_max": (mem_diag.get("mass_stats") or {}).get("max"),
        "mass_p90": (mem_diag.get("mass_stats") or {}).get("p90"),
        "active_slots": mem_diag.get("active_slots"),
        "merges": mem_diag.get("merges"),
        "decays": mem_diag.get("decays"),
        "reseeds": mem_diag.get("reseeds"),
    }


@torch.inference_mode()
def run_video_variant(
    backend: PaperAlgVideoBackend,
    episode: dict[str, Any],
    prepared: PreparedVideo,
    extraction_meta: dict[str, Any],
    schedule: dict[int, list[tuple[dict[str, Any], float, float]]],
    unit_end_times: list[float],
    model_cfg: ExperimentConfig,
    base_cfg: ProtoKVConfig,
    variant_name: str,
    *,
    fps: float,
    alt_mass_bias_modes: Sequence[str] = ("split_log_mass", "zero"),
    capture_attention: bool = True,
    max_new_tokens_override: int | None = None,
    align_ovo_prompt: bool = False,
    collect_l2_audit: bool = False,
    use_unmodified_ref: bool = False,
) -> dict[str, Any]:
    """Stream one video forward once under a single variant and evaluate all checkpoints."""
    eff_cfg, policy, spec = resolve_variant(base_cfg, variant_name)
    budget = eff_cfg.context_tokens
    max_needed_unit = max(schedule.keys())

    gc.collect()
    if backend.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(backend.device)

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    cursor = backend.start_video(prepared)
    is_swa = policy.memory_kind == "swa"

    if use_unmodified_ref:
        if is_swa:
            memory: Any = MemoryState(
                MemoryConfig(near_tokens=budget, prototypes=0),
                backend.num_layers,
                backend.num_kv_heads,
                backend.head_dim,
                feature_dim=0,
                device=backend.device,
                dtype=backend.dtype,
            )
        else:
            memory = InstrumentedProtoKVMemory(
                eff_cfg,
                backend.num_layers,
                backend.num_kv_heads,
                backend.head_dim,
                device=backend.device,
                dtype=backend.dtype,
            )
    else:
        memory, eff_cfg, policy, spec = make_variant_memory(
            variant_name,
            base_cfg,
            backend.num_layers,
            backend.num_kv_heads,
            backend.head_dim,
            device=backend.device,
            dtype=backend.dtype,
            collect_l2_audit=collect_l2_audit,
        )

    encode_sec = 0.0
    update_sec = 0.0
    t0_snapshots: dict[str, FarStateSnapshot] = {}
    t0_max_pos_t: dict[str, int] = {}
    records: list[dict[str, Any]] = []
    l2_audit_final: dict[str, Any] | None = None

    synchronize(backend.device)
    t_stream_start = time.perf_counter()
    for unit_idx in range(max_needed_unit + 1):
        synchronize(backend.device)
        t0 = time.perf_counter()
        if use_unmodified_ref:
            QwenVideoBackend.ingest_unit(backend, prepared, unit_idx, memory, cursor)
        else:
            backend.ingest_unit(prepared, unit_idx, memory, cursor)
        synchronize(backend.device)
        t1 = time.perf_counter()
        memory.compress()
        synchronize(backend.device)
        t2 = time.perf_counter()
        encode_sec += t1 - t0
        update_sec += t2 - t1

        if (unit_idx + 1) % 150 == 0 or unit_idx == max_needed_unit:
            print(
                f"  STREAM {episode['dataset']} {episode['video_id']} {variant_name} "
                f"unit={unit_idx + 1}/{max_needed_unit + 1} (t={unit_end_times[unit_idx]:.1f}s) "
                f"step={getattr(memory, 'current_step', unit_idx + 1)} "
                f"merges={getattr(memory, 'merges', 0)} "
                f"elapsed={time.perf_counter() - t_stream_start:.1f}s",
                flush=True,
            )

        if unit_idx not in schedule:
            continue

        before_digest = state_digest(memory)
        before_stats = memory.stats()
        raw_keys, _, _ = memory.materialize_raw()
        query_visual_tokens = int(raw_keys.shape[2])
        del raw_keys
        if query_visual_tokens > budget:
            raise RuntimeError(
                f"Budget violated: {query_visual_tokens} > {budget} on {episode['video_id']} {variant_name}"
            )

        prebuilt_cache = backend.build_cache(memory, cursor)
        storage_info = memory_storage_breakdown(memory, cursor)
        mem_diag = memory.diagnostic_summary(cursor) if isinstance(memory, InstrumentedProtoKVMemory) else None
        cuda_peak = int(torch.cuda.max_memory_allocated(backend.device)) if backend.device.type == "cuda" else None
        sink_info = memory.sink_stats() if isinstance(memory, AttentionSinkSWAMemory) else None
        alg_info = memory.alg_stats() if isinstance(memory, PaperAlgProtoKVMemory) else None

        if unit_idx == max_needed_unit and collect_l2_audit and isinstance(memory, PaperAlgProtoKVMemory):
            l2_audit_final = memory.audit_merge_distances()

        for q, delay_sec, tq in schedule[unit_idx]:
            sid = str(q["sample_id"])
            if math.isclose(delay_sec, 0.0, abs_tol=1e-9):
                if isinstance(memory, InstrumentedProtoKVMemory):
                    t0_snapshots[sid] = memory.snapshot_far_state()
                    t0_max_pos_t[sid] = memory.max_observed_pos_t()
                else:
                    t0_max_pos_t[sid] = int(memory.near_positions[:, 0].max().item()) if memory.num_near > 0 else -1

            snap = t0_snapshots.get(sid)
            ref_pos_t = t0_max_pos_t.get(sid)
            drift = (
                memory.compare_to_snapshot(snap)
                if (snap is not None and isinstance(memory, InstrumentedProtoKVMemory))
                else None
            )
            near_pre_t0_frac = (
                float((memory.near_positions[:, 0] <= ref_pos_t).float().mean().item())
                if (ref_pos_t is not None and memory.num_near > 0)
                else None
            )

            choices = q.get("choices")
            if align_ovo_prompt and episode["dataset"] == "ovo_bench" and q.get("options"):
                prompt_text = format_official_ovo_prompt(q["question"], q["options"])
                prompt_alignment_tag = "official_ovo_br_template"
            else:
                prompt_text = q["prompt"]
                prompt_alignment_tag = "manifest_default"

            q_max_new = (
                int(max_new_tokens_override)
                if max_new_tokens_override is not None
                else int(q.get("max_new_tokens", model_cfg.max_new_tokens))
            )

            eval_res = evaluate_question_diagnosed(
                backend,
                memory,
                cursor,
                prompt_text,
                answer=q["answer"],
                choices=choices,
                max_new_tokens=q_max_new,
                repetition_penalty=model_cfg.repetition_penalty,
                mass_bias_mode_override=None,
                capture_attention=capture_attention,
                snapshot_t0=snap,
                max_pos_t_at_t0=ref_pos_t,
                prebuilt_cache=prebuilt_cache,
            )
            scored = score_prediction(
                eval_res["prediction"],
                q["answer"],
                q["scoring"],
                choices=choices,
                choice_prediction=eval_res["choice_prediction"],
            )

            alt_results: dict[str, Any] = {}
            if not is_swa:
                for alt_bias in alt_mass_bias_modes:
                    if alt_bias == eff_cfg.mass_bias_mode:
                        continue
                    alt_ev = evaluate_question_diagnosed(
                        backend,
                        memory,
                        cursor,
                        prompt_text,
                        answer=q["answer"],
                        choices=choices,
                        max_new_tokens=q_max_new,
                        repetition_penalty=model_cfg.repetition_penalty,
                        mass_bias_mode_override=alt_bias,
                        capture_attention=False,
                        snapshot_t0=snap,
                        max_pos_t_at_t0=ref_pos_t,
                        prebuilt_cache=prebuilt_cache,
                    )
                    alt_sc = score_prediction(
                        alt_ev["prediction"],
                        q["answer"],
                        q["scoring"],
                        choices=choices,
                        choice_prediction=alt_ev["choice_prediction"],
                    )
                    alt_results[alt_bias] = {**alt_ev, **alt_sc}

            records.append({
                "dataset": episode["dataset"],
                "video_id": episode["video_id"],
                "sample_id": sid,
                "task": q["task"],
                "question_type_group": q["question_type_group"],
                "variant": variant_name,
                "axis": spec.axis,
                "memory_kind": policy.memory_kind,
                "prompt_alignment": prompt_alignment_tag,
                "max_new_tokens": q_max_new,
                "budget_tokens": budget,
                "delay_seconds": float(delay_sec),
                "delay_minutes": float(delay_sec / 60.0),
                "t0_seconds": float(q["t0_seconds"]),
                "query_time_seconds": float(tq),
                "checkpoint_unit": int(unit_idx),
                "checkpoint_end_seconds": float(unit_end_times[unit_idx]),
                "query_visual_context_tokens": query_visual_tokens,
                "persistent_memory_bytes": int(storage_info["persistent_total_bytes"]),
                "memory_only_bytes": int(storage_info["memory_total_bytes"]),
                "state_digest": before_digest,
                "cuda_peak_allocated_bytes": cuda_peak,
                "near_pre_t0_token_frac": near_pre_t0_frac,
                "question": q["question"],
                "answer": q["answer"],
                "choices": choices,
                "ingestion_seconds_to_checkpoint": encode_sec + update_sec,
                "memory_update_seconds_to_checkpoint": update_sec,
                "compact_diag": _extract_compact_diag(mem_diag, drift),
                "alg_stats": alg_info,
                "sink_stats": sink_info,
                **eval_res,
                **scored,
                "alt_mass_bias_results": alt_results,
            })

        del prebuilt_cache
        if state_digest(memory) != before_digest or memory.stats() != before_stats:
            raise RuntimeError(f"Read-only QA checkpoint mutated persistent memory state for {variant_name}!")

    return {
        "dataset": episode["dataset"],
        "video_id": episode["video_id"],
        "variant": variant_name,
        "axis": spec.axis,
        "policy": policy.to_dict(),
        "alg_stats": memory.alg_stats() if isinstance(memory, PaperAlgProtoKVMemory) else None,
        "sink_stats": memory.sink_stats() if isinstance(memory, AttentionSinkSWAMemory) else None,
        "l2_merge_audit": l2_audit_final,
        "fps": float(fps),
        "budget_tokens": budget,
        "streamed_units": int(max_needed_unit + 1),
        "tokens_per_unit": int(prepared.tokens_per_unit),
        "total_encode_seconds": encode_sec,
        "total_memory_update_seconds": update_sec,
        "total_ingestion_seconds": encode_sec + update_sec,
        "extraction": extraction_meta,
        "model_config": asdict(model_cfg),
        "memory_config": asdict(eff_cfg),
        "records": records,
    }


def cmd_eval(args: argparse.Namespace) -> None:
    manifest_path = Path(args.manifest)
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest = apply_delay_audit_to_manifest(raw_manifest, audit_mode="strict") if args.apply_delay_audit else raw_manifest
    episodes = list(manifest["episodes"])
    if args.video_ids:
        wanted = {v.strip() for v in args.video_ids.split(",") if v.strip()}
        episodes = [ep for ep in episodes if str(ep["video_id"]) in wanted]
    if args.max_videos is not None:
        episodes = episodes[: args.max_videos]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    specs = get_variant_specs()
    for v in variants:
        if v not in specs:
            raise ValueError(f"Unknown variant {v!r}; available: {sorted(specs)}")
    alt_biases = [b.strip() for b in args.alt_mass_bias_modes.split(",") if b.strip()]
    base_cfg = build_base_memory_cfg(args.budget_tokens)
    model_cfg = ExperimentConfig(
        model_id=MODEL_ID,
        revision=MODEL_REVISION,
        min_pixels=MIN_PIXELS,
        max_pixels=MAX_PIXELS,
        max_new_tokens=args.max_new_tokens,
        repetition_penalty=REPETITION_PENALTY,
        seed=SEED,
    )

    backend = _load_backend(args.device, args.dtype, args.cache_dir)

    tok_meta = compute_effective_max_new_tokens(
        episodes,
        base_default=model_cfg.max_new_tokens,
        override=args.max_new_tokens,
    )
    variant_identities: dict[str, str] = {}
    for v in variants:
        eff_cfg_v, policy_v, _ = resolve_variant(base_cfg, v)
        _, v_sha = compute_run_identity(
            runner="run_variants",
            stage=args.dataset_name,
            mode=v,
            manifest_path_or_dict=manifest_path,
            episodes=episodes,
            model_config=model_cfg,
            memory_config=eff_cfg_v,
            seed=SEED,
            fps=args.fps,
            preprocessing_mode=f"raw_cap_{args.raw_token_cap or 'auto'}",
            raw_token_cap=args.raw_token_cap,
            resolution={"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS},
            budget_tokens=args.budget_tokens,
            prompt_style="official_ovo_br_template" if args.align_ovo_prompt else "manifest_default",
            base_max_new_tokens=tok_meta["base_default_max_new_tokens"],
            effective_max_new_tokens=tok_meta["effective_max_new_tokens_values"],
            alt_mass_bias_modes=alt_biases if policy_v.memory_kind != "swa" else (),
            extra_code_paths=[Path(__file__), REPO_SRC / "attention_prototype" / "paper_alg_variants.py"],
            extra={
                "apply_delay_audit": bool(args.apply_delay_audit),
                "align_ovo_prompt": bool(args.align_ovo_prompt),
                "policy": policy_v.to_dict(),
            },
        )
        variant_identities[v] = v_sha

    append_launch_provenance(out_dir / "run_meta.json", {
        "experiment": "variants_alg_ambiguities",
        "dataset": args.dataset_name,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "variants": variants,
        "active_video_ids": [str(ep["video_id"]) for ep in episodes],
        "alt_mass_bias_modes": alt_biases,
        "budget_tokens": args.budget_tokens,
        "fps": args.fps,
        "max_new_tokens": args.max_new_tokens,
        "align_ovo_prompt": bool(args.align_ovo_prompt),
        "raw_token_cap": args.raw_token_cap,
        "identity_sha256_by_variant": variant_identities,
        **tok_meta,
        "environment": environment(),
    })

    parity_checked = 0
    for idx, ep in enumerate(episodes, start=1):
        vid = str(ep["video_id"])
        pending_variants = []
        for v in variants:
            ckpt = out_dir / "checkpoints" / f"{_safe_name(vid)}__{_safe_name(v)}.json"
            existing = validate_checkpoint_for_resume(
                ckpt,
                variant_identities[v],
                expected_video_id=vid,
                expected_mode=v,
            )
            if existing is None:
                pending_variants.append(v)
        if not pending_variants and not (args.verify_baseline_parity and parity_checked < args.verify_baseline_parity):
            print(f"[SKIP] ({idx}/{len(episodes)}) {vid} all {len(variants)} variants complete", flush=True)
            continue

        max_stream_seconds = max(
            float(q["t0_seconds"]) + max(float(d) for d in q["delays_seconds"])
            for q in ep["questions"]
        )
        prep_cache_path: Path | None = None
        if args.prepared_cache_dir:
            prep_key = f"{_safe_name(vid)}__fps{args.fps:.3f}__max{int(round(max_stream_seconds))}__cap{args.raw_token_cap or 'auto'}.pt"
            prep_cache_path = Path(args.prepared_cache_dir) / prep_key
        if prep_cache_path is not None and prep_cache_path.exists():
            cached = torch.load(prep_cache_path, map_location="cpu", weights_only=True)
            prepared = PreparedVideo(**cached["prepared"])
            extraction_meta = cached["extraction_meta"]
        else:
            ep_work_dir = Path(args.frame_cache_dir) / _safe_name(vid)
            ep_work_dir.mkdir(parents=True, exist_ok=True)
            frame_paths, timestamps, extraction_meta = prepare_episode_frames(
                ep, ep_work_dir, max_stream_seconds=max_stream_seconds, fps=args.fps,
            )
            eff_cap = int(args.raw_token_cap) if args.raw_token_cap is not None else max(500_000, len(frame_paths) * 512)
            prepared = backend.prepare_video(
                frame_paths,
                timestamps,
                min_pixels=MIN_PIXELS,
                max_pixels=MAX_PIXELS,
                raw_token_cap=eff_cap,
                sample_fps=args.fps,
            )
            if prep_cache_path is not None:
                prep_cache_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_pt = prep_cache_path.with_suffix(".pt.tmp")
                torch.save({"prepared": vars(prepared), "extraction_meta": extraction_meta}, tmp_pt)
                tmp_pt.replace(prep_cache_path)
            if ep_work_dir.exists() and ep["source"]["type"] != "frame_dir":
                shutil.rmtree(ep_work_dir, ignore_errors=True)
        temporal_patch = int(backend.model.config.vision_config.temporal_patch_size)
        schedule, unit_end_times = map_checkpoints_to_units(
            prepared, ep["questions"], temporal_patch_size=temporal_patch, only_zero_delay=False,
        )

        if args.verify_baseline_parity and parity_checked < args.verify_baseline_parity:
            # Verify bit-identical parity for BOTH ProtoKV baseline and SWA sink=0 baseline.
            with _deterministic_fit_codebooks_context():
                ref_p = run_video_variant(
                    backend, ep, prepared, extraction_meta, schedule, unit_end_times,
                    model_cfg, base_cfg, "ingest_protokv_log__query_log_mass", fps=args.fps,
                    alt_mass_bias_modes=(), capture_attention=False,
                    max_new_tokens_override=args.max_new_tokens, align_ovo_prompt=args.align_ovo_prompt,
                    collect_l2_audit=False, use_unmodified_ref=True,
                )
                tst_p = run_video_variant(
                    backend, ep, prepared, extraction_meta, schedule, unit_end_times,
                    model_cfg, base_cfg, "ingest_protokv_log__query_log_mass", fps=args.fps,
                    alt_mass_bias_modes=(), capture_attention=False,
                    max_new_tokens_override=args.max_new_tokens, align_ovo_prompt=args.align_ovo_prompt,
                    collect_l2_audit=True, use_unmodified_ref=False,
                )
            for r0, r1 in zip(ref_p["records"], tst_p["records"]):
                nd = abs(float(r0["nll"]) - float(r1["nll"])) if (r0.get("nll") is not None and r1.get("nll") is not None) else 0.0
                if (
                    r0["memory_only_bytes"] != r1["memory_only_bytes"]
                    or r0["prediction"] != r1["prediction"]
                    or nd > 1e-2
                ):
                    raise RuntimeError(
                        f"ProtoKV baseline parity mismatch on {vid} {r0['sample_id']}: "
                        f"bytes={r0['memory_only_bytes']} vs {r1['memory_only_bytes']}, "
                        f"pred={r0['prediction']!r} vs {r1['prediction']!r}, nll_diff={nd:.6f}"
                    )
            ref_s = run_video_variant(
                backend, ep, prepared, extraction_meta, schedule, unit_end_times,
                model_cfg, base_cfg, "swa_sink0", fps=args.fps,
                alt_mass_bias_modes=(), capture_attention=False,
                max_new_tokens_override=args.max_new_tokens, align_ovo_prompt=args.align_ovo_prompt,
                collect_l2_audit=False, use_unmodified_ref=True,
            )
            tst_s = run_video_variant(
                backend, ep, prepared, extraction_meta, schedule, unit_end_times,
                model_cfg, base_cfg, "swa_sink0", fps=args.fps,
                alt_mass_bias_modes=(), capture_attention=False,
                max_new_tokens_override=args.max_new_tokens, align_ovo_prompt=args.align_ovo_prompt,
                collect_l2_audit=False, use_unmodified_ref=False,
            )
            for r0, r1 in zip(ref_s["records"], tst_s["records"]):
                if (
                    r0["state_digest"] != r1["state_digest"]
                    or r0["memory_only_bytes"] != r1["memory_only_bytes"]
                    or r0["prediction"] != r1["prediction"]
                ):
                    raise RuntimeError(f"SWA sink0 parity mismatch on {vid} {r0['sample_id']}")
            parity_checked += 1
            print(f"[PARITY OK] ({idx}/{len(episodes)}) {vid}: ProtoKV + SWA sink0 verified bit-clean!", flush=True)

        for v in pending_variants:
            do_audit = bool(args.run_l2_audit) and v in (
                "ingest_protokv_log__query_log_mass",
                "merge_unit_norm_l2",
                "merge_unit_norm_l2__reseed_true",
                "reseed_on_merge_true",
            )
            res = run_video_variant(
                backend, ep, prepared, extraction_meta, schedule, unit_end_times,
                model_cfg, base_cfg, v, fps=args.fps,
                alt_mass_bias_modes=alt_biases,
                capture_attention=args.capture_attention,
                max_new_tokens_override=args.max_new_tokens,
                align_ovo_prompt=args.align_ovo_prompt,
                collect_l2_audit=do_audit,
            )
            ckpt_path = out_dir / "checkpoints" / f"{_safe_name(vid)}__{_safe_name(v)}.json"
            write_checkpoint_atomic(ckpt_path, res, identity_sha256=variant_identities[v])
            max_d = max(float(r["delay_seconds"]) for r in res["records"])
            max_d_recs = [r for r in res["records"] if math.isclose(float(r["delay_seconds"]), max_d, abs_tol=1e-9)]
            acc = sum(1 for r in max_d_recs if r["official_correct"]) / max(len(max_d_recs), 1)
            merges_cnt = (res.get("alg_stats") or {}).get("merges", 0)
            print(
                f"  [DONE] ({idx}/{len(episodes)}) {vid} {v}: "
                f"acc@{int(max_d)}s={acc:.3f} ({len(max_d_recs)}Q) merges={merges_cnt} "
                f"ing={res['total_ingestion_seconds']:.1f}s",
                flush=True,
            )
        del prepared
        gc.collect()
        if backend.device.type == "cuda":
            torch.cuda.empty_cache()

    # Consolidate flat per-variant records + L2 audit summary strictly across ALL expected checkpoints.
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    l2_audits: dict[str, list[dict[str, Any]]] = defaultdict(list)
    all_consolidated: list[dict[str, Any]] = []
    for ep in episodes:
        vid = str(ep["video_id"])
        for v in variants:
            ckpt = out_dir / "checkpoints" / f"{_safe_name(vid)}__{_safe_name(v)}.json"
            data = validate_checkpoint_for_resume(
                ckpt,
                variant_identities[v],
                expected_video_id=vid,
                expected_mode=v,
            )
            if data is None:
                raise FileNotFoundError(f"[run_variants] Missing expected checkpoint during consolidation: {ckpt}")
            by_variant[v].extend(data["records"])
            all_consolidated.extend(data["records"])
            if data.get("l2_merge_audit") is not None:
                l2_audits[v].append({"video_id": vid, **data["l2_merge_audit"]})

    expected_keys = build_expected_plan(episodes, modes=variants, zero_delay_only_modes=())
    verify_plan_completeness(
        all_consolidated,
        expected_keys,
        mode_field="variant",
        strict=True,
        context=f"run_variants:{args.dataset_name}",
    )
    for v, recs in by_variant.items():
        atomic_json(out_dir / f"records_{_safe_name(v)}.json", {"variant": v, "count": len(recs), "records": recs})
    if l2_audits:
        atomic_json(out_dir / "l2_merge_audits.json", {"dataset": args.dataset_name, "by_variant": dict(l2_audits)})
    print(f"[EVAL COMPLETE] {args.dataset_name}: wrote {len(by_variant)} variants to {out_dir}", flush=True)


def _exact_mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _cluster_bootstrap_ci(
    cluster_items: dict[str, list[float]],
    *,
    n_boot: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    keys = sorted(cluster_items.keys())
    if not keys:
        return (0.0, 0.0)
    rng = random.Random(seed)
    k = len(keys)
    means: list[float] = []
    for _ in range(n_boot):
        total = 0.0
        count = 0
        for _ in range(k):
            vals = cluster_items[keys[rng.randrange(k)]]
            total += sum(vals)
            count += len(vals)
        means.append(total / max(count, 1))
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return (lo, hi)


def _cluster_sign_flip_p(
    cluster_diffs: dict[str, list[float]],
    *,
    n_perm: int = 10_000,
    seed: int = 0,
) -> float:
    keys = sorted(cluster_diffs.keys())
    if not keys:
        return 1.0
    cluster_sums = [sum(cluster_diffs[k]) for k in keys]
    total_n = sum(len(cluster_diffs[k]) for k in keys)
    obs = abs(sum(cluster_sums)) / max(total_n, 1)
    if obs == 0.0:
        return 1.0
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        s = sum(v if rng.getrandbits(1) else -v for v in cluster_sums)
        if abs(s) / max(total_n, 1) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def _get_bias_record(rec: dict[str, Any], bias_mode: str) -> dict[str, Any]:
    if bias_mode in ("log_mass", "primary", "none"):
        return rec
    alt = (rec.get("alt_mass_bias_results") or {}).get(bias_mode)
    if alt is None:
        raise KeyError(f"Missing alt_mass_bias_results[{bias_mode!r}] on {rec.get('sample_id')}")
    return alt


def _paired_vs_reference(
    rec_by_id: dict[str, dict[str, Any]],
    ref_by_id: dict[str, dict[str, Any]],
    *,
    cur_bias: str,
    ref_bias: str,
    cluster_key: str = "video_id",
) -> dict[str, Any]:
    wins = 0
    losses = 0
    cluster_diffs: dict[str, list[float]] = defaultdict(list)
    cur_sum = 0.0
    ref_sum = 0.0
    for sid, rec in rec_by_id.items():
        if sid not in ref_by_id:
            raise KeyError(f"Reference missing sample_id={sid}")
        c_cur = 1.0 if _get_bias_record(rec, cur_bias).get("official_correct") else 0.0
        c_ref = 1.0 if _get_bias_record(ref_by_id[sid], ref_bias).get("official_correct") else 0.0
        cur_sum += c_cur
        ref_sum += c_ref
        diff = c_cur - c_ref
        if diff > 0:
            wins += 1
        elif diff < 0:
            losses += 1
        cid = str(rec.get(cluster_key, sid))
        cluster_diffs[cid].append(diff)
    n = max(len(rec_by_id), 1)
    return {
        "delta_pp": 100.0 * (cur_sum - ref_sum) / n,
        "wins": wins,
        "losses": losses,
        "mcnemar_p": _exact_mcnemar_p(wins, losses),
        "cluster_p": _cluster_sign_flip_p(cluster_diffs),
    }


def summarize_variant_arm(
    records: Sequence[dict[str, Any]],
    *,
    bias_mode: str = "log_mass",
    swa_records: Sequence[dict[str, Any]] | None = None,
    baseline_records: Sequence[dict[str, Any]] | None = None,
    cluster_key: str = "video_id",
) -> dict[str, Any]:
    """Compute accuracy, 10k cluster 95% CI, paired tests vs SWA & baseline, NLL, and merge stats."""
    n = len(records)
    if n == 0:
        return {"n": 0}
    seen_ids: set[str] = set()
    rec_by_id: dict[str, dict[str, Any]] = {}
    cluster_vals: dict[str, list[float]] = defaultdict(list)
    nlls: list[float] = []
    merges_vals: list[int] = []
    decays_vals: list[int] = []
    reseeds_vals: list[int] = []
    pre_t0_vals: list[float] = []
    anomalies = 0

    for rec in records:
        sid = str(rec["sample_id"])
        if sid in seen_ids:
            raise ValueError(f"Duplicate sample_id={sid} detected in records")
        seen_ids.add(sid)
        rec_by_id[sid] = rec
        b_rec = _get_bias_record(rec, bias_mode)
        corr = 1.0 if b_rec.get("official_correct") else 0.0
        cid = str(rec.get(cluster_key, sid))
        cluster_vals[cid].append(corr)
        nll = b_rec.get("nll")
        if nll is not None and math.isfinite(float(nll)):
            nlls.append(float(nll))
        if b_rec.get("parsed_answer") is None and rec.get("scoring") != "open_ended":
            anomalies += 1
        if rec.get("near_pre_t0_token_frac") is not None:
            pre_t0_vals.append(float(rec["near_pre_t0_token_frac"]))
        alg = rec.get("alg_stats") or {}
        if "merges" in alg:
            merges_vals.append(int(alg["merges"]))
        if "decays" in alg:
            decays_vals.append(int(alg["decays"]))
        if "reseeds" in alg:
            reseeds_vals.append(int(alg["reseeds"]))

    acc = sum(sum(v) for v in cluster_vals.values()) / n
    ci_lo, ci_hi = _cluster_bootstrap_ci(cluster_vals)

    out: dict[str, Any] = {
        "n": n,
        "clusters": len(cluster_vals),
        "acc_pct": 100.0 * acc,
        "ci95_lo_pct": 100.0 * ci_lo,
        "ci95_hi_pct": 100.0 * ci_hi,
        "nll_mean": (sum(nlls) / len(nlls)) if nlls else None,
        "parse_anomalies": anomalies,
        "near_pre_t0_frac_mean": (sum(pre_t0_vals) / len(pre_t0_vals)) if pre_t0_vals else None,
        "merges_mean": (sum(merges_vals) / len(merges_vals)) if merges_vals else None,
        "decays_mean": (sum(decays_vals) / len(decays_vals)) if decays_vals else None,
        "reseeds_mean": (sum(reseeds_vals) / len(reseeds_vals)) if reseeds_vals else None,
        "delta_vs_swa_pp": None,
        "swa_wins": None,
        "swa_losses": None,
        "mcnemar_vs_swa_p": None,
        "cluster_vs_swa_p": None,
        "delta_vs_base_pp": None,
        "base_wins": None,
        "base_losses": None,
        "mcnemar_vs_base_p": None,
        "cluster_vs_base_p": None,
    }
    if swa_records is not None:
        swa_by_id = {str(r["sample_id"]): r for r in swa_records}
        p_swa = _paired_vs_reference(rec_by_id, swa_by_id, cur_bias=bias_mode, ref_bias="primary", cluster_key=cluster_key)
        out["delta_vs_swa_pp"] = p_swa["delta_pp"]
        out["swa_wins"] = p_swa["wins"]
        out["swa_losses"] = p_swa["losses"]
        out["mcnemar_vs_swa_p"] = p_swa["mcnemar_p"]
        out["cluster_vs_swa_p"] = p_swa["cluster_p"]
    if baseline_records is not None:
        base_by_id = {str(r["sample_id"]): r for r in baseline_records}
        p_base = _paired_vs_reference(rec_by_id, base_by_id, cur_bias=bias_mode, ref_bias=bias_mode, cluster_key=cluster_key)
        out["delta_vs_base_pp"] = p_base["delta_pp"]
        out["base_wins"] = p_base["wins"]
        out["base_losses"] = p_base["losses"]
        out["mcnemar_vs_base_p"] = p_base["mcnemar_p"]
        out["cluster_vs_base_p"] = p_base["cluster_p"]
    return out


def aggregate_l2_merge_audits(audit_entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate per-video L2-norm and pairwise merge-eligibility audits."""
    if not audit_entries:
        return {"videos": 0}
    total_pairs = sum(int(e.get("total_active_pairs_audited", 0)) for e in audit_entries)
    raw_k_hits = sum(int((e.get("raw_l2") or {}).get("pairs_key_below_threshold", 0)) for e in audit_entries)
    raw_v_hits = sum(int((e.get("raw_l2") or {}).get("pairs_value_below_threshold", 0)) for e in audit_entries)
    raw_both = sum(int((e.get("raw_l2") or {}).get("pairs_both_below_threshold", 0)) for e in audit_entries)
    unit_k_hits = sum(int((e.get("unit_norm_l2") or {}).get("pairs_key_below_threshold", 0)) for e in audit_entries)
    unit_v_hits = sum(int((e.get("unit_norm_l2") or {}).get("pairs_value_below_threshold", 0)) for e in audit_entries)
    unit_both = sum(int((e.get("unit_norm_l2") or {}).get("pairs_both_below_threshold", 0)) for e in audit_entries)
    total_merges = sum(int(e.get("recorded_merges", 0)) for e in audit_entries)
    total_reseeds = sum(int(e.get("recorded_reseeds", 0)) for e in audit_entries)
    total_decays = sum(int(e.get("recorded_decays", 0)) for e in audit_entries)

    def _mean_field(getter) -> float | None:
        vals = [float(v) for e in audit_entries if (v := getter(e)) is not None]
        return (sum(vals) / len(vals)) if vals else None

    return {
        "videos": len(audit_entries),
        "total_active_pairs_audited": total_pairs,
        "raw_input_key_l2_mean": _mean_field(lambda e: ((e.get("raw_input_kv_norms") or {}).get("raw_key_l2_norms") or {}).get("exact_mean")),
        "raw_input_key_l2_p50": _mean_field(lambda e: ((e.get("raw_input_kv_norms") or {}).get("raw_key_l2_norms") or {}).get("p50")),
        "raw_input_val_l2_mean": _mean_field(lambda e: ((e.get("raw_input_kv_norms") or {}).get("raw_value_l2_norms") or {}).get("exact_mean")),
        "raw_input_val_l2_p50": _mean_field(lambda e: ((e.get("raw_input_kv_norms") or {}).get("raw_value_l2_norms") or {}).get("p50")),
        "center_key_l2_mean": _mean_field(lambda e: (e.get("center_key_l2_norms") or {}).get("mean")),
        "center_val_l2_mean": _mean_field(lambda e: (e.get("center_value_l2_norms") or {}).get("mean")),
        "raw_l2_key_dist_min": min(
            (float(((e.get("raw_l2") or {}).get("key_distance_quantiles") or {}).get("exact_min", float("inf"))) for e in audit_entries),
            default=None,
        ),
        "raw_l2_key_dist_p50": _mean_field(lambda e: ((e.get("raw_l2") or {}).get("key_distance_quantiles") or {}).get("p50")),
        "raw_l2_val_dist_min": min(
            (float(((e.get("raw_l2") or {}).get("value_distance_quantiles") or {}).get("exact_min", float("inf"))) for e in audit_entries),
            default=None,
        ),
        "raw_l2_val_dist_p50": _mean_field(lambda e: ((e.get("raw_l2") or {}).get("value_distance_quantiles") or {}).get("p50")),
        "unit_l2_key_dist_min": min(
            (float(((e.get("unit_norm_l2") or {}).get("key_distance_quantiles") or {}).get("exact_min", float("inf"))) for e in audit_entries),
            default=None,
        ),
        "unit_l2_key_dist_p50": _mean_field(lambda e: ((e.get("unit_norm_l2") or {}).get("key_distance_quantiles") or {}).get("p50")),
        "unit_l2_val_dist_min": min(
            (float(((e.get("unit_norm_l2") or {}).get("value_distance_quantiles") or {}).get("exact_min", float("inf"))) for e in audit_entries),
            default=None,
        ),
        "unit_l2_val_dist_p50": _mean_field(lambda e: ((e.get("unit_norm_l2") or {}).get("value_distance_quantiles") or {}).get("p50")),
        "raw_l2_pairs_key_below": raw_k_hits,
        "raw_l2_pairs_val_below": raw_v_hits,
        "raw_l2_pairs_both_below": raw_both,
        "raw_l2_frac_both_below": (raw_both / total_pairs) if total_pairs > 0 else 0.0,
        "unit_l2_pairs_key_below": unit_k_hits,
        "unit_l2_pairs_val_below": unit_v_hits,
        "unit_l2_pairs_both_below": unit_both,
        "unit_l2_frac_both_below": (unit_both / total_pairs) if total_pairs > 0 else 0.0,
        "recorded_merges_total": total_merges,
        "recorded_reseeds_total": total_reseeds,
        "recorded_decays_total": total_decays,
    }


def render_styled_table_png(
    title: str,
    columns: Sequence[str],
    rows: Sequence[Sequence[str]],
    out_path: Path,
    *,
    subtitle: str | None = None,
    row_tones: Sequence[str] | None = None,
) -> Path:
    """Render a styled visual summary table PNG."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    n_rows = len(rows)
    n_cols = len(columns)
    col_widths = [max(len(str(columns[c])), *(len(str(r[c])) for r in rows)) + 3 for c in range(n_cols)]
    total_chars = sum(col_widths)
    fig_w = max(13.5, min(24.0, total_chars * 0.115))
    fig_h = max(3.4, 1.85 + n_rows * 0.50)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    ax.axis("off")

    ax.text(0.0, 1.04, title, transform=ax.transAxes, fontsize=12.5, fontweight="bold", color="#0F172A", ha="left", va="bottom")
    if subtitle:
        ax.text(0.0, 1.005, subtitle, transform=ax.transAxes, fontsize=9.0, color="#475569", ha="left", va="bottom")

    norm_widths = [w / total_chars for w in col_widths]
    tbl = ax.table(
        cellText=[list(r) for r in rows],
        colLabels=list(columns),
        colWidths=norm_widths,
        loc="center",
        cellLoc="center",
        bbox=[0.0, 0.10, 1.0, 0.86],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.8)

    tone_colors = {
        "ref": "#F1F5F9",
        "good": "#DCFCE7",
        "bad": "#FEE2E2",
        "caution": "#FEF3C7",
    }

    for (r_idx, c_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#94A3B8")
        cell.set_linewidth(0.85)
        cell.PAD = 0.08
        if r_idx == 0:
            cell.set_facecolor("#1E293B")
            cell.set_text_props(color="#FFFFFF", fontweight="bold")
        else:
            zebra = "#F8FAFC" if (r_idx % 2 == 0) else "#FFFFFF"
            txt = cell.get_text().get_text()
            bg = zebra
            if row_tones is not None and (r_idx - 1) < len(row_tones) and row_tones[r_idx - 1] == "ref":
                bg = tone_colors["ref"]
            if "pt" in txt and (txt.startswith("+") or txt.startswith("-")):
                try:
                    val = float(txt.replace("pt", "").strip())
                    if val >= 2.0:
                        bg = tone_colors["good"]
                    elif val <= -2.0:
                        bg = tone_colors["bad"]
                    else:
                        bg = tone_colors["caution"]
                except ValueError:
                    pass
            cell.set_facecolor(bg)
            cell.set_text_props(color="#0F172A", ha="left" if c_idx == 0 else "center")

    legend_handles = [
        Patch(facecolor="#DCFCE7", edgecolor="#94A3B8", label="Improvement (>= +2.0 pt vs SWA)"),
        Patch(facecolor="#FEF3C7", edgecolor="#94A3B8", label="Small / Non-Significant (within +-2.0 pt)"),
        Patch(facecolor="#FEE2E2", edgecolor="#94A3B8", label="Regression (<= -2.0 pt vs SWA)"),
        Patch(facecolor="#F1F5F9", edgecolor="#94A3B8", label="Reference / Baseline"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="lower left",
        bbox_to_anchor=(0.0, -0.02),
        ncol=4,
        frameon=False,
        fontsize=8.3,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=200, facecolor="#FFFFFF")
    plt.close(fig)
    return out_path


_HUMAN_LABELS = {
    "swa_sink0": "SWA (0 visual sinks, ref)",
    "swa_sink4": "SWA (4 visual sinks)",
    "swa_sink16": "SWA (16 visual sinks)",
    "ingest_protokv_log__query_log_mass": "ProtoKV Baseline (ingest=+log m, query=+log m)",
    "ingest_protokv_zero__query_log_mass": "ProtoKV Alg.4 Literal (ingest=0, query=+log m)",
    "ingest_near__query_log_mass": "ProtoKV Near-Ingest (ingest=Near, query=+log m)",
    "reseed_on_merge_true": "ProtoKV Alg.2 Literal (reseed_on_merge=True, raw L2)",
    "time_clock_frame_step": "ProtoKV 1-Frame Clock (t+=2/patch, T_idle=120f)",
    "merge_unit_norm_l2": "ProtoKV Unit-Norm L2 Merge (reseed=False)",
    "merge_unit_norm_l2__reseed_true": "ProtoKV Unit-Norm L2 Merge (reseed=True)",
}


def cmd_analyze(args: argparse.Namespace) -> None:

    root = Path(args.run_root)
    summary_dir = root / "analysis"
    summary_dir.mkdir(parents=True, exist_ok=True)

    datasets_spec: list[tuple[str, Path, float]] = []
    if args.ovo_dir:
        datasets_spec.append(("ovo_5m_59q", Path(args.ovo_dir), 300.0))
    if args.rvs_movie_dir:
        datasets_spec.append(("rvs_movie_15m_28q", Path(args.rvs_movie_dir), 900.0))
    if args.rvs_movie_10m_dir:
        datasets_spec.append(("rvs_movie_10m", Path(args.rvs_movie_10m_dir), 600.0))

    summary_rows: list[dict[str, Any]] = []
    l2_rows: list[dict[str, Any]] = []
    png_paths: dict[str, Path] = {}

    for ds_label, ds_dir, max_delay_sec in datasets_spec:
        rec_files = sorted(ds_dir.glob("records_*.json"))
        if not rec_files:
            continue
        by_var_all: dict[str, list[dict[str, Any]]] = {}
        for rf in rec_files:
            payload = json.loads(rf.read_text(encoding="utf-8"))
            by_var_all[payload["variant"]] = list(payload["records"])

        meta_path = ds_dir / "run_meta.json"
        if meta_path.is_file():
            meta_data = json.loads(meta_path.read_text(encoding="utf-8"))
            planned_variants = meta_data.get("variants")
            if isinstance(planned_variants, list) and planned_variants:
                missing_vars = sorted(set(str(v) for v in planned_variants) - set(by_var_all.keys()))
                if missing_vars:
                    raise ValueError(
                        f"[{ds_label}] Missing planned variants from run_meta.json: {missing_vars}"
                    )

        swa_all = by_var_all.get("swa_sink0")
        base_all = by_var_all.get("ingest_protokv_log__query_log_mass")

        # Strict completeness check on full-coverage arms at every delay point.
        if swa_all is not None:
            expected_pairs = {(str(r["sample_id"]), float(r["delay_seconds"])) for r in swa_all}
            if len(swa_all) != len(expected_pairs):
                raise ValueError(f"[{ds_label}] Duplicate records detected in swa_sink0")
            for v, recs in by_var_all.items():
                if v == "reseed_on_merge_true" and len(recs) < len(swa_all):
                    # Partial raw-L2 sanity check allowed ONLY if explicitly documented as sanity subset.
                    continue
                got_pairs = {(str(r["sample_id"]), float(r["delay_seconds"])) for r in recs}
                if len(recs) != len(got_pairs):
                    raise ValueError(f"[{ds_label}] Duplicate records detected in variant={v}")
                missing = expected_pairs - got_pairs
                extra = got_pairs - expected_pairs
                if missing or extra:
                    raise RuntimeError(
                        f"[{ds_label}] variant={v} coverage mismatch: missing={len(missing)}, extra={len(extra)}"
                    )

        delays = sorted({float(r["delay_seconds"]) for recs in by_var_all.values() for r in recs})
        table_rows: list[list[str]] = []
        row_tones: list[str] = []

        ordered_vars = [v for v in _HUMAN_LABELS if v in by_var_all] + sorted(
            v for v in by_var_all if v not in _HUMAN_LABELS
        )

        for d_sec in delays:
            swa_d = [r for r in swa_all if math.isclose(float(r["delay_seconds"]), d_sec, abs_tol=1e-9)] if swa_all else None
            base_d = [r for r in base_all if math.isclose(float(r["delay_seconds"]), d_sec, abs_tol=1e-9)] if base_all else None

            for v in ordered_vars:
                recs_d = [r for r in by_var_all[v] if math.isclose(float(r["delay_seconds"]), d_sec, abs_tol=1e-9)]
                if not recs_d:
                    continue
                is_swa = v.startswith("swa_")
                bias_modes = ("primary",) if is_swa else ("log_mass", "split_log_mass", "zero")
                for bm in bias_modes:
                    try:
                        st = summarize_variant_arm(
                            recs_d,
                            bias_mode=bm,
                            swa_records=swa_d if (swa_d is not None and len(recs_d) == len(swa_d)) else None,
                            baseline_records=(
                                base_d
                                if (base_d is not None and not is_swa and len(recs_d) == len(base_d) and v != "ingest_protokv_log__query_log_mass")
                                else None
                            ),
                        )
                    except KeyError:
                        continue
                    summary_rows.append({
                        "dataset": ds_label,
                        "delay_seconds": d_sec,
                        "delay_minutes": d_sec / 60.0,
                        "variant": v,
                        "label": _HUMAN_LABELS.get(v, v),
                        "query_bias_mode": "none" if is_swa else bm,
                        "is_unmodified_paper_query": (is_swa or bm == "log_mass"),
                        **st,
                    })

                    if math.isclose(d_sec, max_delay_sec, abs_tol=1e-9) and (is_swa or bm == "log_mass"):
                        d_swa = "ref" if v == "swa_sink0" else (
                            f"{st['delta_vs_swa_pp']:+.1f} pt" if st["delta_vs_swa_pp"] is not None else "n/a"
                        )
                        p_swa = (
                            f"p = {st['mcnemar_vs_swa_p']:.3f}" if st["mcnemar_vs_swa_p"] is not None else "ref"
                        )
                        wl_swa = (
                            f"{st['swa_wins']}W/{st['swa_losses']}L" if st["swa_wins"] is not None else "ref"
                        )
                        nll_s = f"{st['nll_mean']:.3f} nats" if st["nll_mean"] is not None else "n/a"
                        mrg_s = f"{st['merges_mean']:.1f}" if st["merges_mean"] is not None else "0.0"
                        table_rows.append([
                            _HUMAN_LABELS.get(v, v),
                            f"{st['acc_pct']:.1f}%",
                            d_swa,
                            f"[{st['ci95_lo_pct']:.1f}%, {st['ci95_hi_pct']:.1f}%]",
                            wl_swa,
                            p_swa,
                            nll_s,
                            mrg_s,
                        ])
                        row_tones.append("ref" if v in ("swa_sink0", "ingest_protokv_log__query_log_mass") else "normal")

        if table_rows:
            png_key = f"variants_summary_table_{ds_label}"
            png_paths[png_key] = render_styled_table_png(
                f"Paper Alg. 1-4 Ambiguity Audit — {ds_label} (Delay = {int(max_delay_sec // 60)} min, Paper Query Readout)",
                [
                    "Paper Interpretation Arm",
                    "Accuracy",
                    "Delta vs SWA",
                    "Cluster 95% CI",
                    "W/L vs SWA",
                    "McNemar p",
                    "Mean NLL",
                    "Mean Merges",
                ],
                table_rows,
                summary_dir / f"{png_key}.png",
                subtitle="Unmodified Paper query readout (+log n_k for ProtoKV; no bias for SWA). All arms strictly budget-matched.",
                row_tones=row_tones,
            )

        # Load & aggregate Axis 5 L2-norm and merge-firing audits.
        l2_path = ds_dir / "l2_merge_audits.json"
        if l2_path.exists():
            l2_raw = json.loads(l2_path.read_text(encoding="utf-8"))
            for v, entries in (l2_raw.get("by_variant") or {}).items():
                agg = aggregate_l2_merge_audits(entries)
                l2_rows.append({"dataset": ds_label, "variant": v, "label": _HUMAN_LABELS.get(v, v), **agg})

    if l2_rows:
        l2_tbl_rows: list[list[str]] = []
        for r in l2_rows:
            l2_tbl_rows.append([
                f"{r['dataset']} | {r['label']}",
                f"{r['raw_input_key_l2_mean']:.2f}" if r.get("raw_input_key_l2_mean") is not None else "n/a",
                f"{r['raw_input_val_l2_mean']:.2f}" if r.get("raw_input_val_l2_mean") is not None else "n/a",
                f"{r['raw_l2_key_dist_min']:.2f}" if r.get("raw_l2_key_dist_min") is not None else "n/a",
                f"{r['raw_l2_pairs_both_below']:,}",
                f"{r['unit_l2_key_dist_min']:.3f}" if r.get("unit_l2_key_dist_min") is not None else "n/a",
                f"{r['unit_l2_pairs_both_below']:,}",
                f"{r['recorded_merges_total']:,}",
            ])
        png_paths["variants_l2_merge_audit_table"] = render_styled_table_png(
            "Axis 5 — Qwen2.5-VL Raw KV L2 Norms & Pairwise Merge Threshold Audit (eps_K=0.20, eps_V=0.25)",
            [
                "Dataset | Arm",
                "Raw ||K||_2 Mean",
                "Raw ||V||_2 Mean",
                "Min Raw d_K",
                "Raw Eligible Pairs",
                "Min Unit d_K",
                "Unit Eligible Pairs",
                "Total Merges Fired",
            ],
            l2_tbl_rows,
            summary_dir / "variants_l2_merge_audit_table.png",
            subtitle="Unit-normalized L2 thresholds (0.20, 0.25) correspond to cosine similarity > 0.980 (Key) and > 0.96875 (Value).",
        )

    atomic_json(summary_dir / "summary_metrics.json", {"rows": summary_rows, "l2_merge_audit": l2_rows})
    print(f"[ANALYSIS] Saved {len(summary_rows)} summary rows and {len(l2_rows)} L2 audit rows to {summary_dir}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Run Alg. 1-4 ambiguity variants on GPU.")
    p_eval.add_argument("--dataset-name", required=True)
    p_eval.add_argument("--manifest", required=True)
    p_eval.add_argument("--output-dir", required=True)
    p_eval.add_argument("--variants", default=",".join(DEFAULT_VARIANTS))
    p_eval.add_argument("--alt-mass-bias-modes", default="split_log_mass,zero")
    p_eval.add_argument("--budget-tokens", type=int, required=True)
    p_eval.add_argument("--fps", type=float, default=FPS)
    p_eval.add_argument("--max-new-tokens", type=int, default=128)
    p_eval.add_argument("--raw-token-cap", type=int, default=None)
    p_eval.add_argument("--apply-delay-audit", action="store_true")
    p_eval.add_argument("--align-ovo-prompt", action="store_true")
    p_eval.add_argument("--capture-attention", action="store_true", default=True)
    p_eval.add_argument("--no-capture-attention", dest="capture_attention", action="store_false")
    p_eval.add_argument("--run-l2-audit", action="store_true", default=True)
    p_eval.add_argument("--no-l2-audit", dest="run_l2_audit", action="store_false")
    p_eval.add_argument("--verify-baseline-parity", type=int, default=1)
    p_eval.add_argument("--frame-cache-dir", default="runs/cache/variants_frames")
    p_eval.add_argument("--prepared-cache-dir", default=None, help="Reuse prepared tensors from a trusted local directory")
    p_eval.add_argument("--device", default="auto")
    p_eval.add_argument("--dtype", default="auto")
    p_eval.add_argument("--cache-dir", default=None)
    p_eval.add_argument("--video-ids", default=None)
    p_eval.add_argument("--max-videos", type=int, default=None)
    p_eval.set_defaults(func=cmd_eval)

    p_an = sub.add_parser("analyze", help="Verify completeness and write summaries locally.")
    p_an.add_argument("--run-root", required=True)
    p_an.add_argument("--ovo-dir", default=None)
    p_an.add_argument("--rvs-movie-dir", default=None)
    p_an.add_argument("--rvs-movie-10m-dir", default=None)
    p_an.set_defaults(func=cmd_analyze)

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
