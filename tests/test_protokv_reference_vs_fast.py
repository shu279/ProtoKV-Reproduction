"""Independent verification suite for ProtoKV v1 (arXiv:2606.26762v1).

Structured in three parts:
  Part A: Hand-calculated self-verification of ``ProtoKVReference`` (without
          touching ``ProtoKVMemory``) plus strict standalone-independence checks.
  Part B: Deep mass-bias mathematical & code-path audit (exact integer-m center
          duplication vs Sx unnormalized total softmax weight under identical
          pseudo-token logits — explicitly distinguishing nonlinear normalized
          attention probabilities and read-out-only vs ingestion-time changes —
          Jensen's inequality with residuals, double-addition / ingest-vs-query
          backend audit, and read-out-only vs ingestion-time diagnostic summary
          schema verification).
  Part C: Multi-seed (seed=0, 1, 2) step-by-step comparison of ``ProtoKVReference``
          against production ``ProtoKVMemory`` in FP32 and BF16, covering both
          fixed-codebook and end-to-end warm-up regimes, token and step-fast paths,
          reconstructed KV, causal attention, and synthetic LM logits / NLL.

Epistemic note:
  Agreement between ``ProtoKVReference`` and ``ProtoKVMemory`` verifies coding
  correctness under shared paper interpretations; it does NOT prove that shared
  ambiguity resolutions match the ProtoKV authors' unreleased codebase.
"""
from __future__ import annotations

import ast
import inspect
import itertools
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor

from attention_prototype.protokv import ProtoKVConfig, ProtoKVMemory
from attention_prototype.protokv_reference import (
    ProtoKVReference,
    ProtoKVReferenceConfig,
    apply_rope_1d,
    decode_residual_modes_reference,
    reconstruct_and_rotate_keys,
    standalone_causal_attention,
    synthetic_lm_logits_and_nll,
)


# ---------------------------------------------------------------------------
# Helpers for Part B & Part C
# ---------------------------------------------------------------------------


def summarize_mass_bias_records(records: list[dict[str, Any]], delay_minutes: float = 30.0) -> dict[str, dict[str, Any]]:
    """Compute exact per-condition RVS-Ego metrics, separating ingest vs query-only overrides."""
    rvs = [
        r for r in records
        if r.get("benchmark") == "rvs_ego_36q" and float(r.get("delay_minutes", -1.0)) == float(delay_minutes)
    ]

    def _agg(items: list[dict[str, Any]], ingest_bias: str, query_bias: str) -> dict[str, Any]:
        n = len(items)
        assert n > 0
        acc = sum(1 for x in items if x.get("official_correct")) / n
        strict = sum(1 for x in items if x.get("strict_correct")) / n
        nll_ch_vals = [x["nll_choice_correct"] for x in items if x.get("nll_choice_correct") is not None]
        nll_choice_acc = sum(1 for v in nll_ch_vals if v) / len(nll_ch_vals) if nll_ch_vals else None
        nlls = sorted(float(x["nll"]) for x in items if x.get("nll") is not None)
        mean_nll = sum(nlls) / len(nlls) if nlls else None
        med_nll = nlls[len(nlls) // 2] if nlls else None
        sev = sum(1 for x in items if (x.get("anomaly") or {}).get("is_severe_anomaly"))
        emp = sum(1 for x in items if (x.get("anomaly") or {}).get("is_empty"))
        nov = sum(1 for x in items if (x.get("anomaly") or {}).get("has_no_valid_choice"))

        def _mean_attn(key: str) -> float | None:
            vals = [
                float(x["attention_diagnostics"]["overall"][key])
                for x in items
                if isinstance(x.get("attention_diagnostics"), dict)
                and isinstance(x["attention_diagnostics"].get("overall"), dict)
                and key in x["attention_diagnostics"]["overall"]
            ]
            return (sum(vals) / len(vals)) if vals else None

        return {
            "n": n,
            "ingest_bias": ingest_bias,
            "query_bias": query_bias,
            "official_acc": acc,
            "strict_acc": strict,
            "nll_choice_acc": nll_choice_acc,
            "mean_nll": mean_nll,
            "median_nll": med_nll,
            "severe_anomalies": sev,
            "empty_outputs": emp,
            "no_valid_choice": nov,
            "far_attn_share": _mean_attn("far_share"),
            "near_attn_share": _mean_attn("near_share"),
            "prefix_attn_share": _mean_attn("prefix_share"),
            "prompt_attn_share": _mean_attn("prompt_share"),
        }

    out: dict[str, dict[str, Any]] = {}
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for row in rvs:
        by_arm.setdefault(str(row.get("arm")), []).append(row)

    if "swa" in by_arm:
        out["swa"] = _agg(by_arm["swa"], ingest_bias="none_near_only", query_bias="none_near_only")
    if "protokv_full" in by_arm:
        full_rows = by_arm["protokv_full"]
        out["protokv_full"] = _agg(full_rows, ingest_bias="log_m", query_bias="log_m")
        for alt_key, q_label in (("split_log_mass", "log_m_over_s"), ("zero", "zero")):
            alt_items = [
                r["alt_mass_bias_results"][alt_key]
                for r in full_rows
                if isinstance(r.get("alt_mass_bias_results"), dict) and alt_key in r["alt_mass_bias_results"]
            ]
            if alt_items:
                out[f"protokv_full_query_only_{alt_key}"] = _agg(alt_items, ingest_bias="log_m", query_bias=q_label)
    if "no_mass_bias" in by_arm:
        out["no_mass_bias"] = _agg(by_arm["no_mass_bias"], ingest_bias="zero", query_bias="zero")
    return out


def compare_step_states(
    ref: ProtoKVReference,
    fast: ProtoKVMemory,
    *,
    step: int,
    float_atol: float,
    require_exact_int: bool = True,
) -> dict[str, Any]:
    """Compare every persistent state tensor between reference and fast implementations."""
    int_checks = {
        "masses": (ref.masses, fast.mass),
        "last_active": (ref.last_active, fast.updated_at),
        "anchors": (ref.anchors, fast.source_positions),
        "anchor_order": (ref.anchor_order, fast.source_order),
        "ever_used": (ref.ever_used, fast.ever_used),
        "generation": (ref.generation, fast.generation),
        "residual_count": (ref.residual_count, fast.residual_count),
    }
    if ref.config.residual_mode != "zero" and fast.key_histograms.numel() > 0:
        int_checks["hist_k"] = (ref.hist_k, fast.key_histograms)
        int_checks["hist_v"] = (ref.hist_v, fast.value_histograms)

    int_mismatches: dict[str, int] = {}
    for name, (a, b) in int_checks.items():
        diff_count = int((a != b).sum().item())
        if diff_count > 0:
            int_mismatches[name] = diff_count

    float_checks = {
        "centers_k": (ref.centers_k.float(), fast.key_centers.float()),
        "centers_v": (ref.centers_v.float(), fast.value_centers.float()),
        "spatial_mean": (ref.spatial_mean.float(), fast.spatial_mean.float()),
        "spatial_cov": (ref.spatial_cov.float(), fast.spatial_covariance.float()),
    }
    max_abs_diffs: dict[str, float] = {}
    float_exceeded: dict[str, float] = {}
    for name, (a, b) in float_checks.items():
        err = float((a - b).abs().max().item()) if a.numel() else 0.0
        max_abs_diffs[name] = err
        if err > float_atol:
            float_exceeded[name] = err

    counter_mismatches = {}
    for cname in ("merges", "reseeds", "decays", "dropped_tokens", "absorbed_visual_tokens"):
        if getattr(ref, cname) != getattr(fast, cname):
            counter_mismatches[cname] = (getattr(ref, cname), getattr(fast, cname))

    diverged = bool(float_exceeded or (require_exact_int and (int_mismatches or counter_mismatches)))
    return {
        "step": step,
        "diverged": diverged,
        "int_mismatches": int_mismatches,
        "float_max_abs_diff": max_abs_diffs,
        "float_exceeded": float_exceeded,
        "counter_mismatches": counter_mismatches,
    }


def _generate_synthetic_stream(
    seed: int,
    *,
    num_steps: int,
    tokens_per_step: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    include_delimiter: bool = True,
) -> list[tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
    """Deterministic multi-frame synthetic pre-RoPE stream with well-separated clusters."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    frames = []
    pos_cursor = 10
    for step in range(num_steps):
        k = torch.randn((num_layers, num_kv_heads, tokens_per_step, head_dim), generator=gen, dtype=torch.float32) * 0.6
        v = torch.randn((num_layers, num_kv_heads, tokens_per_step, head_dim), generator=gen, dtype=torch.float32) * 0.6
        # Inject occasional close vectors so merges can be exercised cleanly
        if step >= 3 and step % 4 == 0:
            k[:, :, 0] = k[:, :, 1] + 0.02 * torch.randn((num_layers, num_kv_heads, head_dim), generator=gen)
            v[:, :, 0] = v[:, :, 1] + 0.02 * torch.randn((num_layers, num_kv_heads, head_dim), generator=gen)
        pos_1d = torch.arange(pos_cursor, pos_cursor + tokens_per_step, dtype=torch.long)
        rows = torch.arange(tokens_per_step, dtype=torch.long) % 2
        cols = torch.arange(tokens_per_step, dtype=torch.long) // 2
        positions = torch.stack((pos_1d, rows, cols), dim=-1)
        pos_cursor += tokens_per_step
        is_vis = torch.ones((tokens_per_step,), dtype=torch.bool)
        if include_delimiter and tokens_per_step >= 3:
            is_vis[-1] = False
        spatial = torch.rand((tokens_per_step, 2), generator=gen, dtype=torch.float32)
        frames.append((k, v, positions, is_vis, spatial))
    return frames


# ---------------------------------------------------------------------------
# PART A: Standalone Independence & Hand-Worked Self-Verification
# ---------------------------------------------------------------------------


def test_reference_module_is_strictly_standalone():
    """Verify protokv_reference.py has ZERO imports from protokv.py or attention_prototype."""
    ref_path = Path(inspect.getsourcefile(ProtoKVReference))
    tree = ast.parse(ref_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("attention_prototype")
                assert "protokv" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert node.level == 0, f"Relative import forbidden in standalone reference: level={node.level}, mod={mod}"
            assert not mod.startswith("attention_prototype")
            assert "protokv" not in mod
    assert not issubclass(ProtoKVReference, ProtoKVMemory)


def test_reference_hand_worked_gradual_fill_and_budget():
    """Hand-worked check of default 4k budget, FIFO eviction, delimiter drop, and gradual fill."""
    assert ProtoKVReferenceConfig().context_tokens == 4000
    cfg = ProtoKVReferenceConfig(
        near_tokens=1, prototypes=3, pseudo_tokens=2, subspaces=2, codewords=2,
        beam_size=4, warmup_residuals=3, reservoir_size=4,
        merge_key_threshold=0.0, merge_value_threshold=0.0,
    )
    ref = ProtoKVReference(cfg, num_layers=1, num_kv_heads=1, head_dim=4)
    # Append 3 tokens: [vis0, nonvis_delim, vis1]; near_tokens=1 -> evict vis0 & nonvis_delim
    keys = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [9.0, 9.0, 9.0, 9.0], [0.0, 1.0, 0.0, 0.0]]]])
    vals = torch.tensor([[[[2.0, 0.0, 0.0, 0.0], [8.0, 8.0, 8.0, 8.0], [0.0, 3.0, 0.0, 0.0]]]])
    pos = torch.tensor([[10, 0, 0], [11, 0, 0], [12, 0, 1]])
    vis = torch.tensor([True, False, True])
    sp = torch.tensor([[0.2, 0.4], [0.0, 0.0], [0.8, 0.6]])
    ref.begin_frame(1)
    ref.append(keys, vals, pos, vis, spatial=sp)
    ref.compress()

    assert ref.num_near == 1
    assert ref.dropped_tokens == 1
    assert ref.absorbed_visual_tokens == 1
    assert ref.reseeds == 0  # Never pre-fill never-used slots 1 & 2 during maintenance
    assert ref.masses.tolist() == [[1, 0, 0]]
    assert ref.ever_used.tolist() == [[True, False, False]]
    torch.testing.assert_close(ref.centers_k[0, 0], torch.tensor([1.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(ref.centers_v[0, 0], torch.tensor([2.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(ref.spatial_mean[0, 0], torch.tensor([0.2, 0.4]))
    torch.testing.assert_close(ref.spatial_cov[0, 0], torch.eye(2))
    assert ref.anchors[0, 0].tolist() == [10, 0, 0]
    assert int(ref.last_active[0, 0].item()) == 1

    # Materialize: near has 1 token (bias 0), slot 0 has 2 pseudo-tokens (bias log(1)=0), slots 1..2 have -inf
    mk, mv, mpos, mbias = ref.materialize_with_bias()
    assert mk.shape == (1, 1, 1 + 3 * 2, 4)
    assert mbias[0, 0, 0].item() == 0.0
    assert mbias[0, 0, 1:3].tolist() == [0.0, 0.0]
    assert torch.isneginf(mbias[0, 0, 3:]).all()


def test_reference_hand_worked_assignment_and_ema():
    """Hand-calculated verification of Eq. (1) assignment, K/V EMA, post-mean cov EMA, and residuals."""
    cfg = ProtoKVReferenceConfig(
        near_tokens=0, prototypes=2, pseudo_tokens=2, subspaces=2, codewords=2,
        beam_size=4, key_rate=0.25, value_rate=0.5, spatial_rate=0.5,
        spatial_weight=0.5, idle_weight=2.0, idle_threshold=10, decay_rate=0.0,
        warmup_residuals=10, reservoir_size=10,
        merge_key_threshold=0.0, merge_value_threshold=0.0,
    )
    ref = ProtoKVReference(cfg, num_layers=1, num_kv_heads=1, head_dim=4)
    # Initialize slot 0 at step 1, slot 1 at step 5
    ref.begin_frame(1)
    ref.append(
        torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]]),
        torch.tensor([[[[0.0, 2.0, 0.0, 0.0]]]]),
        torch.tensor([[100, 0, 0]]),
        torch.tensor([True]),
        spatial=torch.tensor([[0.0, 0.0]]),
    )
    ref.compress()
    ref.begin_frame(5)
    ref.append(
        torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]]),
        torch.tensor([[[[0.0, 0.0, 4.0, 0.0]]]]),
        torch.tensor([[101, 0, 1]]),
        torch.tensor([True]),
        spatial=torch.tensor([[1.0, 0.0]]),
    )
    ref.compress()

    # At step 12: slot 0 is idle (12 - 1 = 11 > 10 -> +2.0 penalty), slot 1 is active (12 - 5 = 7 <= 10 -> +0.0)
    # Incoming token k=[1, 0, 0, 0], v=[0, 0, 0, 8], spatial=[0.0, 0.0]:
    #   slot 0: -cos = -1.0, d_Mah = 0.0, idle = +2.0 -> score = +1.0
    #   slot 1: -cos = -1.0, d_Mah = sqrt(1^2 / (1 + 1e-4)) ≈ 0.99995, idle = 0 -> score ≈ -0.500025
    # Therefore slot 1 MUST win despite being farther spatially!
    ref.begin_frame(12)
    ref.append(
        torch.tensor([[[[5.0, 0.0, 0.0, 0.0]]]]),  # parallel to [1,0,0,0] so cos = 1.0
        torch.tensor([[[[0.0, 0.0, 0.0, 8.0]]]]),
        torch.tensor([[200, 0, 0]]),
        torch.tensor([True]),
        spatial=torch.tensor([[0.0, 0.0]]),
    )
    ref.compress()

    assert ref.masses.tolist() == [[1, 2]]
    # Hand-worked EMA on slot 1:
    # c_1 = 0.75 * [1,0,0,0] + 0.25 * [5,0,0,0] = [2,0,0,0]
    # p_1 = 0.5 * [0,0,4,0] + 0.5 * [0,0,0,8] = [0,0,2,4]
    # mu_1 = 0.5 * [1,0] + 0.5 * [0,0] = [0.5, 0.0]
    # delta = [0,0] - [0.5,0] = [-0.5, 0] -> outer = [[0.25, 0], [0, 0]]
    # Sigma_1 = 0.5 * I_2 + 0.5 * [[0.25, 0], [0, 0]] = [[0.625, 0], [0, 0.5]]
    torch.testing.assert_close(ref.centers_k[0, 1], torch.tensor([2.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(ref.centers_v[0, 1], torch.tensor([0.0, 0.0, 2.0, 4.0]))
    torch.testing.assert_close(ref.spatial_mean[0, 1], torch.tensor([0.5, 0.0]))
    torch.testing.assert_close(ref.spatial_cov[0, 1], torch.tensor([[0.625, 0.0], [0.0, 0.5]]))
    assert ref.anchors[0, 1].tolist() == [200, 0, 0]
    assert int(ref.last_active[0, 1].item()) == 12
    # Warmup buffer recorded post-EMA residual: rk = [5,0,0,0]-[2,0,0,0] = [3,0,0,0], rv = [0,0,-2,4]
    rk_rec, rv_rec, rec_slot, _ = ref._warmup_buffers[0][0]
    assert rec_slot == 1
    torch.testing.assert_close(rk_rec, torch.tensor([3.0, 0.0, 0.0, 0.0]))
    torch.testing.assert_close(rv_rec, torch.tensor([0.0, 0.0, -2.0, 4.0]))


def test_reference_hand_worked_idle_decay_and_reseed():
    """Hand-worked verification of Alg. 2 idle decay floor, histogram preservation, and recycling."""
    cfg = ProtoKVReferenceConfig(
        near_tokens=2, prototypes=2, pseudo_tokens=2, subspaces=2, codewords=2,
        beam_size=4, idle_threshold=10, decay_rate=0.05, maintenance_unit="step",
        merge_key_threshold=0.0, merge_value_threshold=0.0,
    )
    ref = ProtoKVReference(cfg, num_layers=1, num_kv_heads=1, head_dim=4)
    # Append 3 tokens at step 0 -> evict token 0 into slot 0; tokens 1, 2 remain in near buffer
    ref.begin_frame(0)
    ref.append(
        torch.tensor([[[[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0]]]]),
        torch.tensor([[[[1.0, 0, 0, 0], [0, 2.0, 0, 0], [0, 0, 3.0, 0]]]]),
        torch.tensor([[0, 0, 0], [1, 0, 1], [2, 1, 0]]),
        torch.tensor([True, True, True]),
        spatial=torch.tensor([[0.0, 0.0], [0.5, 0.0], [1.0, 1.0]]),
    )
    ref.compress()
    ref.masses[0, 0] = 20
    ref.hist_k[0, 0].fill_(5)
    ref.residual_count[0, 0] = 10

    # At step 10 (10 - 0 == 10, NOT > 10): no decay
    ref.begin_frame(10)
    ref._maintenance(0, ref.num_near)
    assert int(ref.masses[0, 0].item()) == 20
    assert ref.decays == 0

    # At step 11 (11 - 0 = 11 > 10): floor(20 * 0.95) = 19, histograms preserved
    ref.begin_frame(11)
    ref._maintenance(0, ref.num_near)
    assert int(ref.masses[0, 0].item()) == 19
    assert ref.decays == 1
    assert (ref.hist_k[0, 0] == 5).all()

    # Force mass=1 and step 12 -> floor(1 * 0.95) = 0 -> retired & reseeded from MOST RECENT near visual token ([0,0,1,0])
    ref.masses[0, 0] = 1
    prev_gen = int(ref.generation[0, 0].item())
    ref.begin_frame(12)
    ref._maintenance(0, ref.num_near)
    assert int(ref.masses[0, 0].item()) == 1
    assert int(ref.masses[0, 1].item()) == 0  # never-used slot 1 untouched
    assert int(ref.generation[0, 0].item()) == prev_gen + 1
    assert ref.reseeds == 1
    assert not ref.hist_k[0, 0].any()
    assert int(ref.residual_count[0, 0].item()) == 0
    torch.testing.assert_close(ref.centers_k[0, 0], torch.tensor([0.0, 0.0, 1.0, 0.0]))
    torch.testing.assert_close(ref.centers_v[0, 0], torch.tensor([0.0, 0.0, 3.0, 0.0]))


def test_reference_hand_worked_merge_and_norm_switches():
    """Hand-worked merge algebra (old-mass pooled covariance) + raw_l2 vs unit_l2 + reseed_on_merge."""
    # 1. Exact pooled covariance & weighted center algebra
    cfg = ProtoKVReferenceConfig(
        near_tokens=1, prototypes=2, pseudo_tokens=2, subspaces=2, codewords=2,
        beam_size=4, merge_key_threshold=0.20, merge_value_threshold=0.25,
        reseed_on_merge=False,
    )
    ref = ProtoKVReference(cfg, num_layers=1, num_kv_heads=1, head_dim=4)
    ref._init_slot(0, 0, torch.full((4,), 1.0), torch.full((4,), 2.0), torch.tensor([0.0, 0.0]), torch.tensor([10, 0, 0]), 10)
    ref._init_slot(0, 1, torch.full((4,), 3.0), torch.full((4,), 4.0), torch.tensor([1.0, 0.0]), torch.tensor([5, 0, 0]), 5)
    ref.masses[0, 0], ref.masses[0, 1] = 2, 6
    ref.hist_k[0, 0].fill_(2)
    ref.hist_k[0, 1].fill_(6)
    ref.residual_count[0, 0], ref.residual_count[0, 1] = 2, 6
    ref.last_active[0, 0], ref.last_active[0, 1] = 1, 4
    ref._merge_pair(0, 0, 1)

    torch.testing.assert_close(ref.centers_k[0, 0], torch.full((4,), 2.5))
    torch.testing.assert_close(ref.centers_v[0, 0], torch.full((4,), 3.5))
    torch.testing.assert_close(ref.spatial_mean[0, 0], torch.tensor([0.75, 0.0]))
    # Pooled cov: (2*(1 + 0.75^2) + 6*(1 + 0.25^2)) / 8 = (2*1.5625 + 6*1.0625)/8 = 9.5/8 = 1.1875
    torch.testing.assert_close(ref.spatial_cov[0, 0], torch.diag(torch.tensor([1.1875, 1.0])))
    assert ref.masses.tolist() == [[8, 0]]
    assert ref.ever_used.tolist() == [[True, False]]  # reseed_on_merge=False
    assert (ref.hist_k[0, 0] == 8).all() and not ref.hist_k[0, 1].any()
    assert ref.anchors[0, 0].tolist() == [10, 0, 0]  # max_order kept slot 0's anchor (10 > 5)
    assert int(ref.last_active[0, 0].item()) == 4

    # 2. merge_norm_mode: raw_l2 vs unit_l2 on scaled collinear vectors [10,0,0,0] and [11,0,0,0]
    for mode, expected_merges in (("raw_l2", 0), ("unit_l2", 1)):
        c_m = ProtoKVReferenceConfig(
            near_tokens=1, prototypes=2, pseudo_tokens=2, subspaces=2, codewords=2,
            beam_size=4, merge_key_threshold=0.20, merge_value_threshold=0.25,
            merge_norm_mode=mode, reseed_on_merge=True, maintenance_unit="step",
        )
        r_m = ProtoKVReference(c_m, num_layers=1, num_kv_heads=1, head_dim=4)
        r_m.append(
            torch.tensor([[[[10.0, 0, 0, 0], [11.0, 0, 0, 0], [0.0, 5.0, 0, 0]]]]),
            torch.tensor([[[[10.0, 0, 0, 0], [11.0, 0, 0, 0], [0.0, 5.0, 0, 0]]]]),
            torch.tensor([[0, 0, 0], [1, 0, 1], [2, 1, 0]]),
            torch.tensor([True, True, True]),
            spatial=torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.9, 0.9]]),
        )
        r_m.compress()
        assert r_m.merges == expected_merges
        if expected_merges == 1:
            # reseed_on_merge=True immediately reseeded slot 1 from near token [0, 5, 0, 0]
            assert r_m.reseeds == 1
            assert r_m.masses.tolist() == [[2, 1]]
            torch.testing.assert_close(r_m.centers_k[0, 1], torch.tensor([0.0, 5.0, 0.0, 0.0]))


def test_reference_hand_worked_pq_beam_and_reconstruction():
    """Hand-worked Eq. (3) & Alg. 3 beam decoding vs exhaustive enumeration."""
    hist = torch.tensor([[9, 1], [3, 7]], dtype=torch.int32)
    cb = torch.tensor([[[0.0, 0.0], [10.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    decoded = decode_residual_modes_reference(hist, cb, num_modes=4, beam_size=4, smoothing=1e-6)

    # Exact closed-form probabilities:
    # g=0: P(0)=(9+1e-6)/(10+2e-6)≈0.9, P(1)≈0.1
    # g=1: P(0)≈0.3, P(1)≈0.7
    # Exact tuple probabilities: (0,1)=0.63, (0,0)=0.27, (1,1)=0.07, (1,0)=0.03
    expected = torch.tensor([
        [0.0, 0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0, 1.0],
        [10.0, 0.0, 0.0, 0.0],
    ])
    torch.testing.assert_close(decoded, expected)


def test_rope_application_order_after_vs_before_reconstruction():
    """Explicitly verify RoPE(c + r, p) == RoPE(c, p) + RoPE(r, p) != RoPE(c, p) + r."""
    c = torch.tensor([[[1.0, 2.0, -0.5, 0.75]]])  # [B=1, K=1, D=4]
    r = torch.tensor([[[[0.3, -0.4, 0.2, 0.1], [-0.3, 0.4, -0.2, -0.1]]]])  # [1, 1, S=2, 4]
    pos = torch.tensor([[17]])  # [1, 1]

    after = reconstruct_and_rotate_keys(c, r, pos, rope_order="after_reconstruction")
    # Linearity of orthogonal RoPE: RoPE(c + r) == RoPE(c) + RoPE(r)
    rot_c = apply_rope_1d(c, pos)
    rot_r = apply_rope_1d(r.reshape(1, 2, 4), pos.expand(1, 2)).reshape(1, 1, 2, 4)
    torch.testing.assert_close(after, rot_c[:, :, None, :] + rot_r, atol=1e-6, rtol=1e-6)

    # Misordered RoPE(c) + r omits rotating the residual and diverges substantially
    before = reconstruct_and_rotate_keys(c, r, pos, rope_order="before_reconstruction")
    diff = float((after - before).abs().max().item())
    assert diff > 0.2, f"Expected substantial divergence for misordered RoPE, got {diff}"

    # Verify exact inverse RoPE round-trip
    recovered = apply_rope_1d(rot_c, pos, inverse=True)
    torch.testing.assert_close(recovered, c, atol=1e-6, rtol=1e-6)


def test_query_time_state_invariance():
    """Query-time materialization and attention must never mutate persistent memory state."""
    cfg = ProtoKVReferenceConfig(
        near_tokens=2, prototypes=3, pseudo_tokens=4, subspaces=2, codewords=4,
        beam_size=8, warmup_residuals=4, reservoir_size=8,
    )
    ref = ProtoKVReference(cfg, num_layers=1, num_kv_heads=1, head_dim=4)
    for step, (k, v, pos, vis, sp) in enumerate(
        _generate_synthetic_stream(0, num_steps=6, tokens_per_step=4, num_layers=1, num_kv_heads=1, head_dim=4)
    ):
        ref.begin_frame(step)
        ref.append(k, v, pos, vis, spatial=sp)
        ref.compress()

    before = ref.snapshot_state()
    split = ref.materialize_split()
    queries = torch.randn((1, 2, 3, 4))
    q_pos = torch.tensor([100, 101, 102])
    out, diag = standalone_causal_attention(
        queries,
        split["near_k"], split["near_v"], split["near_pos"],
        split["proto_k"], split["proto_v"], split["proto_pos"], split["proto_bias"],
        q_pos,
        return_weights=True,
    )
    assert out.shape == (1, 2, 3, 4)
    torch.testing.assert_close(diag["near_attention_mass"] + diag["far_attention_mass"], torch.ones((1, 2, 3)), atol=1e-6, rtol=1e-6)
    after = ref.snapshot_state()
    for name, orig in before.items():
        assert torch.equal(orig, after[name]), f"Query-time readout mutated persistent tensor {name}!"


# ---------------------------------------------------------------------------
# PART B: Deep Mass-Bias Mathematical & Empirical Audit (Section 4.4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("S", [4, 8])
def test_mass_bias_hand_worked_integer_duplication_equivalence_and_s_overweighting(S: int):
    """Hand-worked proof with distinct logits across near tokens and multiple prototypes:
    - log(m/S) matches EXACT integer-m physical center duplication (atol=1e-6)
    - With identical pseudo-token logits (residual_mode='zero'), log(m) yields exact Sx
      the UNNORMALIZED total softmax weight (sum_{s=1}^S exp(z + log m) = S*m*exp(z) vs
      m*exp(z), i.e. +log(S) nats per pseudo-token and Sx far-to-near odds ratio; e.g.
      8x / +2.0794 nats at K_s = S = 8).
    - Normalized attention probabilities are strictly NOT Sx (nonlinear softmax denominator
      coupling with near/prefix/other prototypes), so generation-collapse causality cannot
      be claimed directly as 'Sx' from this unnormalized factor alone.
    - zero applies S*exp(z_k) regardless of m_k.
    """
    d = 4
    scale = 1.0 / math.sqrt(d)  # 0.5
    q = torch.tensor([[[[2.0, 0.0, 0.0, 0.0]]]])  # [L=1, H=1, T_q=1, D=4]

    # Two distinct near tokens:
    #   near 0: k=[1,0,0,0] -> z_n0 = 2*1*0.5 = 1.0,  v=[1, 0, 0, 0]
    #   near 1: k=[-0.5,0,0,0] -> z_n1 = -0.5,        v=[0, 1, 0, 0]
    near_k = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [-0.5, 0.0, 0.0, 0.0]]]])
    near_v = torch.tensor([[[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]]])
    near_pos = torch.tensor([[[[0, 0, 0], [1, 0, 0]]]])

    # Two distinct far prototypes with integer masses m0=16, m1=4:
    #   proto 0: c=[0.5,0,0,0] -> z_p0 = 0.5,  p=[0, 0, 1, 0], m0 = 16
    #   proto 1: c=[0.0,1,0,0] -> z_p1 = 0.0,  p=[0, 0, 0, 1], m1 = 4
    m0, m1 = 16, 4
    c0 = torch.tensor([0.5, 0.0, 0.0, 0.0])
    c1 = torch.tensor([0.0, 1.0, 0.0, 0.0])
    p0 = torch.tensor([0.0, 0.0, 1.0, 0.0])
    p1 = torch.tensor([0.0, 0.0, 0.0, 1.0])

    # Closed-form hand calculation of exact integer-m duplication:
    z_n0, z_n1, z_p0, z_p1 = 1.0, -0.5, 0.5, 0.0
    w_n0 = math.exp(z_n0)
    w_n1 = math.exp(z_n1)
    w_p0_dup = m0 * math.exp(z_p0)
    w_p1_dup = m1 * math.exp(z_p1)
    Z_dup = w_n0 + w_n1 + w_p0_dup + w_p1_dup
    expected_out_dup = torch.tensor([w_n0 / Z_dup, w_n1 / Z_dup, w_p0_dup / Z_dup, w_p1_dup / Z_dup])
    expected_far_dup = (w_p0_dup + w_p1_dup) / Z_dup

    # Also build the literal physical duplication tensor (2 near + 16 copies of p0 + 4 copies of p1, bias=0)
    dup_far_k = torch.cat([c0.expand(m0, d), c1.expand(m1, d)], dim=0)[None, None]
    dup_far_v = torch.cat([p0.expand(m0, d), p1.expand(m1, d)], dim=0)[None, None]
    dup_far_pos = torch.zeros((1, 1, m0 + m1, 3), dtype=torch.long)
    dup_far_bias = torch.zeros((1, 1, m0 + m1), dtype=torch.float32)
    out_physical_dup, diag_physical_dup = standalone_causal_attention(
        q, near_k, near_v, near_pos, dup_far_k, dup_far_v, dup_far_pos, dup_far_bias,
        torch.tensor([5]), apply_rope=False, return_weights=True,
    )
    torch.testing.assert_close(out_physical_dup[0, 0, 0], expected_out_dup, atol=1e-6, rtol=1e-6)
    assert math.isclose(float(diag_physical_dup["far_attention_mass"].item()), expected_far_dup, rel_tol=1e-6)

    # Now evaluate ProtoKVReference (zero residuals -> S identical pseudo-tokens per prototype)
    # across all 3 mass_bias_modes: "log_m_over_s", "log_m", "zero"
    results = {}
    for mode in ("log_m_over_s", "log_m", "zero"):
        cfg = ProtoKVReferenceConfig(
            near_tokens=2, prototypes=2, pseudo_tokens=S, subspaces=2, codewords=4,
            beam_size=max(8, S), residual_mode="zero", mass_bias_mode=mode,
        )
        ref = ProtoKVReference(cfg, num_layers=1, num_kv_heads=1, head_dim=d)
        ref.append(near_k, near_v, near_pos[0, 0], torch.tensor([True, True]), spatial=torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
        ref._init_slot(0, 0, c0, p0, torch.tensor([0.0, 0.0]), torch.tensor([0, 0, 0]), 0)
        ref._init_slot(0, 1, c1, p1, torch.tensor([1.0, 0.0]), torch.tensor([0, 0, 0]), 1)
        ref.masses[0, 0] = m0
        ref.masses[0, 1] = m1
        split = ref.materialize_split()
        out, diag = standalone_causal_attention(
            q, split["near_k"], split["near_v"], split["near_pos"],
            split["proto_k"], split["proto_v"], split["proto_pos"], split["proto_bias"],
            torch.tensor([5]), apply_rope=False, return_weights=True,
        )
        results[mode] = (out[0, 0, 0], float(diag["far_attention_mass"].item()), float(diag["near_attention_mass"].item()))

    # 1. log(m/S) reproduces exact integer-m duplication bit-faithfully!
    torch.testing.assert_close(results["log_m_over_s"][0], expected_out_dup, atol=1e-6, rtol=1e-6)
    assert math.isclose(results["log_m_over_s"][1], expected_far_dup, rel_tol=1e-6)

    # 2. log(m) yields exact Sx the UNNORMALIZED total softmax weight:
    #    sum_{s=1}^S exp(z_p + log m) = S * m * exp(z_p) vs m * exp(z_p) (+log(S) nats).
    w_p0_lit = S * m0 * math.exp(z_p0)
    w_p1_lit = S * m1 * math.exp(z_p1)
    assert math.isclose(w_p0_lit / w_p0_dup, float(S), rel_tol=1e-12)
    assert math.isclose(w_p1_lit / w_p1_dup, float(S), rel_tol=1e-12)
    Z_lit = w_n0 + w_n1 + w_p0_lit + w_p1_lit
    expected_out_lit = torch.tensor([w_n0 / Z_lit, w_n1 / Z_lit, w_p0_lit / Z_lit, w_p1_lit / Z_lit])
    expected_far_lit = (w_p0_lit + w_p1_lit) / Z_lit
    torch.testing.assert_close(results["log_m"][0], expected_out_lit, atol=1e-6, rtol=1e-6)
    assert math.isclose(results["log_m"][1], expected_far_lit, rel_tol=1e-6)
    # Verify exact Sx ratio of far/near odds (equivalently unnormalized far weight ratio):
    odds_dup = results["log_m_over_s"][1] / results["log_m_over_s"][2]
    odds_lit = results["log_m"][1] / results["log_m"][2]
    assert math.isclose(odds_lit / odds_dup, float(S), rel_tol=1e-6)
    # Normalized attention probability ratio is strictly < S due to nonlinear softmax denominator coupling!
    normalized_far_prob_ratio = results["log_m"][1] / results["log_m_over_s"][1]
    assert 1.0 < normalized_far_prob_ratio < float(S)
    # Extra logit bias in nats is exactly +log(S) (+2.0794415 nats for K_s = S = 8)
    assert math.isclose(math.log(odds_lit / odds_dup), math.log(S), rel_tol=1e-6)
    if S == 8:
        assert math.isclose(math.log(odds_lit / odds_dup), 2.0794415416798357, rel_tol=1e-6)

    # 3. zero bias gives S * exp(z_p) independent of m_k
    w_p0_zero = S * math.exp(z_p0)
    w_p1_zero = S * math.exp(z_p1)
    Z_zero = w_n0 + w_n1 + w_p0_zero + w_p1_zero
    expected_out_zero = torch.tensor([w_n0 / Z_zero, w_n1 / Z_zero, w_p0_zero / Z_zero, w_p1_zero / Z_zero])
    torch.testing.assert_close(results["zero"][0], expected_out_zero, atol=1e-6, rtol=1e-6)
    assert results["log_m"][1] > results["log_m_over_s"][1] > results["zero"][1]


def test_mass_bias_nonzero_residual_jensens_inequality():
    """Verify Jensen's inequality: centered non-zero residuals strictly inflate far weight."""
    d, S, m = 4, 4, 16
    scale = 1.0 / math.sqrt(d)  # 0.5
    q = torch.tensor([[[[2.0, 0.0, 0.0, 0.0]]]])
    c = torch.tensor([0.5, 0.0, 0.0, 0.0])  # q·c / sqrt(d) = 0.5
    # Centered non-zero residuals: sum_s r_s = 0, but q·r_s / sqrt(d) = [+1.5, +0.5, -0.5, -1.5]
    residuals = torch.tensor([
        [1.5, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.0],
        [-0.5, 0.0, 0.0, 0.0],
        [-1.5, 0.0, 0.0, 0.0],
    ])
    assert torch.allclose(residuals.mean(dim=0), torch.zeros(d))
    z_center = float((q[0, 0, 0] @ c) * scale)
    z_modes = (residuals + c[None, :]) @ q[0, 0, 0] * scale

    mean_exp_modes = float(torch.exp(z_modes).mean().item())
    exp_center = math.exp(z_center)
    # Strict convexity of exp -> Jensen's inequality: (1/S) sum exp(q·(c+r_s)/sqrt(d)) > exp(q·c/sqrt(d))
    assert mean_exp_modes > exp_center * 1.5

    # Compare far attention share against a single near token with z_near = 1.0
    near_k = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]])
    near_v = torch.tensor([[[[1.0, 0.0, 0.0, 0.0]]]])
    near_pos = torch.zeros((1, 1, 1, 3), dtype=torch.long)
    proto_k_zero_res = c.expand(1, 1, S, d).clone()
    proto_k_with_res = (c[None, :] + residuals)[None, None]
    proto_v = torch.zeros((1, 1, S, d))
    proto_pos = torch.zeros((1, 1, S, 3), dtype=torch.long)

    bias_split = torch.full((1, 1, S), math.log(m / S))
    bias_lit = torch.full((1, 1, S), math.log(m))

    _, d_split_zero = standalone_causal_attention(
        q, near_k, near_v, near_pos, proto_k_zero_res, proto_v, proto_pos, bias_split,
        torch.tensor([2]), apply_rope=False, return_weights=True,
    )
    _, d_split_res = standalone_causal_attention(
        q, near_k, near_v, near_pos, proto_k_with_res, proto_v, proto_pos, bias_split,
        torch.tensor([2]), apply_rope=False, return_weights=True,
    )
    _, d_lit_res = standalone_causal_attention(
        q, near_k, near_v, near_pos, proto_k_with_res, proto_v, proto_pos, bias_lit,
        torch.tensor([2]), apply_rope=False, return_weights=True,
    )
    assert float(d_lit_res["far_attention_mass"]) > float(d_split_res["far_attention_mass"]) > float(d_split_zero["far_attention_mass"])


def test_no_double_addition_and_ingest_vs_query_backend_audit():
    """Verify production protokv.py / protokv_backend.py / llava_ov_backend.py never double-add mass bias."""
    from attention_prototype.llava_ov_backend import LlavaOnevisionVideoBackend
    from attention_prototype.protokv_backend import ProtoKVBackend

    cfg = ProtoKVConfig(
        near_tokens=1, prototypes=2, pseudo_tokens=4, subspaces=2, codewords=2,
        beam_size=4, mass_bias_mode="log_mass", residual_mode="zero",
    )
    mem = ProtoKVMemory(cfg, num_layers=1, num_kv_heads=2, head_dim=4)
    mem.append(
        torch.randn((1, 2, 3, 4)), torch.randn((1, 2, 3, 4)),
        torch.tensor([[0, 0, 0], [1, 0, 1], [2, 1, 0]]), torch.tensor([True, True, True]),
        spatial=torch.tensor([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]]),
    )
    mem.compress()
    mem.mass[0, 0] = 16
    mem.mass[0, 1] = 0
    mem.mass[1, 0] = 8
    mem.mass[1, 1] = 4

    _, _, _, bias = mem.materialize_with_bias()
    # Near token (idx 0) has exact 0 bias; active far slots have exact single log(m), inactive has -inf
    assert (bias[:, :, 0] == 0.0).all()
    torch.testing.assert_close(bias[0, 0, 1:5], torch.full((4,), math.log(16.0)))
    assert torch.isneginf(bias[0, 0, 5:9]).all()
    torch.testing.assert_close(bias[0, 1, 1:5], torch.full((4,), math.log(8.0)))
    torch.testing.assert_close(bias[0, 1, 5:9], torch.full((4,), math.log(4.0)))

    # Verify LlavaOnevisionVideoBackend._apply_mass_bias_override REPLACES (never adds!) bias
    dummy_llava = object.__new__(LlavaOnevisionVideoBackend)
    dummy_llava.num_layers = 1
    dummy_llava.num_kv_heads = 2
    dummy_llava.num_query_heads = 4
    for override, expected_h0_s0 in (
        ("split_log_mass", math.log(16.0 / 4.0)),
        ("zero", 0.0),
        ("log_mass", math.log(16.0)),
    ):
        dummy_llava.mass_bias_override = override
        replaced = dummy_llava._apply_mass_bias_override(mem, bias)
        torch.testing.assert_close(replaced[0, 0, 1:5], torch.full((4,), expected_h0_s0))
        assert torch.isneginf(replaced[0, 0, 5:9]).all()  # inactive always stays -inf

    # Verify ProtoKVBackend._attention_mask_with_mass adds bias ONCE and pads query tokens with 0
    dummy_qwen = object.__new__(ProtoKVBackend)
    dummy_qwen.num_query_heads = 4
    dummy_qwen.num_kv_heads = 2
    base_mask = torch.zeros((1, 1, 2, 11), dtype=torch.float32)  # 9 past + 2 new query tokens
    out_mask = dummy_qwen._attention_mask_with_mass(base_mask, bias[0], query_length=2, key_length=11, hidden=torch.zeros(1))
    assert out_mask.shape == (1, 4, 2, 11)
    # GQA group 0 (q heads 0, 1) receives kv head 0's exact bias ONCE; new query positions [9:11] stay 0
    torch.testing.assert_close(out_mask[0, 0, 0, 1:5], torch.full((4,), math.log(16.0)))
    torch.testing.assert_close(out_mask[0, 1, 1, 1:5], torch.full((4,), math.log(16.0)))
    assert (out_mask[0, :, :, 9:] == 0.0).all()


def test_readonly_mass_bias_summary_separates_ingest_and_query_overrides():
    """Verify aggregator separates read-out-only overrides (on log(m)-ingested KV)
    from full ingestion+readout changes cleanly."""
    synth = [
        {
            "benchmark": "rvs_ego_36q", "delay_minutes": 30.0, "arm": "swa",
            "official_correct": True, "strict_correct": True, "nll_choice_correct": True, "nll": 0.9,
            "anomaly": {"is_severe_anomaly": False, "is_empty": False, "has_no_valid_choice": False},
            "attention_diagnostics": {"overall": {"far_share": 0.0, "near_share": 0.16, "prefix_share": 0.40, "prompt_share": 0.44}},
        },
        {
            "benchmark": "rvs_ego_36q", "delay_minutes": 30.0, "arm": "protokv_full",
            "official_correct": False, "strict_correct": False, "nll_choice_correct": True, "nll": 12.9,
            "anomaly": {"is_severe_anomaly": True, "is_empty": True, "has_no_valid_choice": True},
            "attention_diagnostics": {"overall": {"far_share": 0.71, "near_share": 0.02, "prefix_share": 0.19, "prompt_share": 0.08}},
            "alt_mass_bias_results": {
                "split_log_mass": {
                    "official_correct": False, "strict_correct": False, "nll_choice_correct": True, "nll": 4.3,
                    "anomaly": {"is_severe_anomaly": True, "is_empty": False, "has_no_valid_choice": True},
                    "attention_diagnostics": {"overall": {"far_share": 0.44, "near_share": 0.09, "prefix_share": 0.26, "prompt_share": 0.21}},
                },
                "zero": {
                    "official_correct": True, "strict_correct": True, "nll_choice_correct": True, "nll": 1.25,
                    "anomaly": {"is_severe_anomaly": False, "is_empty": False, "has_no_valid_choice": False},
                    "attention_diagnostics": {"overall": {"far_share": 0.24, "near_share": 0.16, "prefix_share": 0.27, "prompt_share": 0.32}},
                },
            },
        },
        {
            "benchmark": "rvs_ego_36q", "delay_minutes": 30.0, "arm": "no_mass_bias",
            "official_correct": True, "strict_correct": True, "nll_choice_correct": True, "nll": 0.96,
            "anomaly": {"is_severe_anomaly": False, "is_empty": False, "has_no_valid_choice": False},
            "attention_diagnostics": {"overall": {"far_share": 0.12, "near_share": 0.04, "prefix_share": 0.40, "prompt_share": 0.44}},
        },
    ]
    summary = summarize_mass_bias_records(synth, delay_minutes=30.0)
    assert set(summary.keys()) == {
        "swa",
        "protokv_full",
        "protokv_full_query_only_split_log_mass",
        "protokv_full_query_only_zero",
        "no_mass_bias",
    }
    assert summary["protokv_full_query_only_split_log_mass"]["ingest_bias"] == "log_m"
    assert summary["protokv_full_query_only_split_log_mass"]["query_bias"] == "log_m_over_s"
    assert summary["protokv_full_query_only_zero"]["ingest_bias"] == "log_m"
    assert summary["protokv_full_query_only_zero"]["query_bias"] == "zero"
    assert summary["no_mass_bias"]["ingest_bias"] == "zero"
    assert summary["no_mass_bias"]["query_bias"] == "zero"


# ---------------------------------------------------------------------------
# PART C: Multi-Seed Step-by-Step Comparison — Reference vs Fast (FP32 & BF16)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("maintenance_unit", ["token", "step"])
@pytest.mark.parametrize("use_fixed_codebooks", [True, False])
def test_reference_vs_fast_fp32_multiseed_step_by_step(
    seed: int,
    maintenance_unit: str,
    use_fixed_codebooks: bool,
):
    """Multi-seed step-by-step FP32 equivalence across states, KV, attention, logits, and NLL."""
    num_layers, num_kv_heads, num_q_heads, head_dim = 2, 2, 4, 8
    banks = num_layers * num_kv_heads
    prototypes, pseudo_tokens, subspaces, codewords = 4, 4, 2, 4

    shared_kwargs = dict(
        near_tokens=3,
        prototypes=prototypes,
        pseudo_tokens=pseudo_tokens,
        subspaces=subspaces,
        codewords=codewords,
        beam_size=8,
        key_rate=0.05,
        value_rate=0.05,
        spatial_rate=0.05,
        spatial_weight=0.1,
        idle_weight=0.01,
        idle_threshold=4,
        decay_rate=0.2,
        merge_key_threshold=0.20,
        merge_value_threshold=0.25,
        warmup_residuals=8,
        reservoir_size=16,
        smoothing=1e-6,
        covariance_jitter=1e-4,
        kmeans_epochs=3,
        kmeans_batch_size=4,
        seed=seed,
        maintenance_unit=maintenance_unit,
        reseed_on_merge=True,
        anchor_mode="max_order",
        center_dtype="float32",
    )

    ref_cfg = ProtoKVReferenceConfig(**shared_kwargs, mass_bias_mode="log_m")
    fast_cfg = ProtoKVConfig(**shared_kwargs, mass_bias_mode="log_mass")

    fixed_cb = None
    if use_fixed_codebooks:
        cb_gen = torch.Generator(device="cpu").manual_seed(1000 + seed)
        cb_k = torch.randn((banks, subspaces, codewords, head_dim // subspaces), generator=cb_gen, dtype=torch.float32) * 0.5
        cb_v = torch.randn((banks, subspaces, codewords, head_dim // subspaces), generator=cb_gen, dtype=torch.float32) * 0.5
        fixed_cb = (cb_k, cb_v)

    ref = ProtoKVReference(ref_cfg, num_layers, num_kv_heads, head_dim, dtype=torch.float32, fixed_codebooks=fixed_cb)
    fast = ProtoKVMemory(fast_cfg, num_layers, num_kv_heads, head_dim, dtype=torch.float32)
    if fixed_cb is not None:
        fast.key_codebooks.copy_(fixed_cb[0])
        fast.value_codebooks.copy_(fixed_cb[1])
        fast.codebooks_ready.fill_(True)

    frames = _generate_synthetic_stream(
        seed, num_steps=12, tokens_per_step=5,
        num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim,
    )

    for step, (k, v, pos, vis, sp) in enumerate(frames):
        ref.begin_frame(step)
        fast.begin_frame(step)
        ref.append(k, v, pos, vis, spatial=sp)
        fast.append(k, v, pos, vis, spatial=sp)
        ref.compress()
        fast.compress()

        report = compare_step_states(ref, fast, step=step, float_atol=1e-5, require_exact_int=True)
        assert not report["diverged"], f"First divergence at step {step} (seed={seed}, unit={maintenance_unit}): {report}"

    # Reconstructed KV, positions, bias
    rk, rv, rpos, rbias = ref.materialize_with_bias()
    fk, fv, fpos, fbias = fast.materialize_with_bias()
    torch.testing.assert_close(rk, fk, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rv, fv, atol=1e-5, rtol=1e-5)
    assert torch.equal(rpos, fpos)
    torch.testing.assert_close(rbias, fbias, atol=1e-5, rtol=1e-5, equal_nan=False)

    # End-to-end causal attention + synthetic LM logits & NLL
    q_gen = torch.Generator(device="cpu").manual_seed(2000 + seed)
    queries = torch.randn((num_layers, num_q_heads, 3, head_dim), generator=q_gen)
    q_pos = torch.tensor([500, 501, 502])
    lm_head = torch.randn((16, num_q_heads * head_dim), generator=q_gen) * 0.2
    targets = torch.tensor([1, 7, 13], dtype=torch.long)

    n = ref.num_near
    ref_out = standalone_causal_attention(
        queries, rk[:, :, :n], rv[:, :, :n], rpos[:, :, :n],
        rk[:, :, n:], rv[:, :, n:], rpos[:, :, n:], rbias[:, :, n:], q_pos,
    )
    fast_out = standalone_causal_attention(
        queries, fk[:, :, :n], fv[:, :, :n], fpos[:, :, :n],
        fk[:, :, n:], fv[:, :, n:], fpos[:, :, n:], fbias[:, :, n:], q_pos,
    )
    torch.testing.assert_close(ref_out, fast_out, atol=1e-5, rtol=1e-5)

    ref_logits, ref_nll = synthetic_lm_logits_and_nll(ref_out, lm_head, targets)
    fast_logits, fast_nll = synthetic_lm_logits_and_nll(fast_out, lm_head, targets)
    torch.testing.assert_close(ref_logits, fast_logits, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(ref_nll, fast_nll, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_reference_vs_fast_bf16_tolerances(seed: int):
    """Verify BF16 fast path matches BF16 reference tightly and stays within justified
    7-bit mantissa (eps ≈ 7.8e-3) tolerances against the pure FP32 reference."""
    num_layers, num_kv_heads, num_q_heads, head_dim = 2, 2, 4, 8
    banks = num_layers * num_kv_heads
    prototypes, pseudo_tokens, subspaces, codewords = 4, 4, 2, 4

    base = dict(
        near_tokens=3, prototypes=prototypes, pseudo_tokens=pseudo_tokens,
        subspaces=subspaces, codewords=codewords, beam_size=8,
        warmup_residuals=8, reservoir_size=16,
        merge_key_threshold=0.0, merge_value_threshold=0.0,
        idle_threshold=100, maintenance_unit="step", seed=seed,
    )
    cb_gen = torch.Generator(device="cpu").manual_seed(3000 + seed)
    cb_k = torch.randn((banks, subspaces, codewords, head_dim // subspaces), generator=cb_gen, dtype=torch.float32) * 0.4
    cb_v = torch.randn((banks, subspaces, codewords, head_dim // subspaces), generator=cb_gen, dtype=torch.float32) * 0.4

    ref_fp32 = ProtoKVReference(
        ProtoKVReferenceConfig(**base, center_dtype="float32", mass_bias_mode="log_m"),
        num_layers, num_kv_heads, head_dim, dtype=torch.float32, fixed_codebooks=(cb_k, cb_v),
    )
    ref_bf16 = ProtoKVReference(
        ProtoKVReferenceConfig(**base, center_dtype="bfloat16", mass_bias_mode="log_m"),
        num_layers, num_kv_heads, head_dim, dtype=torch.bfloat16, fixed_codebooks=(cb_k, cb_v),
    )
    fast_bf16 = ProtoKVMemory(
        ProtoKVConfig(**base, center_dtype="bfloat16", mass_bias_mode="log_mass"),
        num_layers, num_kv_heads, head_dim, dtype=torch.bfloat16,
    )
    fast_bf16.key_codebooks.copy_(cb_k)
    fast_bf16.value_codebooks.copy_(cb_v)
    fast_bf16.codebooks_ready.fill_(True)

    frames = _generate_synthetic_stream(
        seed + 100, num_steps=8, tokens_per_step=5,
        num_layers=num_layers, num_kv_heads=num_kv_heads, head_dim=head_dim,
    )
    for step, (k, v, pos, vis, sp) in enumerate(frames):
        ref_fp32.begin_frame(step)
        ref_bf16.begin_frame(step)
        fast_bf16.begin_frame(step)

        ref_fp32.append(k, v, pos, vis, spatial=sp)
        ref_bf16.append(k.to(torch.bfloat16), v.to(torch.bfloat16), pos, vis, spatial=sp)
        fast_bf16.append(k.to(torch.bfloat16), v.to(torch.bfloat16), pos, vis, spatial=sp)

        ref_fp32.compress()
        ref_bf16.compress()
        fast_bf16.compress()

        # BF16 reference vs BF16 fast (exercises _jit_step_assign_and_update_lowp): tight match!
        rep_bf16 = compare_step_states(ref_bf16, fast_bf16, step=step, float_atol=1e-2, require_exact_int=True)
        assert not rep_bf16["diverged"], f"BF16 ref vs BF16 fast diverged at step {step}: {rep_bf16}"

    # 1. BF16 reference vs BF16 fast: tight match on KV, attention, logits, and NLL
    rk16, rv16, rpos16, rbias16 = ref_bf16.materialize_with_bias()
    fk16, fv16, fpos16, fbias16 = fast_bf16.materialize_with_bias()
    assert fk16.dtype == torch.bfloat16 and fv16.dtype == torch.bfloat16
    assert torch.equal(rpos16, fpos16)
    torch.testing.assert_close(rk16.float(), fk16.float(), atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(rv16.float(), fv16.float(), atol=1e-2, rtol=1e-2)

    q_gen = torch.Generator(device="cpu").manual_seed(4000 + seed)
    queries = torch.randn((num_layers, num_q_heads, 3, head_dim), generator=q_gen)
    q_pos = torch.tensor([500, 501, 502])
    lm_head = torch.randn((16, num_q_heads * head_dim), generator=q_gen) * 0.2
    targets = torch.tensor([2, 5, 11], dtype=torch.long)

    n = ref_fp32.num_near
    out_ref16 = standalone_causal_attention(
        queries, rk16[:, :, :n], rv16[:, :, :n], rpos16[:, :, :n],
        rk16[:, :, n:], rv16[:, :, n:], rpos16[:, :, n:], rbias16[:, :, n:], q_pos,
    )
    out_fast16 = standalone_causal_attention(
        queries, fk16[:, :, :n], fv16[:, :, :n], fpos16[:, :, :n],
        fk16[:, :, n:], fv16[:, :, n:], fpos16[:, :, n:], fbias16[:, :, n:], q_pos,
    )
    logits_ref16, nll_ref16 = synthetic_lm_logits_and_nll(out_ref16, lm_head, targets)
    logits_fast16, nll_fast16 = synthetic_lm_logits_and_nll(out_fast16, lm_head, targets)
    assert float((out_ref16 - out_fast16).abs().max().item()) < 1e-2
    assert float((logits_ref16 - logits_fast16).abs().max().item()) < 1e-2
    assert float((nll_ref16 - nll_fast16).abs().item()) < 1e-2

    # 2. BF16 fast vs pure FP32 reference: justified 7-bit mantissa (eps ≈ 7.8e-3) drift bounds.
    # Centers always remain within 2e-2; if a BF16 rounding step flips a discrete PQ codeword
    # Voronoi boundary (observed on seed=0 at step 6), logits and NLL remain within 5e-2 while
    # non-flipped runs also keep attention outputs strictly within 5e-2.
    rk32, rv32, rpos32, rbias32 = ref_fp32.materialize_with_bias()
    out32 = standalone_causal_attention(
        queries, rk32[:, :, :n], rv32[:, :, :n], rpos32[:, :, :n],
        rk32[:, :, n:], rv32[:, :, n:], rpos32[:, :, n:], rbias32[:, :, n:], q_pos,
    )
    logits32, nll32 = synthetic_lm_logits_and_nll(out32, lm_head, targets)

    center_k_err = float((ref_fp32.centers_k.float() - fast_bf16.key_centers.float()).abs().max().item())
    center_v_err = float((ref_fp32.centers_v.float() - fast_bf16.value_centers.float()).abs().max().item())
    assert center_k_err < 2e-2 and center_v_err < 2e-2
    assert float((logits32 - logits_fast16).abs().max().item()) < 5e-2
    assert float((nll32 - nll_fast16).abs().item()) < 5e-2
    no_discrete_flip = (
        torch.equal(ref_fp32.hist_k, fast_bf16.key_histograms)
        and torch.equal(ref_fp32.hist_v, fast_bf16.value_histograms)
    )
    if no_discrete_flip:
        assert float((out32 - out_fast16).abs().max().item()) < 5e-2
    else:
        assert float((out32 - out_fast16).abs().max().item()) < 1e-1
