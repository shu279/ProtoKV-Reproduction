"""CPU unit tests for Paper Table 6, Table 7 & Table 9 Sensitivity."""
from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_sensitivity as runner

from attention_prototype.protokv import ProtoKVConfig
from attention_prototype.protokv_diagnostics import InstrumentedProtoKVMemory
from attention_prototype.runtime import state_digest


def _append_step(
    mem: InstrumentedProtoKVMemory,
    step: int,
    keys: list[list[float]],
    *,
    pos_t: int,
    spatial: list[list[float]] | None = None,
) -> None:
    mem.begin_frame(step)
    n = len(keys)
    d = len(keys[0])
    k = torch.tensor(keys, dtype=mem.dtype).reshape(1, 1, n, d).expand(
        mem.num_layers, mem.num_kv_heads, n, d,
    ).clone()
    v = k.clone()
    positions = torch.tensor([[pos_t, i % 4, i // 4] for i in range(n)], dtype=torch.long)
    visual = torch.ones(n, dtype=torch.bool)
    if spatial is None:
        sp = torch.tensor(
            [[float(i % 4) / 3.0, float(min(3, i // 4)) / 3.0] for i in range(n)],
            dtype=torch.float32,
        )
    else:
        sp = torch.tensor(spatial, dtype=torch.float32)
    mem.append(k, v, positions, visual, spatial=sp)
    mem.compress()


def test_all_31_jobs_and_single_factor_configs():
    jobs = runner.build_default_job_list()
    assert len(jobs) == 31
    assert sum(1 for b, _ in jobs if b == "rvs_ego") == 19
    assert sum(1 for b, _ in jobs if b == "rvs_movie") == 12
    assert runner.main(["plan"]) == 0
    for bench, arm_id in jobs:
        m_cfg, _, _ = runner.build_arm_config(bench, arm_id)
        assert m_cfg.near_tokens == 24000

    _, base_mem, _ = runner.build_arm_config("rvs_ego", "default")
    base_d = asdict(base_mem)
    assert base_mem.context_tokens == 24000
    assert base_mem.near_tokens == 6000
    assert base_mem.prototypes == 2250
    assert base_mem.pseudo_tokens == 8

    # Verify Table 7 single-factor 0.5x & 2x perturbations
    expected_t7 = {
        "alpha_beta_0p5x": {"key_rate": 0.025, "value_rate": 0.025},
        "alpha_beta_2x": {"key_rate": 0.10, "value_rate": 0.10},
        "lambda_sp_0p5x": {"spatial_weight": 0.05},
        "lambda_sp_2x": {"spatial_weight": 0.20},
        "lambda_idle_0p5x": {"idle_weight": 0.005},
        "lambda_idle_2x": {"idle_weight": 0.02},
        "gamma_0p5x": {"decay_rate": 0.025},
        "gamma_2x": {"decay_rate": 0.10},
        "t_idle_0p5x": {"idle_threshold": 60},
        "t_idle_2x": {"idle_threshold": 240},
    }
    for arm_id, exp_diff in expected_t7.items():
        for bench in ("rvs_ego", "rvs_movie"):
            _, mem_cfg, aspec = runner.build_arm_config(bench, arm_id)
            assert mem_cfg.context_tokens == 24000
            d = asdict(mem_cfg)
            diff_keys = {k for k in base_d if d[k] != base_d[k]}
            assert diff_keys == set(exp_diff.keys())
            for k, v in exp_diff.items():
                assert d[k] == pytest.approx(v)
            assert aspec.anchor_policy == "most_recent"

    # Verify Table 6 splits & S perturbations (all exactly 24,000 tokens)
    expected_t6 = {
        "split_1_5": (4000, 2500, 8),
        "split_1_2": (8000, 2000, 8),
        "split_3_1": (18000, 750, 8),
        "s_4": (6000, 4500, 4),
        "s_16": (6000, 1125, 16),
    }
    for arm_id, (w, k, s) in expected_t6.items():
        _, mem_cfg, _ = runner.build_arm_config("rvs_ego", arm_id)
        assert (mem_cfg.near_tokens, mem_cfg.prototypes, mem_cfg.pseudo_tokens) == (w, k, s)
        assert mem_cfg.context_tokens == 24000
        with pytest.raises(ValueError):
            runner.build_arm_config("rvs_movie", arm_id)

    # Verify Table 9 anchor arms
    for arm_id, pol in (("anchor_first", "first"), ("anchor_average", "average")):
        _, mem_cfg, aspec = runner.build_arm_config("rvs_ego", arm_id)
        assert asdict(mem_cfg) == base_d
        assert aspec.anchor_policy == pol


def test_anchor_mode_most_recent_bit_identical_to_unmodified_protokv():
    cfg = ProtoKVConfig(
        near_tokens=2,
        prototypes=3,
        pseudo_tokens=2,
        subspaces=2,
        codewords=2,
        beam_size=4,
        warmup_residuals=4,
        reservoir_size=8,
        idle_threshold=5,
        decay_rate=0.5,
        merge_key_threshold=0.0,
        merge_value_threshold=0.0,
        maintenance_unit="step",
        reseed_on_merge=False,
        mass_bias_mode="log_mass",
        anchor_mode="latest_absorbed",
        ingest_mode="protokv",
    )
    ref = InstrumentedProtoKVMemory(cfg, num_layers=1, num_kv_heads=1, head_dim=4, dtype=torch.float32)
    mr = runner.AnchorModeProtoKVMemory(
        cfg, num_layers=1, num_kv_heads=1, head_dim=4, dtype=torch.float32, anchor_policy="most_recent",
    )
    assert mr.storage_bytes() == ref.storage_bytes()

    stream = [
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        [[0.0, 0.0, 1.0, 0.0], [0.95, 0.1, 0.0, 0.0]],
        [[0.9, 0.2, 0.0, 0.0], [0.1, 0.95, 0.0, 0.0]],
        [[0.85, -0.2, 0.1, 0.0], [0.0, 0.1, 0.95, 0.0]],
        [[0.92, 0.1, 0.0, 0.0], [0.15, 0.92, 0.0, 0.0]],
    ]
    for step, vecs in enumerate(stream, start=1):
        _append_step(ref, step, vecs, pos_t=step * 10)
        _append_step(mr, step, vecs, pos_t=step * 10)

    assert state_digest(mr) == state_digest(ref)
    assert mr.storage_bytes() == ref.storage_bytes()
    torch.testing.assert_close(mr.source_positions, ref.source_positions)
    k1, v1, p1, b1 = ref.materialize_with_bias()
    k2, v2, p2, b2 = mr.materialize_with_bias()
    torch.testing.assert_close(k2, k1)
    torch.testing.assert_close(v2, v1)
    torch.testing.assert_close(p2, p1)
    torch.testing.assert_close(b2, b1)


def test_anchor_mode_first_and_average_exact_across_warmup_steady_merge_and_reseed():
    cfg = ProtoKVConfig(
        near_tokens=2,
        prototypes=2,
        pseudo_tokens=2,
        subspaces=2,
        codewords=2,
        beam_size=4,
        warmup_residuals=3,
        reservoir_size=6,
        idle_threshold=3,
        decay_rate=0.5,
        merge_key_threshold=0.30,
        merge_value_threshold=0.30,
        maintenance_unit="step",
        reseed_on_merge=False,
        mass_bias_mode="log_mass",
        anchor_mode="latest_absorbed",
        ingest_mode="protokv",
        key_rate=0.5,
        value_rate=0.5,
    )
    mem_first = runner.AnchorModeProtoKVMemory(
        cfg, num_layers=1, num_kv_heads=1, head_dim=4, dtype=torch.float32, anchor_policy="first",
    )
    mem_avg = runner.AnchorModeProtoKVMemory(
        cfg, num_layers=1, num_kv_heads=1, head_dim=4, dtype=torch.float32, anchor_policy="average",
    )
    mem_mr = runner.AnchorModeProtoKVMemory(
        cfg, num_layers=1, num_kv_heads=1, head_dim=4, dtype=torch.float32, anchor_policy="most_recent",
    )

    assert mem_first.storage_bytes() == mem_mr.storage_bytes()
    assert mem_avg.storage_bytes() == mem_mr.storage_bytes()

    # Step 1-2: fill near window and initialize 2 slots at pos_t=10 and pos_t=20
    # Step 3-8: trigger warmup completion, steady-state multi-token absorption, idle decay, merge, and reseed
    stream = [
        (10, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]),
        (20, [[0.98, 0.05, 0.0, 0.0], [0.05, 0.98, 0.0, 0.0]]),
        (30, [[0.96, 0.08, 0.0, 0.0], [0.97, 0.02, 0.0, 0.0]]),
        (40, [[0.95, 0.10, 0.0, 0.0], [0.94, 0.12, 0.0, 0.0]]),
        (50, [[0.93, 0.14, 0.0, 0.0], [0.92, 0.15, 0.0, 0.0]]),
        (60, [[0.91, 0.16, 0.0, 0.0], [0.90, 0.17, 0.0, 0.0]]),
        (70, [[0.89, 0.18, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]),
        (80, [[0.0, 0.0, 0.98, 0.05], [0.0, 0.0, 0.95, 0.10]]),
    ]
    for step, (pt, vecs) in enumerate(stream, start=1):
        _append_step(mem_first, step, vecs, pos_t=pt)
        _append_step(mem_avg, step, vecs, pos_t=pt)
        _append_step(mem_mr, step, vecs, pos_t=pt)

    assert bool(mem_avg.codebooks_ready.all()), "PQ warmup must complete to test steady-state _record_residual_batch"
    # Verify ordering for surviving high-mass slot 0: first_t < avg_t < most_recent_t
    active = mem_mr.mass[0] > 0
    assert bool(active.any())
    # Exact check on internal running sum/count consistency for average anchor:
    for s in range(cfg.prototypes):
        if int(mem_avg.mass[0, s].item()) > 0:
            expected_avg = torch.round(
                mem_avg._anchor_aux["pos_sum"][0, s] / float(mem_avg._anchor_aux["pos_count"][0, s].item())
            ).to(mem_avg.source_positions.dtype)
            torch.testing.assert_close(mem_avg.source_positions[0, s], expected_avg)
            assert int(mem_avg._anchor_aux["pos_count"][0, s].item()) >= 1
    # Check at least one active slot absorbed multiple tokens and has first < avg < most_recent
    multi_hit = [s for s in range(cfg.prototypes) if int(mem_avg._anchor_aux["pos_count"][0, s].item()) > 1]
    assert multi_hit, "Expected multi-token absorption in synthetic stream"
    s0 = multi_hit[0]
    assert int(mem_first.source_positions[0, s0, 0]) < int(mem_avg.source_positions[0, s0, 0]) < int(mem_mr.source_positions[0, s0, 0])
    assert int(mem_first.source_positions[0, s0, 0]) == 10
    assert int(mem_mr.source_positions[0, s0, 0]) >= 50


def test_anchor_mode_merge_combines_running_mean_and_preserves_earliest_birth():
    cfg = ProtoKVConfig(
        near_tokens=1,
        prototypes=2,
        pseudo_tokens=2,
        subspaces=2,
        codewords=2,
        beam_size=4,
        warmup_residuals=10,
        reservoir_size=12,
        idle_threshold=100,
        decay_rate=0.0,
        merge_key_threshold=0.0,
        merge_value_threshold=0.0,
        maintenance_unit="step",
        reseed_on_merge=False,
        mass_bias_mode="log_mass",
        anchor_mode="latest_absorbed",
        ingest_mode="protokv",
    )
    mem_avg = runner.AnchorModeProtoKVMemory(
        cfg, num_layers=1, num_kv_heads=1, head_dim=4, dtype=torch.float32, anchor_policy="average",
    )
    mem_first = runner.AnchorModeProtoKVMemory(
        cfg, num_layers=1, num_kv_heads=1, head_dim=4, dtype=torch.float32, anchor_policy="first",
    )
    for mem in (mem_avg, mem_first):
        banks = torch.tensor([0], dtype=torch.long)
        # Slot 0 initialized at t=100, Slot 1 initialized at t=200
        mem._initialize(
            banks, torch.tensor([0]), torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            torch.tensor([0.2, 0.2]), torch.tensor([100, 1, 1], dtype=torch.long), torch.tensor([10]),
        )
        mem._initialize(
            banks, torch.tensor([1]), torch.tensor([[1.0, 0.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            torch.tensor([0.8, 0.8]), torch.tensor([200, 3, 3], dtype=torch.long), torch.tensor([20]),
        )
        # Absorb 1 more token at t=400 into slot 1 -> slot 1 average is (200+400)/2 = 300, count=2
        mem.source_positions[0, 1] = torch.tensor([400, 3, 3], dtype=mem.source_positions.dtype)
        mem.source_order[0, 1] = 30
        mem.mass[0, 1] += 1
        mem._record_residual(banks, torch.tensor([1]), torch.zeros((1, 4)), torch.zeros((1, 4)))
        # Merge slot 1 into slot 0 -> average: (100 + 200 + 400)/3 = 233; first: 100
        mem._merge(banks, torch.tensor([0]), torch.tensor([1]))

    assert int(mem_avg.mass[0, 0].item()) == 3
    assert int(mem_avg.source_positions[0, 0, 0].item()) == 233
    assert int(mem_first.source_positions[0, 0, 0].item()) == 100


def test_read_only_bias_override_preserves_state_digest_and_storage_bytes():
    from transformers.cache_utils import DynamicCache

    from attention_prototype.protokv_diagnostics import build_cache_with_bias_override

    class _FakeCursor:
        prefix_positions = torch.zeros((2, 3), dtype=torch.long)

    class _FakeBackend:
        _BIAS_ATTRIBUTE = "_protokv_log_mass"

        def build_cache(self, memory, cursor):
            keys, values, _pos, mem_bias = memory.materialize_with_bias()
            pref_len = int(cursor.prefix_positions.shape[0])
            cache = DynamicCache()
            kp = torch.zeros((1, 1, pref_len, memory.head_dim), dtype=keys.dtype)
            cache.update(torch.cat((kp, keys), dim=2), torch.cat((kp, values), dim=2), 0)
            pb = torch.zeros((1, 1, pref_len), dtype=torch.float32)
            setattr(cache, self._BIAS_ATTRIBUTE, torch.cat((pb, mem_bias.float()), dim=2))
            return cache

    cfg = ProtoKVConfig(
        near_tokens=2, prototypes=2, pseudo_tokens=2, subspaces=2, codewords=2,
        beam_size=4, warmup_residuals=4, reservoir_size=8, maintenance_unit="step",
        reseed_on_merge=False, mass_bias_mode="log_mass", anchor_mode="latest_absorbed", ingest_mode="protokv",
    )
    mem = runner.AnchorModeProtoKVMemory(cfg, num_layers=1, num_kv_heads=1, head_dim=4, dtype=torch.float32, anchor_policy="average")
    _append_step(mem, 1, [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], pos_t=10)
    _append_step(mem, 2, [[0.9, 0.1, 0.0, 0.0], [0.1, 0.9, 0.0, 0.0]], pos_t=20)
    dig_before = state_digest(mem)
    bytes_before = mem.storage_bytes()
    backend, cursor = _FakeBackend(), _FakeCursor()
    biases = {}
    for bmode in ("log_mass", "split_log_mass", "zero"):
        cache = build_cache_with_bias_override(backend, mem, cursor, bmode)
        biases[bmode] = getattr(cache, backend._BIAS_ATTRIBUTE)
        assert biases[bmode].shape == (1, 1, 2 + mem.num_near + cfg.prototypes * cfg.pseudo_tokens)
    assert float(biases["zero"][0, 0, -1].item()) == pytest.approx(0.0)
    assert state_digest(mem) == dig_before
    assert mem.storage_bytes() == bytes_before


def test_official_prompt_and_manifest_delay_endpoints(tmp_path: Path):
    man_path = tmp_path / "rvs_ego.json"
    raw_man = {
        "dataset": "rvs_ego",
        "delays_seconds": [0.0, 300.0, 600.0, 1200.0, 1800.0],
        "episodes": [
            {
                "dataset": "rvs_ego",
                "video_id": "v1",
                "questions": [
                    {
                        "sample_id": "rvsego-1",
                        "task": "Order Judging(Y/N)",
                        "question_type_group": "temporal_order",
                        "t0_seconds": 100.0,
                        "delays_seconds": [0.0, 300.0, 600.0, 1200.0, 1800.0],
                        "question": "Did A happen before B?",
                        "prompt": "legacy",
                        "answer": "Yes",
                        "choices": ["Yes", "No"],
                        "scoring": "binary_yes_no",
                        "max_new_tokens": 8,
                    }
                ],
            }
        ],
    }
    man_path.write_text(json.dumps(raw_man), encoding="utf-8")
    loaded = runner.load_or_build_manifest(
        "rvs_ego", manifest_path=man_path, eval_delays="endpoints", prompt_style="official",
    )
    assert loaded["delays_seconds"] == [0.0, 1800.0]
    q = loaded["episodes"][0]["questions"][0]
    assert q["delays_seconds"] == [0.0, 1800.0]
    assert q["prompt"] == "Answer the following open-ended question based on the video. Did A happen before B?"
    assert q["max_new_tokens"] == 128


def test_aggregate_study_claim_checks_and_styled_pngs(tmp_path: Path):
    run_dir = tmp_path / "run_shard0"
    out_dir = tmp_path / "analysis"

    # Build synthetic checkpoints for 4 videos x 2 delays on rvs_ego for SWA, default, 1 table7 arm, s_4, s_16, anchor_first, anchor_average
    def _write_ckpt(bench: str, arm_id: str, vid: str, acc_map: dict[tuple[str, float], bool]):
        p = run_dir / "checkpoints" / bench / arm_id / f"{vid}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        recs = []
        for (sid, d), ok in sorted(acc_map.items()):
            recs.append({
                "dataset": bench,
                "video_id": vid,
                "sample_id": sid,
                "task": "Order Judging(Y/N)",
                "question_type_group": "temporal_order",
                "scoring": "binary_yes_no",
                "arm_id": arm_id,
                "delay_seconds": d,
                "official_correct": ok,
                "strict_correct": ok,
                "prediction": "Yes" if ok else "No",
                "parsed_answer": "Yes" if ok else "No",
                "answer": "Yes",
                "nll": 0.2 if ok else 1.5,
                "near_pre_t0_token_frac": 0.0 if d > 0 else 1.0,
            })
        p.write_text(json.dumps({
            "benchmark": bench,
            "video_id": vid,
            "arm_id": arm_id,
            "total_encode_seconds": 10.0,
            "total_memory_update_seconds": 2.0,
            "total_ingestion_seconds": 12.0,
            "streamed_units": 100,
            "max_persistent_memory_bytes": 1000,
            "max_cuda_peak_allocated_bytes": 2000,
            "records": recs,
        }), encoding="utf-8")

    # 4 videos, 2 questions each = 8 questions per delay
    vids = ["v1", "v2", "v3", "v4"]
    arm_scores = {
        "swa_24k": (6, 4),        # t0=75%, 30m=50%
        "default": (7, 5),        # t0=87.5%, 30m=62.5%
        "alpha_beta_0p5x": (5, 4),# delta_vs_default_t0 = -25pp (> 0.9pt!)
        "s_4": (5, 3),
        "s_16": (6, 4),
        "anchor_first": (4, 3),
        "anchor_average": (6, 4),
    }
    for arm_id, (n_t0, n_30m) in arm_scores.items():
        for vi, vid in enumerate(vids):
            amap = {}
            for qi in range(2):
                idx = vi * 2 + qi
                sid = f"q-{idx}"
                amap[(sid, 0.0)] = idx < n_t0
                amap[(sid, 1800.0)] = idx < n_30m
            _write_ckpt("rvs_ego", arm_id, vid, amap)

    summary = runner.aggregate_study([run_dir], out_dir, n_boot=200)
    cc = summary["claim_checks"]
    assert cc["table7_all_within_0p9_pt_t0"] is False
    assert cc["table7_max_abs_delta_t0_pp"] == pytest.approx(25.0)
    assert cc["table6_s8_beats_s4_and_s16_t0"] is True
    assert cc["table6_s8_beats_s4_and_s16_max_delay"] is True
    assert cc["table9_ordering_most_recent_gt_avg_gt_first_t0"] is True
    assert cc["table9_ordering_most_recent_gt_avg_gt_first_max_delay"] is True

    artifacts = runner.render_study_visuals(summary, out_dir)
    for k in ("sensitivity_table7_png", "sensitivity_table6_png", "sensitivity_table9_png", "sensitivity_charts_png"):
        assert k in artifacts
        assert artifacts[k].exists() and artifacts[k].stat().st_size > 1000

    # Verify missing sample_id raises AssertionError
    bad_ckpt = run_dir / "checkpoints" / "rvs_ego" / "s_4" / "v4.json"
    bad_ckpt.unlink()
    with pytest.raises(AssertionError, match="sample/delay coverage mismatch"):
        runner.aggregate_study([run_dir], out_dir, n_boot=50)
