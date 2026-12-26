"""Comprehensive CPU unit tests for the algorithm variants and distance audit.

Verifies without GPU:
1. Bit-identical fallback parity to unmodified ``ProtoKVMemory`` and ``MemoryState``
   (zero extra persistent bytes, identical ``state_digest()`` and ``stats()``).
2. Axis 1: Ingest-time KV & ``log_mass`` placement (``ingest_near``,
   ``ingest_protokv_zero__query_log_mass`` [Alg. 4 literal], and baseline ``ingest_protokv_log``).
3. Axis 2: ``reseed_on_merge=True`` (literal Alg. 2 lines 14--18) vs ``False``.
4. Axis 3: Time clock ``t`` stride (``time_step_stride=2`` per 2-frame patch vs ``1``).
5. Axis 4: SWA Attention Sink (``0``, ``4``, ``16`` initial visual sink tokens) under
   strictly matched visual token budget and identical persistent bytes.
6. Axis 5: Raw KV / center L2-norm audit + exact pairwise merge-eligibility counts
   under raw L2 vs unit-normalized L2, plus live firing of ``merge_unit_norm_l2``
   (with both ``reseed_on_merge=False`` and ``True``) on high-norm Qwen-like KVs.
7. Runner integration (official OVO prompt alignment, end-to-end ``run_video_variant``,
   statistical summaries, L2 audit aggregation, and styled summary PNG rendering).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_variants as runner
from test_qwen_backend import backend  # noqa: F401
from test_video_backend import TinyVideoProcessor, frames, video_backend  # noqa: F401

from attention_prototype.delayed_query_eval import map_checkpoints_to_units
from attention_prototype.experiment import ExperimentConfig
from attention_prototype.memory import MemoryConfig, MemoryState
from attention_prototype.paper_alg_variants import (
    AttentionSinkSWAMemory,
    PaperAlgProtoKVMemory,
    PaperAlgVariantPolicy,
    PaperAlgVideoBackend,
    get_variant_specs,
    make_variant_memory,
)
from attention_prototype.protokv import ProtoKVConfig, ProtoKVMemory
from attention_prototype.protokv_diagnostics import InstrumentedProtoKVMemory
from attention_prototype.runtime import state_digest


def _small_protokv_cfg(**overrides) -> ProtoKVConfig:
    base = dict(
        near_tokens=4,
        prototypes=4,
        pseudo_tokens=2,
        subspaces=2,
        codewords=2,
        beam_size=4,
        warmup_residuals=4,
        reservoir_size=8,
        maintenance_unit="step",
        reseed_on_merge=False,
        mass_bias_mode="log_mass",
        anchor_mode="latest_absorbed",
        ingest_mode="protokv",
        seed=0,
    )
    base.update(overrides)
    return ProtoKVConfig(**base)


def _feed_synthetic_stream(
    memory,
    *,
    steps: int = 8,
    tokens_per_step: int = 4,
    num_layers: int = 2,
    num_kv_heads: int = 2,
    head_dim: int = 8,
    scale_k: float = 1.0,
    scale_v: float = 1.0,
    seed: int = 42,
    time_stride: int = 1,
) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    pos_cursor = 0
    for s in range(steps):
        if hasattr(memory, "begin_frame"):
            memory.begin_frame((s + 1) * time_stride)
        keys = torch.randn((num_layers, num_kv_heads, tokens_per_step, head_dim), generator=gen) * scale_k
        vals = torch.randn((num_layers, num_kv_heads, tokens_per_step, head_dim), generator=gen) * scale_v
        positions = torch.stack(
            (
                torch.full((tokens_per_step,), pos_cursor, dtype=torch.long),
                torch.arange(tokens_per_step, dtype=torch.long) // 2,
                torch.arange(tokens_per_step, dtype=torch.long) % 2,
            ),
            dim=-1,
        )
        visual = torch.ones(tokens_per_step, dtype=torch.bool)
        memory.append(keys, vals, positions, visual)
        memory.compress()
        pos_cursor += 1


# ---------------------------------------------------------------------------
# 1. Policy validation & Bit-identical fallback parity

def test_variant_registry_and_policy_validation():
    specs = get_variant_specs()
    expected = {
        "swa_sink0",
        "swa_sink4",
        "swa_sink16",
        "ingest_protokv_log__query_log_mass",
        "ingest_protokv_zero__query_log_mass",
        "ingest_near__query_log_mass",
        "reseed_on_merge_true",
        "time_clock_frame_step",
        "merge_unit_norm_l2",
        "merge_unit_norm_l2__reseed_true",
    }
    assert expected.issubset(set(specs.keys()))
    assert specs["ingest_protokv_log__query_log_mass"].policy.is_baseline_noop

    with pytest.raises(ValueError):
        PaperAlgVariantPolicy(memory_kind="swa", swa_sink_tokens=4, ingest_mode="protokv", ingest_bias_mode="log_mass")
    with pytest.raises(ValueError):
        PaperAlgVariantPolicy(memory_kind="protokv", swa_sink_tokens=4)
    with pytest.raises(ValueError):
        PaperAlgVariantPolicy(memory_kind="protokv", ingest_mode="near", ingest_bias_mode="zero")
    with pytest.raises(ValueError):
        PaperAlgVariantPolicy(memory_kind="protokv", time_step_stride=0)
    with pytest.raises(ValueError):
        PaperAlgVariantPolicy(memory_kind="protokv", merge_distance_metric="cosine")


def test_baseline_protokv_bit_identical_to_unmodified_protokv():
    cfg = _small_protokv_cfg()
    ref_raw = ProtoKVMemory(cfg, 2, 2, 8)
    ref_inst = InstrumentedProtoKVMemory(cfg, 2, 2, 8)
    wrapped = PaperAlgProtoKVMemory(
        cfg, 2, 2, 8, policy=PaperAlgVariantPolicy(), collect_l2_audit=True,
    )

    for mem in (ref_raw, ref_inst, wrapped):
        _feed_synthetic_stream(mem, steps=8, tokens_per_step=4, seed=123)

    assert wrapped.storage_bytes() == ref_raw.storage_bytes() == ref_inst.storage_bytes()
    assert state_digest(wrapped) == state_digest(ref_raw) == state_digest(ref_inst)
    assert wrapped.stats() == ref_raw.stats() == ref_inst.stats()

    k0, v0, p0, b0 = ref_raw.materialize_with_bias()
    k1, v1, p1, b1 = wrapped.materialize_with_bias()
    assert torch.equal(k0, k1)
    assert torch.equal(v0, v1)
    assert torch.equal(p0, p1)
    assert torch.equal(b0, b1)
    assert wrapped.raw_kv_norm_summary()["count"] == 8 * 4 * 2 * 2


def test_swa_sink0_bit_identical_to_unmodified_memory_state():
    cfg = MemoryConfig(near_tokens=10, prototypes=0)
    ref = MemoryState(cfg, 2, 2, 8, feature_dim=0)
    swa0 = AttentionSinkSWAMemory(cfg, 2, 2, 8, feature_dim=0, sink_tokens=0)

    _feed_synthetic_stream(ref, steps=6, tokens_per_step=4, seed=77)
    _feed_synthetic_stream(swa0, steps=6, tokens_per_step=4, seed=77)

    assert swa0.storage_bytes() == ref.storage_bytes()
    assert state_digest(swa0) == state_digest(ref)
    assert swa0.stats() == ref.stats()
    k0, v0, p0 = ref.materialize_raw()
    k1, v1, p1 = swa0.materialize_raw()
    assert torch.equal(k0, k1) and torch.equal(v0, v1) and torch.equal(p0, p1)


# ---------------------------------------------------------------------------
# 2. Axis 1: Ingest KV & log_mass placement (Alg. 4 literal)

def test_axis1_ingest_zero_bias_vs_log_mass_vs_near(video_backend, frames):
    pbackend = PaperAlgVideoBackend(video_backend.model, video_backend.processor)
    prepared = pbackend.prepare_video(
        frames, [float(i) for i in range(6)],
        min_pixels=64, max_pixels=64, raw_token_cap=64, sample_fps=1.0,
    )
    base_cfg = _small_protokv_cfg(near_tokens=4, prototypes=2, pseudo_tokens=2, warmup_residuals=2, reservoir_size=4)

    def _run_variant(vname: str):
        mem, _, _, _ = make_variant_memory(
            vname, base_cfg, pbackend.num_layers, pbackend.num_kv_heads, pbackend.head_dim,
            device=pbackend.device, dtype=pbackend.dtype,
        )
        cur = pbackend.start_video(prepared)
        prefix_len = int(cur.prefix_positions.shape[0])
        ingest_biases: list[torch.Tensor | None] = []
        ingest_vis_lens: list[int] = []
        orig = pbackend.build_ingest_cache

        def spy(m, c):
            cache = orig(m, c)
            ingest_vis_lens.append(int(cache.get_seq_length()) - prefix_len)
            b = getattr(cache, pbackend._BIAS_ATTRIBUTE, None)
            ingest_biases.append(b.clone() if b is not None else None)
            return cache

        pbackend.build_ingest_cache = spy
        try:
            for u in range(prepared.units):
                pbackend.ingest_unit(prepared, u, mem, cur)
                mem.compress()
        finally:
            pbackend.build_ingest_cache = orig

        query_cache = pbackend.build_cache(mem, cur)
        query_bias = getattr(query_cache, pbackend._BIAS_ATTRIBUTE, None)
        return mem, cur, prefix_len, ingest_vis_lens, ingest_biases, query_bias

    m_log, _, plen, vis_log, b_log, qb_log = _run_variant("ingest_protokv_log__query_log_mass")
    m_zero, _, _, vis_zero, b_zero, qb_zero = _run_variant("ingest_protokv_zero__query_log_mass")
    m_near, _, _, vis_near, b_near, qb_near = _run_variant("ingest_near__query_log_mass")

    # Near-only ingest: no bias attribute, visual length <= near_tokens; query has +log_mass!
    assert all(b is None for b in b_near)
    assert all(v <= base_cfg.near_tokens for v in vis_near)
    assert qb_near is not None and torch.isfinite(qb_near[:, :, plen + m_near.num_near:]).any()

    # Alg. 4 literal (ingest_protokv_zero__query_log_mass):
    # - Ingest sees Near+Far (same visual length as baseline), with 0.0 on active Far & -inf on inactive Far.
    # - Query cache applies +log(n_k) (> 0 when mass >= 2)!
    assert vis_zero == vis_log
    assert any(v > base_cfg.near_tokens for v in vis_zero)
    for b in b_zero:
        assert b is not None
        finite_vals = b[torch.isfinite(b)]
        assert torch.all(finite_vals == 0.0), "Active Far slots must have ZERO bias during ingest!"

    # Baseline has strictly positive log(mass) during ingest once mass >= 2 (at unit 2).
    assert any((b is not None and (b[torch.isfinite(b)] > 0.0).any()) for b in b_log)

    # Query cache for ingest_protokv_zero MUST apply +log(n_k) (> 0 for mass >= 2)!
    assert (m_zero.mass >= 2).any()
    far_qb_zero = qb_zero[:, :, plen + m_zero.num_near :]
    expected_q = m_zero.mass.float().clamp_min(1).log().masked_fill(m_zero.mass <= 0, -torch.inf)
    expected_q = expected_q[:, :, None].expand(m_zero.banks, base_cfg.prototypes, base_cfg.pseudo_tokens).reshape(
        m_zero.num_layers, m_zero.num_kv_heads, base_cfg.prototypes * base_cfg.pseudo_tokens,
    )
    torch.testing.assert_close(far_qb_zero, expected_q, equal_nan=True)
    assert (far_qb_zero[torch.isfinite(far_qb_zero)] > 0.0).any()

    # All three ingest interpretations produce distinct streamed KV states!
    d_log, d_zero, d_near = state_digest(m_log), state_digest(m_zero), state_digest(m_near)
    assert len({d_log, d_zero, d_near}) == 3


# ---------------------------------------------------------------------------
# 3. Axis 2: reseed_on_merge=True vs False (literal Alg. 2 lines 14--18)

def test_axis2_reseed_on_merge_true_vs_false_deterministic_trace():
    cfg = _small_protokv_cfg(
        near_tokens=2,
        prototypes=2,
        pseudo_tokens=2,
        merge_key_threshold=0.5,
        merge_value_threshold=0.5,
        idle_threshold=100,
    )
    m_false, _, _, _ = make_variant_memory("ingest_protokv_log__query_log_mass", cfg, 1, 1, 8)
    m_true, _, _, _ = make_variant_memory("reseed_on_merge_true", cfg, 1, 1, 8)

    # Craft 4 tokens: tokens 0 & 1 are identical -> fill both slots and immediately merge!
    # Tokens 2 & 3 remain in Near buffer to serve as reseed sources for reseed_on_merge=True.
    base_k = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    near_k = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    keys = torch.stack([base_k, base_k + 0.01, near_k, near_k * 2.0], dim=0)[None, None]  # [1,1,4,8]
    vals = keys.clone()
    pos = torch.tensor([[0, 0, 0], [0, 0, 1], [1, 1, 0], [1, 1, 1]], dtype=torch.long)
    vis = torch.ones(4, dtype=torch.bool)

    for m in (m_false, m_true):
        m.begin_frame(1)
        m.append(keys, vals, pos, vis)
        m.compress()

    assert m_false.merges == 1 and m_true.merges == 1
    # reseed_on_merge=False: donor slot 1 is left inactive (mass=0, ever_used=False, reseeds=0).
    assert m_false.reseeds == 0
    assert int(m_false.mass[0, 0]) == 2 and int(m_false.mass[0, 1]) == 0
    assert not bool(m_false.ever_used[0, 1])
    # reseed_on_merge=True: donor slot 1 is immediately reseeded from recent Near token!
    assert m_true.reseeds == 1
    assert int(m_true.mass[0, 0]) == 2 and int(m_true.mass[0, 1]) == 1
    assert bool(m_true.ever_used[0, 1])


# ---------------------------------------------------------------------------
# 4. Axis 3: Time clock t unit (time_step_stride=2 vs 1)

def test_axis3_time_clock_stride2_halves_real_time_idle_threshold(video_backend, frames):
    pbackend = PaperAlgVideoBackend(video_backend.model, video_backend.processor)
    # 6 frames -> 3 temporal units (2 frames/unit)
    prepared = pbackend.prepare_video(
        frames, [float(i) for i in range(6)],
        min_pixels=64, max_pixels=64, raw_token_cap=64, sample_fps=1.0,
    )
    # With idle_threshold=2:
    # - stride=1: unit 0 -> t=1, unit 1 -> t=2, unit 2 -> t=3. Max gap = 3-1 = 2 (NOT > 2 -> 0 decays!)
    # - stride=2: unit 0 -> t=2, unit 1 -> t=4, unit 2 -> t=6. Gap = 6-2 = 4 > 2 -> decays fire!
    base_cfg = _small_protokv_cfg(
        near_tokens=2, prototypes=2, pseudo_tokens=2,
        warmup_residuals=2, reservoir_size=4,
        idle_threshold=2, decay_rate=0.5,
    )
    m_patch, _, _, _ = make_variant_memory(
        "ingest_protokv_log__query_log_mass", base_cfg,
        pbackend.num_layers, pbackend.num_kv_heads, pbackend.head_dim,
        device=pbackend.device, dtype=pbackend.dtype,
    )
    m_frame, _, _, _ = make_variant_memory(
        "time_clock_frame_step", base_cfg,
        pbackend.num_layers, pbackend.num_kv_heads, pbackend.head_dim,
        device=pbackend.device, dtype=pbackend.dtype,
    )
    cur_p = pbackend.start_video(prepared)
    cur_f = pbackend.start_video(prepared)
    steps_p, steps_f = [], []
    for u in range(prepared.units):
        pbackend.ingest_unit(prepared, u, m_patch, cur_p)
        m_patch.compress()
        steps_p.append(int(m_patch.current_step))

        pbackend.ingest_unit(prepared, u, m_frame, cur_f)
        m_frame.compress()
        steps_f.append(int(m_frame.current_step))

    assert steps_p == [1, 2, 3]
    assert steps_f == [2, 4, 6]
    assert m_patch.current_step == 3
    assert m_frame.current_step == 6

    # Deterministic idle decay timing check with synthetic stream where slot 0 goes idle.
    cfg_decay = _small_protokv_cfg(near_tokens=1, prototypes=2, pseudo_tokens=2, idle_threshold=4, decay_rate=0.5)
    ms1 = PaperAlgProtoKVMemory(cfg_decay, 1, 1, 8, policy=PaperAlgVariantPolicy(time_step_stride=1))
    ms2 = PaperAlgProtoKVMemory(cfg_decay, 1, 1, 8, policy=PaperAlgVariantPolicy(time_step_stride=2))

    # Step 1: initialize slot 0 with k=[1,0,...] and slot 1 with k=[0,1,...]
    k_a = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    k_b = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    init_k = torch.stack([k_a, k_b, k_b], dim=0)[None, None]
    init_p = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=torch.long)
    for m, stride in ((ms1, 1), (ms2, 2)):
        m.begin_frame(1 * stride)
        m.append(init_k, init_k, init_p, torch.ones(3, dtype=torch.bool))
        m.compress()
    # Now send 3 more units strictly matching k_b (slot 1), leaving slot 0 untouched.
    # At unit 4:
    # - stride=1: t=4, updated_at[slot0]=1 -> 4 - 1 = 3 <= 4 -> 0 decays!
    # - stride=2: t=8, updated_at[slot0]=2 -> 8 - 2 = 6 > 4 -> slot 0 decays!
    for u in range(2, 5):
        ku = k_b[None, None, None, :]
        pu = torch.tensor([[u, 0, 0]], dtype=torch.long)
        for m, stride in ((ms1, 1), (ms2, 2)):
            m.begin_frame(u * stride)
            m.append(ku, ku, pu, torch.ones(1, dtype=torch.bool))
            m.compress()
    assert ms1.decays == 0
    assert ms2.decays >= 1


# ---------------------------------------------------------------------------
# 5. Axis 4: SWA Attention Sink (0, 4, 16 initial visual sinks)

@pytest.mark.parametrize("sink_k", [0, 4, 16])
def test_axis4_swa_attention_sink_preserves_initial_sinks_and_budget(sink_k: int):
    budget = 24
    cfg = MemoryConfig(near_tokens=budget, prototypes=0)
    swa = AttentionSinkSWAMemory(cfg, 2, 2, 8, feature_dim=0, sink_tokens=sink_k)

    # Stream 50 tokens with uniquely identifiable position t = 0..49 and key[0] = float(t).
    all_keys = []
    for t in range(50):
        k = torch.zeros((2, 2, 1, 8))
        k[..., 0] = float(t)
        v = k * 2.0
        p = torch.tensor([[t, 0, 0]], dtype=torch.long)
        swa.append(k, v, p, torch.ones(1, dtype=torch.bool))
        swa.compress()
        all_keys.append(t)
        assert swa.num_near <= budget

    assert swa.num_near == budget
    assert swa.dropped_tokens == 50 - budget
    kept_t = swa.near_positions[:, 0].tolist()
    expected_sinks = list(range(sink_k))
    expected_recent = list(range(50 - (budget - sink_k), 50))
    assert kept_t == expected_sinks + expected_recent
    # Keys match kept timestamps exactly and stay strictly ascending in position.
    assert swa.near_keys[0, 0, :, 0].tolist() == [float(x) for x in kept_t]
    assert all(a < b for a, b in zip(kept_t, kept_t[1:]))

    # Clone preserves sink metadata and exact tensors.
    cloned = swa.clone()
    assert cloned.sink_tokens == sink_k
    assert state_digest(cloned) == state_digest(swa)
    st = swa.sink_stats()
    assert st["sink_tokens_retained"] == sink_k
    assert st["recent_tokens_retained"] == budget - sink_k
    assert st["total_visual_tokens"] == budget


# ---------------------------------------------------------------------------
# 6. Axis 5: L2-Norm Audit & Unit-Normalized L2 Merge

def test_axis5_l2_norm_audit_and_unit_norm_merge_on_high_norm_qwen_like_kv():
    # Simulate realistic Qwen2.5-VL KV norms: ||K||_2 ~ 25.0, ||V||_2 ~ 10.0.
    # Two prototypes separated by tiny angle (cos > 0.995) have:
    # - raw L2 distance ~ 25 * sqrt(2*(1-0.995)) ~ 2.5 >> 0.20 (NEVER merges under raw L2!)
    # - unit-normalized L2 distance ~ 0.10 < 0.20 (MERGES under unit_norm_l2!)
    cfg = _small_protokv_cfg(
        near_tokens=2,
        prototypes=3,
        pseudo_tokens=2,
        merge_key_threshold=0.20,
        merge_value_threshold=0.25,
        idle_threshold=100,
    )
    m_raw, _, _, _ = make_variant_memory("ingest_protokv_log__query_log_mass", cfg, 2, 2, 8, collect_l2_audit=True)
    m_unit_f, _, _, _ = make_variant_memory("merge_unit_norm_l2", cfg, 2, 2, 8, collect_l2_audit=True)
    m_unit_t, _, _, _ = make_variant_memory("merge_unit_norm_l2__reseed_true", cfg, 2, 2, 8, collect_l2_audit=True)

    u1 = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    # Angle ~ 0.08 rad -> unit L2 dist ~ 0.08 < 0.20, cos ~ 0.9968 > 0.980
    u2 = torch.nn.functional.normalize(torch.tensor([1.0, 0.08, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), dim=0)
    u3 = torch.tensor([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    u4 = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])

    # 5 tokens: first 3 evicted (u1, u2, u3) fill 3 slots; last 2 (u4, u3) stay in Near.
    k_seq = torch.stack([u1 * 25.0, u2 * 25.0, u3 * 25.0, u4 * 25.0, u3 * 25.0], dim=0)
    v_seq = torch.stack([u1 * 10.0, u2 * 10.0, u3 * 10.0, u4 * 10.0, u3 * 10.0], dim=0)
    keys = k_seq[None, None].expand(2, 2, 5, 8).clone()
    vals = v_seq[None, None].expand(2, 2, 5, 8).clone()
    pos = torch.tensor([[0, 0, 0], [0, 0, 1], [0, 1, 0], [1, 0, 0], [1, 0, 1]], dtype=torch.long)
    vis = torch.ones(5, dtype=torch.bool)

    for m in (m_raw, m_unit_f, m_unit_t):
        m.begin_frame(1)
        m.append(keys, vals, pos, vis)
        m.compress()

    # Raw L2: 0 merges across all 4 banks because raw d_K ~ 2.0 >> 0.20!
    assert m_raw.merges == 0
    # Audit on m_raw MUST be read-only and detect exact 0 raw-eligible pairs vs 4 unit-eligible pairs (1 per bank)!
    digest_before = state_digest(m_raw)
    audit = m_raw.audit_merge_distances()
    assert state_digest(m_raw) == digest_before
    assert audit["raw_l2"]["pairs_both_below_threshold"] == 0
    assert audit["unit_norm_l2"]["pairs_both_below_threshold"] == 4  # 1 pair x 4 banks
    assert pytest.approx(audit["raw_input_kv_norms"]["raw_key_l2_norms"]["exact_mean"], rel=1e-3) == 25.0
    assert pytest.approx(audit["raw_input_kv_norms"]["raw_value_l2_norms"]["exact_mean"], rel=1e-3) == 10.0

    # Unit-norm L2 (reseed_on_merge=False): merges fire on all 4 banks, 0 reseeds!
    assert m_unit_f.merges == 4
    assert m_unit_f.reseeds == 0
    assert int((m_unit_f.mass > 0).sum().item()) == 4 * 2  # 2 active slots per bank after 1 merge

    # Unit-norm L2 (reseed_on_merge=True): merges fire on all 4 banks AND donor slots immediately reseed!
    assert m_unit_t.merges == 4
    assert m_unit_t.reseeds == 4
    assert int((m_unit_t.mass > 0).sum().item()) == 4 * 3  # all 3 slots active again


# ---------------------------------------------------------------------------
# 7. End-to-End Runner, Prompt Alignment, Stats & Styled PNG Table

def test_official_ovo_prompt_exact_whitespace():
    prompt = runner.format_official_ovo_prompt("What happened?", ["cut carrot", "boil water"])
    assert "Options:\nA. cut carrot; B. boil water;\n" in prompt
    assert "(e.g., A, B, C). \n" in prompt


def test_end_to_end_run_video_variant_and_analysis_png(video_backend, frames, tmp_path):
    pbackend = PaperAlgVideoBackend(video_backend.model, video_backend.processor)
    prepared = pbackend.prepare_video(
        frames, [float(i) for i in range(6)],
        min_pixels=64, max_pixels=64, raw_token_cap=64, sample_fps=1.0,
    )
    ep = {
        "dataset": "ovo_bench",
        "video_id": "toy_video.mp4",
        "source": {"type": "frame_dir", "path": str(frames[0].parent)},
        "questions": [
            {
                "sample_id": "ovo-1",
                "task": "EPM",
                "question_type_group": "event_recall",
                "t0_seconds": 1.0,
                "delays_seconds": [0.0, 4.0],
                "question": "Which action?",
                "prompt": "A B",
                "options": ["opt1", "opt2", "opt3", "opt4"],
                "answer": "A",
                "choices": ["A", "B", "C", "D"],
                "scoring": "ovo_multiple_choice",
                "max_new_tokens": 4,
            }
        ],
    }
    schedule, unit_end_times = map_checkpoints_to_units(prepared, ep["questions"], temporal_patch_size=2)
    base_cfg = _small_protokv_cfg(near_tokens=4, prototypes=2, pseudo_tokens=2, warmup_residuals=2, reservoir_size=4)
    model_cfg = ExperimentConfig(min_pixels=64, max_pixels=64, near_tokens=8, prototypes=2, max_new_tokens=4, seed=0)

    recs_by_var = {}
    audits = []
    for vname in (
        "swa_sink0",
        "swa_sink4",
        "ingest_protokv_log__query_log_mass",
        "ingest_protokv_zero__query_log_mass",
        "time_clock_frame_step",
        "merge_unit_norm_l2",
    ):
        res = runner.run_video_variant(
            pbackend, ep, prepared, {"source_type": "frame_dir"}, schedule, unit_end_times,
            model_cfg, base_cfg, vname, fps=1.0,
            alt_mass_bias_modes=("split_log_mass", "zero"),
            capture_attention=True,
            max_new_tokens_override=4,
            align_ovo_prompt=True,
            collect_l2_audit=(vname in ("ingest_protokv_log__query_log_mass", "merge_unit_norm_l2")),
        )
        assert len(res["records"]) == 2
        assert all(r["query_visual_context_tokens"] <= base_cfg.context_tokens for r in res["records"])
        assert all(r["prompt_alignment"] == "official_ovo_br_template" for r in res["records"])
        recs_by_var[vname] = [r for r in res["records"] if r["delay_seconds"] == 4.0]
        if res["l2_merge_audit"] is not None:
            audits.append({"video_id": ep["video_id"], **res["l2_merge_audit"]})

    st = runner.summarize_variant_arm(
        recs_by_var["ingest_protokv_zero__query_log_mass"],
        bias_mode="log_mass",
        swa_records=recs_by_var["swa_sink0"],
        baseline_records=recs_by_var["ingest_protokv_log__query_log_mass"],
    )
    assert st["n"] == 1
    assert st["delta_vs_swa_pp"] is not None
    assert st["delta_vs_base_pp"] is not None

    agg = runner.aggregate_l2_merge_audits(audits)
    assert agg["videos"] == 2
    assert agg["raw_input_key_l2_mean"] > 0.0

    png = runner.render_styled_table_png(
        "Test Table",
        ["Paper Interpretation Arm", "Accuracy", "Delta vs SWA", "Mean NLL"],
        [
            ["SWA (0 visual sinks, ref)", "50.0%", "ref", "1.200 nats"],
            ["ProtoKV Alg.4 Literal", "55.0%", "+5.0 pt", "1.100 nats"],
        ],
        tmp_path / "test_table.png",
        row_tones=["ref", "normal"],
    )
    assert png.exists() and png.stat().st_size > 1000
