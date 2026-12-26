import itertools
from dataclasses import replace

import pytest
import torch

from attention_prototype.protokv import (
    ProtoKVConfig,
    ProtoKVMemory,
    decode_residual_modes,
)


def memory(*, near=0, prototypes=2, layers=1, heads=1, dtype=torch.float32, **kwargs):
    config = ProtoKVConfig(near_tokens=near, prototypes=prototypes, pseudo_tokens=2,
                           subspaces=2, codewords=2, beam_size=4, warmup_residuals=3,
                           reservoir_size=4, merge_key_threshold=0, merge_value_threshold=0,
                           **kwargs)
    return ProtoKVMemory(config, layers, heads, 4, dtype=dtype)


def append(state, vectors, *, values=None, positions=None, spatial=None, visual=None):
    keys = torch.tensor(vectors, dtype=state.dtype).reshape(1, 1, -1, 4)
    keys = keys.expand(state.num_layers, state.num_kv_heads, -1, -1).clone()
    vals = keys if values is None else torch.tensor(values, dtype=state.dtype).reshape_as(keys)
    count = keys.shape[2]
    if positions is None:
        positions = torch.arange(state.ingested_tokens, state.ingested_tokens + count)[:, None].expand(-1, 3).clone()
    else:
        positions = torch.tensor(positions)
    visual = torch.ones(count, dtype=torch.bool) if visual is None else torch.tensor(visual, dtype=torch.bool)
    state.append(keys, vals, positions, visual, spatial=None if spatial is None else torch.tensor(spatial))


def test_paper_default_budget_and_gradual_independent_bank_formation():
    assert ProtoKVConfig().context_tokens == 4000
    state = memory(near=1, layers=2, heads=2)
    append(state, [[1, 0, 0, 0], [0, 1, 0, 0]])
    state.compress()
    assert state.mass.tolist() == [[1, 0]] * 4
    assert state.reseeds == 0  # Never fill all unused slots in maintenance.
    keys, vals, positions, bias = state.materialize_with_bias()
    assert keys.shape == vals.shape == (2, 2, 5, 4)
    assert positions.shape == (2, 2, 5, 3)
    assert torch.isneginf(bias[:, :, -2:]).all()
    assert (bias[:, :, :3] == 0).all()
    # With no residual observations, both pseudo tokens equal the center.
    torch.testing.assert_close(keys[:, :, 1], keys[:, :, 2])
    append(state, [[0, 0, 1, 0]])
    state.compress()
    assert state.mass.tolist() == [[1, 1]] * 4


def test_post_ema_residuals_and_post_mean_covariance_then_warmup_replay():
    state = memory(prototypes=1, key_rate=.25, value_rate=.5, spatial_rate=.5)
    append(state, [[0, 0, 0, 0]], spatial=[[0., 0.]])
    state.compress()
    append(state, [[4, 0, 0, 0]], values=[[0, 4, 0, 0]], spatial=[[1., 0.]])
    state.compress()
    torch.testing.assert_close(state.key_centers[0, 0], torch.tensor([1., 0, 0, 0]))
    torch.testing.assert_close(state.value_centers[0, 0], torch.tensor([0., 2, 0, 0]))
    torch.testing.assert_close(state.warmup_keys[0, 0], torch.tensor([3., 0, 0, 0]))
    torch.testing.assert_close(state.warmup_values[0, 0], torch.tensor([0., 2, 0, 0]))
    torch.testing.assert_close(state.spatial_mean[0, 0], torch.tensor([.5, 0.]))
    torch.testing.assert_close(state.spatial_covariance[0, 0], torch.diag(torch.tensor([.625, .5])))
    for vector in ([0, 4, 0, 0], [0, 0, 4, 0]):
        append(state, [vector], spatial=[[1., 0.]])
        state.compress()
    assert state.codebooks_ready.tolist() == [True]
    assert state.residual_count.tolist() == [[3]]
    assert state.key_histograms.sum(-1).tolist() == [[[3, 3]]]
    assert state.value_histograms.sum(-1).tolist() == [[[3, 3]]]
    old_books = state.key_codebooks.clone()
    append(state, [[0, 0, 0, 10]])
    state.compress()
    torch.testing.assert_close(state.key_codebooks, old_books)
    assert state.residual_count.tolist() == [[4]]


def test_assignment_uses_sqrt_mahalanobis_and_frame_idle_not_rope_anchor():
    state = memory(spatial_weight=.5, idle_weight=2., idle_threshold=120)
    bank = torch.tensor([0])
    state._initialize(bank, torch.tensor([0]), torch.tensor([[1., 0, 0, 0]]), torch.zeros(1, 4),
                      torch.tensor([0., 0.]), torch.tensor([9000, 9000, 9000]), 0)
    state._initialize(bank, torch.tensor([1]), torch.tensor([[1., 0, 0, 0]]), torch.zeros(1, 4),
                      torch.tensor([1., 0.]), torch.tensor([1, 1, 1]), 1)
    # Both identical keys: normalized spatial continuity chooses the close one.
    assert state._assignment(torch.tensor([[1., 0, 0, 0]]), torch.tensor([.9, 0.])).item() == 1
    state.begin_frame(121)
    state.updated_at[0, 1] = 121
    # The huge old source RoPE position does not make prototype 0 recent.
    assert state._assignment(torch.tensor([[1., 0, 0, 0]]), torch.tensor([0., 0.])).item() == 1


def test_factorized_beam_matches_exhaustive_and_key_value_rank_pairing():
    hist = torch.tensor([[[[9, 1], [3, 7]]]])
    books = torch.tensor([[[[0.], [10.]], [[0.], [1.]]]])
    actual = decode_residual_modes(hist, books, 4, 4)
    probabilities = (hist[0, 0].float() + 1e-6)
    probabilities /= probabilities.sum(-1, keepdim=True)
    tuples = list(itertools.product(range(2), repeat=2))
    tuples.sort(key=lambda pair: -sum(float(probabilities[group, code].log()) for group, code in enumerate(pair)))
    expected = torch.tensor([[10. * first, float(second)] for first, second in tuples])
    torch.testing.assert_close(actual[0, 0], expected)
    state = memory(prototypes=1)
    state.mass[:] = 7
    state.codebooks_ready[:] = True
    state.residual_count[:] = 10
    state.key_histograms[:] = hist
    state.value_histograms[:] = hist.flip(-1)
    state.key_codebooks[:] = torch.cat((books, books), dim=-1)
    state.value_codebooks[:] = state.key_codebooks * 2
    keys, vals, _, bias = state.materialize_with_bias()
    torch.testing.assert_close(keys[0, 0, 0], torch.tensor([0., 0., 1., 1.]))
    torch.testing.assert_close(vals[0, 0, 0], torch.tensor([20., 20., 0., 0.]))
    torch.testing.assert_close(bias, torch.full_like(bias, torch.tensor(7.).log()))
    assert not torch.allclose(bias, torch.full_like(bias, torch.tensor(7. / 2).log()))


def test_merge_uses_old_masses_pooled_covariance_and_latest_source_anchor():
    state = memory()
    banks = torch.tensor([0])
    for slot, center, mass, mean, order in [(0, 1., 2, 0., 10), (1, 3., 6, 1., 5)]:
        state._initialize(banks, torch.tensor([slot]), torch.full((1, 4), center), torch.full((1, 4), center + 1),
                          torch.tensor([mean, 0.]), torch.full((3,), order), order)
        state.mass[0, slot] = mass
        state.key_histograms[0, slot] = mass
        state.value_histograms[0, slot] = mass + 1
        state.residual_count[0, slot] = mass
    state.updated_at[0] = torch.tensor([1, 2])
    state._merge(banks, torch.tensor([0]), torch.tensor([1]))
    torch.testing.assert_close(state.key_centers[0, 0], torch.full((4,), 2.5))
    torch.testing.assert_close(state.spatial_mean[0, 0], torch.tensor([.75, 0.]))
    torch.testing.assert_close(state.spatial_covariance[0, 0], torch.diag(torch.tensor([1.1875, 1.])))
    assert state.mass.tolist() == [[8, 0]]
    assert state.residual_count[0, 0] == 8
    assert (state.key_histograms[0, 0] == 8).all()
    assert (state.value_histograms[0, 0] == 10).all()
    assert state.source_positions[0, 0].tolist() == [10, 10, 10]
    assert state.updated_at[0, 0] == 2


def test_idle_decay_preserves_histograms_recycles_used_slots_and_resets_stats():
    state = memory(near=2, prototypes=3, idle_threshold=120)
    append(state, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])
    state.compress()
    state.mass[0, 0] = 20
    state.key_histograms[0, 0] = 7
    state.residual_count[0, 0] = 14
    before_hist = state.key_histograms.clone()
    state.begin_frame(120)
    state._maintenance(0, state.num_near)
    assert state.mass[0, 0] == 20
    state.begin_frame(121)
    state._maintenance(0, state.num_near)
    assert state.mass[0, 0] == 19
    torch.testing.assert_close(state.key_histograms, before_hist)
    state.mass[0, 0] = 1
    generation = state.generation[0, 0].item()
    state._maintenance(0, state.num_near)
    assert state.mass.tolist() == [[1, 0, 0]]
    assert state.generation[0, 0] == generation + 1
    assert state.reseeds == 1
    assert not state.key_histograms.any()
    assert state.residual_count[0, 0] == 0
    torch.testing.assert_close(state.key_centers[0, 0], state.near_keys[0, 0, -1].float())


def test_warmup_merge_replays_donor_but_recycled_generation_is_discarded():
    state = memory(prototypes=2)
    append(state, [[1, 0, 0, 0], [0, 1, 0, 0], [2, 0, 0, 0]])
    state.compress()
    assert state.warmup_slots[0, 0] == 0
    state._merge(torch.tensor([0]), torch.tensor([1]), torch.tensor([0]))
    assert state.warmup_slots[0, 0] == 1
    state._initialize(torch.tensor([0]), torch.tensor([0]), torch.tensor([[4., 0, 0, 0]]), torch.zeros(1, 4),
                      torch.zeros(2), torch.tensor([20, 20, 20]), 20)
    # Add one residual then recycle its slot before fitting, invalidating it.
    state._record_residual(torch.tensor([0]), torch.tensor([0]), torch.ones(1, 4), torch.ones(1, 4))
    state._initialize(torch.tensor([0]), torch.tensor([0]), torch.tensor([[5., 0, 0, 0]]), torch.zeros(1, 4),
                      torch.zeros(2), torch.tensor([21, 21, 21]), 21)
    state._record_residual(torch.tensor([0]), torch.tensor([1]), torch.ones(1, 4) * 2, torch.ones(1, 4) * 2)
    assert state.codebooks_ready.all()
    assert state.residual_count.tolist() == [[0, 2]]
    assert state.key_histograms[0, 1].sum(-1).tolist() == [2, 2]


def test_incremental_merge_candidates_equal_exhaustive_after_updates():
    state = memory(near=2, prototypes=4, layers=2)
    state.config = replace(state.config, merge_key_threshold=.35, merge_value_threshold=.45)
    generator = torch.Generator().manual_seed(4)
    for step in range(18):
        state.begin_frame(step)
        vectors = torch.rand(3, 4, generator=generator).tolist()
        append(state, vectors)
        state.compress()
        kd = (state.key_centers[:, :, None] - state.key_centers[:, None]).norm(dim=-1)
        vd = (state.value_centers[:, :, None] - state.value_centers[:, None]).norm(dim=-1)
        expected = ((kd < .35) & (vd < .45) & (state.mass[:, :, None] > 0) & (state.mass[:, None] > 0))
        expected &= ~torch.eye(4, dtype=torch.bool)[None]
        assert torch.equal(state.merge_candidates, expected)
        assert torch.equal(state.merge_candidate_count, expected.sum((1, 2)))


def test_bounded_memory_readout_immutable_bfloat16_and_nonvisual_eviction():
    state = memory(near=2, prototypes=2, layers=2, heads=2, dtype=torch.bfloat16)
    sizes = []
    ready_flags = []
    for step in range(12):
        state.begin_frame(step)
        append(state, [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]], visual=[True, True, False])
        state.compress()
        sizes.append(state.storage_bytes())
        ready_flags.append(bool(state.codebooks_ready.all()))
    # Persistent storage is strictly bounded (monotonic non-increasing, drops once
    # warmup scratch buffers are freed upon codebook completion, and constant thereafter).
    assert all(nxt <= cur for cur, nxt in zip(sizes, sizes[1:]))
    assert sizes[-1] < sizes[0]
    post_warmup_sizes = [sz for sz, ready in zip(sizes, ready_flags) if ready]
    assert len(post_warmup_sizes) >= 2 and len(set(post_warmup_sizes)) == 1
    assert state.codebooks_ready.all()
    assert state.dropped_tokens > 0
    snapshot = {name: value.clone() for name, value in state.persistent_tensors().items()}
    keys, vals, positions, bias = state.materialize_with_bias()
    assert keys.dtype == vals.dtype == torch.bfloat16
    assert keys.shape[2] <= state.config.context_tokens
    assert torch.isfinite(keys).all() and torch.isfinite(vals).all()
    state.materialize_raw()
    for name, original in snapshot.items():
        torch.testing.assert_close(original, state.persistent_tensors()[name])
    cloned = state.clone()
    cloned.mass[0, 0] += 1
    assert not torch.equal(cloned.mass, state.mass)


def test_spatial_normalization_removes_rope_text_offset():
    state = memory(near=4)
    append(state, [[1, 0, 0, 0]] * 4,
           positions=[[100, 100, 100], [100, 100, 101], [100, 101, 100], [100, 101, 101]])
    torch.testing.assert_close(state.near_spatial, torch.tensor([[0., 0.], [1., 0.], [0., 1.], [1., 1.]]))


def test_invalid_config_and_nonfinite_input_rejected():
    with pytest.raises(ValueError, match="retain all"):
        ProtoKVConfig(warmup_residuals=513)
    with pytest.raises(ValueError, match="divisible"):
        ProtoKVMemory(ProtoKVConfig(), 1, 1, 7)
    state = memory()
    with pytest.raises(ValueError, match="finite"):
        append(state, [[float("nan"), 0, 0, 0]])


def test_historical_config_defaults_and_ablation_option_validation():
    import json
    from pathlib import Path

    default = ProtoKVConfig()
    assert (default.maintenance_unit, default.reseed_on_merge, default.mass_bias_mode,
            default.anchor_mode, default.ingest_mode) == ("token", True, "log_mass", "max_order", "protokv")
    root = Path(__file__).resolve().parents[1]
    for name in ("repro-baseline-4k.json", "repro-baseline-24k.json"):
        cfg = ProtoKVConfig(**json.loads((root / "config" / name).read_text())["memory"])
        assert (cfg.maintenance_unit, cfg.reseed_on_merge, cfg.mass_bias_mode,
                cfg.anchor_mode, cfg.ingest_mode) == ("step", False, "log_mass", "latest_absorbed", "protokv")
    with pytest.raises(ValueError, match="maintenance_unit"):
        ProtoKVConfig(maintenance_unit="frame")
    with pytest.raises(ValueError, match="reseed_on_merge"):
        ProtoKVConfig(reseed_on_merge=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="mass_bias_mode"):
        ProtoKVConfig(mass_bias_mode="none")
    with pytest.raises(ValueError, match="anchor_mode"):
        ProtoKVConfig(anchor_mode="oldest")
    with pytest.raises(ValueError, match="ingest_mode"):
        ProtoKVConfig(ingest_mode="full")


def test_step_maintenance_prevents_120x_per_token_decay_cascade():
    legacy = memory(near=1, prototypes=2, idle_threshold=120, maintenance_unit="token")
    step_based = memory(near=1, prototypes=2, idle_threshold=120, maintenance_unit="step")
    for state in (legacy, step_based):
        state.begin_frame(0)
        append(state, [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 1., 0., 0.]],
               spatial=[[0., 0.], [1., 1.], [1., 1.]])
        state.compress()
        state.mass[0, 0] = 500
        state.updated_at[0, 0] = 0
        state.begin_frame(121)
        # Append 120 visual tokens aligned with prototype 1 so prototype 0 stays idle.
        append(state, [[0., 1., 0., 0.]] * 120, spatial=[[1., 1.]] * 120)
        state.compress()
    # Token-level maintenance decays 120 times in one step, wiping mass=500 to 0 and reseeding.
    assert legacy.decays >= 68 and legacy.reseeds >= 1
    assert legacy.mass[0, 0] < 50
    # Step-level maintenance decays once at step 121: floor(500 * 0.95) == 475.
    assert step_based.decays == 1 and step_based.reseeds == 0
    assert step_based.mass[0, 0] == 475
    step_based._maintenance(0, step_based.num_near)
    assert step_based.decays == 1 and step_based.mass[0, 0] == 475
    step_based.begin_frame(122)
    append(step_based, [[0., 1., 0., 0.]], spatial=[[1., 1.]])
    step_based.compress()
    assert step_based.decays == 2 and step_based.mass[0, 0] == 451
    assert step_based.stats()["maintenance_unit"] == "step"


def test_reseed_on_merge_false_leaves_donor_inactive_until_next_eviction():
    reseeded = memory(near=2, prototypes=2, reseed_on_merge=True, maintenance_unit="step")
    reseeded.config = replace(reseeded.config, merge_key_threshold=.5, merge_value_threshold=.5)
    deferred = memory(near=2, prototypes=2, reseed_on_merge=False, maintenance_unit="step")
    deferred.config = replace(deferred.config, merge_key_threshold=.5, merge_value_threshold=.5)
    # First 2 evicted visual tokens seed two close centers (< 0.5 apart), while 2 visual tokens remain in near.
    batch = [[1., 0., 0., 0.], [0.95, 0.05, 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]]
    for state in (reseeded, deferred):
        append(state, batch)
        state.compress()
    assert reseeded.merges == 1 and reseeded.reseeds == 1
    assert reseeded.mass.tolist() == [[2, 1]]
    assert deferred.merges == 1 and deferred.reseeds == 0
    assert deferred.mass.tolist() == [[2, 0]]
    assert deferred.ever_used.tolist() == [[True, False]]
    assert deferred.residual_count[0, 1] == 0
    assert not deferred.key_histograms[0, 1].any() and not deferred.value_histograms[0, 1].any()
    _, _, _, bias = deferred.materialize_with_bias()
    assert torch.isneginf(bias[0, 0, -2:]).all()
    # The next evicted visual token naturally seeds the vacated donor slot without B_near duplication.
    append(deferred, [[0., 0., 0., 1.]])
    deferred.compress()
    assert deferred.mass.tolist() == [[2, 1]]
    assert deferred.ever_used.tolist() == [[True, True]]
    assert deferred.stats()["reseed_on_merge"] is False


def test_split_log_mass_divides_multiplicity_across_pseudo_tokens():
    state = ProtoKVMemory(
        ProtoKVConfig(near_tokens=1, prototypes=2, pseudo_tokens=8, subspaces=2, codewords=4,
                      beam_size=8, warmup_residuals=4, reservoir_size=8,
                      mass_bias_mode="split_log_mass"),
        1, 1, 4,
    )
    append(state, [[1., 0., 0., 0.], [0., 1., 0., 0.]])
    state.compress()
    state.mass[0, 0] = 7
    _, _, _, bias = state.materialize_with_bias()
    assert bias.shape == (1, 1, 1 + 16)
    assert bias[0, 0, 0].item() == 0.0
    far_active = bias[0, 0, 1:9]
    far_inactive = bias[0, 0, 9:]
    torch.testing.assert_close(far_active, torch.full((8,), torch.tensor(7.0 / 8.0).log()))
    assert float(far_active.exp().sum()) == pytest.approx(7.0, rel=1e-6)
    assert torch.isneginf(far_inactive).all()


def test_latest_absorbed_anchor_mode_updates_even_with_smaller_source_order():
    max_order = memory(near=0, prototypes=1, anchor_mode="max_order")
    latest = memory(near=0, prototypes=1, anchor_mode="latest_absorbed")
    for state in (max_order, latest):
        state._initialize(torch.tensor([0]), torch.tensor([0]), torch.tensor([[1., 0., 0., 0.]]),
                          torch.zeros(1, 4), torch.zeros(2), torch.tensor([100, 100, 100]), 100)
        append(state, [[1., 0., 0., 0.]], positions=[[10, 11, 12]])
        state.compress()
    assert max_order.source_positions[0, 0].tolist() == [100, 100, 100]
    assert max_order.source_order[0, 0].item() == 100
    assert latest.source_positions[0, 0].tolist() == [10, 11, 12]
    assert latest.source_order[0, 0].item() == 0
    assert latest.stats()["anchor_mode"] == "latest_absorbed"


def test_materialize_near_returns_near_only_with_expanded_positions():
    state = memory(near=2, prototypes=2, layers=2, heads=2)
    empty_k, empty_v, empty_p = state.materialize_near()
    assert empty_k.shape == empty_v.shape == (2, 2, 0, 4)
    assert empty_p.shape == (2, 2, 0, 3)
    append(state, [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]],
           positions=[[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    state.compress()
    near_k, near_v, near_p = state.materialize_near()
    assert near_k.shape == near_v.shape == (2, 2, 2, 4)
    assert near_p.shape == (2, 2, 2, 3)
    assert near_p[0, 0].tolist() == [[4, 5, 6], [7, 8, 9]]

def test_value_update_mode_running_mean():
    config = ProtoKVConfig(near_tokens=0, prototypes=1, pseudo_tokens=1, subspaces=1, codewords=2, beam_size=1, value_update_mode="running_mean")
    state = ProtoKVMemory(config, 1, 1, 4, dtype=torch.float32)
    # Append tokens that all go to the single slot
    append(state, [[1, 0, 0, 0]], values=[[1, 1, 1, 1]])
    state.compress()
    append(state, [[1, 0, 0, 0]], values=[[2, 2, 2, 2]])
    state.compress()
    append(state, [[1, 0, 0, 0]], values=[[3, 3, 3, 3]])
    state.compress()
    # The mean of [1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3] is [2, 2, 2, 2]
    torch.testing.assert_close(state.value_centers[0, 0], torch.tensor([2.0, 2.0, 2.0, 2.0]))

def test_residual_mode_zero():
    config = ProtoKVConfig(near_tokens=0, prototypes=1, pseudo_tokens=2, subspaces=1, codewords=2, beam_size=2, warmup_residuals=1, reservoir_size=1, residual_mode="zero")
    state = ProtoKVMemory(config, 1, 1, 4, dtype=torch.float32)
    append(state, [[1, 0, 0, 0]], values=[[1, 1, 1, 1]])
    state.compress()
    keys, vals, positions, bias = state.materialize_with_bias()
    # far_keys and far_values should equal key_centers and value_centers exactly.
    torch.testing.assert_close(keys[0, 0, 0], state.key_centers[0, 0])
    torch.testing.assert_close(keys[0, 0, 1], state.key_centers[0, 0])
    torch.testing.assert_close(vals[0, 0, 0], state.value_centers[0, 0])
    torch.testing.assert_close(vals[0, 0, 1], state.value_centers[0, 0])

def test_decay_rate_zero():
    config = ProtoKVConfig(near_tokens=0, prototypes=1, pseudo_tokens=1, subspaces=1, codewords=2, beam_size=1, decay_rate=0.0, idle_threshold=1)
    state = ProtoKVMemory(config, 1, 1, 4, dtype=torch.float32)
    append(state, [[1, 0, 0, 0]])
    state.compress()
    assert state.mass[0, 0] == 1.0
    state.current_step = 10
    state._maintenance(0, 0)
    assert state.mass[0, 0] == 1.0 # no decay
    assert state.reseeds == 0
