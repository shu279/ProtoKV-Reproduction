"""Real tiny-Qwen checks for ProtoKV mass bias; no model downloads."""
import math

import pytest
import torch
from test_qwen_backend import backend, frame, memory_for  # noqa: F401

from attention_prototype.protokv import ProtoKVConfig, ProtoKVMemory
from attention_prototype.protokv_backend import ProtoKVBackend


class FixedMemory:
    """Immutable materialized banks, independent of the clustering algorithm."""

    def __init__(self, keys, values, positions, bias):
        self.keys, self.values, self.positions, self.bias = keys, values, positions, bias

    def materialize_raw(self):
        return self.keys, self.values, self.positions

    def materialize_with_bias(self):
        return *self.materialize_raw(), self.bias


@pytest.fixture
def proto(backend):
    return ProtoKVBackend(backend.model, backend.processor, selected_layers=[0, 1], selected_heads=[0, 3])


def fixed_memory(proto, start, tokens=2):
    shape = (proto.num_layers, proto.num_kv_heads, tokens)
    positions = proto._text_positions(tokens, start, proto.device)[None, None].expand(*shape, 3).clone()
    return FixedMemory(torch.randn(*shape, proto.head_dim) / 10,
                       torch.randn(*shape, proto.head_dim) / 10,
                       positions, torch.zeros(shape))


def test_zero_mass_bias_matches_standard_qwen_and_fast_ingestion(backend, proto, frame):
    # Removing unused attention-history collection must not change frame KV.
    standard_memory, fast_memory = memory_for(backend), memory_for(proto)
    standard_cursor, fast_cursor = backend.start(), proto.start()
    for _ in range(2):
        backend.ingest(frame, standard_memory, standard_cursor)
        proto.ingest(frame, fast_memory, fast_cursor)
    for expected, actual in zip(standard_memory.materialize_raw(), fast_memory.materialize_raw()):
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    assert standard_cursor.next_position == fast_cursor.next_position
    memory = FixedMemory(*fast_memory.materialize_raw(), torch.zeros_like(fast_memory.near_keys[..., 0]))
    ids = torch.tensor([[2, 3]])
    positions = proto._text_positions(2, fast_cursor.next_position, proto.device)
    expected = backend._forward(ids, positions, backend.build_cache(memory, fast_cursor))
    actual = proto._forward(ids, positions, proto.build_cache(memory, fast_cursor))
    torch.testing.assert_close(actual.logits, expected.logits, atol=2e-6, rtol=1e-5)


def test_log_mass_matches_explicit_identical_kv_duplicates(backend, proto):
    cursor = proto.start()
    memory = fixed_memory(proto, cursor.next_position)
    memory.bias[:, :, 0] = math.log(3)
    repeat = torch.tensor([0, 0, 0, 1])
    duplicated = FixedMemory(memory.keys[:, :, repeat], memory.values[:, :, repeat],
                             memory.positions[:, :, repeat], torch.zeros(2, 2, 4))
    ids = torch.tensor([[4, 5]])
    positions = proto._text_positions(2, cursor.next_position + 2, proto.device)
    weighted = proto._forward(ids, positions, proto.build_cache(memory, cursor), output_attentions=True)
    explicit = backend._forward(ids, positions, backend.build_cache(duplicated, cursor), output_attentions=True)
    torch.testing.assert_close(weighted.logits, explicit.logits, atol=2e-6, rtol=1e-5)
    first = cursor.prefix_keys.shape[2]
    for layer in range(proto.num_layers):
        torch.testing.assert_close(weighted.attentions[layer][..., first],
                                   explicit.attentions[layer][..., first:first + 3].sum(-1),
                                   atol=2e-7, rtol=1e-5)


def test_layer_gqa_routing_preserves_causality_and_zero_bias_for_new_tokens(proto):
    # Zero queries make attention ratios depend only on the added log-mass.
    for layer in proto.model.model.language_model.layers:
        layer.self_attn.q_proj.weight.data.zero_()
        layer.self_attn.q_proj.bias.data.zero_()
    cursor = proto.start()
    memory = fixed_memory(proto, cursor.next_position, tokens=3)
    memory.bias = torch.tensor([[[math.log(2), 0., -math.inf], [0., math.log(4), -math.inf]],
                                [[math.log(8), 0., -math.inf], [0., math.log(16), -math.inf]]])
    positions = proto._text_positions(2, cursor.next_position + 3, proto.device)
    cache = proto.build_cache(memory, cursor)
    past = cache.get_seq_length()
    first = cursor.prefix_keys.shape[2]
    out = proto._forward(torch.tensor([[2, 3]]), positions, cache, output_attentions=True)
    for layer_index, attention in enumerate(out.attentions):
        for query_head in range(proto.num_query_heads):
            kv_head = query_head // (proto.num_query_heads // proto.num_kv_heads)
            expected_ratio = math.exp(float(memory.bias[layer_index, kv_head, 0] - memory.bias[layer_index, kv_head, 1]))
            weights = attention[0, query_head, 0]
            assert float(weights[first] / weights[first + 1]) == pytest.approx(expected_ratio, rel=2e-6)
            assert weights[first + 2] == 0  # Inactive Far slot is masked.
            assert weights[past + 1] == 0  # No attention to the next current token.
            torch.testing.assert_close(weights[0], weights[past], atol=0, rtol=0)
    # A second decoding call has an extended physical cache, but every newly
    # generated token still receives zero bias instead of reusing a Far weight.
    decoded = proto._forward(torch.tensor([[4]]), proto._text_positions(1, int(positions.max()) + 1, proto.device),
                              out.past_key_values, output_attentions=True)
    for attention in decoded.attentions:
        torch.testing.assert_close(attention[:, :, 0, 0], attention[:, :, 0, -1], atol=0, rtol=0)


def test_question_readout_is_nondestructive_and_mass_does_not_leak(proto):
    cursor = proto.start()
    prefix_before = cursor.clone()
    memory = fixed_memory(proto, cursor.next_position)
    memory.bias[0, 1, 0] = math.log(9)
    cursor.next_position += 2
    before = [tensor.clone() for tensor in (*memory.materialize_raw(), memory.bias)]
    next_position = cursor.next_position
    first = proto.evaluate_question(memory, cursor, "Which?", "A", max_new_tokens=2)
    second = proto.evaluate_question(memory, cursor, "Which?", "A", max_new_tokens=2)
    assert math.isfinite(first["nll"]) and first == second
    for actual, expected in zip((*memory.materialize_raw(), memory.bias), before):
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert cursor.next_position == next_position
    torch.testing.assert_close(cursor.prefix_keys, prefix_before.prefix_keys, atol=0, rtol=0)
    fresh = proto.start()
    torch.testing.assert_close(fresh.prefix_keys, prefix_before.prefix_keys, atol=0, rtol=0)
    assert all(not layer.self_attn._forward_pre_hooks for layer in proto.model.model.language_model.layers)


def test_temporary_mass_hooks_are_removed_after_forward_failure(proto, monkeypatch):
    cursor = proto.start()
    memory = fixed_memory(proto, cursor.next_position)
    cache = proto.build_cache(memory, cursor)

    def fail(**kwargs):
        raise RuntimeError("deliberate model failure")

    with monkeypatch.context() as patch:
        patch.setattr(proto.model, "forward", fail)
        with pytest.raises(RuntimeError, match="deliberate model failure"):
            proto._forward(torch.tensor([[2]]), proto._text_positions(1, cursor.next_position + 2, proto.device), cache)
    assert all(not layer.self_attn._forward_pre_hooks for layer in proto.model.model.language_model.layers)
    torch.testing.assert_close(proto.start().prefix_keys, cursor.prefix_keys, atol=0, rtol=0)


def test_actual_protokv_core_ingestion_and_readout_are_compatible(proto, frame):
    cfg = ProtoKVConfig(near_tokens=3, prototypes=2, pseudo_tokens=2, subspaces=3,
                        codewords=2, beam_size=4, warmup_residuals=2, reservoir_size=4,
                        kmeans_epochs=1, kmeans_batch_size=2,
                        merge_key_threshold=0., merge_value_threshold=0.)
    memory = ProtoKVMemory(cfg, proto.num_layers, proto.num_kv_heads, proto.head_dim)
    cursor = proto.start()
    for _ in range(3):
        proto.ingest(frame, memory, cursor)
        memory.compress()
    assert memory.current_step == 3  # Exactly one frame-clock update per ingest.
    assert memory.num_near == cfg.near_tokens and memory.absorbed_visual_tokens > 0
    assert (memory.mass > 0).any()
    before = {key: value.clone() for key, value in vars(memory).items() if torch.is_tensor(value)}
    result = proto.evaluate_question(memory, cursor, "Which?", "A", max_new_tokens=2)
    assert math.isfinite(result["nll"])
    for key, expected in before.items():
        torch.testing.assert_close(getattr(memory, key), expected, atol=0, rtol=0)
    assert memory.current_step == 3


def test_near_ingest_mode_skips_far_synthesis_and_hooks_during_ingestion_but_uses_far_at_readout(
    proto, frame, monkeypatch, tmp_path,
):
    import numpy as np
    from PIL import Image
    from test_video_backend import TinyVideoProcessor

    from attention_prototype.experiment import ExperimentConfig
    from attention_prototype.memory import MemoryConfig, MemoryState
    from attention_prototype.video_backend import QwenVideoBackend

    cfg = ProtoKVConfig(
        near_tokens=3, prototypes=2, pseudo_tokens=2, subspaces=3,
        codewords=2, beam_size=4, warmup_residuals=2, reservoir_size=4,
        kmeans_epochs=1, kmeans_batch_size=2,
        merge_key_threshold=0., merge_value_threshold=0.,
        maintenance_unit="step", reseed_on_merge=False, ingest_mode="near",
    )
    memory = ProtoKVMemory(cfg, proto.num_layers, proto.num_kv_heads, proto.head_dim)
    exact_near = MemoryState(MemoryConfig(near_tokens=3, prototypes=0),
                             proto.num_layers, proto.num_kv_heads, proto.head_dim, 0)
    cursor_proto, cursor_near = proto.start(), proto.start()

    bias_calls = [0]
    original_materialize = memory.materialize_with_bias

    def counted_materialize():
        bias_calls[0] += 1
        return original_materialize()

    monkeypatch.setattr(memory, "materialize_with_bias", counted_materialize)
    hooks_seen_during_ingest = []
    original_super_forward = QwenVideoBackend.__bases__[0].__bases__[0]._forward

    def spy_forward(self, *args, **kwargs):
        hooks_seen_during_ingest.append(
            sum(len(layer.self_attn._forward_pre_hooks) for layer in self.model.model.language_model.layers)
        )
        return original_super_forward(self, *args, **kwargs)

    monkeypatch.setattr(QwenVideoBackend.__bases__[0].__bases__[0], "_forward", spy_forward)
    for _ in range(3):
        ingest_cache = proto.build_ingest_cache(memory, cursor_proto)
        assert not hasattr(ingest_cache, proto._BIAS_ATTRIBUTE)
        assert ingest_cache.get_seq_length() == cursor_proto.prefix_keys.shape[2] + memory.num_near
        proto.ingest(frame, memory, cursor_proto)
        memory.compress()
        proto.ingest(frame, exact_near, cursor_near)
        exact_near.compress()

    assert bias_calls[0] == 0
    assert all(count == 0 for count in hooks_seen_during_ingest)
    assert (memory.mass > 0).any()
    torch.testing.assert_close(memory.near_keys, exact_near.near_keys, atol=0, rtol=0)
    torch.testing.assert_close(memory.near_values, exact_near.near_values, atol=0, rtol=0)

    hooks_seen_during_ingest.clear()
    readout_proto = proto.evaluate_question(memory, cursor_proto, "Which?", "A", max_new_tokens=2)
    assert bias_calls[0] >= 2  # Teacher NLL + greedy readout both materialize Far pseudo-KV.
    assert any(count > 0 for count in hooks_seen_during_ingest)
    assert math.isfinite(readout_proto["nll"])

    # Also check QwenVideoBackend.ingest_unit uses hook-free near-only cache when ingest_mode="near".
    video_paths = []
    for idx in range(6):
        p = tmp_path / f"v-{idx}.png"
        Image.fromarray(np.random.default_rng(idx).integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(p)
        video_paths.append(p)
    v_backend = QwenVideoBackend(proto.model, TinyVideoProcessor(), selected_layers=[0, 1], selected_heads=[0, 3])
    prepared = v_backend.prepare_video(video_paths, [i * 0.5 for i in range(6)], min_pixels=64, max_pixels=64)
    v_mem = ProtoKVMemory(cfg, v_backend.num_layers, v_backend.num_kv_heads, v_backend.head_dim)
    v_cursor = v_backend.start_video(prepared)
    hooks_seen_during_ingest.clear()
    for unit_idx in range(prepared.units):
        v_backend.ingest_unit(prepared, unit_idx, v_mem, v_cursor)
        v_mem.compress()
    assert all(count == 0 for count in hooks_seen_during_ingest)
    assert (v_mem.mass > 0).any()
    v_ans = v_backend.evaluate_question(v_mem, v_cursor, "Which?", "A", max_new_tokens=2)
    assert any(count > 0 for count in hooks_seen_during_ingest)
    assert math.isfinite(v_ans["nll"])
    assert ExperimentConfig().repetition_penalty == 1.0


def test_repetition_penalty_breaks_two_token_loop_and_validates_bounds(proto, monkeypatch):
    from types import SimpleNamespace

    from attention_prototype.experiment import ExperimentConfig

    for bad in (0.0, -1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="repetition_penalty"):
            ExperimentConfig(repetition_penalty=bad)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="repetition_penalty"):
            proto.evaluate_question(memory_for(proto), proto.start(), "Q?", max_new_tokens=1, repetition_penalty=bad)  # type: ignore[arg-type]

    cursor = proto.start()
    mem = memory_for(proto)
    eos_id = int(proto.model.generation_config.eos_token_id)
    vocab_size = proto.model.config.text_config.vocab_size
    # Choose two tokens not in the prompt so step 0 picks token_a, step 1 picks token_b,
    # and step 2 repeats [token_a, token_b, ...] forever without repetition_penalty,
    # whereas repetition_penalty=1.05 lowers token_a and token_b below eos_id!
    prompt_ids = set(proto._tokenize(proto.question_input_text("Which?"))[0].tolist())
    unseen = [tid for tid in range(1, vocab_size) if tid not in prompt_ids and tid != eos_id]
    token_a, token_b, answer_token = unseen[0], unseen[1], unseen[2]

    def oscillating_forward(input_ids, positions, cache=None, output_attentions=False, **kwargs):
        seq_len = input_ids.shape[1]
        logits = torch.zeros((1, seq_len, vocab_size))
        last_input = int(input_ids[0, -1].item())
        if last_input == token_a:
            logits[0, -1, token_b] = 1.00
            logits[0, -1, answer_token] = 0.97
            logits[0, -1, eos_id] = 0.96
        elif last_input == token_b:
            logits[0, -1, token_a] = 1.00
            logits[0, -1, eos_id] = 0.98
        else:
            logits[0, -1, token_a] = 1.00
            logits[0, -1, answer_token] = 0.97
        return SimpleNamespace(logits=logits, past_key_values=cache)

    monkeypatch.setattr(proto, "_forward", oscillating_forward)
    raw = proto.evaluate_question(mem, cursor, "Which?", "A", max_new_tokens=8, repetition_penalty=1.0)
    penalized = proto.evaluate_question(mem, cursor, "Which?", "A", max_new_tokens=8, repetition_penalty=1.05)
    assert raw["generated_ids"] == [token_a, token_b, token_a, token_b, token_a, token_b, token_a, token_b]
    # Under repetition_penalty=1.05: step 0 emits token_a, step 1 emits token_b,
    # step 2 penalizes token_a (1.00 / 1.05 = 0.952 < 0.98) so eos_id terminates the loop!
    assert penalized["generated_ids"] == [token_a, token_b]
    assert penalized["nll"] == pytest.approx(raw["nll"], abs=1e-7)
