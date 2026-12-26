"""CPU integration checks using actual Qwen layers and random tiny weights."""

import pytest
import torch
from PIL import Image
from torch.nn import functional as F
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

from attention_prototype.memory import MemoryConfig, MemoryState
from attention_prototype.qwen_backend import QwenBackend


class TinyTokenizer:
    def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
        return {"input_ids": torch.tensor([[1 + ord(c) % 40 for c in text]], dtype=torch.long)}

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids)


class TinyProcessor:
    tokenizer = TinyTokenizer()

    def __init__(self):
        self.images = Qwen2VLImageProcessor(
            patch_size=2, temporal_patch_size=2, merge_size=2,
            min_pixels=64, max_pixels=64,
        )

    def __call__(self, text, images, return_tensors="pt"):
        output = self.images(images=images, return_tensors=return_tensors)
        count = int(output["image_grid_thw"][0].prod()) // 4
        output["input_ids"] = torch.tensor([[50] + [52] * count + [51, 9]])
        return output


@pytest.fixture
def backend():
    torch.manual_seed(5)
    config = Qwen2_5_VLConfig(
        text_config=dict(
            vocab_size=64, hidden_size=48, intermediate_size=96,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            rope_scaling={"rope_type": "default", "mrope_section": [2, 2, 2]},
            eos_token_id=63,
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=4,
            patch_size=2, spatial_merge_size=2, temporal_patch_size=2,
            window_size=8, out_hidden_size=48, fullatt_block_indexes=[0],
        ),
        image_token_id=52, video_token_id=53,
        vision_start_token_id=50, vision_end_token_id=51,
    )
    model = Qwen2_5_VLForConditionalGeneration(config).eval()
    return QwenBackend(model, TinyProcessor(), selected_layers=[0, 1], selected_heads=[0, 3])


def memory_for(backend, near=1000, prototypes=0):
    return MemoryState(
        MemoryConfig(near_tokens=near, prototypes=prototypes), backend.num_layers,
        backend.num_kv_heads, backend.head_dim, backend.feature_dim,
    )


@pytest.fixture
def frame(tmp_path):
    path = tmp_path / "frame.png"
    Image.new("RGB", (8, 8), (200, 20, 20)).save(path)
    return path


def test_rope_roundtrip_with_distinct_layer_and_head_anchors(backend):
    keys = torch.randn(2, 2, 5, 12)
    positions = torch.randint(0, 80, (2, 2, 5, 3))
    rotated = backend.rotate_keys(keys, positions)
    restored = backend.rotate_keys(rotated, positions, inverse=True)
    torch.testing.assert_close(restored, keys, atol=5e-7, rtol=1e-6)
    assert not torch.allclose(rotated, keys)


def test_layer_chunked_rope_matches_joint_rotation(backend):
    keys = torch.randn(2, 2, 7, 12)
    positions = torch.randint(0, 1000, (2, 2, 7, 3))
    expected = backend.rotate_keys(keys, positions)
    backend.rope_chunk_elements = 1
    actual = backend.rotate_keys(keys, positions)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
    restored = backend.rotate_keys(actual, positions, inverse=True)
    torch.testing.assert_close(restored, keys, atol=1e-6, rtol=1e-6)


def test_rotations_match_official_qwen_mrope(backend):
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
        apply_multimodal_rotary_pos_emb,
    )

    keys = torch.randn(2, 2, 5, 12)
    positions = torch.randint(0, 30, (5, 3))
    pos = positions.T[:, None]
    cos, sin = backend.model.model.language_model.rotary_emb(keys[0], pos)
    query = torch.randn(1, 4, 5, 12)  # GQA: query heads differ from KV heads.
    _, expected = apply_multimodal_rotary_pos_emb(
        query, keys[0][None], cos, sin, backend.mrope_section,
    )
    actual = backend.rotate_keys(keys, positions[None, None].expand(2, 2, -1, -1))
    torch.testing.assert_close(actual[0], expected[0])


def test_bfloat16_cache_reconstruction_does_not_accumulate_drift(backend):
    keys = torch.randn(2, 2, 7, 12).to(torch.bfloat16)
    positions = torch.randint(0, 1000, (2, 2, 7, 3))
    cached = backend.rotate_keys(keys, positions)
    persistent_raw = backend.rotate_keys(cached, positions, inverse=True)
    reconstruction = backend.rotate_keys(persistent_raw, positions)
    # A BF16 de-rotation/re-rotation can round by about one quantization step.
    torch.testing.assert_close(reconstruction.float(), cached.float(), atol=0.02, rtol=0.01)
    # Persistent keys are never re-extracted from a materialized cache, so this
    # small initial reconstruction error does not accumulate across readouts.
    original_raw = persistent_raw.clone()
    for _ in range(10):
        torch.testing.assert_close(backend.rotate_keys(persistent_raw, positions), reconstruction,
                                   atol=0, rtol=0)
    torch.testing.assert_close(persistent_raw, original_raw, atol=0, rtol=0)


def test_chunked_text_logits_equal_full_forward(backend):
    ids = torch.tensor([[2, 3, 4, 5, 6, 7]])
    pos = backend._text_positions(6, 0, backend.device)
    whole = backend._forward(ids, pos)
    first = backend._forward(ids[:, :3], pos[:3])
    second = backend._forward(ids[:, 3:], pos[3:], first.past_key_values)
    torch.testing.assert_close(second.logits, whole.logits[:, 3:], atol=2e-6, rtol=1e-5)


def test_frame_ingestion_collects_only_causal_visual_observations(backend, frame):
    memory = memory_for(backend)
    cursor = backend.start()
    backend.ingest(frame, memory, cursor)
    # Sequence: vision_start, four image tokens, vision_end, newline.
    assert memory.num_near == 7
    assert memory.history_count.tolist() == [4, 3, 2, 1, 0, 0, 0]
    assert memory.history_sum.shape == (7, 4)
    assert torch.all(memory.history_sum[4:] == 0)
    first_count = memory.history_count.clone()
    backend.ingest(frame, memory, cursor)
    torch.testing.assert_close(memory.history_count[:7], first_count + 4)
    assert torch.isfinite(memory.history_sum).all()


def test_real_vision_split_prefill_matches_one_pass(backend, frame):
    memory = memory_for(backend)
    cursor = backend.start()
    prefix_position = cursor.next_position
    backend.ingest(frame, memory, cursor)
    suffix = torch.tensor([[12, 13]])
    suffix_pos = backend._text_positions(2, cursor.next_position, backend.device)
    cached_out = backend._forward(suffix, suffix_pos, backend.build_cache(memory, cursor))

    prefix = backend._tokenize(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        "<|im_start|>user\nWatch the following video frames in order.\n"
    )
    with Image.open(frame) as image:
        img = backend.processor(text=["unused"], images=[image], return_tensors="pt")
    img_pos, _ = backend.model.model.get_rope_index(img["input_ids"], img["image_grid_thw"])
    full_pos = torch.cat((
        backend._text_positions(prefix.shape[1], 0, backend.device),
        img_pos[:, 0].T + prefix_position, suffix_pos,
    ))
    full_ids = torch.cat((prefix, img["input_ids"], suffix), dim=1)
    full_out = backend._forward(
        full_ids, full_pos, pixel_values=img["pixel_values"], image_grid_thw=img["image_grid_thw"],
    )
    torch.testing.assert_close(cached_out.logits, full_out.logits[:, -2:], atol=2e-6, rtol=1e-5)


def test_sliding_window_keeps_logical_positions_and_is_question_independent(backend, frame):
    memory = memory_for(backend, near=3, prototypes=0)
    cursor = backend.start()
    for _ in range(3):
        backend.ingest(frame, memory, cursor)
        memory.compress()
    assert memory.num_near == 3
    assert memory.num_prototypes == 0
    assert cursor.next_position > memory.num_near + memory.num_prototypes
    before = {name: getattr(memory, name).clone() for name in memory._tensor_names}
    cursor_before = cursor.clone()
    answer = backend.evaluate_question(memory, cursor, "First color?", "red", max_new_tokens=2)
    assert isinstance(answer["nll"], float)
    assert torch.isfinite(torch.tensor(answer["nll"]))
    assert len(answer["generated_ids"]) <= 2
    for name, tensor in before.items():
        torch.testing.assert_close(getattr(memory, name), tensor)
    assert cursor.next_position == cursor_before.next_position
    torch.testing.assert_close(cursor.prefix_keys, cursor_before.prefix_keys)
    second = backend.evaluate_question(memory, cursor, "First color?", "red", max_new_tokens=0)
    assert second["nll"] == pytest.approx(answer["nll"], abs=1e-7)


def test_teacher_nll_scores_answer_tokens_only(backend):
    memory = memory_for(backend)
    cursor = backend.start()
    result = backend.evaluate_question(memory, cursor, "Color?", "red", max_new_tokens=0)
    prompt = backend._tokenize("\nColor?<|im_end|>\n<|im_start|>assistant\n")
    answer = backend._tokenize("red")
    ids = torch.cat((prompt, answer), 1)
    pos = backend._text_positions(ids.shape[1], cursor.next_position, backend.device)
    out = backend._forward(ids, pos, backend.build_cache(memory, cursor))
    manual = F.cross_entropy(out.logits[0, prompt.shape[1] - 1:-1].float(), answer[0])
    assert result["nll"] == pytest.approx(float(manual), abs=1e-7)
    assert result["prediction"] == ""


def test_rejects_invalid_head_selection(backend):
    with pytest.raises(ValueError, match="Indices"):
        QwenBackend(backend.model, backend.processor, selected_heads=[4])


def test_evaluate_question_separates_ttft_e2e_and_nll_timing(backend, frame):
    memory = memory_for(backend, near=3, prototypes=0)
    cursor = backend.start()
    for _ in range(3):
        backend.ingest(frame, memory, cursor)
        memory.compress()

    with_answer = backend.evaluate_question(
        memory, cursor, "Color?", "red", max_new_tokens=3, include_timing=True
    )
    assert with_answer["query_cache_build_seconds"] > 0.0
    assert with_answer["prompt_prefill_seconds"] > 0.0
    assert with_answer["ttft_seconds"] >= with_answer["query_cache_build_seconds"]
    assert with_answer["e2e_latency_seconds"] >= with_answer["ttft_seconds"]
    assert with_answer["decode_seconds"] == pytest.approx(
        with_answer["e2e_latency_seconds"] - with_answer["ttft_seconds"], abs=1e-9
    )
    assert with_answer["nll_eval_seconds"] > 0.0
    assert with_answer["generated_tokens"] == len(with_answer["generated_ids"])

    without_answer = backend.evaluate_question(
        memory, cursor, "Color?", None, max_new_tokens=3, include_timing=True
    )
    assert without_answer["prediction"] == with_answer["prediction"]
    assert without_answer["generated_ids"] == with_answer["generated_ids"]
    assert without_answer["nll"] is None
    assert without_answer["nll_eval_seconds"] == 0.0
    assert without_answer["ttft_seconds"] > 0.0
    assert without_answer["e2e_latency_seconds"] >= without_answer["ttft_seconds"]

    nll_only = backend.evaluate_question(
        memory, cursor, "Color?", "red", max_new_tokens=0, include_timing=True
    )
    assert nll_only["nll"] == pytest.approx(with_answer["nll"], abs=1e-7)
    assert nll_only["ttft_seconds"] == 0.0
    assert nll_only["e2e_latency_seconds"] == 0.0
    assert nll_only["nll_eval_seconds"] > 0.0
