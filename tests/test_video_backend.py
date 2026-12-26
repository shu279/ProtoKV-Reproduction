"""Native temporal video patches must agree with stock uncompressed Qwen."""
import numpy as np
import pytest
import torch
from PIL import Image
from test_qwen_backend import TinyTokenizer, backend, memory_for  # noqa: F401
from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

from attention_prototype.video_backend import QwenVideoBackend


class TinyVideoProcessor:
    tokenizer = TinyTokenizer()

    def __init__(self):
        self.images = Qwen2VLImageProcessor(patch_size=2, temporal_patch_size=2, merge_size=2,
                                          min_pixels=64, max_pixels=64)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert all(item['type'] == 'video' for msg in messages for item in msg['content'])
        return 'prefix<|vision_start|><|video_pad|><|vision_end|>'

    def __call__(self, text, videos, return_tensors, do_sample_frames, do_resize, fps):
        assert text == ['prefix<|vision_start|><|video_pad|>']
        assert do_sample_frames is False
        output = self.images(images=None, videos=videos, return_tensors=return_tensors, do_resize=do_resize)
        count = int(output['video_grid_thw'][0].prod()) // 4
        output['input_ids'] = torch.tensor([[1, 2, 50] + [53] * count])
        output['second_per_grid_ts'] = [2 / fps]
        return output


@pytest.fixture
def video_backend(backend):
    return QwenVideoBackend(backend.model, TinyVideoProcessor(), selected_layers=[0, 1], selected_heads=[0, 3])


@pytest.fixture
def frames(tmp_path):
    paths = []
    for index in range(6):
        path = tmp_path / f'{index}.png'
        Image.fromarray(np.random.default_rng(index).integers(0, 256, (8, 8, 3), dtype=np.uint8)).save(path)
        paths.append(path)
    return paths


def test_native_streamed_kv_matches_stock_video_prefill(video_backend, frames):
    backend = video_backend
    prepared = backend.prepare_video(frames, [i / 2 for i in range(6)], min_pixels=64, max_pixels=64,
                                     raw_token_cap=32, sample_fps=2.)
    ids = torch.cat([prepared.prefix_ids, prepared.visual_ids], 1)
    positions = torch.cat([prepared.prefix_positions, prepared.visual_positions])
    whole = backend._forward(ids, positions, pixel_values_videos=prepared.pixels, video_grid_thw=prepared.grid)
    cursor = backend.start_video(prepared)
    memory = memory_for(backend)
    for i in range(prepared.units):
        backend.ingest_unit(prepared, i, memory, cursor)
        memory.compress()
    assert memory.num_near == prepared.visual_ids.shape[1]
    assert cursor.next_position == int(positions.max()) + 1
    reconstructed = backend.build_cache(memory, cursor)
    for layer in range(backend.num_layers):
        for actual, expected in zip(reconstructed[layer], whole.past_key_values[layer]):
            torch.testing.assert_close(actual, expected, atol=5e-6, rtol=2e-5)
    question_ids = torch.tensor([[4, 5, 6]])
    question_pos = backend._text_positions(3, cursor.next_position, backend.device)
    actual = backend._forward(question_ids, question_pos, reconstructed)
    expected = backend._forward(question_ids, question_pos, whole.past_key_values)
    torch.testing.assert_close(actual.logits, expected.logits, atol=5e-6, rtol=2e-5)


def test_raw_cap_uses_actual_grid_and_preserves_prefix_endpoints(video_backend, frames):
    prepared = video_backend.prepare_video(frames, list(range(6)), min_pixels=64, max_pixels=64,
                                           raw_token_cap=8, sample_fps=1.)
    assert prepared.visual_ids.shape[1] == 8
    assert prepared.metadata['used_frames'] == 4
    assert prepared.metadata['selected_frame_indices'][0] == 0
    assert prepared.metadata['selected_frame_indices'][-1] == 5
    assert prepared.metadata['effective_fps'] == pytest.approx(4 / 6)
    assert prepared.units == 2


def test_odd_frame_padding_is_explicit_and_never_a_future_frame(video_backend, frames):
    prepared = video_backend.prepare_video(frames[:3], [0., .5, 1.], min_pixels=64, max_pixels=64)
    assert prepared.metadata['padding_frames'] == 1
    assert prepared.metadata['sampled_timestamps_seconds'] == [0., .5, 1.]
    assert prepared.units == 2
    with pytest.raises(ValueError, match='strictly increasing'):
        video_backend.prepare_video(frames[:3], [0., 1., .5], min_pixels=64, max_pixels=64)


def test_native_question_closes_video_and_does_not_change_default_template(video_backend, backend):
    assert video_backend.question_input_text('Question') == '<|vision_end|>Question<|im_end|>\n<|im_start|>assistant\n'
    assert backend.question_input_text('Question') == '\nQuestion<|im_end|>\n<|im_start|>assistant\n'
