"""CPU parity, invariant, and end-to-end tests for (LLaVA-OneVision-7B ProtoKV)."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from transformers import (
    LlavaOnevisionConfig,
    LlavaOnevisionForConditionalGeneration,
    Qwen2Config,
    SiglipVisionConfig,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_llava as runner

from attention_prototype.delayed_query_eval import map_checkpoints_to_units
from attention_prototype.llava_ov_backend import (
    LlavaOnevisionVideoBackend,
    normalized_spatial_grid,
)
from attention_prototype.memory import MemoryConfig, MemoryState
from attention_prototype.protokv import ProtoKVConfig, ProtoKVMemory
from attention_prototype.protokv_diagnostics import (
    InstrumentedProtoKVMemory,
    evaluate_question_diagnosed,
)
from attention_prototype.runtime import state_digest

VIDEO_TOKEN = "<video>"
VIDEO_TOKEN_ID = 201
EOS_TOKEN_ID = 2


class TinyLlavaTokenizer:
    """Deterministic lightweight tokenizer supporting <video> and ChatML markers."""

    eos_token_id = EOS_TOKEN_ID

    def __init__(self) -> None:
        self._special = {
            "<|im_start|>": 10,
            "<|im_end|>": 11,
            VIDEO_TOKEN: VIDEO_TOKEN_ID,
        }

    def _encode_one(self, text: str) -> list[int]:
        ids: list[int] = []
        i = 0
        while i < len(text):
            matched = False
            for tok, tid in self._special.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    matched = True
                    break
            if not matched:
                ids.append(20 + (ord(text[i]) % 170))
                i += 1
        return ids

    def __call__(self, text, add_special_tokens: bool = False, return_tensors: str = "pt"):
        del add_special_tokens
        if isinstance(text, str):
            encoded = [self._encode_one(text)]
        else:
            encoded = [self._encode_one(t) for t in text]
        max_len = max(len(row) for row in encoded)
        padded = [row + [0] * (max_len - len(row)) for row in encoded]
        tensor = torch.tensor(padded, dtype=torch.long)
        return {"input_ids": tensor if return_tensors == "pt" else padded}

    def decode(self, ids, skip_special_tokens: bool = True) -> str:
        chars = []
        for tid in ids:
            if skip_special_tokens and tid in (0, EOS_TOKEN_ID, 10, 11, VIDEO_TOKEN_ID):
                continue
            chars.append("ABCD"[int(tid) % 4])
        return "".join(chars)


class TinyLlavaVideoProcessor:
    """Resize RGB PIL frames to exact tiny SigLIP square tensor [1, T, 3, H, W]."""

    def __init__(self, image_size: int = 28) -> None:
        self.image_size = image_size

    def __call__(self, frames, return_tensors: str = "pt"):
        arrs = []
        for frame in frames:
            resized = frame.convert("RGB").resize((self.image_size, self.image_size), Image.BICUBIC)
            arr = np.asarray(resized, dtype=np.float32) / 255.0
            arr = (arr - 0.5) / 0.5
            arrs.append(np.transpose(arr, (2, 0, 1)))
        tensor = torch.from_numpy(np.stack(arrs, axis=0)).unsqueeze(0)  # [1, T, 3, H, W]
        return {"pixel_values_videos": tensor if return_tensors == "pt" else tensor.numpy()}


class TinyLlavaProcessor:
    video_token = VIDEO_TOKEN

    def __init__(self, image_size: int = 28) -> None:
        self.tokenizer = TinyLlavaTokenizer()
        self.video_processor = TinyLlavaVideoProcessor(image_size=image_size)

    def apply_chat_template(self, messages, tokenize: bool = False, add_generation_prompt: bool = False):
        del tokenize
        parts = []
        for msg in messages:
            parts.append(f"<|im_start|>{msg['role']} ")
            for item in msg["content"]:
                if item["type"] == "video":
                    parts.append(VIDEO_TOKEN)
                elif item["type"] == "text":
                    parts.append(f"\n{item['text']}")
            parts.append("<|im_end|>")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)


@pytest.fixture
def tiny_llava_backend() -> LlavaOnevisionVideoBackend:
    torch.manual_seed(0)
    # image_size=28, patch_size=7 -> 4x4 patches -> ceil(4/2)=2 -> 2x2 = 4 tokens/frame
    vcfg = SiglipVisionConfig(
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        image_size=28,
        patch_size=7,
    )
    tcfg = Qwen2Config(
        vocab_size=256,
        hidden_size=24,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
        eos_token_id=EOS_TOKEN_ID,
    )
    cfg = LlavaOnevisionConfig(
        vision_config=vcfg,
        text_config=tcfg,
        image_token_index=200,
        video_token_index=VIDEO_TOKEN_ID,
        vision_feature_layer=-1,
        vision_feature_select_strategy="full",
    )
    model = LlavaOnevisionForConditionalGeneration(cfg).eval()
    model.generation_config.eos_token_id = EOS_TOKEN_ID
    model.generation_config.pad_token_id = EOS_TOKEN_ID
    return LlavaOnevisionVideoBackend(model, TinyLlavaProcessor(image_size=28))


@pytest.fixture
def sample_frames(tmp_path: Path) -> list[Path]:
    paths = []
    for idx in range(6):
        arr = np.random.default_rng(100 + idx).integers(0, 256, (32, 40, 3), dtype=np.uint8)
        p = tmp_path / f"frame_{idx:03d}.png"
        Image.fromarray(arr).save(p)
        paths.append(p)
    return paths


class FixedBiasMemory:
    def __init__(self, keys, values, positions, bias):
        self.keys, self.values, self.positions, self.bias = keys, values, positions, bias

    def materialize_raw(self):
        return self.keys, self.values, self.positions

    def materialize_with_bias(self):
        return self.keys, self.values, self.positions, self.bias


def test_1d_rope_roundtrip_and_chunked_parity(tiny_llava_backend):
    backend = tiny_llava_backend
    torch.manual_seed(7)
    keys = torch.randn(backend.num_layers, backend.num_kv_heads, 12, backend.head_dim)
    positions = backend._text_positions(12, 17, backend.device)[None, None].expand(
        backend.num_layers, backend.num_kv_heads, 12, 3,
    ).clone()
    rotated = backend.rotate_keys(keys, positions, inverse=False)
    recovered = backend.rotate_keys(rotated, positions, inverse=True)
    torch.testing.assert_close(recovered, keys, atol=1e-5, rtol=1e-5)

    # Chunked per-layer rotation must match unchunked exactly.
    backend.rope_chunk_elements = 1
    rotated_chunked = backend.rotate_keys(keys, positions, inverse=False)
    torch.testing.assert_close(rotated_chunked, rotated, atol=0.0, rtol=0.0)


def test_siglip_384_14_grid_is_exact_14x14_196_tokens_and_spatial_matches_protokv():
    # Paper Appendix C.2 geometry: SigLIP 384/14 -> 27x27 -> ceil(27/2)=14 -> 14x14 = 196 tokens/frame.
    patches_hw = 384 // 14
    pooled_hw = math.ceil(patches_hw / 2)
    assert (pooled_hw, pooled_hw) == (14, 14)
    assert pooled_hw * pooled_hw == 196

    grid = normalized_spatial_grid(14, 14)
    assert grid.shape == (196, 2)
    assert grid.min().item() == 0.0 and grid.max().item() == 1.0
    torch.testing.assert_close(grid[0], torch.tensor([0.0, 0.0]))
    torch.testing.assert_close(grid[13], torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(grid[13 * 14], torch.tensor([0.0, 1.0]))
    torch.testing.assert_close(grid[195], torch.tensor([1.0, 1.0]))

    # Verify positions=[pos_1d, row, col] yields identical (x, y) inside unmodified ProtoKVMemory.append().
    rows = torch.arange(14)[:, None].expand(14, 14).reshape(-1)
    cols = torch.arange(14)[None, :].expand(14, 14).reshape(-1)
    pos = torch.stack((torch.arange(10, 10 + 196), rows, cols), dim=-1)
    xy_from_pos = pos[:, [2, 1]].float()
    xy_from_pos = (xy_from_pos - xy_from_pos.amin(0)) / (xy_from_pos.amax(0) - xy_from_pos.amin(0)).clamp_min(1)
    torch.testing.assert_close(xy_from_pos, grid, atol=0.0, rtol=0.0)


def test_full_kv_streamed_matches_stock_hf_forward_and_generate(tiny_llava_backend, sample_frames):
    backend = tiny_llava_backend
    timestamps = [i * 2.0 for i in range(4)]
    report = backend.verify_full_kv_parity(
        sample_frames[:4], timestamps, "Which option?", max_new_tokens=6,
    )
    assert report["num_frames"] == 4
    assert report["tokens_per_frame"] == 4
    assert report["total_visual_tokens"] == 16
    assert report["max_kv_diff"] < 1e-5
    assert report["max_last_logits_diff"] < 1e-5
    assert report["generated_ids_exact_match"] is True
    assert report["streamed_prediction"] == report["hf_prediction"]

    # Chunked video preprocessing must be bit-identical to unchunked preprocessing.
    p_full = backend.prepare_video(sample_frames, [i * 2.0 for i in range(6)], preprocess_chunk_size=64)
    p_chunk = backend.prepare_video(sample_frames, [i * 2.0 for i in range(6)], preprocess_chunk_size=2)
    assert p_full.metadata["pixel_values_sha256"] == p_chunk.metadata["pixel_values_sha256"]
    assert p_full.metadata["input_ids_sha256"] == p_chunk.metadata["input_ids_sha256"]
    assert p_full.metadata["position_ids_sha256"] == p_chunk.metadata["position_ids_sha256"]
    torch.testing.assert_close(p_full.pixels, p_chunk.pixels, atol=0.0, rtol=0.0)


def test_swa_truncation_and_protokv_capacity_bound_and_zero_query_mutation(tiny_llava_backend, sample_frames):
    backend = tiny_llava_backend
    prepared = backend.prepare_video(sample_frames, [i * 2.0 for i in range(6)], sample_fps=0.5)

    # SWA near-only budget = 8 tokens (out of 24 visual tokens).
    swa_cursor = backend.start_video(prepared)
    swa_prefix_before = swa_cursor.prefix_keys.clone()
    swa_mem = MemoryState(
        MemoryConfig(near_tokens=8, prototypes=0),
        backend.num_layers, backend.num_kv_heads, backend.head_dim, feature_dim=0,
    )
    for u in range(prepared.units):
        backend.ingest_unit(prepared, u, swa_mem, swa_cursor)
        swa_mem.compress()
    assert swa_mem.num_near == 8
    assert swa_mem.dropped_tokens == 16
    torch.testing.assert_close(swa_cursor.prefix_keys, swa_prefix_before, atol=0.0, rtol=0.0)

    # Unmodified ProtoKVMemory with exact budget = near(4) + K(2)*S(2) = 8 tokens.
    pkv_cfg = ProtoKVConfig(
        near_tokens=4, prototypes=2, pseudo_tokens=2,
        subspaces=3, codewords=2, beam_size=4,
        warmup_residuals=2, reservoir_size=4,
        kmeans_epochs=1, kmeans_batch_size=2,
        maintenance_unit="step", reseed_on_merge=False,
        ingest_mode="protokv", mass_bias_mode="log_mass",
        anchor_mode="latest_absorbed",
    )
    assert pkv_cfg.context_tokens == 8
    pkv_cursor = backend.start_video(prepared)
    pkv_mem = InstrumentedProtoKVMemory(
        pkv_cfg, backend.num_layers, backend.num_kv_heads, backend.head_dim,
    )
    for u in range(prepared.units):
        backend.ingest_unit(prepared, u, pkv_mem, pkv_cursor)
        pkv_mem.compress()
    assert pkv_mem.current_step == prepared.units
    assert pkv_mem.num_near == 4
    raw_k, _, _, bias = pkv_mem.materialize_with_bias()
    assert raw_k.shape[2] == pkv_cfg.context_tokens == 8
    assert (pkv_mem.mass > 0).any()

    # Read-only query invariance: evaluate_question + evaluate_question_diagnosed (+ alt overrides).
    digest_before = state_digest(pkv_mem)
    stats_before = pkv_mem.stats()
    tensors_before = {k: v.clone() for k, v in pkv_mem.persistent_tensors().items()}
    next_pos_before = pkv_cursor.next_position

    r1 = backend.evaluate_question(pkv_mem, pkv_cursor, "What happened?", answer="A", max_new_tokens=3)
    r2 = evaluate_question_diagnosed(
        backend, pkv_mem, pkv_cursor, "What happened?",
        answer="A", choices=["A", "B", "C", "D"], max_new_tokens=3,
        mass_bias_mode_override="split_log_mass", capture_attention=True,
    )
    r3 = evaluate_question_diagnosed(
        backend, pkv_mem, pkv_cursor, "What happened?",
        answer="A", choices=["A", "B", "C", "D"], max_new_tokens=3,
        mass_bias_mode_override="zero", capture_attention=True,
    )
    assert math.isfinite(r1["nll"]) and math.isfinite(r2["nll"]) and math.isfinite(r3["nll"])
    assert r2["attention_diagnostics"] is not None
    assert state_digest(pkv_mem) == digest_before
    assert pkv_mem.stats() == stats_before
    assert pkv_cursor.next_position == next_pos_before
    for k, expected in tensors_before.items():
        torch.testing.assert_close(getattr(pkv_mem, k), expected, atol=0.0, rtol=0.0)
    assert all(not layer.self_attn._forward_pre_hooks for layer in backend.model.model.language_model.layers)


def test_mass_bias_matches_duplication_gqa_causality_override_and_hook_cleanup(
    tiny_llava_backend, sample_frames, monkeypatch,
):
    backend = tiny_llava_backend
    prepared = backend.prepare_video(sample_frames[:2], [0.0, 2.0])
    cursor = backend.start_video(prepared)
    shape = (backend.num_layers, backend.num_kv_heads, 2)
    pos = backend._text_positions(2, cursor.next_position, backend.device)[None, None].expand(*shape, 3).clone()
    keys = torch.randn(*shape, backend.head_dim) / 10.0
    vals = torch.randn(*shape, backend.head_dim) / 10.0
    bias = torch.zeros(shape)
    bias[:, :, 0] = math.log(3.0)
    weighted_mem = FixedBiasMemory(keys, vals, pos, bias)
    rep = torch.tensor([0, 0, 0, 1])
    dup_mem = FixedBiasMemory(keys[:, :, rep], vals[:, :, rep], pos[:, :, rep], torch.zeros(2, 2, 4))

    q_ids = torch.tensor([[30, 31]])
    q_pos = backend._text_positions(2, cursor.next_position + 2, backend.device)
    out_w = backend._forward(q_ids, q_pos, backend.build_cache(weighted_mem, cursor), output_attentions=True)
    out_d = backend._forward(q_ids, q_pos, backend.build_cache(dup_mem, cursor), output_attentions=True)
    torch.testing.assert_close(out_w.logits, out_d.logits, atol=5e-6, rtol=2e-5)
    first = cursor.prefix_keys.shape[2]
    for layer_idx in range(backend.num_layers):
        torch.testing.assert_close(
            out_w.attentions[layer_idx][..., first],
            out_d.attentions[layer_idx][..., first:first + 3].sum(-1),
            atol=1e-6, rtol=1e-5,
        )

    # Zero-query GQA routing & causality check.
    for layer in backend.model.model.language_model.layers:
        layer.self_attn.q_proj.weight.data.zero_()
        if layer.self_attn.q_proj.bias is not None:
            layer.self_attn.q_proj.bias.data.zero_()
    b3 = torch.tensor([
        [[math.log(2.0), 0.0, -math.inf], [0.0, math.log(4.0), -math.inf]],
        [[math.log(8.0), 0.0, -math.inf], [0.0, math.log(16.0), -math.inf]],
    ])
    pos3 = backend._text_positions(3, cursor.next_position, backend.device)[None, None].expand(2, 2, 3, 3).clone()
    mem3 = FixedBiasMemory(torch.randn(2, 2, 3, backend.head_dim) / 10, torch.randn(2, 2, 3, backend.head_dim) / 10, pos3, b3)
    cache3 = backend.build_cache(mem3, cursor)
    past = cache3.get_seq_length()
    out3 = backend._forward(torch.tensor([[30, 31]]), backend._text_positions(2, cursor.next_position + 3, backend.device), cache3, output_attentions=True)
    for l_idx, attn in enumerate(out3.attentions):
        for qh in range(backend.num_query_heads):
            kvh = qh // (backend.num_query_heads // backend.num_kv_heads)
            ratio = math.exp(float(b3[l_idx, kvh, 0] - b3[l_idx, kvh, 1]))
            w = attn[0, qh, 0]
            assert float(w[first] / w[first + 1]) == pytest.approx(ratio, rel=2e-5)
            assert w[first + 2] == 0.0  # Inactive slot masked
            assert w[past + 1] == 0.0   # Strictly causal
            torch.testing.assert_close(w[0], w[past], atol=0.0, rtol=0.0)

    # Verify Table 2 mass_bias_override='zero' zeros active Far slots while keeping inactive slots -inf.
    cfg = ProtoKVConfig(
        near_tokens=2, prototypes=3, pseudo_tokens=2,
        subspaces=3, codewords=2, beam_size=4,
        warmup_residuals=2, reservoir_size=4,
        kmeans_epochs=1, kmeans_batch_size=2,
        maintenance_unit="step", reseed_on_merge=False,
    )
    pmem = ProtoKVMemory(cfg, backend.num_layers, backend.num_kv_heads, backend.head_dim)
    pcur = backend.start_video(prepared)
    backend.ingest_unit(prepared, 0, pmem, pcur)
    pmem.compress()  # 4 tokens ingested -> 2 evicted -> only 2 of 3 prototypes active!
    assert (pmem.mass > 0).any() and (pmem.mass == 0).any()
    backend.mass_bias_override = "zero"
    zcache = backend.build_cache(pmem, pcur)
    zbias = getattr(zcache, backend._BIAS_ATTRIBUTE)
    far_start = pcur.prefix_keys.shape[2] + pmem.num_near
    far_bias = zbias[:, :, far_start:].reshape(pmem.banks, cfg.prototypes, cfg.pseudo_tokens)
    active_mask = pmem.mass > 0
    assert (far_bias[active_mask] == 0.0).all()
    assert torch.isneginf(far_bias[~active_mask]).all()
    backend.mass_bias_override = None

    # Hooks must be cleaned up even when forward raises.
    def boom(**kwargs):
        raise RuntimeError("injected forward failure")

    with monkeypatch.context() as patch:
        patch.setattr(backend.model, "forward", boom)
        with pytest.raises(RuntimeError, match="injected forward failure"):
            backend._forward(torch.tensor([[30]]), backend._text_positions(1, cursor.next_position + 3, backend.device), cache3)
    assert all(not layer.self_attn._forward_pre_hooks for layer in backend.model.model.language_model.layers)


def test_zero_future_leak_and_timestamp_validation(tiny_llava_backend, sample_frames):
    backend = tiny_llava_backend
    with pytest.raises(ValueError, match="strictly increasing"):
        backend.prepare_video(sample_frames[:3], [0.0, 2.0, 2.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        backend.prepare_video(sample_frames[:3], [0.0, 4.0, 2.0])

    prepared = backend.prepare_video(sample_frames, [0.0, 2.0, 4.0, 6.0, 8.0, 10.0], sample_fps=0.5)
    questions = [
        {"sample_id": "q1", "t0_seconds": 3.5, "delays_seconds": [0.0, 4.0]},
        {"sample_id": "q2", "t0_seconds": 6.0, "delays_seconds": [0.0, 4.0]},
    ]
    schedule, unit_end_times = map_checkpoints_to_units(
        prepared, questions, temporal_patch_size=1, only_zero_delay=False,
    )
    assert unit_end_times == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    for unit_idx, items in schedule.items():
        for _, _, tq in items:
            assert unit_end_times[unit_idx] <= tq + 1e-6


def test_runner_configs_and_end_to_end_aggregation_and_pngs(tiny_llava_backend, tmp_path):
    # Check exact Paper budgets on real runner configs.
    ovo_cfg = runner.build_protokv_config("ovo_59q", "protokv_full")
    assert (ovo_cfg.near_tokens, ovo_cfg.prototypes, ovo_cfg.pseudo_tokens, ovo_cfg.context_tokens) == (1000, 375, 8, 4000)
    rvs_cfg = runner.build_protokv_config("rvs_ego_36q", "protokv_full")
    assert (rvs_cfg.near_tokens, rvs_cfg.prototypes, rvs_cfg.pseudo_tokens, rvs_cfg.context_tokens) == (6000, 2250, 8, 24000)
    assert runner.build_protokv_config("rvs_ego_36q", "no_residual").residual_mode == "zero"
    assert runner.build_protokv_config("rvs_ego_36q", "no_continuity").spatial_weight == 0.0
    assert runner.ARM_SPECS["no_mass_bias"]["mass_bias_override"] == "zero"

    # Build a synthetic 2-video frame_dir manifest and run ALL Table 2 arms on tiny CPU model.
    episodes = []
    for v_idx in range(2):
        fdir = tmp_path / f"vid_{v_idx}"
        fdir.mkdir()
        names = []
        ts = []
        for f_i in range(6):
            arr = np.random.default_rng(v_idx * 50 + f_i).integers(0, 256, (32, 32, 3), dtype=np.uint8)
            fname = f"f_{f_i:03d}.png"
            Image.fromarray(arr).save(fdir / fname)
            names.append(fname)
            ts.append(float(f_i * 2.0))
        episodes.append({
            "dataset": "rvs_ego",
            "video_id": f"vid_{v_idx}",
            "source": {"type": "frame_dir", "path": str(fdir), "frames": names, "timestamps": ts},
            "questions": [
                {
                    "sample_id": f"s_{v_idx}_0",
                    "task": "Order Judging(Y/N)",
                    "question_type_group": "binary",
                    "t0_seconds": 4.0,
                    "delays_seconds": [0.0, 6.0],
                    "question": "Did A happen before B?",
                    "prompt": "Did A happen before B? Answer Yes or No.",
                    "answer": "Yes",
                    "choices": ["Yes", "No"],
                    "scoring": "binary_yes_no",
                    "max_new_tokens": 4,
                },
            ],
        })

    manifest_path = tmp_path / "manifest_rvs.json"
    manifest_path.write_text(json.dumps({"episodes": episodes}), encoding="utf-8")

    small_pkv_cfg = ProtoKVConfig(
        near_tokens=4, prototypes=2, pseudo_tokens=2,
        subspaces=3, codewords=2, beam_size=4,
        warmup_residuals=2, reservoir_size=4,
        kmeans_epochs=1, kmeans_batch_size=2,
        maintenance_unit="step", reseed_on_merge=False,
        ingest_mode="protokv", mass_bias_mode="log_mass",
        anchor_mode="latest_absorbed",
    )
    model_cfg = runner.build_model_config("rvs_ego_36q", device="cpu", dtype="float32", max_new_tokens=4)
    out_dir = tmp_path / "out"

    for arm in ("swa", "protokv_full", "no_residual", "no_mass_bias", "no_continuity", "full_t0"):
        mem_cfg = ProtoKVConfig(**{**small_pkv_cfg.__dict__, **runner.ARM_SPECS[arm]["memory_overrides"]})
        arm_dir = out_dir / "raw" / "rvs_ego_36q" / arm
        arm_dir.mkdir(parents=True, exist_ok=True)
        for ep in episodes:
            res = runner.run_llava_video_eval(
                tiny_llava_backend,
                ep,
                model_cfg,
                mem_cfg,
                arm,
                benchmark="rvs_ego_36q",
                fps=0.5,
                raw_token_cap=1000,
                capture_attention=True,
                max_new_tokens_override=4,
            )
            (arm_dir / f"{ep['video_id']}.json").write_text(json.dumps(res), encoding="utf-8")

    summary = runner.aggregate_study(
        out_dir,
        benchmarks=["rvs_ego_36q"],
        manifests={"rvs_ego_36q": manifest_path},
        n_boot=200,
        n_perm=200,
    )
    b_sum = summary["benchmarks"]["rvs_ego_36q"]
    assert b_sum["input_hash_audit"]["all_match"] is True
    assert b_sum["input_hash_audit"]["checked_videos"] == 2
    for arm in ("swa", "protokv_full", "protokv_full_split_log_mass", "protokv_full_zero",
                "no_residual", "no_mass_bias", "no_continuity"):
        assert arm in b_sum["by_mode"]
        for dk in ("0", "6"):
            assert b_sum["coverage_audit"][arm][dk]["missing_sample_ids"] == []
            assert b_sum["coverage_audit"][arm][dk]["duplicate_sample_ids"] == 0
    assert "full_t0" in b_sum["by_mode"]
    assert (out_dir / "figures" / "fig_llava_ov_summary_table.png").stat().st_size > 1000
    assert (out_dir / "figures" / "fig_llava_ov_delay_sweep.png").stat().st_size > 1000
    assert (out_dir / "records.jsonl").exists()
    assert (out_dir / "provenance.json").exists()


def test_incremental_pq_decode_cache_is_bit_identical_to_unmodified_protokv(tiny_llava_backend, sample_frames):
    backend = tiny_llava_backend
    cfg = ProtoKVConfig(
        near_tokens=4, prototypes=6, pseudo_tokens=2,
        subspaces=3, codewords=2, beam_size=4,
        warmup_residuals=4, reservoir_size=8,
        kmeans_epochs=1, kmeans_batch_size=2,
        maintenance_unit="step", reseed_on_merge=False,
        idle_threshold=6, decay_rate=0.2,
        merge_key_threshold=0.05, merge_value_threshold=0.05,
    )
    mem = InstrumentedProtoKVMemory(cfg, backend.num_layers, backend.num_kv_heads, backend.head_dim)
    long_frames = sample_frames * 4
    prepared = backend.prepare_video(long_frames, [i * 2.0 for i in range(len(long_frames))], sample_fps=0.5)
    cursor = backend.start_video(prepared)
    for step in range(prepared.units):
        backend.ingest_unit(prepared, step, mem, cursor)
        mem.compress()
        cached = backend._materialize_protokv_with_bias(mem)
        exact = mem.materialize_with_bias()
        for c_t, e_t in zip(cached, exact):
            torch.testing.assert_close(c_t, e_t, atol=0.0, rtol=0.0)
    assert bool(mem.codebooks_ready.all().item())
    assert mem.absorbed_visual_tokens > 40
