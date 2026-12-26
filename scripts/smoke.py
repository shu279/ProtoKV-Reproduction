"""Exercise a tiny KV stream on CPU. No checkpoints, videos or network required."""

import json

import torch

from attention_prototype.protokv import ProtoKVConfig, ProtoKVMemory
from attention_prototype.runtime import state_digest


@torch.inference_mode()
def main():
    # One layer and one KV head. Use a tiny bank to force eviction in a few steps.
    config = ProtoKVConfig(
        near_tokens=2,
        prototypes=2,
        pseudo_tokens=2,
        subspaces=2,
        codewords=2,
        beam_size=4,
        warmup_residuals=4,
        reservoir_size=8,
        maintenance_unit="step",
        reseed_on_merge=False,
        anchor_mode="latest_absorbed",
        mass_bias_mode="log_mass",
    )
    state = ProtoKVMemory(config, 1, 1, 4)
    generator = torch.Generator().manual_seed(0)
    for step in range(8):
        keys = torch.randn(1, 1, 2, 4, generator=generator)
        values = torch.randn(1, 1, 2, 4, generator=generator)
        positions = torch.tensor([[step, 0, 0], [step, 0, 1]])
        state.append(keys, values, positions, torch.ones(2, dtype=torch.bool))
        state.compress()

    before = state_digest(state)
    keys, values, positions, bias = state.materialize_with_bias()
    expected = state.mass.float().log().repeat_interleave(config.pseudo_tokens, dim=-1)
    torch.testing.assert_close(bias[0, :, config.near_tokens :], expected)
    assert state_digest(state) == before, "A read changed persistent memory"
    assert keys.shape == values.shape == (1, 1, config.context_tokens, 4)
    assert positions.shape == (1, 1, config.context_tokens, 3)
    assert state.mass.sum().item() == state.absorbed_visual_tokens == 14
    assert bool(state.codebooks_ready.all())
    print(
        json.dumps(
            {
                "input_tokens": state.ingested_tokens,
                "near_tokens": state.num_near,
                "prototype_masses": state.mass[0].tolist(),
                "attention_tokens": keys.shape[2],
                "logit_bias": [round(x, 4) for x in bias.flatten().tolist()],
                "read_preserves_state": True,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
