"""Standalone sequential CPU reference implementation of ProtoKV v1 (arXiv:2606.26762v1).

This module is an independent, clean-room implementation of Algorithms 1--4 and
Equations (1)--(4) of ProtoKV v1 written directly from the paper specification.

STRICT INDEPENDENCE GUARANTEE:
- Does NOT import, subclass, wrap, or call any symbol from
  ``attention_prototype.protokv`` or any other module in ``attention_prototype``.
- Depends ONLY on the Python standard library and ``torch``.
- Runs sequential, transparent Python/PyTorch loops in FP32 by default so every
  intermediate state transition can be inspected and audited step by step.

All documented paper ambiguities (see ``docs/paper_alg1_4_spec_audit.md``) are
exposed as explicit configuration switches so competing hypotheses can be tested
and contrasted cleanly without editing production code.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
from torch import Tensor


_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


@dataclass(frozen=True)
class ProtoKVReferenceConfig:
    """Configuration for the standalone sequential ProtoKV v1 reference.

    Defaults match Table 5 of ProtoKV v1 (arXiv:2606.26762v1) at the 4k budget
    (``W = 1000``, ``K_max = 375``, ``S = 8``, ``W + K_max * S = 4000``).
    Ambiguity switches make every unspecified paper choice explicit.
    """

    near_tokens: int = 1000
    prototypes: int = 375
    pseudo_tokens: int = 8
    subspaces: int = 8
    codewords: int = 16
    beam_size: int = 32
    key_rate: float = 0.05
    value_rate: float = 0.05
    spatial_rate: float = 0.05
    spatial_weight: float = 0.1
    idle_weight: float = 0.01
    idle_threshold: int = 120
    decay_rate: float = 0.05
    merge_key_threshold: float = 0.20
    merge_value_threshold: float = 0.25
    warmup_residuals: int = 256
    reservoir_size: int = 512
    smoothing: float = 1e-6
    covariance_jitter: float = 1e-4
    kmeans_epochs: int = 5
    kmeans_batch_size: int = 64
    seed: int = 0
    # Explicit ambiguity switches
    mass_bias_mode: str = "log_m"        # "log_m" | "log_m_over_s" | "zero"
    merge_norm_mode: str = "raw_l2"      # "raw_l2" | "unit_l2"
    reseed_on_merge: bool = True         # True | False
    maintenance_unit: str = "token"      # "token" | "step"
    anchor_mode: str = "max_order"       # "max_order" | "latest_absorbed"
    value_update_mode: str = "ema"       # "ema" | "running_mean"
    residual_mode: str = "pq_beam"       # "pq_beam" | "zero"
    center_dtype: str = "float32"        # "float32" | "bfloat16" | "float16"

    def __post_init__(self) -> None:
        for name in (
            "prototypes", "pseudo_tokens", "subspaces", "codewords",
            "beam_size", "warmup_residuals", "reservoir_size",
            "kmeans_epochs", "kmeans_batch_size",
        ):
            val = getattr(self, name)
            if not isinstance(val, int) or val < 1:
                raise ValueError(f"{name} must be a positive integer, got {val!r}")
        if not isinstance(self.near_tokens, int) or self.near_tokens < 0:
            raise ValueError(f"near_tokens must be a nonnegative integer, got {self.near_tokens!r}")
        if self.beam_size < self.pseudo_tokens or self.codewords ** self.subspaces < self.pseudo_tokens:
            raise ValueError("beam_size and codewords**subspaces must be >= pseudo_tokens")
        if self.reservoir_size < self.warmup_residuals:
            raise ValueError("reservoir_size must be >= warmup_residuals")
        if self.idle_threshold < 0:
            raise ValueError("idle_threshold must be nonnegative")
        for name in ("key_rate", "value_rate", "spatial_rate", "decay_rate"):
            val = getattr(self, name)
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must lie in [0, 1], got {val!r}")
        for name in ("smoothing", "covariance_jitter"):
            val = getattr(self, name)
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be positive, got {val!r}")
        for name in ("spatial_weight", "idle_weight", "merge_key_threshold", "merge_value_threshold"):
            val = getattr(self, name)
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"{name} must be nonnegative, got {val!r}")
        if self.mass_bias_mode not in ("log_m", "log_m_over_s", "zero"):
            raise ValueError(
                f"mass_bias_mode must be 'log_m', 'log_m_over_s', or 'zero', got {self.mass_bias_mode!r}"
            )
        if self.merge_norm_mode not in ("raw_l2", "unit_l2"):
            raise ValueError(f"merge_norm_mode must be 'raw_l2' or 'unit_l2', got {self.merge_norm_mode!r}")
        if not isinstance(self.reseed_on_merge, bool):
            raise ValueError("reseed_on_merge must be a bool")
        if self.maintenance_unit not in ("token", "step"):
            raise ValueError("maintenance_unit must be 'token' or 'step'")
        if self.anchor_mode not in ("max_order", "latest_absorbed"):
            raise ValueError("anchor_mode must be 'max_order' or 'latest_absorbed'")
        if self.value_update_mode not in ("ema", "running_mean"):
            raise ValueError("value_update_mode must be 'ema' or 'running_mean'")
        if self.residual_mode not in ("pq_beam", "zero"):
            raise ValueError("residual_mode must be 'pq_beam' or 'zero'")
        if self.center_dtype not in _DTYPE_MAP:
            raise ValueError(f"center_dtype must be one of {tuple(_DTYPE_MAP)}, got {self.center_dtype!r}")

    @property
    def context_tokens(self) -> int:
        return self.near_tokens + self.prototypes * self.pseudo_tokens


def decode_residual_modes_reference(
    histogram: Tensor,
    codebook: Tensor,
    num_modes: int,
    beam_size: int,
    smoothing: float = 1e-6,
) -> Tensor:
    """Pure sequential implementation of Algorithm 3 (DecodeTopSResidualModes).

    Args:
        histogram: Integer count tensor of shape ``[G, C]`` for a single prototype.
        codebook: Float tensor of shape ``[G, C, d_sub]`` for a single bank.
        num_modes: Number of pseudo-token residual modes ``S`` to decode.
        beam_size: Beam width ``B`` retained at each subquantizer step.
        smoothing: Laplace smoothing constant ``epsilon`` (Equation 3).

    Returns:
        Decoded residual tensor of shape ``[S, G * d_sub]`` in float32.
    """
    if histogram.ndim != 2 or codebook.ndim != 3:
        raise ValueError("Expected histogram [G, C] and codebook [G, C, d_sub]")
    groups, codes = int(histogram.shape[0]), int(histogram.shape[1])
    if codebook.shape[0] != groups or codebook.shape[1] != codes:
        raise ValueError("Histogram and codebook (G, C) dimensions must match")
    sub_dim = int(codebook.shape[2])

    # Equation (3): smoothed per-subspace categorical log-probabilities in FP32.
    hist_f = histogram.to(dtype=torch.float32) + float(smoothing)
    probs = hist_f / hist_f.sum(dim=-1, keepdim=True)
    logp = probs.log()  # [G, C]

    # Beam entries: list of (log_score: float, tuple_of_codes: tuple[int, ...])
    # Python's list.sort is Timsort (stable), so ties break deterministically by
    # previous beam rank first, then ascending codeword index c.
    beam: list[tuple[float, tuple[int, ...]]] = [(0.0, ())]
    for g in range(groups):
        candidates: list[tuple[float, tuple[int, ...]]] = []
        row_logp = logp[g].tolist()
        for prev_score, prefix in beam:
            for c in range(codes):
                # Match FP32 addition semantics cleanly via float32 tensor scalar
                new_score = float(
                    torch.tensor(prev_score, dtype=torch.float32)
                    + torch.tensor(row_logp[c], dtype=torch.float32)
                )
                candidates.append((new_score, prefix + (c,)))
        candidates.sort(key=lambda item: item[0], reverse=True)
        keep = min(beam_size, len(candidates))
        beam = candidates[:keep]

    top_s = beam[:num_modes]
    out = torch.empty((num_modes, groups * sub_dim), dtype=torch.float32, device=codebook.device)
    cb_f = codebook.to(dtype=torch.float32)
    for s_idx, (_, code_tuple) in enumerate(top_s):
        parts = [cb_f[g, code_tuple[g]] for g in range(groups)]
        out[s_idx] = torch.cat(parts, dim=0)
    return out


def apply_rope_1d(
    x: Tensor,
    positions_1d: Tensor,
    *,
    theta: float = 10000.0,
    inverse: bool = False,
) -> Tensor:
    """Explicit 1D NeoX half-split RoPE (matching Qwen2 / LLaVA-OneVision).

    Args:
        x: Tensor of shape ``[..., T, D]`` with even head dimension ``D``.
        positions_1d: Integer positions broadcastable to ``[..., T]``.
        theta: RoPE base frequency (default 10000.0).
        inverse: If True, apply the exact inverse rotation ``R(-p)``.

    Returns:
        Rotated tensor of same shape and dtype as ``x`` (computed in FP32).
    """
    d = int(x.shape[-1])
    if d % 2 != 0:
        raise ValueError(f"RoPE requires an even head_dim, got {d}")
    half = d // 2
    x_f = x.to(dtype=torch.float32)
    pos_f = positions_1d.to(device=x.device, dtype=torch.float32)
    inv_freq = 1.0 / (float(theta) ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / float(d)))
    angles = pos_f.unsqueeze(-1) * inv_freq  # [..., T, half]
    emb = torch.cat((angles, angles), dim=-1)  # [..., T, D]
    cos = emb.cos()
    sin = emb.sin()
    rotated_half = torch.cat((-x_f[..., half:], x_f[..., :half]), dim=-1)
    if inverse:
        out = (x_f * cos - rotated_half * sin) / (cos.square() + sin.square())
    else:
        out = x_f * cos + rotated_half * sin
    return out.to(dtype=x.dtype)


def reconstruct_and_rotate_keys(
    centers_k: Tensor,
    residuals_k: Tensor,
    anchor_pos_1d: Tensor,
    *,
    rope_order: str = "after_reconstruction",
    theta: float = 10000.0,
) -> Tensor:
    """Reconstruct pseudo-keys from centers + residuals with explicit RoPE ordering.

    Args:
        centers_k: ``[B, K, D]`` pre-RoPE key centers.
        residuals_k: ``[B, K, S, D]`` decoded pre-RoPE key residuals.
        anchor_pos_1d: ``[B, K]`` integer 1D RoPE anchor positions.
        rope_order:
            - ``"after_reconstruction"`` (paper & production): ``RoPE(c_k + r_{k,s}, tau_k)``.
            - ``"before_reconstruction"`` (misordered baseline): ``RoPE(c_k, tau_k) + r_{k,s}``.
        theta: RoPE base frequency.

    Returns:
        Pseudo-keys of shape ``[B, K, S, D]`` in float32.
    """
    b, k, s, d = residuals_k.shape
    c_f = centers_k.to(dtype=torch.float32)
    r_f = residuals_k.to(dtype=torch.float32)
    pos_expanded = anchor_pos_1d[:, :, None].expand(b, k, s)
    if rope_order == "after_reconstruction":
        pseudo_pre = c_f[:, :, None, :] + r_f
        return apply_rope_1d(pseudo_pre.reshape(b, k * s, d), pos_expanded.reshape(b, k * s), theta=theta).reshape(b, k, s, d)
    if rope_order == "before_reconstruction":
        rotated_centers = apply_rope_1d(c_f, anchor_pos_1d, theta=theta)
        return rotated_centers[:, :, None, :] + r_f
    raise ValueError(f"Unsupported rope_order={rope_order!r}")


def standalone_causal_attention(
    queries: Tensor,
    near_k: Tensor,
    near_v: Tensor,
    near_pos: Tensor,
    proto_k: Tensor,
    proto_v: Tensor,
    proto_pos: Tensor,
    proto_bias: Tensor,
    query_pos: Tensor,
    *,
    apply_rope: bool = True,
    rope_theta: float = 10000.0,
    return_weights: bool = False,
) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
    """Standalone FP32 causal attention over Near exact KV + Far pseudo-tokens (Alg. 4).

    Supports GQA when ``H_q`` is an integer multiple of ``H_kv``.

    Shapes:
        queries:   ``[L, H_q, T_q, D]`` (pre-RoPE if ``apply_rope=True``)
        near_k/v:  ``[L, H_kv, T_near, D]`` (pre-RoPE keys if ``apply_rope=True``)
        near_pos:  ``[L, H_kv, T_near]`` or ``[L, H_kv, T_near, 3]`` (1D pos in col 0)
        proto_k/v: ``[L, H_kv, T_far, D]`` (pre-RoPE keys if ``apply_rope=True``)
        proto_pos: ``[L, H_kv, T_far]`` or ``[L, H_kv, T_far, 3]``
        proto_bias: ``[L, H_kv, T_far]`` additive logit bias (``-inf`` for inactive)
        query_pos: ``[T_q]`` or ``[L, H_q, T_q]`` integer 1D positions for queries.

    Returns:
        Attention output ``[L, H_q, T_q, D]`` (float32), or ``(output, diagnostics)``
        when ``return_weights=True``.
    """
    l_dim, h_q, t_q, d = queries.shape
    l_k, h_kv, t_near, d_k = near_k.shape
    t_far = int(proto_k.shape[2])
    if (l_k, d_k) != (l_dim, d) or h_q % h_kv != 0:
        raise ValueError("Incompatible layer, head, or head_dim dimensions for attention")

    def _pos1d(p: Tensor) -> Tensor:
        return p[..., 0] if p.ndim == 4 else p

    q_f = queries.to(dtype=torch.float32)
    nk_f = near_k.to(dtype=torch.float32)
    nv_f = near_v.to(dtype=torch.float32)
    pk_f = proto_k.to(dtype=torch.float32)
    pv_f = proto_v.to(dtype=torch.float32)
    pb_f = proto_bias.to(dtype=torch.float32)

    if apply_rope:
        q_pos_1d = query_pos if query_pos.ndim == 3 else query_pos[None, None, :].expand(l_dim, h_q, t_q)
        q_f = apply_rope_1d(q_f, q_pos_1d, theta=rope_theta)
        if t_near > 0:
            nk_f = apply_rope_1d(nk_f, _pos1d(near_pos), theta=rope_theta)
        if t_far > 0:
            pk_f = apply_rope_1d(pk_f, _pos1d(proto_pos), theta=rope_theta)

    # Concatenate [Near | Far] matching Algorithm 4 lines 1--13.
    all_k = torch.cat((nk_f, pk_f), dim=2)  # [L, H_kv, T_ctx, D]
    all_v = torch.cat((nv_f, pv_f), dim=2)  # [L, H_kv, T_ctx, D]
    near_bias = torch.zeros((l_dim, h_kv, t_near), dtype=torch.float32, device=queries.device)
    all_bias = torch.cat((near_bias, pb_f), dim=2)  # [L, H_kv, T_ctx]

    # Expand GQA groups if H_q > H_kv.
    repeats = h_q // h_kv
    if repeats > 1:
        all_k = all_k.repeat_interleave(repeats, dim=1)
        all_v = all_v.repeat_interleave(repeats, dim=1)
        all_bias = all_bias.repeat_interleave(repeats, dim=1)

    # Scaled dot-product logits + per-key bias (Eq. 2 / Eq. 4 / Alg. 4 line 14).
    scale = 1.0 / math.sqrt(float(d))
    logits = torch.matmul(q_f, all_k.transpose(-1, -2)) * scale  # [L, H_q, T_q, T_ctx]
    logits = logits + all_bias[:, :, None, :]

    # If all keys are masked (-inf), guard against NaN by zeroing weights.
    all_masked = torch.isneginf(logits).all(dim=-1, keepdim=True)
    safe_logits = torch.where(all_masked, torch.zeros_like(logits), logits)
    weights = torch.softmax(safe_logits, dim=-1)
    weights = torch.where(all_masked, torch.zeros_like(weights), weights)

    out = torch.matmul(weights, all_v)  # [L, H_q, T_q, D]
    if not return_weights:
        return out
    near_mass = weights[..., :t_near].sum(dim=-1) if t_near > 0 else torch.zeros((l_dim, h_q, t_q), device=queries.device)
    far_mass = weights[..., t_near:].sum(dim=-1) if t_far > 0 else torch.zeros((l_dim, h_q, t_q), device=queries.device)
    return out, {
        "logits": logits,
        "weights": weights,
        "near_attention_mass": near_mass,
        "far_attention_mass": far_mass,
    }


def synthetic_lm_logits_and_nll(
    attn_output: Tensor,
    lm_head_weight: Tensor,
    target_ids: Tensor,
) -> tuple[Tensor, Tensor]:
    """Deterministic synthetic LM logit projection and mean token NLL.

    Args:
        attn_output: Attention output ``[L, H_q, T_q, D]`` (uses final layer
            concatenated across heads: ``[T_q, H_q * D]``).
        lm_head_weight: Projection matrix ``[V, H_q * D]``.
        target_ids: Integer target token ids of shape ``[T_q]``.

    Returns:
        ``(logits [T_q, V], mean_nll scalar)`` in float32.
    """
    final_layer = attn_output[-1].to(dtype=torch.float32)  # [H_q, T_q, D]
    hidden = final_layer.permute(1, 0, 2).reshape(final_layer.shape[1], -1)  # [T_q, H_q*D]
    logits = hidden @ lm_head_weight.to(dtype=torch.float32, device=hidden.device).t()  # [T_q, V]
    log_probs = torch.log_softmax(logits, dim=-1)
    nll = -log_probs[torch.arange(target_ids.shape[0], device=hidden.device), target_ids.long()].mean()
    return logits, nll


class ProtoKVReference:
    """Standalone sequential CPU reference for ProtoKV v1 Algorithms 1--4.

    Maintains ``B = num_layers * num_kv_heads`` independent prototype banks.
    Every per-token update, assignment, maintenance pass, PQ quantization, and
    beam search is executed explicitly in simple sequential loops over banks and
    slots so every equation in the paper can be audited line-by-line.
    """

    def __init__(
        self,
        config: ProtoKVReferenceConfig,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        dtype: torch.dtype = torch.float32,
        fixed_codebooks: tuple[Tensor, Tensor] | None = None,
    ) -> None:
        if min(num_layers, num_kv_heads, head_dim) < 1 or head_dim % config.subspaces != 0:
            raise ValueError("Positive dimensions and head_dim divisible by subspaces are required")
        if not torch.empty(0, dtype=dtype).is_floating_point():
            raise TypeError("KV dtype must be floating point")

        self.config = config
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.banks = num_layers * num_kv_heads
        self.dtype = dtype
        self.device = torch.device("cpu")
        self._center_dtype = _DTYPE_MAP[config.center_dtype]

        b = self.banks
        k = config.prototypes
        g = config.subspaces
        c = config.codewords
        d_sub = head_dim // g

        # Near exact ring buffer (pre-RoPE keys, exact values, integer 3-axis positions)
        self.near_k = torch.zeros((num_layers, num_kv_heads, 0, head_dim), dtype=dtype)
        self.near_v = torch.zeros((num_layers, num_kv_heads, 0, head_dim), dtype=dtype)
        self.near_pos = torch.zeros((0, 3), dtype=torch.long)
        self.near_visual = torch.zeros((0,), dtype=torch.bool)
        self.near_spatial = torch.zeros((0, 2), dtype=torch.float32)
        self.near_source_order = torch.zeros((0,), dtype=torch.long)

        # Far prototype bank state
        self.centers_k = torch.zeros((b, k, head_dim), dtype=self._center_dtype)
        self.centers_v = torch.zeros((b, k, head_dim), dtype=self._center_dtype)
        self.masses = torch.zeros((b, k), dtype=torch.int32)
        self.spatial_mean = torch.zeros((b, k, 2), dtype=torch.float32)
        self.spatial_cov = torch.eye(2, dtype=torch.float32).expand(b, k, 2, 2).clone()
        self.last_active = torch.full((b, k), -1, dtype=torch.int32)
        self.anchors = torch.zeros((b, k, 3), dtype=torch.int32)
        self.anchor_order = torch.full((b, k), -1, dtype=torch.int32)
        self.ever_used = torch.zeros((b, k), dtype=torch.bool)
        self.generation = torch.zeros((b, k), dtype=torch.int32)

        # Residual PQ histograms and codebooks
        self.hist_k = torch.zeros((b, k, g, c), dtype=torch.int32)
        self.hist_v = torch.zeros((b, k, g, c), dtype=torch.int32)
        self.residual_count = torch.zeros((b, k), dtype=torch.int32)
        # Running empirical residual squared-norm variance tracker (diagnostic)
        self._residual_k_sq_sum = torch.zeros((b, k), dtype=torch.float32)
        self._residual_v_sq_sum = torch.zeros((b, k), dtype=torch.float32)

        self.codebooks_k = torch.zeros((b, g, c, d_sub), dtype=torch.float32)
        self.codebooks_v = torch.zeros((b, g, c, d_sub), dtype=torch.float32)
        self.codebooks_ready = torch.zeros((b,), dtype=torch.bool)

        # Per-bank warmup buffers (list of tuples: (rk [D], rv [D], slot int, gen int))
        self._warmup_buffers: list[list[tuple[Tensor, Tensor, int, int]]] = [[] for _ in range(b)]
        self.warmup_count = torch.zeros((b,), dtype=torch.long)

        if fixed_codebooks is not None:
            self.set_fixed_codebooks(fixed_codebooks[0], fixed_codebooks[1])

        # Counters & step clock
        self.current_step: int = 0
        self._last_decay_step: int = -1
        self.ingested_tokens: int = 0
        self.absorbed_visual_tokens: int = 0
        self.dropped_tokens: int = 0
        self.assignment_decisions: int = 0
        self.merges: int = 0
        self.reseeds: int = 0
        self.decays: int = 0

    def set_fixed_codebooks(self, codebooks_k: Tensor, codebooks_v: Tensor) -> None:
        """Inject fixed PQ codebooks ``[B, G, C, d_sub]`` for RNG-free deterministic comparisons."""
        expected = (self.banks, self.config.subspaces, self.config.codewords, self.head_dim // self.config.subspaces)
        if tuple(codebooks_k.shape) != expected or tuple(codebooks_v.shape) != expected:
            raise ValueError(f"Expected codebooks of shape {expected}, got {tuple(codebooks_k.shape)} and {tuple(codebooks_v.shape)}")
        self.codebooks_k = codebooks_k.detach().to(device="cpu", dtype=torch.float32).clone()
        self.codebooks_v = codebooks_v.detach().to(device="cpu", dtype=torch.float32).clone()
        self.codebooks_ready.fill_(True)

    @property
    def num_near(self) -> int:
        return int(self.near_k.shape[2])

    @property
    def residual_var(self) -> Tensor:
        """Mean per-dimension residual energy ``[B, K]`` across observed residuals."""
        denom = (self.residual_count.to(dtype=torch.float32) * float(self.head_dim)).clamp_min(1.0)
        energy = 0.5 * (self._residual_k_sq_sum + self._residual_v_sq_sum) / denom
        return torch.where(self.residual_count > 0, energy, torch.zeros_like(energy))

    def begin_frame(self, step: int) -> None:
        if not isinstance(step, int) or step < self.current_step:
            raise ValueError("Frame steps must be monotonic integers")
        self.current_step = step

    def append(
        self,
        keys: Tensor,
        values: Tensor,
        positions: Tensor,
        is_visual: Tensor,
        spatial: Tensor | None = None,
    ) -> None:
        """Append pre-RoPE KV tokens to the near exact buffer (Alg. 1 line 1)."""
        if (
            keys.ndim != 4
            or values.shape != keys.shape
            or tuple(keys.shape[:2]) != (self.num_layers, self.num_kv_heads)
            or int(keys.shape[-1]) != self.head_dim
        ):
            raise ValueError("KV must have shape [num_layers, num_kv_heads, tokens, head_dim]")
        n = int(keys.shape[2])
        if positions.shape != (n, 3) or is_visual.shape != (n,) or is_visual.dtype != torch.bool:
            raise ValueError("Expected integer positions [tokens, 3] and bool is_visual [tokens]")
        if positions.is_floating_point() or positions.is_complex():
            raise TypeError("positions must be integer")
        if not torch.isfinite(keys).all() or not torch.isfinite(values).all():
            raise ValueError("keys and values must be finite")

        mask = is_visual.detach().to(device="cpu", dtype=torch.bool)
        pos_cpu = positions.detach().to(device="cpu", dtype=torch.long)
        if spatial is None:
            sp = torch.zeros((n, 2), dtype=torch.float32)
            if mask.any():
                xy = pos_cpu[mask][:, [2, 1]].to(dtype=torch.float32)
                xy_min = xy.amin(dim=0)
                xy_span = (xy.amax(dim=0) - xy_min).clamp_min(1.0)
                sp[mask] = (xy - xy_min) / xy_span
        else:
            sp = spatial.detach().to(device="cpu", dtype=torch.float32)
        if sp.shape != (n, 2) or not torch.isfinite(sp).all() or (sp < 0.0).any() or (sp > 1.0).any():
            raise ValueError("spatial must be finite [tokens, 2] in [0, 1]")

        self.near_k = torch.cat((self.near_k, keys.detach().to(device="cpu", dtype=self.dtype)), dim=2)
        self.near_v = torch.cat((self.near_v, values.detach().to(device="cpu", dtype=self.dtype)), dim=2)
        self.near_pos = torch.cat((self.near_pos, pos_cpu), dim=0)
        self.near_visual = torch.cat((self.near_visual, mask), dim=0)
        self.near_spatial = torch.cat((self.near_spatial, sp), dim=0)
        new_orders = torch.arange(self.ingested_tokens, self.ingested_tokens + n, dtype=torch.long)
        self.near_source_order = torch.cat((self.near_source_order, new_orders), dim=0)
        self.ingested_tokens += n

    def _init_slot(
        self,
        bank: int,
        slot: int,
        k_vec: Tensor,
        v_vec: Tensor,
        spatial: Tensor,
        pos: Tensor,
        order: int,
    ) -> None:
        """Initialize an inactive or recycled slot (Alg. 1 line 5 / Alg. 2 line 17)."""
        self.centers_k[bank, slot] = k_vec.to(dtype=self._center_dtype)
        self.centers_v[bank, slot] = v_vec.to(dtype=self._center_dtype)
        self.masses[bank, slot] = 1
        self.spatial_mean[bank, slot] = spatial.to(dtype=torch.float32)
        self.spatial_cov[bank, slot] = torch.eye(2, dtype=torch.float32)
        self.last_active[bank, slot] = self.current_step
        self.anchors[bank, slot] = pos.to(dtype=torch.int32)
        self.anchor_order[bank, slot] = int(order)
        self.ever_used[bank, slot] = True
        self.generation[bank, slot] += 1
        self.hist_k[bank, slot].zero_()
        self.hist_v[bank, slot].zero_()
        self.residual_count[bank, slot] = 0
        self._residual_k_sq_sum[bank, slot] = 0.0
        self._residual_v_sq_sum[bank, slot] = 0.0

    def _mahalanobis_2d(self, spatial: Tensor, mean: Tensor, cov: Tensor) -> float:
        """Exact regularized 2D Mahalanobis distance sqrt((s-mu)^T (Sigma + jitter*I)^{-1} (s-mu))."""
        jitter = float(self.config.covariance_jitter)
        dx = float(spatial[0] - mean[0])
        dy = float(spatial[1] - mean[1])
        a = float(cov[0, 0]) + jitter
        d = float(cov[1, 1]) + jitter
        off = 0.5 * (float(cov[0, 1]) + float(cov[1, 0]))
        det = max(a * d - off * off, jitter * jitter)
        quad = (d * dx * dx + a * dy * dy - 2.0 * off * dx * dy) / det
        return math.sqrt(max(0.0, quad))

    def _assign_bank(self, bank: int, k_vec: Tensor, spatial: Tensor) -> int:
        """Continuity-weighted prototype assignment for a single bank (Eq. 1 / Alg. 1 line 7)."""
        cfg = self.config
        k_f = k_vec.to(dtype=torch.float32)
        k_norm = float(torch.linalg.vector_norm(k_f))
        best_slot = 0
        best_score = float("inf")
        for slot in range(cfg.prototypes):
            if int(self.masses[bank, slot]) <= 0:
                continue
            c_f = self.centers_k[bank, slot].to(dtype=torch.float32)
            c_norm = float(torch.linalg.vector_norm(c_f))
            denom = max(k_norm * c_norm, 1e-8)
            cos_sim = float(torch.dot(c_f, k_f)) / denom
            d_mah = self._mahalanobis_2d(spatial, self.spatial_mean[bank, slot], self.spatial_cov[bank, slot])
            is_idle = (self.current_step - int(self.last_active[bank, slot])) > cfg.idle_threshold
            idle_pen = cfg.idle_weight if is_idle else 0.0
            score = -cos_sim + cfg.spatial_weight * d_mah + idle_pen
            if score < best_score:
                best_score = score
                best_slot = slot
        return best_slot

    def _quantize_and_increment(self, bank: int, slot: int, rk: Tensor, rv: Tensor) -> None:
        """Quantize a single (r^K, r^V) pair across G subspaces and increment histograms."""
        g = self.config.subspaces
        d_sub = self.head_dim // g
        rk_parts = rk.to(dtype=torch.float32).reshape(g, d_sub)
        rv_parts = rv.to(dtype=torch.float32).reshape(g, d_sub)
        for sub in range(g):
            # Exact Euclidean squared distance argmin_c ||r_g - C_{g,c}||_2^2
            dk = (rk_parts[sub][None, :] - self.codebooks_k[bank, sub]).square().sum(dim=-1)
            ck = int(torch.argmin(dk).item())
            self.hist_k[bank, slot, sub, ck] += 1

            dv = (rv_parts[sub][None, :] - self.codebooks_v[bank, sub]).square().sum(dim=-1)
            cv = int(torch.argmin(dv).item())
            self.hist_v[bank, slot, sub, cv] += 1
        self.residual_count[bank, slot] += 1
        self._residual_k_sq_sum[bank, slot] += float(rk.to(dtype=torch.float32).square().sum().item())
        self._residual_v_sq_sum[bank, slot] += float(rv.to(dtype=torch.float32).square().sum().item())

    def _fit_codebook_single_bank(self, residuals: Tensor) -> Tensor:
        """Seeded mini-batch k-means for one bank (shape ``[N, D]`` -> ``[G, C, d_sub]``)."""
        cfg = self.config
        n_samples = int(residuals.shape[0])
        g, c = cfg.subspaces, cfg.codewords
        d_sub = self.head_dim // g
        data = residuals.to(dtype=torch.float32).reshape(n_samples, g, d_sub).transpose(0, 1)  # [G, N, d_sub]
        gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
        init_order = torch.randperm(n_samples, generator=gen)
        centers = data[:, init_order[torch.arange(c) % n_samples]].clone()  # [G, C, d_sub]
        counts = torch.zeros((g, c), dtype=torch.float32)
        for _ in range(cfg.kmeans_epochs):
            order = torch.randperm(n_samples, generator=gen)
            for start in range(0, n_samples, cfg.kmeans_batch_size):
                batch = data[:, order[start:start + cfg.kmeans_batch_size]]  # [G, B_sz, d_sub]
                for sub in range(g):
                    dists = (batch[sub][:, None, :] - centers[sub][None, :, :]).square().sum(dim=-1)
                    assigned = dists.argmin(dim=-1)  # [B_sz]
                    for code_idx in range(c):
                        sel = assigned == code_idx
                        cnt = int(sel.sum().item())
                        if cnt > 0:
                            old_cnt = float(counts[sub, code_idx].item())
                            new_cnt = old_cnt + float(cnt)
                            centers[sub, code_idx] = (
                                centers[sub, code_idx] * old_cnt + batch[sub][sel].sum(dim=0)
                            ) / new_cnt
                            counts[sub, code_idx] = new_cnt
        return centers

    def _record_residual(self, bank: int, slot: int, rk: Tensor, rv: Tensor) -> None:
        if self.config.residual_mode == "zero":
            return
        if bool(self.codebooks_ready[bank].item()):
            self._quantize_and_increment(bank, slot, rk, rv)
            return
        buf = self._warmup_buffers[bank]
        buf.append((rk.to(dtype=torch.float32).clone(), rv.to(dtype=torch.float32).clone(), slot, int(self.generation[bank, slot])))
        self.warmup_count[bank] += 1
        if int(self.warmup_count[bank].item()) >= self.config.warmup_residuals:
            end = self.config.warmup_residuals
            rk_mat = torch.stack([entry[0] for entry in buf[:end]], dim=0)
            rv_mat = torch.stack([entry[1] for entry in buf[:end]], dim=0)
            self.codebooks_k[bank] = self._fit_codebook_single_bank(rk_mat)
            self.codebooks_v[bank] = self._fit_codebook_single_bank(rv_mat)
            self.codebooks_ready[bank] = True
            # Replay all warm-up observations whose slot generation is still active.
            for r_k, r_v, rec_slot, rec_gen in buf[:end]:
                if rec_slot >= 0 and int(self.generation[bank, rec_slot]) == rec_gen and int(self.masses[bank, rec_slot]) > 0:
                    self._quantize_and_increment(bank, rec_slot, r_k, r_v)
            self._warmup_buffers[bank] = []

    def _pair_distance(self, a: Tensor, b: Tensor) -> float:
        a_f = a.to(dtype=torch.float32)
        b_f = b.to(dtype=torch.float32)
        if self.config.merge_norm_mode == "unit_l2":
            a_f = a_f / torch.linalg.vector_norm(a_f).clamp_min(1e-8)
            b_f = b_f / torch.linalg.vector_norm(b_f).clamp_min(1e-8)
        return float(torch.linalg.vector_norm(a_f - b_f).item())

    def _merge_pair(self, bank: int, first: int, second: int) -> None:
        """Merge active prototype ``second`` into ``first`` (Alg. 2 lines 8--11)."""
        m_a = float(self.masses[bank, first].item())
        m_b = float(self.masses[bank, second].item())
        total = m_a + m_b
        weight = m_b / total

        # Weighted centers (using old masses)
        kc_a = self.centers_k[bank, first].to(dtype=torch.float32)
        kc_b = self.centers_k[bank, second].to(dtype=torch.float32)
        self.centers_k[bank, first] = ((1.0 - weight) * kc_a + weight * kc_b).to(dtype=self._center_dtype)

        vc_a = self.centers_v[bank, first].to(dtype=torch.float32)
        vc_b = self.centers_v[bank, second].to(dtype=torch.float32)
        self.centers_v[bank, first] = ((1.0 - weight) * vc_a + weight * vc_b).to(dtype=self._center_dtype)

        # Weighted spatial mean & pooled covariance (using old masses)
        mu_a = self.spatial_mean[bank, first].clone()
        mu_b = self.spatial_mean[bank, second].clone()
        mu_new = (1.0 - weight) * mu_a + weight * mu_b
        da = mu_a - mu_new
        db = mu_b - mu_new
        cov_new = (
            (self.spatial_cov[bank, first] + torch.outer(da, da)) * m_a
            + (self.spatial_cov[bank, second] + torch.outer(db, db)) * m_b
        ) / total
        self.spatial_mean[bank, first] = mu_new
        self.spatial_cov[bank, first] = cov_new

        # Mass, histograms, residual counts
        self.masses[bank, first] += self.masses[bank, second]
        self.hist_k[bank, first] += self.hist_k[bank, second]
        self.hist_v[bank, first] += self.hist_v[bank, second]
        self.residual_count[bank, first] += self.residual_count[bank, second]
        self._residual_k_sq_sum[bank, first] += self._residual_k_sq_sum[bank, second]
        self._residual_v_sq_sum[bank, first] += self._residual_v_sq_sum[bank, second]

        # Anchor (most recent source order) & recency step
        if int(self.anchor_order[bank, second]) > int(self.anchor_order[bank, first]):
            self.anchors[bank, first] = self.anchors[bank, second]
            self.anchor_order[bank, first] = self.anchor_order[bank, second]
        self.last_active[bank, first] = max(int(self.last_active[bank, first]), int(self.last_active[bank, second]))

        # Transfer warm-up observations belonging to donor's current generation
        if not bool(self.codebooks_ready[bank].item()) and self._warmup_buffers[bank]:
            donor_gen = int(self.generation[bank, second])
            target_gen = int(self.generation[bank, first])
            self._warmup_buffers[bank] = [
                (rk, rv, first, target_gen) if (s == second and g == donor_gen) else (rk, rv, s, g)
                for (rk, rv, s, g) in self._warmup_buffers[bank]
            ]

        # Retire donor slot
        self.masses[bank, second] = 0
        if not self.config.reseed_on_merge:
            self.ever_used[bank, second] = False
            self.hist_k[bank, second].zero_()
            self.hist_v[bank, second].zero_()
            self.residual_count[bank, second] = 0
            self._residual_k_sq_sum[bank, second] = 0.0
            self._residual_v_sq_sum[bank, second] = 0.0
        self.merges += 1

    def _maintenance(self, near_start: int, near_end: int) -> None:
        """Algorithm 2: idle decay, lexicographic merging, and retired-slot recycling."""
        cfg = self.config
        # Phase 1: Idle mass decay (Alg. 2 lines 1--5)
        run_decay = (cfg.maintenance_unit == "token") or (self.current_step != self._last_decay_step)
        if run_decay:
            if cfg.maintenance_unit == "step":
                self._last_decay_step = self.current_step
            for b in range(self.banks):
                for s in range(cfg.prototypes):
                    m = int(self.masses[b, s].item())
                    if m > 0 and (self.current_step - int(self.last_active[b, s].item())) > cfg.idle_threshold:
                        self.decays += 1
                        new_m = int(math.floor(float(m) * (1.0 - cfg.decay_rate)))
                        self.masses[b, s] = new_m

        # Phase 2: Lexicographic merging (Alg. 2 lines 6--13)
        if cfg.merge_key_threshold > 0.0 and cfg.merge_value_threshold > 0.0:
            for b in range(self.banks):
                while True:
                    found_pair: tuple[int, int] | None = None
                    for i in range(cfg.prototypes):
                        if int(self.masses[b, i].item()) <= 0:
                            continue
                        for j in range(i + 1, cfg.prototypes):
                            if int(self.masses[b, j].item()) <= 0:
                                continue
                            kd = self._pair_distance(self.centers_k[b, i], self.centers_k[b, j])
                            if kd < cfg.merge_key_threshold:
                                vd = self._pair_distance(self.centers_v[b, i], self.centers_v[b, j])
                                if vd < cfg.merge_value_threshold:
                                    found_pair = (i, j)
                                    break
                        if found_pair is not None:
                            break
                    if found_pair is None:
                        break
                    self._merge_pair(b, found_pair[0], found_pair[1])

        # Phase 3: Recycle retired slots (ever_used & mass == 0) from recent near visual tokens (Alg. 2 lines 14--19)
        available = [idx for idx in range(near_end - 1, near_start - 1, -1) if bool(self.near_visual[idx].item())]
        if not available:
            return
        flat_near_k = self.near_k.reshape(self.banks, self.num_near, self.head_dim)
        flat_near_v = self.near_v.reshape(self.banks, self.num_near, self.head_dim)
        for b in range(self.banks):
            rank = 0
            for s in range(cfg.prototypes):
                if bool(self.ever_used[b, s].item()) and int(self.masses[b, s].item()) == 0:
                    seed_idx = available[rank % len(available)]
                    rank += 1
                    self._init_slot(
                        b, s,
                        flat_near_k[b, seed_idx],
                        flat_near_v[b, seed_idx],
                        self.near_spatial[seed_idx],
                        self.near_pos[seed_idx],
                        int(self.near_source_order[seed_idx].item()),
                    )
                    self.reseeds += 1

    def compress(self) -> None:
        """Evict oldest tokens beyond near_tokens and absorb visual tokens (Alg. 1)."""
        cfg = self.config
        evictions = max(0, self.num_near - cfg.near_tokens)
        if evictions == 0:
            return
        flat_k = self.near_k.reshape(self.banks, self.num_near, self.head_dim)
        flat_v = self.near_v.reshape(self.banks, self.num_near, self.head_dim)
        absorbed_in_call = 0

        for idx in range(evictions):
            if not bool(self.near_visual[idx].item()):
                self.dropped_tokens += 1
                continue
            sp = self.near_spatial[idx]
            pos = self.near_pos[idx]
            order = int(self.near_source_order[idx].item())

            for b in range(self.banks):
                k_e = flat_k[b, idx].to(dtype=torch.float32)
                v_e = flat_v[b, idx].to(dtype=torch.float32)

                # Alg. 1 line 4--5: check for any inactive slot (gradual fill)
                empty_slot: int | None = None
                for s in range(cfg.prototypes):
                    if int(self.masses[b, s].item()) <= 0:
                        empty_slot = s
                        break
                if empty_slot is not None:
                    self._init_slot(b, empty_slot, k_e, v_e, sp, pos, order)
                    continue

                # Alg. 1 line 7: continuity-weighted assignment
                slot = self._assign_bank(b, k_e, sp)
                self.assignment_decisions += 1

                # Alg. 1 lines 8--9: key and value center EMA (or running mean)
                old_kc = self.centers_k[b, slot].to(dtype=torch.float32)
                new_kc = ((1.0 - cfg.key_rate) * old_kc + cfg.key_rate * k_e).to(dtype=self._center_dtype)
                self.centers_k[b, slot] = new_kc

                old_vc = self.centers_v[b, slot].to(dtype=torch.float32)
                if cfg.value_update_mode == "ema":
                    v_rate = cfg.value_rate
                else:
                    v_rate = 1.0 / (float(self.masses[b, slot].item()) + 1.0)
                new_vc = ((1.0 - v_rate) * old_vc + v_rate * v_e).to(dtype=self._center_dtype)
                self.centers_v[b, slot] = new_vc

                # Alg. 1 line 10: mass & recency step
                self.masses[b, slot] += 1
                self.last_active[b, slot] = self.current_step

                # Alg. 1 lines 11--12: spatial mean & post-mean covariance EMA
                old_mu = self.spatial_mean[b, slot]
                new_mu = (1.0 - cfg.spatial_rate) * old_mu + cfg.spatial_rate * sp
                self.spatial_mean[b, slot] = new_mu
                delta = sp - new_mu
                self.spatial_cov[b, slot] = (
                    (1.0 - cfg.spatial_rate) * self.spatial_cov[b, slot]
                    + cfg.spatial_rate * torch.outer(delta, delta)
                )

                # RoPE anchor update
                if cfg.anchor_mode == "latest_absorbed" or order > int(self.anchor_order[b, slot].item()):
                    self.anchors[b, slot] = pos.to(dtype=torch.int32)
                    self.anchor_order[b, slot] = order

                # Alg. 1 line 13: post-EMA residual statistics update
                rk = k_e - new_kc.to(dtype=torch.float32)
                rv = v_e - new_vc.to(dtype=torch.float32)
                self._record_residual(b, slot, rk, rv)

            self.absorbed_visual_tokens += 1
            absorbed_in_call += 1
            if cfg.maintenance_unit == "token":
                self._maintenance(idx + 1, min(self.num_near, idx + 1 + cfg.near_tokens))

        # Drop evicted prefix from near ring buffer
        self.near_k = self.near_k[:, :, evictions:].clone()
        self.near_v = self.near_v[:, :, evictions:].clone()
        self.near_pos = self.near_pos[evictions:].clone()
        self.near_visual = self.near_visual[evictions:].clone()
        self.near_spatial = self.near_spatial[evictions:].clone()
        self.near_source_order = self.near_source_order[evictions:].clone()

        if cfg.maintenance_unit == "step" and absorbed_in_call > 0:
            self._maintenance(0, self.num_near)

    def _compute_slot_bias(self, mass: int) -> float:
        """Compute per-pseudo-token additive logit bias for a prototype with integer mass.

        Mathematical semantics when all ``S = pseudo_tokens`` pseudo-tokens of a
        prototype have identical logits ``z_k``:
        - ``"log_m_over_s"`` (``log(m / S)``): total unnormalized softmax weight
          ``sum_{s=1}^S exp(z_k + log(m / S)) = m * exp(z_k)``, matching ``m``
          physical copies of the center.
        - ``"log_m"`` (``log(m)``, literal Eq. 2/4): total unnormalized softmax
          weight ``sum_{s=1}^S exp(z_k + log(m)) = S * m * exp(z_k)``, which is
          ``S``x the *unnormalized* total softmax weight (e.g. ``8``x at
          ``K_s = S = 8``) relative to replicating the center ``m`` times.
          Normalized attention probabilities are NOT ``S``x because of the
          nonlinear softmax denominator coupling with near, prefix/prompt, and
          other prototypes, and generation-collapse causality cannot be claimed
          directly as ``S``x from this unnormalized factor alone.
        - ``"zero"`` (``0.0``): total unnormalized weight ``S * exp(z_k)``.

        In streaming backends, changing this bias only at query readout
        (read-out-only overrides such as ``alt_mass_bias`` /
        ``protokv_diag_split_log_mass`` on KV already ingested under ``log(m)``)
        is distinct from changing it during frame ingestion, which alters
        prototype updates and KV representations throughout video streaming.
        """
        if mass <= 0:
            return float("-inf")
        mode = self.config.mass_bias_mode
        if mode == "log_m":
            return math.log(float(mass))
        if mode == "log_m_over_s":
            return math.log(float(mass) / float(self.config.pseudo_tokens))
        if mode == "zero":
            return 0.0
        raise ValueError(f"Unknown mass_bias_mode={mode!r}")

    def materialize_with_bias(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Read-only synthesis of ``[Near | Far pseudo-tokens]`` (Alg. 4 lines 1--13).

        Never mutates any persistent state tensor.

        Returns:
            ``(keys, values, positions, bias)`` with shapes:
              - ``keys``, ``values``: ``[L, H_kv, W_cur + K*S, D]`` in ``self.dtype``
              - ``positions``:        ``[L, H_kv, W_cur + K*S, 3]`` int64
              - ``bias``:             ``[L, H_kv, W_cur + K*S]`` float32
        """
        cfg = self.config
        b, k, s, d = self.banks, cfg.prototypes, cfg.pseudo_tokens, self.head_dim
        far_k = torch.empty((b, k, s, d), dtype=torch.float32)
        far_v = torch.empty((b, k, s, d), dtype=torch.float32)
        far_pos = torch.empty((b, k, s, 3), dtype=torch.long)
        far_bias = torch.empty((b, k, s), dtype=torch.float32)

        for bank in range(b):
            cb_ready = bool(self.codebooks_ready[bank].item())
            for slot in range(k):
                m = int(self.masses[bank, slot].item())
                n_res = int(self.residual_count[bank, slot].item())
                kc = self.centers_k[bank, slot].to(dtype=torch.float32)
                vc = self.centers_v[bank, slot].to(dtype=torch.float32)

                if cfg.residual_mode == "zero" or m <= 0 or n_res == 0 or not cb_ready:
                    rk_modes = torch.zeros((s, d), dtype=torch.float32)
                    rv_modes = torch.zeros((s, d), dtype=torch.float32)
                else:
                    rk_modes = decode_residual_modes_reference(
                        self.hist_k[bank, slot], self.codebooks_k[bank], s, cfg.beam_size, cfg.smoothing
                    )
                    rv_modes = decode_residual_modes_reference(
                        self.hist_v[bank, slot], self.codebooks_v[bank], s, cfg.beam_size, cfg.smoothing
                    )

                far_k[bank, slot] = kc[None, :] + rk_modes
                far_v[bank, slot] = vc[None, :] + rv_modes
                far_pos[bank, slot] = self.anchors[bank, slot].to(dtype=torch.long)[None, :].expand(s, 3)
                far_bias[bank, slot].fill_(self._compute_slot_bias(m))

        far_k_out = far_k.reshape(self.num_layers, self.num_kv_heads, k * s, d).to(dtype=self.dtype)
        far_v_out = far_v.reshape(self.num_layers, self.num_kv_heads, k * s, d).to(dtype=self.dtype)
        far_pos_out = far_pos.reshape(self.num_layers, self.num_kv_heads, k * s, 3)
        far_bias_out = far_bias.reshape(self.num_layers, self.num_kv_heads, k * s)

        near_pos_out = self.near_pos[None, None, :, :].expand(self.num_layers, self.num_kv_heads, self.num_near, 3)
        near_bias_out = torch.zeros((self.num_layers, self.num_kv_heads, self.num_near), dtype=torch.float32)

        return (
            torch.cat((self.near_k, far_k_out), dim=2),
            torch.cat((self.near_v, far_v_out), dim=2),
            torch.cat((near_pos_out, far_pos_out), dim=2),
            torch.cat((near_bias_out, far_bias_out), dim=2),
        )

    def materialize_split(self) -> dict[str, Tensor]:
        """Return separate Near and Far components for standalone causal attention."""
        all_k, all_v, all_pos, all_bias = self.materialize_with_bias()
        n = self.num_near
        return {
            "near_k": all_k[:, :, :n],
            "near_v": all_v[:, :, :n],
            "near_pos": all_pos[:, :, :n],
            "proto_k": all_k[:, :, n:],
            "proto_v": all_v[:, :, n:],
            "proto_pos": all_pos[:, :, n:],
            "proto_bias": all_bias[:, :, n:],
        }

    def snapshot_state(self) -> dict[str, Tensor]:
        """Deep-copy all persistent state tensors for read-only invariance checks."""
        return {
            "near_k": self.near_k.clone(),
            "near_v": self.near_v.clone(),
            "near_pos": self.near_pos.clone(),
            "near_visual": self.near_visual.clone(),
            "near_spatial": self.near_spatial.clone(),
            "near_source_order": self.near_source_order.clone(),
            "centers_k": self.centers_k.clone(),
            "centers_v": self.centers_v.clone(),
            "masses": self.masses.clone(),
            "spatial_mean": self.spatial_mean.clone(),
            "spatial_cov": self.spatial_cov.clone(),
            "last_active": self.last_active.clone(),
            "anchors": self.anchors.clone(),
            "anchor_order": self.anchor_order.clone(),
            "ever_used": self.ever_used.clone(),
            "generation": self.generation.clone(),
            "hist_k": self.hist_k.clone(),
            "hist_v": self.hist_v.clone(),
            "residual_count": self.residual_count.clone(),
            "codebooks_k": self.codebooks_k.clone(),
            "codebooks_v": self.codebooks_v.clone(),
            "codebooks_ready": self.codebooks_ready.clone(),
        }
