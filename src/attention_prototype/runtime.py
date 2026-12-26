"""Local run metadata, output writing and diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import tempfile
from pathlib import Path
from typing import Any

import torch


def environment():
    import transformers

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def atomic_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=path.name + ".", suffix=".tmp", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def state_digest(memory):
    """Fingerprint persistent tensors without retaining a second GPU copy."""
    if hasattr(memory, "persistent_tensors"):
        tensors = memory.persistent_tensors()
        items = (
            sorted(tensors.items())
            if isinstance(tensors, dict)
            else list(enumerate(tensors))
        )
    elif hasattr(memory, "_tensor_names"):
        items = [(name, getattr(memory, name)) for name in memory._tensor_names]
    else:
        items = sorted(
            (name, value)
            for name, value in vars(memory).items()
            if torch.is_tensor(value)
        )
    digest = hashlib.sha256()
    for name, tensor in items:
        digest.update(str(name).encode())
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(
            tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        )
    return digest.hexdigest()


def classify_generation_anomaly(
    prediction: str,
    scoring: str,
    *,
    parsed_answer: str | None = None,
    lead_parsed_answer: str | None = None,
    nll: float | None = None,
    nll_spike_threshold: float = 10.0,
) -> dict[str, Any]:
    """Classify generation instability such as empty output (ovo-75) or addCriterion loops (ovo-498)."""
    text = str(prediction)
    stripped = text.strip()
    is_empty = stripped == ""
    has_add_criterion = "addcriterion" in text.lower()
    is_closed_choice = scoring in (
        "ovo_multiple_choice",
        "mlvu_multiple_choice",
        "binary_yes_no",
    )
    effective_lead = (
        lead_parsed_answer if lead_parsed_answer is not None else parsed_answer
    )
    has_no_valid_choice = bool(is_closed_choice and effective_lead is None)
    is_nll_spike = bool(
        nll is not None
        and math.isfinite(float(nll))
        and float(nll) >= nll_spike_threshold
    )
    is_severe = bool(is_empty or has_no_valid_choice or is_nll_spike)
    is_format = bool(
        is_severe or has_add_criterion or (is_closed_choice and parsed_answer is None)
    )

    tags: list[str] = []
    if is_empty:
        tags.append("empty")
    if has_add_criterion and has_no_valid_choice:
        tags.append("addCriterion_no_choice")
    elif has_add_criterion:
        tags.append("trailing_addCriterion")
    elif has_no_valid_choice and not is_empty:
        tags.append("unparseable_choice")
    if is_nll_spike:
        tags.append("nll_spike")
    if is_format and not tags:
        tags.append("format_deviation")

    return {
        "is_empty": is_empty,
        "has_add_criterion": has_add_criterion,
        "has_no_valid_choice": has_no_valid_choice,
        "is_nll_spike": is_nll_spike,
        "is_severe_anomaly": is_severe,
        "is_format_anomaly": is_format,
        "anomaly_tags": tags,
    }
