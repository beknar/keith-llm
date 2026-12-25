"""Checkpoint save/load including optimizer and RNG states for exact resume."""

from __future__ import annotations

import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from keith_llm.config import ModelConfig, TrainConfig
from keith_llm.model import Transformer


def save_checkpoint(
    path: str | Path,
    model: Transformer,
    optimizer: torch.optim.Optimizer,
    step: int,
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    np_rng: np.random.Generator,
    *,
    artifacts=None,
    progress=None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "format_version": 1,
        "artifacts": artifacts or {"verified": False},
        "progress": progress or {},
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "step": step,
        "model_cfg": asdict(model_cfg),
        "train_cfg": asdict(train_cfg),
        "rng": {
            "python": random.getstate(),
            "numpy": np_rng.bit_generator.state,
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if next(model.parameters()).is_cuda else None,
        },
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: never leaves a torn latest.pt


def load_checkpoint(path: str | Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=True)


def _rng_bytes(state: torch.Tensor) -> torch.Tensor:
    if state.dtype != torch.uint8:
        raise ValueError("Expected a byte tensor for RNG state")
    return state.cpu().contiguous()


def restore_rng(
    rng_state: dict[str, Any], np_rng: np.random.Generator, *, device: torch.device
) -> None:
    cuda_states = []
    if device.type == "cuda":
        saved = rng_state.get("cuda") or []
        visible = torch.cuda.device_count()
        if len(saved) != visible:
            raise ValueError(
                f"CUDA RNG device count mismatch: checkpoint has {len(saved)}, "
                f"runtime has {visible}. Resume with the original visible devices."
            )
        cuda_states = [_rng_bytes(state) for state in saved]
    cpu_state = _rng_bytes(rng_state["torch"])
    random.setstate(rng_state["python"])
    np_rng.bit_generator.state = rng_state["numpy"]
    torch.set_rng_state(cpu_state)
    if cuda_states:
        torch.cuda.set_rng_state_all(cuda_states)
