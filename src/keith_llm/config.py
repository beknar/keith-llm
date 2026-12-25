"""Configuration dataclasses and YAML loading.

A config file has two top-level sections, ``model:`` and ``train:``, whose keys
map 1:1 onto :class:`ModelConfig` and :class:`TrainConfig` fields. Unknown keys
are rejected so typos fail loudly instead of silently using defaults.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 2
    ffn_hidden: int = 256
    max_seq_len: int = 256
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True

    def __post_init__(self) -> None:
        for key in ("vocab_size", "d_model", "n_layers", "n_heads", "ffn_hidden", "max_seq_len"):
            value = getattr(self, key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        for key in ("rope_theta", "norm_eps"):
            if not 0 < getattr(self, key) < math.inf:
                raise ValueError(f"{key} must be finite and positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.head_dim % 2:
            raise ValueError("RoPE requires even head dimensions")
        if self.vocab_size >= 2**16:
            raise ValueError("vocab_size must fit in uint16 token bins (< 65536)")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum: int = 1
    max_steps: int = 200
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 20
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_interval: int = 100
    eval_batches: int = 10
    sample_interval: int = 0  # 0 disables periodic sample generation
    checkpoint_interval: int = 100
    dtype: str = "float32"  # float32 | bfloat16
    compile: bool = False
    offload_optimizer: bool = False
    seed: int = 1337
    data_dir: str = "data/tokens"
    out_dir: str = "checkpoints/run"

    def __post_init__(self) -> None:
        for key in (
            "batch_size",
            "grad_accum",
            "max_steps",
            "warmup_steps",
            "eval_batches",
            "checkpoint_interval",
            "eval_interval",
            "sample_interval",
        ):
            minimum = int(
                key in ("batch_size", "grad_accum", "max_steps")
                or (key == "eval_batches" and self.eval_interval > 0)
            )
            value = getattr(self, key)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{key} must be an integer >= {minimum}")
        if not (0 <= self.min_lr <= self.lr < math.inf and self.lr > 0):
            raise ValueError("require 0 <= min_lr <= lr and finite positive lr")
        if not (0 <= self.weight_decay < math.inf and 0 <= self.grad_clip < math.inf):
            raise ValueError("weight_decay and grad_clip must be finite and nonnegative")
        if self.dtype not in ("float32", "bfloat16"):
            raise ValueError(f"dtype must be float32 or bfloat16, got {self.dtype!r}")
        if self.warmup_steps > self.max_steps:
            raise ValueError("warmup_steps must not exceed max_steps")


def _build(cls: type, section: dict[str, Any], name: str) -> Any:
    valid = {f.name for f in fields(cls)}
    unknown = set(section) - valid
    if unknown:
        raise ValueError(f"unknown keys in '{name}' section: {sorted(unknown)}")
    return cls(**section)


def load_config(path: str | Path) -> tuple[ModelConfig, TrainConfig]:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(raw) - {"model", "train"}
    if unknown:
        raise ValueError(f"unknown top-level sections: {sorted(unknown)}")
    model = _build(ModelConfig, raw.get("model", {}), "model")
    train = _build(TrainConfig, raw.get("train", {}), "train")
    return model, train
