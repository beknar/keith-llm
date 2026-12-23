"""Supervised fine-tuning: continue-train a pretrained base on instructions.

Loads a base checkpoint (its ``model_cfg`` defines the architecture), fine-tunes
on the loss-masked SFT examples for a few epochs at a low LR, and saves a
checkpoint in the same format as pretraining — so ``keith-llm export`` works on
it unchanged. Reuses the pretraining LR schedule, optimizer split, checkpoint
format, and JSONL metrics.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from keith_llm.artifacts import checked_tokenizer, fingerprint
from keith_llm.config import ModelConfig, TrainConfig
from keith_llm.model import Transformer
from keith_llm.sft.loader import load_sft_examples, sft_batches
from keith_llm.train.checkpoint import load_checkpoint, restore_rng, save_checkpoint
from keith_llm.train.lr import cosine_warmup_lr
from keith_llm.train.metrics import JsonlLogger

logger = logging.getLogger(__name__)


class SFTTrainer:
    def __init__(
        self,
        base_ckpt: str | Path,
        data_jsonl: str | Path,
        tokenizer_path: str | Path,
        out_dir: str | Path,
        epochs: int = 3,
        lr: float = 2e-5,
        min_lr: float = 0.0,
        batch_size: int = 8,
        warmup_ratio: float = 0.03,
        weight_decay: float = 0.0,
        grad_clip: float = 1.0,
        seed: int = 1337,
        device: str | None = None,
        dtype: str = "bfloat16",
        allow_unverified: bool = False,
        resume: bool = False,
        checkpoint_interval: int = 100,
    ):
        if type(epochs) is not int or epochs < 1 or type(batch_size) is not int or batch_size < 1:
            raise ValueError("epochs and batch_size must be positive integers")
        if not 0 <= warmup_ratio <= 1:
            raise ValueError("warmup_ratio must be in [0,1]")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.epochs = epochs
        self.batch_size = batch_size
        self.grad_clip = grad_clip

        torch.manual_seed(seed)
        random.seed(seed)
        self.np_rng = np.random.default_rng(seed)

        ckpt = load_checkpoint(base_ckpt)
        tok, self.artifacts = checked_tokenizer(ckpt, tokenizer_path, allow_unverified)
        sft_id = fingerprint(data_jsonl)
        if resume and self.artifacts.get("sft_id") != sft_id:
            raise ValueError("SFT dataset mismatch or missing identity")
        self.artifacts["sft_id"] = sft_id
        self.model_cfg = ModelConfig(**ckpt["model_cfg"])
        self.model = Transformer(self.model_cfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        logger.info("loaded base %s (%d params)", base_ckpt, self.model.num_params())

        self.pad_id = tok.pad_id
        self.examples = load_sft_examples(data_jsonl, tok, self.model_cfg.max_seq_len)
        if not self.examples:
            raise ValueError(f"no usable SFT examples in {data_jsonl}")
        steps_per_epoch = math.ceil(len(self.examples) / batch_size)
        self.total_steps = max(1, epochs * steps_per_epoch)

        # Reuse the pretraining cosine schedule via a TrainConfig shell.
        self.lr_cfg = TrainConfig(
            lr=lr,
            min_lr=min_lr,
            warmup_steps=math.ceil(self.total_steps * warmup_ratio),
            batch_size=batch_size,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            dtype=dtype,
            seed=seed,
            max_steps=self.total_steps,
            checkpoint_interval=checkpoint_interval,
        )
        self.optimizer = self._make_optimizer(weight_decay, lr)
        self.step = 0
        self.steps_per_epoch = steps_per_epoch
        self.epoch_rng = None
        if resume:
            progress = ckpt.get("progress", {})
            if progress.get("epochs") != epochs:
                raise ValueError("SFT epochs mismatch")
            for key, value in asdict(self.lr_cfg).items():
                if (
                    key not in {"out_dir", "checkpoint_interval"}
                    and ckpt["train_cfg"].get(key) != value
                ):
                    raise ValueError(f"SFT resume mismatch: {key}")
            self.step = ckpt["step"]
            if divmod(self.step, steps_per_epoch) != (progress["epoch"], progress["next_batch"]):
                raise ValueError("SFT batch offset mismatch")
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
            restore_rng(ckpt["rng"], self.np_rng, device=self.device)
            if progress["next_batch"]:
                self.epoch_rng = progress["epoch_rng"]
                self.np_rng.bit_generator.state = self.epoch_rng
        self.autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if dtype == "bfloat16" and self.device.type == "cuda"
            else torch.autocast(device_type="cpu", enabled=False)
        )
        self.logger = JsonlLogger(self.out_dir / "metrics.jsonl")

    def _make_optimizer(self, weight_decay: float, lr: float) -> torch.optim.AdamW:
        decay = [p for p in self.model.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.model.parameters() if p.dim() < 2]
        groups = [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=self.device.type == "cuda")

    def train(self) -> float:
        self.model.train()
        step = self.step
        last_loss = float("nan")
        first_epoch, offset = divmod(step, self.steps_per_epoch)
        for epoch in range(first_epoch, self.epochs):
            self.epoch_rng = self.np_rng.bit_generator.state
            for x, y in sft_batches(
                self.examples,
                self.batch_size,
                self.pad_id,
                self.np_rng,
                self.device,
                start_batch=offset if epoch == first_epoch else 0,
            ):
                lr = cosine_warmup_lr(step, self.lr_cfg)
                for group in self.optimizer.param_groups:
                    group["lr"] = lr
                t0 = time.perf_counter()
                with self.autocast:
                    _, loss = self.model(x, targets=y)
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.grad_clip:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()
                step += 1
                last_loss = loss.item()
                self.logger.log(
                    step=step,
                    epoch=epoch + 1,
                    loss=last_loss,
                    lr=lr,
                    sec_per_step=time.perf_counter() - t0,
                )
                self.step = step
                interval = self.lr_cfg.checkpoint_interval
                if step == self.total_steps or (interval and step % interval == 0):
                    self._checkpoint()
        self.logger.close()
        logger.info("SFT done: %d steps, final loss %.4f -> %s", step, last_loss, self.out_dir)
        return last_loss

    def _checkpoint(self):
        epoch, offset = divmod(self.step, self.steps_per_epoch)
        save_checkpoint(
            self.out_dir / "latest.pt",
            self.model,
            self.optimizer,
            self.step,
            self.model_cfg,
            replace(self.lr_cfg, out_dir=str(self.out_dir)),
            self.np_rng,
            artifacts=self.artifacts,
            progress=dict(
                epochs=self.epochs, epoch=epoch, next_batch=offset, epoch_rng=self.epoch_rng
            ),
        )
