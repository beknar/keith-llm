"""The Trainer: bf16 autocast, grad accumulation, eval, sampling, checkpoints."""

from __future__ import annotations

import contextlib
import json
import logging
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import psutil
import torch

from keith_llm.artifacts import bin_identity, checked_tokenizer, checkpoint_identity
from keith_llm.config import ModelConfig, TrainConfig
from keith_llm.model import Transformer
from keith_llm.train.checkpoint import load_checkpoint, restore_rng, save_checkpoint
from keith_llm.train.data_loader import get_batch
from keith_llm.train.lr import cosine_warmup_lr
from keith_llm.train.metrics import JsonlLogger
from keith_llm.train.offload import offload_moments

logger = logging.getLogger(__name__)

_EVAL_SEED = 1234  # fixed so every eval sees the same val batches


class Trainer:
    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainConfig,
        device: str | None = None,
        resume: str | Path | None = None,
        tokenizer_path: str | Path | None = None,
        allow_unverified: bool = False,
        init_from: str | Path | None = None,
    ):
        self.model_cfg = model_cfg
        self.cfg = train_cfg
        self.data_dir = Path(train_cfg.data_dir).resolve()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.out_dir = Path(train_cfg.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        self.artifacts = bin_identity(self.data_dir, model_cfg, train_cfg)
        self.validation_docs = json.loads((self.data_dir / "meta.json").read_text()).get(
            "validation"
        )
        self.tokenizer = None
        if tokenizer_path is None and (self.data_dir / "tokenizer.json").exists():
            tokenizer_path = self.data_dir / "tokenizer.json"
        if tokenizer_path is not None:
            self.tokenizer, _ = checked_tokenizer(
                {"artifacts": self.artifacts, "model_cfg": asdict(model_cfg)},
                tokenizer_path,
                allow_unverified,
            )
        ckpt = None
        if resume and init_from:
            raise ValueError("choose either resume or init_from")
        if resume or init_from:
            ckpt = load_checkpoint(resume or init_from)
            if init_from:
                ckpt.pop("optimizer_state", None)
                if Path(init_from).resolve().parent == self.out_dir.resolve():
                    raise ValueError("use a new output directory for a new run")
                source = checkpoint_identity(
                    ckpt,
                    {k: self.artifacts[k] for k in ("tokenizer_sha1", "vocab_size")},
                    allow_unverified,
                    tokenizer_path,
                )
                self.artifacts["verified"] = source["verified"]
                self.artifacts["parent_dataset_id"] = source.get("dataset_id")

            for key, value in asdict(model_cfg).items():
                if ckpt["model_cfg"].get(key) != value:
                    raise ValueError(f"model config mismatch: {key}")
        if resume:
            for key, value in asdict(train_cfg).items():
                if (
                    key
                    not in {
                        "out_dir",
                        "data_dir",
                        "checkpoint_interval",
                        "eval_interval",
                        "eval_batches",
                    }
                    and ckpt["train_cfg"].get(key, False if key == "offload_optimizer" else None)
                    != value
                ):
                    raise ValueError(f"training config mismatch: {key}")
            if ckpt.get("artifacts", {}).get("sft_id"):
                raise ValueError("cannot resume SFT as pretraining")
            self.artifacts = checkpoint_identity(
                ckpt, self.artifacts, allow_unverified, tokenizer_path
            )

        torch.manual_seed(train_cfg.seed)
        random.seed(train_cfg.seed)
        self.np_rng = np.random.default_rng(train_cfg.seed)

        self.model = Transformer(model_cfg).to(self.device)
        self.optimizer = self._make_optimizer()
        self.step = 0
        self.best_loss = float("inf")
        self.best_step = None
        if ckpt is not None:
            self.model.load_state_dict(ckpt["model_state"])
        if resume:
            self.optimizer.load_state_dict(ckpt["optimizer_state"])
            self.step = ckpt["step"]
            progress = ckpt.get("progress", {})
            self.best_loss = progress.get("best_loss", float("inf"))
            self.best_step = progress.get("best_step")
            restore_rng(ckpt["rng"], self.np_rng, device=self.device)
            logger.info("resumed from %s at step %d", resume, self.step)

        if train_cfg.offload_optimizer:
            offload_moments(self.optimizer, self.device)
        self.fwd = self.model
        if train_cfg.compile and self.device.type == "cuda":
            self.fwd = torch.compile(self.model)

        self.autocast = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if train_cfg.dtype == "bfloat16" and self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        self.logger = JsonlLogger(self.out_dir / "metrics.jsonl")
        self.process = psutil.Process()

    def _make_optimizer(self) -> torch.optim.AdamW:
        decay, no_decay = [], []
        for param in self.model.parameters():
            (decay if param.dim() >= 2 else no_decay).append(param)
        groups = [
            {"params": decay, "weight_decay": self.cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(
            groups,
            lr=self.cfg.lr,
            betas=(0.9, 0.95),
            fused=self.device.type == "cuda",
        )

    def _batch(self, split: str, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        return get_batch(
            self.data_dir,
            split,
            self.cfg.batch_size,
            self.model_cfg.max_seq_len,
            rng,
            device=self.device,
        )

    @torch.no_grad()
    def evaluate(self) -> float:
        rng = np.random.default_rng(_EVAL_SEED)
        self.model.eval()
        losses = []
        for _ in range(self.cfg.eval_batches):
            x, y = self._batch("val", rng)
            with self.autocast:
                _, loss = self.fwd(x, y)
            losses.append(loss.item())
        self.model.train()
        return float(np.mean(losses))

    def _sample(self, step: int) -> None:
        if self.tokenizer is None:
            return
        from keith_llm.constants import SYSTEMS
        from keith_llm.generate import generate

        tok = self.tokenizer
        lines = [f"=== step {step} ==="]
        for system in SYSTEMS:
            prompt = tok.control_prefix(system, "adventure")
            ids = generate(
                self.model,
                prompt,
                max_new_tokens=120,
                stop_ids=[tok.eos_id],
                vocab_size=tok.vocab_size,
            )
            lines.append(f"--- {system} ---\n{tok.decode(ids)}\n")
        with (self.out_dir / "samples.txt").open("a") as fh:
            fh.write("\n".join(lines) + "\n")

    def _checkpoint(self, step: int, filename="latest.pt") -> None:
        save_checkpoint(
            self.out_dir / filename,
            self.model,
            self.optimizer,
            step,
            self.model_cfg,
            self.cfg,
            self.np_rng,
            artifacts=self.artifacts,
            progress=dict(best_step=self.best_step, best_loss=self.best_loss),
        )

    def train(self) -> float:
        """Run to max_steps; returns the final training loss."""
        cfg = self.cfg
        tokens_per_step = cfg.batch_size * cfg.grad_accum * self.model_cfg.max_seq_len
        self.model.train()
        last_loss = float("nan")
        for step in range(self.step, cfg.max_steps):
            lr = cosine_warmup_lr(step, cfg)
            for group in self.optimizer.param_groups:
                group["lr"] = lr

            t0 = time.perf_counter()
            loss_accum = torch.zeros((), device=self.device, dtype=torch.float64)
            for _ in range(cfg.grad_accum):
                x, y = self._batch("train", self.np_rng)
                with self.autocast:
                    _, loss = self.fwd(x, y)
                loss = loss / cfg.grad_accum
                loss_accum += loss.detach()
                loss.backward()
            if cfg.grad_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            last_loss = loss_accum.item()
            dt = time.perf_counter() - t0

            done = step + 1
            val_loss = None
            if cfg.eval_interval and done % cfg.eval_interval == 0:
                val_loss = self.evaluate()
            domain = None
            if (
                val_loss is not None
                and self.validation_docs
                and done % (5 * cfg.eval_interval) == 0
            ):
                from keith_llm.evaluation import grouped_loss

                domain = grouped_loss(
                    self.model, self.data_dir, self.validation_docs, seed=_EVAL_SEED
                )
            self.logger.log(
                domain=domain,
                step=done,
                loss=last_loss,
                val_loss=val_loss,
                lr=lr,
                tok_per_sec=tokens_per_step / dt,
                rss_mb=self.process.memory_info().rss / 1e6,
                cuda_alloc_mb=(
                    torch.cuda.memory_allocated() / 1e6 if self.device.type == "cuda" else None
                ),
            )
            if cfg.sample_interval and done % cfg.sample_interval == 0:
                self._sample(done)
            improved = val_loss is not None and val_loss < self.best_loss
            if improved:
                self.best_loss, self.best_step = val_loss, done
                self._checkpoint(done, "best.pt")
            if improved or (cfg.checkpoint_interval and done % cfg.checkpoint_interval == 0):
                self._checkpoint(done)
            self.step = done

        self._checkpoint(self.step)
        self.logger.close()
        return last_loss
