"""Run the general-language extension with fixed RPG and prose validation."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from keith_llm.artifacts import fingerprint
from keith_llm.config import load_config
from keith_llm.train.loop import Trainer

BASE = Path("checkpoints/capacity-350m/continued")
BASE_HASH = "7639047ad6f6ad5414713bc7d279dc340a71951422dac7b4076802c95b54f65d"


class MixedTrainer(Trainer):
    @torch.no_grad()
    def measure(self):
        rpg = super().evaluate()
        rng = np.random.default_rng(31718)
        self.model.eval()
        losses = []
        try:
            for _ in range(self.cfg.eval_batches):
                x, y = self._batch("general", rng)
                with self.autocast:
                    _, loss = self.fwd(x, y)
                losses.append(loss.item())
        finally:
            self.model.train()
        general = float(np.mean(losses))
        if not math.isfinite(general + rpg):
            raise FloatingPointError("invalid validation loss")
        return dict(rpg=rpg, general=general)

    def evaluate(self):
        result = self.measure()
        step = self.step + 1
        print(step, result, flush=True)
        self.logger.log(step=step, **result)
        # Allow warmup transients. Stop if either domain remains worse by
        # more than 0.05 for three evaluations, or neither domain improves.
        self.recent.append(result)
        self.recent = self.recent[-3:]
        if len(self.recent) == 3:
            bad = any(min(r[k] for r in self.recent) > self.baseline[k] + 0.05 for k in result)
            stalled = all(min(r[k] for r in self.recent) >= self.baseline[k] for k in result)
            if bad or stalled:
                self._checkpoint(step, "paused.pt")
                raise RuntimeError("sustained validation regression")
        return (result["rpg"] + result["general"]) / 2


def run(resume):
    model, config = load_config("configs/correction3-350m.yaml")
    data = Path(config.data_dir).expanduser()
    out = Path(config.out_dir).expanduser()
    config = replace(config, data_dir=str(data), out_dir=str(out))
    if not resume and out.exists():
        raise FileExistsError(out)
    if fingerprint(BASE / "best.pt") != BASE_HASH:
        raise ValueError("wrong base")
    splits = json.loads((data / "splits.json").read_text())
    if (
        fingerprint(data / "general.bin") != splits["general_sha256"]
        or fingerprint(data / "documents.jsonl") != splits["documents_sha256"]
        or fingerprint(data / "val.bin") != fingerprint("data/fresh/tokens/val.bin")
    ):
        raise ValueError("validation or source mismatch")
    trainer = MixedTrainer(
        model,
        config,
        device="cuda",
        resume=out / "latest.pt" if resume else None,
        init_from=None if resume else BASE / "best.pt",
    )
    path = out / "baseline.json"
    trainer.recent = []
    if resume:
        trainer.baseline = json.loads(path.read_text())
        with (out / "metrics.jsonl").open() as f:
            prior = [r for r in map(json.loads, f) if "general" in r and r["step"] <= trainer.step]
        trainer.recent = prior[-2:]
    else:
        trainer.baseline = trainer.measure()
        path.write_text(json.dumps(trainer.baseline))
        print("baseline", trainer.baseline, flush=True)
    trainer.train()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    run(p.parse_args().resume)
