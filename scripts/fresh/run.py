"""Train an entirely fresh model from the rebuilt, quality-screened corpus."""

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

root = Path("data/fresh")
run = Path("checkpoints/fresh-125m")
tok = root / "tokenizer.json"
bins = root / "tokens"


def phase(label):
    print(time.ctime(), label, flush=True)
    (root / "status").write_text(time.ctime() + " " + label + "\n")


def build():
    from groups import write_groups

    phase("protect related editions, scans, archives and overlapping documents")
    corpus = write_groups()
    from keith_llm.artifacts import fingerprint
    from keith_llm.data.binarize import binarize
    from keith_llm.data.splits import manifest_path
    from keith_llm.tokenizer.train import train_bpe
    from keith_llm.tokenizer.wrapper import KeithTokenizer

    phase("fit 16384-token byte BPE on training groups")
    if not manifest_path(tok).is_file():
        train_bpe(corpus, tok, 16384, val_mod=50, test_mod=50)
    saved = json.loads(manifest_path(tok).read_text())
    assert (
        saved["tokenizer_sha1"]
        == fingerprint(tok, "sha1")
        != "5d12b5ed38778e1ecc0544f18fcbb6bb5b0e96d2"
    )
    groups = {}
    for doc, group in saved["groups"].items():
        split = saved["splits"][doc]
        assert groups.setdefault(group, split) == split
    summary = dict(
        documents=Counter(saved["splits"].values()),
        groups=Counter(groups.values()),
        tokenizer_sha1=saved["tokenizer_sha1"],
        corpus_sha256=fingerprint(corpus),
        vocab_size=KeithTokenizer.load(tok).vocab_size,
    )
    assert set(summary["documents"]) == {"train", "val", "test"} and summary["vocab_size"] == 16384
    print(summary, flush=True)
    phase("encode and verify token bins")
    if not bins.exists():
        binarize(corpus, tok, bins)
    meta = json.loads((bins / "meta.json").read_text())
    assert (
        meta["split_provenance"] == "frozen" and meta["tokenizer_sha1"] == saved["tokenizer_sha1"]
    )
    assert json.loads((bins / "splits.json").read_text()) == saved
    for split, count in summary["documents"].items():
        assert count == meta[f"n_{split}_documents"]
        assert meta[f"n_{split}_tokens"] > 2048
    summary.update({k: v for k, v in meta.items() if k != "validation"})
    (root / "verified.json").write_text(json.dumps(summary, indent=2))
    print(summary, flush=True)


def train():
    import torch

    from keith_llm.config import load_config
    from keith_llm.train.loop import Trainer

    cfg, train = load_config("configs/fresh-125m.yaml")
    assert not (run / "latest.pt").exists() and not (run / "metrics.jsonl").exists()
    torch.cuda.set_per_process_memory_fraction(0.24)
    trainer = Trainer(cfg, train, device="cuda", tokenizer_path=bins / "tokenizer.json")
    assert trainer.step == 0 and not trainer.optimizer.state and trainer.artifacts["verified"]
    phase(f"fresh CUDA training 0/{train.max_steps} steps, {trainer.model.num_params()} parameters")
    print("final loss", trainer.train(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        {"build": build, "train": train}[sys.argv[1]]()
        sys.exit()
    if root.exists() or run.exists():
        raise SystemExit("Use a clean workspace. Existing data/fresh or training run found.")
    root.mkdir(parents=True)
    phase("extract, deduplicate and audit")
    subprocess.run([sys.executable, "-u", Path(__file__).with_name("rebuild.py")], check=True)
    subprocess.run([sys.executable, "-u", __file__, "build"], check=True)
    phase("loading verified dataset")
    subprocess.run([sys.executable, "-u", __file__, "train"], check=True)
    phase("evaluate best checkpoint on validation only")
    subprocess.run(
        [
            ".venv/bin/keith-llm",
            "evaluate",
            "--ckpt",
            run / "best.pt",
            "--device",
            "cuda",
            "--data-dir",
            bins,
            "--tokenizer",
            bins / "tokenizer.json",
            "--out",
            run / "evaluation.json",
        ],
        check=True,
    )
    phase("completed training and evaluation")
