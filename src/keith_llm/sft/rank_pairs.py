"""Rank the two answers in each frozen pair by mean response log likelihood."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from keith_llm.artifacts import fingerprint
from keith_llm.cli import _inference
from keith_llm.sft.balanced import ROOT, TOKENIZER, read
from keith_llm.sft.compare import TRANSFER
from keith_llm.sft.loader import tokenize_example


@torch.inference_mode()
def rank(args):
    path = ROOT / "transfer-v1.jsonl"
    if fingerprint(path) != TRANSFER:
        raise ValueError("transfer set changed")
    model, tok, device, _ = _inference(args)
    rows = read(path)
    scores = defaultdict(list)
    for left, right in zip(rows[::2], rows[1::2], strict=True):
        margins = []
        for row, foil in ((left, right), (right, left)):
            losses = []
            for option in (row, foil):
                x, y = tokenize_example(
                    tok, row["instruction"], option["response"], model.cfg.max_seq_len
                )
                _, loss = model(
                    torch.tensor([x], device=device), targets=torch.tensor([y], device=device)
                )
                losses.append(loss.item())
            margins.append(losses[1] - losses[0])
        scores[left["task"]].append(margins)
    args.out.write_text(
        json.dumps(
            dict(checkpoint=fingerprint(args.ckpt), benchmark=TRANSFER, margins=scores), indent=2
        )
    )
    pairs = [p for values in scores.values() for p in values]
    print(sum(m > 0 for p in pairs for m in p), sum(min(p) > 0 for p in pairs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(tokenizer=TOKENIZER, device="cuda", allow_unverified=False)
    rank(parser.parse_args())
