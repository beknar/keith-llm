"""An order-only comparison against the frozen human-authored mix."""

import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from keith_llm.artifacts import fingerprint
from keith_llm.sft.balanced import read, write

ROOT = Path("data/correction3")
STAGES = ["general", "comprehension", "dice", "rpg", "conversation", "creative", "consolidation"]
QUOTAS = [600, 600, 600, 600, 580, 130]


def skill(r):
    if r["category"] in {"world", "adventure"}:
        return "creative"
    if r["generator"] == "reading-v1":
        return "comprehension"
    if r["category"] in {"equipment", "rules"}:
        return "rpg"
    return r["category"]


def schedule(rows):
    rng = random.Random(3217)
    pool = list(range(len(rows)))
    rng.shuffle(pool)
    blocks = []
    for name, count in zip(STAGES[:-1], QUOTAS, strict=True):
        chosen = [i for i in pool if skill(rows[i]) == name][:count]
        if len(chosen) != count:
            raise ValueError(name)
        used = set(chosen)
        pool = [i for i in pool if i not in used]
        blocks.append(chosen)
    prior = set()
    for name, block in zip(STAGES[:-1], blocks, strict=True):
        for earlier in sorted(prior):
            available = [i for i in pool if skill(rows[i]) == earlier][:24]
            block.extend(available)
            used = set(available)
            pool = [i for i in pool if i not in used]
        need = 800 - len(block)
        block.extend(pool[:need])
        del pool[:need]
        prior.add(name)
        rng.shuffle(block)
    blocks.append(pool)
    sequence = [i for block in blocks for i in block]
    if sorted(sequence) != list(range(6144)):
        raise ValueError("invalid stage coverage")
    return sequence, {
        k: Counter(skill(rows[i]) for i in block) for k, block in zip(STAGES, blocks, strict=True)
    }


def build():
    source = ROOT / "authored"
    if (
        fingerprint(source / "train.jsonl")
        != "e6e13e6bed0f34e13f9b7efb0e0aad3b9d4b6cfe898f617d9ae08f5553720de7"
    ):
        raise ValueError("control mismatch")
    rows = read(source / "train.jsonl")
    seq, report = schedule(rows)
    # Invert the existing trainer's one-epoch permutation. This keeps its
    # seed, initialization, schedule, validation and resume behavior unchanged.
    order = np.random.default_rng(1337).permutation(len(rows))
    arranged = [rows[seq[i]] for i in np.argsort(order)]
    out = ROOT / "curriculum"
    write(dict(train=arranged, dev=read(source / "dev.jsonl")), out)
    (out / "stages.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    build()
