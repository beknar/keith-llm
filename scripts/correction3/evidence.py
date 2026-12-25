"""Build grounded training, validation and independent answerability diagnostics."""

import hashlib
import json
import random
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from authored import RAW, RESERVED, ROOT, normalized, records
from build import ROOT as EXTENDED
from build import anchors

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES
from keith_llm.retrieval import POOL, UNKNOWN, evidence_prompt
from keith_llm.sft.balanced import BANNED, TOKENIZER, read, validate, write
from keith_llm.sft.loader import _record_to_turns
from keith_llm.tokenizer.wrapper import KeithTokenizer

OUT = ROOT / "evidence"
REV = "3ffb306f725f7d2ce8394bc1873b24868140c412"
SHA = "f6da32ffb482ff463ad056477740d1bb284b96a45db3a08bee6a225ca6abf291"
FILE = "squad_v2/train-00000-of-00001.parquet"
BASE = "3db5fd684969db8a475ebe46f67e6f8eda529f665856237057f636ed72c9a452"


def fetch():
    url = f"https://huggingface.co/datasets/rajpurkar/squad_v2/resolve/{REV}/"
    for name, path in [(FILE, RAW / "squad_v2"), ("README.md", RAW / "squad_v2.md")]:
        if not path.exists():
            subprocess.run(["curl", "--retry", "3", "-fsSL", url + name, "-o", path], check=True)
    if (
        fingerprint(RAW / "squad_v2") != SHA
        or "cc-by-sa-4.0" not in (RAW / "squad_v2.md").read_text().lower()
    ):
        raise ValueError("SQuAD source mismatch")


def group(t):
    return "article/" + hashlib.sha256(normalized(t).encode()).hexdigest()


def articles(parent, seen, blocked, rng):
    prior = {r["index"] for r in parent if r.get("dataset") == "squad"}
    titles = {group(r["title"]) for i, r in enumerate(records("squad")) if i in prior}
    seen.update(normalized(r["question"]) for i, r in enumerate(records("squad")) if i in prior)
    data = pq.read_table(RAW / "squad_v2").to_pylist()
    fresh = sorted({group(r["title"]) for r in data} - titles)
    rng.shuffle(fresh)
    assignment = {name: ("challenge" if i < 26 else "dev") for i, name in enumerate(fresh[:52])}
    result = defaultdict(list)
    counts = Counter()
    contexts = Counter()
    rng.shuffle(data)
    for r in data:
        title = group(r["title"])
        split = assignment.get(title, "train")
        ctx, q = r["context"], r["question"].strip()
        a = r["answers"]
        value = a["text"][0] if a["text"] else None
        key = (split, bool(value))
        cap = (7000 if value else 3500) if split == "train" else 160
        if counts[key] >= cap or contexts[ctx] >= 2 or not 100 <= len(ctx) <= 1000:
            continue
        if value is not None:
            start = a["answer_start"][0]
            if not value.strip() or len(value) > 65 or ctx[start : start + len(value)] != value:
                continue
        if not q or normalized(q) in seen or BANNED.search(ctx + q) or RESERVED.search(q):
            continue
        if not blocked.isdisjoint(anchors(ctx)):
            continue
        seen.add(normalized(q))
        contexts[ctx] += 1
        counts[key] += 1
        result[split].append(
            dict(
                text=ctx,
                question=q,
                value=value,
                source_group=title,
                source=r["id"],
                system="general",
                license="CC-BY-SA-4.0",
            )
        )
    print("reading", counts, flush=True)
    if any(counts[s, p] != 160 for s in ("dev", "challenge") for p in (True, False)):
        raise ValueError("insufficient independent articles")
    return result


def rpg(excluded, blocked, seen, rng):
    file = Path("data/fresh/instructions/candidate/train-extract.jsonl")
    if fingerprint(file) != "faa4d7a4ad3e22c6504a6d0fdfedeca61b1fa387ff211764121bd40b81e4af51":
        raise ValueError("wrong extraction pool")
    rows = read(file)
    rng.shuffle(rows)
    candidates = defaultdict(list)
    counts = Counter()
    for row in rows:
        key = row["source_group"]
        s = row["sentence"]
        if key in excluded or counts[key] >= 3 or normalized(s) in seen or BANNED.search(s):
            continue
        if s.count("(") != s.count(")") or re.search(r"\b(fi|fl|ff|p|pg|Th|tion|ing|ers)\b", s):
            continue
        candidates[row["source"]].append(row)
        counts[key] += 1
        seen.add(normalized(s))
    result = []
    digest = hashlib.sha256()
    with (POOL / "train.jsonl").open("rb") as f:
        for raw in f:
            digest.update(raw)
            doc = json.loads(raw)
            for r in candidates.get(doc["id"], []):
                if r["source_group"] != doc["source_group"] or r["system"] != doc["system"]:
                    raise ValueError("incorrect RPG scope")
                s = r["sentence"]
                pos = doc["text"].index(s)
                start = max(0, pos - rng.randint(60, 570))
                text = doc["text"][start : start + rng.randint(800, 1100)]
                if BANNED.search(text) or not blocked.isdisjoint(anchors(text)) or s not in text:
                    continue
                question = (
                    "Fill the blank with just the missing quantity or dice expression. "
                    + s.replace(r["value"], "___")
                )
                result.append(
                    dict(
                        text=text,
                        question=question,
                        value=r["value"],
                        source=r["source"],
                        source_group=r["source_group"],
                        offset=start,
                        system=r["system"],
                        license=doc["license"],
                    )
                )
    if digest.hexdigest() != json.loads((POOL / "manifest.json").read_text())["files"]["train"]:
        raise ValueError("wrong source pool")
    rng.shuffle(result)
    print("RPG pool", len(result), flush=True)
    return result


def make_row(row, other, cited):
    evidence = [row] if other is None else other
    values = [r["text"] for r in evidence]
    q = row["question"]
    a = row["value"]
    if row not in evidence:
        a = None
    if cited:
        prompt = evidence_prompt(values, q)
        target = f"{a} [{evidence.index(row) + 1}]" if a else UNKNOWN
    else:
        prompt = values[0] + "\n\n" + q + " Quote only the answer from the passage."
        target = a or UNKNOWN
    return dict(
        instruction=prompt,
        response=target,
        category="grounding",
        task=("cited" if cited else "quote") + ("-positive" if a else "-negative"),
        generator="evidence-v1",
        question=q,
        reference=a,
        source=row["source"],
        source_group=row["source_group"],
        system=row["system"],
        license=row["license"],
        passages=[{k: v for k, v in r.items() if k not in ("question", "value")} for r in evidence],
    )


def build():
    fetch()
    rng = random.Random(41867)
    tok = KeithTokenizer.load(TOKENIZER)
    parent_path = ROOT / "authored/train.jsonl"
    if (
        fingerprint(parent_path)
        != "e6e13e6bed0f34e13f9b7efb0e0aad3b9d4b6cfe898f617d9ae08f5553720de7"
    ):
        raise ValueError("parent mismatch")
    parent = read(parent_path)
    lookup = read(ROOT / "lookup.jsonl")
    baseline = Path("data/fresh/instructions")
    prior = read(baseline / "balanced-v3/train.jsonl") + read(baseline / "balanced-v3/dev.jsonl")
    questions = read(baseline / "balanced-v3/benchmark.jsonl") + read(
        baseline / "transfer-v1.jsonl"
    )
    seen = {normalized(case[1]) for case in CASES}
    for row in prior + questions + parent:
        seen.add(
            normalized(row["instruction"] if "instruction" in row else _record_to_turns(row)[0][0])
        )
        if "sentence" in row:
            seen.add(normalized(row["sentence"]))
    blocked = set()
    for r in lookup:
        blocked.update(anchors(r["sentence"]))
        seen.add(normalized(r["sentence"]))
    import numpy as np

    for path in (EXTENDED / "mix/general.bin", Path("data/fresh/tokens/val.bin")):
        stream = np.memmap(path, dtype=np.uint16, mode="r")
        for i in range(0, len(stream), 50000):
            blocked.update(anchors(tok.decode(stream[i : i + 50100].tolist())))
    pools = articles(parent, seen, blocked, rng)
    excluded = {r["source_group"] for r in lookup + prior + questions if "source_group" in r}
    domain = rpg(excluded, blocked, seen, rng)
    eligible = [r for r in parent if r["source_group"] not in {q["source_group"] for q in lookup}]
    sets = {"train": rng.sample(eligible, 2048), "dev": [], "challenge": []}
    for split, pool in pools.items():
        for i, r in enumerate(pool):
            cited = split != "train" or i % 3 != 0
            passages = [r]
            if cited and i % 2 == 0:
                other = rng.choice(pool)
                if other["source_group"] == r["source_group"] or (
                    r["value"] and r["value"] in other["text"]
                ):
                    continue
                passages.append(other)
                rng.shuffle(passages)
            sample = make_row(r, passages, cited)
            validate(sample, tok, 2048)
            if sample["length"] <= 600:
                sets[split].append(sample)
    dev_groups = set()
    for r in domain:
        if len(dev_groups) >= 300:
            break
        dev_groups.add(r["source_group"])
    for split in ("train", "dev"):
        pool = [r for r in domain if (r["source_group"] in dev_groups) == (split == "dev")]
        n = min(len(pool), 6000 if split == "train" else 300)
        for i, r in enumerate(pool[:n]):
            other = rng.choice(pool)
            if other["source_group"] == r["source_group"] or r["value"] in other["text"]:
                continue
            neg = i % 4 == 0
            cited = i % 5 in (0, 1)
            passages = [other] if neg else [r]
            if cited and not neg:
                passages.append(other)
                rng.shuffle(passages)
            sample = make_row(r, passages, cited)
            validate(sample, tok, 2048)
            if sample["length"] <= 600:
                sets[split].append(sample)
    unique = set()
    for split, rows in sets.items():
        kept = []
        for row in rows:
            if row.get("generator") == "evidence-v1":
                key = normalized(row["question"])
                if key in unique:
                    continue
                unique.add(key)
            kept.append(row)
        rows[:] = kept
        rng.shuffle(rows)
        print(split, len(rows), Counter(r["task"] for r in rows if r["category"] == "grounding"))
    write(sets, OUT)


if __name__ == "__main__":
    build()
