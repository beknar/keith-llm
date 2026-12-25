"""Pin human-authored sources and replace half the teacher pilot in place."""

import hashlib
import random
import re
import subprocess
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pyarrow.parquet as pq

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES
from keith_llm.sft.balanced import BANNED, TOKENIZER, read, validate, write
from keith_llm.sft.compare import FROZEN, TRANSFER
from keith_llm.tokenizer.wrapper import KeithTokenizer

ROOT = Path("data/correction3")
RAW = ROOT / "authored-sources"
SOURCES = {
    "dolly": (
        "databricks/databricks-dolly-15k",
        "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a",
        "databricks-dolly-15k.jsonl",
        "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec",
        "CC-BY-SA-3.0",
    ),
    "gsm": (
        "openai/gsm8k",
        "740312add88f781978c0658806c59bc2815b9866",
        "main/train-00000-of-00001.parquet",
        "ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d",
        "MIT",
    ),
    "squad": (
        "rajpurkar/squad",
        "7b6d24c440a36b6815f21b70d25016731768db1f",
        "plain_text/train-00000-of-00001.parquet",
        "ea7f52bac024f6b1bdc7aaa2a4ee302cba8c2fdc8d4a235cf18a9a5196b6175b",
        "CC-BY-SA-4.0",
    ),
}


def fetch():
    RAW.mkdir(exist_ok=True, parents=True)
    for key, (repo, rev, name, sha, license_id) in SOURCES.items():
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/"
        path = RAW / key
        for file, dest in ((name, path), ("README.md", RAW / f"{key}.md")):
            if not dest.exists():
                tmp = dest.with_suffix(".partial")
                subprocess.run(["curl", "-fsSL", "--retry", "3", url + file, "-o", tmp], check=True)
                tmp.replace(dest)
        if (
            fingerprint(path) != sha
            or license_id.lower() not in (RAW / f"{key}.md").read_text().lower()
        ):
            raise ValueError(key)
        print(key, sha, flush=True)


RESERVED = re.compile(
    r"\b(?:expedition|endpoints?|inclusive|except|passes it|final holder|"
    r"cipher|means east|means west|trail|vacant|seats?|passengers?|alias|hands? off|"
    r"between|exclusive|exclude|route|codeword|decode|hol[d]er|lyrics|song|poem|music|"
    r"malware|exploit|password|vulnerability)\b",
    re.I,
)
QUOTAS = {
    "squad": 352,
    "gsm": 352,
    "brainstorming": 108,
    "classification": 108,
    "closed_qa": 88,
    "information_extraction": 48,
}


def calculate(expr):
    parts = re.fullmatch(r"(\d{1,8})([+*/-])(\d{1,8})", expr)
    if not parts:
        return None
    a, op, b = parts.groups()
    a, b = int(a), int(b)
    if op == "/":
        return Fraction(a, b) if b else None
    return {"+": a + b, "-": a - b, "*": a * b}[op]


def math_answer(text):
    steps, sep, result = text.rpartition("#### ")
    lines = steps.strip().splitlines()
    if not sep or not result.isdigit() or not 2 <= len(lines) <= 4:
        return None
    for line in lines:
        matches = re.findall(r"<<([^=<>]+)=(\d+)>>(\d+)", line)
        if len(matches) != 1:
            return None
        expr, value, display = matches[0]
        if calculate(expr) != int(value) or value != display:
            return None
    if value != result:
        return None
    return result


def normalized(s):
    return " ".join(re.findall(r"\w+", s.casefold()))


def prepare(key, r):
    ctx = r.get("context", "").strip()
    if key == "gsm":
        q = r["question"].strip() + " Give only the final number."
        answer = math_answer(r["answer"])
        if not answer:
            return
    elif key == "squad":
        q = r["question"].strip()
        answers = r["answers"]
        if len(answers["text"]) != 1:
            return
        answer = answers["text"][0]
        start = answers["answer_start"][0]
        if r["context"][start : start + len(answer)] != answer or len(answer) > 80:
            return
        q += " Quote only the answer from the passage."
    else:
        q, answer = r["instruction"].strip(), r["response"].strip()
        if r["category"] in {"closed_qa", "information_extraction"}:
            if not ctx or normalized(answer) not in normalized(ctx):
                return
        elif ctx:
            return
    if not q or not answer or len(q) > 480 or len(ctx) > 1100 or len(answer) > 200:
        return
    if re.search(
        r"(?i)\b(?:current(?:ly)?|latest|recent(?:ly)?|today|nowadays|personality|"
        r"president|prime minister|as of|qrowth|championships|update|"
        r"alive|extinct|religion|politics)\b",
        q + " " + ctx,
    ):
        return
    if key == "dolly" and re.search(
        r"(?i)\b(?:medical|treatment|injury|diet|health|therapy|"
        r"investment|financial|medicine|diagnosis|drugs?)\b",
        q + ctx,
    ):
        return
    full = q + " " + ctx + " " + answer
    if BANNED.search(full) or RESERVED.search(full) or re.search(r"https?://|\[\d+\]|\ufffd", full):
        return
    return q, ctx, answer


def records(key):
    path = RAW / key
    if fingerprint(path) != SOURCES[key][3]:
        raise ValueError("source changed")
    return read(path) if key == "dolly" else pq.read_table(path).to_pylist()


def build():
    fetch()
    tok = KeithTokenizer.load(TOKENIZER)
    prior = ROOT / "teacher"
    frozen = Path("data/fresh/instructions")
    paths = [
        (prior / "train.jsonl", "e8e42e68bf8981b6a10038cbb4936c75aff204499278e3be2ef2b609185909d5"),
        (prior / "dev.jsonl", "956426cdd9ad679e466f110b0754b6099f8e63628ec35e90542736761850def8"),
        (frozen / "balanced-v3/benchmark.jsonl", FROZEN),
        (frozen / "transfer-v1.jsonl", TRANSFER),
    ]
    for path, digest in paths:
        if fingerprint(path) != digest:
            raise ValueError(path)
    train, dev, bench, transfer = [read(p) for p, _ in paths]
    seen = {normalized(c[1]) for c in CASES}
    for row in train + dev + bench + transfer:
        seen.add(
            normalized(
                row["instruction"] if "instruction" in row else row["messages"][0]["content"]
            )
        )
    selected = []
    counts = Counter()
    rng = random.Random(3743)
    import numpy as np
    from build import OLD, anchors
    from build import ROOT as extended

    blocked = set()
    for file in (OLD / "val.bin", extended / "mix/general.bin"):
        data = np.memmap(file, dtype=np.uint16, mode="r")
        for i in range(0, len(data), 50000):
            blocked.update(anchors(tok.decode(data[i : i + 50100].tolist())))
    groups = set()
    for key, (repo, rev, name, _sha, license_id) in SOURCES.items():
        items = records(key)
        for idx in rng.sample(range(len(items)), len(items)):
            raw = items[idx]
            task = raw.get("category", key)
            if counts[task] >= QUOTAS.get(task, 0):
                continue
            parts = prepare(key, raw)
            if not parts:
                continue
            q, ctx, a = parts
            if not blocked.isdisjoint(anchors(ctx + " " + q)):
                continue
            group = normalized(raw.get("title") or ctx or q)
            if not group or group in groups or normalized(q) in seen:
                continue
            prompt = (ctx + "\n\n" if ctx else "") + q
            if normalized(prompt) in seen:
                continue
            record = dict(
                instruction=prompt,
                response=a,
                task=task,
                system="system-neutral",
                category={"squad": "comprehension", "gsm": "dice"}.get(key, "general"),
                source=f"{repo}@{rev}/{name}#{idx}",
                source_group="authored/" + hashlib.sha256(group.encode()).hexdigest(),
                generator="authored-v1",
                dataset=key,
                index=idx,
                license=license_id,
            )
            validate(record, tok, 2048)
            if record["length"] > 320 or record["supervised_tokens"] > 48:
                continue
            selected.append(record)
            counts[task] += 1
            seen.update([normalized(prompt), normalized(q)])
            groups.add(group)
    if counts != QUOTAS:
        raise ValueError(counts)
    rng.shuffle(selected)
    replaced = Counter()
    for i, row in enumerate(train):
        if row["generator"] == "correction3-pilot-teacher" and replaced[row["task"]] < 96:
            replaced[row["task"]] += 1
            train[i] = selected.pop()
    if selected or len(replaced) != 11 or min(replaced.values()) != 96:
        raise ValueError(replaced)
    write({"train": train, "dev": dev}, ROOT / "authored")
    print(counts)


if __name__ == "__main__":
    build()
