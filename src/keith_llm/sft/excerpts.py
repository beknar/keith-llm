"""Extract short, single-value reading exercises from verified pools."""

import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

ROOT = Path("data/fresh/instructions")
SENTENCE = re.compile(r"(?<=[.!?] )[A-Z][a-z][a-zA-Z0-9 ,’'()+-]{55,200}[a-z0-9]\.(?= )")
VALUE = re.compile(
    r"(?<![\w+-])(?:[1-9]\d?d(?:4|6|8|10|12|20|100)(?: ?[+-] ?\d+)?|"
    r"[1-9]\d{0,3} (?:feet|miles?|yards?|rounds?|days?|minutes?|hours?|turns?|"
    r"seconds?|hit points?|meters?|metres?|gp|credits|points? of damage))\b",
    re.I,
)
BAD = re.compile(
    r"\b(kobold|sentinel|mira|copyright|page|table|glass finch|[A-Z]{3,}|"
    r"[a-z] [a-z] [a-z])\b|2d6 *\+ *3\b"
)
VERB = re.compile(
    r"\b(?:must|can|may|will|takes?|loses?|gains?|lasts?|moves?|deals?|"
    r"suffers?|costs?|has|have|is|are|requires?|spends?|adds?|rolls?)\b",
    re.I,
)


def extracts(text):
    for m in SENTENCE.finditer(text):
        line = m[0]
        if BAD.search(line.lower()) or not VERB.search(line) or re.search(r"\b[A-Z]{3,}\b", line):
            continue
        values = VALUE.findall(line)
        if len(values) == 1 and not re.search(r"\d", line.replace(values[0], "")):
            yield line, values[0]


def extract(split):
    manifest = json.loads((ROOT / "sources/manifest.json").read_text())
    digest = hashlib.sha256()
    counts = Counter()
    rng = random.Random(manifest["seed"])
    out = ROOT / f"candidate/{split}-extract.jsonl"
    with (
        (ROOT / f"sources/{split}.jsonl").open("rb") as f,
        out.with_suffix(".tmp").open("w") as dest,
    ):
        for raw in f:
            digest.update(raw)
            doc = json.loads(raw)
            if manifest["groups"][doc["source_group"]] != split:
                raise ValueError("invalid group")
            lines = list(extracts(doc["text"]))
            for sentence, value in rng.sample(lines, min(10, len(lines))):
                row = dict(
                    source=doc["id"],
                    source_group=doc["source_group"],
                    system=doc["system"],
                    sentence=sentence,
                    value=value,
                )
                print(json.dumps(row), file=dest)
                counts[row["system"]] += 1
    if manifest["files"][split] != digest.hexdigest():
        raise ValueError("source mismatch")
    out.with_suffix(".tmp").replace(out)
    print(split, counts, flush=True)


if __name__ == "__main__":
    for split in ("dev", "train"):
        extract(split)
