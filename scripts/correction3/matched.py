"""Build paired answerability examples only from verified training contexts."""

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
from evidence import (
    BANNED,
    OUT,
    RAW,
    RESERVED,
    SHA,
    TOKENIZER,
    fingerprint,
    group,
    normalized,
    read,
    validate,
    write,
)
from paired import pairs

from keith_llm.retrieval import UNKNOWN, evidence_prompt
from keith_llm.tokenizer.wrapper import KeithTokenizer


def main():
    if (
        fingerprint(RAW / "squad_v2") != SHA
        or fingerprint(OUT / "train.jsonl")
        != "e8b7d830023b58dcca045d30649020f3d7f2d9e058f7bf4e94220f854663a0dc"
        or fingerprint(OUT / "dev.jsonl")
        != "e740c08f547b8f1354993a4c489bc9d485ea392abac37df91830c66b7e7fcea5"
    ):
        raise ValueError("changed evidence data")
    train = read(OUT / "train.jsonl")
    dev = read(OUT / "dev.jsonl")
    reserved = dev + read(OUT / "challenge.jsonl")
    protected = {p["source_group"] for r in reserved for p in [r, *r["passages"]]}
    protected.update(r["source_group"] for r in read(OUT.parent / "lookup.jsonl"))
    seen = {normalized(r["question"]) for r in train + reserved if "question" in r}
    seen.update(normalized(n["question"]) for _, _, n in pairs())
    seen.update(
        normalized(q)
        for q in json.loads(Path(__file__).with_name("questions.json").read_text()).values()
    )
    positives = {}
    for r in train:
        if (
            r.get("reference")
            and r["system"] == "general"
            and r["source_group"].startswith("article/")
        ):
            ctx = next(p for p in r["passages"] if p["source"] == r["source"])
            positives[(r["source_group"], ctx["text"])] = (r, ctx)
    rng = random.Random(417)
    negatives = [r for r in pq.read_table(RAW / "squad_v2").to_pylist() if not r["answers"]["text"]]
    rng.shuffle(negatives)
    tok = KeithTokenizer.load(TOKENIZER)
    batch = []
    for n in negatives:
        key = (group(n["title"]), n["context"])
        q = n["question"].strip()
        if (
            key not in positives
            or not q
            or normalized(q) in seen
            or BANNED.search(q)
            or RESERVED.search(q)
        ):
            continue
        r, ctx = positives.pop(key)
        seen.add(normalized(q))
        for question, value, source in [
            (r["question"], r["reference"], r["source"]),
            (q, None, n["id"]),
        ]:
            row = dict(
                r,
                question=question,
                source=source,
                reference=value,
                passages=[ctx],
                instruction=evidence_prompt([ctx["text"]], question),
                response=f"{value} [1]" if value else UNKNOWN,
                task="cited-positive" if value else "cited-negative",
                generator="matched-v1",
            )
            validate(row, tok, 600)
            batch.append(row)
        if len(batch) == 2048:
            break
    if len(batch) != 2048:
        raise ValueError(len(batch))
    batch += rng.sample([r for r in train if r.get("generator") != "evidence-v1"], 256)
    batch += rng.sample([r for r in train if r.get("reference") and r["system"] != "general"], 256)
    if protected.intersection(
        p["source_group"] for r in batch for p in [r, *r.get("passages", [])]
    ):
        raise ValueError("protected group")
    rng.shuffle(batch)
    write(dict(train=batch, dev=dev), OUT.parent / "matched")
    print(len(batch), len(dev))


if __name__ == "__main__":
    main()
