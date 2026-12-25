"""Compare prompts with identical evidence for both questions of each pair."""

import json
from argparse import Namespace
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from evidence import OUT, RAW, SHA, TOKENIZER, fingerprint, normalized, read

from keith_llm.cli import _inference
from keith_llm.retrieval import UNKNOWN, evidence_prompt
from keith_llm.sft.chat import chat_once


def pairs():
    if (
        fingerprint(RAW / "squad_v2") != SHA
        or fingerprint(OUT / "challenge.jsonl")
        != "bf265a1eaa678dd0b1f48aa94400059f1680d9ff44486935b7e03d15190e5525"
    ):
        raise ValueError("diagnostics changed")
    negatives = defaultdict(list)
    seen = {
        normalized(r["question"])
        for split in ("train", "dev")
        for r in read(OUT / f"{split}.jsonl")
        if "question" in r
    }
    for r in pq.read_table(RAW / "squad_v2").to_pylist():
        if not r["answers"]["text"] and normalized(r["question"]) not in seen:
            negatives[r["context"]].append(r)
    for row in read(OUT / "challenge.jsonl"):
        if not row["reference"]:
            continue
        ctx = next(p["text"] for p in row["passages"] if p["source"] == row["source"])
        if negatives[ctx]:
            neg = negatives.pop(ctx)[0]
            yield ctx, row, neg


def main():
    cases = list(pairs())
    ckpt = Path("checkpoints/correction3/evidence/best.pt")
    if fingerprint(ckpt) != "239438a5702543e15533b36972d38250ac01f8689e5f32db3263b72fd799945a":
        raise ValueError("unexpected checkpoint")
    model, tok, _, _ = _inference(
        Namespace(ckpt=ckpt, device="cuda", tokenizer=TOKENIZER, allow_unverified=False)
    )
    rows = []
    counts = defaultdict(Counter)
    for ctx, r, n in cases:
        for mode in ["cited", "quote"]:

            def ask(q, mode=mode, ctx=ctx):
                prompt = (
                    evidence_prompt([ctx], q)
                    if mode == "cited"
                    else ctx + "\n\n" + q + " Quote only the answer from the passage."
                )
                return chat_once(model, tok, prompt, max_new_tokens=32, temperature=0).strip()

            positive = ask(r["question"])
            negative = ask(n["question"])
            correct = positive == r["reference"] + (" [1]" if mode == "cited" else "")
            counts[mode].update(
                total=1,
                exact=int(correct),
                false_abstain=int(positive == UNKNOWN),
                abstain=int(negative == UNKNOWN),
                both=int(correct and negative == UNKNOWN),
            )
            rows.append(
                dict(mode=mode, ids=[r["source"], n["id"]], positive=positive, negative=negative)
            )
    print(counts)
    (ckpt.parent / "pairs.json").write_text(json.dumps(dict(counts=counts, rows=rows), indent=2))


if __name__ == "__main__":
    main()
