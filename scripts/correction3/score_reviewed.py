"""Score accepted RPG answers against fixed retrieved passage evidence."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.cli import _inference
from keith_llm.retrieval import UNKNOWN, cited_answer, connect, search
from keith_llm.sft.balanced import TOKENIZER
from keith_llm.sft.chat import chat_once

DATA = Path("data/correction3/reviewed-v2.jsonl")
BASE = "a24feb6b7b5333d0306fc477f86566f88e9c70a5e8ca37b3101ef0c625873219"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    if fingerprint(DATA) != BASE:
        raise ValueError("reviewed answers changed")
    rows = list(map(json.loads, DATA.open()))
    model, tok, _, _ = _inference(
        argparse.Namespace(ckpt=a.ckpt, device="cuda", tokenizer=TOKENIZER, allow_unverified=False)
    )
    db = connect()
    counts = defaultdict(Counter)
    results = []

    def generate(prompt):
        return chat_once(model, tok, prompt, max_new_tokens=32, temperature=0).strip()

    for r in rows:
        hits = search(db, r["system"], r["question"], limit=4, relaxed=True)
        matching = next((h for h in hits if h["id"] == r["source"]), None)
        supplied = dict(
            id=r["source"], source="reviewed-v2", system=r["system"], text=r["evidence"], start=0
        )
        predictions = {}
        for mode, ctx in (("supplied", [supplied]), ("retrieved", hits)):
            got = cited_answer(ctx, r["question"], generate)
            predictions[mode] = got
            c = counts[mode]
            c["total"] += 1
            c["accepted"] += int("id" in got)
            c["exact"] += int(got.get("answer") == r["expected"])
            c["exact_source"] += int(
                got.get("answer") == r["expected"] and got.get("id") == r["source"]
            )
            c["abstained"] += int(got["answer"] == UNKNOWN)
        results.append(
            dict(
                index=r["index"],
                expected=r["expected"],
                supplied=predictions["supplied"],
                retrieved=predictions["retrieved"],
                expected_source_available=bool(matching),
                retrieved_ids=[h["id"] for h in hits],
            )
        )
    db.close()
    a.out.write_text(
        json.dumps(
            dict(data=BASE, checkpoint=fingerprint(a.ckpt), counts=counts, results=results),
            indent=2,
        )
    )
    print(dict(counts), flush=True)


if __name__ == "__main__":
    main()
