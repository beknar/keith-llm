"""Freeze training-source lookup questions, then compare closed-book and assisted answers."""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.retrieval import UNKNOWN, answer, connect, search
from keith_llm.sft.balanced import BANNED, TOKENIZER, read
from keith_llm.sft.excerpts import ROOT, extracts

OUT = Path("data/correction3")
FROZEN = OUT / "lookup.jsonl"


def freeze():
    used = {
        r.get("sentence")
        for split in ("train", "dev", "benchmark")
        for r in read(ROOT / f"balanced-v3/{split}.jsonl")
    }
    seen = set()
    rows = read(ROOT / "candidate/train-extract.jsonl")
    random.Random(31722).shuffle(rows)
    counts = Counter()
    with FROZEN.open("x") as f:
        for r in rows:
            s = r["sentence"]
            if (
                counts[r["system"]] >= 5
                or s in used
                or BANNED.search(s)
                or r["source_group"] in seen
                or (s, r["value"]) not in extracts(". " + s + " ")
            ):
                continue
            r["query"] = s.replace(r["value"], "___")
            counts[r["system"]] += 1
            seen.add(r["source_group"])
            used.add(s)
            print(json.dumps(r), file=f)
    print(counts, fingerprint(FROZEN))


def evaluate(args):
    if fingerprint(FROZEN) != "b00aa12ccadafa854e463d410c6a0517fbe924b24c0556d2a858c733b133b6cc":
        raise ValueError("lookup questions changed")
    from keith_llm.cli import _inference
    from keith_llm.sft.chat import chat_once

    db = connect()
    model, tok, _, _ = _inference(args)

    def generate(prompt):
        return chat_once(model, tok, prompt, max_new_tokens=32, temperature=0)

    results = []
    counts = Counter()
    for i, row in enumerate(read(FROZEN)):
        system = row["system"]
        query = row["query"]
        prompt = "Fill the blank with just the missing quantity or dice expression. " + query
        hits = search(db, system, query)
        support = any(h["id"] == row["source"] and row["sentence"] in h["text"] for h in hits)
        wrong = "dnd_4e" if system == "dnd5e" else "dnd5e"
        wrong_hits = search(db, wrong, query)
        if any(h["system"] != wrong or h["id"] == row["source"] for h in wrong_hits):
            raise ValueError("cross-system citation")
        missing = search(db, system, query + " zzunrecordedterm")
        closed = generate(prompt)
        assisted = answer(hits, prompt, generate, masked=query)
        negative = answer(wrong_hits, prompt, generate, masked=query)
        missing_answer = answer(missing, prompt, generate, masked=query)
        exact = assisted["answer"] == row["value"]
        correct_source = assisted.get("id") == row["source"]
        counts.update(
            dict(
                total=1,
                retrieved=int(support),
                closed=int(closed == row["value"]),
                assisted=int(exact),
                supported=int(exact and correct_source and support),
                abstained=int(assisted["answer"] == UNKNOWN),
                wrong_abstain=int(negative["answer"] == UNKNOWN),
                missing_abstain=int(missing_answer["answer"] == UNKNOWN),
            )
        )
        results.append(
            dict(index=i, closed=closed, assisted=assisted, wrong=negative, support=support)
        )
        if (i + 1) % 20 == 0:
            print(counts, flush=True)
    args.out.write_text(
        json.dumps(
            dict(
                questions=fingerprint(FROZEN),
                ckpt=fingerprint(args.ckpt),
                counts=counts,
                results=results,
            ),
            indent=2,
        )
    )
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--ckpt", type=Path)
    p.add_argument("--out", type=Path)
    p.set_defaults(device="cuda", tokenizer=TOKENIZER, allow_unverified=False)
    args = p.parse_args()
    if args.freeze:
        freeze()
    elif args.ckpt and args.out:
        evaluate(args)
    else:
        p.error("--freeze or --ckpt and --out required")
