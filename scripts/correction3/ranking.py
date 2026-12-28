"""Compare sentence ranking with the reviewed four-passage baseline."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from score_reviewed import (
    BASE,
    DATA,
    TOKENIZER,
    _inference,
    chat_once,
    cited_answer,
    connect,
    fingerprint,
    search,
)

from keith_llm.retrieval import POOL, ranked_sentence


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    ckpt = args.directory / "best.pt"
    if fingerprint(DATA) != BASE:
        raise ValueError("changed review")
    model, tok, _, _ = _inference(
        argparse.Namespace(ckpt=ckpt, device="cuda", tokenizer=TOKENIZER, allow_unverified=False)
    )

    def generate(prompt):
        return chat_once(model, tok, prompt, max_new_tokens=32, temperature=0).strip()

    report = compare_ranking(generate)
    print(report["counts"])
    (args.directory / "ranking-v2.json").write_text(
        json.dumps(dict(checkpoint=fingerprint(ckpt), **report), indent=2)
    )


def compare_ranking(generate):
    if fingerprint(DATA) != BASE:
        raise ValueError("changed review")
    db = connect()
    results = []
    counts = defaultdict(Counter)
    verify = defaultdict(list)
    for r in map(json.loads, DATA.open()):
        q = r["question"]
        wrong = "dnd_4e" if r["system"] == "dnd5e" else "dnd5e"
        for system in [r["system"], wrong]:
            for mode in ["four", "ranked"]:
                hits = (
                    search(db, system, q, relaxed=True)
                    if mode == "four"
                    else ranked_sentence(db, system, q)
                )
                if any(h["system"] != system for h in hits):
                    raise ValueError("scope mismatch")
                got = cited_answer(hits, q, generate)
                label = mode if system != wrong else mode + "_wrong"
                if "id" in got:
                    verify[got["id"]].append(got)
                available = any(h["id"] == r["source"] and r["evidence"] in h["text"] for h in hits)
                correct = got.get("id") == r["source"] and got["answer"] == r["expected"]
                counts[label].update(
                    total=1,
                    returned=int(bool(hits)),
                    available=int(available),
                    accepted=int("id" in got),
                    correct=int(correct),
                    supported=int(correct and available),
                )
                results.append(dict(index=r["index"], mode=label, hit=got, available=available))
    db.close()
    with (POOL / "train.jsonl").open() as f:
        for doc in map(json.loads, f):
            for h in verify.pop(doc["id"], []):
                if (
                    doc["system"] != h["system"]
                    or doc["source"] != h["source"]
                    or not doc["text"].startswith(h["answer"], h["offset"])
                ):
                    raise ValueError("citation mismatch")
    if verify:
        raise ValueError("missing documents")
    return dict(data=BASE, counts=counts, results=results)


if __name__ == "__main__":
    main()
