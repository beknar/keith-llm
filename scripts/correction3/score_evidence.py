"""Compare raw abstention, extraction and verified citation on identical inputs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from retrieve import FROZEN, TOKENIZER, read

from keith_llm.artifacts import fingerprint
from keith_llm.cli import _inference
from keith_llm.retrieval import UNKNOWN, cited_answer, connect, search
from keith_llm.sft.chat import chat_once


def score(args):
    path = Path(__file__).with_name("questions.json")
    challenge = FROZEN.parent / "evidence/challenge.jsonl"
    if (
        fingerprint(path) != "e54633ff5712cbd912fe8ce356d928913aa8551e170377e02f999d7810eb09c8"
        or fingerprint(challenge)
        != "bf265a1eaa678dd0b1f48aa94400059f1680d9ff44486935b7e03d15190e5525"
        or fingerprint(FROZEN) != "b00aa12ccadafa854e463d410c6a0517fbe924b24c0556d2a858c733b133b6cc"
    ):
        raise ValueError("diagnostics changed")
    model, tok, _, _ = _inference(args)
    counts = defaultdict(Counter)
    results = []

    def generate(prompt):
        return chat_once(model, tok, prompt, max_new_tokens=32, temperature=0).strip()

    def evaluate(label, index, hits, q, ref, source, oracle):
        outputs = []

        def capture(prompt):
            outputs.append(generate(prompt))
            return outputs[-1]

        hit = cited_answer(hits, q, capture)
        raw = outputs[0] if outputs else ""
        legacy = None
        if oracle:
            legacy = generate(
                oracle["text"] + "\n\n" + q + " Quote only the answer from the passage."
            )
        c = counts[label]
        c["total"] += 1
        c["raw_unknown"] += int(raw == UNKNOWN)
        c["accepted"] += int("id" in hit)
        if ref is not None:
            c["source_available"] += int(any(h["id"] == source and ref in h["text"] for h in hits))
            c["exact_with_source"] += int(hit["answer"] == ref and hit.get("id") == source)
            c["exact_text"] += int(raw.split(" [")[0] == ref)
        if legacy is not None:
            c["legacy_correct"] += int(legacy == (ref or UNKNOWN))
        results.append(dict(label=label, index=index, raw=raw, legacy=legacy, hit=hit))

    for i, r in enumerate([] if args.search_only else read(challenge)):
        hits = [
            dict(
                id=p["source"], source=p["source_group"], text=p["text"], system="general", start=0
            )
            for p in r["passages"]
        ]
        oracle = next(h for h in hits if h["id"] == r["source"])
        evaluate(r["task"], i, hits, r["question"], r["reference"], r["source"], oracle)
    db = connect()
    rows = read(FROZEN)
    for key, q in json.loads(path.read_text()).items():
        i = int(key)
        r = rows[i]
        hits = search(db, r["system"], r["query"])
        oracle = next(
            (h for h in hits if h["id"] == r["source"] and r["sentence"] in h["text"]), None
        )
        q += " Give only the quantity or dice expression."
        if oracle:
            evaluate("supplied", i, [oracle], q, r["value"], r["source"], oracle)
        evaluate(
            "search",
            i,
            search(db, r["system"], q.split(" Give only")[0]),
            q,
            r["value"],
            r["source"],
            None,
        )
        for limit in (1, 4):
            natural = q.split(" Give only")[0]
            hits = search(db, r["system"], natural, limit=limit, relaxed=True)
            evaluate(f"relaxed_{limit}", i, hits, q, r["value"], r["source"], None)
            wrong = "dnd_4e" if r["system"] == "dnd5e" else "dnd5e"
            wrong_hits = search(db, wrong, natural, limit=limit, relaxed=True)
            evaluate(f"wrong_{limit}", i, wrong_hits, q, None, None, None)
    db.close()
    print(dict(counts), flush=True)
    args.out.write_text(
        json.dumps(dict(ckpt=fingerprint(args.ckpt), counts=counts, results=results), indent=2)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--search-only", action="store_true")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(device="cuda", tokenizer=TOKENIZER, allow_unverified=False)
    score(parser.parse_args())
