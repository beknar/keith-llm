"""Score the expanded pilot privately and prepare a blinded writing review."""

import csv
import json
import random
from collections import Counter
from pathlib import Path

from benchmark import run

from keith_llm.artifacts import fingerprint
from keith_llm.retrieval import UNKNOWN
from keith_llm.sft.balanced import read

ROOT = Path("checkpoints/hybrid")
OUT = ROOT / "expanded-v2"


def review():
    items = []
    prompts = read(Path("data/fresh/instructions/balanced-v3/benchmark.jsonl"))
    for folder in [ROOT / "nf4-tuned-v1", OUT]:
        rows = json.loads((folder / "benchmark.json").read_text())["results"]
        for r in rows:
            i = r["index"]
            if prompts[i]["task"] == "human":
                items.append((folder.name, i, prompts[i]["instruction"], r["result"]["answer"]))
    if len(items) != 24:
        raise ValueError("incomplete review")
    random.Random(4407).shuffle(items)

    def safe(text):
        return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text

    with (OUT / "writing.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "prompt",
                "answer",
                "goal_0_1",
                "choice_0_1",
                "consequence_0_1",
                "coherence_0_2",
                "originality_0_2",
                "approve_yes_no",
                "notes",
            ]
        )
        for j, (_, _, q, a) in enumerate(items, 1):
            writer.writerow([j, safe(q), safe(a), *([""] * 7)])
    (OUT / "writing-key.json").write_text(json.dumps([r[:2] for r in items]))


def qualify(bot):
    if not (OUT / "benchmark.json").exists():
        run(bot, OUT, batch_size=8)
    if not (OUT / "writing.csv").exists():
        review()
    src = Path("data/correction3/reviewed-v2.jsonl")
    if fingerprint(src) != "a24feb6b7b5333d0306fc477f86566f88e9c70a5e8ca37b3101ef0c625873219":
        raise ValueError("changed references")
    results = []
    counts = Counter()
    for r in read(src):
        wrong = "dnd_4e" if r["system"] == "dnd5e" else "dnd5e"
        hit = bot.ask(r["question"], r["system"])
        negative = bot.ask(r["question"], wrong)
        if "id" in negative and negative["system"] != wrong:
            raise ValueError("scope mismatch")
        counts.update(
            correct=int(hit["answer"] == r["expected"] and hit.get("id") == r["source"]),
            wrong_accepted=int(negative["answer"] != UNKNOWN),
        )
        results.append(dict(index=r["index"], hit=hit, wrong=negative))
    names = [
        "Ivory Brook",
        "Coral Horizon",
        "North Bells",
        "Lunar Shard",
        "Fern Keep",
        "Golden Heather",
        "Wild Quartz",
        "Dusty Gale",
        "River Bloom",
        "Iron Wren",
    ]
    questions = []
    targets = []
    for i in range(40):
        obj = ["boat", "guild", "sword", "fortress"][i // 10]
        new = names[i % 10]
        old = names[(i + 3) % 10]
        history = [
            (f"I call my {obj} {old}.", "Understood."),
            (f"I renamed my {obj} to {new}.", "Understood."),
        ]
        questions.append(
            (f"What do I call my {obj} now? Reply with only the name.", history, False)
        )
        targets.append(new)
    answers = []
    for i in range(0, 40, 8):
        answers.extend(bot.backend.batch(questions[i : i + 8], 32))
    counts["recall"] = sum(
        a.casefold() == b.casefold() for a, b in zip(answers, targets, strict=True)
    )
    from keith_llm.hybrid import route
    from keith_llm.sft.compare import grade

    prompts = read(Path("data/fresh/instructions/balanced-v3/benchmark.jsonl"))
    copied = [r for r in prompts if "instruction" in r and route(r["instruction"])[0] == "extract"]
    raw = []
    for i in range(0, len(copied), 8):
        raw.extend(
            bot.backend.batch([(r["instruction"], [], False) for r in copied[i : i + 8]], 64)
        )
    counts["raw_copy"] = sum(
        grade(a, r["response"])["exact"] for a, r in zip(raw, copied, strict=True)
    )
    counts["copy_total"] = len(copied)
    (OUT / "copy.json").write_text(json.dumps(raw))
    print(counts, flush=True)
    (OUT / "controls.json").write_text(
        json.dumps(dict(counts=counts, results=results, recall=answers), indent=2)
    )
