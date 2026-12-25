"""Compare approved teacher wording with direct prompts on exactly the same scenarios."""

import json
import random
import re
from pathlib import Path

from teacher import FORMATS, ROOT, TASKS, valid

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES
from keith_llm.sft.balanced import BANNED, TOKENIZER, read, validate, write
from keith_llm.sft.compare import FROZEN, TRANSFER
from keith_llm.sft.exercises import ACTIONS, FIRST, GEAR, LAST
from keith_llm.sft.loader import _record_to_turns
from keith_llm.tokenizer.wrapper import KeithTokenizer

DIRECT = {
    "cost": "{hero} gets {count} items at {rate} coins each. Calculate the bill.",
    "option": "Name both actions in order for {hero}: {move}, {alt}.",
    "survive": (
        "{hero} carries a {first} and a {second}. The {first} breaks. Name the working weapon."
    ),
    "order": "Sort these words alphabetically: {first}, {second}, {third}.",
    "middle": "Return the middle word: {first}, {second}, {third}.",
    "double": "Write {first} twice with a single space between copies.",
    "author": "A note from {hero} to {friend} mentions a {first}. Who wrote it?",
    "change": "What is the current name of the {object}?",
    "hp": "{hero} has {hp} HP and loses {loss}. How many remain?",
    "recall": "Repeat the name of the {object}.",
    "gear": "List both weapons carried by the {hero} in order: {first}, {second}.",
}
PARENT = Path("data/fresh/instructions/balanced-v3")


def scenario(task, i, pattern):
    rng = random.Random(f"pilot3/{task}/{i}")
    hero, friend = [
        a + " " + b for a, b in zip(rng.sample(FIRST, 2), rng.sample(LAST, 2), strict=True)
    ]
    first, second, third = rng.sample(GEAR, 3)
    if task == "double":
        first = hero
    move, alt = rng.sample(ACTIONS, 2)
    rate, count = rng.randint(2, 21), rng.randint(2, 12)
    hp = rng.randint(5, 55)
    loss = rng.randint(1, hp - 1)
    if (hp, loss) == (17, 6):
        return None
    obj = rng.choice(["ship", "club", "castle", "village", "carriage", "boat", "bistro", "shop"])
    category = TASKS[task][0]
    values = dict(
        hero=hero,
        friend=friend,
        first=first,
        second=second,
        third=third,
        move=move,
        alt=alt,
        rate=rate,
        count=count,
        hp=hp,
        loss=loss,
        object=obj,
    )
    answers = dict(
        cost=str(rate * count),
        option=f"{move}, {alt}",
        survive=second,
        order=", ".join(sorted((first, second, third))),
        middle=second,
        double=f"{first} {first}",
        author=hero,
        change=friend,
        hp=str(hp - loss),
        recall=hero,
        gear=f"{first}, {second}",
    )
    q = re.sub(r"\ba axe\b", "an axe", pattern.format(**values))
    fmt = FORMATS[category]
    if task == "order":
        fmt = "Use a comma and space between words."
    if task == "double":
        fmt = "Preserve both words of the name in each copy."
    turns = []
    if task in ("change", "recall"):
        turns.append((f"Our {obj} is named {hero}.", "Got it."))
        if task == "change":
            turns.append((f"Change its name to {friend}.", "Updated."))
    turns.append((q + " " + fmt, answers[task]))
    return dict(
        category=category,
        task=task,
        generator="correction3-pilot",
        system="system-neutral",
        source=str(i),
        source_group=f"pilot3/{task}/{i}",
        messages=[
            dict(role=role, content=value)
            for turn in turns
            for role, value in zip(("user", "assistant"), turn, strict=True)
        ],
    )


def build():
    bank = json.loads(Path(__file__).with_name("reviewed.json").read_text())
    tok = KeithTokenizer.load(TOKENIZER)
    transfer = PARENT.parent / "transfer-v1.jsonl"
    for path, sha in [
        (PARENT / "benchmark.jsonl", FROZEN),
        (transfer, TRANSFER),
        (
            PARENT / "train.jsonl",
            "34700ba2b73a5c8232a32f4006aafadf99304a47ac6bfbfc91035bf065151805",
        ),
        (PARENT / "dev.jsonl", "956426cdd9ad679e466f110b0754b6099f8e63628ec35e90542736761850def8"),
    ]:
        if fingerprint(path) != sha:
            raise ValueError(path)
    dev = read(PARENT / "dev.jsonl")
    old = read(PARENT / "train.jsonl")
    seen = {q.casefold() for _, q, _, _ in CASES}
    for row in old + dev + read(PARENT / "benchmark.jsonl") + read(transfer):
        seen.add(
            (
                row["instruction"] if "instruction" in row else row["messages"][0]["content"]
            ).casefold()
        )
    replay = random.Random(333).sample(old, 4032)
    groups = {"direct": replay.copy(), "teacher": replay.copy()}
    for task, choices in bank.items():
        if not all(valid(task, q) for q in choices):
            raise ValueError(task)
        n = 0
        for i in range(10000):
            pair = [scenario(task, i, p) for p in [DIRECT[task], choices[n % len(choices)]]]
            if None in pair or BANNED.search(json.dumps(pair)):
                continue
            keys = {r["messages"][0]["content"].casefold() for r in pair}
            if keys & seen:
                continue
            seen.update(keys)
            for label, row in zip(groups, pair, strict=True):
                row["generator"] += "-" + label
                validate(row, tok, 2048)
                groups[label].append(row)
            n += 1
            if n == 192:
                break
        if n != 192:
            raise ValueError((task, n))
    for label, rows in groups.items():
        random.Random(131).shuffle(rows)
        write(dict(train=rows, dev=dev), ROOT / label)
    for a, b in zip(*groups.values(), strict=True):
        assert a["source_group"] == b["source_group"]
        assert [t[1] for t in _record_to_turns(a)] == [t[1] for t in _record_to_turns(b)]


if __name__ == "__main__":
    build()
