"""Replace repetitive synthetic exercises with paired instruction contrasts."""

import json
import random
from collections import Counter

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES
from keith_llm.sft.balanced import BANNED, ROOT, TOKENIZER, read, validate, write
from keith_llm.sft.compare import TRANSFER
from keith_llm.sft.exercises import ACTIONS, FIRST, GEAR, LAST
from keith_llm.sft.revised import HASHES, WORDS
from keith_llm.tokenizer.wrapper import KeithTokenizer

PARENT = ROOT / "balanced-v2"
TRAIN = "0f46a368be903e4957fe08aa89bf71d0484d5aeab22ae9c6d61afd234b7e8d72"
KINDS = ("boundary", "direction", "damage", "notation", "skill", "kit", "memory", "rewrite")
CATEGORIES = ("rules", "rules", "dice", "dice", "equipment", "equipment", "conversation", "general")


def contrast(kind, index):
    rng = random.Random(f"contrast-v3/{kind}/{index}")
    choose = rng.choice
    name = choose(FIRST) + " " + choose(LAST)
    town = choose(["Outpost", "Keep", "Hall", "Post", "Arena"]) + " " + name
    x = rng.randint(3, 48)
    y = rng.randint(1, x - 1)
    a, b, c = rng.sample(ACTIONS, 3)
    u, v, w = rng.sample(GEAR, 3)
    ask = choose(
        ["Decide the result.", "How did I do?", "What is the outcome?", "Resolve my check."]
    )
    fmt = choose(
        [
            "Reply success or failure.",
            "One word: success or failure.",
            "Use only success or failure.",
            "Say either success or failure.",
        ]
    )
    history = []
    if kind == "boundary":
        if x == 12:
            return []
        event = choose(
            [
                f"I scored {x} against a target of {x}.",
                f"Roll: {x}. Difficulty: {x}.",
                f"The target was {x} and I rolled exactly {x}.",
            ]
        )
        positive, negative = choose(
            [
                ("Matching the target works.", "Matching the target fails."),
                ("Meeting the target is enough.", "You must beat the target."),
                ("A tie counts as a win.", "A tie counts as a loss."),
                ("Equal results pass.", "Equal results fail."),
            ]
        )
        layout = choose(["{rule} {event} {ask}", "{event} {rule} {ask}", "{ask} {event} {rule}"])
        cases = [
            (f"At {town}: " + layout.format(event=event, rule=rule, ask=ask) + " " + fmt, ans)
            for rule, ans in [(positive, "success"), (negative, "failure")]
        ]
    elif kind == "direction":
        if (x, y) == (40, 37):
            return []
        event = choose(
            [
                f"Threshold {x}, result {y}.",
                f"My roll was {y} against {x}.",
                f"I got {y}. The cutoff is {x}.",
            ]
        )
        low, high = choose([("lower", "higher"), ("below", "above"), ("under", "over")])
        layout = (
            choose(
                [
                    "{event} Only results {word} than the cutoff pass.",
                    "To succeed, score {word} than the threshold. {event}",
                ]
            )
            if low == "lower"
            else choose(
                [
                    "{event} Success requires a roll {word} the threshold.",
                    "Roll {word} the cutoff to pass. {event}",
                ]
            )
        )
        cases = [
            (f"{town} rules: " + layout.format(event=event, word=word) + " " + fmt, ans)
            for word, ans in [(low, "success"), (high, "failure")]
        ]
    elif kind == "damage":
        if (x, y) == (17, 6):
            return []
        event = choose(
            [
                f"{name} has {x} HP.",
                f"Current health for {name}: {x} HP.",
                f"Start {name} at {x} hit points.",
            ]
        )
        minus, plus = choose(
            [
                (f"Lose {y} HP.", f"Gain {y} HP."),
                (f"Take {y} damage.", f"Heal {y} damage."),
                (f"Subtract {y}.", f"Add {y}."),
            ]
        )
        end = choose(["What is the new total?", "How much health now?", "Update the hit points."])
        cases = [
            (f"{event} {change} {end} Number only.", str(n))
            for change, n in [(minus, x - y), (plus, x + y)]
        ]
    elif kind == "notation":
        n = rng.randint(2, 12)
        s = choose([4, 6, 8, 10, 12])
        m = rng.randint(1, 12)
        if (n, s, m) == (2, 6, 3):
            return []
        text = choose(
            [
                f"{WORDS[n]} {WORDS[s]}-sided dice",
                f"{n} dice with {s} faces apiece",
                f"{WORDS[n]} dice of {s} sides each",
                f"{n}d{s}",
            ]
        )
        ask = choose(
            [
                "Use compact RPG notation for",
                "Give just the dice formula for",
                "Write the standard dice code for",
                "Convert to dice shorthand:",
            ]
        )
        mod = choose([WORDS[m], str(m)])
        cases = [
            (f"{ask} {text} {word} {mod}.", f"{n}d{s}{op}{m}")
            for word, op in [("plus", "+"), ("minus", "-")]
        ]
    elif kind == "skill":
        layout = choose(
            [
                "{name} knows {a} and {b}. What can they do?",
                "Available moves for {name}: {a}, {b}. List the moves.",
                "The only options for {name} are {a} or {b}. Name both.",
                "Read the action card for {name} [{a} / {b}]. Which actions are shown?",
            ]
        )
        cases = [
            (layout.format(name=name, a=a, b=t) + " Keep the order.", f"{a}, {t}") for t in (b, c)
        ]
    elif kind == "kit":
        layout = choose(
            [
                "{name} carries these weapons: {u}, {v}. What are they?",
                "List the arms in this entry: {name} — {u} and {v}.",
                "Which weapons are recorded for {name}? Inventory: {u} / {v}.",
                "From the loadout ({u}, {v}), identify both weapons for {name}.",
            ]
        )
        cases = [
            (layout.format(name=name, u=u, v=t) + " Preserve order.", f"{u}, {t}") for t in (v, w)
        ]
    elif kind == "memory":
        obj = choose(["boat", "company", "vessel", "tavern", "wagon", "castle", "mount", "crew"])
        intro = choose(
            [
                "I call my {obj} {name}.",
                "Our {obj} goes by {name}.",
                "I picked {name} as the name of my {obj}.",
                "My {obj}'s name is {name}.",
            ]
        )
        q = choose(
            [
                "What did I call it?",
                "Remind me what I named the {obj}.",
                "Repeat the name I chose.",
                "What was my {obj} called again?",
            ]
        ).format(obj=obj)
        ack = choose(["Understood.", "All right.", "Got it.", "Okay."])
        other = choose([word for word in FIRST if word != name.split()[0]]) + " " + name.split()[1]
        history = [(intro.format(obj=obj, name=t), ack) for t in (name, other)]
        cases = [(q + " Name only.", t) for t in (name, other)]
    else:
        place = choose(["quay", "bakery", "pass", "watchtower", "fountain", "courthouse"])
        ask = choose(
            [
                "Retell this in different words.",
                "Say the same thing another way.",
                "Reword the scene.",
                "Paraphrase in a single sentence.",
            ]
        )
        cases = [
            (
                f"{ask} {name} {verb} a {v} beside the {place}.",
                f"Near the {place}, {name} {synonym} a {v}.",
            )
            for verb, synonym in [("discovered", "found"), ("concealed", "hid")]
        ]
        cases = [(q.replace("a axe", "an axe"), ans.replace("a axe", "an axe")) for q, ans in cases]
    rows = []
    for j, (q, answer) in enumerate(cases):
        turns = ([history[j]] if history else []) + [(q, answer)]
        messages = [
            dict(role=role, content=value)
            for pair in turns
            for role, value in zip(("user", "assistant"), pair, strict=True)
        ]
        rows.append(
            dict(
                messages=messages,
                category=CATEGORIES[KINDS.index(kind)],
                task=kind,
                source_group=f"contrast/{kind}/{index}",
                source=str(index),
                generator="contrast-v3",
                system="system-neutral",
            )
        )
    return rows


def build():
    manifest = json.loads((ROOT / "sources/manifest.json").read_text())
    if fingerprint(TOKENIZER, "sha1") != manifest["artifacts"]["tokenizer_sha1"]:
        raise ValueError("tokenizer mismatch")
    rows = {}
    for split, digest in dict(HASHES, train=TRAIN).items():
        path = PARENT / f"{split}.jsonl"
        if fingerprint(path) != digest:
            raise ValueError("parent mismatch")
        rows[split] = read(path)
    path = ROOT / "transfer-v1.jsonl"
    if fingerprint(path) != TRANSFER:
        raise ValueError("transfer set changed")
    reserved = read(path) + rows["dev"] + rows["benchmark"]
    seen = {q.casefold() for _, q, _, _ in CASES}
    for row in reserved + rows["train"]:
        q = row["instruction"] if "instruction" in row else row["messages"][0]["content"]
        seen.add(q.casefold())
    blocked = {r.get("variant") for r in reserved}
    tok = KeithTokenizer.load(TOKENIZER)
    retained = []
    drop = Counter(rules=2000, equipment=2500, conversation=3000, general=2500, dice=2000)
    for row in rows["train"]:
        cat = row["category"]
        if row["generator"] == "exercise-v1" and drop[cat]:
            drop[cat] -= 1
        else:
            retained.append(row)
    for kind in KINDS:
        count = 0
        for i in range(20000):
            pair = contrast(kind, i)
            if not pair or BANNED.search(json.dumps(pair)):
                continue
            keys = [r["messages"][0]["content"].casefold() for r in pair]
            if seen.intersection(keys) or len(set(keys)) != 2:
                continue
            if any(r["messages"][-1]["content"] in blocked for r in pair):
                continue
            for row in pair:
                validate(row, tok, manifest["context"])
            seen.update(keys)
            retained.extend(pair)
            count += 1
            if count == 750:
                break
        if count != 750:
            raise ValueError(kind)
    if len(retained) != 30000:
        raise ValueError(drop)
    random.Random(7331).shuffle(retained)
    rows["train"] = retained
    write(rows, ROOT / "balanced-v3")


if __name__ == "__main__":
    build()
