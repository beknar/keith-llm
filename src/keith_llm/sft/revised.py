"""Second SFT mix, retaining the original development and benchmark records."""

import json
import random
import re
from collections import Counter

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES
from keith_llm.sft.balanced import BANNED, ROOT, TOKENIZER, read, validate, write
from keith_llm.sft.compare import FROZEN
from keith_llm.sft.creative import ROLES
from keith_llm.sft.exercises import ACTIONS, FIRST, GEAR, LAST
from keith_llm.sft.loader import _record_to_turns
from keith_llm.sft.pilot import candidates
from keith_llm.tokenizer.wrapper import KeithTokenizer

PARENT = ROOT / "balanced-v1"
HASHES = {
    "benchmark": FROZEN,
    "dev": "956426cdd9ad679e466f110b0754b6099f8e63628ec35e90542736761850def8",
    "train": "e6b0e712591dd4ef530a4132f11f46bdd37201c8bafd98bf837ff62f6aa379f2",
}
WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()


def scenario(i):
    rng = random.Random(f"reason-v2/{i}")
    pick = rng.choice
    role = pick(ROLES)
    name = pick(FIRST) + " " + pick(LAST)
    x, y, z = rng.sample(range(1, 51), 3)
    a, b, c = rng.sample(ACTIONS, 3)
    gear, other = rng.sample(GEAR, 2)
    kind = i % 18
    history = []
    variant = None
    if kind < 5:
        cat = "dice"
        if kind == 0:
            if (x + y, y) == (17, 6):
                return None
            q = pick(
                [
                    f"The {role} has {x + y} HP. Subtract {y} damage. Show the calculation.",
                    f"Work out the health left after a {y} point hit on {name} ({x + y} HP).",
                ]
            )
            answer = f"{x + y} - {y} = {x} HP"
        elif kind == 1:
            q = pick(
                [
                    f"{name} collects {x} silver and then {y} more. Give the total.",
                    f"What is {x} plus {y}? Just the sum.",
                ]
            )
            answer = str(x + y)
        elif kind == 2:
            q = f"My d100 showed {x}. I get +{y} and need at least {z}. Show the total and outcome."
            answer = f"{x} + {y} = {x + y}. " + ("Success." if x + y >= z else "Failure.")
        elif kind == 3:
            n = rng.randrange(2, 11)
            s = pick([4, 6, 8, 10, 12])
            m = rng.randrange(1, 13)
            sign = pick(["+", "-"])
            variant = f"{n}d{s}{sign}{m}"
            op = "plus" if sign == "+" else "minus"
            q = pick(
                [
                    f"Convert to dice notation: {WORDS[n]} d{s} dice {op} {WORDS[m]}.",
                    f"Express {WORDS[n]} {WORDS[s]}-sided dice {op} {m} as a dice formula.",
                ]
            )
            answer = variant
        else:
            q = f"A party has {x} rations. Each day uses {y}. How many complete days can it cover?"
            answer = f"{x // y} full days, with {x % y} rations left."
    elif kind < 9:
        cat = "rules"
        if kind == 5:
            n = rng.randint(1, 100)
            limit = rng.randint(2, 99)
            if (limit, n) == (40, 37):
                return None
            q = pick(
                [
                    f"A skill succeeds below {limit} on d100. {name} rolled {n}. Explain.",
                    f"Percentile check for the {role}: strictly under {limit} is a pass. Roll {n}.",
                ]
            )
            answer = (
                f"Success. {n} is below {limit}."
                if n < limit
                else f"Failure. {n} is not below {limit}."
            )
        elif kind == 6:
            q = f"Each roll of {z} or more counts. Results: {x}, {z}, {y}. Count successes."
            answer = str(1 + int(x > z) + int(y > z))
        elif kind == 7:
            q = f"{name} moves {x} spaces per action. How many actions to move {y} spaces?"
            answer = str((y + x - 1) // x)
        else:
            q = (
                f"A ward cancels the first {x} damage each turn. "
                f"Hits of {y} and {z} land this turn. How much gets through?"
            )
            answer = f"{y + z} incoming, {min(x, y + z)} blocked, {max(0, y + z - x)} taken."
    elif kind < 12:
        cat = "equipment"
        if kind == 9:
            q = f"Our {role} can {a}, {b} or {c}. List the available actions in that order."
            answer = f"{a}, {b}, {c}"
        elif kind == 10:
            q = f"{name} has a {gear} and a {other}. The {gear} breaks. Which weapon still works?"
            answer = other
        else:
            q = f"The {role} sheet says HP {x}, speed {y}, weapon {gear}. What is the armor rating?"
            answer = "The sheet does not specify an armor rating."
    elif kind < 15:
        cat = "conversation"
        subject = pick(
            ["inn", "guild", "caravan", "airship", "island", "horse", "squad", "fortress"]
        )
        history = [
            (
                pick(
                    [
                        f"I named my {subject} {name}.",
                        f"Remember {name} as the name of our {subject}.",
                    ]
                ),
                pick(["Understood.", "Got it.", "I'll remember that."]),
            )
        ]
        if kind == 13:
            history.append((f"Our {role} is carrying a {gear}.", f"The {role} has a {gear}."))
        if kind == 14:
            new = pick(FIRST) + " " + pick(LAST)
            if name == new:
                return None
            history.append((f"Rename the {subject} to {new}.", "Updated."))
            name = new
        q = pick(
            [
                f"What's the {subject} called? Just its name.",
                f"Remind me of the {subject} name.",
                "Repeat the current name only.",
            ]
        )
        answer = name
    else:
        cat = "general"
        place = pick(
            ["harbor", "courtyard", "orchard", "market", "shrine", "mill", "tower", "gate"]
        )
        if kind == 15:
            q = f"Rephrase this sequence: {name} arrived at the {place} before the {role} left."
            answer = f"The {role} was still at the {place} when {name} arrived."
        elif kind == 16:
            q = f"Change to active voice: The {gear} was carried to the {place} by {name}."
            answer = f"{name} carried the {gear} to the {place}."
        else:
            q = f"Combine these: {name} visited the {place}. The purpose was to meet the {role}."
            answer = f"{name} went to the {place} to meet the {role}."
    messages = [
        dict(role=r, content=re.sub(r"\ba ([aeiou])", r"an \1", s))
        for pair in history + [(q, answer)]
        for r, s in zip(("user", "assistant"), pair, strict=True)
    ]
    return dict(
        category=cat,
        task=f"reason-{kind}",
        generator="reason-v2",
        source=str(i),
        source_group=f"reason/{name}",
        system="system-neutral",
        messages=messages,
        variant=variant,
    )


def additional_facts(manifest, subjects, excluded):
    pool = list(candidates(ROOT / "sources/train.jsonl", manifest, "train"))
    random.Random(7331).shuffle(pool)
    for doc, group, f in pool:
        name = f["name"]
        if name.casefold() in subjects or group in excluded:
            continue
        attacks = f["attacks"]
        if not attacks:
            continue
        if f["weapons"]:
            q = f"In the fifth-edition stat block for {name}, name one listed weapon."
            answer = f["weapons"][0]
        else:
            q = f"Name one weapon attack in the fifth-edition entry for {name}."
            answer = attacks[0]
        yield dict(
            category="equipment",
            task="one-attack",
            generator="bestiary-v4",
            source=doc,
            source_group=group,
            system="dnd5e",
            subject=name,
            instruction=q,
            response=answer,
        )


def build():
    for split, sha in HASHES.items():
        if fingerprint(PARENT / f"{split}.jsonl") != sha:
            raise ValueError("parent mismatch")
    manifest = json.loads((ROOT / "sources/manifest.json").read_text())
    pilot = json.loads((ROOT / "factual-v3/report.json").read_text())
    if (
        fingerprint(ROOT / "sources/manifest.json") != pilot["source_manifest"]
        or fingerprint(TOKENIZER, "sha1") != manifest["artifacts"]["tokenizer_sha1"]
    ):
        raise ValueError("source identity mismatch")
    tok = KeithTokenizer.load(TOKENIZER)
    rows = {s: read(PARENT / f"{s}.jsonl") for s in HASHES}
    held = rows["dev"] + rows["benchmark"]
    excluded = {r["source_group"] for r in held}
    subjects = {r["subject"].casefold() for r in rows["train"] + held if "subject" in r}
    caps = Counter(adventure=800, world=400)
    training = []
    for row in rows["train"]:
        cat = row["category"]
        if cat in caps:
            if not caps[cat]:
                continue
            caps[cat] -= 1
        training.append(row)
    rows["train"] = training
    variants = {r.get("variant") for r in held + training}
    seen = {q.casefold() for _, q, _, _ in CASES}
    for row in held + training:
        if row["task"] != "human":
            seen.add(_record_to_turns(row)[0][0].casefold())
        else:
            seen.add(row["instruction"].casefold())

    def add(row):
        if row is None or BANNED.search(json.dumps(row)):
            return False
        question = _record_to_turns(row)[0][0].casefold()
        var = row.get("variant")
        if question in seen or (var and var in variants) or row["source_group"] in excluded:
            return False
        validate(row, tok, manifest["context"])
        seen.add(question)
        variants.add(var)
        training.append(row)
        return True

    facts = 0
    for row in additional_facts(manifest, subjects, excluded):
        facts += int(add(row))
        if facts == 600:
            break
    counts = Counter()
    for i in range(50000):
        k = i % 18
        if counts[k] < 400 and add(scenario(i)):
            counts[k] += 1
        if sum(counts.values()) == 7200:
            break
    if len(training) != 30000:
        raise ValueError((facts, counts))
    random.Random(7331).shuffle(training)
    write(rows, ROOT / "balanced-v2")


if __name__ == "__main__":
    build()
