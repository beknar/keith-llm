"""Generate a bounded factual pilot from the frozen SFT source pools."""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES
from keith_llm.sft.format import build_prompt
from keith_llm.tokenizer.wrapper import KeithTokenizer

HEADER = re.compile(
    r"(?m)^([^\n]{2,75})\n\n[TSMLHG] [^\n]+\nArmor Class (\d+)\n"
    r"Hit Points (\d+) \((\d+)d(\d+)(?: ([+-]) (\d+))?\)\nSpeed "
)
ATTACK = re.compile(
    r"(?m)^([^\n]{2,48})\n\n(?:Melee(?: or Ranged)?|Ranged) Weapon Attack: [+-]\d+ to hit"
)
WEAPONS = {
    "club",
    "dagger",
    "greatclub",
    "handaxe",
    "javelin",
    "light hammer",
    "mace",
    "quarterstaff",
    "sickle",
    "spear",
    "light crossbow",
    "dart",
    "shortbow",
    "sling",
    "battleaxe",
    "flail",
    "glaive",
    "greataxe",
    "greatsword",
    "halberd",
    "lance",
    "longsword",
    "maul",
    "morningstar",
    "pike",
    "rapier",
    "scimitar",
    "shortsword",
    "trident",
    "war pick",
    "warhammer",
    "whip",
    "blowgun",
    "hand crossbow",
    "heavy crossbow",
    "longbow",
    "net",
}
TASKS = ("weapons", "attacks", "threshold", "remaining_hp", "dice")
VERSION = "bestiary-v3"
# Preserve sampled subjects when revising wording.
SAMPLE_VERSION = "bestiary-v2"


def blocks(text):
    """Bound every extraction by a creature header, including unsupported blocks."""
    sections = re.split(r"(?m)(?=^[^\n]+\n\n[TSMLHG] [^\n]+\nArmor Class )", text)
    for section in sections:
        match = HEADER.match(section)
        if not match:
            continue
        name, ac, hp, count, sides, sign, bonus = match.groups()
        n, d = int(count), int(sides)
        modifier = int(bonus or 0) * (-1 if sign == "-" else 1)
        if n < 1 or d not in (4, 6, 8, 10, 12, 20) or n * (d + 1) // 2 + modifier != int(hp):
            continue
        if re.search(r"\b(kobolds?|sentinels?)\b|[<>#{}]", name, re.I):
            continue
        attacks = list(dict.fromkeys(a.strip() for a in ATTACK.findall(section)))
        weapons = [a for a in attacks if a.casefold() in WEAPONS]
        yield dict(
            name=name.strip(),
            ac=int(ac),
            hp=int(hp),
            count=n,
            sides=d,
            modifier=modifier,
            attacks=attacks,
            weapons=weapons,
        )


def question(fact, task, rng, dev=False):
    name = fact["name"]

    def pick(a, b, c):
        return c if dev else rng.choice([a, b])

    if task in ("weapons", "attacks"):
        names = fact[task]
        if not names or len(names) > 5:
            return None
        noun = "weapon" if task == "weapons" else "weapon attack"
        label = f"{len(names)} {noun}s" if len(names) > 1 else f"one {noun}"
        prompt = pick(
            f"Name {label} used by {name} in fifth edition.",
            f"I'm running a 5e encounter with {name}. List {label} it can use.",
            f"Give me {label} from the 5e stat block for {name}.",
        )
        if len(names) > 1 and any("," in name for name in names):
            return prompt + " Give one per line.", "\n".join(names)
        return prompt, ", ".join(names)
    if task == "remaining_hp":
        hp = fact["hp"]
        if hp < 3:
            return None
        damage = rng.randint(1, hp - 1)
        if (hp, damage) == (17, 6):
            return None
        return pick(
            f"{name} has {hp} HP and loses {damage}. How many HP remain? Give a number.",
            f"Subtract {damage} damage from {hp} HP for {name}. Return just the number.",
            f"Track HP for {name}. Starting HP {hp}, damage taken {damage}. Number left?",
        ), str(hp - damage)
    if task == "threshold":
        ac = fact["ac"]
        total = ac + rng.choice([-4, -3, -2, -1, 0, 0, 1, 2])
        return pick(
            f"Against {name} (AC {ac}), an attack totals {total}. Ties hit. Answer hit or miss.",
            f"An attack hits on {ac} or higher against {name}. The result is {total}. Hit or miss?",
            f"{name} has AC {ac}. Meet or beat it to hit. Is a total of {total} a hit or miss?",
        ), ("Hit" if total >= ac else "Miss")
    if task != "dice":
        raise ValueError(f"unknown pilot task {task}")
    n, d, m = fact["count"], fact["sides"], fact["modifier"]
    if (n, d, m) == (2, 6, 3):
        return None
    extra = f" plus {m}" if m > 0 else (f" minus {-m}" if m else "")
    dice = "die" if n == 1 else "dice"
    return pick(
        f"For {name}, roll {n} {dice} with {d} sides{extra}. Write only the dice notation.",
        f"Write the HP formula for {name} in dice notation only. Use {n} {d}-sided {dice}{extra}.",
        f"Express the hit dice of {name} compactly. Roll {n} {dice} of {d} sides{extra}.",
    ), f"{n}d{d}" + (f"{m:+d}" if m else "")


def candidates(path, manifest, split):
    seen = set()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for line in stream:
            digest.update(line)
            rec = json.loads(line)
            if manifest["groups"].get(rec["source_group"]) != split:
                raise ValueError("source outside assigned pool")
            if rec["system"] != "dnd5e" or rec["doc_type"] != "bestiary":
                continue
            for fact in blocks(rec["text"]):
                key = fact["name"].casefold()
                if key in seen:
                    continue
                seen.add(key)
                yield rec["id"], rec["source_group"], fact
    if digest.hexdigest() != manifest["files"][split]:
        raise ValueError("source pool fingerprint mismatch")


def select(pool, split, manifest, tok, limit):
    rng = random.Random(f"{SAMPLE_VERSION}:{manifest['seed']}:{split}")
    by_task = defaultdict(list)
    blocked = {c[1].casefold() for c in CASES}
    for doc, group, fact in pool:
        for task in TASKS:
            pair = question(fact, task, rng, dev=split == "dev")
            if not pair:
                continue
            prompt, answer = pair
            if prompt.casefold() in blocked or any(x in prompt + answer for x in ("<|", "###")):
                continue
            supervised = len(tok.encode(answer)) + 1
            if 1 + len(tok.encode(build_prompt(prompt))) + supervised > manifest["context"]:
                continue
            by_task[task].append(
                dict(
                    instruction=prompt,
                    response=answer,
                    task=task,
                    system="dnd5e",
                    source=doc,
                    source_group=group,
                    generator=VERSION,
                    subject=fact["name"],
                    supervised_tokens=supervised,
                )
            )
    used = set()
    selected = []
    group_counts = Counter()
    answers = Counter()
    for task in TASKS:
        rng.shuffle(by_task[task])
    for _ in range(limit):
        for task in TASKS:
            options = by_task[task]
            while options:
                row = options.pop()
                key = row["subject"].casefold()
                group = row["source_group"]
                answer = row["response"].casefold()
                if key in used or group_counts[group] >= limit:
                    continue
                cap = (limit + 1) // 2 if task == "threshold" else max(2, limit // 8)
                if answers[(task, answer)] >= cap:
                    continue
                used.add(key)
                selected.append(row)
                group_counts[group] += 1
                answers[(task, answer)] += 1
                break
    rng.shuffle(selected)
    return selected


def build(sources, tokenizer, out):
    manifest = json.loads((sources / "manifest.json").read_text())
    if not manifest["artifacts"].get("verified"):
        raise ValueError("unverified source provenance")
    if fingerprint(tokenizer, "sha1") != manifest["artifacts"]["tokenizer_sha1"]:
        raise ValueError("tokenizer mismatch")
    tok = KeithTokenizer.load(tokenizer)
    result = {}
    held = set()
    for split, limit in (("dev", 15), ("train", 120)):
        pool = list(candidates(sources / f"{split}.jsonl", manifest, split))
        if split == "dev":
            held = {fact["name"].casefold() for _, _, fact in pool}
        else:
            pool = [r for r in pool if r[2]["name"].casefold() not in held]
        rows = select(pool, split, manifest, tok, limit)
        counts = Counter(r["task"] for r in rows)
        if set(counts) != set(TASKS):
            raise ValueError(f"incomplete pilot coverage for {split}: {counts}")
        result[split] = rows
    out.mkdir(parents=True, exist_ok=False)
    report = dict(
        generator=VERSION,
        seed=manifest["seed"],
        source_manifest=fingerprint(sources / "manifest.json"),
        base_sha256=manifest["base_sha256"],
        artifacts=manifest["artifacts"],
    )
    for split, rows in result.items():
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        report[split] = dict(
            sha256=fingerprint(path),
            examples=len(rows),
            groups=len({r["source_group"] for r in rows}),
            tasks=Counter(r["task"] for r in rows),
            threshold_answers=Counter(r["response"] for r in rows if r["task"] == "threshold"),
            supervised_tokens={
                task: sum(r["supervised_tokens"] for r in rows if r["task"] == task)
                for task in TASKS
            },
        )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=Path("data/fresh/instructions/sources"))
    parser.add_argument("--tokenizer", type=Path, default=Path("data/fresh/tokens/tokenizer.json"))
    parser.add_argument("--out", type=Path, default=Path("data/fresh/instructions/factual-v3"))
    print(json.dumps(build(**vars(parser.parse_args())), indent=2))
