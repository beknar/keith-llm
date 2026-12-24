"""Assemble and audit local SFT splits and a separate question set."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES
from keith_llm.sft.creative import acceptable, request
from keith_llm.sft.excerpts import ROOT, extracts
from keith_llm.sft.exercises import exercise
from keith_llm.sft.loader import _record_to_turns, tokenize_conversation
from keith_llm.tokenizer.wrapper import KeithTokenizer

TOKENIZER = Path("data/fresh/tokens/tokenizer.json")
QUOTAS = dict(
    rules=6000,
    equipment=4500,
    dice=3000,
    conversation=4500,
    general=3000,
    world=3000,
    adventure=6000,
)
BANNED = re.compile(
    r"<\||###|\b(?:kobold|sentinel|glass finch|mira|silver lantern|brass key)\b|2d6\s*\+\s*3\b",
    re.I,
)


def read(path):
    with path.open() as f:
        return [json.loads(line) for line in f]


def validate(row, tok, limit):
    turns = _record_to_turns(row)
    if "messages" in row and [m["role"] for m in row["messages"]] != ["user", "assistant"] * len(
        turns
    ):
        raise ValueError("invalid conversation")
    if not turns or any(not s.strip() or BANNED.search(s) for turn in turns for s in turn):
        raise ValueError("empty or reserved content")
    x, y = tokenize_conversation(tok, turns, limit)
    n = sum(len(tok.encode(a.strip())) + 1 for _, a in turns)
    if n != sum(t != -1 for t in y) or y[-1] != tok.eos_id:
        raise ValueError("truncated answer")
    row.update(supervised_tokens=n, length=len(x) + 1)
    return turns


def reading(row, i):
    sentence = row["sentence"]
    value = row["value"]
    if (sentence, value) not in extracts(". " + sentence + " "):
        raise ValueError("invalid extract")
    system = row["system"]
    kind = "dice expression" if re.match(r"\d+d", value, re.I) else "quantity with its unit"
    requests = [
        f"Copy just the {kind} from this {system} passage: {sentence}",
        f"{system}: {sentence}\nWhich {kind} is written here? Quote it exactly.",
        f"Read this excerpt ({system}). Return only the {kind}.\n{sentence}",
        f"{sentence}\nFrom the {system} text above, extract the {kind} verbatim.",
    ]
    return dict(
        row,
        instruction=requests[i % 4],
        response=value,
        category="rules",
        task=kind,
        generator="reading-v1",
    )


def scene(row):
    prompt, place, role, obj, task, seed = request(row["split"], row["category"], row["index"])
    answer = row["response"]
    if (prompt, seed, task, "scene/" + place) != (
        row["instruction"],
        row["seed"],
        row["task"],
        row["source_group"],
    ) or not acceptable(answer, role, obj):
        raise ValueError("invalid scene")
    # Keep open prose prompts when specific narrative beats cannot be verified.
    if row["category"] == "adventure":
        goal = [
            "Give me a short adventure idea.",
            "Pitch a tabletop encounter.",
            "Outline a playable scene.",
            "Write a quest hook.",
        ][row["index"] % 4]
        if row["index"] % 5 == 0:
            dc = seed % 13 + 6
            prompt += (
                f" Add a house check: roll a d20 against {dc}, ties succeed. State both outcomes."
            )
            answer += (
                f"\nHouse check: roll a d20. On {dc} or higher, the party gains the "
                "initiative. Otherwise, the opposition acts first."
            )
    else:
        goal = [
            "Describe a detail of local life.",
            "Add a short setting note for the GM.",
            "Write a short piece of local lore.",
        ][row["index"] % 3]
    if task.startswith(("Write a playable opening", "Create an NPC")):
        goal = task
    return dict(row, instruction=prompt.replace(task, goal), response=answer, task=goal)


def reserve_questions():
    for setting in (
        "a kite festival",
        "an underwater opera",
        "a bridge of ice",
        "an orchard in orbit",
        "a drowned archive",
        "a walking city",
        "a silent bazaar",
        "a crowded embassy",
        "a forest of clocks",
        "a moonlit reservoir",
        "a sunken temple",
        "a volcanic forge",
    ):
        yield dict(
            instruction=(
                f"Set a quest at {setting}. Include a goal, a risky choice and a consequence."
            ),
            category="adventure",
            system="system-neutral",
            task="human",
            source_group="review/" + setting,
        )


def assemble(preview=False):
    manifest = json.loads((ROOT / "sources/manifest.json").read_text())
    pilot = ROOT / "factual-v3"
    report = json.loads((pilot / "report.json").read_text())
    if (
        report["source_manifest"] != fingerprint(ROOT / "sources/manifest.json")
        or fingerprint(TOKENIZER, "sha1") != manifest["artifacts"]["tokenizer_sha1"]
    ):
        raise ValueError("artifact mismatch")
    tok = KeithTokenizer.load(TOKENIZER)
    rows = defaultdict(list)
    groups = {}
    variants = {}
    seen = {q.casefold() for _, q, _, _ in CASES}
    used = set()
    counts = defaultdict(Counter)
    rng = random.Random(1337)

    def add(split, row):
        key = row["source_group"]
        if groups.get(key, split) != split:
            return False
        if row["task"] == "human":
            question = row["instruction"]
        else:
            turns = validate(row, tok, manifest["context"])
            question = turns[0][0]
        variant = row.get("variant")
        if variant and variants.setdefault(variant, split) != split:
            return False
        if question.casefold() in seen:
            return False
        seen.add(question.casefold())
        groups[key] = split
        rows[split].append(row)
        counts[split][row["category"]] += 1
        return True

    for split in ("dev", "train"):
        path = pilot / f"{split}.jsonl"
        if fingerprint(path) != report[split]["sha256"]:
            raise ValueError("pilot mismatch")
        for row in read(path):
            category = dict(remaining_hp="dice", dice="dice", threshold="rules").get(
                row["task"], "equipment"
            )
            if not add(split, dict(row, category=category)):
                raise ValueError("pilot collision")
    for split in ("dev", "train"):
        pool = read(ROOT / f"candidate/{split}-extract.jsonl")
        rng.shuffle(pool)
        buckets = defaultdict(list)
        for row in pool:
            if manifest["groups"][row["source_group"]] != split:
                raise ValueError("misassigned excerpt")
            line = row["sentence"]
            if (
                not BANNED.search(line)
                and line.count("(") == line.count(")")
                and not re.search(
                    (
                        r"\b(?:fi|fl|ff|ffi|Th|th|suff|ers|tion|tions|ing|p|pg|etc|Fig)\b|"
                        "[a-z]- [a-z]|  "
                    ),
                    line,
                )
            ):
                buckets[row["system"]].append(row)
        per_group = Counter()
        for dest, goal, cap in (
            [("benchmark", 140, 5), ("dev", 90, 3)] if split == "dev" else [("train", 3000, 3)]
        ):
            selected = 0
            for i in range(max(map(len, buckets.values()))):
                for bucket in buckets.values():
                    if i >= len(bucket):
                        continue
                    row = bucket[i]
                    key = row["source_group"]
                    sentence = row["sentence"].casefold()
                    if per_group[key] >= cap or sentence in used:
                        continue
                    if add(dest, reading(row, selected)):
                        per_group[key] += 1
                        used.add(sentence)
                        selected += 1
                    if selected == goal:
                        break
                if selected == goal:
                    break
            if selected != goal:
                raise ValueError("insufficient excerpts")
    for row in reserve_questions():
        add("benchmark", row)
    for split, targets in (
        ("benchmark", dict(rules=12, equipment=16, dice=16, conversation=24, general=16)),
        ("dev", {k: v // 30 for k, v in QUOTAS.items()}),
        ("train", QUOTAS),
    ):
        for category, goal in targets.items():
            if category in ("adventure", "world"):
                continue
            i = 0
            target = goal + counts[split][category] if split == "benchmark" else goal
            while counts[split][category] < target:
                if i > target * 10:
                    raise ValueError("exhausted tasks")
                row = exercise(category, i, split)
                i += 1
                if not BANNED.search(json.dumps(row)):
                    add(split, row)
    for raw in read(ROOT / "candidate/v2.jsonl"):
        split = raw["split"]
        category = raw["category"]
        goal = QUOTAS[category] // (100 if split == "dev" else 1)
        if counts[split][category] >= goal:
            continue
        row = scene(raw)
        if not BANNED.search(row["response"]):
            add(split, row)
    for split in rows:
        random.Random(f"1337/{split}").shuffle(rows[split])
        print(split, counts[split], len({r["system"] for r in rows[split]}))
    if not preview and (
        counts["train"] != QUOTAS or len(rows["dev"]) != 790 or len(rows["benchmark"]) != 236
    ):
        raise ValueError("incomplete allocation")
    return rows


def write(rows, out):
    out.mkdir(exist_ok=False)
    report = {}
    for split, batch in rows.items():
        path = out / f"{split}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in batch))
        tokens = Counter()
        for row in batch:
            tokens[row["category"]] += row.get("supervised_tokens", 0)
        report[split] = dict(
            sha256=fingerprint(path),
            examples=len(batch),
            categories=Counter(r["category"] for r in batch),
            systems=Counter(r["system"] for r in batch),
            tokens=tokens,
            max_length=max(r.get("length", 0) for r in batch),
            tasks=Counter(r["task"] for r in batch),
        )
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "balanced-v1")
    args = parser.parse_args()
    write(assemble(args.preview), args.out)
