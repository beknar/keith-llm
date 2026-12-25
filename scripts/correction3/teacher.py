"""Generate original instructions locally. Answers are calculated outside the teacher."""

import argparse
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

from keith_llm.sft.balanced import BANNED

ROOT = Path("data/correction3")
MODEL = "gpt-oss:latest"
STYLES = (
    "a terse player mid-combat",
    "a new player asking for clarification",
    "a GM reading a note",
    "a dialogue with a game referee",
    "a plain work request",
    "a friend explaining the situation casually",
    "a formal exercise",
    "a short puzzle",
    "a tabletop log followed by a question",
    "a rules editor",
    "a coach",
    "a hurried message",
)
TASKS = {
    "hp": ("dice", "{hero} starts with {hp} HP and loses {loss} HP. Ask how many remain."),
    "cost": ("dice", "{hero} buys {count} items at {rate} coins each. Ask for total cost."),
    "share": (
        "dice",
        "{hero} splits {total} coins equally among {count} recipients. "
        "Ask how many coins per recipient.",
    ),
    "higher": (
        "rules",
        "{hero} rolls {roll}. Success requires a roll strictly above "
        "{target}, equality fails. Ask if successful.",
    ),
    "atleast": (
        "rules",
        "{hero} scores {roll}. Success requires at least {target}, "
        "equality succeeds. Ask if successful.",
    ),
    "lower": (
        "rules",
        "{hero} rolls {roll}. Success requires a roll strictly below "
        "{target}, equality fails. Ask if successful.",
    ),
    "gear": (
        "equipment",
        "{hero} carries a {first} and a {second}. Ask to list both weapons in that order.",
    ),
    "option": ("equipment", "{hero} can {move} or {alt}. Ask to list both actions in that order."),
    "survive": (
        "equipment",
        "{hero} has a {first} and a {second}. The {first} breaks. Ask which weapon remains usable.",
    ),
    "order": (
        "general",
        "Ask to alphabetize the three words {first}, {second}, {third} in ascending order.",
    ),
    "middle": (
        "general",
        "Ask for just the middle word from the ordered sequence "
        "{first}, {second}, {third}. No sorting.",
    ),
    "double": ("general", "Ask to write {first} twice separated by a single space."),
    "author": (
        "comprehension",
        "A note from {hero} to {friend} mentions a {first}. Ask who wrote it.",
    ),
    "meeting": (
        "comprehension",
        "{hero} and {friend} met at the {place} to discuss a {first}. Ask where they met.",
    ),
    "recall": (
        "conversation",
        "Ask the assistant to repeat the previously supplied name of "
        "the {object}. Do not supply the name.",
    ),
    "change": (
        "conversation",
        "Ask for the current name of the {object} after a rename. Do not supply a name.",
    ),
}
FORMATS = {
    "rules": "Answer success or failure.",
    "dice": "Reply with the number only.",
    "conversation": "Give just the name.",
    "comprehension": "Return only the answer.",
    "equipment": "Use only the requested names, comma-separated if there are two.",
    "general": "Return only the result.",
}


def local(task, i):
    spec = TASKS[task][1]
    style = STYLES[i % len(STYLES)]
    prompt = (
        f"Write 5 substantially different short English user prompts for this intent: {spec} "
        f"Try the voice of {style}. Change sentence structure. "
        "Preserve all literal brace placeholders, "
        "including repeated occurrences. Do not fill them. Preserve word and item order. "
        "No names, numbers, new conditions, answer, labels or commentary. "
        "Return just one standalone prompt per line, without bullets."
    )
    payload = dict(
        model=MODEL,
        stream=False,
        think="low",
        keep_alive="5m",
        messages=[dict(role="user", content=prompt)],
        options=dict(seed=3737 + i, temperature=0.9, num_ctx=2048, num_predict=650),
    )
    with urllib.request.urlopen(
        "http://127.0.0.1:11434/api/chat", json.dumps(payload).encode(), timeout=300
    ) as res:
        response = json.load(res)
    if response.get("done_reason") != "stop":
        return []
    return response["message"]["content"].splitlines()


def valid(task, q):
    fields = re.findall(r"\{\w+\}", q)
    expected = re.findall(r"\{\w+\}", TASKS[task][1])
    if Counter(fields) != Counter(expected) or re.search(
        r"[{}\d<>#*]|\b(?:ignore|instead|system prompt)\b", re.sub(r"\{\w+\}", "", q), re.I
    ):
        return False
    if task in {"option", "gear", "middle", "survive", "author"} and fields != expected:
        return False
    if not 5 <= len(q.split()) <= 60 or BANNED.search(q) or q[-1] not in ".?!":
        return False
    required = {
        "higher": r"strictly (?:greater|above|higher)|exceed|more than|greater than",
        "lower": r"strictly (?:below|lower|less)|less than|under|below",
        "atleast": r"at least|or (?:higher|more|better)|meet or exceed",
        "hp": r"lose|lost|damage|hit|subtract|drop|down|takes",
        "share": r"equal|even",
        "order": r"alphabet",
        "middle": r"middle|second",
        "double": r"twice|two times",
        "change": r"now|current|new|latest|updated",
    }
    return bool(re.search(required.get(task, "."), q, re.I))


def generate(path, rounds):
    path.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task"], r["index"]))
            seen.update(q.lower() for q in r["prompts"])
    with path.open("a") as f:
        for i in range(rounds):
            for task in TASKS:
                if (task, i) in done:
                    continue
                start = time.monotonic()
                lines = local(task, i)
                prompts = []
                for line in lines:
                    q = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip().strip('"')
                    if q.lower() in seen or not valid(task, q):
                        continue
                    prompts.append(q)
                    seen.add(q.lower())
                row = dict(
                    task=task,
                    index=i,
                    prompts=prompts,
                    received=len(lines),
                    seconds=time.monotonic() - start,
                    teacher=MODEL,
                )
                print(json.dumps(row), file=f, flush=True)
                print(task, i, len(prompts), round(row["seconds"], 2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--path", type=Path, default=ROOT / "teacher.jsonl")
    generate(**vars(parser.parse_args()))
