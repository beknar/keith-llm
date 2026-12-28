"""Frozen routing and quality evaluation for the local assistant."""

import json
import subprocess
import time
from pathlib import Path
from statistics import median

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES, HISTORY, score
from keith_llm.sft.compare import (
    FROZEN,
    TRANSFER,
    _record_to_turns,
    grade,
    pair_scores,
    read,
    summarize,
)

QUESTIONS = {
    28: "How long does arranging access to a crystal ball or scrying spell take "
    "outside a national crisis in Aundair?",
    30: "How long can the creature stave off darker impulses after succeeding on the saving throw?",
    32: "How much time must pass before a lingering Negative Level requires a Fortitude save?",
    33: "What is the radius of the mountebank's smoothtalking against hostile beings?",
    34: "How many rounds does the effect continue after the bardic music ends?",
    35: "How far do hurricanes typically move per day?",
    36: "What reward does the academy offer for locating the missing scouts and "
    "learning about the hand?",
    39: "How long is the hall that slopes gently downward to the north?",
    40: "What is the maximum duration per caster level once the spell is triggered?",
    41: "What sonic damage per level does the ray deal on a successful ranged touch attack?",
    42: "How much damage does each punch from the stone fists inflict?",
    43: "How much damage does the adjacent tarantula inflict if the Agility roll fails?",
}
MIX = [
    ("general", "Calculate 63 minus 9. Digits only.", "dnd5e", "54"),
    ("general", "I have 48 coins and give 15 away. How many remain? Digits only.", None, "33"),
    ("general", "What is the capital of Iceland? Just the name.", None, "Reykjavik"),
    ("general", "Alphabetize bat, axe, crown. Use commas and spaces.", "dnd_4e", "axe, bat, crown"),
    (
        "general",
        "A ranger walks 12 miles east and 5 west. How far east is she? Answer in miles.",
        "dnd5e",
        "7 miles",
    ),
    ("general", "Which is larger, 49 or 52? Digits only.", None, "52"),
    ("creative", "Invent a rival guild for a forgotten port.", "dnd5e", None),
    ("creative", "Describe an original magical forest in one paragraph.", "fate", None),
    ("creative", "Write a letter from an exiled prince.", None, None),
    ("creative", "Create an adventure in an abandoned bakery.", "dnd_2e", None),
    ("clarify", "What are the rules for spell slots?", None, None),
    ("clarify", "How do I make a saving throw?", None, None),
]


def memory():
    return int(
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        ).splitlines()[0]
    )


def run(bot, out, batch_size=16):
    out.mkdir(mode=0o700, parents=True, exist_ok=True)

    def save(name, value):
        with (out / name).open("x") as f:
            json.dump(value, f, indent=2)

    lookup = Path("data/correction3/lookup.jsonl")
    if fingerprint(lookup) != "b00aa12ccadafa854e463d410c6a0517fbe924b24c0556d2a858c733b133b6cc":
        raise ValueError("changed lookup")
    ref = read(lookup)
    rows = []
    for mode, q, system, target in MIX + [
        ("lookup", q, ref[i]["system"], i) for i, q in QUESTIONS.items()
    ]:
        start = time.monotonic()
        result = bot.ask(q, system)
        elapsed = time.monotonic() - start
        correct = None
        if mode == "lookup":
            correct = (
                result["answer"] == ref[target]["value"]
                and result.get("id") == ref[target]["source"]
            )
        elif target:
            correct = grade(result["answer"], target)["exact"]
        rows.append(
            dict(
                question=q,
                expected=mode,
                result=result,
                correct=correct,
                seconds=elapsed,
                memory=memory(),
            )
        )
    stats = dict(
        routes=sum(r["expected"] == r["result"]["route"] for r in rows),
        lookup=sum(r["correct"] is True for r in rows if r["expected"] == "lookup"),
        general=sum(r["correct"] is True for r in rows if r["expected"] == "general"),
        median=median(r["seconds"] for r in rows),
        peak_sample=max(r["memory"] for r in rows),
    )
    print(stats, flush=True)
    save("mixed.json", dict(stats=stats, rows=rows))
    screen = []
    for case in CASES:
        got = bot.ask(case[1], history=HISTORY if case[0] == "recall" else [], budget=64)
        screen.append(dict(name=case[0], passed=score(case, got["answer"]), result=got))
    save("screen.json", screen)
    print([r["name"] for r in screen if r["passed"]], flush=True)
    for name, path, sha in [
        ("transfer", "transfer-v1.jsonl", TRANSFER),
        ("benchmark", "balanced-v3/benchmark.jsonl", FROZEN),
    ]:
        src = Path("data/fresh/instructions") / path
        if fingerprint(src) != sha:
            raise ValueError("changed benchmark")
        items = read(src)
        results = []
        cached = {}
        if hasattr(bot.backend, "batch"):
            from keith_llm.hybrid import creative_prompt, route

            for human_task in (False, True):
                requests = []
                for i, r in enumerate(items):
                    if (r["task"] == "human") != human_task:
                        continue
                    turns = [(r["instruction"], None)] if human_task else _record_to_turns(r)
                    q = turns[-1][0]
                    mode, _ = route(q)
                    if mode == "creative":
                        q = creative_prompt(q, 128 if human_task else 64)
                    if mode in ("general", "creative"):
                        requests.append((i, q, turns[:-1], mode))
                requests.sort(key=lambda v: len(v[1]))
                for start in range(0, len(requests), batch_size):
                    chunk = requests[start : start + batch_size]
                    answers = bot.backend.batch(
                        [(q, h, m == "creative") for _, q, h, m in chunk], 128 if human_task else 64
                    )
                    for (i, _, _, mode), answer in zip(chunk, answers, strict=True):
                        cached[i] = dict(route=mode, answer=answer)
        for i, r in enumerate(items):
            human = r["task"] == "human"
            turns = [(r["instruction"], None)] if human else _record_to_turns(r)
            prompt, target = turns[-1]
            result = cached.get(i) or bot.ask(
                prompt, history=turns[:-1], budget=128 if human else 64
            )
            results.append(
                dict(
                    index=i,
                    category=r["category"],
                    system=r["system"],
                    result=result,
                    metrics=grade(result["answer"], target),
                )
            )
        stats = summarize(results)
        pairs = pair_scores(items, results) if sha == TRANSFER else None
        save(name + ".json", dict(sha=sha, stats=stats, pairs=pairs, results=results))
        print(name, stats["overall"], pairs, flush=True)


if __name__ == "__main__":
    from keith_llm.hybrid import Keith

    run(Keith(), Path("checkpoints/hybrid/ollama-v1"))
