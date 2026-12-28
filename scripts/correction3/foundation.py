"""Local Ollama comparison using Keith's frozen prompts and graders."""

import json
import os
import urllib.request
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES, HISTORY, THRESHOLDS, score
from keith_llm.sft.balanced import read
from keith_llm.sft.compare import FROZEN, SETTINGS, TRANSFER, grade, pair_scores, summarize
from keith_llm.sft.loader import _record_to_turns

MODEL = "mistral:latest"
DIGEST = "6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf"
CONCISE = os.environ.get("KEITH_CONCISE") == "1"
PREFIX = (
    "Follow the requested output format exactly. Give only the shortest complete "
    "answer. Omit explanations, introductions, Markdown and extra punctuation. "
    "Preserve required citations and exact fallback wording.\n\n"
)
OUT = Path("checkpoints/correction3") / ("mistral-concise-v1" if CONCISE else "mistral-v1")
URL = "http://127.0.0.1:11434/api/"


def verify():
    with urllib.request.urlopen(URL + "tags", timeout=20) as f:
        models = json.load(f)["models"]
    if not any(m["name"] == MODEL and m["digest"] == DIGEST for m in models):
        raise ValueError("unexpected model")


def reply(q, history=(), budget=32, setting="greedy", index=0):
    messages = []
    for u, a in history:
        messages.extend([dict(role="user", content=u), dict(role="assistant", content=a)])
    messages.append(dict(role="user", content=PREFIX + q if CONCISE else q))
    t, p, penalty = SETTINGS[setting]
    data = dict(
        model=MODEL,
        stream=False,
        messages=messages,
        options=dict(
            num_ctx=4096,
            num_predict=budget,
            temperature=t,
            top_p=p,
            repeat_penalty=penalty,
            seed=1337 + index,
        ),
    )
    with urllib.request.urlopen(URL + "chat", json.dumps(data).encode(), timeout=150) as f:
        response = json.load(f)
    if response["model"] != MODEL or not response["done"]:
        raise ValueError("unexpected response")
    return response["message"]["content"].strip()


def save(name, data):
    verify()
    with (OUT / name).open("x") as f:
        json.dump(
            dict(model=MODEL, digest=DIGEST, prefix=PREFIX if CONCISE else "", **data), f, indent=2
        )


def main():
    verify()
    OUT.mkdir(mode=0o700, exist_ok=True)
    if not (OUT / "screen.json").exists():
        screens = {}
        for setting in SETTINGS:
            result = []
            for i, case in enumerate(CASES):
                answer = reply(
                    case[1], HISTORY if case[0] == "recall" else [], 64, setting, 236 + i
                )
                result.append(dict(name=case[0], passed=score(case, answer), answer=answer))
            passed = [r["name"] for r in result if r["passed"]]
            screens[setting] = dict(
                results=result,
                passes=len(passed),
                gate=len(passed) >= THRESHOLDS["minimum_passes"]
                and set(THRESHOLDS["required"]).issubset(passed),
            )
            print(setting, passed, flush=True)
        save("screen.json", dict(screens=screens))
    for name, path, sha in [
        ("transfer", "transfer-v1.jsonl", TRANSFER),
        ("benchmark", "balanced-v3/benchmark.jsonl", FROZEN),
    ]:
        if (OUT / f"{name}.json").exists():
            continue
        src = Path("data/fresh/instructions") / path
        if fingerprint(src) != sha:
            raise ValueError("changed benchmark")
        rows = read(src)
        results = []
        for i, r in enumerate(rows):
            human = r["task"] == "human"
            turns = [(r["instruction"], None)] if human else _record_to_turns(r)
            prompt, ref = turns[-1]
            answer = reply(prompt, turns[:-1], 128 if human else 64, index=i)
            results.append(
                dict(
                    index=i,
                    category=r["category"],
                    system=r["system"],
                    answer=answer,
                    metrics=grade(answer, ref),
                )
            )
            if i % 50 == 49:
                print(name, i + 1, flush=True)
        data = dict(
            benchmark=sha,
            results=results,
            summary=summarize(results),
            correct_pairs=pair_scores(rows, results) if sha == TRANSFER else None,
        )
        save(name + ".json", data)
        print(name, data["summary"]["overall"], data["correct_pairs"], flush=True)


if __name__ == "__main__":
    main()
