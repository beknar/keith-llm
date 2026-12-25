"""Evaluate frozen instruction questions with paired deterministic decoding settings."""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import torch

from keith_llm.artifacts import fingerprint
from keith_llm.cli import _inference
from keith_llm.evaluation import CASES, HISTORY, score
from keith_llm.sft.balanced import TOKENIZER, read
from keith_llm.sft.chat import chat_once
from keith_llm.sft.loader import _record_to_turns

SETTINGS = {
    "greedy": (0, 0.95, 1.1),
    "sample": (0.6, 0.95, 1.1),
    "nucleus": (0.6, 0.8, 1.1),
    "penalty": (0.6, 0.95, 1.0),
}
FROZEN = "bcc3a69195e38a2b4c9d65429ca341296517f9435ee1e022db84be5195b8558c"


def grade(answer, reference):
    words = re.findall(r"\w+", answer.casefold())
    phrases = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    metrics = dict(
        repeated=len(set(phrases)) < len(phrases),
        empty=not words,
        irrelevant_armor=bool(re.search(r"\b(?:armor class|AC)\b", answer)),
    )
    if reference is not None:
        metrics["exact"] = answer.strip().casefold() == reference.strip().casefold()

        # Compare line, separator and word/number structure independently of value.
        def shape(text):
            return re.sub(r"[A-Za-z]+|\d+", lambda m: "N" if m[0].isdigit() else "W", text.strip())

        metrics["format_match"] = shape(answer) == shape(reference)
    return metrics


def summarize(results):
    groups = defaultdict(list)
    for row in results:
        for key in ["overall", row["system"], row["category"]]:
            groups[key].append(row["metrics"])
    return {
        group: dict(
            n=len(items),
            graded=sum("exact" in item for item in items),
            **{
                k: sum(item.get(k, False) for item in items)
                for k in ("exact", "format_match", "repeated", "empty", "irrelevant_armor")
            },
        )
        for group, items in groups.items()
    }


TRANSFER = "428b3c24a5cbdb22a59e7b897797380551633b5843937fd19e83ea1d82c334ec"


def pair_scores(rows, results):
    pairs = defaultdict(list)
    for row, result in zip(rows, results, strict=True):
        pairs[row["pair"]].append(result["metrics"]["exact"])
    if any(len(p) != 2 for p in pairs.values()):
        raise ValueError("incomplete pair")
    return sum(all(p) for p in pairs.values())


def run(args):
    digest = fingerprint(args.questions)
    if digest not in (FROZEN, TRANSFER):
        raise ValueError("unexpected benchmark fingerprint")
    rows = read(args.questions)
    model, tok, device, identity = _inference(args)
    if not identity.get("verified"):
        raise ValueError("unverified model")
    args.out.mkdir(parents=True, exist_ok=True)
    sha = fingerprint(args.ckpt)
    for label in args.settings:
        temp, p, penalty = SETTINGS[label]

        def reply(i, prompt, history, budget, temp=temp, p=p, penalty=penalty):
            return chat_once(
                model,
                tok,
                prompt,
                history,
                max_new_tokens=budget,
                temperature=temp,
                top_p=p,
                repetition_penalty=penalty,
                generator=torch.Generator(device=device).manual_seed(1337 + i),
            )

        results = []
        for i, row in enumerate(rows):
            human = row["task"] == "human"
            turns = [(row["instruction"], None)] if human else _record_to_turns(row)
            prompt, reference = turns[-1]
            answer = reply(i, prompt, turns[:-1], 128 if human else 64)
            results.append(
                dict(
                    index=i,
                    category=row["category"],
                    system=row["system"],
                    prompt=prompt,
                    history=turns[:-1],
                    reference=reference,
                    answer=answer,
                    metrics=grade(answer, reference),
                )
            )
        screen = []
        for i, case in enumerate(CASES):
            answer = reply(len(rows) + i, case[1], HISTORY if case[0] == "recall" else [], 64)
            screen.append(dict(name=case[0], passed=score(case, answer), answer=answer))
        stats = summarize(results)
        record = dict(
            checkpoint=sha,
            benchmark=digest,
            correct_pairs=pair_scores(rows, results) if digest == TRANSFER else None,
            settings=SETTINGS[label],
            summary=stats,
            screen=screen,
            results=results,
        )
        (args.out / f"{label}.json").write_text(json.dumps(record, indent=2) + "\n")
        print(label, stats["overall"], [r["name"] for r in screen if r["passed"]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", choices=list(SETTINGS), nargs="+", default=list(SETTINGS))
    parser.set_defaults(device="cuda", allow_unverified=False, tokenizer=TOKENIZER)
    run(parser.parse_args())
