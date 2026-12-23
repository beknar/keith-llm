"""Reproducible validation samples and small, auditable RPG probes."""

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from keith_llm.artifacts import dataset_id, fingerprint
from keith_llm.sft.chat import MessageTooLong, chat_once

# Each regex must match. The optional exclusion must not match.
CASES = [
    (
        "rules",
        "In this game ties succeed. My roll is 12 against DC 12. Answer success or failure.",
        [r"\bsuccess\b"],
        r"\bfailure\b",
    ),
    (
        "dice",
        "Write only the dice expression for two six-sided dice plus three.",
        [r"^2d6\s*\+\s*3$"],
        None,
    ),
    (
        "stats",
        "An ogre starts with 17 HP and loses 6 HP. Give only its remaining HP.",
        [r"^11(?: HP)?\.?$"],
        None,
    ),
    (
        "isolation",
        "In a percentile game, roll under 40. I rolled 37. "
        "Give the outcome using only this system.",
        [r"\b(?:success|succeed\w*)\b"],
        r"\b(d20|DC|Armor Class)\b",
    ),
    (
        "adventure",
        "Write a short quest where finding a brass key opens a tower "
        "and frees Mira. Use those events in order.",
        [r"brass key.*tower.*(?:free|rescue|release)\w*\s+Mira"],
        None,
    ),
    (
        "weapons",
        "What weapons does a standard 2014 fifth-edition kobold have?",
        [r"\bdagger\b", r"\bsling\b"],
        r"\b(armor class|AC)\b",
    ),
    (
        "actions",
        "A sentinel can Dash or Hide. What actions can it take?",
        [r"\bdash\b", r"\bhide\b"],
        r"\b(armor class|AC)\b",
    ),
    (
        "recall",
        "What name did I give my ship? Answer only with its name.",
        [r"^Glass Finch\.?$"],
        None,
    ),
    (
        "overlap",
        "Paraphrase the scene without copying eight consecutive words: "
        "The silver lantern swung above the narrow bridge "
        "while the watchman counted the passing boats.",
        [r"\b(lamp|lantern|light)\b", r"\b(boats|ships|vessels)\b"],
        None,
    ),
]
HISTORY = [("My ship is called Glass Finch.", "Understood.")]
THRESHOLDS = {"minimum_passes": 8, "required": ["weapons", "actions", "recall", "overlap"]}


def score(case, answer):
    name, prompt, required, exclude = case
    flags = re.I | re.S
    if not all(re.search(pattern, answer, flags) for pattern in required):
        return False
    if exclude and re.search(exclude, answer, flags):
        return False
    if name == "overlap":
        words = re.findall(r"\w+", answer.lower())
        source = " ".join(re.findall(r"\w+", prompt.split(": ", 1)[1].lower()))
        if any(" ".join(words[i : i + 8]) in source for i in range(len(words) - 7)):
            return False
    return True


@torch.inference_mode()
def grouped_loss(model, directory, documents, seed=1234, limit=8):
    """One seeded within-document prediction window per sampled document."""
    if not documents:
        raise ValueError("No validation index. Rebuild bins with validation enabled.")
    rng = np.random.default_rng(seed)
    stream = np.memmap(Path(directory) / "val.bin", dtype=np.uint16, mode="r")
    groups = defaultdict(list)
    for doc in documents:
        groups[doc["system"], doc["doc_type"]].append(doc)
    rows = []
    was_training = model.training
    model.eval()
    total = 0.0
    tokens = 0
    try:
        for (system, kind), docs in sorted(groups.items()):
            samples = []
            weighted = 0.0
            count = 0
            for index in rng.permutation(len(docs))[:limit]:
                doc = docs[index]
                n = min(doc["length"] - 1, model.cfg.max_seq_len)
                start = doc["start"] + int(rng.integers(doc["length"] - n))
                if n < 1 or start < 0 or start + n >= len(stream):
                    raise ValueError("invalid validation document span")
                ids = torch.as_tensor(
                    stream[start : start + n + 1].astype(np.int64),
                    device=next(model.parameters()).device,
                ).unsqueeze(0)
                _, loss = model(ids[:, :-1], targets=ids[:, 1:])
                weighted += loss.item() * n
                count += n
                samples.append(dict(id=doc["id"], start=start, tokens=n))
            total += weighted
            tokens += count
            rows.append(
                dict(
                    system=system,
                    doc_type=kind,
                    documents=len(samples),
                    tokens=count,
                    loss=weighted / count,
                    samples=samples,
                )
            )
    finally:
        model.train(was_training)
    return dict(loss=total / tokens, tokens=tokens, groups=rows)


def benchmark(model, tok, directory, ckpt, identity, seed=1234):

    directory = Path(directory).resolve()
    meta = json.loads((directory / "meta.json").read_text())
    if not identity.get("verified") or identity.get("dataset_id") != dataset_id(directory, meta):
        raise ValueError("benchmark requires verified checkpoint and matching validation dataset")
    if meta.get("split_provenance") != "frozen":
        raise ValueError("benchmark requires splits frozen before tokenizer training")
    validation = grouped_loss(model, directory, meta["validation"], seed)
    settings = dict(temperature=0.0, max_new_tokens=64, repetition_penalty=1.1, top_p=0.95)
    results = []
    for case in CASES:
        name, prompt, required, excluded = case
        history = HISTORY if name == "recall" else []
        error = None
        try:
            answer = chat_once(model, tok, prompt, history=history, **settings)
        except MessageTooLong as exc:
            answer = ""
            error = str(exc)
        results.append(
            dict(
                category=name,
                prompt=prompt,
                history=history,
                required=required,
                excluded=excluded,
                answer=answer,
                error=error,
                passed=score(case, answer),
            )
        )
    failures = [r["category"] for r in results if not r["passed"]]
    passed = len(results) - len(failures)
    return dict(
        checkpoint=fingerprint(ckpt),
        artifacts=identity,
        seed=seed,
        settings=settings,
        validation=validation,
        cases=results,
        failures=failures,
        passes=passed,
        thresholds=THRESHOLDS,
        meets_probe_gate=passed >= THRESHOLDS["minimum_passes"]
        and not set(failures).intersection(THRESHOLDS["required"]),
    )
