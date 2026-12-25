"""Freeze source groups before tokenizer fitting and reuse them for encoding."""

import hashlib
import json
import re
from pathlib import Path


def manifest_path(tokenizer):
    return Path(tokenizer).with_suffix(".splits.json")


def source_group(record):
    if record.get("source_group"):
        return record["source_group"]
    name = Path(record.get("source") or record["id"]).stem.casefold()
    name = re.sub(r"[_-]+", " ", name)
    name = re.sub(r"\b(?:\d+(?:st|nd|rd|th)?\s*(?:edition|ed\.?|e)|revised|copy)\b", "", name)
    return " ".join(name.split()) or record["id"]


def assign(corpus, val_mod=50, test_mod=50):
    """Join duplicate texts and related sources transitively, independent of input order."""
    for mod in (val_mod, test_mod):
        if type(mod) is not int or mod < 0 or mod == 1:
            raise ValueError("split modulus must be zero (disabled) or at least two")
    parents = {}
    seen = {}
    docs = {}

    def root(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    with open(corpus) as stream:
        for line in stream:
            rec = json.loads(line)
            group = source_group(rec)
            parents.setdefault(group, group)
            if not rec["text"].strip():
                raise ValueError("empty corpus document")
            text_hash = hashlib.sha256(
                " ".join(rec["text"].casefold().split()).encode()
            ).hexdigest()
            previous = seen.setdefault(text_hash, group)
            a, b = sorted((root(group), root(previous)))
            parents[b] = a
            if rec["id"] in docs:
                raise ValueError("duplicate document id")
            docs[rec["id"]] = (group, len(rec["text"]))
    if not docs:
        raise ValueError("empty corpus")
    sizes = {}
    for group, size in docs.values():
        key = root(group)
        sizes[key] = sizes.get(key, 0) + size
    groups = sorted(sizes, key=lambda g: (sizes[g], g))
    selected = {}
    for split, mod in (("val", val_mod), ("test", test_mod)):
        if not mod or len(groups) < 2:
            continue
        chosen = [
            g
            for g in groups
            if int(hashlib.sha256(f"{split}:{g}".encode()).hexdigest(), 16) % mod == 0
        ]
        for g in (chosen or groups[:1])[: len(groups) - 1]:
            selected[g] = split
        groups = [g for g in groups if g not in selected]
    return {
        "val_mod": val_mod,
        "test_mod": test_mod,
        "groups": {k: root(g) for k, (g, _) in docs.items()},
        "splits": {k: selected.get(root(g), "train") for k, (g, _) in docs.items()},
    }
