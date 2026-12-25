"""Recheck every selected excerpt directly against the protected documents."""

import hashlib
import json
from collections import defaultdict

import pytest

from keith_llm.artifacts import fingerprint
from keith_llm.sft.balanced import QUOTAS, ROOT, read
from keith_llm.sft.compare import FROZEN


def check_directory(out):
    manifest = json.loads((ROOT / "sources/manifest.json").read_text())
    report = json.loads((out / "report.json").read_text())
    assert report["train"]["categories"] == QUOTAS
    assert report["benchmark"]["sha256"] == FROZEN
    assert len(report["benchmark"]["systems"]) == 29
    groups = {}
    passages = defaultdict(list)
    for split in ("train", "dev", "benchmark"):
        path = out / f"{split}.jsonl"
        assert fingerprint(path) == report[split]["sha256"]
        for row in read(path):
            key = row["source_group"]
            assert groups.setdefault(key, split) == split
            if row.get("generator") == "reading-v1":
                assert row["response"] in row["sentence"] in row["instruction"]
                assert manifest["groups"][key] == ("train" if split == "train" else "dev")
                passages[row["source"]].append(row)
    for pool in ("train", "dev"):
        digest = hashlib.sha256()
        with (ROOT / f"sources/{pool}.jsonl").open("rb") as f:
            for raw in f:
                digest.update(raw)
                doc = json.loads(raw)
                for row in passages.pop(doc["id"], []):
                    assert row["system"] == doc["system"]
                    assert row["source_group"] == doc["source_group"]
                    assert row["sentence"] in doc["text"]
        assert digest.hexdigest() == manifest["files"][pool]
    assert not passages


def test_balanced_sources():
    out = ROOT / "balanced-v1"
    if not out.exists():
        pytest.skip("local balanced examples unavailable")
    check_directory(out)


def test_revised_sources():
    import re

    from keith_llm.sft.loader import _record_to_turns
    from keith_llm.sft.revised import HASHES

    out = ROOT / "balanced-v2"
    if not out.exists():
        pytest.skip("requires local revised data")
    held = set()
    for split in ("dev", "benchmark"):
        assert fingerprint(out / f"{split}.jsonl") == HASHES[split]
        held.update(r["source_group"] for r in read(out / f"{split}.jsonl"))
    rows = read(out / "train.jsonl")
    assert len(rows) == len({_record_to_turns(r)[0][0].casefold() for r in rows}) == 30000
    assert not held.intersection(r["source_group"] for r in rows)
    tokens = sum(r["supervised_tokens"] for r in rows)
    fiction = sum(r["supervised_tokens"] for r in rows if r["category"] in {"world", "adventure"})
    assert fiction / tokens < 0.4
    facts = [r for r in rows if r["generator"] == "bestiary-v4"]
    assert len(facts) == len({r["subject"].casefold() for r in facts}) == 600
    needed = {r["source"] for r in facts}
    docs = {}
    with (ROOT / "sources/train.jsonl").open() as stream:
        for line in stream:
            doc = json.loads(line)
            if doc["id"] in needed:
                docs[doc["id"]] = doc
    for r in facts:
        doc = docs[r["source"]]
        assert doc["source_group"] == r["source_group"]
        start = re.search(
            r"(?m)^" + re.escape(r["subject"]) + r"\n\n[TSMLHG] [^\n]+\nArmor Class ", doc["text"]
        )
        assert start
        block = re.split(
            r"\n[^\n]+\n\n[TSMLHG] [^\n]+\nArmor Class ", doc["text"][start.end() :], maxsplit=1
        )[0]
        assert re.search(
            r"(?m)^"
            + re.escape(r["response"])
            + r"\n\n(?:Melee(?: or Ranged)?|Ranged) Weapon Attack:",
            block,
        )


def test_contrast_sources():
    from collections import Counter

    from keith_llm.sft.contrast import HASHES, KINDS
    from keith_llm.sft.loader import _record_to_turns

    out = ROOT / "balanced-v3"
    if not out.exists():
        pytest.skip("requires local contrast data")
    reserved = read(ROOT / "transfer-v1.jsonl")
    for split in ("dev", "benchmark"):
        assert fingerprint(out / f"{split}.jsonl") == HASHES[split]
        reserved.extend(read(out / f"{split}.jsonl"))
    rows = read(out / "train.jsonl")
    assert len(rows) == 30000
    keys = {_record_to_turns(row)[0][0].casefold() for row in rows}
    assert len(keys) == len(rows)
    assert not keys.intersection(
        (r["instruction"] if "instruction" in r else r["messages"][0]["content"]).casefold()
        for r in reserved
    )
    groups = defaultdict(list)
    for row in rows:
        if row["generator"] == "contrast-v3":
            groups[row["source_group"]].append(row)
    assert Counter(pair[0]["task"] for pair in groups.values()) == dict.fromkeys(KINDS, 750)
    for pair in groups.values():
        assert len(pair) == 2
        assert len({r["messages"][-1]["content"] for r in pair}) == 2
