import json
import re
from pathlib import Path

import pytest

from keith_llm.artifacts import fingerprint
from keith_llm.evaluation import CASES
from keith_llm.sft.loader import load_sft_examples
from keith_llm.tokenizer.wrapper import KeithTokenizer


def test_local_factual_pilot():
    """Cross-check generated JSONL independently against local private sources."""
    root = Path("data/fresh/instructions")
    pilot = root / "factual-v3"
    if not pilot.exists():
        pytest.skip("requires the local factual-v3 pilot")
    tok = KeithTokenizer.load("data/fresh/tokens/tokenizer.json")
    manifest = json.loads((root / "sources/manifest.json").read_text())
    frozen = json.loads(Path("data/fresh/tokens/splits.json").read_text())
    report = json.loads((pilot / "report.json").read_text())
    assert report["source_manifest"] == fingerprint(root / "sources/manifest.json")
    assert report["base_sha256"] == manifest["base_sha256"]
    subjects = set()
    prompts = {c[1].casefold() for c in CASES}
    groups = set()
    for split in ("train", "dev"):
        p = pilot / f"{split}.jsonl"
        assert fingerprint(p) == report[split]["sha256"]
        rows = list(map(json.loads, p.read_text().splitlines()))
        examples = load_sft_examples(p, tok, manifest["context"])
        assert len(rows) == len(examples)
        expected = {r["source"] for r in rows}
        docs = {}
        with (root / "sources" / f"{split}.jsonl").open() as stream:
            for line in stream:
                rec = json.loads(line)
                if rec["id"] in expected:
                    docs[rec["id"]] = rec
                if len(docs) == len(expected):
                    break
        assert not groups.intersection({r["source_group"] for r in rows})
        for row, (_, y) in zip(rows, examples, strict=True):
            r = docs[row["source"]]
            group = row["source_group"]
            assert (
                frozen["splits"][r["id"]] == "train"
                and frozen["groups"][r["id"]] == group
                and manifest["groups"][group] == split
            )
            groups.add(group)
            assert y[-1] == tok.eos_id and sum(i != -1 for i in y) == row["supervised_tokens"]
            name, a, q, k = row["subject"], row["response"], row["instruction"], row["task"]
            assert name in q and name.casefold() not in subjects and q.casefold() not in prompts
            subjects.add(name.casefold())
            prompts.add(q.casefold())
            header = re.search(
                r"(?m)^"
                + re.escape(name)
                + r"\n\n[^\n]+\nArmor Class (\d+)\nHit Points (\d+) \(([^)]+)\)",
                r["text"],
            )
            assert header, name
            ac, hp, formula = header.groups()
            digits = list(map(int, re.findall(r"\d+", q.replace(name, ""))))
            if k == "threshold":
                assert int(ac) == digits[0] and a == ("Hit" if digits[1] >= digits[0] else "Miss")
            elif k == "remaining_hp":
                assert int(hp) == max(digits) and int(a) == max(digits) - min(digits)
            elif k == "dice":
                assert a == formula.replace(" ", "") and digits == list(
                    map(int, re.findall(r"\d+", a))
                )
            else:
                body = r["text"][header.end() :].split("\nArmor Class ")[0]
                for action in a.splitlines() if "\n" in a else a.split(", "):
                    assert re.search(
                        r"(?m)^" + re.escape(action) + r"\n\n.*Weapon Attack:", body
                    ), (name, a)
