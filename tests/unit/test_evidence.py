from itertools import combinations
from pathlib import Path

import pytest

from keith_llm.retrieval import UNKNOWN, evidence_prompt
from keith_llm.sft.balanced import read


def test_local_evidence():
    root = Path("data/correction3")
    if not (root / "evidence/report.json").exists():
        pytest.skip("local evidence data unavailable")
    groups = [{r["source_group"] for r in read(root / "lookup.jsonl")}]
    questions = set()
    for name in ("train", "dev", "challenge"):
        current = set()
        for row in read(root / f"evidence/{name}.jsonl"):
            current.add(row["source_group"])
            if row.get("generator") != "evidence-v1":
                assert name == "train"
                continue
            assert row["question"] not in questions
            questions.add(row["question"])
            passages = row["passages"]
            current.update(p["source_group"] for p in passages)
            texts = [p["text"] for p in passages]
            target = row["reference"]
            cited = row["task"].startswith("cited")
            if cited:
                assert row["instruction"] == evidence_prompt(texts, row["question"])
            if target:
                idx = [p["source"] for p in passages].index(row["source"])
                assert target in texts[idx]
                assert row["response"] == (f"{target} [{idx + 1}]" if cited else target)
            else:
                assert row["response"] == UNKNOWN
        groups.append(current)
    for left, right in combinations(groups, 2):
        assert left.isdisjoint(right)
