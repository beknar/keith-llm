import hashlib
import json

import pytest

from keith_llm.artifacts import fingerprint
from keith_llm.sft.partition import assignments, partition


def document(text, group):
    return {
        "text": text,
        "source_group": group,
        "id": hashlib.sha1(text.encode()).hexdigest(),
        "system": "d6",
    }


@pytest.fixture
def source_set(tmp_path):
    docs = [document(str(i), group) for i, group in enumerate(("a", "a", "b", "c", "d"))]
    plan = {
        "groups": {d["id"]: d["source_group"] for d in docs},
        "splits": {
            d["id"]: s
            for d, s in zip(docs, ["train", "train", "train", "val", "test"], strict=True)
        },
    }
    path = tmp_path / "corpus.jsonl"
    path.write_text("".join(json.dumps(d) + "\n" for d in docs))
    return path, plan


def test_grouped_development_excludes_held_out(tmp_path, source_set):
    path, plan = source_set
    mapping = assignments(plan, 42)
    assert set(mapping) == {"a", "b"}
    plan["splits"] = dict(reversed(list(plan["splits"].items())))
    assert assignments(plan, 42) == mapping
    partition(path, plan, mapping, tmp_path, fingerprint(path))
    outputs = [
        {
            json.loads(line)["source_group"]
            for line in (tmp_path / f"{s}.jsonl").read_text().splitlines()
        }
        for s in ("train", "dev")
    ]
    assert len(outputs[0]) == len(outputs[1]) == 1
    assert outputs[0] | outputs[1] == {"a", "b"}


def test_group_overlap_rejected(source_set):
    _, plan = source_set
    plan["splits"][next(iter(plan["splits"]))] = "val"
    with pytest.raises(ValueError, match="overlapping"):
        assignments(plan, 42)


@pytest.mark.parametrize("change", ["text", "source_group", "duplicate", "missing", "fingerprint"])
def test_source_integrity(tmp_path, source_set, change):
    path, plan = source_set
    before = fingerprint(path)
    rows = list(map(json.loads, path.read_text().splitlines()))
    if change == "duplicate":
        rows.append(rows[0])
    elif change == "missing":
        rows.pop()
    elif change == "fingerprint":
        rows.reverse()
    else:
        rows[0][change] = "altered"
    path.write_text("".join(json.dumps(d) + "\n" for d in rows))
    with pytest.raises(ValueError):
        partition(path, plan, assignments(plan, 42), tmp_path, before)
