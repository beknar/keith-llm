from collections import Counter

import pytest

pytest.importorskip("pyarrow")
from scripts.correction3 import authored as a


def test_math_answer():
    good = "Initial <<20/5=4>>4\nFinal <<4+2=6>>6\n#### 6"
    assert a.math_answer(good) == "6"
    for bad in ("20/0", "20/6", "20+1", "20**3", "1;pass"):
        assert a.math_answer(good.replace("20/5", bad)) is None
    assert a.math_answer(good.replace("#### 6", "#### 7")) is None
    assert a.math_answer(good.replace(">>4", ">>3")) is None


def test_span_and_exclusions():
    row = dict(
        question="What fruit?", context="A pear.", answers={"text": ["pear"], "answer_start": [2]}
    )
    assert a.prepare("squad", row)[2] == "pear"
    assert a.prepare("squad", dict(row, context="A plum.")) is None
    for question in ["Decode this codeword.", "Who is the current president?", "Glass Finch"]:
        assert a.prepare("squad", dict(row, question=question)) is None


def test_authored_local():
    path = a.ROOT / "authored"
    if not path.exists():
        pytest.skip("local pilot unavailable")
    teacher = a.ROOT / "teacher"
    assert a.fingerprint(path / "dev.jsonl") == a.fingerprint(teacher / "dev.jsonl")
    original = a.read(teacher / "train.jsonl")
    rows = a.read(path / "train.jsonl")
    assert len(rows) == 6144
    changes = Counter()
    tasks = Counter()
    sources = set()
    originals = {k: a.records(k) for k in a.SOURCES}
    for prev, row in zip(original, rows, strict=True):
        if prev == row:
            continue
        assert prev["generator"] == "correction3-pilot-teacher"
        changes[prev["task"]] += 1
        tasks[row["task"]] += 1
        assert row["source_group"] not in sources
        sources.add(row["source_group"])
        q, ctx, ans = a.prepare(row["dataset"], originals[row["dataset"]][row["index"]])
        assert row["instruction"] == ((ctx + "\n\n") if ctx else "") + q
        assert row["response"] == ans
    assert len(changes) == 11 and set(changes.values()) == {96}
    assert tasks == a.QUOTAS


def test_order_only_curriculum():
    import numpy as np

    from scripts.correction3.curriculum import schedule

    out = a.ROOT / "curriculum"
    if not out.exists():
        pytest.skip("requires the local pilot builds")
    rows = a.read(a.ROOT / "authored/train.jsonl")
    seq, report = schedule(rows)
    arranged = a.read(out / "train.jsonl")
    assert [arranged[i] for i in np.random.default_rng(1337).permutation(6144)] == [
        rows[i] for i in seq
    ]
    assert sorted(seq) == list(range(6144))
    assert all(sum(r.values()) == 800 for r in list(report.values())[:6])
    assert len(report["consolidation"]) == 6
