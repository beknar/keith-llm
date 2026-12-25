import hashlib
import json
import re

import pytest

from keith_llm.sft.compare import TRANSFER, pair_scores
from keith_llm.sft.contrast import KINDS, contrast
from keith_llm.sft.transfer import questions


def test_frozen_transfer():
    rows = list(questions())
    raw = "".join(json.dumps(row) + "\n" for row in rows)
    assert hashlib.sha256(raw.encode()).hexdigest() == TRANSFER
    assert len({r["instruction"] for r in rows}) == 240
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a["pair"] == b["pair"]
        assert a["response"] != b["response"]
        assert a["task"] not in KINDS
    results = [dict(metrics=dict(exact=True)) for r in rows]
    results[0]["metrics"]["exact"] = False
    assert pair_scores(rows, results) == 119
    with pytest.raises(ValueError, match="incomplete"):
        pair_scores(rows[1:], results[1:])


@pytest.mark.parametrize("kind", KINDS)
def test_contrast(kind):
    for i in range(100):
        rows = contrast(kind, i)
        if not rows:
            continue
        left, right = [row["messages"] for row in rows]
        assert left[0]["content"] != right[0]["content"]
        a, b = left[-1]["content"], right[-1]["content"]
        assert a != b
        if kind == "damage":
            x, y = map(int, re.findall(r"\d+", left[0]["content"]))
            assert (int(a), int(b)) == (x - y, x + y)
        if kind == "notation":
            assert a.replace("+", "-") == b
        if kind == "memory":
            assert a in left[0]["content"] and b in right[0]["content"]
        if kind in ("direction", "boundary"):
            assert (a, b) == ("success", "failure")
