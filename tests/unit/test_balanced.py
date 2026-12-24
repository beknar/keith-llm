import re

import pytest

from keith_llm.sft.balanced import validate
from keith_llm.sft.compare import grade
from keith_llm.sft.creative import acceptable, request
from keith_llm.sft.excerpts import extracts
from keith_llm.sft.exercises import exercise
from keith_llm.tokenizer.wrapper import KeithTokenizer


def test_extract_single_value():
    line = "The captain may roll 2d8+2 to determine how many guards will come to his aid."
    assert list(extracts(". " + line + " Next.")) == [(line, "2d8+2")]
    assert not list(extracts(". " + line.replace("guards", "guards in 5 days") + " Next."))


def test_mask_and_reject(tiny_tokenizer_path):
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    row = exercise("conversation", 2, "train")
    turns = validate(row, tok, 2048)
    assert turns[-1][1] in turns[-2][0]
    with pytest.raises(ValueError, match="truncated"):
        validate(row, tok, row["length"] - 1)
    row["messages"].append(row["messages"][0])
    with pytest.raises(ValueError, match="invalid conversation"):
        validate(row, tok, 2048)


def test_dice_maximum():
    for i in range(1, 500, 8):
        q, a = exercise("dice", i, "train")["messages"]
        n, s, b = map(int, re.search(r"(\d+)d(\d+)\+(\d+)", q["content"]).groups())
        assert int(a["content"].split()[-1]) == n * s + b


def test_creative_filters():
    assert request("train", "world", 2) == request("train", "world", 2)
    assert not acceptable("The thief found a box", "thief", "box")
    assert not acceptable("The thief found a box. " * 9, "thief", "box")


def test_grade_dimensions():
    metrics = grade("42 HP", "13 HP")
    assert metrics["format_match"] and not metrics["exact"]
    assert grade("the red moon rose the red moon rose", None)["repeated"]
    assert "exact" not in grade("A new story.", None)


def test_revised_calculations():
    from keith_llm.sft.revised import scenario

    for i in range(0, 1800, 18):
        row = scenario(i)
        if row is not None:
            start, damage, remaining = map(int, re.findall(r"\d+", row["messages"][-1]["content"]))
            assert start - damage == remaining
        row = scenario(i + 2)
        roll, bonus, dc = map(int, re.findall(r"\b\d+\b", row["messages"][0]["content"]))
        assert row["messages"][-1]["content"].endswith("Success.") == (roll + bonus >= dc)
