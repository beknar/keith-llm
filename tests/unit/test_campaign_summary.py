from pathlib import Path

import pytest


def test_position_uses_reviewed_offset_for_duplicate_values(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/hybrid"))
    from campaign_summary import quantity_position

    passage = "Move 10 feet.\nThen move 10 feet."
    row = dict(start=500, offset=500 + passage.index("10"), answer="10 feet")
    assert quantity_position(row, passage) == "first_of_multiple"
    assert quantity_position(row, passage.splitlines()[0]) == "single"
    row["offset"] = 500 + passage.rindex("10")
    assert quantity_position(row, passage.replace("\n", "\r\n")) == "later"
    row["offset"] += 1
    with pytest.raises(ValueError, match="Invalid reviewed"):
        quantity_position(row, passage)
    assert quantity_position(dict(start=0, offset=3, answer="12"), "AC 12") == "other"
