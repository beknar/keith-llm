import pytest

from keith_llm.config import load_config

pytest.importorskip("pyarrow")
from scripts.correction3.build import anchors, clean
from scripts.correction3.pretrain import MixedTrainer


def test_clean_anchors():
    text = "The birch trees along the eastern side of the channel moved in a steady wind. " * 40
    assert anchors(text) and anchors(text) == anchors(text.upper())
    assert not clean(dict(id="123", title="List of birches", text=text), "wiki")
    row = dict(id="123", title="Birch trees", text=text + "\nReferences\nIgnored.")
    assert clean(row, "wiki") == ("wiki/123", text.strip())
    book = (
        f"*** START OF THIS PROJECT GUTENBERG EBOOK A ***\n{text}\n"
        "*** END OF THIS PROJECT GUTENBERG EBOOK A ***"
    )
    assert clean(dict(id="42-8", text=book), "books") == ("books/42", text.strip())
    assert not clean(dict(id="42", text=book.replace("END OF", "INCOMPLETE")), "books")


def test_correction3_target():
    m, t = load_config("configs/correction3-350m.yaml")
    assert m == load_config("configs/continued-350m.yaml")[0]
    targets = t.max_steps * t.grad_accum * t.batch_size * m.max_seq_len
    assert 3e9 <= 1441792000 + targets < 3.1e9


def test_regression_guard(monkeypatch):
    from unittest.mock import Mock

    t = object.__new__(MixedTrainer)
    t.step = 249
    t.logger = Mock()
    t._checkpoint = Mock()
    t.baseline = dict(rpg=3.0, general=4.0)
    t.recent = []
    monkeypatch.setattr(t, "measure", lambda: dict(rpg=3.08, general=3.5))
    for _ in range(2):
        assert t.evaluate() == pytest.approx(3.29)
        t.step += 250
    with pytest.raises(RuntimeError, match="regression"):
        t.evaluate()
    t._checkpoint.assert_called_once_with(750, "paused.pt")


def test_reviewed_questions(monkeypatch):
    import json
    import re
    from collections import Counter
    from pathlib import Path

    scripts = Path("scripts/correction3")
    monkeypatch.syspath_prepend(str(scripts.resolve()))
    from pilot import DIRECT, scenario
    from teacher import valid

    from keith_llm.sft.loader import _record_to_turns

    bank = json.loads((scripts / "reviewed.json").read_text())
    assert bank.keys() == DIRECT.keys()
    for kind, patterns in bank.items():
        for i, pattern in enumerate(patterns):
            assert valid(kind, pattern)
            ref = scenario(kind, i, DIRECT[kind])
            variant = scenario(kind, i, pattern)
            if ref is None:
                assert variant is None
                continue
            direct = _record_to_turns(ref)
            teacher = _record_to_turns(variant)
            assert direct[:-1] == teacher[:-1]
            assert direct[-1][1] == teacher[-1][1]
            assert Counter(re.findall(r"\d+", direct[-1][0])) == Counter(
                re.findall(r"\d+", teacher[-1][0])
            )
    assert not valid("hp", "How much HP is left after losing {loss}?")
    assert not valid("hp", "{hero} loses {loss} of {hp} and 5 more. Remaining HP?")
