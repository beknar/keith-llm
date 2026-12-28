from keith_llm.retrieval import UNKNOWN
from scripts.hybrid.citations import control_status


def test_cross_system_requires_the_complete_reviewed_match():
    hit = dict(system="dnd5e", id="doc", offset=42, answer="2 hours")
    review = dict(index=10, question_sha256="q", **hit)
    row = dict(index="10", question_sha256="q", negative=hit)
    assert control_status(row, [review]) == "supported"
    assert control_status(row, []) == "unsupported"
    for key, value in dict(
        index=2, question_sha256="other", system="dcc", id="other", offset=0, answer="1 hour"
    ).items():
        assert control_status(row, [{**review, key: value}]) == "unsupported"
    assert control_status(dict(row, negative=dict(answer="2 hours")), [review]) == "unsupported"
    assert control_status(dict(row, negative=dict(answer=UNKNOWN)), [review]) == "abstained"
    assert control_status(dict(row, negative=dict(route="clarify")), [review]) == "clarification"


def test_paired_field_evidence_checks_both_books():
    import pytest

    from scripts.hybrid.citations import evidence

    items = [dict(id="a", offset=1, text="30ft."), dict(id="b", offset=9, text="30 ft.")]
    hit = dict(field="speed", answer="walk 30 ft.", id="a", offset=1, citations=items)
    assert evidence(hit) == items
    items[1]["text"] = "40 ft."
    with pytest.raises(ValueError):
        evidence(hit)
