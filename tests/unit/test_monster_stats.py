from keith_llm import monster_stats as stats
from keith_llm.hybrid import Keith
from keith_llm.retrieval import UNKNOWN


def test_field_offsets_and_scope(tmp_path, monkeypatch):
    text = (
        "Goblin\nSmall humanoid, neutral evil\nArmor Class 15 (shield)\n"
        "Hit Points 7 (2d6)\nSpeed 30 ft.\nSTR DEX\n"
        "Adult Red Dragon\nHuge dragon, chaotic evil\n"
        "Armor Class 19 (natural armor)\nHit Points 256 (19d12 + 133)\n"
        "Speed 40 ft., climb 40 ft., fly 80 ft.\nSTR DEX"
    )
    monkeypatch.setattr(stats, "INDEX", tmp_path)
    monkeypatch.setattr(stats, "records", lambda: {stats.SRD: stats.parse(text)})
    for question, value, quote in [
        ("What is the speed of a goblin?", "walk 30 ft.", "30 ft."),
        ("What is the armor class of an adult red dragon?", "19", "19"),
        ("How many hit points does an adult red dragon have?", "256", "256"),
        ("What is the HP formula for an adult red dragon?", "19d12 + 133", "19d12 + 133"),
    ]:
        hit = stats.lookup_stat(question, stats.SRD)
        assert hit["answer"] == value
        assert hit["id"] == stats.SRD
        assert hit["citations"] == [dict(text=quote, offset=text.index(quote))]
        assert stats.lookup_stat(question, stats.MANUAL) is None
    assert stats.lookup_stat("What is a homebrew goblin's speed?", stats.SRD)["answer"] == UNKNOWN


def test_inline_and_ambiguous_stats():
    text = (
        "Introduction. GARGOYLE Medium elemental, chaotic evil Armor Class 15 "
        "Hit Points 52 (7d8 + 21) Speed 30ft., fly 60ft. 15 (+2)"
    )
    assert stats.parse(text)["gargoyle"]["hp"][0] == "52"
    assert stats.parse(text + " " + text)["gargoyle"] is None


def test_campaign_stat_agreement(monkeypatch):
    bot = Keith(sentence_search=True)
    answers = {"a": "30 ft.", "b": "30 ft."}

    def ask(question, system, budget, source):
        return dict(
            subject="scout",
            field="speed",
            answer=answers[source],
            id=source,
            route="lookup",
            citations=[dict(text=answers[source], offset=2)],
        )

    monkeypatch.setattr(bot, "ask", ask)
    books = {"a": "One", "b": "Two"}
    result = bot._campaign("Scout speed?", "dnd5e", 128, books)
    assert [c["id"] for c in result["citations"]] == ["a", "b"]
    answers["b"] = "40 ft."
    assert bot._campaign("Scout speed?", "dnd5e", 128, books)["route"] == "clarify"


def test_srd_page_header_preserves_offsets():
    text = (
        "Scout\nMedium humanoid, neutral\nArmor Class 12\n"
        "System Reference Document 5.1 100\nHit Points 21 (6d6)\nSpeed 30 ft.\nSTR DEX"
    )
    assert stats.parse(text)["scout"]["hp"] == ["21", text.index("21")]
    assert not stats.parse(text.replace("System Reference Document", "Another monster"))


def test_alignment_line_wrap_keeps_original_stat_offsets():
    text = (
        "Watch Captain\nMedium humanoid, any lawful\nalignment\n"
        "Armor Class 16\nHit Points 42 (5d10 + 15)\nSpeed 30 ft.\nSTR DEX"
    )
    assert stats.parse(text)["watch captain"]["dice"] == ["5d10 + 15", text.index("5d10")]
    assert not stats.parse(text.replace("alignment", "Another Creature"))
