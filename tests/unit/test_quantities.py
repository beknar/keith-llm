import hashlib
import json
from contextlib import closing

import pytest

from keith_llm import hybrid, retrieval
from keith_llm.quantities import quantity, sentences


def test_scoped_quantities(tmp_path, monkeypatch):
    line = "The crystal lighthouse projects its violet beam for 30 miles."
    text = "A distant coast.\n\n" + line
    rows = []
    for system, body in [
        ("dnd5e", text),
        ("dnd_35", text.replace("30", "60")),
        ("dnd_35", text.replace("30", "90")),
        ("fate", "Northern coast. " + line),
        ("fate", "Southern coast.  " + line.replace("beam", "BEAM ")),
        ("d6", line + " Next chapter."),
        ("d6", line.replace("30 miles.", "30 miles only in winter.")),
        *(("generic", f"Book {i}. " + line) for i in range(7)),
        ("dnd_4e", text.replace("30", "50") + " " + line.replace("30", "70")),
    ]:
        rows.append(
            dict(
                text=body,
                source_group=system,
                source=f"/private/Book {len(rows)}.pdf.txt",
                system=system,
                id=hashlib.sha1(body.encode()).hexdigest(),
            )
        )
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (tmp_path / "train.jsonl").write_bytes(raw)
    manifest = dict(
        artifacts=dict(verified=True),
        files=dict(train=hashlib.sha256(raw).hexdigest()),
        groups={row["system"]: "train" for row in rows},
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    index = tmp_path / "quantities.sqlite"
    passages = tmp_path / "passages.sqlite"
    retrieval.build(tmp_path, index, splitter=sentences, stem=True)
    retrieval.build(tmp_path, passages)
    connect = retrieval.connect
    monkeypatch.setattr(retrieval, "connect", lambda: connect(passages, tmp_path))
    question = "How many miles can crystal lighthouses project violet beams?"
    with closing(connect(index, tmp_path)) as db:
        assert quantity(db, "dnd5e", question) == dict(
            answer="30 miles", offset=text.index("30"), system="dnd5e", id=rows[0]["id"]
        )
        assert quantity(db, "dnd5e", question, rows[-1]["id"]) == dict(answer=retrieval.UNKNOWN)
        assert quantity(db, "dnd_4e", question) == dict(answer=retrieval.UNKNOWN)
        assert quantity(db, "dnd5e", question.replace("crystal", "obsidian")) == dict(
            answer=retrieval.UNKNOWN
        )

    monkeypatch.setattr(
        hybrid, "connect", lambda path=None: connect(index if path else passages, tmp_path)
    )
    bot = hybrid.Keith(sentence_search=True)
    from scripts.hybrid.citations import evidence, verify_rule

    answer = bot.ask(question, "fate")
    assert answer["answer"] == "30 miles"
    assert {c["id"] for c in evidence(answer)} == {rows[3]["id"], rows[4]["id"]}
    documents = {r["id"]: r for r in rows}
    assert len({verify_rule(documents[c["id"]], c) for c in evidence(answer)}) == 1
    secondary = answer["citations"][1]
    with pytest.raises(ValueError, match="invalid supporting"):
        verify_rule(documents[secondary["id"]], dict(secondary, offset=0))
    with pytest.raises(ValueError, match="multi-source"):
        evidence(dict(answer, citations=[secondary, secondary]))
    assert bot.ask(question, "d6")["route"] == "clarify"
    assert bot.ask(question, "generic")["route"] == "clarify"
    assert "citations" not in bot.ask(question, "fate", source=rows[3]["id"])
    campaign = ["Book 1", rows[2]["id"]]
    pending = bot.ask(question, "dnd_35", books=campaign)
    assert pending["route"] == "clarify"
    assert [c["id"] for c in pending["choices"]] == [rows[1]["id"], rows[2]["id"]]
    conversation = [(question, pending["answer"])]
    assert bot.ask("2", history=conversation, books=campaign)["answer"] == "90 miles"
    with pytest.raises(ValueError):
        bot.ask("2", history=conversation)
    assert bot.ask("2", history=conversation, books=["Book 1"])["answer"] == retrieval.UNKNOWN
    assert bot.ask(question, "dnd_35", books=["book 1", rows[1]["id"]])["answer"] == "60 miles"
    assert bot.ask(question, "dnd_35", books=campaign, source="book 2")["answer"] == "90 miles"
    assert (
        bot.ask(question, "dnd_35", books=["Book 1"], source="Book 2")["answer"]
        == retrieval.UNKNOWN
    )
    for invalid in ([], "book 1", [None], [""], [True]):
        with pytest.raises(ValueError):
            bot.ask(question, "dnd_35", books=invalid)
    for missing in ("missing", "Book 0", rows[-1]["id"]):
        assert bot.ask(question, "dnd_35", books=["Book 1", missing])["answer"] == retrieval.UNKNOWN
    assert bot.ask(question, "d6", books=["Book 5", "Book 6"])["route"] == "clarify"
    restricted = bot.ask(question, "generic", books=["Book 7", "Book 8"])
    assert {c["id"] for c in evidence(restricted)} == {rows[7]["id"], rows[8]["id"]}
    assert (
        bot.ask(question.replace("crystal", "obsidian"), "generic", books=["Book 7", "Book 8"])[
            "answer"
        ]
        == retrieval.UNKNOWN
    )
    first = bot.ask(question, "dnd_35")
    assert first["route"] == "clarify" and len(first["choices"]) == 2
    assert "/private" not in first["answer"]
    history = [(question, first["answer"])]
    for n, book in enumerate(first["choices"], 1):
        hit = bot.ask(question, "dnd_35", source=book["title"].lower())
        assert hit["id"] == book["id"]
        assert hit["answer"] == ("60 miles" if hit["id"] == rows[1]["id"] else "90 miles")
        for reply in (str(n), book["title"], book["id"]):
            assert bot.ask(reply, history=history) == hit
    assert bot.ask("unsure", history=history)["answer"] == retrieval.UNKNOWN
    assert bot.ask("1", history=[(question, first["answer"] + "!")])["answer"] == retrieval.UNKNOWN
    with pytest.raises(ValueError):
        bot.ask("1", "dnd_4e", history)
    for bad in ("missing", rows[0]["id"], "Book 0"):
        assert bot.ask(question, "dnd_35", source=bad)["answer"] == retrieval.UNKNOWN
    assert bot.ask(question, "dnd_4e")["answer"] == retrieval.UNKNOWN


def test_scoped_multiplier_is_a_lookup():
    question = "What distance do I multiply my scouting rank by for visibility range?"
    assert hybrid.route(question, "dnd_35") == ("lookup", "dnd_35")
    assert hybrid.route("Multiply 5 by 7.", "dnd_35") == ("general", "dnd_35")


def test_overlapping_word_pairs_count_once():
    from keith_llm.quantities import independent_phrases, phrases

    query = phrases("How much cold damage does a ranged touch attack deal?")
    assert not independent_phrases(query, "A ranged touch attack deals fire damage.")
    assert independent_phrases(query, "A ranged touch attack deals cold damage.")


def test_exception_and_roll_evidence():
    from keith_llm.quantities import supports_request

    question = "How long is the gate open unless the guardian ends it?"
    assert supports_request(question, "It closes after 2 hours unless ended by the guardian.")
    assert not supports_request(question, "It lasts 2 hours unless ended by a storm.")
    question = "Which die should the sailor roll when boarding?"
    assert supports_request(question, "Each sailor rolls 1d8 when boarding.")
    assert not supports_request(question, "A sailor suffers 1d8 cold damage when boarding.")
    assert not supports_request(question, "The sailor takes 1d8 damage regardless of the roll.")


def test_consensus_checks_beyond_ranked_page():
    import sqlite3

    from keith_llm.quantities import candidates, consensus

    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            CREATE VIRTUAL TABLE passages USING fts5(body, system, doc UNINDEXED,
                offset UNINDEXED, tokenize='porter unicode61');
            CREATE VIRTUAL TABLE terms USING fts5vocab(passages,'row');
        """)
        body = "Violet crystal lanterns project beams for 30 miles."
        query = "How many miles can violet crystal lanterns project beams?"
        db.executemany(
            "INSERT INTO passages VALUES(?,?,?,?)",
            [(body, "fate", str(i % 2), i * 100) for i in range(80)]
            + [(body.replace("30", "50"), "fate", "third", 0)],
        )
        ranked = candidates(db, "fate", query)
        assert len(ranked) == 80 and {r[2] for r in ranked} == {"0", "1"}
        assert consensus(db, "fate", query, {"0": "first", "1": "second"}, ranked[0][0]) is None


def test_rule_keys_preserve_conditions_and_effects():
    from keith_llm.quantities import rule_key

    base = rule_key("The mist deals 2d6 damage on a failed save.")
    assert base == rule_key("The mist will deal 2d6 damage on a failed save.")
    for other in (
        "The mist may deal 2d6 damage on a failed save.",
        "The mist will not deal 2d6 damage on a failed save.",
        "The mist deals 2d6 damage on a successful save.",
        "The mist deals 2d6 damage on a failed save unless shielded.",
        "The mist deals 2d6+1 damage on a failed save.",
    ):
        assert base != rule_key(other)
    rule = "The threshold represents the target for a roll of 3d6."
    assert rule_key(rule) == rule_key("The rating represents how effective a tool is; " + rule)
    for prefix in (
        "The threshold represents how effective a tool is; ",
        "The rating represents how effective a tool is when wet; ",
        "The rating represents how many dice to roll per turn; ",
        "The tool must be ready; ",
    ):
        assert rule_key(rule) != rule_key(prefix + rule)


def test_ocr_terms_and_range_targets():
    from keith_llm.quantities import eligible, ocr_terms

    assert ocr_terms("intheir house with akey and the fair leveIs", ["their", "levels"]) == (
        "in their house with akey and the fair levels"
    )
    match = (1, "The trap hits 2d4 targets in range.", "doc", 0, 6, True)
    assert not eligible([match], "What is the range of the trap?")
    assert eligible([match], "How many targets can the trap hit?")


def test_handbook_agreement_requires_complete_matching_rules():
    from keith_llm.quantities import PHB, same_rules

    raw = "Ifawake, a guard sees for 4 hours inbright light."
    clean = "If awake, a guard sees for 4 hours in bright light."
    assert same_rules([(PHB, raw), ("book", clean)])
    assert not same_rules([("other", raw), ("book", clean)])
    for altered in ("Ifasleep", "Unlessawake", "Ifnotawake"):
        assert not same_rules([(PHB, raw.replace("Ifawake", altered)), ("book", clean)])
    for altered in ("minutes", "days", "hours only"):
        assert not same_rules([("book", clean), (PHB, raw.replace("hours", altered))])
    assert not same_rules([(PHB, raw + " Except at dawn."), ("book", clean)])


def test_named_senses_require_the_creature():
    from keith_llm.quantities import supports_request

    specific = "What is the range at which a cave-bat detects motion?"
    assert not supports_request(specific, "You can detect motion within 20 feet.")
    assert supports_request(specific, "A cave-bat detects motion within 20 feet.")


def test_spell_range_requires_header_subject_and_unique_offset():
    import sqlite3

    from keith_llm.quantities import PHB, spell_range

    question = "What is the range of Pale Star?"
    body = "PALE STAR 2nd-level illusion Casting Time: 1 action Range: 60 feet Components: V."
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(body, doc, offset)")
        db.execute("INSERT INTO passages VALUES(?,?,?)", (body, PHB, 0))
        hit = dict(id=PHB, offset=body.index("60"), answer="60 feet")
        assert spell_range(db, question, hit)["subject"] == "pale star"
        assert spell_range(db, question, dict(hit, offset=0)).get("field") is None
        assert spell_range(db, "What is the range of Star?", hit) == hit
        db.execute("INSERT INTO passages VALUES(?,?,?)", (body.replace("60", "30"), PHB, 200))
        assert spell_range(db, question, hit) == hit


def test_context_requires_same_document_exact_offset_and_query_phrase(monkeypatch):
    import sqlite3

    from keith_llm.quantities import contextual_match

    monkeypatch.setattr(retrieval, "connect", lambda: sqlite3.connect(":memory:"))
    question = "Which die gives the minutes needed for painting portraits during class?"
    body = "Painting requires 1d6 minutes during class."
    prefix = "The class covers painting portraits. "
    hit = dict(text=prefix + body, start=0)
    monkeypatch.setattr(retrieval, "search", lambda *args, **kwargs: [hit])
    matches = [(0.5, body, "book", len(prefix), 4, True)]
    assert contextual_match(matches, question) == 0
    hit["start"] = 1
    assert contextual_match(matches, question) is None
    hit["start"] = 0
    hit["text"] = hit["text"].replace("portraits", "landscape")
    assert contextual_match(matches, question) is None


def test_requested_measurement_and_subject():
    from keith_llm.quantities import eligible

    def matches(question, body):
        return eligible([(1, body, "book", 0, 6, True)], question)

    q = "How deep is a typical gravel pit?"
    assert not matches(q, "A typical hunting pit is 20 feet deep.")
    assert matches(q, "The gravel pit is 20 feet deep.")
    q = "What distance can a caravan cover in a day?"
    assert not matches(q, "A caravan travels for 8 hours each day.")
    assert matches(q, "A caravan covers 15 miles a day.")
    assert not matches("How recently must the gate be opened?", "It is 20 feet wide.")
    q = "What is the casting time of Silver Cloud?"
    assert not matches(q, "Silver Cloud lasts 10 minutes.")
    assert not matches(q, "Silver Cloud Range: 20 feet")
    assert matches(q, "Silver Cloud Casting Time: 10 minutes")


def test_ocr_boundaries_do_not_erase_different_conditions():
    from keith_llm.quantities import PHB, same_rules

    clean = "A torch burns in a 10-foot radius for 2 hours."
    raw = "• Atorch burns ina10-\u00ad‐‐foot radius for 2 hours."
    assert same_rules([("source", clean), (PHB, raw)])
    assert not same_rules([("source", clean), (PHB, raw.replace("10-", "20-"))])
    assert not same_rules([("source", clean), (PHB, raw.replace("hours", "rounds"))])
    assert not same_rules([("source", clean), (PHB, raw.replace("burns", "never burns"))])
    assert not same_rules([("source", clean), ("other", raw)])


def test_competing_conditions_and_range_field():
    import sqlite3

    from keith_llm.quantities import candidates

    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
        CREATE VIRTUAL TABLE passages USING fts5(body,system,doc UNINDEXED,
          offset UNINDEXED, tokenize='porter unicode61');
        CREATE VIRTUAL TABLE terms USING fts5vocab(passages,'row');
        """)
        lines = [
            "A blinded creature can move within 10 feet of the beacon.",
            "A charmed creature can move within 50 feet of the beacon.",
            "Casting Time: 1 action Range: 90 feet The guardian disappears when the spell ends.",
            "If the guardian moves beyond 40 feet the spell ends.",
        ]
        db.executemany("INSERT INTO passages VALUES(?, 'dnd5e', 'x', 0)", [(t,) for t in lines])
        for question, index in [
            ("How close can a blinded creature move to the beacon?", 0),
            ("How far must the guardian move to end the spell?", 3),
        ]:
            assert [r[1] for r in candidates(db, "dnd5e", question)] == [lines[index]]


def test_number_spellings_and_proximity_units():
    from keith_llm.quantities import eligible

    def check(question, body):
        return eligible([(1.0, body, "doc", 0, 7, True)], question)

    question = "How many miles does one grid square cover?"
    assert check(question, "1 grid square covers 5 miles.")
    assert check(question.replace("one", "2"), "Two grid squares cover 10 miles.")
    assert not check(question, "Two grid squares cover 10 miles.")
    assert not check("How near must a guard be?", "The guard returns in 5 hours.")
    assert hybrid.QUANTITY.search("How near must a guard be?")


def test_named_feature_requires_matching_local_heading(tmp_path, monkeypatch):
    import sqlite3

    from keith_llm.quantities import PHB, qualified_matches

    path = tmp_path / "chunks"
    question = "How far can you see with Moon Sight?"
    matches = []
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(body,system,doc,offset)")
        for heading, value in [("Sun Sight.", 30), ("Moon Si{jht.", 10)]:
            body = f"You can see up to {value} feet."
            text = heading + " " + body
            db.execute("INSERT INTO passages VALUES(?,?,?,?)", (text, "dnd5e", PHB, value * 100))
            matches.append((0.8, body, PHB, value * 100 + text.index(body), 4, True))
        db.commit()
    monkeypatch.setattr(retrieval, "connect", lambda: sqlite3.connect(path))
    assert [m[1] for m in qualified_matches(matches, question, "dnd5e")] == [matches[1][1]]
    assert not qualified_matches(matches, question.lower(), "dnd_4e")
    assert not qualified_matches(matches, question.replace("Moon", "Star"), "dnd5e")


def test_cost_requires_context_and_unique_price(monkeypatch):
    from keith_llm.quantities import contextual_cost

    question = "What is the gold cost per tile when engraving a silver shield?"
    text = "Engraving a silver shield. Spend 12 gp for each tile."
    hits = [dict(text=text, start=90)]
    monkeypatch.setattr(retrieval, "search", lambda *args, **kwargs: hits)

    def cost(q):
        return contextual_cost(None, "dnd5e", q, "book")

    assert cost(question)["offset"] == 90 + text.index("12 gp")
    assert cost(question.replace("silver", "iron")) is None
    hits.append(dict(text=text.replace("12 gp", "30 gp"), start=900))
    assert cost(question) is None


def test_given_speed_is_not_the_movement_cost():
    from keith_llm.quantities import eligible

    body = "If your speed is 40 feet, you must spend 20 feet of movement to climb."
    question = "If my speed is 40 feet, how much movement do I spend to climb?"

    def options(text, query):
        return eligible([(1, text, "book", 0, 6, True)], query)

    span = options(body, question)[0][4]
    assert span[0] == "20 feet" and span.start() == body.index("20 feet")
    assert not options(body, question.replace("40", "30"))
    assert not options(body, "How much movement do I spend to climb?")
    assert not options(body + " Or spend 10 feet instead.", question)


def test_duration_and_price_require_matching_units_and_conditions():
    from keith_llm.quantities import eligible
    from scripts.hybrid.citations import verify_rule

    body = "The course lasts 14 days and costs 2 gp per week."
    q = "How many days does a course that costs two gold pieces per week last?"
    rows = [(1, body, "x", 0, 6, True)]
    assert eligible(rows, q)[0][4][0] == "14 days"
    for changed in (q.replace("two", "one"), q.replace("week", "day"), q.replace("days", "hours")):
        assert not eligible(rows, changed)
    doc = dict(text=body, source="Book.txt")
    citation = dict(
        start=0,
        length=len(body),
        offset=body.index("14"),
        text="14 days",
        title="Book",
        sha256=hashlib.sha256(body.encode()).hexdigest(),
    )
    assert verify_rule(doc, citation, q)
    with pytest.raises(ValueError):
        verify_rule(doc, citation)
    with pytest.raises(ValueError):
        verify_rule(doc, dict(citation, text="2 gp", offset=body.index("2 gp")), q)


def test_frequency_distance_and_reduction_are_not_interchangeable():
    from keith_llm.quantities import eligible, matches_unit, supports_request

    assert hybrid.QUANTITY.search("How often can the guard repeat the check?")
    assert not matches_unit("How often can the guard repeat the check?", "20 feet")
    assert not matches_unit("What is the maximum distance?", "1 round")
    q = "What dice do you roll to reduce morale?"
    assert supports_request(q, "Reduce morale by 2d6.")
    assert not supports_request(q, "Increase morale by 2d6.")
    assert not eligible([(1, "Reduce morale by 2 points.", "x", 0, 5, True)], q)


def test_equipment_fields_require_exact_book_item_and_type():
    import sqlite3

    from keith_llm.quantities import PHB, equipment_field

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(body,system,doc,offset)")
        row = "Versatile (1d10) Hammer 20gp 1d6 bludgeoning 2 lb."
        db.execute("INSERT INTO passages VALUES(?, 'dnd5e', ?, 100)", (row, PHB))
        query = "What bludgeoning damage does a hammer deal?"
        hit = equipment_field(db, query, PHB)
        assert hit["answer"] == "1d6"
        assert hit["offset"] == 100 + row.index("1d6")
        assert equipment_field(db, query.replace("bludgeoning", "piercing"), PHB) is None
        assert equipment_field(db, query, "other") is None
        db.execute(
            "INSERT INTO passages VALUES(?, 'dnd5e', ?, 200)", (row.replace("1d6", "1d8"), PHB)
        )
        assert equipment_field(db, query, PHB) is None


def test_equipment_price_checks_currency_and_table():
    import sqlite3

    from keith_llm.quantities import PHB, equipment_field

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(body,system,doc,offset)")
        db.execute("INSERT INTO passages VALUES(?, 'dnd5e', ?, 0)", ("Gear\nRope 3 sp 4 lb.", PHB))
        assert (
            equipment_field(db, "What is the price of rope in the gear table?", PHB)["answer"]
            == "3 sp"
        )
        assert not equipment_field(db, "What is the price of rope in the tools table?", PHB)
        assert not equipment_field(db, "What is the price of rope in gold pieces?", PHB)


def test_dice_factor_and_actor_are_required():
    from keith_llm.quantities import supports_request

    question = "Which dice do you roll before multiplying by 4?"
    assert supports_request(question, "Capacity is 2d6 × 4.")
    assert not supports_request(question, "Capacity is 2d6 × 40.")
    assert not supports_request(question, "Capacity is 4 × 2d6.")
    assert not supports_request("How far does the cart move?", "The rider moves 5 feet.")
    assert hybrid.QUANTITY.search("What is a garnet worth?")


def test_qualified_immunity_and_hit_point_questions():
    from keith_llm.quantities import matches_unit, supports_request

    q = "How long is a target immune after a save or the end of the enchantment?"
    assert not supports_request(q, "After a successful save the target is immune for 1 hour.")
    assert supports_request(
        q, "The target is immune for 1 hour after a save or after the enchantment ends."
    )
    q = "How many hit points does the blessing restore?"
    assert not matches_unit(q, "24 hours")
    assert matches_unit(q, "8 hit points")


def test_motion_distance_and_duration_in_the_same_sentence():
    from keith_llm.quantities import requested_spans

    q = "How far can you move the lantern?"
    body = "Move the\nlantern up to 20 feet to light a creature within 5 feet."
    assert [m[0] for m in requested_spans(body, q)] == ["20 feet"]
    q = "How near must the target be?"
    assert [m[0] for m in requested_spans("A target within 15 feet sleeps for 2 minutes.", q)] == [
        "15 feet"
    ]
    assert len(requested_spans("The target may be 10 feet or 30 feet away.", q)) == 2


def test_trade_price_binds_weight_and_material_before_value():
    from keith_llm.quantities import supports_request

    q = "How much is a three-pound bar of copper worth?"
    assert supports_request(q, "A 3-pound copper bar is worth 1 gp.")
    assert not supports_request(
        q, "A 5-pound iron bar is worth 1 gp and resembles a 3-pound copper bar."
    )
    assert not supports_request(q, "A 4-pound copper bar is worth 1 gp.")


def test_adjacent_equipment_rows_require_matching_container():
    import sqlite3

    from keith_llm.quantities import PHB, equipment_field

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(body,system,doc,offset)")
        text = "Book 5gp Tonic (vial) 12 gp Rope 2gp"
        db.execute("INSERT INTO passages VALUES(?, 'dnd5e', ?, 0)", (text, PHB))
        q = "How much does one vial of tonic cost?"
        hit = equipment_field(db, q, PHB)
        assert hit["answer"] == "12 gp" and hit["offset"] == text.index("12")
        assert equipment_field(db, q.replace("vial", "flask"), PHB) is None


def test_range_ranking_retains_distance_terms_outside_save_triggers():
    import sqlite3

    from keith_llm.quantities import candidates

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE VIRTUAL TABLE passages USING fts5(body,system,doc,offset,tokenize='porter')"
        )
        db.execute("CREATE VIRTUAL TABLE terms USING fts5vocab(passages, 'row')")
        near = "A crystal sphere can sense distant thoughts within 30 feet."
        far = "A crystal sphere can sense distant thoughts as far away as 90 feet."
        for i, text in enumerate((near, far)):
            db.execute("INSERT INTO passages VALUES(?, 'dnd5e', ?, 0)", (text, str(i)))
        q = "How far away can a crystal sphere sense distant thoughts?"
        best, other = candidates(db, "dnd5e", q)
        assert best[1] == far and best[0] > other[0]
        trigger = "How far away can a crystal sphere be and still need to make a Wisdom save?"
        rule = "A crystal sphere within 60 feet must attempt a Wisdom save."
        db.execute("INSERT INTO passages VALUES(?, 'dnd5e', 'save', 0)", (rule,))
        best = candidates(db, "dnd5e", trigger)[0]
        assert best[1] == rule and best[0] == 1


def test_bright_radius_and_dice_distance_keep_their_own_units():
    from keith_llm.quantities import matches_unit, requested_spans

    q = "What is the radius of bright light from a beacon?"
    body = "The beacon casts bright light in a 20-foot radius and dim light for another 40 feet."
    (span,) = requested_spans(body, q)
    assert span[0] == "20-foot" and span.start() == body.index("20")
    assert not requested_spans("The beacon casts dim light for 40 feet.", q)
    q = "How far does a raft move in dice and modifiers?"
    body = "The raft moves 2d4+1 feet and takes 1d6 damage."
    assert [m[0] for m in requested_spans(body, q)] == ["2d4+1"]
    assert matches_unit(q, "2d4+1")
    assert not matches_unit(q, "1 hour")


def test_named_immunity_cannot_use_generic_duration():
    from keith_llm.quantities import supports_request

    q = "How long is the target immune to the warden's call?"
    assert not supports_request(q, "The target is immune to this effect for 1 hour.")
    assert supports_request(q, "The target is immune to the warden’s call for 1 hour.")


def test_inverted_table_names_require_exact_modifier_and_damage_type():
    import sqlite3

    from keith_llm.quantities import PHB, equipment_field

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(body,system,doc,offset)")
        body = "Bow, small 2 gp 1d4 piercing 2 lb."
        db.execute("INSERT INTO passages VALUES(?, 'dnd5e', ?, 100)", (body, PHB))
        q = "What piercing damage die does a small bow use?"
        hit = equipment_field(db, q, PHB)
        assert hit["answer"] == "1d4" and hit["offset"] == 100 + body.index("1d4")
        assert equipment_field(db, q.replace("small", "large"), PHB) is None
        assert equipment_field(db, q.replace("piercing", "slashing"), PHB) is None


def test_handbook_ocr_comparison_preserves_negation():
    from keith_llm.quantities import PHB, same_rules

    clean = "They lose their potency if they have not been consumed within 2 days."
    raw = "They lose lheir polency iflheyhave nolbeen consumed wilhin 2 days."
    assert same_rules([(PHB, raw), ("other", clean)])
    assert not same_rules([(PHB, raw), ("other", clean.replace("not ", ""))])
    assert not same_rules([(PHB, raw), ("other", clean.replace("2", "3"))])


def test_regeneration_requires_the_asked_creature_and_condition():
    from keith_llm.quantities import eligible

    q = "How many hit points does the troll regain if it has at least one hit point?"
    body = "The troll regains 8 hit points if it has at least l hit point."

    def check(text):
        return eligible([(1.0, text, "source", 0, 8, True)], q)

    assert check(body)[0][4][0] == "8 hit points"
    assert not check(body.replace("troll", "golem"))
    assert not check(body.replace("troll", "ice troll"))
    assert not check(body.replace("l hit point", "2 hit points"))


def test_scoped_table_questions_and_creative_requests():
    q = "How many rounds are listed for the feature in the monster design table?"
    assert hybrid.route(q, "dnd5e")[0] == "lookup"
    assert hybrid.route("Design a monster for my campaign.", "dnd5e")[0] == "creative"
    assert hybrid.QUANTITY.search("How soon do I have to reverse the effect?")


def test_named_hp_formula_needs_both_name_and_stat():
    from keith_llm.quantities import supports_request

    q = "What is the hit point dice expression for a cave bear?"
    assert not supports_request(q, "The cave bear deals 1d8 damage.")
    assert not supports_request(q, "Wolf Hit Points 8 (1d8 + 4)")
    assert supports_request(q, "Cave Bear\nHit Points 21 (3d10 + 5)")


def test_end_conditions_and_reference_point():
    from keith_llm.quantities import supports_request

    q = "How long does it last if the wizard stays alive and isn't incapacitated?"
    assert supports_request(q, "It lasts 1 minute or until the wizard is incapacitated or dies.")
    assert not supports_request(q, "It lasts 1 minute or until the wizard dies.")
    q = "How far away can a target be for me to hear it?"
    assert not supports_request(q, "A target within 30 feet of the sensor.")
    assert supports_request(q, "A target within 30 feet of you.")


def test_specific_damage_threshold_and_ocr_separator():
    from keith_llm.quantities import qualified_matches, same_rules

    q = "If a wolf takes 5 damage that would drop it to zero hit points, what happens?"
    rows = [(1, f"If the wolf takes {n} damage or less", "book", n, 5, True) for n in (15, 5)]
    assert qualified_matches(rows, q, "dnd5e") == [rows[1]]
    assert same_rules([("a", "A 50·foot line."), ("b", "A 50-foot line.")])
    assert not same_rules([("a", "A 50·foot line."), ("b", "A 20-foot line.")])


def test_distance_actions_and_timing_require_explicit_support():
    from keith_llm.quantities import supports_request

    q = "How far can you teleport to a space you can see?"
    assert not supports_request(q, "You return to a space you can see within 10 feet.")
    assert supports_request(q, "You teleport to a space you can see within 60 feet.")
    q = "How close must a creature be to Dash toward the target?"
    assert not supports_request(q, "It moves toward the target within 5 feet.")
    q = "How far must a beast move before a hit on the same turn?"
    assert not supports_request(q, "If it moves 10 feet right before the hit.")
    assert supports_request(q, "If it moves 10 feet before hitting on the same\nturn.")


def test_duration_roll_matches_requested_unit():
    from keith_llm.quantities import requested_spans

    body = "A gate remains open for 2d4 minutes or 1d6 rounds."
    q = "Which dice expression gives the duration measured in rounds?"
    assert [m[0] for m in requested_spans(body, q)] == ["1d6"]
    assert not requested_spans(body, q.replace("rounds", "days"))


def test_weapon_price_can_precede_damage_but_does_not_repair_dice():
    import sqlite3

    from keith_llm.quantities import PHB, equipment_field

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(body,system,doc,offset)")
        text = "Crossbow, large 35 gp 1dlO piercing 20 lb."
        db.execute("INSERT INTO passages VALUES(?, 'dnd5e', ?, 500)", (text, PHB))
        hit = equipment_field(db, "How much does a large crossbow cost?", PHB)
        assert hit["answer"] == "35 gp" and hit["offset"] == 500 + text.index("35")
        q = "What is the damage die for a large crossbow's piercing attack?"
        assert equipment_field(db, q, PHB) is None


def test_ocr_handbook_agreement_checks_all_competing_passages(monkeypatch):
    from keith_llm import quantities as mod

    q = "How long can a crystal sentinel remain awake?"
    clean = "A crystal sentinel can remain awake for 8 hours."
    raw = "Acrystal sentinel can remain awake for 8 hours."
    books = {"other": "Other", mod.PHB: "Handbook"}
    extra = []

    def matches(db, system, question, source, *, minimum=None):
        if source == mod.PHB:
            return [(0.8, raw, mod.PHB, 0, 5, True)] + (extra if minimum is not None else [])
        return [(1.0, clean, "other", 0, 6, True)]

    def single(db, system, question, doc):
        text = clean if doc == "other" else raw
        return dict(id=doc, answer="8 hours", offset=text.index("8"))

    monkeypatch.setattr(mod, "candidates", matches)
    monkeypatch.setattr(mod, "quantity", single)
    assert mod.consensus(None, "dnd5e", q, books, 1, scope=books)["answer"] == "8 hours"
    extra.append((0.79, raw.replace("can", "cannot"), mod.PHB, 80, 5, True))
    assert mod.consensus(None, "dnd5e", q, books, 1, scope=books) is None


@pytest.mark.parametrize(
    "question,body,expected",
    [
        (
            "What is its flying speed?",
            "Walking speed is 20 feet and flying speed is 60 feet.",
            "60 feet",
        ),
        (
            "What is its long range?",
            "Normal range of 30 feet and long range of 90 feet.",
            "90 feet",
        ),
        (
            "How long is a short rest?",
            "A short rest of 1 hour and a long rest of 8 hours.",
            "1 hour",
        ),
        (
            "What is the shortest duration?",
            "A duration of 1 minute or longer, up to 4 hours.",
            "1 minute",
        ),
        (
            "How far can I see in fog?",
            "In rain, visibility is 1 mile, and in fog it is 50 feet.",
            "50 feet",
        ),
        (
            "What damage dice apply to the caster?",
            "1d4 force damage to the target and 2d4 force damage to the caster.",
            "2d4",
        ),
        (
            "What is it worth in trade?",
            "It costs 10 gp to make and is worth 15 gp in trade.",
            "15 gp",
        ),
    ],
)
def test_select_labeled_quantity_without_rewriting_source(question, body, expected):
    from keith_llm.quantities import requested_spans

    (span,) = requested_spans(body, question)
    assert span[0] == expected and span.start() == body.index(expected)


def test_multiple_speeds_with_no_matching_label():
    from keith_llm.quantities import requested_spans

    body = "Walking speed is 20 feet and flying speed is 60 feet."
    assert not requested_spans(body, "What is its swimming speed?")
    assert len(requested_spans(body, "What is its speed?")) == 2


def test_breath_duration_uses_preceding_variant_heading(monkeypatch):
    import sqlite3

    from keith_llm import quantities

    rows = [(1, "The crab can hold its breath.", "book", i, 5, True) for i in (0, 1)]

    def context(db, system, doc, body, start, *, window):
        heading = (
            "Giant Crab Large beast, unaligned Armor Class 12"
            if start
            else "Crab Small beast, unaligned Armor Class 10"
        )
        return (heading + " " * 350)[-window:]

    monkeypatch.setattr(retrieval, "connect", lambda: sqlite3.connect(":memory:"))
    monkeypatch.setattr(quantities, "preceding_text", context)
    q = "How long can a crab hold its breath out of water?"
    assert quantities.qualified_matches(rows, q, "dnd5e") == rows[:1]
    assert (
        quantities.qualified_matches(rows, q.replace("a crab", "a giant crab"), "dnd5e") == rows[1:]
    )


def test_rope_length_requires_matching_price():
    import sqlite3

    from keith_llm.quantities import PHB, equipment_field

    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE passages USING fts5(body,system,doc,offset)")
        body = "Rope, hemp (40 feet) 3gp Clothes, fine 15gp 6lb."
        db.execute("INSERT INTO passages VALUES(?, 'dnd5e', ?, 20)", (body, PHB))
        q = "What length of hemp rope does the equipment table list for 3 gp?"
        hit = equipment_field(db, q, PHB)
        assert hit["answer"] == "40 feet" and hit["offset"] == body.index("40") + 20
        assert equipment_field(db, q.replace("3 gp", "15 gp"), PHB) is None


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "question,answers",
    [
        (
            "What dice determine the supply for a sling?",
            ("3d6 stones for a sling", "2d8 arrows for a bow"),
        ),
        ("How deep must the pool be?", ("20 feet deep", "80 feet square")),
        (
            "How much does the second diagonal square cost?",
            ("second diagonal square counts as 10 feet", "first diagonal square counts as 5 feet"),
        ),
        (
            "How long can I stand watch at most?",
            ("watch for no more than 2 hours", "rest for at least 8 hours"),
        ),
        ("What dice determine the number of travelers?", ("1d6 + 4 travelers", "2d4 days")),
        ("Which dice determine the damage for a barrel?", ("6d6 for a barrel", "2d6 for a flask")),
    ],
)
def test_selection_is_independent_of_quantity_order(question, answers, first):
    from keith_llm.quantities import VALUE, requested_spans

    text = ", ".join(answers if first else reversed(answers))
    expected = VALUE.search(answers[0])[0]
    (span,) = requested_spans(text, question)
    assert span[0] == expected and span.start() == text.index(expected)


def test_do_not_choose_between_ambiguous_rolls_or_unrelated_limits():
    from keith_llm.quantities import matches_unit, requested_spans, supports_request

    q = "What dice determine the damage?"
    assert len(requested_spans("Roll 1d6 for fire or 2d4 for cold.", q)) != 1
    assert not requested_spans(
        "A rest lasts at least 8 hours.", "How long can I stand watch at most?"
    )
    q = "What is the maximum number of hours per day?"
    assert matches_unit(q, "1 hour")
    assert matches_unit(q, "7 hours")
    assert not matches_unit(q, "9 miles")
    assert not supports_request(
        "What does the second diagonal square cost?", "Each square costs 5 feet."
    )


def test_damage_choice_requires_both_types_in_the_same_clause():
    from keith_llm.quantities import supports_request

    q = "What dice determine the damage when I can choose cold or fire damage?"
    assert supports_request(q, "The target takes 2d6 cold or fire damage.")
    assert not supports_request(q, "Take 3d6 fire damage and 1d6 cold damage.")
    assert not supports_request(q, "Take 3d6 fire damage or 1d6 poison damage.")
