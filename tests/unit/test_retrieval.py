import hashlib
import json

import pytest

from keith_llm.retrieval import UNKNOWN, answer, build, connect, search


def setup_pool(tmp_path):
    docs = []
    for system, value in [("dnd5e", 12), ("dnd_4e", 17)]:
        text = f"The crimson beetle travels {value} feet in deep snow."
        docs.append(
            dict(
                system=system,
                id=hashlib.sha1(text.encode()).hexdigest(),
                source="book",
                source_group=system,
                text=text,
            )
        )
    raw = "".join(json.dumps(d) + "\n" for d in docs).encode()
    (tmp_path / "train.jsonl").write_bytes(raw)
    manifest = dict(
        artifacts=dict(verified=True),
        groups={r["system"]: "train" for r in docs},
        files=dict(train=hashlib.sha256(raw).hexdigest()),
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return docs


def test_grounding(tmp_path):
    docs = setup_pool(tmp_path)
    path = tmp_path / "db"
    build(tmp_path, path)
    conn = connect(path, tmp_path)
    q = "How far can a crimson beetle travel?"
    hits = search(conn, "dnd5e", "crimson beetle")
    assert len(hits) == 1 and hits[0]["id"] == docs[0]["id"]
    assert not search(conn, "dnd5e", "crimson beetle", docs[1]["id"])
    assert not search(conn, "dnd5e", "crimson beetle inventedxyz")
    assert answer(hits, q, lambda _: "2")["answer"] == UNKNOWN
    assert answer(hits, q, lambda _: "17 feet")["answer"] == UNKNOWN
    mask = docs[0]["text"].replace("12 feet", "___")
    assert answer(hits, q, lambda _: "snow", masked=mask)["answer"] == UNKNOWN
    result = answer(hits, q, lambda _: "12 feet", masked=mask)
    assert result["offset"] == docs[0]["text"].index("12 feet")
    conn.close()


def test_dev_excluded(tmp_path):
    setup_pool(tmp_path)
    p = tmp_path / "manifest.json"
    meta = json.loads(p.read_text())
    meta["groups"]["dnd5e"] = "dev"
    p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="invalid training"):
        build(tmp_path, tmp_path / "db")
    assert not (tmp_path / "db").exists()


def test_numbered_citation():
    from keith_llm.retrieval import cited_answer

    hits = [
        dict(id=i, text=text, source="book", system="game", start=50)
        for i, text in enumerate(["A hill", "Run 12 feet"])
    ]
    result = cited_answer(hits, "Distance?", lambda _: "12 feet [2]")
    assert result["id"] == 1 and result["offset"] == 54
    for raw in ("12 feet [1]", "12 feet [3]", "12 feet", "2 feet [2]", UNKNOWN):
        assert cited_answer(hits, "Distance?", lambda _, raw=raw: raw) == {"answer": UNKNOWN}
    assert cited_answer([], "Distance?", lambda _: pytest.fail()) == {"answer": UNKNOWN}


def test_relaxed_scope(tmp_path):
    docs = setup_pool(tmp_path)
    path = tmp_path / "db"
    build(tmp_path, path)
    conn = connect(path, tmp_path)
    query = "crimson beetle 17 feet"
    # Numeric terms shorter than three characters are ignored.
    assert [h["id"] for h in search(conn, "dnd5e", query, relaxed=True)] == [docs[0]["id"]]
    assert not search(conn, "dnd5e", query, docs[1]["id"], relaxed=True)
    assert not search(conn, "dnd5e", "crimson", relaxed=True)
    assert not search(conn, "dnd5e", query + " inventedxyz", relaxed=True)
    conn.close()


@pytest.mark.parametrize("stem", [False, True])
def test_next_exclusion(tmp_path, stem):
    from keith_llm.quantities import sentences
    from keith_llm.retrieval import chunks
    from keith_llm.source_choice import campaign_books, resolve

    docs = setup_pool(tmp_path)
    docs[1]["source"] = "DND Next Final Playtest/Bestiary.pdf.txt"
    raw = "".join(json.dumps(d) + "\n" for d in docs).encode()
    (tmp_path / "train.jsonl").write_bytes(raw)
    manifest = tmp_path / "manifest.json"
    meta = json.loads(manifest.read_text())
    meta["files"]["train"] = hashlib.sha256(raw).hexdigest()
    manifest.write_text(json.dumps(meta))
    path = tmp_path / "db"
    build(tmp_path, path, splitter=sentences if stem else chunks, stem=stem)
    db = connect(path, tmp_path)
    assert db.execute("SELECT doc FROM passages").fetchall() == [(docs[0]["id"],)]
    assert resolve(db, "dnd_4e", docs[1]["id"]) == {"answer": UNKNOWN}
    assert not campaign_books(db, "dnd_4e", ["Bestiary"])
    db.close()
