"""Local, training-only passage search and constrained extractive answers."""

import argparse
import hashlib
import json
import re
import sqlite3
from itertools import combinations
from pathlib import Path

from keith_llm.constants import SYSTEMS
from keith_llm.editions import excluded_from_lookup

POOL = Path("data/fresh/instructions/sources")
INDEX = Path("data/correction3/passages-v2.sqlite")
UNKNOWN = "Insufficient evidence."
IGNORE = set(
    "the and this with that which where what have from does when how for are was "
    "were you will can about only into any who could should would please "
    "give tell using find name list answer many much rule rules".split()
)


def chunks(text):
    start = 0
    while start < len(text):
        end = min(start + 1100, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + 850, end)
            if boundary != -1:
                end = boundary
        yield start, text[start:end]
        if end == len(text):
            break
        start = end - 260


def build(pool=POOL, path=INDEX, *, splitter=chunks, stem=False):
    manifest = json.loads((pool / "manifest.json").read_text())
    if not manifest["artifacts"]["verified"]:
        raise ValueError("unverified source manifest")
    digest = hashlib.sha256()
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".building")
    tmp.touch(exist_ok=False, mode=0o600)
    conn = sqlite3.connect(tmp)
    try:
        tokenizer = "porter unicode61" if stem else "unicode61"
        conn.executescript(f"""
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        PRAGMA cache_size=-262144;
        CREATE TABLE docs(id TEXT PRIMARY KEY,source TEXT,system TEXT,grp TEXT);
        CREATE VIRTUAL TABLE passages USING fts5(
            body,system,doc UNINDEXED,offset UNINDEXED, tokenize='{tokenizer}');
        CREATE VIRTUAL TABLE terms USING fts5vocab(passages,'row');
        CREATE TABLE metadata(digest TEXT);
        """)
        count = 0
        with (pool / "train.jsonl").open("rb") as stream:
            for i, line in enumerate(stream, 1):
                digest.update(line)
                r = json.loads(line)
                if (
                    manifest["groups"].get(r["source_group"]) != "train"
                    or hashlib.sha1(r["text"].encode()).hexdigest() != r["id"]
                ):
                    raise ValueError("invalid training document")
                if excluded_from_lookup(r):
                    continue
                conn.execute(
                    "INSERT INTO docs VALUES(?,?,?,?)",
                    (r["id"], r["source"], r["system"], r["source_group"]),
                )
                conn.executemany(
                    "INSERT INTO passages VALUES(?,?,?,?)",
                    ((body, r["system"], r["id"], start) for start, body in splitter(r["text"])),
                )
                count += 1
                if i % 500 == 0:
                    conn.commit()
                    print(i, flush=True)
        if not count or digest.hexdigest() != manifest["files"]["train"]:
            raise ValueError("pool fingerprint mismatch")
        conn.execute("INSERT INTO metadata VALUES(?)", (digest.hexdigest(),))
        conn.commit()
        print("indexed", count, flush=True)
    finally:
        conn.close()
    tmp.rename(path)


def connect(path=INDEX, pool=POOL):
    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    expected = json.loads((pool / "manifest.json").read_text())["files"]["train"]
    if conn.execute("SELECT digest FROM metadata").fetchone() != (expected,):
        conn.close()
        raise ValueError("wrong index")
    return conn


def search(conn, system, query, source=None, limit=4, *, relaxed=False):
    if system not in SYSTEMS or not 1 <= limit <= 20:
        raise ValueError("invalid scope")
    terms = list(
        dict.fromkeys(t for t in re.findall(r"[a-z0-9]{3,}", query.lower()) if t not in IGNORE)
    )[:48]
    ranked = []
    for t in terms:
        row = conn.execute("SELECT doc FROM terms WHERE term=?", (t,)).fetchone()
        if row is None:
            if len(t) >= 6:
                return []
            continue
        ranked.append((row[0], t))
    if len(ranked) < 2:
        return []
    phrase = " AND ".join(f'body:"{t}"' for _, t in sorted(ranked)[:5])
    if relaxed:
        # Match at least two indexed terms, retaining scope and unknown-term guards.
        terms = [f'body:"{t}"' for _, t in sorted(ranked)[:7]]
        phrase = "(" + " OR ".join(f"({a} AND {b})" for a, b in combinations(terms, 2)) + ")"
    args = [f'system:"{system}" AND ' + phrase, system]
    clause = ""
    if source:
        clause = " AND doc=?"
        args.append(source)
    sql = (
        "SELECT body,doc,offset FROM passages WHERE passages MATCH ? AND system=?"
        + clause
        + " ORDER BY rank LIMIT ?"
    )
    results = []
    for body, doc, start in conn.execute(sql, [*args, limit]):
        src = conn.execute(
            "SELECT source FROM docs WHERE id=? AND system=?", (doc, system)
        ).fetchone()
        if not src:
            raise ValueError("invalid citation")
        results.append(dict(text=body, source=src[0], id=doc, start=start, system=system))
    return results


def evidence_prompt(passages, question):
    if not 1 <= len(passages) <= 4:
        raise ValueError("expected one to four passages")
    context = "\n\n".join(f"[{i}] {text}" for i, text in enumerate(passages, 1))
    return (
        f"{context}\n\n{question}\nQuote the shortest answer followed by its source "
        f"number in brackets. If unsupported, reply {UNKNOWN}"
    )


def cited_answer(hits, question, generate):
    """Map the model's citation to a verified passage and literal character offset."""
    if not hits:
        return dict(answer=UNKNOWN)
    prompt = evidence_prompt([h["text"] for h in hits], question)
    raw = generate(prompt).strip()
    match = re.fullmatch(r"(.+?) \[([1-4])\]", raw)
    if not match or int(match[2]) > len(hits):
        return dict(answer=UNKNOWN)
    hit = hits[int(match[2]) - 1]
    return answer([hit], question, lambda _: match[1])


def answer(hits, question, generate, *, masked=None):
    """Quote-only retrieval. Reject answers without a literal support span."""
    for hit in hits:
        prompt = f"{hit['text']}\n\n{question} Quote only the answer from the passage."
        value = generate(prompt).strip()
        if not value or value == UNKNOWN or not re.search(r"\w", value):
            continue
        if masked is not None:
            if masked.count("___") != 1:
                raise ValueError("expected one blank")
            left, right = masked.split("___")
            start = hit["text"].find(left + value + right)
            if start < 0:
                continue
            position = start + len(left)
        else:
            match = re.search(r"(?<!\w)" + re.escape(value) + r"(?!\w)", hit["text"])
            if not match:
                continue
            position = match.start()
        if position >= 0:
            return dict(
                answer=value,
                id=hit["id"],
                source=hit["source"],
                system=hit["system"],
                offset=hit["start"] + position,
            )
    return dict(answer=UNKNOWN)


def ranked_sentence(conn, system, query, source=None):
    """Experimental sentence selection for quantity questions."""
    import math

    def terms(text):
        return set(re.findall(r"[a-z0-9]{3,}", text.lower())) - IGNORE

    candidates = search(conn, system, query, source, limit=20, relaxed=True)
    if not candidates:
        return []
    weights = {}
    for t in sorted(terms(query))[:48]:
        row = conn.execute("SELECT doc FROM terms WHERE term=?", (t,)).fetchone()
        if row:
            weights[t] = max(1, math.log(1_000_000 / row[0]))

    best = None
    high = 0
    for hit in candidates:
        for m in re.finditer(r"\S.*?(?:[.!?](?=\s|$)|$)", hit["text"], re.S):
            body = m.group()
            shared = terms(body) & weights.keys()
            if len(shared) < 3 or not re.search(r"\d", body):
                continue
            score = sum(weights[t] for t in sorted(shared))
            if score >= 0.4 * sum(weights.values()) and score > high:
                high = score
                best = dict(hit, text=body, start=hit["start"] + m.start())
    return [best] if best else []


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--system", choices=SYSTEMS)
    parser.add_argument("--question")
    parser.add_argument("--source", help="restrict results to a specific source document ID")
    parser.add_argument("--ckpt", type=Path)
    parser.add_argument(
        "--cited", action="store_true", help="use the evidence-trained model format"
    )
    parser.add_argument(
        "--ranked-quantity",
        action="store_true",
        help="experimental single-sentence ranking for quantity questions",
    )
    args = parser.parse_args()
    if args.build:
        build()
    elif args.system and args.question:
        db = connect()
        lookup = ranked_sentence if args.ranked_quantity else search
        hits = lookup(db, args.system, args.question, args.source)
        db.close()
        if args.ckpt:
            from keith_llm.cli import _inference
            from keith_llm.sft.balanced import TOKENIZER
            from keith_llm.sft.chat import chat_once

            args.device = "cuda"
            args.tokenizer = TOKENIZER
            args.allow_unverified = False
            model, tok, _, _ = _inference(args)
            print(
                json.dumps(
                    (cited_answer if args.cited else answer)(
                        hits,
                        args.question,
                        lambda q: chat_once(model, tok, q, temperature=0, max_new_tokens=64),
                    )
                )
            )
        else:
            print(json.dumps(hits, indent=2))
    else:
        parser.error("supply --build or --system and --question")
