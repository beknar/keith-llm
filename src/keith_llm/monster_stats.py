"""Read named monster stat blocks from selected fifth edition sources."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from keith_llm.retrieval import POOL, UNKNOWN

INDEX = Path("data/correction4/monster-stats-v5.json")
MANUAL = "ddc3d0f63f0734b450fd078e8502c5302317e3d8"
SRD = "2600f7ff2dfd3c80efd43b0e3e1ca831787cd1bb"
BLOCK = re.compile(
    r"(?m)(?:^(?P<name>[A-Za-z][A-Za-z ’'(),-]{1,74})\s+|"
    r"(?-i:(?<![A-Za-z])(?P<inline>[A-Z]{3,}(?: [A-Z]{2,}){0,4})) )"
    r"(?:Tiny|Small|Medium|Large|Huge|Gargantuan) [^\n]{1,85}?, [^\n]{1,50}?(?:\nalignment)?\s+"
    r"Armor Class (?P<ac>\d+) *(?:\([^()\n]*\))?\s+"
    r"(?:System Reference Document 5\.1 +\d+\s+)?"
    r"Hit Points (?P<hp>\d+)\s*\((?P<dice>[^()\n]{2,23})\)\s+"
    r"Speed (?P<speed>\d+ *ft\.(?:, (?:climb|fly|swim|burrow) \d+ *ft\.)*(?: \(hover\))?)"
    r"(?=\s+(?:STR|\d+ \())",
    re.I,
)


def parse(text):
    result = {}
    for m in BLOCK.finditer(text):
        key = (m["name"] or m["inline"]).strip().casefold()
        record = {field: [m[field], m.start(field)] for field in ("hp", "ac", "speed", "dice")}
        if not re.fullmatch(r"\d+d\d+(?:\s*[+-]\s*\d+)?", m["dice"], re.I):
            record.pop("dice")
        result[key] = record if key not in result else None
    return result


def build():
    manifest = json.loads((POOL / "manifest.json").read_text())
    digest = hashlib.sha256()
    records = {}
    with (POOL / "train.jsonl").open("rb") as f:
        for line in f:
            digest.update(line)
            doc = json.loads(line)
            if doc["id"] not in (MANUAL, SRD):
                continue
            if (
                doc["system"] != "dnd5e"
                or manifest["groups"][doc["source_group"]] != "train"
                or hashlib.sha1(doc["text"].encode()).hexdigest() != doc["id"]
            ):
                raise ValueError("Invalid monster source")
            records[doc["id"]] = parse(doc["text"])
    if (
        not manifest["artifacts"]["verified"]
        or digest.hexdigest() != manifest["files"]["train"]
        or set(records) != {MANUAL, SRD}
    ):
        raise ValueError("Invalid pool")
    # Reject garbled inline headings unless the name is independently attested.
    from keith_llm.facts import fields

    names = set(records[SRD]) | {name for name, row in fields().items() if row.get("hp")}
    records[MANUAL] = {name: record for name, record in records[MANUAL].items() if name in names}
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with INDEX.open("x") as f:
        INDEX.chmod(0o600)
        json.dump(dict(pool=digest.hexdigest(), records=records), f)
    print({doc: len(items) for doc, items in records.items()})


@lru_cache(maxsize=1)
def records():
    index = json.loads(INDEX.read_text())
    if index["pool"] != json.loads((POOL / "manifest.json").read_text())["files"]["train"]:
        raise ValueError("Stale monster index")
    return index["records"]


def lookup_stat(question, source):
    if not INDEX.exists() or not source:
        return None
    q = question.casefold()
    fields = [
        field
        for field, pattern in (
            ("hp", "hit points?|hp"),
            ("ac", "armou?r class|ac"),
            ("speed", "speed"),
        )
        if re.search(r"\b(?:" + pattern + r")\b", q)
    ]
    if not fields:
        return None
    index = records()
    names = {
        name
        for book in index.values()
        for name in book
        if name in q and re.search(r"\b" + re.escape(name) + r"\b", q)
    }
    names = {name for name in names if not any(name != other and name in other for other in names)}
    if not names:
        return None
    if (
        len(names) != 1
        or len(fields) != 1
        or re.search(r"\b(?:2024|revised|homebrew|form|shape|disguise|companion|rider)\b", q)
    ):
        return dict(answer=UNKNOWN)
    subject = names.pop()
    record = index.get(source, {}).get(subject)
    if not record:
        return None
    field = fields[0]
    if field == "hp" and re.search(r"\b(?:dice|formula|expression)\b", q):
        field = "dice"
    if field not in record:
        return dict(answer=UNKNOWN)
    value, offset = record[field]
    answer = value
    if field == "speed":
        answer = "walk " + re.sub(r"(\d)ft\.", r"\1 ft.", value)
    return dict(
        answer=answer,
        field=field,
        subject=subject,
        system="dnd5e",
        id=source,
        offset=offset,
        citations=[dict(text=value, offset=offset)],
    )


if __name__ == "__main__":
    build()
