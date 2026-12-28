"""Exact field lookup over verified fifth edition training documents."""

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from keith_llm.retrieval import POOL, UNKNOWN
from keith_llm.sft.pilot import WEAPONS

INDEX = Path("data/correction4/fields-v3.json")
HEADER = re.compile(
    r"(?m)^([^\n]{2,75})\n\n[TSMLHG] [^\n]+\nArmor Class ([0-9]+)\nHit Points ([0-9]+) "
)
SPELL = re.compile(
    r"(?m)^([^\n]{2,60})\n[^\n]+\nCasting Time: "
    r"([^\n]+(?:\n(?!Range:)[^\n]+){0,3})\nRange: ([^\n]+)"
)
ITEM = re.compile(
    r"(?m)^([A-Za-z][A-Za-z ,'-]{1,36}) (\d+ [gsc]p) (\d+d\d+ (?:slashing|piercing|bludgeoning)) "
)
FIELDS = [
    ("ac", r"armor class|armour class|ac"),
    ("hp", r"hit points|hp"),
    ("weapons", r"weapons?"),
    ("speed", r"speed"),
    ("languages", r"languages?|speak"),
    ("cr", r"challenge rating|cr"),
    ("casting", r"casting time|cast time|time to cast"),
    ("range", r"range"),
    ("cost", r"price|cost"),
    ("damage", r"damage"),
]


def build():
    manifest = json.loads((POOL / "manifest.json").read_text())
    digest = hashlib.sha256()
    records = {}

    def add(name, field, spans, doc):
        if not spans:
            return
        for value, pos in spans:
            if not doc["text"].startswith(value, pos):
                raise ValueError("invalid field offset")
        entry = records.setdefault(name.casefold(), {})
        rec = dict(id=doc["id"], spans=spans)
        if field in entry and entry[field] != rec:
            entry[field] = None
        else:
            entry[field] = rec

    with (POOL / "train.jsonl").open("rb") as f:
        for line in f:
            digest.update(line)
            doc = json.loads(line)
            if doc["system"] != "dnd5e":
                continue
            src = doc["source"]
            if src not in ("data/raw/dnd5e/bestiary/MM.txt", "data/seed/srd_5.1/SRD_CC_v5.1.pdf"):
                continue
            text = doc["text"]
            if (
                manifest["groups"][doc["source_group"]] != "train"
                or hashlib.sha1(text.encode()).hexdigest() != doc["id"]
            ):
                raise ValueError("unexpected document")
            if src.endswith("MM.txt"):
                for h in HEADER.finditer(text):
                    name = h[1]
                    next_header = re.search(
                        r"(?m)^[^\n]+\n\n[TSMLHG] [^\n]+\nArmor Class ", text[h.end() :]
                    )
                    end = h.end() + next_header.start() if next_header else len(text)
                    section = text[h.end() : end]
                    for i, field in [(2, "ac"), (3, "hp")]:
                        add(name, field, [(h[i], h.start(i))], doc)
                    for prefix, field in [
                        ("Speed", "speed"),
                        ("Challenge", "cr"),
                        ("Languages", "languages"),
                    ]:
                        m = re.search(r"(?m)^" + prefix + r" ([^\n]+)", section[:900])
                        if m:
                            add(name, field, [(m[1], h.end() + m.start(1))], doc)
                    spans = {}
                    for m in re.finditer(r"(?m)^([A-Za-z ]{2,24})$", section):
                        if m[1].casefold() in WEAPONS:
                            spans.setdefault(m[1], h.end() + m.start(1))
                    add(name, "weapons", list(spans.items()), doc)
            else:
                for pattern, fields in [(SPELL, ("casting", "range")), (ITEM, ("cost", "damage"))]:
                    for m in pattern.finditer(text):
                        for i, field in enumerate(fields, 2):
                            add(m[1], field, [(m[i], m.start(i))], doc)
    if not manifest["artifacts"]["verified"] or digest.hexdigest() != manifest["files"]["train"]:
        raise ValueError("unverified pool")
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    with INDEX.open("x") as f:
        INDEX.chmod(0o600)
        json.dump(dict(pool=digest.hexdigest(), records=records), f)
    print("subjects", len(records))


@lru_cache(maxsize=1)
def fields():
    index = json.loads(INDEX.read_text())
    if index["pool"] != json.loads((POOL / "manifest.json").read_text())["files"]["train"]:
        raise ValueError("stale index")
    return index["records"]


def lookup(question):
    q = question.casefold()
    wanted = [name for name, pat in FIELDS if re.search(r"\b(?:" + pat + r")\b", q)]
    if not wanted or not INDEX.exists():
        return None
    if re.search(r"\b(?:2024|revised|homebrew)\b", q):
        return dict(answer=UNKNOWN)
    matches = []
    for name in fields():
        if name in q and re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", q):
            matches.append(name)
    names = [
        name for name in matches if not any(name != other and name in other for other in matches)
    ]
    if not names:
        return None
    if len(names) != 1 or len(wanted) != 1:
        return dict(answer=UNKNOWN)
    if re.search(r"\b" + re.escape(names[0]) + r" (?:form|shape|disguise|companion|rider)\b", q):
        return dict(answer=UNKNOWN)
    field = wanted[0]
    rec = fields()[names[0]].get(field)
    if not rec:
        return dict(answer=UNKNOWN)
    spans = rec["spans"]
    if re.search(r"\b(?:name|list|give) one\b", q):
        spans = spans[:1]
    return dict(
        answer=", ".join(s[0] for s in spans),
        id=rec["id"],
        system="dnd5e",
        field=field,
        subject=names[0],
        offset=spans[0][1],
        citations=[dict(text=v, offset=i) for v, i in spans],
    )


if __name__ == "__main__":
    build()
