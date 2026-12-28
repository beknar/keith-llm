"""Shared edition evidence for lookup and citation checks."""

import re
from pathlib import Path


def edition(doc):
    system = doc["system"]
    path = doc["source"].casefold()
    if doc.get("edition"):
        return str(doc["edition"]).casefold()
    if "dnd next final playtest" in path:
        return "next-final-playtest"
    if "d&d 3.5e" in path:
        return "3.5e"
    if "d&d basic revised" in path:
        return "basic-revised"
    if system == "d20_variants" and "star wars saga edition" in Path(path).name:
        return "star-wars-saga"
    if system == "warhammer_40k" and "/rogue trader/" in path and "1.4" in path:
        return "rogue-trader-1.4"
    if system == "shadowrun":
        versions = set(
            re.findall(
                r"\bshadowrun,? (first|second|third|fourth|fifth|sixth) edition\b",
                doc["text"],
                re.I,
            )
        )
        return next(iter(versions)).lower() if len(versions) == 1 else None
    if system in {"dnd_becmi", "dnd_4e", "dnd5e", "dnd_35", "dnd_2e", "add_1e"}:
        return system
    return None


# Verified training documents containing Next rules outside the playtest folder.
# Mixed rulebooks are excluded whole because lookup is scoped by document.
NEXT_DOCUMENTS = frozenset(
    {
        "80acb9848674d7a7e53176d6071dfc8dde1f2592",  # Mines of Madness
        "d4032286afcfd19f7a60b393f014d6f5e80e476a",  # Confrontation at Candlekeep
        "15953a00a247e1eb4d2a30d850945f9a1ee6e2d6",  # Dead in Thay
        "337c0d7899cf596cc5646f608eee09ce09ece019",  # Murder in Baldur's Gate launch
        "aee795cea6604930430ce0dc2a206ca2c080db7d",  # Dungeon 221
    }
)


def excluded_from_lookup(doc):
    path = doc["source"].replace("\\", "/")
    return (
        doc["id"] in NEXT_DOCUMENTS
        or bool(re.search(r"(?i)\bd(?:&|n)d[ _-]+next\b", path))
        or str(doc.get("edition")).casefold() in {"next-final-playtest", "dnd next", "d&d next"}
    )
