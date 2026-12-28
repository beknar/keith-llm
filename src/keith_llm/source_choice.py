"""Resolve book choices only within the current game system."""

import re
from pathlib import Path

from keith_llm.retrieval import UNKNOWN

PROMPT = "Which source book or edition should I use for "


def title(path):
    name = Path(path.replace("\\", "/")).name
    return re.sub(r"(?i)(?:\.(?:pdf|txt|epub|html?))+$", "", name)


def clarify(system, books, *, campaign=False):
    prefix = CAMPAIGN_PROMPT if campaign else PROMPT
    choices = [dict(id=doc, title=name) for doc, name in books[:6]]
    labels = [f"{i}. {b['title']}" for i, b in enumerate(choices, 1)]
    return dict(
        route="clarify",
        system=system,
        choices=choices,
        answer=f"{prefix}{system}? Reply with a number or book title.\n" + "\n".join(labels),
    )


def resolve(db, system, source):
    if not isinstance(source, str) or not source.strip() or len(source) > 512:
        raise ValueError("Invalid source")
    key = source.strip().casefold()
    if re.fullmatch("[0-9a-f]{40}", key):
        row = db.execute("SELECT id FROM docs WHERE system=? AND id=?", (system, key)).fetchone()
        return row[0] if row else dict(answer=UNKNOWN)
    matches = []
    for doc, path in db.execute("SELECT id,source FROM docs WHERE system=? ORDER BY id", (system,)):
        name = title(path)
        if name.casefold() == key:
            matches.append((doc, name))
    if not matches:
        return dict(answer=UNKNOWN)
    if len(matches) > 1:
        return clarify(system, matches)
    return matches[0][0]


CAMPAIGN_PROMPT = "Choose a campaign book for "


def campaign_books(db, system, books):
    """Resolve every requested title or ID in this system, without partial fallback."""
    if not isinstance(books, list) or not books:
        raise ValueError("Expected a nonempty book list")
    keys = []
    for book in books:
        if not isinstance(book, str) or not book.strip() or len(book) > 512:
            raise ValueError("Invalid campaign book")
        keys.append(book.strip().casefold())
    choices = {key: {} for key in keys}
    for doc, path in db.execute("SELECT id,source FROM docs WHERE system=?", (system,)):
        name = title(path)
        for key in (doc, name.casefold()):
            if key in choices:
                choices[key][doc] = name
    if any(len(options) != 1 for options in choices.values()):
        return {}
    return {doc: name for options in choices.values() for doc, name in options.items()}


def list_books():
    """Find local document IDs without exposing filesystem paths."""
    import argparse
    import json
    from contextlib import closing

    from keith_llm.constants import SYSTEMS
    from keith_llm.retrieval import connect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system", choices=SYSTEMS)
    parser.add_argument("contains", nargs="?", default="")
    args = parser.parse_args()
    with closing(connect()) as db:
        matches = [
            dict(id=doc, title=title(path))
            for doc, path in db.execute(
                "SELECT id,source FROM docs WHERE system=? ORDER BY id", (args.system,)
            )
            if args.contains.casefold() in title(path).casefold()
        ]
    print(json.dumps(sorted(matches, key=lambda item: item["title"].casefold()), indent=2))


if __name__ == "__main__":
    list_books()
