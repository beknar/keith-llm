"""Recheck scoped live lookup and verify quoted offsets against original sources."""

import argparse
import hashlib
import json
from pathlib import Path

from benchmark import QUESTIONS
from citations import score

from keith_llm.artifacts import fingerprint
from keith_llm.hybrid import Keith
from keith_llm.sft.balanced import read


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", action="store_true")
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--given-source", action="store_true")
    parser.add_argument("--followup", action="store_true")
    parser.add_argument("--reviewed", nargs="?", const=1, type=int, choices=(1, 2))
    parser.add_argument("--book-title", action="store_true")
    args = parser.parse_args()
    if args.book_title and (args.followup or args.given_source or not args.sentences):
        parser.error("Use --book-title with --sentences alone or with a question batch")
    holdout = Path(__file__).with_name("holdout.json")
    src = Path("data/correction3/lookup.jsonl")
    fresh = Path(__file__).with_name("fresh.json")
    if (
        fingerprint(holdout) != "7c2bd7382f4b8285215305d5fae9b787095902f479104c5b2fd3d1d4a658b5ab"
        or fingerprint(src) != "b00aa12ccadafa854e463d410c6a0517fbe924b24c0556d2a858c733b133b6cc"
        or fingerprint(fresh) != "90a3d5c087ffc2f345e1162e0a739924d01a3e9fda02a2fbbef93c528d39a690"
    ):
        raise ValueError("changed questions")
    reference = read(src)
    bot = Keith(sentence_search=args.sentences)
    results = []
    batches = [
        ("reviewed", json.loads(Path("scripts/correction3/questions.json").read_text()).items()),
        ("development", QUESTIONS.items()),
        ("fresh", json.loads(fresh.read_text()).items()),
    ]
    name = "sentences" if args.sentences else "current"
    if args.holdout:
        name += "-holdout"
        batches = [("holdout", json.loads(holdout.read_text()).items())]
    if args.reviewed:
        from question_review import approved

        if args.holdout or args.given_source:
            parser.error("Use reviewed questions separately")
        name += "-reviewed" if args.reviewed == 1 else "-reviewed-2"
        batches = [("reviewed", approved(args.reviewed).items())]
    if args.sentences and not args.given_source:
        name += "-choices"
    if args.followup:
        if not args.sentences or args.given_source:
            parser.error("followup requires sentence search without given source")
        name += "-followup"
    if args.given_source:
        if not args.sentences:
            parser.error("--given-source requires --sentences")
        name += "-given-source"
    if args.book_title:
        name += "-book-title"
    for label, items in batches:
        for index, q in items:
            row = reference[int(index)]
            system = row["system"]
            wrong = "dnd_4e" if system == "dnd5e" else "dnd5e"
            if args.book_title:
                from contextlib import closing

                from keith_llm.retrieval import connect
                from keith_llm.source_choice import title

                with closing(connect()) as db:
                    (path,) = db.execute(
                        "SELECT source FROM docs WHERE system=? AND id=?", (system, row["source"])
                    ).fetchone()
                hit = bot.ask(q, system, source=title(path))
                negative = bot.ask(q, wrong, source=title(path))
            elif args.given_source:
                from contextlib import closing

                from keith_llm.quantities import INDEX, quantity
                from keith_llm.retrieval import connect

                with closing(connect(INDEX)) as db:
                    hit = quantity(db, system, q, row["source"])
                    negative = quantity(db, wrong, q, row["source"])
            else:
                hit = bot.ask(q, system)
                negative = bot.ask(q, wrong)
                if args.followup and hit.get("choices"):
                    reply = next(
                        (
                            str(n)
                            for n, book in enumerate(hit["choices"], 1)
                            if book["id"] == row["source"]
                        ),
                        "unsure",
                    )
                    hit = bot.ask(reply, system, history=[(q, hit["answer"])])
            results.append(
                dict(
                    label=label,
                    index=index,
                    question_sha256=hashlib.sha256(q.encode()).hexdigest(),
                    hit=hit,
                    negative=negative,
                )
            )
    name += "-v9"
    path = Path(f"checkpoints/hybrid/expanded-v2/lookup-{name}.json")
    path.write_text(json.dumps(dict(results=results), indent=2))
    score(path)


if __name__ == "__main__":
    main()
