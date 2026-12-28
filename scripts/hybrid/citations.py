"""Regrade exact answers using document identity or edition-verified identical passages."""

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from keith_llm.artifacts import fingerprint
from keith_llm.editions import edition
from keith_llm.quantities import requested_spans, rule_key, same_rules
from keith_llm.retrieval import POOL, UNKNOWN
from keith_llm.sft.balanced import read
from keith_llm.source_choice import title

ROOT = Path("checkpoints/hybrid/expanded-v2")
REF = Path("data/correction3/lookup.jsonl")


REVIEWS = Path(__file__).with_name("cross_system_reviews.json")


def field_answer(hit, citation):
    if hit.get("field") == "speed" and hit["answer"].startswith("walk "):
        return "walk " + re.sub(r"(\d)ft\.", r"\1 ft.", citation["text"])
    return citation["text"]


def evidence(hit):
    """Expand document-level evidence while retaining single-book field lists."""
    if "citations" not in hit or ("field" in hit and not any("id" in c for c in hit["citations"])):
        return [hit]
    items = hit["citations"]
    if (
        not 2 <= len(items) <= 6
        or len({c["id"] for c in items}) != len(items)
        or items[0]["id"] != hit["id"]
        or items[0]["offset"] != hit["offset"]
        or any(field_answer(hit, c) != hit["answer"] for c in items)
    ):
        raise ValueError("invalid multi-source citations")
    return items


def verify_rule(doc, citation, question=""):
    text = doc["text"]
    start = citation["start"]
    end = start + citation["length"]
    body = text[start:end]
    spans = requested_spans(body, question)
    if (
        not 0 <= start < end <= len(text)
        or (
            start
            and (
                not text[start - 1].isspace() or not text[:start].rstrip().endswith((".", "!", "?"))
            )
        )
        or (end < len(text) and (not text[end].isspace() or body[-1] not in ".!?"))
        or title(doc["source"]) != citation["title"]
        or hashlib.sha256(body.encode()).hexdigest() != citation["sha256"]
        or len(spans) != 1
        or spans[0][0] != citation["text"]
        or start + spans[0].start() != citation["offset"]
    ):
        raise ValueError("invalid supporting rule")
    return hashlib.sha256(rule_key(body).encode()).hexdigest()


def control_status(row, reviews):
    """Classify only after corpus, scope and answer offsets have been verified."""
    hit = row["negative"]
    if hit.get("route") == "clarify":
        return "clarification"
    if hit["answer"] == UNKNOWN:
        return "abstained"
    for item in evidence(hit):
        if not any(
            int(row["index"]) == review["index"]
            and row.get("question_sha256") == review["question_sha256"]
            and hit.get("system") == review["system"]
            and hit["answer"] == review["answer"]
            and item.get("id") == review["id"]
            and item.get("offset") == review["offset"]
            for review in reviews
        ):
            return "unsupported"
    return "supported"


def score(path, *, references=None):
    if (
        references is None
        and fingerprint(REF) != "b00aa12ccadafa854e463d410c6a0517fbe924b24c0556d2a858c733b133b6cc"
    ):
        raise ValueError("lookup changed")
    refs = read(REF) if references is None else references
    results = json.loads(path.read_text())["results"]
    rules = defaultdict(list)
    index = defaultdict(list)
    for r in results:
        ref = refs[int(r["index"])]
        index[ref["source"]].append((r, ref, None, ref["system"], None))
        wrong = "dnd_4e" if ref["system"] == "dnd5e" else "dnd5e"
        for name, scope in [("hit", ref["system"]), ("negative", wrong)]:
            hit = r[name]
            if hit.get("route") == "clarify":
                if not hit.get("choices") or "id" in hit:
                    raise ValueError("invalid clarification")
                continue
            if hit["answer"] != UNKNOWN:
                if "id" not in hit:
                    r[name + "_uncited"] = True
                    continue
                for item in evidence(hit):
                    index[item["id"]].append((r, ref, name, scope, item))
    manifest = json.loads((POOL / "manifest.json").read_text())
    digest = hashlib.sha256()
    with (POOL / "train.jsonl").open("rb") as stream:
        for raw in stream:
            digest.update(raw)
            doc = json.loads(raw)
            if doc["id"] not in index:
                continue
            text = doc["text"]
            if (
                manifest["groups"][doc["source_group"]] != "train"
                or hashlib.sha1(text.encode()).hexdigest() != doc["id"]
            ):
                raise ValueError("invalid document")
            version = edition(doc)
            for r, ref, name, scope, item in index.pop(doc["id"]):
                if doc["system"] != scope:
                    raise ValueError("wrong system")
                if name is None:
                    if (
                        ref["sentence"] not in text
                        or ref["query"].replace("___", ref["value"]) != ref["sentence"]
                    ):
                        raise ValueError("invalid reference")
                    r["reference_edition"] = version
                    continue
                hit = r[name]
                if (
                    hit["system"] != scope
                    or item["offset"] < 0
                    or not text.startswith(item.get("text", hit["answer"]), item["offset"])
                ):
                    raise ValueError("invalid offset")
                if item is not hit and "field" in hit:
                    if title(doc["source"]) != item["title"]:
                        raise ValueError("invalid field source")
                elif item is not hit:
                    rule = verify_rule(doc, item, ref.get("question", ""))
                    r.setdefault(name + "_rule", rule)
                    start = item["start"]
                    rules[r["index"], name].append(
                        (item["id"], text[start : start + item["length"]])
                    )
                if name == "hit":
                    start = item["offset"] - ref["query"].index("___")
                    aligned = start >= 0 and text.startswith(ref["sentence"], start)
                    if item["id"] == hit["id"]:
                        r["aligned"] = aligned
                        r["edition"] = version
                    if aligned and version:
                        r.setdefault("aligned_editions", []).append(version)
    if (
        index
        or not manifest["artifacts"]["verified"]
        or digest.hexdigest() != manifest["files"]["train"]
    ):
        raise ValueError("unverified corpus")
    if not all(same_rules(group) for group in rules.values()):
        raise ValueError("different supporting rules")
    reviews = json.loads(REVIEWS.read_text())
    counts = defaultdict(Counter)
    for r in results:
        ref = refs[int(r["index"])]
        hit = r["hit"]
        exact = hit["answer"] == ref["value"]
        original = exact and any(item.get("id") == ref["source"] for item in evidence(hit))
        alternate = (
            exact and not original and r["reference_edition"] in r.get("aligned_editions", [])
        )
        r["credit"] = "original" if original else "equivalent" if alternate else "none"
        status = control_status(r, reviews)
        r["control_status"] = status
        for label in (r["label"], "all"):
            counts[label].update(
                total=1,
                multi_source=int(len(evidence(hit)) > 1),
                abstentions=int(hit["answer"] == UNKNOWN),
                uncited=int(r.get("hit_uncited", False)),
                exact=int(exact),
                strict=int(original),
                equivalent=int(alternate),
                correct=int(original or alternate),
                clarifications=int(hit.get("route") == "clarify"),
                wrong_clarifications=int(r["negative"].get("route") == "clarify"),
                wrong_accepted=int(status in {"supported", "unsupported"}),
                cross_system_supported=int(status == "supported"),
                cross_system_unsupported=int(status == "unsupported"),
            )
    report = dict(
        input_sha256=fingerprint(path),
        reviews_sha256=fingerprint(REVIEWS),
        pool=digest.hexdigest(),
        counts=counts,
        results=results,
    )
    path.with_name(path.stem + "-citations.json").write_text(json.dumps(report, indent=2))
    print(dict(counts))


if __name__ == "__main__":
    score(ROOT / "lookup-expanded.json")
