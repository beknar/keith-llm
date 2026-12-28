"""Unambiguous extractive requests and explicitly scoped percentile checks."""

import re

from keith_llm.sft.excerpts import VALUE


def extract(question):
    if not re.search(r"\b(?:copy|extract|quote|return only)\b", question, re.I):
        return None
    dice = bool(re.search(r"\bdice expression\b", question, re.I))
    quantity = bool(re.search(r"\bquantity (?:with|and) (?:its |the )?unit\b", question, re.I))
    if dice == quantity:
        return None
    matches = list(VALUE.finditer(question))
    if len(matches) != 1:
        return None
    match = matches[0]
    if dice != bool(re.match(r"\d+d", match[0], re.I)):
        return None
    if dice and re.match(r"\s*[+-]", question[match.end() :]):
        return None
    return dict(answer=match[0], offset=match.start(), source="question")


def percentile(question):
    q = question.casefold()
    if not re.search(r"\b(?:percentile|d100)\b", q) or not re.search(
        r"\b(?:outcome|succeed|success|pass|result)\b", q
    ):
        return None
    if re.search(
        r"\b(?:bonus|penalty|modifier|advantage|disadvantage|except|critical|unless|not|fails?)\b",
        q,
    ):
        return None
    numbers = re.findall(r"(?<!\w)\d+\b", q)
    target = re.search(
        r"\b(under|below|less than|at most|at or below|over|above|at least) (\d+)\b", q
    )
    rolled = re.search(r"\b(?:rolled|roll is|result is|got) (\d+)\b", q)
    if (
        not target
        or not rolled
        or len(numbers) != 2
        or any(not 1 <= int(n) <= 100 for n in numbers)
    ):
        return None
    n, t = int(rolled[1]), int(target[2])
    success = {
        "under": n < t,
        "below": n < t,
        "less than": n < t,
        "at most": n <= t,
        "at or below": n <= t,
        "over": n > t,
        "above": n > t,
        "at least": n >= t,
    }
    return dict(answer="success" if success[target[1]] else "failure")
