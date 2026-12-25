"""Connect editions, archive members, scanned pages and high-overlap texts before BPE."""

import json
import re
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path

from rebuild import files, out, work

from keith_llm.data.splits import source_group


def families():
    locations = {str(p): i for i, (p, _) in enumerate(files)}
    rows = [
        r for r in json.loads((out / "audit.json").read_text())["documents"] if r["verdict"] == "OK"
    ]
    owner = {}
    parents = {r["id"]: r["id"] for r in rows}

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        a, b = sorted((root(i), root(j)))
        parents[b] = a

    def tag(k, i):
        join(owner.setdefault(k, i), i)

    buckets = defaultdict(list)
    sigs = {}
    for rec in rows:
        p = Path(rec["source"])
        i = rec["id"]
        tag(("stem", source_group(rec)), i)
        base = p.name.casefold()
        base = re.sub(r"(?:\.(?:pdf|txt|docx?|md|png|jpe?g|html?|rtf|epub))+$", "", base)
        base = re.sub(
            r"\b(?:\d+(?:st|nd|rd|th)?\s*(?:edition|ed\.?|e)|revised|copy|compressed|v\d+(?:\.\d+)*)\b",
            "",
            base,
        )
        base = re.sub(r"\s*\(\d+\)$", "", base)
        base = re.sub(r"[^a-z0-9]+", " ", base).strip()
        if len(base) >= 7:
            tag(("title", base), i)
        for part in p.parents:
            if part.suffix.casefold() in (".zip", ".rar", ".tar", ".7z", ".tgz"):
                tag(("archive", str(part).casefold()), i)
                break
        if re.search(r"\.(png|jpeg|jpg|tiff?|bmp)\.txt$", p.name, re.I) or re.search(
            r"scans?$|pre-gens$", p.parent.name, re.I
        ):
            tag(("scans", str(p.parent).casefold()), i)
        if rec["n_chars"] >= 500:
            sha, _, _, sig = json.loads((work / f"{locations[str(p)]}.json").read_text())
            assert sha == i
            sigs[i] = sig
            for n in range(0, 64, 3):
                if n + 3 <= 64:
                    buckets[(n, *sig[n : n + 3])].append(i)
    for bucket in buckets.values():
        for a, b in combinations(bucket, 2):
            if (
                root(a) != root(b)
                and sum(x == y for x, y in zip(sigs[a], sigs[b], strict=True)) >= 39
            ):
                join(a, b)
    groups = {k: root(k) for k in parents}
    print(
        time.ctime(),
        "protected groups",
        len(set(groups.values())),
        "documents",
        len(rows),
        flush=True,
    )
    return groups


def write_groups():
    groups = families()
    target = out / "grouped.jsonl"
    with (out / "corpus.clean.jsonl").open() as src, (out / "grouped.tmp").open("w") as dest:
        for line in src:
            rec = json.loads(line)
            rec["source_group"] = groups.pop(rec["id"])
            dest.write(json.dumps(rec, ensure_ascii=False) + "\n")
    assert not groups
    (out / "grouped.tmp").replace(target)
    return target
