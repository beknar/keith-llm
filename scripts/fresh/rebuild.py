"""Bounded-memory rebuild for this host, reusing the project cleaning, signatures and audit."""

import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from itertools import combinations
from multiprocessing import Pool
from pathlib import Path

from keith_llm.data.audit import score_text
from keith_llm.data.clean import clean_pages, clean_text, is_quality
from keith_llm.data.corpus import load_manifest
from keith_llm.data.dedup import _MERSENNE, _norm, _signature, shingle_hashes
from keith_llm.data.ingest import extract_pages

out = Path("data/fresh")
work = out / "stage"
work.mkdir(parents=True, exist_ok=True)
files = [
    (p, s)
    for s in load_manifest("data/sources.yaml")
    for p in sorted(Path().glob(s.glob))
    if p.is_file()
]
assert files and all(p.suffix.lower() in (".txt", ".pdf") for p, s in files)


def digest(s):
    return hashlib.sha256(s.encode()).digest()


def extract(i):
    p, s = files[i]
    dest = work / f"{i}.txt"
    if dest.exists():
        text = dest.read_text()
    else:
        text = clean_text(clean_pages(extract_pages(p)))
        tmp = dest.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(dest)
    if not is_quality(text):
        return i, None
    return i, digest(_norm(text))


def parahash(p):
    return digest(_norm(p))


def paras(i):
    return {
        parahash(p) for p in (work / f"{i}.txt").read_text().split("\n\n") if len(p.strip()) >= 80
    }


rng = random.Random(42)
perms = [(rng.randrange(1, _MERSENNE), rng.randrange(_MERSENNE)) for _ in range(64)]


def prepare(i):
    text = (work / f"{i}.txt").read_text()
    text = "\n\n".join(
        p for p in text.split("\n\n") if len(p.strip()) < 80 or parahash(p) not in boiler
    ).strip()
    if not text:
        return i, None
    p = work / f"{i}.clean"
    p.write_text(text)
    sha = hashlib.sha1(text.encode()).hexdigest()
    cache = work / f"{i}.json"
    if cache.exists():
        old = json.loads(cache.read_text())
        if old[0] == sha:
            return i, old
    stats = score_text(text)
    hs = shingle_hashes(text)
    info = [sha, len(text), stats, _signature(hs, perms) if hs else None]
    cache.with_suffix(".part").write_text(json.dumps(info))
    cache.with_suffix(".part").replace(cache)
    return i, info


def collect(fn, ids, n):
    start = time.time()
    with Pool(n, maxtasksperchild=250) as pool:
        for j, entry in enumerate(pool.imap_unordered(fn, ids, chunksize=1), 1):
            if j % 500 == 0 or j == len(ids):
                print(time.ctime(), fn.__name__, j, len(ids), int(time.time() - start), flush=True)
            yield entry


if __name__ == "__main__":
    print("sources", len(files), flush=True)
    order = sorted(range(len(files)), key=lambda i: files[i][0].stat().st_size, reverse=True)
    # Limit concurrent PDF memory on the original host.
    pdfs = [i for i in order if files[i][0].suffix.lower() == ".pdf"]
    hashes = dict(collect(extract, pdfs, 1))
    hashes.update(collect(extract, [i for i in order if i not in pdfs], 12))
    seen = set()
    unique = []
    for i in sorted(hashes):
        if hashes[i] and hashes[i] not in seen:
            unique.append(i)
            seen.add(hashes[i])
    print("unique", len(unique), flush=True)
    counts = Counter()
    for keys in collect(paras, unique, 10):
        counts.update(keys)
    boiler = {k for k, v in counts.items() if v > 3}
    del counts
    print("boilerplate", len(boiler), flush=True)
    prepared = dict(
        collect(prepare, sorted(unique, key=lambda i: files[i][0].stat().st_size, reverse=True), 12)
    )
    docs = {i: prepared[i] for i in unique if prepared[i]}
    buckets = defaultdict(list)
    for i, (_, _, _, sig) in docs.items():
        if sig:
            for band in range(16):
                buckets[(band, tuple(sig[4 * band : 4 * band + 4]))].append(i)
    drop = set()
    for bucket in buckets.values():
        for i, j in combinations(bucket, 2):
            if i in drop or j in drop:
                continue
            if sum(a == b for a, b in zip(docs[i][3], docs[j][3], strict=True)) / 64 >= 0.85:
                drop.add(i if docs[i][1] < docs[j][1] else j)
    report = []
    ids = set()
    with (out / "corpus.clean.partial").open("w") as f:
        for i, (sha, _n, stats, _) in docs.items():
            if i in drop or sha in ids:
                continue
            ids.add(sha)
            path, s = files[i]
            rec = dict(
                source=str(path),
                system=s.system,
                doc_type=s.doc_type,
                license=s.license,
                publishable=s.publishable,
                id=sha,
            )
            report.append({**rec, **stats})
            if stats["verdict"] != "OK":
                continue
            rec["text"] = (work / f"{i}.clean").read_text()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    verdicts = Counter(r["verdict"] for r in report)
    print("near", len(drop), "audit", verdicts, flush=True)
    (out / "audit.json").write_text(
        json.dumps(dict(n_documents=len(report), verdicts=verdicts, documents=report))
    )
    assert verdicts["OK"] > 0
    (out / "corpus.clean.partial").replace(out / "corpus.clean.jsonl")
