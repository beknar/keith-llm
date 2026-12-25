"""Extend only the training stream. Keep a separate general-language validation bin."""

import hashlib
import json
import re
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from keith_llm.artifacts import dataset_id, fingerprint
from keith_llm.tokenizer.wrapper import KeithTokenizer

ROOT = Path.home() / "keith-correction3"
OLD = Path("data/fresh/tokens")
BASE = Path("checkpoints/capacity-350m/continued")
LIMITS = {"wiki": 420_000_000, "books": 160_000_000}


def anchors(text):
    # Sample normalized 96-byte passages at content-defined boundaries.
    raw = re.sub(rb"[^a-z]+", b" ", text.lower().encode())
    return {
        hashlib.blake2b(m[0], digest_size=12).digest()
        for m in re.finditer(rb" the [a-e].{90}", raw)
    }


def clean(row, source):
    text = row["text"]
    if not text or "<|" in text or "### Instruction:" in text:
        return None
    if source == "books":
        parts = re.split(
            r"(?im)^\*{3}\s*(?:START|END) OF (?:THIS|THE) PROJECT GUTENBERG .*?$", text
        )
        if len(parts) != 3:
            return None
        text = parts[1]
        if re.search(r"(?i)project gutenberg|copyrighted", text):
            return None
        key = row["id"].split("-")[0]
    else:
        if re.match(r"(?i)^(list of |index of |outline of |timeline of |\d{4} in )", row["title"]):
            return None
        text = re.split(
            r"(?im)^ *(?:see also|references|external links|further reading|bibliography) *$", text
        )[0]
        key = row["id"]
    text = text.strip().replace("\r", "")
    if len(text) < 1700 or text.count(" ") < 250 or text.count(". ") < 4:
        return None
    if len(re.findall(r"[a-zA-Z]", text[:6000])) < 0.63 * min(6000, len(text)):
        return None
    if re.search(r"(?i)glass finch|kobold|brass key|silver lantern|### response:", text):
        return None
    if len(text) > 400000:
        text = text[:400000].rsplit(".", 1)[0] + "."
    return source + "/" + key, text


def build():
    parent = json.loads((OLD / "meta.json").read_text())
    identity = json.loads((BASE / "evaluation.json").read_text())
    if (
        dataset_id(OLD, parent) != identity["artifacts"]["dataset_id"]
        or fingerprint(BASE / "best.pt") != identity["checkpoint"]
    ):
        raise ValueError("parent mismatch")
    manifest = json.loads(Path("data/fresh/instructions/sources/manifest.json").read_text())
    index = set()
    digest = hashlib.sha256()
    with open("data/fresh/grouped.jsonl", "rb") as original:
        for line in original:
            digest.update(line)
            rec = json.loads(line)
            if rec["system"] == "generic" or rec["source_group"] not in manifest["groups"]:
                index.update(anchors(rec["text"]))
    if digest.hexdigest() != manifest["corpus_sha256"]:
        raise ValueError("corpus mismatch")
    print("protected anchors", len(index), flush=True)
    out = ROOT / "mix"
    out.mkdir(exist_ok=False)
    for file in ["train.bin", "val.bin", "tokenizer.json"]:
        shutil.copyfile(OLD / file, out / file)
    tok = KeithTokenizer.load(out / "tokenizer.json")
    prefix = tok.control_prefix("generic", "setting")
    sources = json.loads((ROOT / "sources.json").read_text())
    total = Counter(train=parent["n_train_tokens"])
    added = Counter()
    rejected = Counter()
    seen = set()
    general = []
    pending = []
    with (
        (out / "train.bin").open("ab") as train,
        (out / "general.bin").open("wb") as dev,
        (out / "documents.jsonl").open("w") as log,
    ):

        def flush():
            enc = tok._tok.encode_batch_fast([t for _, t in pending])
            for (r, _), e in zip(pending, enc, strict=True):
                ids = np.array(prefix + e.ids + [tok.eos_id], dtype=np.uint16)
                split = r["split"]
                r.update(start=total[split], length=len(ids))
                if split == "general":
                    general.append(r)
                ids.tofile(train if split == "train" else dev)
                total[split] += len(ids)
                added[r["system"], split] += len(ids)
                print(json.dumps(r), file=log)
            pending.clear()

        for entry in sources:
            path = ROOT / "sources" / entry["file"]
            source = "wiki" if path.name.startswith("train-") else "books"
            if added[source, "train"] >= LIMITS[source]:
                continue
            if fingerprint(path) != entry["sha256"]:
                raise ValueError(path)
            for batch in pq.ParquetFile(path).iter_batches(
                batch_size=256 if source == "wiki" else 8
            ):
                if added[source, "train"] >= LIMITS[source]:
                    break
                for row in batch.to_pylist():
                    parsed = clean(row, source)
                    if parsed is None:
                        rejected["quality"] += 1
                        continue
                    key, text = parsed
                    sig = anchors(text)
                    sha = hashlib.sha256(text.encode()).hexdigest()
                    if key in seen or sha in seen or not sig or not index.isdisjoint(sig):
                        rejected["overlap_or_no_anchors"] += 1
                        continue
                    seen.update([key, sha])
                    index.update(sig)
                    split = (
                        "general"
                        if int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 40 == 0
                        else "train"
                    )
                    pending.append(
                        (
                            dict(
                                id=key,
                                sha256=sha,
                                system=source,
                                doc_type="setting",
                                split=split,
                                shard=path.name,
                                url=row.get("url"),
                            ),
                            text,
                        )
                    )
                if pending:
                    flush()
            print(path.name, added, rejected, flush=True)
    if min(added[s, "general"] for s in LIMITS) < 50000:
        raise ValueError("missing development coverage")
    splits = dict(
        parent=parent["dataset_id"],
        documents_sha256=fingerprint(out / "documents.jsonl"),
        sources=sources,
        general_sha256=fingerprint(out / "general.bin"),
    )
    (out / "splits.json").write_text(json.dumps(splits, sort_keys=True))
    meta = {
        k: parent[k]
        for k in [
            "dtype",
            "vocab_size",
            "tokenizer_sha1",
            "n_val_tokens",
            "validation",
            "split_provenance",
        ]
    }
    meta.update(
        n_train_tokens=total["train"],
        n_general_tokens=total["general"],
        general=general,
        accepted=len(seen) // 2,
        rejected=rejected,
    )
    meta["dataset_id"] = dataset_id(out, meta)
    (out / "meta.json").write_text(json.dumps(meta))
    print("complete", total, meta["dataset_id"])


if __name__ == "__main__":
    build()
