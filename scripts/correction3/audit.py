"""Check extension boundaries and reconstruct a sample from every input shard."""

import hashlib
import json
from collections import Counter, defaultdict

import numpy as np
import pyarrow.parquet as pq
from build import OLD, ROOT, clean

from keith_llm.artifacts import dataset_id, fingerprint
from keith_llm.tokenizer.wrapper import KeithTokenizer


def audit():
    out = ROOT / "mix"
    meta = json.loads((out / "meta.json").read_text())
    parent = json.loads((OLD / "meta.json").read_text())
    tok = KeithTokenizer.load(OLD / "tokenizer.json")
    if dataset_id(out, meta) != meta["dataset_id"] or meta["validation"] != parent["validation"]:
        raise ValueError("invalid mixture")
    if fingerprint(out / "val.bin") != fingerprint(OLD / "val.bin"):
        raise ValueError("validation changed")
    with (out / "train.bin").open("rb") as new, (OLD / "train.bin").open("rb") as old:
        while part := old.read(2**20):
            if new.read(len(part)) != part:
                raise ValueError("training prefix changed")
    streams = {
        k: np.memmap(out / f"{k}.bin", mode="r", dtype=np.uint16) for k in ("train", "general")
    }
    starts = Counter(train=parent["n_train_tokens"])
    sizes = Counter()
    samples = defaultdict(dict)
    ids = set()
    hashes = set()
    with (out / "documents.jsonl").open() as f:
        for r in map(json.loads, f):
            k = r["split"]
            if r["start"] != starts[k] or r["id"] in ids or r["sha256"] in hashes:
                raise ValueError("duplicate or invalid document offsets")
            ids.add(r["id"])
            hashes.add(r["sha256"])
            starts[k] += r["length"]
            sizes[r["system"] + "/" + k] += r["length"]
            if streams[k][r["start"]] != tok.bos_id or streams[k][starts[k] - 1] != tok.eos_id:
                raise ValueError("truncated record")
            samples[r["shard"]].setdefault(k, r)
    if any(len(streams[k]) != starts[k] for k in streams):
        raise ValueError("missing token spans")
    for shard, items in samples.items():
        for row in pq.ParquetFile(ROOT / "sources" / shard).iter_batches(batch_size=64):
            for raw in row.to_pylist():
                for k, r in list(items.items()):
                    if r["id"].split("/")[1] != raw["id"].split("-")[0]:
                        continue
                    parsed = clean(raw, r["system"])
                    if not parsed:
                        continue
                    key, text = parsed
                    if key != r["id"] or hashlib.sha256(text.encode()).hexdigest() != r["sha256"]:
                        continue
                    ids_expected = (
                        tok.control_prefix("generic", "setting") + tok.encode(text) + [tok.eos_id]
                    )
                    if streams[k][r["start"] : r["start"] + r["length"]].tolist() != ids_expected:
                        raise ValueError("token reconstruction failure")
                    del items[k]
            if not items:
                break
        if items:
            raise ValueError("cannot locate original")
    print(len(ids), sizes, meta["dataset_id"])


if __name__ == "__main__":
    audit()
