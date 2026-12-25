"""Build disjoint SFT source pools from the verified pretraining split."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

from keith_llm.artifacts import checked_tokenizer, dataset_id, fingerprint
from keith_llm.train.checkpoint import load_checkpoint


def assignments(plan, seed):
    """Reserve one tenth of training groups for SFT development, before generation."""
    groups = plan["groups"]
    if groups.keys() != plan["splits"].keys():
        raise ValueError("split manifest document mismatch")
    owners = {}
    for doc, split in plan["splits"].items():
        group = groups[doc]
        if split not in ("train", "val", "test") or owners.setdefault(group, split) != split:
            raise ValueError("invalid or overlapping pretraining split")
    train = [g for g, split in owners.items() if split == "train"]
    if len(train) < 2:
        raise ValueError("need at least two training source groups")
    train.sort(key=lambda g: hashlib.sha256(f"sft-v1:{seed}:{g}".encode()).digest())
    n_dev = max(1, len(train) // 10)
    return {g: "dev" if i < n_dev else "train" for i, g in enumerate(train)}


def partition(corpus, plan, group_split, out, expected_hash):
    """Stream the full corpus once. Only training documents are written."""
    digest = hashlib.sha256()
    seen = set()
    counts = {"train": Counter(), "dev": Counter()}
    with (
        (out / "train.jsonl").open("wb") as train,
        (out / "dev.jsonl").open("wb") as dev,
        corpus.open("rb") as stream,
    ):
        for line in stream:
            digest.update(line)
            rec = json.loads(line)
            doc = rec["id"]
            if doc in seen or doc not in plan["splits"]:
                raise ValueError("unknown or duplicate corpus document")
            seen.add(doc)
            if hashlib.sha1(rec["text"].encode()).hexdigest() != doc:
                raise ValueError("document content mismatch")
            group = plan["groups"][doc]
            if rec["source_group"] != group:
                raise ValueError("incorrect source group")
            if plan["splits"][doc] != "train":
                continue
            split = group_split[group]
            counts[split][rec["system"]] += 1
            (train if split == "train" else dev).write(line.rstrip(b"\r\n") + b"\n")
    if seen != plan["splits"].keys() or digest.hexdigest() != expected_hash:
        raise ValueError("missing documents or corpus fingerprint mismatch")
    return counts


def prepare_sources(root: Path, checkpoint: Path, out: Path, seed=1337):
    bins = (root / "tokens").resolve()
    verified = json.loads((root / "verified.json").read_text())
    meta = json.loads((bins / "meta.json").read_text())
    plan = json.loads((bins / "splits.json").read_text())
    ckpt = load_checkpoint(checkpoint)
    tok, identity = checked_tokenizer(ckpt, bins / "tokenizer.json", False)
    context = ckpt["model_cfg"]["max_seq_len"]
    del ckpt
    for key in ("dataset_id", "tokenizer_sha1", "vocab_size"):
        if identity.get(key) != verified[key] or meta[key] != verified[key]:
            raise ValueError(f"base model and corpus disagree on {key}")
    if (
        meta.get("split_provenance") != "frozen"
        or plan["tokenizer_sha1"] != identity["tokenizer_sha1"]
        or dataset_id(bins, meta) != identity["dataset_id"]
    ):
        raise ValueError("unverified token bins or split manifest")
    split = assignments(plan, seed)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(dir=out.parent))
    try:
        counts = partition(root / "grouped.jsonl", plan, split, stage, verified["corpus_sha256"])
        report = dict(
            seed=seed,
            base_sha256=fingerprint(checkpoint),
            context=context,
            corpus_sha256=verified["corpus_sha256"],
            artifacts=identity,
            groups=split,
            group_counts=Counter(split.values()),
            documents=counts,
            vocab_size=tok.vocab_size,
            files={s: fingerprint(stage / f"{s}.jsonl") for s in counts},
        )
        (stage / "manifest.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage)
        raise
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/fresh"))
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/fresh-125m/best.pt"))
    parser.add_argument("--out", type=Path, default=Path("data/fresh/instructions/sources"))
    parser.add_argument("--seed", type=int, default=1337)
    report = prepare_sources(**vars(parser.parse_args()))
    print(json.dumps({k: v for k, v in report.items() if k != "groups"}, indent=2))
