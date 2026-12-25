"""Stage checked token streams then atomically publish an immutable directory."""

import json
import os
import shutil
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from keith_llm.artifacts import dataset_id, fingerprint
from keith_llm.data.splits import assign, manifest_path
from keith_llm.tokenizer.wrapper import KeithTokenizer


def binarize(corpus_jsonl, tokenizer_path, out_dir, val_mod=None, test_mod=None):
    out = Path(out_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not out.is_symlink() and any(out.iterdir()):
        raise ValueError("Existing unversioned dataset. Use a fresh --out-dir to preserve it.")
    manifest = manifest_path(tokenizer_path)
    saved = json.loads(manifest.read_text()) if manifest.exists() else {}
    val_mod = saved.get("val_mod", 50) if val_mod is None else val_mod
    test_mod = saved.get("test_mod", 50) if test_mod is None else test_mod
    plan = assign(corpus_jsonl, val_mod, test_mod)
    token_hash = fingerprint(tokenizer_path, "sha1")
    if saved:
        if saved["tokenizer_sha1"] != token_hash:
            raise ValueError("tokenizer fingerprint mismatch with splits")
        if any(saved[key] != value for key, value in plan.items()):
            raise ValueError("corpus or split settings differ from tokenizer assignments")
        plan = saved
    tok = KeithTokenizer.load(tokenizer_path)
    if tok.vocab_size >= 65536:
        raise ValueError("vocab too large for uint16 bins")
    stage = Path(tempfile.mkdtemp(dir=out.parent, prefix=f".{out.name}-"))
    link = stage.with_name(stage.name + ".link")
    try:
        meta = {
            "dtype": "uint16",
            "vocab_size": tok.vocab_size,
            "tokenizer_sha1": token_hash,
            "n_documents": len(plan["splits"]),
            "split_provenance": "frozen" if saved else "legacy",
        }
        with ExitStack() as stack:
            streams = {}
            for split in ("train", "val", "test"):
                streams[split] = stack.enter_context((stage / f"{split}.bin").open("wb"))
                meta[f"n_{split}_tokens"] = meta[f"n_{split}_documents"] = 0
            with open(corpus_jsonl) as stream:
                for line in stream:
                    rec = json.loads(line)
                    split = plan["splits"][rec["id"]]
                    ids = (
                        tok.control_prefix(rec["system"], rec["doc_type"])
                        + tok.encode(rec["text"])
                        + [tok.eos_id]
                    )
                    start = meta[f"n_{split}_tokens"]
                    if split == "val":
                        meta.setdefault("validation", []).append(
                            dict(
                                start=start,
                                length=len(ids),
                                system=rec["system"],
                                doc_type=rec["doc_type"],
                                id=rec["id"],
                            )
                        )
                    streams[split].write(np.asarray(ids, dtype=np.uint16).tobytes())
                    meta[f"n_{split}_tokens"] += len(ids)
                    meta[f"n_{split}_documents"] += 1
        if not meta["n_train_tokens"]:
            raise ValueError("empty training split")
        if sum(meta[f"n_{s}_documents"] for s in streams) != len(plan["splits"]):
            raise ValueError("corpus changed during binarization")
        (stage / "splits.json").write_text(json.dumps(plan, sort_keys=True))
        shutil.copyfile(tokenizer_path, stage / "tokenizer.json")
        if fingerprint(stage / "tokenizer.json", "sha1") != token_hash:
            raise ValueError("staged tokenizer fingerprint mismatch")
        meta["dataset_id"] = dataset_id(stage, meta)
        if fingerprint(tokenizer_path, "sha1") != token_hash:
            raise ValueError("tokenizer changed during binarization")
        (stage / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        link.symlink_to(stage.name, target_is_directory=True)
        if out.is_dir() and not out.is_symlink():
            out.rmdir()
        os.replace(link, out)
    except Exception:
        link.unlink(missing_ok=True)
        shutil.rmtree(stage)
        raise
    return meta
