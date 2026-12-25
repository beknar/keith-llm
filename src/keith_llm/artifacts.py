"""Identity checks for token bins, model checkpoints and tokenizer files."""

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

from keith_llm.tokenizer.wrapper import KeithTokenizer

logger = logging.getLogger(__name__)


def fingerprint(path, algorithm="sha256"):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def dataset_id(directory, meta):
    """Validate the actual files, including legacy bins without a recorded hash."""
    if meta["dtype"] != "uint16" or not 0 < meta["vocab_size"] < 65536:
        raise ValueError("invalid bin dtype or vocab_size")
    digest = hashlib.sha256()
    if "split_provenance" in meta:
        if fingerprint(Path(directory) / "tokenizer.json", "sha1") != meta["tokenizer_sha1"]:
            raise ValueError("staged tokenizer fingerprint mismatch")
        digest.update(fingerprint(Path(directory) / "splits.json").encode())
        digest.update(json.dumps(meta.get("validation", []), sort_keys=True).encode())
    for split in ("train", "val", "test"):
        if split == "test" and "n_test_tokens" not in meta:
            continue
        path = Path(directory) / f"{split}.bin"
        count = meta[f"n_{split}_tokens"]
        if path.stat().st_size != count * 2:
            raise ValueError(f"{path}: token count mismatch")
        digest.update(f"{split}:{count}:".encode())
        with path.open("rb") as stream:
            while block := stream.read(2**20):
                if np.frombuffer(block, dtype=np.uint16).max() >= meta["vocab_size"]:
                    raise ValueError(f"{path}: token outside usable vocabulary")
                digest.update(block)
    return digest.hexdigest()


def bin_identity(directory, model_cfg, train_cfg):
    meta = json.loads((Path(directory) / "meta.json").read_text())
    if meta["vocab_size"] > model_cfg.vocab_size:
        raise ValueError("bin vocab exceeds model vocab")
    for split in ("train", "val") if train_cfg.eval_interval else ("train",):
        if meta[f"n_{split}_tokens"] <= model_cfg.max_seq_len:
            raise ValueError(
                f"{split} needs at least {model_cfg.max_seq_len + 1} tokens. "
                "Add data, shorten max_seq_len or disable validation with eval_interval=0."
            )
    actual = dataset_id(directory, meta)
    if meta.get("dataset_id", actual) != actual:
        raise ValueError("dataset fingerprint mismatch")
    return dict(
        tokenizer_sha1=meta["tokenizer_sha1"],
        vocab_size=meta["vocab_size"],
        dataset_id=actual,
        verified=bool(meta["tokenizer_sha1"]),
    )


def compare_identity(saved, current):
    for key in ("tokenizer_sha1", "vocab_size", "dataset_id", "sft_id"):
        if saved.get(key) is not None and key in current and saved[key] != current[key]:
            raise ValueError(f"{key} mismatch")


def legacy_export(ckpt, tokenizer_path):
    """An archived export can rule out a BPE, but cannot certify training history."""
    if ckpt.get("artifacts"):
        return None
    weight = ckpt.get("model_state", {}).get("tok_emb.weight")
    if weight is None:
        return None
    registry = json.loads(Path(__file__).with_name("legacy_exports.json").read_text())
    key = hashlib.sha256(weight.detach().float().cpu().contiguous().numpy()).hexdigest()
    record = registry.get(key)
    if not record:
        return None
    if not tokenizer_path:
        raise ValueError("supply --tokenizer to check the archived GGUF vocabulary")
    from keith_llm.export.gguf_export import _load_vocab

    tokens, _, merges = _load_vocab(tokenizer_path)
    digest = hashlib.sha256(json.dumps([tokens, merges]).encode()).hexdigest()
    if digest != record["bpe_sha256"]:
        raise ValueError(f"tokenizer mismatch with archived {record['export']}")
    return record["export"]


def checkpoint_identity(ckpt, current, allow_unverified, tokenizer_path=None):
    if ckpt.get("format_version", 0) not in (0, 1):
        raise ValueError("unsupported checkpoint format")
    archived = legacy_export(ckpt, tokenizer_path)
    saved = ckpt.get("artifacts") or {}
    if archived:
        saved = {"archived_export": archived}
    if not ckpt.get("artifacts") and ckpt.get("tokenizer_sha1"):
        saved.update(tokenizer_sha1=ckpt["tokenizer_sha1"], verified=True)
    compare_identity(saved, current)
    verified = bool(saved.get("verified") and saved.get("tokenizer_sha1"))
    for key in ("dataset_id", "sft_id"):
        if key in current and not saved.get(key):
            verified = False
    if not verified:
        if not allow_unverified:
            raise ValueError(
                "unverified artifact provenance. Use --allow-unverified only after review"
            )
        logger.warning("Using unverified checkpoint provenance by explicit override")
    return {**saved, **current, "verified": verified}


def checked_tokenizer(ckpt, path, allow_unverified):
    tok = KeithTokenizer.load(path)
    if tok.vocab_size > ckpt["model_cfg"]["vocab_size"]:
        raise ValueError("tokenizer vocab exceeds model vocab")
    current = dict(tokenizer_sha1=fingerprint(path, "sha1"), vocab_size=tok.vocab_size)
    return tok, checkpoint_identity(ckpt, current, allow_unverified, path)
