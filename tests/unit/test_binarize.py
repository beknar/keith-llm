import json

import numpy as np
import pytest

from keith_llm.data.binarize import binarize
from keith_llm.tokenizer.wrapper import KeithTokenizer


@pytest.fixture(scope="module")
def bins(tiny_corpus, tiny_tokenizer_path, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("tokens")
    meta = binarize(tiny_corpus, tiny_tokenizer_path, out_dir, val_mod=5)
    return out_dir, meta


def test_meta_fields(bins, tiny_tokenizer_path):
    out_dir, meta = bins
    assert meta["dtype"] == "uint16"
    assert meta["vocab_size"] == KeithTokenizer.load(tiny_tokenizer_path).vocab_size
    assert meta["n_train_tokens"] > 0
    assert meta["n_val_tokens"] > 0
    assert meta["n_documents"] == 36
    assert len(meta["tokenizer_sha1"]) == 40
    assert json.loads((out_dir / "meta.json").read_text()) == meta


def test_bin_sizes_match_meta(bins):
    out_dir, meta = bins
    train = np.fromfile(out_dir / "train.bin", dtype=np.uint16)
    val = np.fromfile(out_dir / "val.bin", dtype=np.uint16)
    assert len(train) == meta["n_train_tokens"]
    assert len(val) == meta["n_val_tokens"]
    assert train.max() < meta["vocab_size"]


def test_first_document_structure(bins, tiny_corpus, tiny_tokenizer_path):
    out_dir, _ = bins
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    records = [json.loads(line) for line in open(tiny_corpus)]
    stream = np.fromfile(out_dir / "train.bin", dtype=np.uint16)

    # First train-split document starts at offset 0 with its control prefix.
    splits = json.loads((out_dir / "splits.json").read_text())["splits"]
    first_train = next(r for r in records if splits[r["id"]] == "train")
    prefix = tok.control_prefix(first_train["system"], first_train["doc_type"])
    assert list(stream[:3]) == prefix
    doc_len = len(prefix) + len(tok.encode(first_train["text"])) + 1
    assert stream[doc_len - 1] == tok.eos_id
    decoded = tok.decode(stream[:doc_len].tolist())
    assert decoded == first_train["text"]


def test_val_promotion_when_nothing_hashes_to_val(tiny_corpus, tiny_tokenizer_path, tmp_path):
    records = [json.loads(line) for line in open(tiny_corpus)][:2]
    # Pick val_mod so neither doc hashes into val naturally.
    val_mod = 7919
    while any(int(r["id"][:8], 16) % val_mod == 0 for r in records):
        val_mod += 1
    corpus = tmp_path / "two.jsonl"
    corpus.write_text("".join(json.dumps(r) + "\n" for r in records))
    from keith_llm.tokenizer.train import train_bpe

    path = tmp_path / "two.json"
    train_bpe(corpus, path, 512, val_mod=val_mod)
    meta = binarize(corpus, path, tmp_path / "bins", val_mod=val_mod)
    assert meta["n_val_documents"] == 1
    assert meta["n_val_tokens"] > 0
    # The smaller document is the one promoted.
    assert meta["n_val_tokens"] <= meta["n_train_tokens"]


def test_empty_corpus_rejected(tiny_tokenizer_path, tmp_path):
    corpus = tmp_path / "empty.jsonl"
    corpus.write_text("")
    with pytest.raises(ValueError, match="empty"):
        binarize(corpus, tiny_tokenizer_path, tmp_path / "bins")


def test_binarize_deterministic(tiny_corpus, tiny_tokenizer_path, tmp_path):
    m1 = binarize(tiny_corpus, tiny_tokenizer_path, tmp_path / "a", val_mod=5)
    m2 = binarize(tiny_corpus, tiny_tokenizer_path, tmp_path / "b", val_mod=5)
    assert m1 == m2
    assert (tmp_path / "a" / "train.bin").read_bytes() == (
        tmp_path / "b" / "train.bin"
    ).read_bytes()


def test_atomic_switch(tmp_path, tiny_corpus, tiny_tokenizer_path, monkeypatch):
    from keith_llm.data import binarize as module

    dest = tmp_path / "active"
    binarize(tiny_corpus, tiny_tokenizer_path, dest)
    original = dest.resolve()

    def fail(*args):
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(module.os, "replace", fail)
        with pytest.raises(OSError, match="interrupted"):
            binarize(tiny_corpus, tiny_tokenizer_path, dest)
    assert dest.resolve() == original
    binarize(tiny_corpus, tiny_tokenizer_path, dest)
    assert dest.resolve() != original
    assert (dest / "train.bin").read_bytes() == (original / "train.bin").read_bytes()


def test_grouped_splits_and_heldout_bpe(tmp_path, tiny_corpus):
    from keith_llm.data.splits import assign
    from keith_llm.tokenizer.train import train_bpe

    corpus = tmp_path / "docs.jsonl"
    records = list(map(json.loads, tiny_corpus.read_text().splitlines()))
    records[0]["source"] = "Bestiary 1st Edition.pdf"
    records[1]["source"] = "Bestiary 2nd Edition.txt"
    records[2]["text"] = records[0]["text"]

    def write(rows):
        corpus.write_text("".join(json.dumps(r) + "\n" for r in rows))

    write(records)
    plan = assign(corpus, 4, 4)
    assert len({plan["groups"][r["id"]] for r in records[:3]}) == 1
    write(reversed(records))
    assert assign(corpus, 4, 4) == plan
    with pytest.raises(ValueError, match="modulus"):
        assign(corpus, 1)
    write(records)
    train_bpe(corpus, tmp_path / "a.json", 512, 4, 4)
    for rec in records:
        if plan["splits"][rec["id"]] != "train":
            rec["text"] += " secret held-out phrase" * 200
    write(records)
    assert assign(corpus, 4, 4) == plan
    train_bpe(corpus, tmp_path / "b.json", 512, 4, 4)
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


def test_short_splits_before_model(tmp_path, tiny_bins, monkeypatch):
    from keith_llm.config import ModelConfig, TrainConfig
    from keith_llm.train.loop import Trainer

    directory, meta = tiny_bins
    (tmp_path / "train.bin").write_bytes((directory / "train.bin").read_bytes())
    (tmp_path / "val.bin").write_bytes(bytes(8))
    small = dict(meta, n_val_tokens=4)
    small.pop("dataset_id")
    small.pop("n_test_tokens")
    small.pop("split_provenance")
    (tmp_path / "meta.json").write_text(json.dumps(small))
    cfg = TrainConfig(data_dir=str(tmp_path), out_dir=str(tmp_path))
    with pytest.raises(ValueError, match="val needs"):
        Trainer(ModelConfig(), cfg, "cpu")
    cfg.eval_interval = 0
    trainer = Trainer(ModelConfig(), cfg, "cpu")
    trainer.logger.close()
    small["n_train_tokens"] = 0
    (tmp_path / "meta.json").write_text(json.dumps(small))
    with pytest.raises(ValueError, match="train needs"):
        Trainer(ModelConfig(), cfg, "cpu")


def test_dataset_integrity_and_pinning(tiny_corpus, tiny_tokenizer_path, tmp_path):
    from keith_llm.config import ModelConfig, TrainConfig
    from keith_llm.train.loop import Trainer

    active = tmp_path / "active"
    binarize(tiny_corpus, tiny_tokenizer_path, active)
    cfg = TrainConfig(data_dir=str(active), out_dir=str(tmp_path / "model"))
    trainer = Trainer(ModelConfig(), cfg, "cpu")
    trainer.logger.close()
    binarize(tiny_corpus, tiny_tokenizer_path, active)
    assert trainer.data_dir != active.resolve()
    path = active / "train.bin"
    with path.open("r+b") as stream:
        stream.write(bytes(2))
    with pytest.raises(ValueError, match="dataset fingerprint"):
        Trainer(ModelConfig(), cfg, "cpu")
    with path.open("r+b") as stream:
        stream.write(b"\xff\xff")
    with pytest.raises(ValueError, match="outside usable"):
        Trainer(ModelConfig(), cfg, "cpu")
    path.write_bytes(b"bad")
    with pytest.raises(ValueError, match="token count"):
        Trainer(ModelConfig(), cfg, "cpu")
