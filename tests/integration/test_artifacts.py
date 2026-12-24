import json
from dataclasses import replace

import gguf
import pytest
import torch

from keith_llm import cli
from keith_llm.artifacts import checked_tokenizer, fingerprint
from keith_llm.config import ModelConfig, TrainConfig
from keith_llm.export.gguf_export import export_gguf
from keith_llm.generate import generate
from keith_llm.sft.trainer import SFTTrainer
from keith_llm.train.checkpoint import load_checkpoint
from keith_llm.train.loop import Trainer


@pytest.fixture
def base(tiny_bins, tmp_path):
    directory, meta = tiny_bins
    cfg = ModelConfig(
        vocab_size=meta["vocab_size"] + 8,
        d_model=32,
        n_layers=1,
        n_heads=2,
        ffn_hidden=64,
        max_seq_len=128,
    )
    train = TrainConfig(data_dir=str(directory), out_dir=str(tmp_path), max_steps=2, warmup_steps=1)
    trainer = Trainer(cfg, train, device="cpu")
    trainer._checkpoint(0)
    trainer.logger.close()
    return cfg, train, tmp_path / "latest.pt"


def test_padded_roundtrip(base, tiny_tokenizer_path, tmp_path, monkeypatch):
    cfg, train, path = base
    trainer = Trainer(cfg, train, device="cpu", resume=path, tokenizer_path=tiny_tokenizer_path)
    trainer.train()
    data = tmp_path / "sft.jsonl"
    data.write_text(json.dumps({"instruction": "Hello", "response": "Hi"}))
    sft = SFTTrainer(path, data, tiny_tokenizer_path, tmp_path / "sft", epochs=1, device="cpu")
    sft.train()
    saved = sft.out_dir / "latest.pt"
    identity = load_checkpoint(saved)["artifacts"]
    assert identity["verified"] and identity["sft_id"] == fingerprint(data)
    assert identity["dataset_id"] == trainer.artifacts["dataset_id"]
    args = [
        "--ckpt",
        str(saved),
        "--tokenizer",
        str(tiny_tokenizer_path),
        "--device",
        "cpu",
        "--max-new-tokens",
        "2",
    ]
    assert cli.main(["generate", *args]) == 0
    assert cli.main(["chat", *args, "--message", "Hi"]) == 0
    reader = gguf.GGUFReader(export_gguf(saved, tiny_tokenizer_path, tmp_path / "test.gguf"))
    types = reader.get_field("tokenizer.ggml.token_type").contents()
    assert list(types[-8:]) == [int(gguf.TokenType.UNUSED)] * 8

    def padded(*args, **kwargs):
        logits = torch.zeros(1, 1, cfg.vocab_size)
        logits[..., -1] = 100
        return logits, None

    monkeypatch.setattr(sft.model, "forward", padded)
    assert generate(sft.model, [1], 1, temperature=0, vocab_size=identity["vocab_size"]) == [1, 0]


def test_mismatch_and_override(base, tiny_tokenizer_path, tmp_path, caplog):
    cfg, train, path = base
    with pytest.raises(ValueError, match="n_heads"):
        Trainer(replace(cfg, n_heads=4), train, "cpu", resume=path, allow_unverified=True)
    raw = json.loads(tiny_tokenizer_path.read_text())
    vocab = raw["model"]["vocab"]
    a, b = list(vocab)[:2]
    vocab[a], vocab[b] = vocab[b], vocab[a]
    swapped = tmp_path / "swapped.json"
    swapped.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="tokenizer_sha1"):
        export_gguf(path, swapped, tmp_path / "bad.gguf", allow_unverified=True)
    legacy = load_checkpoint(path)
    del legacy["artifacts"], legacy["format_version"]
    torch.save(legacy, path)
    with pytest.raises(ValueError, match="unverified"):
        Trainer(cfg, train, "cpu", resume=path)
    resumed = Trainer(cfg, train, "cpu", resume=path, allow_unverified=True)
    resumed.train()
    assert "explicit override" in caplog.text
    assert not load_checkpoint(path)["artifacts"]["verified"]
    with pytest.raises(ValueError, match="unverified"):
        checked_tokenizer(load_checkpoint(path), tiny_tokenizer_path, False)


def test_best_survives_restart(base, monkeypatch):
    cfg, train, path = base
    train.eval_interval = 1
    trainer = Trainer(cfg, train, "cpu")
    monkeypatch.setattr(trainer, "evaluate", lambda: 1.0)

    def stop(step, filename="latest.pt"):
        Trainer._checkpoint(trainer, step, filename)
        if filename == "best.pt":
            return
        raise InterruptedError

    monkeypatch.setattr(trainer, "_checkpoint", stop)
    with pytest.raises(InterruptedError):
        trainer.train()
    trainer.logger.close()
    best = path.with_name("best.pt")
    before = best.read_bytes()
    resumed = Trainer(cfg, train, "cpu", resume=path)
    monkeypatch.setattr(resumed, "evaluate", lambda: 2.0)
    resumed.train()
    assert best.read_bytes() == before
    assert load_checkpoint(path)["progress"] == {"best_loss": 1.0, "best_step": 1}


def test_sft_mid_epoch(base, tmp_path, tiny_tokenizer_path, monkeypatch):
    _, _, path = base
    data = tmp_path / "sft.jsonl"
    data.write_text(
        "".join(
            json.dumps({"instruction": f"Question {i}", "response": f"Answer {i}"}) + "\n"
            for i in range(7)
        )
    )

    def make(folder, resume=False, batch=3):
        return SFTTrainer(
            folder / "latest.pt" if resume else path,
            data,
            tiny_tokenizer_path,
            folder,
            epochs=2,
            batch_size=batch,
            device="cpu",
            dtype="float32",
            resume=resume,
            checkpoint_interval=1,
        )

    def record(trainer, log):
        trainer.model.register_forward_pre_hook(lambda m, args: log.append(args[0].tolist()))

    full = make(tmp_path / "full")
    expected = []
    record(full, expected)
    full.train()
    folder = tmp_path / "split"
    split = make(folder)
    actual = []
    record(split, actual)

    def stop():
        SFTTrainer._checkpoint(split)
        if split.step == 2:
            raise InterruptedError

    monkeypatch.setattr(split, "_checkpoint", stop)
    with pytest.raises(InterruptedError):
        split.train()
    split.logger.close()
    with pytest.raises(ValueError, match="batch_size"):
        make(folder, True, 2)
    resumed = make(folder, True)
    record(resumed, actual)
    resumed.train()
    assert expected == actual and len(actual[2]) == 1
    torch.testing.assert_close(full.model.state_dict(), resumed.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(
        full.optimizer.state_dict(), resumed.optimizer.state_dict(), rtol=0, atol=0
    )
    data.write_text(data.read_text() + "\n")
    with pytest.raises(ValueError, match="dataset"):
        make(folder, True)


def test_fresh_schedule_and_grouped_evaluation(base, tiny_tokenizer_path, tmp_path):
    from keith_llm.evaluation import CASES, grouped_loss, score

    cfg, train, path = base
    new = replace(train, out_dir=str(tmp_path / "fresh"), max_steps=3)
    trainer = Trainer(cfg, new, "cpu", init_from=path, tokenizer_path=tiny_tokenizer_path)
    assert trainer.step == 0 and not trainer.optimizer.state
    trainer.logger.close()
    one = grouped_loss(trainer.model, trainer.data_dir, trainer.validation_docs)
    assert trainer.model.training
    assert grouped_loss(trainer.model, trainer.data_dir, trainer.validation_docs) == one
    assert one["loss"] == pytest.approx(
        sum(row["tokens"] * row["loss"] for row in one["groups"]) / one["tokens"]
    )
    cases = {c[0]: c for c in CASES}
    assert score(cases["weapons"], "A dagger and a sling.")
    assert not score(cases["weapons"], "Armor Class 12")
    assert not score(cases["actions"], "Dash and Hide. AC 12.")
    assert not score(cases["overlap"], cases["overlap"][1])


def test_archived_export_rejects_known_mismatch(base, tiny_tokenizer_path, monkeypatch):
    import hashlib
    from pathlib import Path

    from keith_llm.export.gguf_export import _load_vocab

    _, _, path = base
    legacy = load_checkpoint(path)
    del legacy["artifacts"], legacy["format_version"]
    embedding = legacy["model_state"]["tok_emb.weight"].numpy()
    tokens, _, merges = _load_vocab(tiny_tokenizer_path)
    record = {
        "export": "fixture.gguf",
        "bpe_sha256": hashlib.sha256(json.dumps([tokens, merges]).encode()).hexdigest(),
    }
    registry = {hashlib.sha256(embedding).hexdigest(): record}
    original = Path.read_text

    def read(self, *args, **kwargs):
        if self.name == "legacy_exports.json":
            return json.dumps(registry)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read)
    _, identity = checked_tokenizer(legacy, tiny_tokenizer_path, True)
    assert identity["archived_export"] == "fixture.gguf" and not identity["verified"]
    record["bpe_sha256"] = "wrong"
    with pytest.raises(ValueError, match="fixture.gguf"):
        checked_tokenizer(legacy, tiny_tokenizer_path, True)


def test_sft_validation(base, tmp_path, tiny_tokenizer_path, monkeypatch):
    _, _, path = base
    data = tmp_path / "train.jsonl"
    dev = tmp_path / "dev.jsonl"
    data.write_text('{"instruction":"a","response":"b"}\n' * 7)
    dev.write_text('{"instruction":"d","response":"e"}\n')

    def make(resume=False):
        return SFTTrainer(
            tmp_path / "latest.pt" if resume else path,
            data,
            tiny_tokenizer_path,
            tmp_path,
            epochs=1,
            batch_size=1,
            device="cpu",
            validation_jsonl=dev,
            eval_interval=2,
            patience=2,
            resume=resume,
        )

    trainer = make()
    assert trainer.validation_loss() > 0 and trainer.model.training
    losses = iter([2.0, 3.0, 4.0])
    monkeypatch.setattr(trainer, "validation_loss", lambda: next(losses))
    trainer.train()
    assert load_checkpoint(tmp_path / "best.pt")["step"] == 2
    assert load_checkpoint(tmp_path / "latest.pt")["step"] == 6
    with pytest.raises(ValueError, match="already stopped"):
        make(True)
    dev.write_text('{"instruction":"f","response":"e"}\n')
    with pytest.raises(ValueError, match="validation policy"):
        make(True)
