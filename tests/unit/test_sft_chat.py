import builtins

import torch

from keith_llm.config import ModelConfig
from keith_llm.export.ollama import write_modelfile
from keith_llm.model import Transformer
from keith_llm.sft.chat import chat_once, chat_repl
from keith_llm.sft.format import INSTRUCTION_HEADER, RESPONSE_HEADER
from keith_llm.tokenizer.wrapper import KeithTokenizer

# --- chat Modelfile ---


def _gguf(tmp_path):
    g = tmp_path / "m.gguf"
    g.write_bytes(b"GGUF")
    return g


def test_chat_modelfile_renders_multi_turn_layout(tmp_path):
    mf = write_modelfile(_gguf(tmp_path), tmp_path / "Modelfile", chat=True)
    text = mf.read_text()
    # the template ranges over the whole conversation, not just the last prompt
    assert "range .Messages" in text
    # user turns render the SFT prompt layout (build_prompt), byte-matching training
    assert f"{INSTRUCTION_HEADER}{{{{ .Content }}}}{RESPONSE_HEADER}" in text
    # assistant turns render content + <|eos|> so served history matches training
    assert "{{ .Content }}<|eos|>" in text
    assert 'PARAMETER stop "<|eos|>"' in text
    assert 'PARAMETER stop "### Instruction:"' in text
    assert "PARAMETER num_predict" in text


def test_completion_modelfile_still_raw(tmp_path):
    text = write_modelfile(_gguf(tmp_path), tmp_path / "Modelfile", chat=False).read_text()
    assert 'TEMPLATE "{{ .Prompt }}"' in text
    assert "### Instruction:" not in text


# --- chat_once ---


def _tiny_model(tok):
    cfg = ModelConfig(
        vocab_size=tok.vocab_size, d_model=32, n_layers=2, n_heads=2, ffn_hidden=64, max_seq_len=128
    )
    torch.manual_seed(0)
    return Transformer(cfg).eval()


def test_chat_once_returns_response_only(tiny_tokenizer_path):
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    model = _tiny_model(tok)
    g = torch.Generator().manual_seed(0)
    reply = chat_once(model, tok, "What is a goblin?", max_new_tokens=16, generator=g)
    assert isinstance(reply, str)
    # response is decoded generation only — it must not echo the instruction prompt
    assert "### Instruction:" not in reply
    assert "### Response:" not in reply


def test_chat_once_deterministic(tiny_tokenizer_path):
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    model = _tiny_model(tok)
    a = chat_once(model, tok, "hi", max_new_tokens=12, generator=torch.Generator().manual_seed(1))
    b = chat_once(model, tok, "hi", max_new_tokens=12, generator=torch.Generator().manual_seed(1))
    assert a == b


def test_chat_repl_exits_and_answers(tiny_tokenizer_path, monkeypatch, capsys):
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    model = _tiny_model(tok)
    replies = iter(["tell me about dragons", "exit"])
    monkeypatch.setattr(builtins, "input", lambda *a: next(replies))
    chat_repl(model, tok, max_new_tokens=8)
    out = capsys.readouterr().out
    assert "bot>" in out  # produced at least one reply before exiting


def test_chat_repl_stops_on_eof(tiny_tokenizer_path, monkeypatch):
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    model = _tiny_model(tok)

    def eof(*a):
        raise EOFError

    monkeypatch.setattr(builtins, "input", eof)
    chat_repl(model, tok)  # must return, not hang or raise


# --- multi-turn history ---


def test_conversation_prompt_ids_renders_history(tiny_tokenizer_path):
    from keith_llm.sft.chat import _conversation_prompt_ids

    tok = KeithTokenizer.load(tiny_tokenizer_path)
    ids = _conversation_prompt_ids(tok, [("prior question", "prior answer")], "new question")
    assert ids[0] == tok.bos_id
    dec = tok.decode(ids)
    assert "prior question" in dec and "prior answer" in dec and "new question" in dec
    # ends ready for the model to generate (prompt for the new turn, no answer yet)
    assert dec.rstrip().endswith("### Response:") or dec.endswith(RESPONSE_HEADER)


def test_chat_once_history_is_optional_and_matches_no_history(tiny_tokenizer_path):
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    model = _tiny_model(tok)
    a = chat_once(model, tok, "hi", max_new_tokens=8, generator=torch.Generator().manual_seed(2))
    b = chat_once(
        model, tok, "hi", history=[], max_new_tokens=8, generator=torch.Generator().manual_seed(2)
    )
    assert a == b  # empty history == no history


def test_chat_repl_reset_clears_history(tiny_tokenizer_path, monkeypatch, capsys):
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    model = _tiny_model(tok)
    replies = iter(["first question", "reset", "exit"])
    monkeypatch.setattr(builtins, "input", lambda *a: next(replies))
    chat_repl(model, tok, max_new_tokens=6)
    out = capsys.readouterr().out
    assert "history cleared" in out


def test_context_budget_and_turn_boundaries(tiny_tokenizer_path):
    import pytest

    from keith_llm.sft.chat import MessageTooLong, _conversation_prompt_ids, budget_prompt

    tok = KeithTokenizer.load(tiny_tokenizer_path)
    history = [("old", "long " * 100), ("new", "answer")]
    last = _conversation_prompt_ids(tok, history[-1:], "hi")
    assert budget_prompt(tok, history, "hi", len(last) + 4, 4) == (last, 4)
    current = _conversation_prompt_ids(tok, [], "hi")
    assert budget_prompt(tok, history, "hi", len(current) + 1, 50) == (current, 1)
    with pytest.raises(MessageTooLong):
        budget_prompt(tok, history, "hi", len(current), 1)


def test_repl_recovers_and_zero_history(tiny_tokenizer_path, monkeypatch, capsys):
    tok = KeithTokenizer.load(tiny_tokenizer_path)
    model = _tiny_model(tok)
    messages = iter(["huge " * 200, "ok", "ok", "reset", "ok", "exit"])
    monkeypatch.setattr(builtins, "input", lambda _: next(messages))
    prompts = []

    def fake(model, ids, **kwargs):
        prompts.append(ids)
        return ids + tok.encode("long " * 80)

    monkeypatch.setattr("keith_llm.sft.chat.generate", fake)
    chat_repl(model, tok, history_turns=0, max_new_tokens=4)
    assert len(prompts) == 3 and prompts[0] == prompts[1] == prompts[2]
    assert "Shorten" in capsys.readouterr().out


def test_spaced_modelfile_paths(tmp_path):
    source = tmp_path / "other folder"
    source.mkdir()
    model = _gguf(source)
    for chat in (True, False):
        text = write_modelfile(model, tmp_path / "serve" / "Modelfile", chat=chat).read_text()
        assert text.splitlines()[0] == 'FROM "../other folder/m.gguf"'
