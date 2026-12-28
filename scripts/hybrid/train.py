"""Small response-only QLoRA pilot on protected training rows."""

import json
import random
from pathlib import Path

import torch
from fetch import REV, ROOT
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from keith_llm.artifacts import fingerprint
from keith_llm.hybrid import PREFIX
from keith_llm.sft.balanced import read
from keith_llm.sft.loader import _record_to_turns

OUT = ROOT.parent / "adapter-v1"


def load():
    tok = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    quant = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        ROOT,
        device_map={"": 0},
        torch_dtype=torch.bfloat16,
        quantization_config=quant,
        local_files_only=True,
    )
    return model, tok


def messages(q, history, creative=False):
    chat = []
    for u, a in history:
        chat.extend([dict(role="user", content=u), dict(role="assistant", content=a)])
    return chat + [dict(role="user", content=q if creative else PREFIX + q)]


def examples(tok):
    src = Path("data/correction3/authored/train.jsonl")
    if fingerprint(src) != "e6e13e6bed0f34e13f9b7efb0e0aad3b9d4b6cfe898f617d9ae08f5553720de7":
        raise ValueError("unexpected training data")
    rng = random.Random(3201)
    rows = list(enumerate(read(src)))
    rng.shuffle(rows)
    training = []
    for cat, count in dict(
        dice=96, rules=96, conversation=80, equipment=80, general=96, comprehension=64
    ).items():
        kept = 0
        for i, r in rows:
            if r["category"] != cat or r["generator"] not in (
                "contrast-v3",
                "exercise-v1",
                "reason-v2",
                "correction3-pilot-teacher",
            ):
                continue
            turns = _record_to_turns(r)
            q, a = turns[-1]
            chat = messages(q, turns[:-1])
            prefix = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=True)
            full = tok.apply_chat_template(
                chat + [dict(role="assistant", content=a)], tokenize=True
            )
            if len(full) > 192 or full[: len(prefix)] != prefix or full[-1] != tok.eos_token_id:
                continue
            training.append((i, full, [-100] * len(prefix) + full[len(prefix) :]))
            kept += 1
            if kept == count:
                break
        if kept != count:
            raise ValueError((cat, kept, count))
    rng.shuffle(training)
    return training


def main():
    torch.manual_seed(3201)
    tok = AutoTokenizer.from_pretrained(ROOT, local_files_only=True)
    data = examples(tok)
    fit(data, OUT)


def fit(data, dest, lr=5e-5, micro=4):
    torch.manual_seed(3201)
    print("rows", len(data), flush=True)
    if dest.exists():
        raise FileExistsError(dest)
    model, tok = load()
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=["q_proj", "v_proj"],
            task_type="CAUSAL_LM",
            lora_dropout=0.05,
        ),
    )
    model.train()
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr)
    losses = []
    for i in range(0, len(data), micro):
        rows = data[i : i + micro]
        width = max(len(x) for _, x, _ in rows)

        def pad(k, value, rows=rows, width=width):
            return torch.tensor([r[k] + [value] * (width - len(r[k])) for r in rows], device="cuda")

        ids = pad(1, tok.pad_token_id)
        mask = torch.tensor(
            [[1] * len(x) + [0] * (width - len(x)) for _, x, _ in rows], device="cuda"
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(input_ids=ids, attention_mask=mask, labels=pad(2, -100)).loss
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        losses.append(loss.item())
        (loss * micro / 8).backward()
        if (i + micro) % 8 == 0:
            torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if (i + micro) % 64 == 0:
            print(i + micro, sum(losses[-16:]) / 16, torch.cuda.max_memory_reserved(), flush=True)
    model.save_pretrained(dest, save_embedding_layers=False)
    (dest / "run.json").write_text(
        json.dumps(
            dict(
                revision=REV,
                indices=[r[0] for r in data],
                losses=losses,
                peak=torch.cuda.max_memory_reserved(),
                adapter=fingerprint(dest / "adapter_model.safetensors"),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
