#!/usr/bin/env bash
set -euo pipefail
umask 077
d=checkpoints/correction3
tok=data/fresh/tokens/tokenizer.json
for arm in authored curriculum; do
    target=$d/$arm
    ckpt=$target/best.pt
    .venv/bin/keith-llm evaluate --data-dir "$HOME/keith-correction3/mix" \
        --tokenizer "$tok" --ckpt "$ckpt" --device cuda --out "$target/evaluation.json"
    .venv/bin/python -m keith_llm.sft.compare --ckpt "$ckpt" \
        --questions data/fresh/instructions/balanced-v3/benchmark.jsonl \
        --out "$target/benchmark" --settings sample nucleus penalty
    .venv/bin/python scripts/correction3/retrieve.py --ckpt "$ckpt" --out "$target/lookup.json"
done
