#!/usr/bin/env bash
set -euo pipefail
umask 077
out=checkpoints/correction3
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if (( $# == 0 )); then set -- direct teacher; fi
for label in "$@"; do
    case "$label" in direct|teacher|authored|curriculum) ;; *) exit 2 ;; esac
    data=data/correction3/$label
    target=$out/$label
    test ! -e "$target"
    .venv/bin/keith-llm sft --base "$out/base/best.pt" --tokenizer data/fresh/tokens/tokenizer.json \
        --data "$data/train.jsonl" --validation "$data/dev.jsonl" --device cuda \
        --epochs 1 --batch-size 8 --lr 1e-5 --out-dir "$target" --checkpoint-interval 500
    for set in benchmark transfer; do
        questions=data/fresh/instructions/balanced-v3/benchmark.jsonl
        if [[ "$set" == transfer ]]; then questions=data/fresh/instructions/transfer-v1.jsonl; fi
        .venv/bin/python -m keith_llm.sft.compare --ckpt "$target/best.pt" \
            --questions "$questions" --out "$target/$set" --settings greedy
    done
done
