#!/usr/bin/env bash
# Run once in a new private directory. A completed stage is never overwritten.
set -euo pipefail
umask 077
out=${CAPACITY_OUT:-"$PWD/checkpoints/capacity-350m"}
mkdir -p "$out"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cli=.venv/bin/keith-llm
tok=data/fresh/tokens/tokenizer.json
data=data/fresh/instructions/balanced-v3
evaluate_stage() {
    "$cli" evaluate --ckpt "$1/best.pt" --data-dir data/fresh/tokens \
        --tokenizer "$tok" --device cuda --out "$1/evaluation.json"
}
for stage in fresh continued; do
    target="$out/$stage"
    args=()
    if [[ $stage == continued ]]; then
        args=(--init-from "$out/fresh/best.pt")
    fi
    [[ ! -e $target ]]
    "$cli" train --config "configs/$stage-350m.yaml" --out-dir "$target" \
        --device cuda --tokenizer "$tok" "${args[@]}"
    evaluate_stage "$target"
done
target="$out/sft"
[[ ! -e $target ]]
"$cli" sft --base "$out/continued/best.pt" --data "$data/train.jsonl" \
    --validation "$data/dev.jsonl" --out-dir "$target" --offload-optimizer \
    --epochs 1 --lr 5e-6 --batch-size 8 --checkpoint-interval 500 --tokenizer "$tok" --device cuda
evaluate_stage "$target"
.venv/bin/python -m keith_llm.sft.compare --ckpt "$target/best.pt" \
    --questions "$data/benchmark.jsonl" --out "$target/benchmark"
.venv/bin/python -m keith_llm.sft.compare --ckpt "$target/best.pt" \
    --questions data/fresh/instructions/transfer-v1.jsonl --out "$target/transfer" --settings greedy
.venv/bin/python -m keith_llm.sft.rank_pairs --ckpt "$target/best.pt" --out "$target/transfer/ranking.json"
