#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=checkpoints/correction3
out=$d/matched
data=data/correction3/matched
tok=data/fresh/tokens/tokenizer.json
test ! -e "$out"
sha256sum -c <<HASHES
239438a5702543e15533b36972d38250ac01f8689e5f32db3263b72fd799945a  $d/evidence/best.pt
41201518a3b0ee2ce7865838ad03fff1668521e98815e887a92973765aa76e88  $data/train.jsonl
e740c08f547b8f1354993a4c489bc9d485ea392abac37df91830c66b7e7fcea5  $data/dev.jsonl
HASHES
.venv/bin/keith-llm sft --base "$d/evidence/best.pt" --tokenizer "$tok" \
    --data "$data/train.jsonl" --validation "$data/dev.jsonl" --device cuda \
    --epochs 1 --batch-size 4 --lr 5e-6 --out-dir "$out" --checkpoint-interval 640 \
    --eval-interval 160 --patience 4
ckpt=$out/best.pt
.venv/bin/python scripts/correction3/paired.py --matched
.venv/bin/python scripts/correction3/ranking.py "$out"
.venv/bin/python scripts/correction3/score_reviewed.py --ckpt "$ckpt" --out "$out/reviewed-v2.json"
.venv/bin/keith-llm evaluate --data-dir "$HOME/keith-correction3/mix" \
    --tokenizer "$tok" --ckpt "$ckpt" --device cuda --out "$out/evaluation.json"
.venv/bin/python scripts/correction3/score_evidence.py --ckpt "$ckpt" --out "$out/evidence.json"
.venv/bin/python -m keith_llm.sft.compare --ckpt "$ckpt" \
    --questions data/fresh/instructions/balanced-v3/benchmark.jsonl --out "$out/benchmark" --settings greedy sample nucleus penalty
.venv/bin/python -m keith_llm.sft.compare --ckpt "$ckpt" \
    --questions data/fresh/instructions/transfer-v1.jsonl --out "$out/transfer" --settings greedy
