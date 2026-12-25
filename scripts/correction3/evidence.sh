#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=checkpoints/correction3
out=$d/evidence
data=data/correction3/evidence
tok=data/fresh/tokens/tokenizer.json
test ! -e "$out"
sha256sum -c <<HASHES
3db5fd684969db8a475ebe46f67e6f8eda529f665856237057f636ed72c9a452  $d/authored/best.pt
bf265a1eaa678dd0b1f48aa94400059f1680d9ff44486935b7e03d15190e5525  $data/challenge.jsonl
e740c08f547b8f1354993a4c489bc9d485ea392abac37df91830c66b7e7fcea5  $data/dev.jsonl
e8b7d830023b58dcca045d30649020f3d7f2d9e058f7bf4e94220f854663a0dc  $data/train.jsonl
HASHES
.venv/bin/keith-llm sft --base "$d/authored/best.pt" --tokenizer "$tok" \
    --data "$data/train.jsonl" --validation "$data/dev.jsonl" --device cuda \
    --epochs 1 --batch-size 4 --lr 1e-5 --out-dir "$out" --checkpoint-interval 1000 \
    --eval-interval 250 --patience 4
ckpt=$out/best.pt
.venv/bin/keith-llm evaluate --data-dir "$HOME/keith-correction3/mix" \
    --tokenizer "$tok" --ckpt "$ckpt" --device cuda --out "$out/evaluation.json"
.venv/bin/python scripts/correction3/retrieve.py --ckpt "$ckpt" --out "$out/lookup.json"
for arm in authored evidence; do
    .venv/bin/python scripts/correction3/score_evidence.py --ckpt "$d/$arm/best.pt" --out "$out/$arm.json"
done
.venv/bin/python -m keith_llm.sft.compare --ckpt "$ckpt" \
    --questions data/fresh/instructions/balanced-v3/benchmark.jsonl --out "$out/benchmark" --settings greedy sample nucleus penalty
.venv/bin/python -m keith_llm.sft.compare --ckpt "$ckpt" \
    --questions data/fresh/instructions/transfer-v1.jsonl --out "$out/transfer" --settings greedy
