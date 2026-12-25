#!/usr/bin/env bash
set -euo pipefail
umask 077
d="$HOME/keith-correction3"
python=.venv/bin/python
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$python" scripts/correction3/audit.py
"$python" -u scripts/correction3/pretrain.py "$@"
.venv/bin/keith-llm evaluate --data-dir "$d/mix" --tokenizer "$d/mix/tokenizer.json" \
    --ckpt "checkpoints/correction3/base/best.pt" --device cuda --out "checkpoints/correction3/base/evaluation.json"
