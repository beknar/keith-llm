# Remediation verification

These measurements cover the working tree based on `1fdd87f` on zulu, 2026-12-23.
The live model files, registered Ollama models and production datasets were left
in place. The [plan](remediation-plan.md) records the PDF and CUDA comparisons.

## Compatibility and recovery

- [Training tests](../tests/unit/test_train.py) cover the CPU and compiled
  bf16 CUDA resume comparison, byte tensor layout and device counts.
- [Artifact tests](../tests/integration/test_artifacts.py) cover padded
  embeddings, swapped token IDs, changed attention heads, persistent legacy
  status, inference, SFT and GGUF. A worse second validation after a restart
  preserved the first best checkpoint byte for byte.
- Seven examples, batches of three and two epochs gave six SFT updates.
  After interruption at update two, the first resumed batch had one example.
  Batch order, final weights and optimizer state matched at zero tolerance.
- [Dataset tests](../tests/unit/test_binarize.py) cover group assignment,
  held-out edits, empty and short splits, failed publication, pinned readers,
  changed token IDs, byte counts and bounds. [Configuration tests](../tests/unit/test_config.py)
  cover invalid dimensions, schedules and disabled options.
- [Chat tests](../tests/unit/test_sft_chat.py) cover eviction, exact limits,
  reset, zero history and both templates with spaces in relative paths.

## Serving and evaluation

A separate loopback Ollama server with temporary storage loaded the tiny
F16 export via a Modelfile in another directory. The native prompt ID lists
matched the returned generation context prefixes for `a goblin rolls 2d6`,
`<|system:dnd5e|><|doc:adventure|>The crypt` and `café — 12!`.
Prompt evaluation counted one extra BOS each time. A user, assistant and
follow-up user message completed with 84 prompt tokens and two newlines as
the answer. This confirms transport and template execution only.

The [saved smoke report](remediation-smoke.json) includes IDs, validation
offsets, counts, answer patterns, actual answers and failures. Two CPU runs
produced identical reports. The tiny-1m architecture used 36 synthetic
documents from [the test fixture](../tests/conftest.py), split moduli of five,
a 512-token BPE budget, four pretraining updates with one warmup step, and one
epoch on a single greeting. The nine probes were separate from those examples.
The model failed all nine. Validation loss was 9.5220 over 1,536 targets.
This is a pipeline baseline. No production quality conclusion follows.

The initial screen requires eight passes including weapons, actions, recall
and overlap. The overlap probe rejects an eight-word copy from its provided
source. Quest scoring checks event order. Neither check replaces a human
review for originality or coherence. The historical kobold question appears
in [future fixes](future-fixes.md). Historical training exposure is unknown.
The held-out test split was excluded from scoring.

## Performance trials

Measurements used an RTX 4090 and PyTorch 2.12.1+cu126 for the GPU trials.
Production models may scale differently.

| Trial | Observed result | Decision |
| --- | --- | --- |
| Tiny SFT checkpoint, 15 greedy tokens | Peak allocated GPU memory fell from 26.56 to 13.03 MiB for generation and from 28.87 to 15.35 MiB for chat. Both outputs matched. | Load on CPU and discard optimizer state for inference. |
| 50 warmed updates after five warmups, four microbatches of 8 × 128, bf16 and fused AdamW | Per-microbatch synchronization took 499, 539 and 475 ms. Detached accumulation took 450, 451 and 461 ms. Final weights and all logged loss values matched. | Accumulate detached losses in double precision and read once per update. |
| MinHash, first 12,000 characters of the first 32 records in corpus.clean.jsonl plus four repeated records | Signature computation used 249 of 274 ms. Batched cold cache took 1.19 s and warm cache 3.1 ms. All three kept the same 32 records in order. | Cache by text and signature version when ingestion caching is enabled. The first run pays a write cost. |

The MinHash sample SHA-256 was
`e79026fb2ebe469d6df4da100ce0b7b9d564d8fc4ba76f9c007d6a8d699dd195`.
Retained texts hashed to
`56444b565ed331c652cab7d40996d1bfcf62ea44ee043ec3880e70575a373b39`.
[Cache tests](../tests/unit/test_dedup.py) check reuse and invalidation.

### Sampling and document boundaries

The existing training stream contained 808,693,566 tokens and 15,238 document
prefixes, matching its metadata. [Token shares](remediation-shares.json)
include control tokens. Generic text accounted for 22.10% and Iron Kingdoms
for 0.52%. The existing tokenizer matched the bins. None of the seven
historical checkpoints carried its fingerprint.

Three CPU trials used the synthetic training split, identical initialization
and seed 19, two layers, width 64, two heads, a 512-row vocabulary and AdamW
at 0.001. Each trial used 60 updates of four 128-token windows for 30,720
prediction targets. Validation used the same six windows. The system trial
chose a system uniformly then a start offset uniformly within it. The local
trial split the same windows at BOS, reset attention for each segment and
weighted segment losses by length.

| Trial | Boundaries encountered | Validation loss | Probes passed |
| --- | ---: | ---: | ---: |
| Flat stream | 52 | 2.4505 | 0/9 |
| Uniform system | 44 | 2.4812 | 0/9 |
| Document-local attention | 52 | 2.4394 | 0/9 |

Keep flat-stream training. One small synthetic run provides insufficient
evidence for a production change. Agree on acceptable per-system regressions
and repeat with a verified candidate before adoption.

## Historical checkpoint audit

The [preparation log](../logs/prep.log) and current token metadata both
record tokenizer SHA-1 `5d12b5ed38778e1ecc0544f18fcbb6bb5b0e96d2`.
All seven checkpoints save the path `data/tokens` and 16,384 embedding rows.
Paths can be reused. No checkpoint records the originating tokenizer hash.

Five F16 GGUF archives had token embeddings equal to the corresponding
checkpoint embeddings after conversion to float16. The
[export index](../src/keith_llm/legacy_exports.json) keys these records by
SHA-256 of the contiguous float32 embedding bytes. The BPE digest covers
the UTF-8 bytes of Python's default JSON serialization of the ordered
token and merge lists. The comparison below uses the current tokenizer.

| Checkpoint directory | Token IDs differing | Merges | Use with current tokenizer |
| --- | ---: | --- | --- |
| prod-25m | 16,117 | Different | Reject |
| prod-125m | 16,105 | Different | Reject |
| sft-500m | 16,105 | Different | Reject |
| 500m-sft | 0 | Identical | Unverified training history |
| 500m-sft-multi | 0 | Identical | Unverified training history |
| prod-500m | Unknown | No matching archive | Unverified |
| 500m-blend | Unknown | No matching archive | Unverified |

An export establishes the mapping used at export time. A matching pair does
not prove the mapping used during training. A known conflict blocks even an
explicit override. The audit read historical weights with memory mapping.
It did not resume, alter or deploy any historical model.

## Final checks

The default suite passed 393 tests with one skip for the missing
`llama-quantize` executable and two soak tests deselected. Both separately
selected GPU soak tests passed. Ruff lint, formatting and the Git whitespace
check passed. PyTorch emitted 14 deprecation warnings. These checks preceded the fresh run below.

## Fresh 125M base model

On December 23, 2026, the rebuild scanned 19,704 private and seed inputs.
The audit kept 15,533 documents, excluding 742 warnings and two failures.
Grouping connected editions, archive members, scanned pages and high-overlap
documents before BPE fitting. The 13,436 groups were disjoint across splits.

| Split | Documents | Groups | Tokens |
| --- | ---: | ---: | ---: |
| Training | 14,941 | 12,893 | 792,999,307 |
| Validation | 270 | 253 | 17,191,626 |
| Reserved test | 322 | 290 | 16,705,084 |

The [fresh configuration](../configs/fresh-125m.yaml) uses 64 accumulated
microbatches of one 2,048-token sequence. Training started from random weights
with an empty optimizer. The 125,848,320-parameter model processed 655,360,000
targets in 5,000 updates on the RTX 4090 from 05:10 to 07:09 UTC. The best and
latest checkpoints both loaded at step 5,000. Fixed validation loss fell from
5.4175 at step 250 to 3.3100. Grouped loss was 3.1654 on
291,620 targets. The reserved test split was excluded from scoring.

**The base model passed 0 of nine instruction probes.** It has had no
instruction tuning and did not meet the chat release threshold. No model was deployed.

- Best checkpoint SHA-256 `abfc9019937dafa7622797ab94d51b1ca8c164550eab0a140c6ffbde7b305952`
- Tokenizer SHA-1 `d44e49590ad0f93df242080ed117421e90875fcd`
- Dataset ID `3af577d38fb110caf4347c3cb124996edb2a762374cb3cf530f8ca4d43cc6677`

The [rebuild driver](../scripts/fresh/run.py) packages the run steps for a clean
workspace with the same local sources and CUDA environment. From the project
root, run `.venv/bin/python scripts/fresh/run.py`. It expects text and PDF
inputs, uses a disk-backed intermediate directory and caps PyTorch allocation
at 24% of GPU memory. Corpus, tokenizer, weights and generated answers remain
local under `data/fresh` and `checkpoints/fresh-125m`.
