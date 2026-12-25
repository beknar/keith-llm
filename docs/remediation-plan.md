# Implementation remediation plan

**Status** Implementation, trials and fresh base training complete. Chat release remains blocked by the instruction probe results.
See the [verification record](remediation-evidence.md) and [smoke results](remediation-smoke.json).

Before the next large training run, verify that cleaning preserves RPG mechanics and that training resumes with the correct model, tokenizer and dataset. Start P0.1 and P0.2 independently. Build P0.3 on the checkpoint work in P0.2.

This plan covers implementation risks from the review. [Future fixes](future-fixes.md) tracks broader model and product work. Update the [training](training.md) and [chatbot](chatbot.md) runbooks as artifact formats and commands change.

## Baseline

The review ran the default CPU suite (361 passed, one skipped, two deselected) and Ruff linting on source and tests. Add regression tests for each fix.

- CPU probes reproduced missing numerical stat lines, silent loading with a different attention head count, a crash with odd RoPE head dimensions and a chat exception when history filled the context.
- CUDA RNG restoration is a risk identified by inspection. Verify it on the GPU host. The prevalence of missing statistics across the corpus is also unknown.
- The current tokenizer fingerprint matched the token metadata. This does not establish which tokenizer produced older checkpoints.

Paths below are relative to `src/keith_llm/` unless otherwise indicated.

## P0 — Protect data and training runs

### [x] P0.1 Preserve numerical RPG content

**Scope** `data/clean.py`, `data/extract_cache.py`, `data/corpus.py`.

1. Add four-page fixtures with changing Armor Class and Hit Points, repeated titles and varying page numbers. Include short pages, tables and stat lines near page edges.
2. Limit running-header detection to consistent page margins. Normalize digits only for recognized pagination patterns. Preserve ambiguous body lines. Bump `EXTRACT_VERSION` to invalidate stale cleaned text.
3. Compare old and new extraction on the same sample of bestiaries, rulebooks, adventures and OCR scans. Review original pages against both outputs. Record retained facts, missed headers and unexpected changes by source type. Trace upstream PDF conversions separately if information is already missing from input text.

**Acceptance** All fixture values survive, intended headers and footers disappear, and warm-cache output matches fresh extraction. Review the sample diff before rebuilding affected sources in a separate directory.

#### Extraction review

Compared versions 1 and 2 on physical PDF pages 21–26 of each book. Both
cleaners received the same six extracted pages as a standalone document.
Full-book frequencies may differ. Spot checks used Poppler text for the first
three books and Tesseract on a rendered page for the scan.

| Source | Mechanics checked | Remaining margin noise |
| --- | --- | --- |
| Ninth World Bestiary 2 | Recovered four Health values (26, 24, 15, 12) and four Damage Inflicted lines (6, 6, 4, 5 points). | Removed four folios. Kept 23 and 25 and variable creature headings. |
| Cypher System Rulebook | Both kept the 4 XP purchase rule. | Removed four folios. Kept 20 and 22. |
| The Devil’s Spine | Both kept the level 4 poison and its 1 point of Intellect damage. | Kept all six folios (19–24) because their positions varied. |
| The Book of Three Circles (scan) | Both kept the monthly difficulty 2 check. The sample had no usable embedded text. OCR noise was present before cleaning. | Identical output. No consistent running title identified. |

Counting nonblank lines with multiplicity, version 2 removed no additional
lines compared with version 1. The ten extra folios are a known cost of
preserving ambiguous body numbers. Use a separate output directory and cache
for the next rebuild.

### [x] P0.2 Restore checkpoints reliably on CPU and CUDA

**Scope** `train/checkpoint.py`, `train/loop.py`.

1. Compare interrupted and uninterrupted training with dropout enabled. Interrupt at a checkpoint while keeping the total step count and learning-rate schedule fixed.
2. Deserialize on CPU, restore model and optimizer state to the intended device, and pass contiguous CPU byte tensors to RNG restoration. Handle incompatible CUDA device counts explicitly.
3. Compare the next batch, step, learning rate, optimizer state and final weights. Verify the first resumed GPU update succeeds.

**Acceptance** Deterministic CPU runs match exactly. Repeat on CUDA with production precision and optimizer settings. Record numerical tolerances and investigate deviations. Keep the GPU check open until it runs.

#### Resume verification

The original CUDA loader failed at step 3 with a CPU byte tensor error.
After the fix, the first resumed update and both subsequent updates completed
on an RTX 4090 with PyTorch 2.12.1+cu126. The six-step test uses a tiny model,
20% dropout, four microbatches per update and the same schedule in both runs.
CUDA uses compiled bf16 autocast and fused AdamW.

With default GPU algorithms, the first failing weight comparison showed a
maximum absolute difference of 3.73e-9. Enabling deterministic algorithms
in the test eliminated the difference. CPU and deterministic CUDA matched
at zero absolute and relative tolerance for the next batch, final weights and
optimizer state. Step numbers, logged learning rates and logged losses matched.
Production determinism settings are unchanged.

### [x] P0.3 Enforce model, tokenizer and dataset compatibility

**Scope** `data/binarize.py`, `train/checkpoint.py`, `train/loop.py`, `cli.py`, `sft/trainer.py`, `export/gguf_export.py`.

- Version checkpoint metadata. Carry the tokenizer fingerprint, usable vocabulary size and dataset identity from bin metadata into checkpoints. Preserve tokenizer identity and record the SFT dataset identity during fine-tuning.
- Build inference models from saved configuration. Validate resume settings before loading weights, including attention heads, RoPE base, norm epsilon, weight tying and context length. Document which run settings may change.
- Share compatibility checks across training, sampling, generation, chat, SFT and export. For padded embeddings, exclude unused IDs from native sampling and retain GGUF unused-token markers.
- Preserve legacy checkpoints. Associate a tokenizer using recorded provenance where possible. Require an explicit logged override for unverifiable artifacts and retain their unverified status. Reject known mismatches.

**Acceptance** Reject a same-sized tokenizer with swapped IDs and a two-head checkpoint resumed with four heads. Test padded vocabularies and legacy artifacts. Matching inputs pass a tiny train → resume → SFT → generate/chat → GGUF round trip.

## P1 — Improve reproducibility and usability

### [x] P1.1 Validate configuration and publish complete datasets

Use P0.1 for the rebuilt corpus and P0.3 for artifact metadata.

- Validate positive dimensions, even RoPE head dimensions, batch size, accumulation, epochs, schedule ranges and split parameters. Preserve zero values that disable optional features.
- Assign source groups to train, validation and test before fitting BPE. Keep related editions and duplicates together. Persist assignments and reuse them for binarization. Fit BPE only on training text.
- Stage bins and metadata in a versioned directory. Check byte lengths, counts, ID bounds and fingerprints before atomically switching the active dataset reference.
- Before allocating the model, require at least `max_seq_len + 1` tokens in each enabled split. Report an actionable error for small corpora and allow explicitly disabled validation.

**Acceptance** Test odd head dimensions, empty training data, short validation data, interrupted writes and deterministic grouping. Changing only held-out text with fixed assignments leaves the tokenizer unchanged. A failed rebuild leaves the previous dataset usable.

### [x] P1.2 Preserve the best model and resume SFT

Depends on P0.2 and P0.3. Coordinate with item 2 in [future fixes](future-fixes.md).

- Keep atomic `latest.pt` and `best.pt` separately. Persist best validation score and step across restarts. Define retention for numbered snapshots.
- Add periodic SFT saves and resume support. Record epoch, permutation or epoch-start RNG state, next batch offset, scheduler settings, optimizer state and dataset identity. Saving only the RNG state after shuffling cannot reconstruct the current epoch.
- Reject changed data or batch layout on exact resume. Document starting a new run from existing weights.

**Acceptance** Interrupt mid-epoch with a partial final batch. Resumed training visits the same examples in order and matches uninterrupted CPU results. A worse validation score after restart leaves the best checkpoint unchanged.

### [x] P1.3 Keep chat and deployment usable

**Scope** `sft/chat.py`, `generate.py`, `cli.py`, `export/ollama.py`.

- Budget context using encoded lengths. Preserve BOS and the current message, reserve reply space and evict oldest complete turns first. Cap reply length when needed. Explain oversized messages and keep the REPL running.
- Make zero history retain no turns. Test reset, repeated long replies and exact context boundaries.
- Resolve GGUF paths relative to the output Modelfile directory. Test base and SFT templates in separate directories, including paths with spaces.

**Acceptance** Chat continues after overflow and reset. Retained turns match the SFT format. Verify GGUF token IDs against native encoding and run a multi-turn Ollama smoke test.

### [x] P1.4 Establish domain evaluation

Freeze splits in P1.1 first. Include the instruction-following collapse documented in [future fixes](future-fixes.md) as a regression case.

- Keep fixed validation batches for comparable curves. Add broader periodic evaluation by system and document type with sample counts and token-weighted loss.
- Build held-out cases for rules accuracy, dice syntax, stat consistency, system isolation, adventure coherence, instruction following, multi-turn recall and verbatim overlap. Include weapons and actions questions where an armor-class answer is incorrect.
- Save prompts, decoding settings, scoring rubrics and baseline results. Set promotion thresholds before comparing candidates. Reserve the test split for release decisions.

**Acceptance** The same checkpoint and seed reproduce evaluation inputs. Report per-category results and failures alongside aggregate loss. Document historical model exposure to benchmark sources where known.

## P2 — Measure before optimizing

| Work item | Experiment | Decision criterion |
| --- | --- | --- |
| [x] Inference memory | Load on CPU, discard optimizer state and release temporary weights. Measure peak GPU allocation for generate and chat. | Lower peak memory with matching greedy output. |
| [x] Training throughput | Accumulate detached losses on device and synchronize once per optimizer step. Compare warmed-up runs. | Repeatable throughput improvement with matching updates and logs. |
| [x] Deduplication | Profile shingling and MinHash on a fixed sample. Trial cached signatures or vectorization if dominant. | Lower wall time or peak memory with unchanged retained documents. |
| [x] Sampling and boundaries | Measure token share by system. Trial weighted sampling and document-local attention separately at equal token budgets. | Adopt only if P1.4 shows a measurable benefit within agreed regression limits. |

The checkboxes above track experiments. The sampling and attention trials did not meet the adoption threshold.

## Verification and rollout

Run from the repository root in the development environment for each implementation change.

```bash
ruff check .
ruff format --check .
pytest -m "not soak" -x -q
```

Run `pytest -m soak` for changes to training, generation or memory management. Record GPU and serving results separately from CPU CI.

1. **Before a large run**, complete P0 and the P1.1 dataset checks. Archive the audit diff, artifact manifest, commit, config and CUDA resume comparison. Use the tiny CPU preset for the end-to-end smoke test.
2. **Before switching datasets**, preserve the old tokenizer, bins, model and configuration together. A newly fitted tokenizer starts a new model lineage. For continued training of existing weights, encode new data with the original verified tokenizer and record the change as a new run.
3. **Before serving**, complete P1.2–P1.4 and compare the candidate with the baseline. Record checkpoint ID, tokenizer fingerprint, GGUF parity and chat results.
4. **If a check fails**, keep the previous version active or restore its complete artifact set. Record the failing fixture or run ID. Mark an item complete only when its acceptance evidence is linked.
