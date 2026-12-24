# Instruction-following correction plan

## Baseline and goal

The [fresh 125M base run](remediation-evidence.md#fresh-125m-base-model)
finished at step 5,000 with fixed validation loss 3.3100 and zero passes on
nine instruction probes. It can continue RPG text, yet it repeats itself,
changes facts and ignores output constraints. For example, a request for dice
notation produced an initiative list. The older SFT run also showed
[answer-template collapse](future-fixes.md#known-issues-fixes).

Use `checkpoints/fresh-125m/best.pt` with `data/fresh/tokens/tokenizer.json`.
Keep the base unchanged for comparison. Store experiments in separate run
directories. The first decision is whether instruction tuning improves answers
while retaining RPG knowledge.

## P0 — Build a clean instruction set

1. Verify the tokenizer, corpus, document IDs and group assignments against
   the fresh run. For corpus-derived examples, select only training documents.
   Record source document, source group, system, task, generator and version.
   Keep the original validation and test groups out of instruction generation.
2. Reserve disjoint development groups within the training pool before making
   examples. Keep alternate phrasings, related turns and variants of the same
   task together. Freeze generation seeds and check for benchmark overlap.
3. Pilot mechanically checkable tasks. Derive answers from source fields or
   explicit calculations. Include varied weapons, actions, HP, dice, conditional
   rules and requested output formats. Check for wrong-system answers.
4. Scale toward 30,000–50,000 accepted training examples using the allocation
   below. Track both example counts and supervised tokens. Limit repeated
   sources, prompts and answer patterns. Reject duplicates, broken role order,
   unsupported claims and examples truncated before the answer. Review a
   stratified sample before increasing volume.

| Category | Share | At 30,000 | At 50,000 |
| --- | ---: | ---: | ---: |
| Rules and mechanics | 20% | 6,000 | 10,000 |
| Creatures, weapons and equipment | 15% | 4,500 | 7,500 |
| Adventures and encounters | 20% | 6,000 | 10,000 |
| Dice and numerical reasoning | 10% | 3,000 | 5,000 |
| Multi-turn conversations | 15% | 4,500 | 7,500 |
| Worldbuilding and NPCs | 10% | 3,000 | 5,000 |
| General instruction following | 10% | 3,000 | 5,000 |

## P1 — Train and evaluate a candidate

- Add connected conversations requiring recall, corrections and follow-ups.
  Include original quests with goals, obstacles, choices and consequences,
  plus NPC motivations and encounters constrained by the specified system.
- Expand evaluation to at least 200 held-out questions across supported systems.
  Freeze prompts and rubrics before comparing candidates. Score accuracy,
  instruction following, repetition, creativity and contextual recall separately.
  Include negative cases where an armor-class answer is irrelevant. Use human
  review for coherence, originality and ambiguous judgments.
- Start SFT at learning rate `1e-5` for one epoch with response-only loss.
  Measure held-out response loss every 100 updates and at completion.
  Keep best and latest separately, stop on sustained validation deterioration,
  and compare generated answers at the best checkpoint against the base.
  Do not use falling training loss alone to select a checkpoint.
- Retain the existing minimum screen of eight of nine, including weapons,
  actions, recall and overlap. Document per-system regressions and examine
  failures on the larger benchmark before release. Keep test data sealed until
  the release decision.

## P2 — Tune decoding and reconsider capacity

Compare greedy and seeded sampling with controlled changes to temperature,
top-p and repetition penalty. Keep prompts and generation budgets fixed.
The base run processed 655,360,000 targets, about 0.83 times the training
stream length, sampled with replacement. Validation loss was still falling.
Compare the first SFT candidate before deciding on more pretraining or a
larger architecture. Publish no candidate until it passes quality review.

## Implementation record

### P0.1–2 — Verified and partitioned

The base checkpoint SHA-256 matched the [training record](remediation-evidence.md).
The [source partitioner](../src/keith_llm/sft/partition.py) checked the dataset,
tokenizer, grouped corpus, individual document contents and split membership.
Seed 1337 reserved 1,289 of 12,893 training groups for SFT development.
Both pools cover 28 systems.

| Pool | Documents | Source groups |
| --- | ---: | ---: |
| SFT training | 13,497 | 11,604 |
| SFT development | 1,444 | 1,289 |
| Original validation, excluded | 270 | 253 |
| Original test, excluded | 322 | 290 |

Development documents were available to base pretraining. They measure
instruction generalization within that corpus. Only the original validation
and test groups were held out of base training.

### P0.3 — First factual pilot

The [pilot builder](../src/keith_llm/sft/pilot.py) reads the verified pools.
It accepts structured fifth-edition bestiary blocks with consistent HP
averages, separates natural attacks from equipment and uses alternate wording
for development. It keeps each sampled creature in one example and excludes
the kobold and sentinel regression subjects. Arithmetic answers use explicit
operands. No external generator or historical SFT examples were used.

| Task | Training examples | Development examples |
| --- | ---: | ---: |
| Weapon identification | 120 | 14 |
| Weapon attack names | 120 | 15 |
| Hit or miss, including ties | 120 | 15 |
| Remaining HP | 120 | 15 |
| Dice notation | 120 | 15 |
| Total | 600 | 74 |

The initial pilot favored hits 76 to 44. The revised training set has 60 of
each. Weapon questions now request a supported count. Multi-item answers with
commas in weapon names use line breaks. The 58 training and nine development
source groups are disjoint. The loader retained all 2,384 training and 305
development response tokens including end markers. The
[independent check](../tests/integration/test_factual_sources.py) matched
all 674 answers to source fields or calculations and checked prompt uniqueness,
benchmark prompt exclusion, group separation and complete responses.

### Reproduction

Run from the repository root with the local fresh artifacts. The two builders
create new output directories and refuse to overwrite an existing one.
For an existing pilot, run just the test command.

```bash
.venv/bin/python -m keith_llm.sft.partition
.venv/bin/python -m keith_llm.sft.pilot
.venv/bin/python -m pytest -q tests/integration/test_factual_sources.py
```

Use `data/fresh/instructions/sources/manifest.json` for the source assignments
and `data/fresh/instructions/factual-v3/report.json` for accepted counts and
fingerprints. Earlier trial outputs are excluded. All source text and examples
remain local.

### P0.4 — Balanced instruction build

Use the local [excerpt extractor](../src/keith_llm/sft/excerpts.py) for
single-value reading questions. It hashes each source pool and checks group
assignments. These questions measure reading a supplied passage. Answering
them correctly does not establish unaided knowledge of a game system.

The [exercise generator](../src/keith_llm/sft/exercises.py) uses explicit
house rules, inventories, calculations, formatting requests and connected
conversations. The conversations include corrections and questions about
earlier states. The [scene generator](../src/keith_llm/sft/creative.py) sends
original fictional prompts to local Ollama with Mistral (6577803aa9a0).
It sends no corpus excerpts. The first pilot included answers that missed
specific narrative constraints. Version two filters incomplete answers,
missing objects or roles and repeated phrases. The assembler uses broader
prompts for beats it cannot verify. Some encounters include explicit d20
house checks. The generated fiction still needs qualitative review.
Retain the accepted JSONL locally for exact reproduction across model updates.

The [assembler](../src/keith_llm/sft/balanced.py) checks role order,
supervised token counts, prompt collisions, reserved terms, source groups
and context length. Keep all derived files private. Generate additional scenes
with larger counts if the final filters leave a shortage.

```bash
mkdir -p data/fresh/instructions/candidate
.venv/bin/python -m keith_llm.sft.excerpts
.venv/bin/python -m keith_llm.sft.creative --train 3000 --dev 30
.venv/bin/python -m keith_llm.sft.balanced
.venv/bin/python -m pytest -q tests/integration/test_balanced_sources.py
```

### P1 — Frozen comparison protocol

The [comparison tool](../src/keith_llm/sft/compare.py) pins the SHA-256 of
236 questions. The 140 reading questions cover 28 source labels. Their
groups are excluded from SFT training and loss validation. A further 84
exercises use separate scenarios, including 24 conversations. Templates
can recur across partitions, so the results measure generalization to new
inputs within these tasks. Twelve original quest prompts require human scoring.
For each, mark whether the goal, choice and consequence appear, then score
coherence and originality independently from 0 (absent) to 2 (strong).
Review the answers blind to checkpoint and decoding setting.

Measure reference agreement after trimming and case folding, and report
format separately using word, number, punctuation and line structure.
Manually check case-sensitive tasks. Count repeated four-word sequences,
empty answers and irrelevant armor references across all questions.
Record recall on the final response given correct preceding turns.
Use 64 new tokens per answer, 128 for the creative prompts, and the original
nine-probe gate unchanged. Seed each question with 1337 plus its index.
Compare greedy generation with temperature 0.6 at top-p 0.95 and repetition
penalty 1.1. Vary top-p to 0.8 or penalty to 1.0 independently from that
sampled run. The original test split remains sealed.

### First balanced run

The final scene pool used `--train 3040 --dev 30` to allow for filtering.
The source audit matched all selected reading passages to their documents,
systems and groups. The longest training record used 290 tokens including
formatting. The 3,600 corpus-based training examples cover all 28 source
labels. The other 26,400 use original scenarios or local generated fiction.

| Category | Train | Supervised tokens | Development |
| --- | ---: | ---: | ---: |
| Rules | 6,000 | 21,486 | 200 |
| Equipment and creatures | 4,500 | 22,577 | 150 |
| Adventures | 6,000 | 698,376 | 60 |
| Dice | 3,000 | 17,640 | 100 |
| Conversations | 4,500 | 101,380 | 150 |
| Worldbuilding | 3,000 | 304,219 | 30 |
| General | 3,000 | 20,605 | 100 |
| Total | 30,000 | 1,186,283 | 790 |

Fiction accounts for 84.5% of supervised training tokens. Development
contains 16,556 supervised tokens. Record counts alone understate the
influence of long answers on response loss. The full split fingerprints,
category and system counts are in the local balanced-v1 report.

Run once in a new output directory. For recovery use `--resume` with
the latest checkpoint in place of `--base` and preserve the other options.

```bash
data=data/fresh/instructions/balanced-v1
out=checkpoints/fresh-125m-sft-v1
tok=data/fresh/tokens/tokenizer.json
results=data/fresh/instructions/candidate
.venv/bin/keith-llm sft --base checkpoints/fresh-125m/best.pt \
  --data "$data/train.jsonl" --validation "$data/dev.jsonl" \
  --tokenizer "$tok" --out-dir "$out" --epochs 1 --lr 1e-5 \
  --batch-size 8 --checkpoint-interval 500 --device cuda
.venv/bin/keith-llm evaluate --ckpt "$out/best.pt" --data-dir data/fresh/tokens \
  --tokenizer "$tok" --device cuda --out "$results/evaluation.json"
.venv/bin/python -m keith_llm.sft.compare --ckpt checkpoints/fresh-125m/best.pt \
  --questions "$data/benchmark.jsonl" --out "$results/base" --settings greedy
.venv/bin/python -m keith_llm.sft.compare --ckpt "$out/best.pt" \
  --questions "$data/benchmark.jsonl" --out "$results/sft"
```

### P1 and P2 results — release blocked

The best development response loss was 1.740647 at step 3,750, the final
update. The first measurement at step 100 was 2.597371. The validation
interval was 100 updates with a final check and patience of four checks.
No early stop occurred.

| Setting | Reference matches /224 | Format matches /224 | Repeated /236 | Release probes /9 |
| --- | ---: | ---: | ---: | ---: |
| Base greedy | 0 | 0 | 205 | 0 |
| SFT greedy | 185 | 220 | 7 | 2 |
| SFT sampled | 184 | 218 | 2 | 1 |
| SFT top-p 0.8 | 184 | 220 | 3 | 1 |
| SFT penalty 1.0 | 186 | 217 | 11 | 0 |

Greedy SFT matched 131/140 passage extractions, 8/12 original rules,
12/16 equipment, 5/16 dice, 6/16 general and 23/24 conversation answers.
No irrelevant armor responses were detected. The original ship-name recall
probe still failed. The action probe passed its regex despite unrelated
text before the answer. The model calculated 10 + 8 as 14, and invented
weapons. Creative outputs included repeated numbered lines and generic
settings that omitted requested details. Human creativity ratings remain open.

Original grouped validation loss rose from 3.1654 to 3.4068. The table uses
identical validation windows and weights document types by target count.
All 26 represented labels regressed. Two additional benchmark labels have
no original grouped validation measurement.

| Source label | Base loss | SFT loss | Change | Greedy passage matches |
| --- | ---: | ---: | ---: | ---: |
| add_1e | 3.3468 | 3.5554 | +0.2086 | 6/6 |
| battletech | 3.2663 | 3.4752 | +0.2089 | 5/5 |
| call_of_cthulhu | 3.5615 | 3.8237 | +0.2621 | 5/5 |
| cyberpunk | 4.8956 | 5.0082 | +0.1126 | 4/5 |
| cypher | 3.2376 | 3.4887 | +0.2511 | 4/5 |
| d20_modern | 2.3349 | 2.5707 | +0.2357 | 5/5 |
| d20_variants | 2.7124 | 2.8751 | +0.1628 | 5/5 |
| d6 | 3.7356 | 3.9443 | +0.2087 | 4/5 |
| dcc | 3.2517 | 3.5471 | +0.2954 | 5/5 |
| deadlands | 3.0656 | 3.3126 | +0.2470 | 4/5 |
| dnd5e | 2.4970 | 2.7419 | +0.2449 | 5/5 |
| dnd_2e | 3.3429 | 3.6024 | +0.2595 | 4/5 |
| dnd_35 | 2.8399 | 3.1017 | +0.2619 | 5/5 |
| dnd_3e | 2.7357 | 2.9693 | +0.2336 | 5/5 |
| dnd_4e | 2.3352 | 2.5722 | +0.2370 | 5/5 |
| dnd_becmi | 3.4205 | 3.6103 | +0.1898 | 5/5 |
| dnd_magazines | 3.3161 | 3.5720 | +0.2559 | 6/6 |
| exalted | 3.8121 | 4.0109 | +0.1988 | 4/5 |
| fate | 3.1432 | 3.4271 | +0.2839 | 5/5 |
| generic | 3.2521 | 3.5065 | +0.2544 | 6/6 |
| gurps | 3.2553 | 3.4863 | +0.2309 | 4/5 |
| iron_kingdoms | — | — | — | 2/2 |
| l5r | 3.4305 | 3.6706 | +0.2400 | 5/5 |
| savage_worlds | 3.2902 | 3.5385 | +0.2483 | 5/5 |
| shadowrun | 3.3273 | 3.5869 | +0.2597 | 4/5 |
| starfire | 3.6007 | 3.7969 | +0.1962 | 5/5 |
| warhammer_40k | 3.3094 | 3.6461 | +0.3367 | 4/5 |
| world_of_darkness | — | — | — | 5/5 |

### Continued 125M training and revised instructions

On December 23–24, 2026, the [continuation](../configs/continued-125m.yaml)
started from the verified step-5,000 base. The first cosine schedule had
ended. This stage used a new optimizer and sampling seed 7331, warmed up
for 150 updates to 0.00015, then decayed to 0.000015. The tokenizer,
training pool, validation windows and batch size stayed fixed. The 6,000
updates added 786,432,000 prediction targets for a cumulative 1,441,792,000.
Sampling with replacement means some passages can still be unseen.

| Stage | Fixed loss | Grouped loss |
| --- | ---: | ---: |
| Original base | 3.3100 | 3.1654 |
| Continuation step 1,250 | 3.3033 | 3.1550 |
| Continuation step 2,500 | 3.2665 | 3.1155 |
| Continuation step 3,750 | 3.2346 | 3.0776 |
| Continuation step 6,000 | 3.2033 | 3.0436 |

The continued base passed 0/9 release probes. The [revised builder](../src/keith_llm/sft/revised.py)
keeps all 21,000 non-fiction instruction records and samples 800 adventures
and 400 worldbuilding entries from the shuffled first build. It adds 600
verified attacks from previously unused creatures and 400 examples each
from 18 new task templates. These include state corrections, unknown fields,
multiple hits, dice expressions, paraphrasing and arithmetic. The resulting
30,000 records carry 383,714 supervised tokens. Fiction contributes 34.6%.
The development and benchmark files match their original SHA-256 digests.
The development loss still weights long fictional answers heavily.

The second SFT run uses half the original peak learning rate to limit
drift. Several factors changed together, so improvements cannot be attributed
to the data revision alone. Keep the same validation cadence and release gate.

```bash
tok=data/fresh/tokens/tokenizer.json
base=checkpoints/continued-125m
out=checkpoints/continued-125m-sft-v2
data=data/fresh/instructions/balanced-v2
.venv/bin/keith-llm train --config configs/continued-125m.yaml \
  --init-from checkpoints/fresh-125m/best.pt --tokenizer "$tok" --device cuda
.venv/bin/keith-llm evaluate --ckpt "$base/best.pt" --data-dir data/fresh/tokens \
  --tokenizer "$tok" --device cuda --out "$base/evaluation.json"
.venv/bin/python -m keith_llm.sft.revised
.venv/bin/python -m pytest -q tests/integration/test_balanced_sources.py
.venv/bin/keith-llm sft --base "$base/best.pt" --data "$data/train.jsonl" \
  --validation "$data/dev.jsonl" --tokenizer "$tok" --out-dir "$out" \
  --epochs 1 --lr 5e-6 --batch-size 8 --checkpoint-interval 500 --device cuda
.venv/bin/keith-llm evaluate --ckpt "$out/best.pt" --data-dir data/fresh/tokens \
  --tokenizer "$tok" --device cuda --out "$out/evaluation.json"
.venv/bin/python -m keith_llm.sft.compare --ckpt "$out/best.pt" \
  --questions "$data/benchmark.jsonl" --out data/fresh/instructions/candidate/sft-v2
```

### Revised candidate results — release blocked

Step 3,700 had the best development loss (1.863055). The last step, 3,750,
scored 1.863154. Grouped loss rose from 3.0436 to 3.1323 during SFT,
a smaller increase than the first run. The candidate retained the improvement
over the original 3.1654 base on this aggregate measure.

| Setting | Reference matches /224 | Format matches /224 | Repeated /236 | Release probes /9 |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 192 | 220 | 10 | 0 |
| Sampled | 189 | 218 | 2 | 0 |
| Top-p 0.8 | 190 | 219 | 4 | 0 |
| Penalty 1.0 | 188 | 218 | 9 | 0 |

Greedy matches included 134/140 passage questions, 8/12 original rules,
14/16 equipment, 7/16 dice, 8/16 general and 21/24 conversations.
The model substituted a different ship name, missed an explicit tie rule,
returned one weapon instead of two and calculated 10 + 8 as 15.
All four settings missed every release probe. Creative ratings are pending.
The original test split remains sealed.

The next experiment should test transfer to unfamiliar wording. Reserve new
question families before generating examples, including pairs that reverse
a rule or change one fact. Check each pair for consistent behavior. Keep the
existing probes unchanged and exclude their subjects from generation.

| Source label | Continued base | Revised SFT | Change | Greedy passage matches |
| --- | ---: | ---: | ---: | ---: |
| add_1e | 3.2371 | 3.3175 | +0.0804 | 6/6 |
| battletech | 3.1777 | 3.2748 | +0.0971 | 5/5 |
| call_of_cthulhu | 3.4555 | 3.5497 | +0.0941 | 5/5 |
| cyberpunk | 4.8108 | 4.8563 | +0.0455 | 4/5 |
| cypher | 3.1148 | 3.2128 | +0.0981 | 5/5 |
| d20_modern | 2.1214 | 2.1978 | +0.0764 | 5/5 |
| d20_variants | 2.5479 | 2.6276 | +0.0796 | 5/5 |
| d6 | 3.6093 | 3.6891 | +0.0798 | 4/5 |
| dcc | 3.1567 | 3.2775 | +0.1208 | 5/5 |
| deadlands | 2.9257 | 3.0193 | +0.0936 | 5/5 |
| dnd5e | 2.3752 | 2.4787 | +0.1035 | 5/5 |
| dnd_2e | 3.2250 | 3.3058 | +0.0809 | 4/5 |
| dnd_35 | 2.6916 | 2.7876 | +0.0960 | 5/5 |
| dnd_3e | 2.5948 | 2.6748 | +0.0800 | 5/5 |
| dnd_4e | 2.2296 | 2.3143 | +0.0847 | 4/5 |
| dnd_becmi | 3.3377 | 3.4199 | +0.0822 | 5/5 |
| dnd_magazines | 3.1970 | 3.2887 | +0.0916 | 6/6 |
| exalted | 3.6579 | 3.7227 | +0.0648 | 5/5 |
| fate | 3.0162 | 3.1177 | +0.1015 | 5/5 |
| generic | 3.1533 | 3.2423 | +0.0889 | 6/6 |
| gurps | 3.1537 | 3.2471 | +0.0934 | 5/5 |
| iron_kingdoms | — | — | — | 2/2 |
| l5r | 3.3217 | 3.4026 | +0.0809 | 5/5 |
| savage_worlds | 3.1652 | 3.2598 | +0.0946 | 5/5 |
| shadowrun | 3.2232 | 3.3220 | +0.0988 | 4/5 |
| starfire | 3.4984 | 3.5761 | +0.0777 | 5/5 |
| warhammer_40k | 3.1749 | 3.2685 | +0.0936 | 4/5 |
| world_of_darkness | — | — | — | 5/5 |

### Transfer experiment

The [independent question generator](../src/keith_llm/sft/transfer.py)
was frozen before constructing the third training mix. It creates 20 pairs
each for interval membership, admission exceptions, item handoffs, codeword
decoding, trail selection and vacant-seat limits. Each pair changes one fact
or instruction and requires different answers. Report both exact reference
matches and pairs with both answers correct under greedy decoding. Each
family uses one prompt structure, so the 240 questions represent only six
distinct tasks. These are synthetic diagnostics separate from the sealed
corpus test set. The comparison tool validates their fingerprint.

The [third builder](../src/keith_llm/sft/contrast.py) replaces 12,000
exercise-v1 records with 750 pairs each for tie rules, threshold direction,
health changes, dice modifiers, action lists, loadouts, name recall and
rewrites. Each pair stays together in training. All source-derived questions,
development examples and original benchmark questions remain unchanged.
Training has 30,000 examples and 339,006 supervised tokens. The exact token
budget and category mix changed. Both runs use the same continued base,
one epoch, batch size eight and peak learning rate 0.000005.

Run the following once in fresh output directories after building balanced-v2.

```bash
d=data/fresh/instructions
tok=data/fresh/tokens/tokenizer.json
out=checkpoints/continued-125m-sft-v3
.venv/bin/python -m keith_llm.sft.transfer
.venv/bin/python -m keith_llm.sft.compare --ckpt checkpoints/continued-125m-sft-v2/best.pt \
  --questions "$d/transfer-v1.jsonl" --out "$d/candidate/transfer-v2" --settings greedy
.venv/bin/python -m keith_llm.sft.contrast
.venv/bin/python -m pytest -q tests/unit/test_transfer.py tests/integration/test_balanced_sources.py
.venv/bin/keith-llm sft --base checkpoints/continued-125m/best.pt \
  --data "$d/balanced-v3/train.jsonl" --validation "$d/balanced-v3/dev.jsonl" \
  --tokenizer "$tok" --out-dir "$out" --epochs 1 --lr 5e-6 --batch-size 8 \
  --checkpoint-interval 500 --device cuda
.venv/bin/keith-llm evaluate --ckpt "$out/best.pt" --data-dir data/fresh/tokens \
  --tokenizer "$tok" --device cuda --out "$out/evaluation.json"
.venv/bin/python -m keith_llm.sft.compare --ckpt "$out/best.pt" \
  --questions "$d/balanced-v3/benchmark.jsonl" --out "$d/candidate/sft-v3"
.venv/bin/python -m keith_llm.sft.compare --ckpt "$out/best.pt" \
  --questions "$d/transfer-v1.jsonl" --out "$d/candidate/transfer-v3" --settings greedy
```

### Transfer results — release blocked

The third run completed 3,750 updates. The lowest response loss was
1.897406 at step 3,700. Grouped validation loss was 3.1304. All four
decoding settings passed only the tie-rule and dice-notation probes.
Weapons, actions, recall and paraphrase all failed the mandatory screen.
No test data was opened and no candidate was published.

| Greedy metric | Second candidate | Third candidate |
| --- | ---: | ---: |
| Original reference matches | 192/224 | 183/224 |
| Original output structure matches | 220/224 | 214/224 |
| Release probes | 0/9 | 2/9 |
| New family reference matches | 11/240 | 8/240 |
| New family structure matches | 82/240 | 48/240 |
| Both members correct | 1/120 | 0/120 |

Of 40 questions per family, item handoffs fell from nine to six correct.
Routes stayed at two. Interval membership, exceptions, codeword decoding
and seat limits scored zero in both runs. The third candidate applied a
roll-under template to an interval question and repeated a vacancy count
instead of subtracting it. Replacing older tasks also coincided with a
drop from eight to two matches on the original 16 general instructions.
These results do not establish a transfer gain. Exact matching can reject
valid alternative wording, and the small number of distinct prompt
structures limits broad conclusions.

Keep the second candidate as the comparison baseline. Before another
training run, measure whether the model ranks correct answers above
plausible alternatives on paired questions. Compare that result with
free generation to separate answer selection errors from format errors.
Do not train on the frozen question families.

### Paired answer selection

The [ranking diagnostic](../src/keith_llm/sft/rank_pairs.py) compared each
reference against the other answer in its pair using mean response log
likelihood including EOS. Ties receive no credit. Candidate two preferred
the reference on 130/240 questions and both references in 15/120 pairs.
Candidate three scored 137/240 and 19/120. Even with the choices supplied,
the third model rarely favored the right answer in both directions. Formatting
alone cannot explain the failures. This is a diagnostic with one foil per
question, not a replacement release criterion.

```bash
for v in 2 3; do
  .venv/bin/python -m keith_llm.sft.rank_pairs \
    --ckpt "checkpoints/continued-125m-sft-v$v/best.pt" \
    --out "data/fresh/instructions/candidate/transfer-v$v/ranking.json"
done
```

See the [350M capacity experiment](capacity-350m.md) for the next comparison.
