# Correction 3 — general instruction following for Keith 350M

## Objective and boundaries

Start with the continued 352,363,520-parameter base from the
[capacity experiment](capacity-350m.md), before instruction tuning.
Keep the tokenizer, original source groups, protected validation windows,
236-question benchmark, independent 120 pairs and nine release probes fixed.
The reference SFT model scored 187/224, 17/240, 3/120 complete pairs and
at best 2/9 probes. Keep checkpoints and proprietary material private.
Use separate versioned outputs. Never train on release questions or on the
original validation or test documents. Keep the test split sealed.

## Active priority — independently authored tasks

Run this comparison before bulk generation, curriculum training or retrieval.
Verify each dataset card, license, revision and file digest. Use training data
only. Retain source identifiers, attribution and grouping. Exclude benchmark
overlap, the six reserved task families, ambiguous records, incomplete answers
and duplicates. Audit samples before training.

Replace 96 of 192 scenarios in each of the eleven teacher tasks with 1,056
independently authored examples across different skills. Retain all 4,032
replay examples and the other 1,056 teacher scenarios in their existing slots.
Keep the base, tokenizer, optimizer schedule, development data, evaluation
settings and question fingerprints fixed. Report response token changes.
Compare against both completed controls. Evaluate unfamiliar exact matches,
complete pairs, release probes and familiar regressions before expanding.
Use independent tasks first in the next data build. Reserve local teacher
generation for gaps where it passes answer and diversity checks.

## Execution order

1. **Broaden pretraining.** Verify identities and resource headroom. Add
   English prose outside the prior ingest, with pinned revisions, filtering,
   duplicate checks and separate development coverage. Mix with the original
   training stream. Check the original RPG windows and new held-out prose
   before and during training. Start with a bounded pilot. Target 3 billion
   cumulative predictions (previously 1,441,792,000), with 5 billion an upper
   experimental milestone only if progress justifies it. Pause expansion on
   sustained regression, nonfinite loss or exhausted resources.
2. **Rebuild instruction data.** Pilot natural prompts, grounding and held-out
   generalization before scaling. Aim for 150,000–250,000 accepted examples.
   At 200,000 allocate 35k rules, 30k creatures and equipment, 30k general
   instructions, 25k comprehension, 20k arithmetic and dice, 25k conversations,
   15k adventures, 10k worldbuilding and 10k rewrites. Measure response tokens
   per category. Require valid turns, complete responses, disjoint source
   groups, attribution, duplicate and benchmark exclusion and sampled review.
3. **Improve teacher supervision.** Evaluate a stronger local instruction
   model on the pilot. Use original inputs or verified local facts, vary intent
   and phrasing, and independently check calculations and source answers.
   Reject unsupported claims. Assess sample quality before bulk generation.
4. **Train a curriculum.** Progress from instruction formats to comprehension,
   numerical reasoning, RPG knowledge, contextual recall, creative tasks
   and balanced consolidation. Replay earlier skills, preserve the best
   checkpoint, evaluate after each stage and compare to a mixed control.
   Record losses, task accuracy, paired consistency and regressions.
5. **Add local retrieval.** Index eligible training documents by system,
   edition and source. Evaluate citation support, wrong-edition distractors,
   missing evidence and abstentions. Report retrieval-assisted scores
   separately from the standalone model.
6. **Qualify independently.** Retain the minimum of eight of nine probes
   including weapons, actions, recall and overlap. Proposed additional
   targets are 90% familiar matches, 75% unfamiliar matches, 65% complete
   pairs, 90% factual accuracy, 90% contextual recall and human creative
   approval. Freeze new rubrics before evaluating. Stop for human review
   before release. No automatic publication.

Record checkpoints, data fingerprints, timing, observed tradeoffs and any
decision needed below. A target count alone never establishes readiness.

## Phase 1 implementation

The working directory is `$HOME/keith-correction3` on the larger local
volume. Use the repository's fetch extra. The [fetcher](../scripts/correction3/fetch.py)
pins the Wikipedia and Gutenberg dataset revisions, verifies shard SHA-256
values, and records source URLs. The [builder](../scripts/correction3/build.py)
retains the original training stream as a byte-identical prefix. It filters
lists, short or malformed documents and embedded control markers. Gutenberg
books must have recognizable boundaries. It samples normalized passages
from the prior generic and protected pools to detect overlap. This screen
can miss paraphrases and shared passages without matching anchors.

A hash of the original source identifier reserves approximately 1/40 of new
documents for general-language validation. The original validation bin is
preserved. The extension contains no test bin. Candidate selection uses the
mean of two fixed losses, measured on 50 windows per stream every 250
updates. The original validation stream includes both RPG and older generic
documents. New general-language windows use seed 31718. A separate grouped
comparison checks the original per-system windows.

The [configuration](../configs/correction3-350m.yaml) schedules 12,000
updates of 131,072 targets for a cumulative 3,014,656,000. The first 750
updates form a monitored pilot. After three consecutive checks with either
domain more than 0.05 worse than its baseline, or neither improving across
all three checks, save a diagnostic checkpoint and pause for analysis.
Use the continued base with SHA-256
`7639047ad6f6ad5414713bc7d279dc340a71951422dac7b4076802c95b54f65d`.

Run once in a clean output directory. For interrupted training only, pass
`--resume` to the final command to reload the latest regular checkpoint.

```bash
umask 077
.venv/bin/python scripts/correction3/fetch.py
RAYON_NUM_THREADS=16 .venv/bin/python scripts/correction3/build.py
bash scripts/correction3/run.sh
```

### Storage and data audit

The input shards and mix stay under `$HOME/keith-correction3`. The completed
capacity checkpoints now belong under `checkpoints/capacity-350m` and
new training outputs under `checkpoints/correction3`. Both are private and
ignored by Git. On the training host, legacy paths resolve through symlinks.

All 12 pinned shards passed their upstream digest checks. The local audit
verified the original prefix, validation digest and new record boundaries.
It reconstructed samples from each contributing shard. There are 313,664
accepted documents, adding 420,133,460 encyclopedia and 20,624,080 book
training tokens. The separate general validation stream has 11,383,374
tokens. The mixture fingerprint is
`088efb762d897fc5e83340466aec3535b339f48ffc48e60487d6e2f910c0e0f1`.
The additions are heavily weighted toward encyclopedia prose. Conversation,
procedural text and reasoning still need dedicated coverage in instruction
training.

### Phase 1 results

The run completed all 12,000 updates on December 24 at 22:21 PST.
Fixed original loss fell from 3.0628 to 3.0011. General validation fell
from 3.1045 to 2.7437. Grouped original loss fell from 2.8966 to 2.8521.
The new base passed only the actions probe. The output migration succeeded
without restarting the optimizer. The live log files were transferred when
training ended.

## Phases 2 and 3 — instruction pilot

The [local teacher](../scripts/correction3/teacher.py) used GPT-OSS 20.9B
(Ollama digest prefix 17052f91a42e) with only original task specifications.
It proposed five alternative user prompts per request. The 48 requests took
48.7 seconds after loading. Of 240 requested variants, 148 passed the initial
slot, format and keyword checks. Some passing variants turned decisions into
questions about the rules themselves. The [reviewed bank](../scripts/correction3/reviewed.json)
retains 57 formulations for 11 tasks. It includes no teacher-computed answers.
The other tasks, especially conditional rules, need separate verification.
These are wording variants, not 57 independent tasks.

Each pilot uses 4,032 identical replay records and 2,112 matched scenarios.
The [builder](../scripts/correction3/pilot.py) checks that all responses,
source groups and example order agree. Only the user wording differs.
Both arms start from the same extended base and run for one epoch at
0.00001 with batch eight. Validation uses the unchanged 790 development
records. Report greedy results for all frozen probes and independent pairs.
The comparison is between the two pilots. They have fewer updates than
the previous 30,000-example experiment.

```bash
# Optional regeneration of raw candidates. Keep the frozen reviewed bank for comparison.
.venv/bin/python scripts/correction3/teacher.py
.venv/bin/python scripts/correction3/pilot.py
bash scripts/correction3/pilot.sh
```

### Pilot outcome and scale decision

Both arms selected update 768. The same frozen question hashes, prompts
and histories were checked across both runs.

| Greedy measure | Direct | Reviewed teacher |
| --- | ---: | ---: |
| Development response loss | 1.928922 | 1.928613 |
| Familiar reference matches | 173/224 | 177/224 |
| Unfamiliar reference matches | 10/240 | 10/240 |
| Unfamiliar format matches | 99/240 | 116/240 |
| Complete pairs | 0/120 | 0/120 |
| Preferred reference over paired foil | 140/240 | 141/240 |
| Preferred both references in pair | 22/120 | 25/120 |
| Release probes | 2/9 | 2/9 |

The teacher arm gained seven familiar answers and lost three. On unfamiliar
prompts it gained four and lost four, with 226 misses shared. Its ten
matches all came from route selection. Both arms passed dice and actions.
They misapplied the tie rule, changed a previously supplied name and
invented equipment. These pilots were small and used one seed. They test
wording variation within eleven tasks, without establishing whether other
teacher methods would work.

Hold bulk generation with this recipe. The 48.7-second timing covers draft
wording only and cannot predict the cost of 200,000 verified conversations.
The previous multi-day estimate should be revisited after choosing a source
of task diversity. The recommended next experiment replaces half the
pilot scenarios with independently authored instruction tasks. Keep the
other half, replay data, update count and held-out families fixed. Record
licenses, provenance and exclusions before adding any external data.
An alternative using only the current sources needs genuinely new task
designs and independent answer verification. Do not repeat the same
57 formulations at scale. The full curriculum, retrieval and qualification
phases remain pending.

## Independently authored pilot

The [builder](../scripts/correction3/authored.py) pins repository revisions
and content hashes, saves dataset cards locally and records the source
revision, path, zero-based row, group and license on each replacement.
Keep the following attributions with the private experiment.

| Dataset and pinned card | Declared license | Records and adaptations |
| --- | --- | --- |
| [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k/blob/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/README.md) | CC BY-SA 3.0 | 108 classification, 108 brainstorming, 88 closed QA and 48 extraction. Join context and question when available. |
| [Stanford SQuAD, Rajpurkar et al.](https://huggingface.co/datasets/rajpurkar/squad/blob/7b6d24c440a36b6815f21b70d25016731768db1f/README.md) | CC BY-SA 4.0 | 352 distinct training articles. Join passage and question, request the annotated span and verify offsets. |
| [OpenAI GSM8K, Cobbe et al.](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/README.md) | MIT | 352 main training problems. Verify simple annotated arithmetic and require the final number alone. |

Dolly is distributed as one file. Only training shards were used for the
other two sources. The first reviews found stale claims and ambiguous
requests. Screening excludes time-sensitive phrases, benchmark signatures,
reserved family terms, duplicate source groups, excessive lengths and
sampled overlap with both validation streams. These lexical screens cannot
guarantee semantic separation. Arithmetic checks verify annotated equations,
not whether the authors interpreted each problem correctly. Subjective Dolly
responses remain reference examples rather than verified facts.

The local source reconstruction test checks all 1,056 replacements. The 4,032
replay records, 1,056 retained teacher scenarios and development data are
unchanged. Training still uses 768 updates, but the supervised token count
increases from 58,217 to 62,580. This tests the whole data substitution.
The pilot does not isolate the effect of authorship from task and length changes.

```bash
.venv/bin/python scripts/correction3/authored.py
.venv/bin/python -m pytest -q tests/unit/test_authored.py
bash scripts/correction3/pilot.sh authored
d=checkpoints/correction3/authored
.venv/bin/python -m keith_llm.sft.rank_pairs --ckpt "$d/best.pt" --out "$d/transfer/ranking.json"
```

## Phase 4 — limited curriculum test

The small diversity gain did not justify scaling to 200,000 records.
Use the [curriculum builder](../scripts/correction3/curriculum.py) for
an order-only test on the same 6,144 authored-mix records. Invert the
seeded training permutation to keep the trainer and random seed unchanged.
The first six stages use 800 records each. Emphasize general instructions,
reading, arithmetic, RPG tasks, conversations and finally creative writing.
Interleave earlier skills using distinct records and finish with 1,344
mixed examples. The creative stage includes only 130 creative records, so
its emphasis is weaker than the other stages. Measure response loss every
100 updates and at completion. Select by development loss, then evaluate
the best checkpoint on both benchmarks.

| Greedy measure | Direct | Teacher | Authored mix | Curriculum |
| --- | ---: | ---: | ---: | ---: |
| Best update | 768 | 768 | 768 | 768 |
| Development loss | 1.928922 | 1.928613 | 1.935288 | 2.078742 |
| Familiar answers | 173/224 | 177/224 | 170/224 | 171/224 |
| Unfamiliar answers | 10/240 | 10/240 | 12/240 | 14/240 |
| Both answers in pair | 0/120 | 0/120 | 0/120 | 0/120 |
| Preferred correct reference | 140/240 | 141/240 | 142/240 | 135/240 |
| Preferred both references | 22/120 | 25/120 | 25/120 | 22/120 |
| Release probes | 2/9 | 2/9 | 2/9 | 2/9 |

Against the teacher, the authored mix gained five and lost three unfamiliar
answers. It gained one and lost eight familiar answers. The curriculum's
14 matches all came from handoffs and routes. Neither intervention provided
reliable transfer. Both new models passed dice and actions under greedy
decoding. None of these small runs surpassed the earlier 350M v3 reference
on the primary transfer measures.

## Phase 5 — private retrieval pilot

Build an SQLite FTS5 index of the verified SFT training pool only. Resolve
system and edition via the explicit corpus label. For labels that combine
editions, pass a specific document ID with `--source`. There is no automatic
edition inference. Require a literal quote in a retrieved passage, with a
document ID, source and character offset, or abstain. Exact quotes establish
textual presence only. They can still be irrelevant or misleading.

Freeze 138 fill-in-the-blank questions across 28 labels, one per source group,
excluding extracts used by the earlier instruction builds. These questions
use passages previously available to pretraining. They measure lookup with
substantial lexical overlap. They do not establish open-ended factual
accuracy. Compare direct generation and retrieval with the same question
and token budget. For masked queries the returned value must reconstruct
the sentence in the cited passage. Include a different system label and an
invented search term as separate negative controls. The missing-term test
is a mechanical control. Report these scores separately from release probes.

```bash
.venv/bin/python scripts/correction3/curriculum.py
bash scripts/correction3/pilot.sh curriculum
d=checkpoints/correction3/curriculum
.venv/bin/python -m keith_llm.sft.rank_pairs --ckpt "$d/best.pt" --out "$d/transfer/ranking.json"
.venv/bin/python -m keith_llm.retrieval --build
.venv/bin/python scripts/correction3/retrieve.py --freeze
bash scripts/correction3/qualify.sh
.venv/bin/python scripts/correction3/review.py
```

### Retrieval and qualification results

| Measure | Authored mix | Curriculum |
| --- | ---: | ---: |
| Grouped validation loss | 2.8978 | 2.8971 |
| Greedy release probes | 2/9 | 2/9 |
| Best release probes across four settings | 3/9 | 3/9 |
| Correct without retrieval | 3/138 | 3/138 |
| Expected passage retrieved | 133/138 | 133/138 |
| Correct with retrieval | 38/138 | 12/138 |
| Correct with expected source ID | 36/138 | 10/138 |
| Abstentions on positive questions | 100/138 | 126/138 |
| Abstentions on wrong-system controls | 138/138 | 138/138 |
| Abstentions on missing-term controls | 138/138 | 138/138 |

The [independent source check](../scripts/correction3/verify_results.py)
verified all 50 returned citations against original documents and offsets.
Four used another source containing the same passage. The masked task is
easier to verify than free-form QA. Its strict support check also explains
why many answers were withheld. Negative controls measure the combined
retrieval and quote filter, not the unaided model's ability to abstain.

### Phase 6 — release blocked

All sampled settings passed dice, actions and recall but missed weapons
and overlap. Neither model meets the eight-probe minimum. No reserved test
evaluation or publication is justified. The local blind sheet at
`checkpoints/correction3/creative-review.csv` contains 48 randomized answers
from four pilots. Keep the key hidden during human scoring. Human quality
and independent factual and recall qualification remain open.

Do not expand this mix to the full training target on the strength of the
pilot. Retain the mixed arm for retrieval diagnostics. The next proposed
experiment is supervised evidence selection and abstention on separate
training sources, with independently worded open-ended evaluations and
a human-checked reference set. Keep standalone probes separate. A change
to a different pretrained foundation would require a new baseline and a
new project decision.

## Evidence selection and abstention pilot

Continue the mixed 352M checkpoint for at most one epoch at 1e-5, batch
four. Select the lowest validation loss every 250 steps with patience
four. Keep this experiment separate from the 200,000-example expansion.
Require improvement on supported extraction and unsupported questions,
and check for regression on standalone tasks before considering expansion.
Keep the original release gates and sealed corpus test unchanged.

Use Rajpurkar et al., [SQuAD 2.0 training split](https://huggingface.co/datasets/rajpurkar/squad_v2/blob/3ffb306f725f7d2ce8394bc1873b24868140c412/README.md)
(CC BY-SA 4.0). Adapt questions and paragraphs into quote and numbered
source prompts, adding unrelated paragraphs to some prompts. Reserve
separate article titles for validation and diagnostics, excluding the
mixed pilot's SQuAD titles from both. The RPG portion uses training
documents with verified offsets, including mismatched passages for
negative examples. A random mismatch may occasionally admit another
answer. Keep raw text and derived checkpoints private.

The first build had a repeated masked question across splits. Discard
that run and deduplicate normalized questions after masking. The corrected
set contains 18,006 training rows (11,029 supported, 4,929 unsupported,
2,048 replay), 591 validation rows and 313 diagnostic rows. Check source
groups including distractors and the frozen lookup set. Use the same
challenge questions for both checkpoints. Compare raw abstention with
rejection by the span checker. Count a citation as correct only with
the exact reference and expected passage. The 23 rephrased RPG questions
reuse lookup sources and still require human review. Compare the supplied
passage and live search separately. Literal quotes do not prove relevance.

From the repository root with the previous pilot and lookup index available,
run once into fresh output directories.

```bash
.venv/bin/python scripts/correction3/evidence.py
.venv/bin/python -m pytest -q tests/unit/test_evidence.py tests/unit/test_retrieval.py
bash scripts/correction3/evidence.sh
.venv/bin/python scripts/correction3/verify_results.py
```

Use `--cited` with `python -m keith_llm.retrieval` and the evidence
checkpoint to request a numbered source. The returned document ID and
character offset identify a matching span in the selected passage.

### Evidence pilot results, December 25 UTC

Training took 9 minutes and evaluation another 3 minutes. Best validation
loss was 0.395591 at update 4,500 of 4,502. The private checkpoint at
`checkpoints/correction3/evidence/best.pt` has SHA-256
`239438a5702543e15533b36972d38250ac01f8689e5f32db3263b72fd799945a`.

| Measure | Mixed | Evidence |
|---|---:|---:|
| Masked lookup with retrieval | 38/138 | 129/138 |
| Exact with expected lookup source | 36/138 | 119/138 |
| Masked lookup without retrieval | 3/138 | 0/138 |
| Answerable general questions, exact with citation | 0/157 | 10/157 |
| Unsupported general questions, explicit abstention | 0/156 | 135/156 |
| Rephrased RPG, supplied context, quote only | 7/22 | 14/22 |
| Rephrased RPG, supplied context, exact with citation | 0/22 | 13/22 |
| Rephrased RPG, live search, exact with citation | 0/23 | 3/23 |
| Familiar greedy | 170/224 | 172/224 |
| Unfamiliar greedy | 12/240 | 34/240 |
| Both members correct | 0/120 | 0/120 |
| Grouped validation loss | 2.8978 | 3.0612 |

The mixed checkpoint had no numbered citation training. On the older
single-passage general quote prompt, positive matches moved from 11 to
12 of 157. The evidence model explicitly abstained on 130 of 157
answerable questions and the checker accepted 13 unsupported answers.
One rephrased question lacked a supplied passage from the masked search.
Live search returned the expected document and quantity for only three.
The original lookup verifier checked 179 accepted spans across three arms.

Hold expansion and release. Greedy passed 2/9 probes and each sampled
setting passed 3/9, below 8/9. Next isolate search recall on human-checked
RPG questions and test answerable and unanswerable pairs using the same
passages to reduce false abstention before spending more training compute.

### Search and paired answerability diagnostics

No further training or release. Run from the repository root with the
private index and evidence checkpoint available.

```bash
umask 077
d=checkpoints/correction3/evidence
.venv/bin/python scripts/correction3/paired.py
.venv/bin/python scripts/correction3/recall.py
.venv/bin/python scripts/correction3/score_evidence.py --search-only --ckpt "$d/best.pt" --out "$d/search.json"
```

Of 102 eligible positive examples, retain one pair per distinct context
(94). Ask both questions against the identical passage without distractors,
using an annotated unsupported question from the same SQuAD training
paragraph. Count explicit abstentions before applying any parser.

| Prompt | Positive exact | False abstentions | Correct abstentions | Both correct |
|---|---:|---:|---:|---:|
| Numbered citation | 6 | 76 | 75 | 3 |
| Quote only | 6 | 73 | 69 | 3 |

Removing the citation requirement does little to distinguish answerable
questions. Retain these pairs as diagnostics. Do not train on them.

The 23 rephrased RPG questions are provisional. Require the original
sentence and document for search recall. Require the exact quantity and
document for end-to-end accuracy. Strict search requires all of up to
five rare terms. The experimental variant requires two of up to seven,
retaining system, source and unknown-term guards.

| Search | Sentence retrieved | Exact with source | Accepted |
|---|---:|---:|---:|
| Strict, four passages | 3 | 3 | 3 |
| Relaxed, first passage | 15 | 11 | 16 |
| Relaxed, four passages | 21 | 5 | 10 |

When deliberately querying a different system, the checker accepted
9/23 responses with one relaxed passage and 3/23 with four. This control
changes the requested scope. The index still enforces that scope.
Keep strict search as default. A literal match from a loosely related
passage can mislead, and adding distractors reduced exact citation scores.

Human review is pending in `data/correction3/review.csv`. Mark each
decision accept, revise or exclude. Check whether the question is
unambiguous given the system, the sentence supports the quantity,
and the expected span includes the necessary unit. Record corrections
in notes. Keep the frozen baseline intact. Re-score a separately versioned
reviewed set before deciding on another pilot. For a future pilot,
use matched answerable and unsupported questions from training groups
only, and evaluate against the unchanged pairs and wrong-system controls.

### Accepted answer set re-score

The user accepted all 23 answers in the local
`data/correction3/answers.csv`. Preserve those answers as provided in
`data/correction3/reviewed-v1.jsonl`. Its answer file SHA-256 is
`b09afa0027a0e05ae5f45a9273475dd655dcebf00c1fc7a08fa55f42878e89c1`,
and reviewed set SHA-256 is
`7281447f2ec7086fd0c3857e115058be6f886946f53e84a705eafb7613d5c071`.
The CSV was decoded as Windows-1252 because several apostrophes are
encoded in that charset.

Re-score using `scripts/correction3/score_reviewed.py`. The evidence
pilot exactly matched 6/23 expected answers with the supplied passages
and attached the expected source for those 6. With live retrieval it
matched 5/23 expected answers, but only 2/23 included the expected source.
The authored baseline abstained on all 23 questions in both conditions.
These measures use the accepted answer text exactly, including
explanatory answers.

Do not train against this set yet. Some accepted answers contradict the
cited passage and quantity. This means optimizing the model against them
could teach unsupported claims. The re-score is complete, but the next
training-data step needs a decision on which source should define the
ground truth when an accepted answer and its cited passage disagree.

### Source-defined ground truth and reviewed-v2 re-score

The user resolved the ground-truth question. Use the cited passage and
quantity. Keep the accepted free-text answer in
`data/correction3/reviewed-v2.jsonl` as an audit field and use the
verified frozen quantity as `expected`. The original 23 accepted answers
are retained without modification. Six matched the source quantity as
written. The other 17 remain accepted user responses, but are not the
answer key for this source-grounded evaluation.

Source IDs, systems, sentences, and quantities were checked against the
frozen lookup records. The source-grounded set SHA-256 is
`a24feb6b7b5333d0306fc477f86566f88e9c70a5e8ca37b3101ef0c625873219`.
Re-score both checkpoints with:

```bash
.venv/bin/python scripts/correction3/score_reviewed.py \
  --ckpt checkpoints/correction3/evidence/best.pt \
  --out checkpoints/correction3/evidence/reviewed-v2.json
.venv/bin/python scripts/correction3/score_reviewed.py \
  --ckpt checkpoints/correction3/authored/best.pt \
  --out checkpoints/correction3/authored/reviewed-v2.json
```

| Checkpoint and evidence | Exact answer | Exact answer and source |
|---|---:|---:|
| Evidence, supplied passage | 23/23 | 23/23 |
| Evidence, live search | 10/23 | 7/23 |
| Authored, supplied passage | 0/23 | 0/23 |
| Authored, live search | 0/23 | 0/23 |

The gap points to search as the immediate bottleneck on this small
accepted set. The paired diagnostic remains poor, so do not start another
answerability training run from these 23 rows. The next bounded experiment
can focus on retrieval ranking and query coverage, with the 94 unchanged
answerable/unsupported pairs and wrong-system controls as regression
tests. Keep strict system scoping and require source-verified answers.

### Sentence ranking and matched question pilot

Use the cited quantity as recorded, including dice expressions that omit
units. All 23 reference sentences occur in their original training documents.
An earlier candidate lookup retained only one sentence per document and
incorrectly flagged mismatches. Six sentences also appear in other documents
within the same system. Preserve the expected document ID for strict scoring.
Record duplicates separately to explain differences between quantity and
citation scores. Keep the reviewed rows out of training.

For quantity questions, retrieve up to twenty candidates using relaxed
search within the requested system and optional document. Score individual
sentences containing digits by the sum of inverse frequency weights of
matching terms. Require at least three terms and 40% of the query weight.
Pass only the highest scoring sentence to the citation model. This is
available with `--ranked-quantity --cited` in `keith_llm.retrieval`.
The default search stays strict. The experiment changes context length
as well as ranking, so it cannot isolate the effect of ranking alone.

With the evidence checkpoint, four relaxed passages yielded 7/23 exact
answers with the expected document. Sentence ranking yielded 16/23.
The three other accepted answers each had the correct quantity in a
different document containing the same sentence. Wrong-system responses
fell from five to one. All returned offsets were checked against the
original documents. The 23 questions have been used in development.
These scores do not establish performance on independent questions.

To address false abstention, pair 1,024 previously used training positives
with fresh annotated unsupported questions from the same paragraphs in
the pinned SQuAD 2.0 training shard. Add 256 general replay examples
and 256 supported RPG examples. Keep the 591 validation rows unchanged.
Continue from the evidence checkpoint for one epoch at 5e-6, batch four,
selecting by validation loss every 160 updates. The 640 updates took
58 seconds. Update 320 had the lowest loss at 0.400630, above the
parent's 0.395591. Check all 94 original paired question IDs and both
prompts before comparing. Keep the corpus test sealed.

Run from the repository root with private inputs and fresh pilot output
directories. The answer importer verifies existing versioned files.

```bash
umask 077
.venv/bin/python scripts/correction3/apply_answers.py
.venv/bin/python scripts/correction3/audit_reviewed.py
.venv/bin/python scripts/correction3/ranking.py checkpoints/correction3/evidence
.venv/bin/python scripts/correction3/matched.py
bash scripts/correction3/matched.sh
```

### Matched pilot decision

Private checkpoint `checkpoints/correction3/matched/best.pt` has SHA-256
`5ebef3b60a64b2cc3806e3023b8aad484e922155fd46e9aaa0ffd7af2a795727`.
The launch script pins the parent, training set and validation set.

| Measure | Evidence parent | Matched pilot |
|---|---:|---:|
| Cited pairs both correct | 3/94 | 0/94 |
| Cited false abstentions | 76/94 | 79/94 |
| Cited correct abstentions | 75/94 | 78/94 |
| Quote pairs both correct | 3/94 | 2/94 |
| Supplied RPG sentence correct | 23/23 | 19/23 |
| Four passages correct with expected source | 7/23 | 5/23 |
| Ranked sentence correct with expected source | 16/23 | 13/23 |
| Ranked wrong-system answers accepted | 1/23 | 2/23 |
| Grouped validation loss | 3.0612 | 3.0658 |
| Greedy release probes passed | 2/9 | 3/9 |

Retain the evidence parent for retrieval experiments. The matched pilot
increased abstention on both kinds of questions. Its extra greedy probe
pass leaves it below the required eight, with weapons, recall and overlap
still failing. Do not expand this recipe.

Each sampled setting passed 4/9. Greedy matched 171/224 familiar questions
and 31/240 unfamiliar questions with 1/120 complete pairs. The evidence
parent had 172, 34 and zero respectively. On the general challenge,
exact cited positives fell from 10/157 to 3/157. Explicit abstentions on
unsupported questions rose from 135/156 to 136/156.

The next project decision is whether to benchmark a separately pretrained
instruction model as a potential replacement foundation. Recommend a
local comparison on the same probes, paired questions and retrieval
controls before investing in more training. If training from scratch
remains essential, retain Keith and plan a new pretraining experiment
with independent data and an explicit compute budget.

## Option A — local pretrained instruction model comparison

Benchmark the installed Mistral 7.2B Q4_K_M model in Ollama 0.32.13.
The local tag is `mistral:latest` with manifest digest
`6577803aa9a036369e481d648a2baebb381ebc6e897f2bb9a766a2aa7bfbc1cf`.
Ollama reported 5.0 GB resident on the GPU with a 4,096-token context.
Use the native chat template, no added system message, and the existing
Keith decoding settings and response limits. Use all four settings for
the nine release probes and greedy decoding for the other comparisons.
Model tokenizers, prompt wrappers and sampling implementations differ.
Scores measure the local systems as configured. Pretraining overlap with
public comprehension examples is unknown.

The runners check the model digest and frozen input identities. They use
the same graders, paired question IDs, citation filter, wrong-system
controls and offset verification. Exact scoring retains explanatory
text. Save raw responses locally in `checkpoints/correction3/mistral-v1`.
The runners skip completed reports, so use a fresh output directory for
an independent repeat.

```bash
umask 077
.venv/bin/python scripts/correction3/foundation.py
.venv/bin/python scripts/correction3/foundation_grounding.py
```

The first run gave verbose explanations on tasks graded by exact match.
In a second exploratory run, prepend one fixed instruction requesting
a minimal response in the specified format, including required citations
and fallback wording. Apply the same prefix to every current user prompt,
including creative and paraphrase tasks. This may hurt open-ended tasks.
Use the original graders throughout. The prefix was chosen after observing
the first results, so validate it on fresh prompts before deployment.

```bash
KEITH_CONCISE=1 .venv/bin/python scripts/correction3/foundation.py
KEITH_CONCISE=1 .venv/bin/python scripts/correction3/foundation_grounding.py
```

Mistral with the prefix scored 24/40 on intervals, 33/40 on exceptions,
27/40 on handoffs, 35/40 on aliases, 40/40 on routes and 38/40 on
reserved seats. The prefix improved exact format compliance from 0/240
to 221/240. Exact match mixes reasoning and formatting. For example,
the original model sometimes explained a correct yes or no answer and
received no credit. It also made arithmetic errors. All eight combinations
of prompt and decoding setting missed the required weapons probe.

| Measure | Keith evidence | Mistral | Mistral concise |
|---|---:|---:|---:|
| Best release probes | 3/9 | 5/9 | 6/9 |
| Familiar exact | 172/224 | 7/224 | 84/224 |
| Unfamiliar exact | 34/240 | 0/240 | 197/240 |
| Complete transfer pairs | 0/120 | 0/120 | 84/120 |
| Supplied RPG sentence with source | 23/23 | 1/23 | 9/23 |
| Four passages with source | 7/23 | 0/23 | 4/23 |
| Ranked sentence with source | 16/23 | 1/23 | 7/23 |
| Ranked wrong-system accepted | 1/23 | 0/23 | 1/23 |
| Cited positive exact | 6/94 | 4/94 | 31/94 |
| Cited unsupported exact fallback | 75/94 | 0/94 | 0/94 |
| Cited pairs both correct | 3/94 | 0/94 | 0/94 |

The exact fallback count understates some abstention behavior. The phrase
“insufficient evidence” occurred in 41/94 unsupported cited responses
without the prefix and 18/94 with it, including replies that appended a
citation. Treat this as a wording diagnostic only. The original Mistral
model also produced almost no accepted ranked answers, making its zero
wrong-system acceptances weak evidence of reliability.

Keep Keith as the retrieval baseline. The concise candidate clears the
proposed transfer and complete-pair targets but falls short on familiar
tasks, citations and release probes. Do not replace or publish Keith on
these results. The next architecture decision is whether to evaluate a
two-model system. A bounded comparison could use Mistral for general
instructions and Keith for source extraction. Route using the user prompt
alone and count routing errors on an independent mixed set. Include
latency and GPU memory in the comparison. Keep the release gate unchanged.

## Hybrid implementation

The [local hybrid pilot](hybrid.md) implements deterministic routing,
a unified loopback API, Keith citation checks and a trained Mistral
adapter. On the same NF4 foundation the adapter improved familiar exact
answers from 58 to 146 of 224 and unfamiliar answers from 194 to 212 of
240. The release gate remains closed at 6/9, including a missed weapons
probe. No sealed corpus test was used.
