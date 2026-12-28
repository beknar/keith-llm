# Correction 4 — hybrid instruction following and source accuracy

## Baseline and scope

Keep the original 512-row adapter, the 350M evidence reader, protected data
splits and the release thresholds from [Correction 3](correction3.md).
The original assistant stays on loopback port 8765 during the pilot.
Use separate private files for the new adapter and results. Keep corpus
test documents sealed. Retain all release probes as diagnostics and exclude
them from training. Because development decisions use known weaknesses
in those probes, passing the probes alone cannot establish readiness.

## Error audit

Of 78 missed familiar answers, 38 requested a quantity with its unit
and 12 requested a dice expression from supplied text. Other misses
included arithmetic, ordered lists and constrained answers. The first
adapter's training mix omitted passage extraction. A direct extraction
path now copies a single unambiguous supported quantity or dice expression
when requested and returns its character offset in the prompt. A separate
rule compares explicit percentile thresholds to one roll. Unknown or
modified checks continue through the model. Report model-only extraction
alongside end-to-end performance.

## Source coverage

Index the verified training copies of the 2014 Monster Manual and SRD
5.1 for fifth edition. Use bounded creature blocks, weapon headings,
spell casting times and ranges, and equipment costs and damage. A field
answer contains the source document ID and character offsets for each
quoted value. These spans are local evidence. A field check cannot
establish the meaning of every question. The index covers 803 subjects.
Other systems use the existing scoped passage reader.

Compare against a separate parser of the original bestiary's attack
descriptions. It checks 104 weapon lists and 446 HP and armor values each.
Results were 104/104, 445/446 and 445/446. The cleaned index lacks the
Flesh Golem entry. This audit overlaps the source books and uses template
questions. It does not qualify independent factual accuracy. All indexed
field spans were checked against the underlying training documents.
The prior cleaned corpus retains some attack headings without the attack
descriptions, which is why a search for the word weapons could miss them.

## Expanded adapter

Train a fresh rank-eight adapter on the pinned local NF4 foundation from
[the hybrid pilot](hybrid.md). Use one pass, learning rate 0.00003,
microbatch two, four accumulation steps and 640 optimizer updates.
The existing balanced training source digest is checked before sampling.
Exclude the development, benchmark and lookup groups. Apply the existing
reserved content filter, deduplicate tasks with their histories, reject
truncation and train only on the last response.

| Training examples | Rows |
|---|---:|
| Reading and extraction | 1,280 |
| Dice and arithmetic | 768 |
| Rules | 768 |
| Equipment | 640 |
| Conversation | 512 |
| General | 512 |
| Creative | 256 |
| New percentile comparisons | 384 |
| Total | 5,120 |

The pilot changes both the training mix and routing. Compare the complete
systems. The short creative path asks for a complete paragraph within
35 words for brief requests. Score the original frozen tasks, paired
consistency, release probes, 40 synthetic rename checks, reviewed source
questions and wrong-system controls. Prepare a blind writing review
with 12 answers per system.

## Run locally

Run once from the repository root with the private prerequisites described
in the hybrid guide. The field index, adapter and evaluation directories
are versioned and should be created only for a fresh run.

```bash
bash scripts/hybrid/run.sh fields
bash scripts/hybrid/run.sh audit
bash scripts/hybrid/run.sh expand
bash scripts/hybrid/run.sh qualify
```

The local candidate can be served separately with
`bash scripts/hybrid/run.sh preview` on port 8766. It uses the same
JSON request format as the original API.

## Qualification results

Adapter SHA-256 is
`1df4895474d363c1badaa11b40b24570dbddda80d9c2681c28b53550d9547124`.
Training took about seven minutes with 5.15 GiB peak reserved PyTorch
memory. The original assistant was resident concurrently. The private
candidate lives in `checkpoints/hybrid/adapter-v2` and its evaluation
files in `checkpoints/hybrid/expanded-v2`.

| Metric | First adapter hybrid | Correction 4 hybrid |
|---|---:|---:|
| Familiar exact | 146/224 | 216/224 |
| Unfamiliar exact | 212/240 | 221/240 |
| Both transfer answers correct | 92/120 | 101/120 |
| Greedy probes | 6/9 | 8/9 |
| Synthetic rename recall | — | 40/40 |
| Reviewed quantity with expected document | 16/23 | 16/23 |
| Development quantity with expected document | 7/12 | 9/12 |

All four mandatory probes passed. The adventure answer mentioned the
tower before the key and changed what the key opened. Two release
answers came from deterministic processing of a percentile constraint
and indexed weapon names. The end-to-end score includes 138/138 direct
copies. On those same prompts the adapter alone scored 137/138.
Rename recall uses ten names and four object types, so this narrow
result cannot establish general conversational reliability.

After the first qualification pass, the reader began rejecting partial
or malformed quantity spans and expanding verified subspans to include
the complete unit or dice modifier. It also rejects ambiguous shape
changes in the field index. The lookup rows above use this final pass.
Recheck with `bash scripts/hybrid/run.sh controls`. All accepted offsets
were independently matched to source documents. The reviewed set had
19/23 exact quantities and the development sample had 10/12. Some
answers cite another document with the same value. The strict counts
retain the original document requirement. The reader accepted 0/23
reviewed and 3/12 development wrong-system requests. It searched the
requested system but returned unrelated passages in those three cases.
Do not expand these small samples into a claim of 90% factual accuracy.

## Human review and release decision

Keep the original service running. Neither the candidate nor its source
index is approved for release. The factual target remains unmet.
The completed review covers 24 anonymized answers to 12 creative prompts in `checkpoints/hybrid/expanded-v2/writing.csv`.
Save a completed copy as `writing-reviewed.csv` alongside it. Keep the
ID, prompt and answer intact. For each response score the goal, risky
choice and consequence 0 for absent or 1 for present. Score coherence
and originality 0 for weak, 1 for adequate or 2 for strong. Mark the
overall approval yes or no and optionally add notes. Do not consult the
key before scoring. Summarize with the following command.

```bash
.venv/bin/python scripts/hybrid/writing_review.py checkpoints/hybrid/expanded-v2/writing-reviewed.csv
```

### Completed human review

The completed sheet contained all 24 unique IDs, valid ratings and the
original prompt and response text. The reviewer approved every response.
Correction 4 scored higher on every matched prompt.

| Measure | First adapter | Correction 4 |
|---|---:|---:|
| Approved | 12/12 | 12/12 |
| Mean points | 2.00/7 | 4.17/7 |
| Clear goal | 12/12 | 12/12 |
| Risky choice | 0/12 | 7/12 |
| Consequence | 0/12 | 12/12 |
| Coherence points | 12/24 | 12/24 |
| Originality points | 0/24 | 7/24 |

The largest improvement was supplying a consequence. Five new responses
still lacked a risky choice. All responses received one of two coherence
points. The next creative comparison should focus on two distinct actions
with different costs, a consistent causal sequence and a twist specific
to the setting. These ratings compare complete systems, including prompt
and routing changes. They do not isolate the adapter.

### Expanded citation check

The controls runner now includes 20 newly phrased questions from other
frozen lookup records. These questions were selected from readable
sentences and have not received independent human review. They are
diagnostics from the training index. The corpus test remains sealed.

| Question set | Exact quantity | Exact quantity and document | Answers accepted under wrong system |
|---|---:|---:|---:|
| Reviewed | 19/23 | 16/23 | 0/23 |
| Development | 10/12 | 9/12 | 3/12 |
| Additional | 17/20 | 13/20 | 1/20 |
| Total | 46/55 | 38/55 | 4/55 |

Of the eight correct quantities with a different document, six had the
identical full reference sentence aligned at the cited answer offset
in the requested system. Two matched only the quantity. Keep strict
scoring until the citation policy is resolved. Awarding credit for the
six duplicates would yield 44/55, still below 90%. Hold release.

## Approved citation policy

Credit an exact answer from the original document or a verified alternate
in the same system and edition with the identical full reference sentence
at the quoted answer offset. Require a known edition for alternates.
Use explicit edition metadata when present, then recognized source paths,
edition-specific system tags and version evidence in the source text.
The scorer checks the training manifest, file digest, document identity,
system scope and literal answer offsets. Retain the strict document score
and alternate credit separately. Never use the reference answer to select
a live passage.

Run `.venv/bin/python scripts/hybrid/citations.py` to regrade the saved
55-question baseline. Of the six identical passages in other documents,
five qualified. The Shadowrun pair lacked confirmation of a shared edition.
The corrected baseline is 43/55 (78.2%), including 38 original documents.
The earlier 80% estimate assumed that all six qualified. Exact quantities
were unchanged at 46/55. Four wrong-system controls returned an answer.

A trial ranking 100 candidates with inflection matching and variable
thresholds scored 44/55 but returned eight wrong-system answers. Retain
the original 20-candidate ranking. The controls runner saves new results
separately and calls the same citation scorer for each comparison.

Routing depth and height questions through quantity lookup also reached
44/55, with five wrong-system answers. Neither trial improved recall
without increasing false answers, so both changes were reverted.
The retained candidate scores 19/23 reviewed, 9/12 development and 15/20
additional questions. Factual qualification remains below 90%.

## Sentence retrieval experiment

The optional sentence index contains 917,812 quantity-bearing sentences
from 13,497 verified training documents. It occupies 287 MiB locally.
The builder checks the training file digest, document hashes and group
assignments. No sealed test material or benchmark labels enter the index.
Search uses Porter stemming, weighted term coverage and the existing
passage ranker to resolve ties. It declines conflicting top quantities.
Answers quote one literal value and its document offset. This path bypasses
the neural reader for quantity requests. The original service is unchanged.

The first sentence trial scored 44/55 with seven wrong-system answers.
After refining selection on those questions, freeze the candidate for
a separate comparison on 20 previously unused lookup rows. These are
assistant-authored paraphrases from the same pool, without human review.
The holdout question file was hashed before evaluation. Treat these
results as diagnostics. Preserve the sealed corpus test.

| Search | Cited on 55 | Wrong-system answers on 55 | Cited on 20 | Wrong-system answers on 20 |
|---|---:|---:|---:|---:|
| Existing reader | 43 | 4 | 14 | 2 |
| Sentence candidate | 50 | 1 | 16 | 1 |
| Sentence search given reference document | 53 | 0 | 19 | 0 |

The candidate scored 22/23 reviewed, 10/12 development and 18/20 additional
questions. It quoted 52/55 correct quantities, with 46 original citations
and four qualifying alternates. On the holdout, 18 quantities were exact,
15 had the original citation and one had a qualifying alternate. The
initial holdout comparison was 13 versus 15. Both gained one after the
edition parser recognized explicit Star Wars Saga Edition titles on
identical passages. This was a post-evaluation metadata correction.
A shared setting alone still earns no credit. Two holdout questions
received abstentions, one cited different wording, and one had no
confirmed edition for the duplicate. A wrong-system monocle question
still received an answer.

The last row supplies the original document ID directly to the search
function. Wrong-system requests with that ID fail by construction.
Exclude this row from qualification. Neither the user-facing API nor
the ordinary evaluation receives reference IDs.

Build once, then compare locally with the following commands.

```bash
bash scripts/hybrid/run.sh quantities
bash scripts/hybrid/run.sh controls --sentences
bash scripts/hybrid/run.sh controls --holdout
bash scripts/hybrid/run.sh controls --sentences --holdout
bash scripts/hybrid/run.sh controls --sentences --given-source
bash scripts/hybrid/run.sh controls --sentences --given-source --holdout
```

Use `bash scripts/hybrid/run.sh preview --sentences` for a local candidate
on port 8766. Keep the default service on 8765. No retraining or promotion
took place in this experiment.

### Decision before changing the lookup interaction

The holdout reached 80%, below the 90% factual target. Keep release on
hold. Decide whether Keith may ask which book or edition applies when
multiple sources plausibly answer a question. The recommended approach
is to accept an optional source, ask only when ambiguous, and abstain if
the user cannot resolve the conflict. The alternative is to keep lookup
single-turn and abstain on unresolved ambiguity. For either choice, freeze
new human-reviewed questions and score first responses separately from
any user-assisted answers. Retain the existing citation and release rules.

## Option A implemented in the local preview

The user selected optional source selection and clarification. See
[the chat guide](hybrid.md#source-choices-in-the-correction-4-preview).
Tied quantity candidates trigger a menu unless their full sentences and
known editions agree. The edition check uses book titles and system tags
at runtime. The scorer can also inspect full text and document metadata.
A single book with conflicting tied quantities still yields an abstention.
The local API smoke test confirmed agreement between a direct title and
a numbered follow-up. The live service remains unchanged.

| Evaluation | Correct first answers | Asked for a source | Correct after simulated choices | Wrong-system answers | Wrong-system prompts |
|---|---:|---:|---:|---:|---:|
| Development collection | 44/55 | 10 | 52/55 | 1 | 4 |
| Earlier holdout | 15/20 | 4 | 19/20 | 1 | 1 |

Run the controls with `--sentences`, optionally adding `--holdout`.
Repeat with `--followup` to simulate selecting the original document only
when offered. Otherwise the simulation replies that it is unsure.
These results use reference-informed replies. They cannot establish
unassisted accuracy or predict whether users can identify the right book.
First answers remain below 90%. Keep release on hold.

### Independent review required

The private file `checkpoints/hybrid/expanded-v2/question-review.csv` contains
20 new questions prepared before candidate evaluation. For each row mark
`approve` as `yes` if the question is understandable for the named book
and the passage supports the exact quantity. Mark `no` for ambiguous
wording, faulty extraction or unsupported answers. Use `notes` optionally.
Keep other fields unchanged. This review checks question validity before
seeing any predictions. Retain every approved question and report exclusions.
Score the first answer and simulated follow-up separately under the
existing citation policy. Clarifications receive no first-answer credit.

```bash
bash scripts/hybrid/run.sh controls --sentences --reviewed
bash scripts/hybrid/run.sh controls --sentences --reviewed --followup
```

### First reviewed batch and retrieval corrections

The completed private sheet `question-review-answers.csv` has SHA-256
`d41e1f24e0dbdf49af1f726b128aa406c08e61bc062f50afc2f90273fe07bded`.
All 20 questions were approved. All source fields matched the frozen
inputs and no rows were excluded. The original blank template is intact.

| Initial evaluation on approved questions | Correct first answers | Source prompts | Correct after simulated replies | Wrong-system answers |
|---|---:|---:|---:|---:|
| Existing passage lookup | 14/20 | 0 | — | 2 |
| Sentence lookup with source choices | 12/20 | 5 | 16/20 | 1 |

The scorer initially stopped on an uncited general response to a scoped
distance question involving multiplication. It now records an uncited miss,
counts the corresponding wrong-system answer, and still checks every
returned document and offset. The initial reports used the saved outputs.
No credit was awarded for the routing error.

Subsequent changes used the observed misses. Keep these results separate
from the initial qualification. Scoped multiplier questions with no
numeric operands now search for an explicit multiplication expression.
Spare menu slots can include books within 0.02 of the leading coverage
score. A unique duration with matching time units or five shared terms
with two independent phrases can support a lower-confidence lookup.
Overlapping pairs from a single three-word phrase caused an additional
wrong-system answer in the first trial. Require disjoint word pairs and
retain explicit compass directions. The updated reports have a `-v3`
suffix and remain private.

| Post-correction diagnostic | Correct first answers | Prompts | Correct after simulated choices | Wrong-system answers |
|---|---:|---:|---:|---:|
| Development collection | 44/55 | 10 | 52/55 | 0 |
| Earlier holdout | 15/20 | 4 | 19/20 | 1 |
| First approved batch | 15/20 | 5 | 20/20 | 0 |
| Combined | 74/95 | 19 | 91/95 | 1 |

The simulator knows the requested document. Its 95.8% result cannot
replace the first-answer score of 77.9%. Keep the 90% target unchanged
and hold release. No model or server was replaced.

### Second review

The private sheet `checkpoints/hybrid/expanded-v2/question-review-2.csv`
contains 20 previously unused rows from the same lookup pool. The candidate
has not been scored on them. Use the same review criteria and save as
`question-review-2-answers.csv` beside the template. Run the two evaluations
after validation. Keep first answers, clarifications, wrong-system responses
and reference-assisted results separate.

```bash
bash scripts/hybrid/run.sh controls --sentences --reviewed 2
bash scripts/hybrid/run.sh controls --sentences --reviewed 2 --followup
```

### Second review results

All 20 rows in `question-review-2-answers.csv` were approved. The validator
confirmed the frozen fields and unique row IDs. No rows were excluded.
The completed sheet's SHA-256 is
`1a6c0bf049e64894681ab6b76bfef8e95f0fa35902aa8adb1ccc06ecc28170f4`.
Both evaluations used the unchanged v3 candidate. Keep this batch separate
from the 95 previously examined questions.

| Second batch evaluation | Cited answers | Source prompts on first turn | Wrong-system answers |
|---|---:|---:|---:|
| Existing passage reader | 13/20 | 0 | 1 |
| Sentence candidate on first turn | 9/20 | 8 | 2 |
| After simulated replies | 16/20 | 8 | 2 |
| Exact book title supplied initially | 17/20 | 0 | 0 |

All credited answers cited the original document. Three first turns
abstained. Each of the eight menus included the requested book. Selecting
it yielded seven more correct answers and one abstention. No model changes
or training followed the second review. First-answer accuracy is 45%,
below both the reader baseline and the 90% target. Hold release.

Run the additional title diagnostic with
`bash scripts/hybrid/run.sh controls --sentences --reviewed 2 --book-title`.
This uses the reference book's filename-derived title through the chat
interface. It recovered row 37. Rows 80 and 119 had relevant sentences
below the confidence threshold. Row 97 had conflicting breath weapon
cooldowns within the same book. A book choice alone cannot identify the
intended ability. Supplying a title also makes wrong-system rejection
easier. Do not substitute this diagnostic for unassisted performance.

### Decision on negative controls

Both wrong-system answers came from documents in the system requested
by the control. Row 72 matched the duration of a different transformation
with different end conditions. Retain that failure. Row 89 has the same
reach and adjacent-target restriction in the d20 Modern reference and
in the fifth-edition book *Beyond Damage Dice*. The question omits the
weapon identity. The current metric counts any answer in the alternate
system as a failure, including a separately supported rule.

Recommended policy for future evaluation is to keep reporting that raw
count and separately grade whether a human-reviewed alternate passage
actually answers the question. Keep unverified cases as failures.
Preserve positive citation requirements, previous reports and the
first-answer gate. The alternative is to require abstention on every
alternate-system question, including independently supported matches.

### Approved cross-system policy

Option A was selected. An answer in the alternate system is supported only
when its passage has been independently reviewed for that question.
The scorer verifies corpus membership, document content hash, system,
literal answer and character offset. It then matches the question hash,
reference index, system, document ID, offset and answer against
`scripts/hybrid/cross_system_reviews.json`. Review decisions are used only
in evaluation. The runtime does not consult them. Missing approvals and
uncited answers count as unsupported. Keep abstentions and clarification
requests separate.

The historical field `wrong_accepted` still counts all answers on these
controls. Its two components are `cross_system_supported` and
`cross_system_unsupported`. Each report records the review file digest.
Original-system accuracy and its 90% threshold remain unchanged.

The v4 policy reruns reproduced every answer and positive citation grade
from v3 on the second batch, its simulated follow-up, the passage baseline
and the previous holdout. Of two second-batch control answers, row 89
qualified because the tijino poleaxe rule in *Beyond Damage Dice* supports
both reach and the adjacent-target restriction. Row 72 remained unsupported
because the smoke dragon transformation has different ending conditions.
The earlier holdout's row 95 also remained unsupported because the cited
damage die is unrelated to the requested activation roll.

### Additional evidence checks

The sentence candidate now requires a matching content word for an
explicit exception introduced by "unless" when one is available.
For questions asking which die to roll it checks for a roll instruction
preceding a dice expression. The first trial still allowed an unrelated
roll mentioned after the damage. The v6 trial tightened the ordering.
These are lexical checks. They do not establish semantic equivalence.
Keep the v3–v5 reports for comparison. These questions now inform
development and cannot serve as fresh release qualification.

Across 115 development questions v6 preserved all positive first answers
and simulated follow-ups. First-turn credit was 83/115 (72.2%).
Simulated selection of the original book reached 107/115 (93.0%).
One alternate-system answer remained, verified on row 89. Unsupported
answers dropped from two to zero. Five controls produced clarification
requests. No training, release or change to the live service occurred.

### Decision on agreement among books

The 27 first-turn source menus were identical between v3 and v6.
A diagnostic queried each displayed book separately by document ID.
On 19 menus all displayed books returned the same quantity ignoring
letter case. Five menus returned conflicting values and three included
at least one abstention. All 19 unanimous menus included the original
citation in the simulated follow-up. Agreement on a number alone does
not establish agreement on the rule, and the menu is capped at six.

Recommended next experiment is to answer directly with multiple citations
only when all plausible books agree on the quantity and applicable rule.
Ask for clarification on divergent conditions, missing evidence or an
incomplete candidate list. Verify every citation and retain the existing
reference requirements. Even converting all 19 menus to valid direct
answers would reach 102/115 (88.7%), below the 104 required. The other
option is to retain a book prompt whenever the current ranking detects
source ambiguity. Await a decision before changing this interaction.

### Option A implemented for agreement across books

The v7 preview checks tied books before asking the user. It runs a second
search for every competitive sentence within 0.02 of the leading coverage
score, including passages beyond the initial 80. The search selects enough
query stems that matches missing all of them cannot reach the cutoff.
It declines automatic agreement if the second search exceeds 4,000 rows,
a book is missing, more than six books compete, any passage is ineligible,
or a book cannot independently support its quote. It requires identical
literal quantities and full sentence agreement after normalizing case,
whitespace, curly apostrophes and nonbreaking hyphens. This conservative
comparison can miss valid paraphrases. The surrounding chapter may also
contain conditions outside the indexed sentence.

For each source the evaluator verifies document identity, system, title,
sentence bounds, sentence hash, quoted quantity and offset. A positive
answer needs an original citation or a qualifying same-edition alternate
among the verified citations. Alternate-system approvals must cover every
cited document. No reference data enters runtime selection.

| Development batch | Correct first answers | Correct after simulated selection | Menus | Multi-source answers |
|---|---:|---:|---:|---:|
| Initial 55 | 47 | 52 | 7 | 8 |
| Earlier holdout | 16 | 19 | 3 | 2 |
| First review | 17 | 20 | 3 | 2 |
| Second review | 12 | 16 | 5 | 3 |
| Total | 92 | 107 | 18 | 15 |

First answers improved from 83/115 to 92/115 (80%). Nine prompts were
resolved and six existing answers gained additional citations. The
simulated result remained 107/115. The alternate-system tests retained
one approved answer, five prompts and zero unsupported answers.
The 90% first-answer gate requires 104/115 on this sample. These runs
reuse development questions and cannot qualify release. No live service
or model weights changed.

### Review of wording differences

The private file `checkpoints/hybrid/expanded-v2/rule-review.csv` was
prepared with `.venv/bin/python scripts/hybrid/rule_review.py`.
Seven menus have complete candidate sets and the same quantity with
different rule wording. For each row, mark `same_rule` as `yes` only
if every passage supports the question under the same conditions.
Use `no` for different restrictions, incomplete evidence or uncertain
text. Add optional `notes` and save as `rule-review-answers.csv`.
These are review labels for assessing paraphrases. They do not grant
automatic benchmark credit or change runtime answers.

### Completed wording review and v8 results

All seven rows in the private `rule-review-answers.csv` were marked yes.
The sheet matched the original template and regenerated passages.
The answer file SHA-256 is
`b7c4dfc0daceb0d1713e4acc169e7f4b039977e3cfe287c400afa10448bc97c6`.
Run `umask 077` and `.venv/bin/python scripts/hybrid/rule_review.py --validate`
to check the frozen template and write the private review summary.
Duplicate, missing or modified inputs and invalid decisions are rejected.

The v8 candidate recognizes certain present and future tense variations
before a quantity. It also handles a preceding qualitative glossary
definition with a different subject. The existing raw sentence hashes,
document and offset checks still apply. The live lookup code reads no
review decisions or benchmark answers. This is a limited grammatical
comparison. The seven approvals include no negative examples and cannot
establish its false-positive rate.

Rows 20 and 109 moved from book prompts to direct, cited answers.
Rows 39, 50, 84, 85 and 132 still need a source choice because of
interleaved text, extra narrative, different terminology or broader
paraphrasing. These remain valid human approvals. Giving the assistant
the answer based on the review ID would compromise the evaluation.

| Development batch | First answers | After simulated choice |
|---|---:|---:|
| Initial collection | 48/55 | 52/55 |
| Earlier holdout | 16/20 | 19/20 |
| First review | 18/20 | 20/20 |
| Second review | 12/20 | 16/20 |
| Total | 94/115 | 107/115 |

Seventeen first answers cite multiple books. Sixteen requests still
prompt for a source. All control responses matched v7, including the
one approved alternate and zero unsupported answers. The first-answer
score rose to 81.7%. Even resolving all five remaining approved cases
would give 99/115, below the 104 required. Keep release on hold.

### Decision on source preferences

The current stateless API accepts one exact source per question.
For games with established book lists, consider allowing the caller to
supply a preferred book list per request. Use only explicitly selected
books within the game system, retain clarification for disagreement
within the list, and abstain on missing evidence. Measure that mode
separately from unassisted lookup. No test-derived defaults or changes
to the first-answer gate. The alternative is to keep scope unchanged
and prioritize broader document cleanup and paraphrase matching.

### Campaign preferences implemented

Option A is available in the local preview. See [campaign book lists](hybrid.md#campaign-book-lists)
for the per-request `books` field. Each selected document is resolved
within the game system. A second consensus search stays inside the same
set. Explicit sources and clarifications cannot expand a supplied list.
No campaign settings were inferred from benchmark answers or saved as
server defaults.

The v9 unassisted runs reproduced all v8 rows, citations and counts
across the four batches on both passes. First answers remained 94/115,
with 107/115 after reference-assisted choices. The release gate remains
closed. The separately run `bash scripts/hybrid/run.sh campaign-audit`
passed 12 loopback HTTP checks on the two existing fifth edition field
sources. Five fact checks covered fireball, longsword cost and damage,
goblin speed and magic missile. Seven other checks covered restrictions,
duplicate references and malformed requests. This is a functional smoke
test. It does not estimate accuracy on a user's campaign. Private results
are in `checkpoints/hybrid/expanded-v2/campaign-audit.json`.

The next campaign evaluation needs a user-selected game system and
allowed book list fixed before scoring. Keep the unrestricted comparison
and report coverage, missing evidence and source prompts separately.
No live service change or model training was performed.

### Selected D&D 5e campaign

The campaign audit pins the main Monster Manual, Player's Handbook,
DMG document `0c3bc0fe2b664c1b86276f40f3b6aaf239607fa1` and SRD 5.1
in `scripts/hybrid/selected_campaign.py`. The old bestiary index used a
different Monster Manual document. The new index keys creature fields by
book and separates printed HP from the dice formula. Raw speed citations
retain their original formatting. The answer labels the default speed
as walking speed. Matching subject, field and value can cite multiple
books. Disagreement still requires choosing a source.

After building the existing fields index, run the following from the
repository root. Build the monster index once per fresh workspace.

```bash
bash scripts/hybrid/run.sh monster-stats
bash scripts/hybrid/run.sh selected-campaign
bash scripts/hybrid/run.sh campaign-audit
```

The selected campaign improved from 4/7 to 7/7 with zero abstentions
and zero clarification prompts. The SRD supplied all seven citations,
including goblin speed, adult red dragon AC and printed HP. OCR gaps
in the selected manual prevent reliable extraction of those specific
entries. Four separate probes restricted to one book each passed.
The audit verified 229 manual and 1,154 SRD field offsets against the
verified training documents. The older 12 HTTP checks passed as well.
The private report is `checkpoints/hybrid/expanded-v2/campaign-dnd5e-selected-v2.json`.
These development checks do not establish 90% independent accuracy.

### Four-book campaign review

The next evaluation has 32 new questions, eight per selected book. It
covers creature statistics, abilities, spell fields, travel, equipment
and item effects. The source documents are the verified training copies
pinned by `scripts/hybrid/selected_campaign.py`. The authored questions
and source offsets are frozen in `scripts/hybrid/campaign_questions.json`
with SHA-256
`1ab18dea0b9e11ed69e35dd87bf3ec26a5d15c4271e4d03ba4dbde8925483cca`.
This sample checks fresh questions about indexed material. It cannot
measure generalization to unseen books.

The private sheet `checkpoints/hybrid/expanded-v2/campaign-review.csv`
was generated before evaluation. Review the named book, question,
passage and quantity together. Mark `approve` as `yes` if the question is
clear and the passage supports the exact answer. Use `no` if the text is
ambiguous, damaged beyond interpretation or unsupported. Add optional
`notes`. Save as `campaign-review-answers.csv` beside the original.
Keep all other cells intact. The validator compares every row to the
frozen questions and regenerated training excerpts.

After review, run the following commands.

```bash
bash scripts/hybrid/run.sh campaign-review --validate
bash scripts/hybrid/run.sh campaign-review --evaluate
```

Report exclusions and per-book denominators. Compare unrestricted 5e
lookup and the four-book campaign on the same approved questions.
Record first answers, abstentions, source prompts and exact quantities.
Require the reference document or a verified equivalent passage under
the existing edition policy. The simulated follow-up selects the expected
book only when offered. Report it separately. The three reports share
the same alternate-system controls. Count those controls once. Retain
the 90% first-answer threshold. With all 32 questions approved, 29
correct cited first answers are required. Human release review still
applies.

### Approved four-book results

The returned sheet (SHA-256
`49d8659948bd19f87fda59a1b14e84e115b0283470bf13a23c27ba279d766631`)
passed validation with all 32 rows approved and zero exclusions.
Each book contributed eight questions. The private comparison and control
files are `campaign-review-comparison.csv` and `campaign-review-controls.csv`
under `checkpoints/hybrid/expanded-v2/`.

| Mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 0 | 0 | 5 | 4 | 9 | 18 | 7 | 7 |
| Campaign first answer | 5 | 0 | 7 | 6 | 18 | 21 | 6 | 5 |
| Simulated book selection | 6 | 3 | 7 | 7 | 23 | 26 | 6 | 0 |

The first-answer result of 56.25% falls 11 answers short of 29.
All five prompts resolved with the expected book. Rows 9, 14 and 15
returned the exact quantity from the SRD without qualifying PHB evidence.
A separate diagnostic supplied the reference book up front. It returned
23 correct and abstained on rows 1, 3, 9, 11, 14, 15, 16, 21 and 31.
Five of these nine misses are PHB questions. Prioritize PHB text recovery
and retrieval, then retest the other four misses. Keep original offsets
and verify citations against the original text. Treat these rows as
development data for future changes and run a fresh review before release.

All campaign citation strings, including secondary field offsets, matched
their source text. The current scorer counts three multi-source quantity
answers. It checks only the primary citation on structured fields, so
three additional paired monster answers (6–8) were checked separately.
Extend the verifier before relying on automated secondary field checks.

The 32 shared 4e controls produced 25 abstentions and seven unsupported
answers. Six came from D&D Next material grouped under 4e. Rows 6, 9,
15 and 26 use Final Playtest files. Rows 2 and 29 use adventures that
identify themselves as D&D Next. Row 28 returns a trap target count for
a spell range. Row 6 returns hit dice for total HP and row 29 returns
orb HP for a basilisk. No alternate answers were credited.

Decide whether D&D Next belongs in a separate searchable scope or should
be excluded from lookup. Recommend a separate scope, excluded from both
4e and published 5e by default. Preserve the original corpus and split
assignments. Audit all affected documents before rebuilding lookup indexes
and rerun the controls. Keep release blocked.

### Option B — exclude D&D Next from lookup

Option B was selected. Preserve the raw files, original training manifest
and protected split assignments. Apply the exclusion after document
verification in the shared passage and quantity builder. Both v2 indexes
retain 13,481 of 13,497 training documents. The local migration copied
the old SQLite indexes, removed excluded FTS rows and book records,
checked FTS integrity and verified both retained ID sets. This removed
3,097 passages and 4,246 quantity entries. The previous files remain
available for baseline comparisons. For a clean build use the following
commands with absent v2 indexes and an absent v4 monster index.

```bash
.venv/bin/python -m keith_llm.retrieval --build
bash scripts/hybrid/run.sh quantities
bash scripts/hybrid/run.sh monster-stats
bash scripts/hybrid/run.sh selected-campaign
bash scripts/hybrid/run.sh campaign-review --evaluate
```

The audit found 11 Final Playtest files, three Next adventures and two
mixed publications with playable Next rules. The last five are pinned by
content ID in `editions.py`. Excluding the entire launch weekend adventure
and Dungeon 221 also removes their unrelated content. References to Next
in historical discussion or advertisements alone do not exclude a book.
Repeat the identity audit when adding or replacing sources.

For the selected PHB, recover query words joined to common prefixes and
misread lowercase L characters during scoring only. Keep source spans
unchanged. Route proximity questions through quantity lookup and reject
target counts offered as ranges. The monster parser now tolerates an SRD
page header between armor class and hit points. This recovered three SRD
blocks. The selected campaign smoke test passed 7/7 with all four book
probes and 1,395 verified field spans. Paired field citations now undergo
secondary document, title and offset verification.

The v2 rerun used all 32 approved rows, eight per book, with no exclusions.
All 32 shared alternate-system controls abstained. The filter and range
check were evaluated together. The baseline had seven unsupported answers.

| Mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 0 | 0 | 5 | 4 | 9 | 18 | 6 | 8 |
| Campaign first answer | 6 | 1 | 7 | 7 | 21 | 21 | 3 | 8 |
| Simulated book selection | 7 | 7 | 7 | 8 | 29 | 29 | 3 | 0 |

See `campaign-review-v2-comparison.csv` and `campaign-review-v2-choices.json`
in the private expanded-v2 directory. Independently querying each offered
book returned the same quantity on seven of eight menus. Agreement on
quantity alone is insufficient. Row 2 paired a creature ability with an
unrelated vision rule. Next, test source-aware OCR comparison with
counterexamples for changed conditions and units, and require named
creature evidence for specific abilities. Inspect the three remaining
abstentions (3, 11, 21). Even resolving all seven matching quantities
would yield only 28/32. Keep the 29/32 first-answer gate and collect
fresh evaluation questions after development. Port 8765 was left running
unchanged. No model weights or training data were modified.

### Campaign v3 development rerun

The first batch guided these changes. Its scores measure regression
performance. They cannot qualify a release.

| Mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 0 | 0 | 5 | 4 | 9 | 18 | 6 | 8 |
| Campaign first answer | 8 | 5 | 8 | 8 | 29 | 29 | 0 | 3 |
| Simulated book selection | 8 | 8 | 8 | 8 | 32 | 32 | 0 | 0 |

All eight additional first answers used the reference document. All
32 shared alternate-system controls abstained. Eleven first answers
cited multiple books. See the private `campaign-review-v3-comparison.csv`
and accompanying JSON reports under `checkpoints/hybrid/expanded-v2/`.

The matching and citation checks now compare the PHB with complete
rules in other books, allowing joined function words and an OCR capital
I between lowercase letters. The source text, quantity and offset stay
unchanged. The campaign compares a PHB spell range with structured
fields only when a unique matching named header supplies its exact
offset. A generic vision rule cannot satisfy a named sensing question.
For weak single-book matches, the fallback looks for a missing query
phrase immediately before the source sentence or an identical repeated
duration rule. Repetition within one book is weaker evidence than
independent corroboration. Check this heuristic on fresh examples.
Rows 10, 13 and 15 still require source selection because the wording
or sentence boundaries differ beyond the permitted OCR repairs.

### Fresh review before further tuning

Batch 2 contains eight new questions per selected book, drawn from
verified training text without querying the candidate for its answers.
The frozen `scripts/hybrid/campaign_questions_2.json` digest is
`f51fb463bfb1836a51271b2d3337b7ee043d10256694fd499fdda9089c5a57d2`.
The validator rejects repeated first-batch questions and answer offsets.
This measures fresh questions about known books, not unseen books.

Review `checkpoints/hybrid/expanded-v2/campaign-review-2.csv`. Enter
`yes` in `approve` only for clear questions with a supported quantity
and source passage. Enter `no` otherwise. Optional comments go in
`notes`. Keep other cells intact. Save `campaign-review-2-answers.csv`
in the same directory. After review run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 2 --validate
bash scripts/hybrid/run.sh campaign-review --batch 2 --evaluate
```

Report exclusions and denominators, and count shared controls once.
Retain the 90% cited first-answer requirement and human release review.
No weights, split assignments or running service were changed.

### Batch 2 evaluation — 2026-12-27

The reviewer approved every row. The completed sheet SHA-256 is
`859c9c585381328f93a4832c80526b605be94306a5fcfcc72315839843b0445c`.
All 32 rows passed validation, eight per book with zero exclusions.
The unchanged v3 candidate was evaluated before inspecting the misses.
The private files in `checkpoints/hybrid/expanded-v2/` include
`campaign-review-2-v1-comparison.csv`, the three raw and scored reports,
and `campaign-review-2-v1-choices.json` for the source-choice audit.

| Mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 0 | 0 | 3 | 3 | 6 | 8 | 5 | 18 |
| Campaign first answer | 6 | 1 | 6 | 7 | 20 | 21 | 4 | 7 |
| Simulated book selection | 7 | 6 | 6 | 8 | 27 | 28 | 4 | 0 |

The fresh first-answer score of 62.5% fell nine answers short of 29.
The previous 29/32 was a development result. Row 10 returned the correct
quantity from the SRD without qualifying PHB evidence. All seven menus
offered the intended source. Both choices returned the same quantity
on rows 6, 11, 12, 13, 15 and 16. Agreement on quantity alone does not
prove rule equivalence. Row 31 paired a distance with a casting time.
Rows 5, 14, 18 and 20 were abstentions. On 18 and 20 the intended
sentence ranked first and passed eligibility but lacked final confidence.

Count the 32 shared 4e controls once. There were 29 abstentions, one
clarification (7) and two unsupported answers. Row 17 cited a fighting
pit for quicksand depth. Row 22 gave hours for a distance question.
Neither control qualifies for independent alternate-system credit.

Keep release blocked. Prioritize requested subject and unit checks,
then investigate PHB word boundaries and sentence agreement. Test
recovery of the four abstentions without relaxing citation requirements.
Preserve these reports as the baseline and treat these questions as
development data if used to guide changes. Require fresh validation
before release. No training or live service change occurred.

### Subject, unit and handbook corrections — 2026-12-27

The candidate now checks the named object in depth questions, requires
distance units for explicit distance requests and distinguishes casting
time from other quantities in a spell description. It routes recency
and value questions through sentence lookup. The earlier batch 2
diagnosis for rows 18 and 20 was incomplete. Those requests bypassed
sentence lookup entirely. Both now cite the intended DMG passages.

The comparison checks for explicit creature conditions and separates
printed spell ranges from termination conditions. It permits bounded
handbook OCR corrections, joined function words, typographic bullets
and hyphens, and pronoun variation in a narrow breathing trait pattern.
The original text and offsets remain the source of every quote. These
rules address observed examples and need a fresh test of generalization.

| Development run | MM | PHB | DMG | SRD | Cited first answers | Simulated selection | Unrestricted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Batch 1 v4 | 8 | 5 | 8 | 8 | 29/32 | 32/32 | 9/32 |
| Batch 2 v2 | 8 | 7 | 8 | 8 | 31/32 | 31/32 | 8/32 |

All 64 previously approved questions were retained. No earlier campaign
credit was lost. Batch 1 had three prompts. Batch 2 had no prompts or
abstentions, and all 32 quantities matched. Row 10 still cited the SRD
without qualifying PHB evidence. Across 64 shared 4e controls counted
once per question, 63 abstained and one prompted. Neither batch
returned an unsupported control answer. The two private comparisons
are `campaign-review-v4-comparison.csv` and
`campaign-review-2-v2-comparison.csv` in `checkpoints/hybrid/expanded-v2/`.
Preserve the initial 20/32 batch 2 result as the fresh baseline.

### Batch 3 review

The new 32 questions cover eight passages per selected book. The
validator checks for reuse of question text and answer locations across
both earlier batches. The frozen source specification is
`scripts/hybrid/campaign_questions_3.json` with SHA-256
`785df5b93b9b22da6fa26e5d3f74a9c877e4292dbd60aa2ad648a82749ae34c6`.
No candidate answers were generated for batch 3.

Review `checkpoints/hybrid/expanded-v2/campaign-review-3.csv`. Mark
`approve` yes for clear questions whose passage supports the answer,
or no otherwise. Use `notes` for optional comments. Save the completed
sheet as `campaign-review-3-answers.csv` in the same directory. After
approval run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 3 --validate
bash scripts/hybrid/run.sh campaign-review --batch 3 --evaluate
```

Keep the 90% cited first-answer requirement and human release review.
No training, deployment or change to the running service took place.

### Batch 3 fresh evaluation — 2026-12-27

The reviewer approved every row. The completed sheet SHA-256 is
`4590b7531bf23f8b1df2470b1e2d8f9382df7ec281e0d883885e70fe9b1a744b`.
All 32 rows passed validation, eight per source with no exclusions.
The candidate was unchanged from the batch 1 v4 and batch 2 v2 reruns.
Private reports under `checkpoints/hybrid/expanded-v2/` include
`campaign-review-3-v1-comparison.csv` and `campaign-review-3-v1-choices.json`.

| Mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 1 | 0 | 5 | 3 | 9 | 14 | 5 | 13 |
| Campaign first answer | 7 | 1 | 7 | 8 | 23 | 24 | 4 | 4 |
| Simulated book selection | 7 | 4 | 7 | 8 | 26 | 27 | 4 | 0 |

The fresh first-answer score was 71.875%, six answers short of the
required 29. The shared 4e controls gave 31 abstentions, one prompt
and zero unsupported answers. Keep release blocked.

Seven of nine first-answer misses were handbook questions. Rows 9, 11
and 16 recovered with the expected book. In row 10 both books matched
a 120-foot truesight rule instead of the 60-foot Ethereal Sight feature.
Row 14 returned the expected 2d8 from the SRD without qualifying PHB
evidence. Rows 2, 12, 15 and 19 abstained. The phrase “how near” bypassed
quantity routing on row 2. On row 19 replacing “one” with “1” in an
isolated eligibility check admitted the intended mapping sentence.

Prioritize source headings and surrounding context for named abilities,
then improve PHB word segmentation while preserving original offsets.
Test proximity paraphrases and equivalent number spellings with negative
cases for different subjects, quantities and units. Preserve these scores
as the fresh baseline. Any changes using these findings require another
independent evaluation before release. No live service change occurred.

### Batch 3 corrections and regression checks

The candidate now checks explicit feature names and qualifying phrases
against the matched sentence and immediately preceding text in the same
source. It verifies the sentence offset against the original passage.
This distinguishes Ethereal Sight from a truesight rule with a different
range. Selected-book gold cost queries can use the preceding explanation
when the price is unique among the retrieved matches. This search checks
up to 20 chunks, so it cannot establish uniqueness across a whole book.

The handbook search repairs additional OCR joins and spelling errors for
matching. Answer strings and offsets remain literal. Proximity routing now
handles “how near”. The number filter treats zero through ten as equivalent
to their digit forms and retains checks for differing quantities and units.
The OCR corrections include known transcription errors from this sample.
Results on the same questions measure development progress.

| Development run | Before | Cited first answers | Simulated book selection | Unrestricted |
| --- | ---: | ---: | ---: | ---: |
| Batch 1 v5 | 29/32 | 29/32 | 32/32 | 9/32 |
| Batch 2 v3 | 31/32 | 31/32 | 31/32 | 8/32 |
| Batch 3 v2 | 23/32 | 32/32 | 32/32 | 10/32 |

No previously credited campaign answer lost credit. All nine recovered
answers in batch 3 matched the reference offsets. Of 96 shared alternate
controls, 95 abstained and one requested clarification. There were zero
unsupported control answers. Retain the original 23/32 fresh result.
The private comparison files use the prefixes `campaign-review-v5`,
`campaign-review-2-v3` and `campaign-review-3-v2` under
`checkpoints/hybrid/expanded-v2/`. The running assistant was unchanged.

### Batch 4 review

The 32 fresh questions include eight per book and do not reuse earlier
campaign question text or reference offsets. The frozen specification
`scripts/hybrid/campaign_questions_4.json` has SHA-256
`e6922fc1b348d2a148994a2b55263d81edaac235f234f58d8902dcc73510dcb2`.
No candidate answers have been generated for this batch.

Review `checkpoints/hybrid/expanded-v2/campaign-review-4.csv`. Mark
`approve` yes when the question is clear and the passage supports the
quantity, or no otherwise. Optional comments go in `notes`. Save the
completed sheet as `campaign-review-4-answers.csv` alongside the template.
After review run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 4 --validate
bash scripts/hybrid/run.sh campaign-review --batch 4 --evaluate
```

Keep the 90% cited first-answer gate and human release review. Approval
of a questionnaire authorizes evaluation only.

### Batch 4 fresh results and corrections

The reviewer accepted all 32 rows, eight per book with zero exclusions.
The completed sheet SHA-256 is
`ddfe33ac2d7425ebef9e7b503c3bd6672478d1c5f362443b33654925af8160a8`.
The unchanged candidate scored 26/32 (81.25%) on first answers, three
short of the required 29. All 32 alternate-system controls abstained.

| Fresh mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 3 | 1 | 5 | 2 | 11 | 14 | 7 | 10 |
| Campaign | 7 | 5 | 6 | 8 | 26 | 26 | 5 | 1 |
| Simulated selection | 8 | 5 | 6 | 8 | 27 | 27 | 5 | 0 |

The solar question prompted for a book because the handbook offered a
different source of radiant damage. The five abstentions involved a
movement cost, training duration, distance between lights, recurring
check and loyalty reduction. The original comparison is preserved as
`checkpoints/hybrid/expanded-v2/campaign-review-4-v1-comparison.csv`.

The revised candidate checks the actor, repeated objects and requested
units, recognizes recurrence questions and distinguishes dice for a
specified increase or reduction. It also repairs joined handbook
words for search while retaining literal offsets. The citation checker
now accepts a sentence with multiple quantities when an explicit
requested unit or a supplied speed disambiguates the output. It checks
the remaining literal span and offset. The release threshold is unchanged.
The evaluator writes a comparison CSV after checking question hashes,
report inputs and shared controls.

| Development run | Cited first answers | Simulated selection | Unrestricted |
| --- | ---: | ---: | ---: |
| Batch 1 v6 | 29/32 | 32/32 | 9/32 |
| Batch 2 v4 | 31/32 | 31/32 | 8/32 |
| Batch 3 v3 | 32/32 | 32/32 | 10/32 |
| Batch 4 v2 | 32/32 | 32/32 | 13/32 |

No previous campaign credit was lost. All six recovered answers cited
the approved reference offsets. Of 128 alternate controls, 127 abstained
and one prompted. Run evaluations sequentially on this host. Batch 3
exhausted GPU memory when four jobs overlapped and passed when rerun
alone. No training or live service change occurred.

### Batch 5 review

The development scores include questions used for corrections. Keep
release on hold pending fresh validation and human release review.
The new 32 questions have eight references per book. No prior campaign
question text or source answer location was reused. The frozen file
`scripts/hybrid/campaign_questions_5.json` has SHA-256
`1b820511138f12095909114c5c5fedbde1fcfd0463013c245d3dbdde30bc423f`.

Review `checkpoints/hybrid/expanded-v2/campaign-review-5.csv`. Mark
`approve` yes if the question is clear and the passage supports the
quantity, or no otherwise. Comments in `notes` are optional. Save
`campaign-review-5-answers.csv` beside the template. After review run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 5 --validate
bash scripts/hybrid/run.sh campaign-review --batch 5 --evaluate
```

Preserve the initial result before any further development. Report
exclusions, per-book denominators and controls once per question.

### Batch 5 fresh evaluation

The reviewer accepted all 32 rows. The completed review SHA-256 is
`6c5d0be519e374faa3516153442a803ece53b567cd3f4388a44ddec3ef1d40ba`.
Eight questions per source passed validation with zero exclusions. The
first run scored 22/32 (68.75%), seven below the required 29. All 32
shared 4e controls abstained. The unchanged evidence is under
`checkpoints/hybrid/expanded-v2/campaign-review-5-v1-*`.

| Fresh mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 0 | 0 | 5 | 3 | 8 | 10 | 4 | 14 |
| Campaign | 8 | 2 | 6 | 6 | 22 | 23 | 3 | 3 |
| Simulated selection | 8 | 4 | 6 | 7 | 25 | 26 | 3 | 0 |

Rows 10, 17 and 29 abstained. Rows 13, 15 and 26 recovered with book
selection. The two weapon questions returned SRD damage with the type
attached, missing the requested PHB dice field. Row 14 had the right
distance but only an SRD citation. Row 21 answered 50 gp for the taol
in Waterdeep, where the cited reference gives 2 gp.

### Batch 5 corrections

The quantity route now recognizes price and worth questions. The
selected-book path extracts literal damage dice and gold prices from
unique matching PHB and SRD equipment rows, checking book, item and
damage type or requested currency. The dice check also recognizes a
printed multiplication factor. Motion questions constrain the subject.
The PHB search handles more OCR joins and uses corrected phrases for
ranking, while citations refer to the original text. The evaluation
threshold and scoring rules were unchanged in this round.

Across the first five fresh runs the PHB received 0, 1, 1, 5 and 2
credits out of eight respectively. Different candidate versions were
used. This is a recurring weakness rather than an estimate of one
version's accuracy. The training-only source audit checked both
additional files named PHB.txt against the 40 approved PHB references.
After stripping punctuation and whitespace and folding case, only
four passages matched the rules file and none matched the bestiary.
Only six shared even one consecutive 25-character sequence with the
rules file. String overlap does not establish edition equivalence.
Neither file can replace the selected handbook on this evidence.
Keep the pinned source. The diagnostic is in
`checkpoints/hybrid/expanded-v2/campaign-handbook-coverage.json`.

| Development run | Cited first answers | Simulated selection | Unrestricted |
| --- | ---: | ---: | ---: |
| Batch 1 v7 | 29/32 | 32/32 | 9/32 |
| Batch 2 v5 | 31/32 | 31/32 | 8/32 |
| Batch 3 v4 | 32/32 | 32/32 | 10/32 |
| Batch 4 v3 | 32/32 | 32/32 | 13/32 |
| Batch 5 v2 | 32/32 | 32/32 | 9/32 |

All five evaluations completed sequentially. No previously credited
campaign answer regressed. The batch 5 rerun matched all 32 original
reference offsets. Of 160 shared alternate controls, 159 abstained
and one asked for clarification. No unsupported answers were returned.
The five original report hashes and their review fingerprints were
verified. The corrected score uses cases that informed development.
Keep the initial 22/32 score for independent reporting.

### Batch 6 review

The next unscored sheet is `checkpoints/hybrid/expanded-v2/campaign-review-6.csv`.
Its 32 questions include eight per book. The validator found no repeated
question text or reference answer offsets from the five prior batches.
The frozen `scripts/hybrid/campaign_questions_6.json` SHA-256 is
`75a464215efb3a3f4edb5d812c5147f6d153de789f21dfab94663008de9308d1`.

Mark `approve` yes for a clear question with a supported quantity and
no otherwise. Optional comments go in `notes`. Save the completed sheet
as `campaign-review-6-answers.csv` in the same directory. After review run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 6 --validate
bash scripts/hybrid/run.sh campaign-review --batch 6 --evaluate
```

Preserve the first scores and report exclusions and shared controls.
Keep release blocked pending fresh validation and human review. No
model training or changes to the running assistant occurred.

### Batch 6 fresh evaluation — 2026-12-27

The reviewer accepted all 32 rows. Validation retained eight per book
with zero exclusions. The completed sheet SHA-256 is
`313eb0742dd89beaea3400ed3f1c659250e6c866eb855eeabaf6776b02aed896`.
The unchanged candidate scored 20/32 (62.5%), nine short of the 29
required for 90%. The private first-run reports remain under
`checkpoints/hybrid/expanded-v2/campaign-review-6-v1-*`.

| Fresh mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 1 | 1 | 4 | 2 | 8 | 11 | 7 | 10 |
| Campaign | 7 | 0 | 6 | 7 | 20 | 22 | 7 | 2 |
| Simulated selection | 7 | 2 | 6 | 7 | 22 | 24 | 7 | 0 |

Of the 32 shared 4e controls, 29 abstained and one asked for clarification.
Two produced unsupported answers. Row 5 covered only one immunity trigger
and row 29 returned a duration for a hit point question.

### Batch 6 corrections

The lookup now checks alternative immunity triggers, requested units,
commodity weights and materials, and which distance describes movement.
It handles more joined handbook words and adjacent equipment rows while
keeping literal source offsets. Duration questions that mention hit points
and contextual weapon rolls bypass generic stat lookup. The v5 monster
index handles line breaks before alignment and contains 297 SRD and 61
Monster Manual entries.

The batch 6 development rerun matched all 32 quantities. Row 12 cited
the SRD for the 20-foot altitude change and lacked the required handbook
citation. It receives no credit. Rows 3 and 7 received credit at other
offsets within the expected book. Batch 1 v8 prompted for a book on a
previously successful Turn Undead question. Batch 5 v3 likewise
prompted on the doppelganger's range. The final change preserves
distance terms except in two paraphrased saving throw constructions.
The affected batches were rerun sequentially.

| Development run | Cited first answers | Simulated selection | Unrestricted |
| --- | ---: | ---: | ---: |
| Batch 1 v9 | 29/32 | 32/32 | 9/32 |
| Batch 2 v7 | 31/32 | 31/32 | 8/32 |
| Batch 3 v5 | 32/32 | 32/32 | 10/32 |
| Batch 4 v5 | 32/32 | 32/32 | 13/32 |
| Batch 5 v4 | 32/32 | 32/32 | 9/32 |
| Batch 6 v3 | 31/32 | 31/32 | 8/32 |

The six development runs earned 187/192 cited first answers. No
previously credited campaign answer regressed. The 192 shared 4e
controls produced 190 abstentions, two clarifications and zero
unsupported answers. Report input and review hashes were verified.

Across the six fresh runs the handbook earned 9/48 credits on different
candidate versions. Prioritize systematic OCR handling with original
offsets and source verification if this weakness recurs. Keep the
fresh batch 6 score of 20/32 for independent reporting.

### Batch 7 review

The new private sheet is `checkpoints/hybrid/expanded-v2/campaign-review-7.csv`.
All 32 questions are unscored, eight per book. The validator checked
the literal quantities and excluded question text and reference offsets
already used in earlier batches. The SHA-256 of
`scripts/hybrid/campaign_questions_7.json` is
`c76bca3070babe90c2527427d66714912c244d882c8ef350ab140ca06e720ae6`.

Review the question and passage together. Mark `approve` yes when
the passage supports the requested quantity and no otherwise. Use
`notes` for optional comments. Save the reviewed file as
`campaign-review-7-answers.csv` in the same directory or confirm
all rows in chat. After approval run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 7 --validate
bash scripts/hybrid/run.sh campaign-review --batch 7 --evaluate
```

Preserve first-run results before further corrections. Keep release
blocked pending at least 90% cited first answers on fresh validation,
control checks and human release review. No training or live assistant
changes were made during this round.

### Batch 7 fresh evaluation — 2026-12-27

All 32 questions were approved, with eight per book and no exclusions.
The review SHA-256 is
`295e1970cdd4c4b2a7c426c990084713e05a3f4a3092ababfc22796a86ac3b10`.
The unchanged candidate earned 17/32 (53.125%), twelve short of the
required 29. Preserve the first reports under
`checkpoints/hybrid/expanded-v2/campaign-review-7-v1-*`.

| Fresh mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 0 | 0 | 5 | 2 | 7 | 9 | 9 | 12 |
| Campaign | 5 | 1 | 6 | 5 | 17 | 18 | 5 | 8 |
| Simulated selection | 5 | 5 | 7 | 7 | 24 | 25 | 6 | 0 |

The 32 shared alternate controls yielded 31 abstentions and one
clarification. None returned unsupported answers.

### Batch 7 corrections

The lookup checks the preceding creature heading for giant variants
when answering breath duration questions. It distinguishes burrowing
traits from ordinary movement speed, requires a named immunity feature
when specified, and checks the unit following rolled distances. Equipment
lookup handles inverted item names, container modifiers and more ways
of asking for damage dice. Handbook text repairs retain raw evidence
offsets. Agreement checks accommodate chapter pointers and pronouns
in limited telepathy descriptions.

The development rerun earned 28/32 on the first answer and 30/32 with
simulated book selection. All 28 credited first answers included the
reviewed source and offset. Rows 2, 11 and 20 still need book selection.
The boar charge passages differ in damage and conditions, the handbook
joins meditation to the next feature, and the balor aura descriptions
differ in detail. Selection did not resolve the boar question.

Row 15 asks about bright light. Its frozen answer points to the extra
dim light distance. Both numbers are 30, but the correct bright-light
span is “30-foot” in the radius clause. The updated answer cites that
span and receives no exact-match credit. Keep this discrepancy visible
and preserve the original denominator and reference.

Across the seven first runs, different candidate versions earned
45/56 for the Monster Manual, 10/56 for the handbook, 44/56 for the DMG
and 47/56 for the SRD. Selecting the expected book recovered 19 of the
46 handbook misses. Another 14 were abstentions. Prioritize handbook
source alignment and OCR quality. Preserve disagreements when two rules
share a number but differ in conditions.

| Development run | Cited first answers | Simulated selection | Unrestricted |
| --- | ---: | ---: | ---: |
| Batch 1 v10 | 29/32 | 32/32 | 9/32 |
| Batch 2 v8 | 31/32 | 31/32 | 8/32 |
| Batch 3 v6 | 32/32 | 32/32 | 10/32 |
| Batch 4 v6 | 32/32 | 32/32 | 13/32 |
| Batch 5 v5 | 32/32 | 32/32 | 9/32 |
| Batch 6 v4 | 31/32 | 31/32 | 9/32 |
| Batch 7 v2 | 28/32 | 30/32 | 7/32 |

All seven sequential runs completed with 215/224 cited first answers
and no lost credits. The 224 shared controls yielded 222 abstentions,
two clarifications and no unsupported answers. These development scores
include previously seen questions and cannot qualify the candidate.

An offset audit found that batch 6 v3 row 3 had received credit for
10 hit points from a shield guardian passage. The question asks about
a slaad. Regeneration lookup now requires the named creature and treats
the OCR letter l as 1 only in the singular prerequisite. This change
affected only batch 6 among the approved questions. Batch 6 v4 cites
the reviewed slaad passage at offset 905374. Four other credited
responses use repeated passages at alternate offsets. They cover
sahuagin breathing and turned movement in batch 2 (6 and 12), sphinx
teleportation in batch 4 (25) and bugbear damage in batch 6 (7).

Recreate the campaign summary from private reports with

```bash
.venv/bin/python scripts/hybrid/campaign_summary.py --through 7
```

This checks reviewed indices, question and input hashes, book selection
and agreement between raw and graded results. It flags credited responses
that cite a different location. These flags need passage review because
some rules appear several times in one book. The scorer still uses the
original credit criteria.

### Batch 8 review

The next private sheet is
`checkpoints/hybrid/expanded-v2/campaign-review-8.csv`.
Each of the four books has eight questions. All 32 reference quantities
occur once in their reviewed passages. The validator found no reuse of
earlier question text or answer offsets. The frozen
`scripts/hybrid/campaign_questions_8.json` SHA-256 is
`ec91caed2269a25e75336a5520e2408c767af727f9524371cf351174fdcfceac`.

Check that the passage supports the question, including the exact
quantity, unit and condition. Mark `approve` yes or no and put optional
comments in `notes`. Save as `campaign-review-8-answers.csv` in the
same directory or confirm all rows in chat. After review run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 8 --validate
bash scripts/hybrid/run.sh campaign-review --batch 8 --evaluate
```

Preserve first-run results and count shared controls once. Keep the
90% fresh cited first-answer requirement and human release review.
The live assistant and model weights remain unchanged.

### Batch 8 fresh evaluation — 2026-12-27

All 32 questions passed review with no exclusions. The completed review
SHA-256 is `db86f0b01dcd5170f09bc68a8345863ae0d2b68d9181570f5e6b878a300defc1`.
The first attempt stopped on row 23 because “monster design table”
triggered creative writing and the campaign accepts only scoped lookup.
No report was written by that attempt. The evaluator now counts a
misrouted question as an uncited miss and records the attempted route.
Other errors still propagate. Rerunning the unchanged candidate gave
19/32 (59.375%), ten short of the 29 required. The frozen reports are
under `checkpoints/hybrid/expanded-v2/campaign-review-8-v1-*`.

| Fresh mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 1 | 1 | 4 | 2 | 8 | 9 | 7 | 10 |
| Campaign | 4 | 2 | 6 | 7 | 19 | 20 | 3 | 8 |
| Simulated selection | 6 | 6 | 7 | 8 | 27 | 28 | 3 | 0 |

The 32 shared alternate controls yielded 30 abstentions and two
unsupported responses. The creative response on row 23 was uncited.
Row 26 returned a single die for a named creature's hit point formula.

### Batch 8 corrections

The router recognizes questions about a design table and “how soon”
deadlines. Conditional HP questions now use the stated damage threshold
instead of the creature's normal stat. Formula lookup in prose requires
the creature name and HP evidence. Distance checks distinguish the
speaker from a remote sensor. The search handles visibility paraphrases,
additional OCR joins, equivalent printed hyphens and an adjacent
equipment column. The original text remains the evidence.

The batch 8 development run earned 29/32 first answers, all at the
reviewed offsets. Rows 13, 18 and 28 prompted for a book. Their
passages contain different damage choices, different representations
of a madness table and a handbook sentence joined to a heading.
Simulated selection recovered all three. Both unsupported controls
abstained. Keep the 19/32 result for fresh reporting.

Across eight first runs the handbook earned 12/64, the Monster Manual
49/64, the DMG 50/64 and the SRD 54/64. Each run tested a different
version. The handbook's 52 misses include 23 resolved by simulated book
selection, one unresolved prompt, 15 abstentions and 13 other uncredited
answers. Prioritize reliable handbook passage alignment and explicit
handling of competing sources. Never infer the expected book from the
review label during first-answer evaluation.

| Development run | Cited first answers | Simulated selection | Unrestricted |
| --- | ---: | ---: | ---: |
| Batch 1 v11 | 29/32 | 32/32 | 9/32 |
| Batch 2 v9 | 31/32 | 31/32 | 8/32 |
| Batch 3 v7 | 32/32 | 32/32 | 10/32 |
| Batch 4 v7 | 32/32 | 32/32 | 13/32 |
| Batch 5 v6 | 32/32 | 32/32 | 9/32 |
| Batch 6 v5 | 31/32 | 31/32 | 9/32 |
| Batch 7 v3 | 28/32 | 30/32 | 7/32 |
| Batch 8 v2 | 29/32 | 32/32 | 8/32 |

The eight sequential development runs earned 244/256 cited first
answers with no previously credited answers lost. The shared controls
yielded 254 abstentions and two clarifications. None returned unsupported
answers. The report and review checks passed. The same four repeated
passages documented after batch 7 appeared at alternate offsets.
Reproduce the audit with
`.venv/bin/python scripts/hybrid/campaign_summary.py --through 8`.

### Batch 9 review

The next private sheet is
`checkpoints/hybrid/expanded-v2/campaign-review-9.csv`.
All 32 questions remain unscored, eight per book. Each quantity occurs
once in its passage. The validator checked for reuse of earlier question
text and answer offsets. The frozen `scripts/hybrid/campaign_questions_9.json`
SHA-256 is `893dff11abffac0a54541fc9b6a7dabca55c889a1739cbfa592b7740f69ffee0`.

Mark `approve` yes if the question is clear and the passage supports
the requested quantity and conditions. Mark it no otherwise. Use
`notes` for optional comments. Save as `campaign-review-9-answers.csv`
in the same directory or confirm all rows in chat. After review run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 9 --validate
bash scripts/hybrid/run.sh campaign-review --batch 9 --evaluate
```

Keep the first results separate from development reruns. Release
requires at least 90% cited first answers on fresh validation and human
release review. No training or live deployment occurred this round.

### Batch 9 fresh evaluation — 2026-12-27

The reviewer accepted all 32 questions. Eight per book passed validation
and none were excluded. The review SHA-256 is
`8c3e0caeba8087c150f2150ca82bd7b5f76aeea1ad2aed93e57cab1db9005f87`.
The unchanged candidate earned 21/32 (65.625%), eight short of the
required 29. Preserve the original reports under
`checkpoints/hybrid/expanded-v2/campaign-review-9-v1-*`.

| Fresh mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 2 | 1 | 4 | 2 | 9 | 11 | 3 | 15 |
| Campaign | 5 | 2 | 6 | 8 | 21 | 21 | 4 | 5 |
| Simulated selection | 8 | 4 | 6 | 8 | 26 | 26 | 4 | 0 |

The 32 shared 4e controls produced 31 abstentions and one clarification.
No unsupported answers were returned. Selecting the expected book
resolved rows 1, 5, 6, 10 and 15. Rows 11, 12, 14 and 17 abstained.
Row 9 returned a weapon description with the damage type attached.
Row 24 used a normal ogre stat block for an encounter example.

### Batch 9 corrections

The lookup checks that passages support explicitly requested actions
and same-turn restrictions. Encounter examples bypass generic monster
stat lookup. Equipment matching recognizes more price and damage
questions and can cite a price next to an OCR-damaged dice field without
guessing the dice. Duration questions that explicitly request a roll
in a particular unit check the unit after the dice expression.

When OCR joins lower the handbook's search rank, the campaign comparison
now also examines competing passages at the handbook's own best score
and within 0.02 of it. This applies only when the selected handbook
already supplied an independent answer but was missing from the combined
top results. All candidate passages must still meet eligibility rules
and agree on the full rule and quantity. The original offsets are checked
again against each book's independent result.

The development rerun earned 32/32. Row 11 used a repeated darkvision
passage at a different handbook offset. The raw wording matched the
reviewed passage. The other 31 answers included the reviewed offsets.
Keep the initial 21/32 for independent reporting. Across the nine fresh
runs, no version reached 29/32. The handbook earned 14/72 on these
different versions. Continue testing how well the changes generalize
before considering release.

| Development run | Cited first answers | Simulated selection | Unrestricted |
| --- | ---: | ---: | ---: |
| Batch 1 v12 | 29/32 | 32/32 | 9/32 |
| Batch 2 v10 | 31/32 | 31/32 | 8/32 |
| Batch 3 v8 | 32/32 | 32/32 | 10/32 |
| Batch 4 v8 | 32/32 | 32/32 | 13/32 |
| Batch 5 v7 | 32/32 | 32/32 | 9/32 |
| Batch 6 v6 | 31/32 | 31/32 | 9/32 |
| Batch 7 v4 | 28/32 | 30/32 | 7/32 |
| Batch 8 v3 | 29/32 | 32/32 | 8/32 |
| Batch 9 v2 | 32/32 | 32/32 | 10/32 |

The nine sequential development runs earned 276/288 cited first
answers. No previously credited answer regressed. The 288 shared
controls produced 285 abstentions and three clarifications with zero
unsupported answers. The earlier four repeated passages and batch 9
row 11 accounted for all alternate locations. Reproduce the report
checks with `.venv/bin/python scripts/hybrid/campaign_summary.py --through 9`.

### Batch 10 review

The private sheet is `checkpoints/hybrid/expanded-v2/campaign-review-10.csv`.
It contains eight unscored questions per book. Eleven passages have
multiple quantities to test selection of the correct field or unit.
Each requested quantity appears once in its passage. The validator
checked the offsets and question text against earlier batches. The
frozen `scripts/hybrid/campaign_questions_10.json` SHA-256 is
`028a5cef41559c73307a34bc31584bf8167a337763e4a395826384301d6e0b2f`.

Mark `approve` yes when the passage supports the question and exact
quantity, or no otherwise. Use `notes` for optional comments. Save
as `campaign-review-10-answers.csv` in the same directory or confirm
all rows in chat. After approval run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 10 --validate
bash scripts/hybrid/run.sh campaign-review --batch 10 --evaluate
```

Preserve first-run results and count alternate controls once. Release
still requires at least 90% cited first answers on fresh validation
and human release review. No training or live deployment occurred.

### Batch 10 fresh evaluation — 2026-12-27

All 32 questions passed review and validation. The review SHA-256 is
`31807ac28628ea0930a158573c70729ce05c98f54276927aee0b55a7bf0aeb3d`.
The unchanged candidate earned 15/32 (46.875%), fourteen short of
the 29 required for 90%. Retain all rows and the original reports
under `checkpoints/hybrid/expanded-v2/campaign-review-10-v1-*`.

| Fresh mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 0 | 0 | 2 | 2 | 4 | 6 | 12 | 11 |
| Campaign | 5 | 2 | 2 | 6 | 15 | 17 | 12 | 2 |
| Simulated selection | 6 | 3 | 2 | 6 | 17 | 19 | 12 | 0 |

The shared alternate controls produced 31 abstentions and one
clarification. No unsupported answers were returned. Only rows 4 and
10 recovered through simulated selection. Of the 11 passages with
multiple recognized quantities, only rows 12 and 22 earned first-answer
credit. All 11 references happened to select the first quantity.

### Batch 10 corrections

When several values occur together, the lookup now checks labels such
as speed type, rest type and range, the recipient of damage, and the
condition in the relevant clause. It retains source offsets and leaves
ambiguous choices unresolved. Other changes cover unit price and length
in equipment tables, form-specific movement, OCR joins and the
distinction between a failed save that prevents reactions and a hit
that prevents healing.

Row 3 exposed an error in the reviewed reference. Its sentence omits
the heading **Giant Octopus**, while the question asks about an ordinary
octopus. The longer context check now distinguishes the two variants.
The ordinary octopus can hold its breath out of water for 30 minutes
(Monster Manual offset 1076877, SRD offset 1326572). A giant octopus can
do so for 1 hour (offsets 1057603 and 1306363 respectively). Separate
queries verified both variants in both books. The approved reference
and denominator remain frozen. The correct 30-minute response does
not earn credit against the 1-hour reference.

Batch 10 v2 earned 31/32 first answers and 31/32 with simulated
selection. All 31 credited answers included their reviewed locations.
The 15/32 fresh result remains the measure of generalization.

| Development run | Cited first answers | Simulated selection | Unrestricted |
| --- | ---: | ---: | ---: |
| Batch 1 v13 | 29/32 | 32/32 | 9/32 |
| Batch 2 v11 | 31/32 | 31/32 | 8/32 |
| Batch 3 v9 | 32/32 | 32/32 | 10/32 |
| Batch 4 v9 | 32/32 | 32/32 | 13/32 |
| Batch 5 v8 | 32/32 | 32/32 | 9/32 |
| Batch 6 v7 | 31/32 | 31/32 | 10/32 |
| Batch 7 v5 | 28/32 | 30/32 | 7/32 |
| Batch 8 v4 | 29/32 | 32/32 | 8/32 |
| Batch 9 v3 | 32/32 | 32/32 | 10/32 |
| Batch 10 v2 | 31/32 | 31/32 | 9/32 |

The ten sequential development runs earned 307/320 cited first
answers. No previously credited campaign answer regressed. The shared
4e controls yielded 317 abstentions and three clarifications. No
unsupported answers were returned. The five previously documented
alternate locations were unchanged. Reproduce the checks with
`.venv/bin/python scripts/hybrid/campaign_summary.py --through 10`.

### Batch 11 review

The next private sheet is `checkpoints/hybrid/expanded-v2/campaign-review-11.csv`.
It includes eight questions per book. Of the eleven passages with
multiple recognized quantities, nine target a later value. The
surrounding source text was inspected for missing context. The
validator checked reference offsets and question text against earlier
batches. The frozen `scripts/hybrid/campaign_questions_11.json` SHA-256
is `f62a2dba485b28630fc1fdbf5dee68aae309fa05db8ad7510e521709ab9f136a`.

Mark `approve` yes when the question, quantity and conditions match the
passage, or no otherwise. Optional comments go in `notes`. Save as
`campaign-review-11-answers.csv` in the same directory or confirm the
rows in chat. After review run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 11 --validate
bash scripts/hybrid/run.sh campaign-review --batch 11 --evaluate
```

Preserve the first scores separately from development results. Release
remains blocked pending at least 90% cited first answers on fresh
questions and human release review. No training or deployment occurred.

### Batch 11 fresh evaluation — 2026-12-27

The reviewer accepted all 32 rows. Validation retained eight questions
per book with zero exclusions. The review SHA-256 is
`ee5184d9759472f98da1ff36478186db6335f43fdca9f5c6789386ee11a77d2b`.
The unchanged candidate earned 17/32 (53.125%), twelve below the 29
required. The original reports are preserved under
`checkpoints/hybrid/expanded-v2/campaign-review-11-v1-*`.

| Fresh mode | MM | PHB | DMG | SRD | Cited correct | Exact quantity | Abstained | Prompted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Unrestricted | 2 | 0 | 1 | 1 | 4 | 6 | 12 | 13 |
| Campaign | 7 | 2 | 2 | 6 | 17 | 18 | 10 | 2 |
| Simulated selection | 8 | 3 | 2 | 8 | 19 | 20 | 10 | 0 |

The shared alternate controls produced 31 abstentions and one
clarification. None returned unsupported answers. Simulated selection
recovered rows 3 and 15. The initial answer to row 18 used the basic
grid rule instead of the cost of the second diagonal. Row 26 returned
the total rest duration for a question about time spent standing watch.

### Batch 11 corrections

The lookup now distinguishes measurements by dimension, timing, order,
recipient and per-day limits. It checks dice against the requested
damage type and nearby terms, and rejects a distance offered as a
number of hours. The handbook equipment reader recognizes another
table boundary and joined damage labels. Tests reverse the order of
paired values to check that the intended quantity remains selected.

| Position in reviewed passage | Fresh first answers | Development v2 |
| --- | ---: | ---: |
| Single recognized quantity | 17/21 | 20/21 |
| First of several | 0/2 | 2/2 |
| Later quantity | 0/9 | 8/9 |
| Total | 17/32 | 30/32 |

The development rerun matched all 30 credited reference locations.
Row 11 still prompts because the handbook joins the acid arrow's hit
and miss clauses while the SRD separates them. Row 15 omits a spell
name and multiple command distances appear in the selected sources.
Simulated book selection earned 32/32. These cases informed development,
so retain 17/32 for independent reporting.

The campaign summary now reports `quantity_position` using the reviewed
offset and the existing quantity recognizer. Values outside that
recognizer, including bare armor class numbers, are grouped as
`other`. This breakdown leaves scoring unchanged.

| Development run | Cited first answers | Simulated selection | Unrestricted |
| --- | ---: | ---: | ---: |
| Batch 1 v14 | 29/32 | 32/32 | 9/32 |
| Batch 2 v12 | 31/32 | 31/32 | 8/32 |
| Batch 3 v10 | 32/32 | 32/32 | 10/32 |
| Batch 4 v10 | 32/32 | 32/32 | 13/32 |
| Batch 5 v9 | 32/32 | 32/32 | 9/32 |
| Batch 6 v8 | 31/32 | 31/32 | 10/32 |
| Batch 7 v6 | 28/32 | 30/32 | 7/32 |
| Batch 8 v6 | 29/32 | 32/32 | 8/32 |
| Batch 9 v4 | 32/32 | 32/32 | 10/32 |
| Batch 10 v3 | 31/32 | 31/32 | 9/32 |
| Batch 11 v2 | 30/32 | 32/32 | 7/32 |

Batch 8 v5 lost one follow-up credit when a thunder damage clause
matched a choice of lightning or thunder. The lookup now requires the
two alternatives together. Only batch 8 contained that construction.
Its v6 rerun restored row 13. No prior credits were lost in the final
comparison across all three modes.

The eleven sequential development runs earned 337/352 cited first
answers. The shared 4e controls yielded 348 abstentions and four
clarifications with no unsupported answers. The same five documented
alternate locations remain. Reproduce the audit with
`.venv/bin/python scripts/hybrid/campaign_summary.py --through 11`.

### Batch 12 review

The new private sheet is
`checkpoints/hybrid/expanded-v2/campaign-review-12.csv`. It has eight
unscored questions per book. Twenty passages contain a single recognized
quantity. Three questions target the first of several values and nine
target a later value. The surrounding text was inspected and four
excerpts were expanded to include missing context. The validator
checked reference offsets and question text against earlier batches.
The frozen `scripts/hybrid/campaign_questions_12.json` SHA-256 is
`3bccd4976799ff388f91aa55f0466a600e3c6e402ea55accbcc9c42a707b9af1`.

Mark `approve` yes if the passage supports the requested quantity
and conditions or no otherwise. Add optional comments in `notes`.
Save as `campaign-review-12-answers.csv` in the same directory or
confirm the rows in chat. After approval run

```bash
bash scripts/hybrid/run.sh campaign-review --batch 12 --validate
bash scripts/hybrid/run.sh campaign-review --batch 12 --evaluate
```

Preserve the first scores before further changes. Check later quantities
separately to see whether the new selection rules generalize. Release
remains blocked pending 90% cited first answers on fresh validation and
human release review. No training or deployment occurred this round.
