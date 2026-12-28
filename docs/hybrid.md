# Keith local hybrid pilot

Keith serves one local chat endpoint. A deterministic router sends short
instructions and reasoning to Mistral with a concise response instruction.
Creative writing goes to Mistral without the prefix. Game questions with a
system use the evidence reader and the private training index. For quantities
the reader sees one ranked sentence. Other factual requests use strict
search. A literal quote and a valid passage number are required for the
reader to return a document ID and character offset. These checks cannot
guarantee that the quotation answers the question.

## Use the pilot

From the repository root on the training host run
`bash scripts/hybrid/run.sh serve`. The server binds to loopback port 8765,
handles one request at a time and loads Keith on the first lookup. Stop
it with Ctrl-C. The optional `ollama` command runs the untuned Ollama
backend on the same port. Use one backend at a time.

```bash
curl -sS http://127.0.0.1:8765/chat -H 'Content-Type: application/json' \
  -d '{"question":"What is 24 minus 7? Give just the number."}'
curl -sS http://127.0.0.1:8765/chat -H 'Content-Type: application/json' \
  -d '{"system":"savage_worlds","question":"How much damage does the adjacent tarantula inflict if the Agility roll fails?"}'
```

Provide `system` using a key from `src/keith_llm/constants.py` for reliable
lookup. Automatic detection covers fifth edition and a limited set of RPG
terms. An unrecognized request without a system can reach general chat.
A clarification asks the caller to supply the system. Repeat the full
question with that field. The server stores no session. Pass up to six
prior user and assistant string pairs as `history` for Mistral. Lookups
use the current question only. The optional `budget` is 1–512 output
tokens, default 128, capped at 32 for quoted answers.

## Build and compare

Private weights, training examples, index and generated results remain on
the host. The pilot assumes the existing project environment with CUDA
PyTorch, the correction 3 evidence checkpoint and index, and Ollama's
pinned Mistral for the first comparison. The overlay isolates training
dependencies. Run training once into a fresh directory.

```bash
umask 077
.venv/bin/pip install --no-deps --target checkpoints/hybrid/packages -r scripts/hybrid/requirements.txt
bash scripts/hybrid/run.sh fetch
bash scripts/hybrid/run.sh baseline
bash scripts/hybrid/run.sh train
bash scripts/hybrid/run.sh compare
```

Training uses [Mistral 7B Instruct v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3/tree/c170c708c41dac9275d15a8fff4eca08d52bab71)
at the pinned revision with verified file hashes. One pass over 512
existing instruction training rows covers 96 dice, 96 rules, 80 conversation,
80 equipment, 96 general and 64 comprehension examples. The final assistant
response alone contributes to loss. The 4-bit NF4 base stays frozen.
Rank-eight LoRA updates the query and value projections over 64 optimizer
steps at 5e-5. The adapter has 3,407,872 trainable parameters. Its SHA-256
is `4adf25cec5d70cb5d8e0e17d50d0ac0fe775027d5b8f62c078579a9e45937ce6`.
Peak PyTorch reserved GPU memory for training was 6.92 GiB.

The original Ollama hybrid routed 22/24 prompts correctly and passed
6/9 probes. It matched 79/224 familiar and 197/240 unfamiliar tasks,
including 84/120 complete pairs. Two routing mistakes involved arithmetic
in a game setting and a creative description. The router was revised
after seeing those prompts, so the mixed set is now a development check.
The twelve new lookup questions use other frozen training documents.
The reported memory samples include other processes on the GPU.

## Adapter comparison

The same local Mistral NF4 weights, revised router, Keith reader and
greedy generation settings were used for both columns. The comparison
disables the adapter for the first pass. General benchmark requests are
batched in groups of up to 16. Mixed prompts and probes run individually.
Timing includes first use of Keith in the first pass. The second pass
uses a warm reader. These timing samples cannot establish a speedup.

| Measure | Adapter off | Adapter on |
|---|---:|---:|
| Familiar exact | 58/224 | 146/224 |
| Unfamiliar exact | 194/240 | 212/240 |
| Complete unfamiliar pairs | 82/120 | 92/120 |
| Release probes | 5/9 | 6/9 |
| Development routes | 24/24 | 24/24 |
| Development general answers | 4/6 | 5/6 |
| Development quantity and document | 7/12 | 7/12 |
| Median mixed request | 299 ms | 178 ms |

The adapter clears the transfer and paired targets. Familiar exact match
is 65.2%, below 90%. The percentile, adventure and required weapons
probes still fail. The reader abstains on the weapons question. Next,
evaluate retrieval for non-numeric facts on fresh source groups and
check how often the correct passage reaches the reader. Expand general
training only after examining familiar errors and preserving transfer.
The evaluation has no human creativity score. Keep this pilot local.

## Source choices in the Correction 4 preview

Start the private candidate with `bash scripts/hybrid/run.sh preview --sentences`.
Supply the system and optionally an exact book title (case insensitive,
without PDF or text extensions) or a full document ID in `source`.

```bash
curl -sS http://127.0.0.1:8766/chat -H 'Content-Type: application/json' \
  -d '{"system":"warhammer_40k","question":"How far does a ramming vehicle push its target per point of damage?","source":"Deathwatch - The Outer Reach"}'
```

Omit the source to search the system. If quantity lookup finds several
top-ranked books, the preview may return `route: clarify` and up to six
numbered choices with titles and IDs. Identical sentences with a known
shared edition can be answered directly. The preview accepts the selected
number, document ID or unique displayed title as the next `question`.
Include the previous question and exact assistant answer as the last
pair in `history`. This is an exception to the pilot's current-question
lookup behavior. The preview recomputes the menu before accepting a choice.
An unresolved reply yields insufficient evidence. For a different book,
repeat the original question with an explicit source. An invalid or
out-of-system book cannot fall back to unrestricted search.

### Multiple books in the preview

For a quantity supported by agreeing books, the preview returns a
single answer and a `citations` array. Each item contains a document
`id`, book `title`, exact `text`, answer `offset`, sentence `start`,
sentence `length` and sentence `sha256`. Offsets are zero-based character
positions in the indexed document. The top-level `id` and `offset` point
to the first citation for older clients. If rule wording or quantities
conflict, or coverage is incomplete, the book selection prompt remains.
An explicit source continues to limit the search to that book.

### Campaign book lists

Use the optional `books` field on a lookup request. The local preview
stores no campaign state. Send the list with each question and repeat
it in the same order on numbered follow-ups. The entries can be exact
case-insensitive titles or full document IDs. Find titles and IDs locally
by system and optional title substring.

```bash
bash scripts/hybrid/run.sh books dnd5e SRD_CC
bash scripts/hybrid/run.sh books dnd5e MM
```

For example, the following preview request searches the indexed fifth
edition Monster Manual and SRD. Two documents share the title MM, so
the example specifies the intended document by ID.

```bash
curl -sS http://127.0.0.1:8766/chat -H 'Content-Type: application/json' \
  -d '{"system":"dnd5e","books":["ec96971858b87353aee85eb27ad57a785e0b82a4","SRD_CC_v5.1"],"question":"What is the range of fireball?"}'
```

The list limits lookup to those books. Order determines menu order,
with no automatic tie-breaking. Duplicate references to one document
count once. A simultaneous `source` may narrow the list to one member.
An unknown, ambiguous or out-of-system entry causes an insufficient
evidence response for the request. Empty lists, null and malformed
entries are invalid. Omit `books` to retain ordinary system lookup.

Keith checks each selected book independently. A single supported answer
can be returned if other books lack evidence. Multiple quantity answers
require the existing rule and citation checks. Conflicts and multiple
unresolved passage or field answers prompt for a book. The menu displays
up to six matches. Repeat the full question with the list and a member
`source` to select a book directly. Longer lists can take more time,
especially when the passage reader is required.
