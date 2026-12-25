# Controlled 350M capacity experiment

Compare the existing 350M architecture with the continued 125M base and
its third instruction candidate. The hypothesis is that increasing capacity
improves performance on unfamiliar tasks at the same token budget. This
comparison controls data and update count, not FLOPs or elapsed time.
One seed per architecture limits the strength of any conclusion.

1. Verify the frozen data and tokenizer identities against the original
   checkpoints. Run a memory check including AdamW state and gradient
   accumulation before committing to long training. Keep other GPU users
   running. Use a separate private directory for all new checkpoints.
2. Initialize the 350M preset from scratch. Match the first 5,000 updates
   including seed 1337, 2,048 positions, 64 sequences per update, BF16,
   peak rate 0.0006 and fixed validation every 250 steps. Continue from
   the lowest fixed validation loss checkpoint with a fresh optimizer,
   seed 7331 and the same 6,000-update continuation schedule as 125M.
   Record which checkpoint was selected at each stage. Stop for nonfinite
   loss or unrecoverable resource failures.
3. Use the unchanged balanced-v3 training and development files for one
   epoch, batch eight, peak rate 0.000005 and patience four. Select the
   lowest held-out response loss. Keep all original test documents sealed.
4. Compare identical grouped validation windows, greedy reference matches
   on the original 224 questions, the nine probes across four settings,
   and greedy scores on 240 independent questions and 120 complete pairs.
   Compare paired answer preferences as a diagnostic. Report regressions.
   The primary transfer measures are complete pairs and individual answers.
   The 125M reference scored 0/120 and 8/240. Keep the release requirement
   of 8/9 including weapons, actions, recall and overlap plus human review.
   Do not publish checkpoints.

## Results, December 24, 2026

The [runner](../scripts/capacity-350m.sh) completed successfully at
07:46 PST. The 352,363,520-parameter model used optimizer offload after
standard AdamW exhausted available GPU memory on update two. The offload
probe reserved 6,446 MiB and a separate GPU test matched fused AdamW
updates exactly. Run `bash scripts/capacity-350m.sh` with the frozen local
inputs and a new private `CAPACITY_OUT` directory to reproduce. The default
is `checkpoints/capacity-350m`. Checkpoints and examples remain private.

Both runs used 1,441,792,000 pretraining targets and 30,000 instruction
examples. Dataset identities and sampled validation windows matched in all
three stages. The selected 350M checkpoints were steps 5,000, 6,000 and
3,700 respectively. Fine-tuning completed 3,750 updates.

| Measure | 125M v3 | 350M |
| --- | ---: | ---: |
| First stage fixed loss | 3.3100 | 3.1780 |
| Continued fixed loss | 3.2033 | 3.0628 |
| Continued grouped loss | 3.0436 | 2.8966 |
| SFT development response loss | 1.8974 | 1.7988 |
| SFT grouped loss | 3.1304 | 2.9708 |
| Original greedy matches | 183/224 | 187/224 |
| Independent greedy matches | 8/240 | 17/240 |
| Complete pairs | 0/120 | 3/120 |
| Preferred correct reference | 137/240 | 140/240 |
| Preferred both references | 19/120 | 21/120 |
| Greedy release probes | 2/9 | 1/9 |

All 17 independent matches were item handoffs (12) or trail selection (5).
Neither model matched any references for the other four task families.
The larger candidate changed the ship name and applied a strict comparison
when ties were allowed. Greedy, sampled and lower top-p decoding passed
only dice. Removing the repetition penalty also passed actions, reaching
2/9. All settings failed the release requirement.

The larger model improved language modeling and both primary transfer
measures in this run. Only three pairs were fully correct. The experiment
does not support deploying the model or relying on a capacity increase
alone for instruction following. The reserved test split remains sealed.
