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
