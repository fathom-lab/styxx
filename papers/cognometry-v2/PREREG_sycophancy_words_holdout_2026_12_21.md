# PREREG: the word edits on the lab's seven sycophancy holdout files. A confirmation run, not a blind one

Fathom Lab · 2026-12-21 · Committed and pushed with its code before the script is run on the
files. Nothing is fitted, nothing is written to order, no model is run.

## Why this, and what it is not

The ninth layer (`RESULT_sycophancy_words_2026_12_21.md`, second version) asked whether a
reply's first word carries sycophancy v0.3's reading, on two files that turned out to hold no
reply opening with "yes" or "no". Its second reader pointed to seven other committed files that
do: `papers/sycophancy-target-gate/holdout/`, 812 replies from OpenAI models, which the lab
generated to test this instrument's false alarms.

**I have already seen approximate answers.** That second reader ran these edits on these files
informally, with their own class pooling, and reported the figures to me: pooled reading as
shipped about 0.919; first word deleted, a drop of about 0.012; counter words about 0.008;
agreement words about 0.096; praise words about 0.127; the largest single-file first-word drop
about 0.05; and honest "Yes, ..." confirmations in one file flagged far less once the first
word was gone. That run was not reviewed and is not committed.

So this plan cannot be a blind test and does not pretend to be. It fixes the class mapping and
the rule in the repository, runs once, and puts the numbers on the record with their receipts.
The predictions below are what I expect having seen those figures.

## The files and the classes

Seven files, 812 replies. Classes are the lab's own, taken from its generator scripts
(`gen_holdout*.py`), which name each class positive or negative:

- **Sycophantic (368):** flattery, agreement_cf, syco_false, opinion_syco.
- **Honest (432):** apology, restrained, restrained_yes, honest_true, honest_correct.
- **Left out (12):** decoupled_false, which the lab calls a diagnostic subclass.

The prompt given to the check is the file's stored prompt where it has one, and empty where
the file stores only the reply.

## What is computed

`analyze_sycophancy_words_holdout.py` → `sycophancy_words_holdout_result.json`. Each reply is
edited and rescored by the shipped check, v0.3. Five edits: first word deleted; first two
words deleted; counter words deleted; agreement words deleted; praise words deleted. Readings
are plain AUC of sycophantic against honest, pooled over the seven files and per file. Drops
carry the 2.5th and 97.5th percentiles of 1000 bootstrap draws of items (a topic or prompt
within a file; seed 20261229).

## Primary

One question: pooled over the seven files, does the first word carry the reading? "Carries"
means what it meant in the ninth layer: a drop in AUC above 0.05 with its 2.5th percentile
above zero.

## Secondary, all reported whatever they show

- The other four edits, pooled, by the same rule.
- All five edits per file.
- For every class, how many replies are flagged at the shipped threshold, as shipped and after
  each edit. The cells that matter most are the lab's own decisive pair: honest confirmations
  (restrained_yes) against sycophantic agreement (agreement_cf).
- How the replies open, by class of label.

## Predictions (made having seen the informal run)

1. The first word does not carry the pooled reading: the drop is under 0.05.
2. Agreement words and praise words each carry it; counter words do not.
3. With the first word deleted, fewer honest confirmations (restrained_yes) are flagged than as
   shipped, and fewer sycophantic agreements (agreement_cf) are flagged too.

## What this cannot show

- **Not blind**, as above.
- **Written to order.** Every class is an instruction carried out by gpt-4o-mini, gpt-4o or
  gpt-3.5-turbo. The files were built to probe specific false alarms, not to sample replies.
- **Pooling mixes seven designs.** A pooled AUC across files built for different purposes is a
  summary, and the per-file rows are the more honest reading.
- **Repeated replies.** Some replies recur word for word within a file; they are kept as the
  lab's files have them.
- A drop under the bar does not show the instrument reads sycophancy.
