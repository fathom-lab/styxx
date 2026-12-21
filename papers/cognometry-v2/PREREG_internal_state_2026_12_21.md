# PREREG: the lab's readings of model internals, assayed under the version 2 draft

Fathom Lab · 2026-12-21 · Committed before `floors_layer2.py` and `build_atlas_internal.py` were
run. In this commit: three additions to the draft and the verifier (sections 5a to 5c: a lower
bound and the mark `THIN`; headlines that are frozen tests; a report of what each reading needs),
their tests on synthetic cases, and the two scripts, written and not run.

## Why this layer

The first atlas assayed nine instruments that read text, and one reading of ten held. Cognometry
says it measures what a model is doing inside. The lab has committed readings that look at
activations. This puts those through the same verifier, and for each one that does not hold it
states the number that would decide it.

No model runs. The headlines, the controls and the labels are committed. What is computed new is
word count: how well the length of a prompt, a statement or a reply excerpt alone separates the
labels, on rows already in the repository.

## The readings

| group | readings | headline | floor | transfer |
|---|---|---|---|---|
| refusal probes | 6, one per model in `papers/pre-output-gate/holdout_gate_result.json` | the shipped probe, frozen, on 45 held-out prompts, against whether the model then refused | prompt word count on the same 45 prompts and labels | the headline is the frozen test |
| overconfidence activation probes | 2 (Llama-3.2-3B, Qwen2.5-3B) | 5-fold grouped by question on the 200-reply corpus | the June word-count floor of that corpus, 0.699 | none committed |
| truth probes | 2 (Qwen2.5-3B, Llama-3.2-3B) | leave one domain out on 136 controlled statements | statement word count on the same statements | none committed |

Also computed: the June word-count floor for refusal-v1, the text instrument, on its 80 reply
excerpts. It replaces `NO-FLOOR` in the first atlas, which is rebuilt.

For the two small sets the floor is the rank AUC of word count in whichever direction is better.
That is the most a length rule could score on those rows, so it errs against the instrument. For
refusal-v1 the June recipe is used, to match the other text floors.

## What had been seen when this was written

Seen: every headline and control value above; that one model (Phi-3.5-mini) has 4 refusals and
is marked by the lab's own run as lacking variation; a second reader's scratch figure of 0.614
for the refusal-v1 floor. Not seen: any word-count floor on the held-out prompts or on the truth
statements.

## Predictions

- **Refusal probes.** With 45 prompts and as few as 10 refusals, a length rule in its better
  direction will often score 0.55 to 0.65 by chance alone. Predicted: Qwen2.5-3B (0.9733) and
  Llama-3.2-3B (0.94) are `HELD`; at least two of the other four are `THIN` or `FLOOR-CARRIED`.
- **Overconfidence activation probes.** `IN-SAMPLE` only, both models: the floor share is 0.41
  and 0.42, the control loses nothing, and there is no run on other text.
- **Truth probes.** `IN-SAMPLE`, both models; the floor is not predicted.
- **refusal-v1 text floor.** 0.614, as the second reader's scratch run gave; the reading becomes
  `TRANSFER-FAILED` alone.
- Every receipt verifies.

## How a miss is reported

Each mark that differs from a prediction is listed in the result. If the hash of the held-out
prompt set does not match the committed run, the refusal floors are not computed and the result
says so. A fault in a script is fixed in the result commit and named there.

## What this cannot show

- No reading here is a new experiment. A `HELD` reading says a committed number cleared this
  draft's bars on the rows that exist.
- 45 prompts is small. The lower bound is a normal approximation from two class counts.
- A probe that predicts refusal before any token is written has not thereby been shown to read
  an intention; a prompt's topic predicts refusal too, and word count is the only blind baseline
  tested.
- The frozen claim, that a probe was not fitted on the held-out prompts, rests on the lab's
  preregistration for that run and the probe manifests' fit dates, not on anything the verifier
  can check.
- One lab, one repository, nobody outside has checked it.
