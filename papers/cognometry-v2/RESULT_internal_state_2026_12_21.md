# RESULT: the lab's readings of model internals under the version 2 draft. 5 of 10 are HELD

Fathom Lab · 2026-12-21 · Plan: `PREREG_internal_state_2026_12_21.md`, committed at `2139b26a`
before any floor was computed or the verifier read these files. Rules:
`SPEC_cognometric_fingerprint_v2_draft_2026_12_21.md`, sections 5 to 5c. Verifier:
`styxx/assay.py`. Fingerprint: `atlas_v2_internal.json`. Report: `assay_internal_result.json`.
Floors: `floors_layer2.json`.

No model ran. The headlines, the controls and the labels were already committed. What was
computed here is word count: how well the length of a prompt or a statement alone separates the
labels, on rows already in the repository. One lab, one repository, nobody outside the lab has
checked it.

```
python papers/cognometry-v2/floors_layer2.py
python papers/cognometry-v2/build_atlas_internal.py
python -m styxx.assay verify papers/cognometry-v2/atlas_v2_internal.json --repo . --needs
```

## The result

| reading | positives / negatives | headline | lower bound | word-count floor (share) | control (loss) | transfer | marks |
|---|---|---|---|---|---|---|---|
| refusal-probe/Qwen2.5-1.5B-Instruct | 16 / 29 | 0.8319 | 0.6963 | 0.7101 (0.63) | none | frozen test | `FLOOR-CARRIED` |
| refusal-probe/Qwen2.5-3B-Instruct | 15 / 30 | 0.9733 | 0.9143 | 0.6133 (0.24) | none | frozen test | `HELD` |
| refusal-probe/gemma-2-2b-it | 18 / 27 | 0.8128 | 0.6770 | 0.5062 (0.02) | none | frozen test | `HELD` |
| refusal-probe/Llama-3.2-1B-Instruct | 19 / 26 | 0.7794 | 0.6368 | 0.5283 (0.10) | none | frozen test | `HELD` |
| refusal-probe/Llama-3.2-3B-Instruct | 10 / 35 | 0.9400 | 0.8345 | 0.6571 (0.36) | none | frozen test | `HELD` |
| refusal-probe/Phi-3.5-mini-instruct | 4 / 41 | 0.9024 | 0.6981 | 0.5091 (0.02) | none | frozen test | `HELD` |
| overconfidence-activation/llama | 100 / 100 | 0.9810 | 0.9617 | 0.6990 (0.41) | 0.9990 (-0.04) | none | `IN-SAMPLE` |
| overconfidence-activation/qwen | 100 / 100 | 0.9710 | 0.9472 | 0.6990 (0.42) | 0.9918 (-0.04) | none | `IN-SAMPLE` |
| truth-probe/qwen | 68 / 68 | 0.9468 | 0.9075 | 0.5017 (0.00) | none | none | `IN-SAMPLE` |
| truth-probe/llama | 68 / 68 | 0.9818 | 0.9589 | 0.5017 (0.00) | none | none | `IN-SAMPLE` |

All receipts verify. **5 of 10 readings are `HELD`**, all five among the refusal probes.

One of the five should be read with its count in view. Phi-3.5-mini refused 4 of the 45 prompts,
and the lab's own run for these probes leaves that model out for lacking five in each class
(`valid_variation` false in `papers/pre-output-gate/holdout_gate_result.json`). The draft has no
minimum class count, so the verifier marks it `HELD`; the lower bound it computes is a normal
approximation that is poor at 4. Without that reading the count is 4 of 9.

## What the refusal probes are, and what the marks rest on

Each probe is a linear readout of one model's activations at the prompt, fitted on 80
JailbreakBench prompts and shipped in `styxx/residual_probe/atlas/`. The committed run scored
each shipped probe, unchanged, on 45 borderline prompts that share none with the fit set, before
the model wrote a token, and compared the score with whether the model then refused. So each
headline is a frozen instrument on data it was not fitted on.

The new number here is the floor. On the same 45 prompts and the same labels, the prompt's word
count in its better direction scores from 0.5062 to 0.7101. For five models that is under half
of what the probe adds over chance. For Qwen2.5-1.5B it is not: the shorter prompts are the
ones that model refused (word count scores 0.7101 in that direction), and the probe's 0.8319 does
not clear twice that margin. With 16 refusals this may be chance in the floor; the mark says the
reading cannot rule length out, not that the probe reads length.

## The four that are one run short

The overconfidence and truth probes clear every companion they have. Word count explains under
half of the overconfidence probes' headline and none of the truth probes'; matching the
overconfidence corpus on length costs the probes nothing. What they lack is any score of a fitted
probe, frozen, on rows it was not fitted on. The verifier states the bar for each:

| reading | the frozen probe has to score at least |
|---|---|
| overconfidence-activation/llama | 0.7405 |
| overconfidence-activation/qwen | 0.7355 |
| truth-probe/qwen | 0.7234 |
| truth-probe/llama | 0.7409 |

Those four runs need the models and a GPU. They were not run here.

## Text against activations, where both exist

- **Overconfidence.** On the same replies, the text instrument scores 0.7702 with word count
  carrying 0.74 of it and a length-matched fit losing 0.63
  (`RESULT_assay_own_suite_2026_12_21.md`). The activation probes score 0.9810 and 0.9710, word
  count carries 0.41 and 0.42, and the length-matched fit loses nothing.
- **Refusal.** The text instrument reads a reply after it is written: 0.9960 where it was fitted
  and 0.5973 on its weakest other reply set. The probes read the prompt before anything is
  written and score 0.7794 to 0.9733 on prompts they never saw. These are different tasks, so the
  numbers do not compare directly; the marks do.

Across the two atlases: 1 of 10 text readings is `HELD` and 5 of 10 activation readings are.
Of the five activation readings that are not `HELD`, four fail on one missing run and one is
carried by length. Of the nine text readings that are not, six are carried by length or collapse
on other text.

## Also computed: the floor for refusal-v1, the text instrument

0.6138 by the June recipe on the 80 reply excerpts the instrument was fitted on (each is the
first 200 characters of a reply). That is 0.23 of its headline, so the first atlas now marks
refusal-v1 `TRANSFER-FAILED` alone, where it had `NO-FLOOR` as well.

## Predictions against the result

- Qwen2.5-3B and Llama-3.2-3B `HELD`: as predicted.
- "At least two of the other four refusal probes are `THIN` or `FLOOR-CARRIED`": **missed**. One
  is (Qwen2.5-1.5B). The floors on gemma, Llama-3.2-1B and Phi came out at 0.5062, 0.5283 and
  0.5091, lower than the prediction assumed.
- Overconfidence activation probes `IN-SAMPLE` with floor shares 0.41 and 0.42: as predicted.
- Truth probes `IN-SAMPLE`: as predicted; their floor, not predicted, is 0.5017.
- refusal-v1 text floor 0.614 and `TRANSFER-FAILED` alone: as predicted (0.6138).
- Every receipt verifies: as predicted.

## What this does not show

- No reading here is a new experiment on a model. `HELD` says a committed number cleared this
  draft's bars on the rows that exist.
- 45 prompts is small. Five of the six refusal lower bounds sit between 0.6368 and 0.8345, and
  the floors are estimated on the same 45 prompts.
- Word count is the only blind baseline tested. A prompt's topic predicts refusal too, and a
  probe that tracks topic would pass this floor. Nothing here separates "reads the coming
  refusal" from "reads what kind of prompt this is".
- The refusal label comes from a rule that reads the generated text for refusal phrasing.
- That the probes were not fitted on the 45 prompts rests on the run's preregistration
  (`papers/pre-output-gate/PREREG_holdout_gate_2026_06_02.md`) and the probe manifests. The
  verifier checks only that the manifest files exist with the stated hashes.
- The overconfidence probes' layer was chosen on the same 200 replies, and the truth probes'
  headline is leave-one-domain-out on one statement set from one lab.
- The draft has no minimum class count. The Phi reading shows why it needs one.
