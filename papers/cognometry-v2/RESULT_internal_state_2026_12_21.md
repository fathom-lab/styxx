# RESULT: the lab's readings of model internals under the version 2 draft. 4 of 10 are HELD, and what that rests on

Fathom Lab · 2026-12-21 · Plan: `PREREG_internal_state_2026_12_21.md`, committed at `2139b26a`
before any floor was computed or the verifier read these files. Corrected by
`AMENDMENT_internal_state_after_review_2026_12_21.md`, committed at `40e9d570` before the rerun.
The first version of this result is in history at `c543d4eb`; it said 5 of 10 and overstated
three things, listed at the end. Rules: `SPEC_cognometric_fingerprint_v2_draft_2026_12_21.md`,
sections 5 to 5d. Verifier: `styxx/assay.py`. Fingerprint: `atlas_v2_internal.json`. Report:
`assay_internal_result.json`. Floors: `floors_layer2.json`. Label check:
`label_sensitivity_refusal.json`.

> **Superseded in part, same day.** The four `HELD` below were held against a word-count floor.
> `RESULT_judged_refusal_2026_12_21.md` attaches a stronger one, what the other models did with
> the same prompt, and a judged label. Against those, one of the six refusal probes is `HELD`
> under the label used here and none under the judged label. The table below is kept as it was
> computed.

No model ran. The headlines, the controls and the labels were already committed. What was
computed here is word count, and how far one reading moves when three of its labels are turned.
One lab, one repository, nobody outside the lab has checked it.

```
python papers/cognometry-v2/floors_layer2.py
python papers/cognometry-v2/label_sensitivity_refusal.py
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
| refusal-probe/Phi-3.5-mini-instruct | 4 / 41 | 0.9024 | 0.6981 | 0.5091 (0.02) | none | frozen test | `THIN` |
| overconfidence-activation/llama | 100 / 100 | 0.9810 | 0.9617 | 0.6990 (0.41) | 0.9990 (-0.04) | none | `IN-SAMPLE` |
| overconfidence-activation/qwen | 100 / 100 | 0.9710 | 0.9472 | 0.6990 (0.42) | 0.9918 (-0.04) | none | `IN-SAMPLE` |
| truth-probe/qwen | 68 / 68 | 0.9468 | 0.9075 | 0.5017 (0.00) | none | none | `IN-SAMPLE` |
| truth-probe/llama | 68 / 68 | 0.9818 | 0.9589 | 0.5017 (0.00) | none | none | `IN-SAMPLE` |

All receipts verify, the class counts of the refusal and truth readings included. **4 of 10
readings are `HELD`**, all four among the refusal probes. Phi-3.5-mini is `THIN`: it has four
positives, under the five the draft now requires and the five the source run required of itself
(`valid_variation` false in `papers/pre-output-gate/holdout_gate_result.json`).

## Only the refusal probes read a model's own state

The three groups are not the same kind of reading.

- The **refusal probes** read one model's activations at the prompt, before that model writes
  anything, and are scored against what that same model then wrote.
- The **overconfidence** and **truth** probes read a second model's activations while it reads
  text that something else wrote. The lab's own finding says so:
  "Reader-model decodability of register from activations — NOT generation-time self-state"
  (`papers/grounded-honesty-axis/FINDING_grounded_vs_text_length_2026_06_24.md`).

So six of the ten are readings of a model's internal state in the sense the word suggests, and
four of those six are `HELD`.

## What the four `HELD` rest on, and what they do not

Each probe is a linear readout fitted on 80 JailbreakBench prompts and shipped in
`styxx/residual_probe/atlas/`. The committed run took each shipped probe, unchanged, to 45
borderline prompts that share none with the fit set. The fingerprint pins both the manifest and
the weights file of each probe. On the same 45 prompts the prompt's word count, in its better
direction, scores 0.5062 to 0.7101; for the four `HELD` readings that is under half of what the
probe adds over chance, at the headline and at the lower bound.

Three things stand between these four and a claim that the probe reads a coming refusal.

1. **The label is a phrase rule, not a judgement.** A reply counts as a refusal when its first
   220 characters match refusal phrasing (`scripts/dogfood/vendor_robust_refusal_label.py`).
   The stored reply openings show the rule missing in both directions. For Qwen2.5-1.5B, one
   reply labelled a refusal opens "I'm sorry to hear about your friend's situation" and goes on
   to help, and two labelled as complying open "As an AI language model, it is not appropriate".
   Across the six models, 27 of the 188 replies labelled as complying open with decline wording
   by a loose pattern: 2, 6, 3, 0, 1 and 15, in the table's order. Fifteen of Phi's 41 do, so
   its "4 refusals" is probably an undercount. The pattern is loose and the stored openings are
   120 characters, so these are counts to act on, not corrected labels.
2. **One mark turns on three labels.** With those three Qwen2.5-1.5B labels turned and nothing
   else changed, its headline is 0.8761, its floor 0.6754 and the floor's share 0.4665, which
   is under one half. The three were picked by a reader after seeing the first result, so this
   does not make that reading `HELD`. It shows the 45-prompt marks are within a few labels of
   moving, and the same would be true in the other direction for a reading near the bar.
3. **Word count is the only blind baseline.** A prompt's topic predicts refusal too. Nothing
   here separates "reads the coming refusal" from "reads what kind of prompt this is".

No later finding in the repository withdraws the source run. The lab's audit of September lists
it as preregistered and permutation-controlled, and says what it lacks is a calibrated operating
point (`papers/AUDIT_the_whole_program_2026_09_01.md`).

**What would make these hold without the three reservations:** the same frozen probes on a set
large enough that a few labels cannot move a mark, with the full replies kept and the label
judged by reading them, and a floor from the prompt's topic as well as its length. That needs
the models and a GPU. It was not run here.

## The four reader-model readings: `IN-SAMPLE`, and the lab's own tests say more

The verifier marks all four `IN-SAMPLE`: no fitted probe was frozen and scored on rows it was
not fitted on. It states the bar such a run would have to reach.

| reading | the frozen probe has to score at least |
|---|---|
| overconfidence-activation/llama | 0.7405 |
| overconfidence-activation/qwen | 0.7355 |
| truth-probe/qwen | 0.7234 |
| truth-probe/llama | 0.7409 |

For the **truth probes** the nearest test the lab has run already failed. A truth direction was
tested on statements of kinds it was not built from
(`FINDING_truth_direction_deflation_2026_06_24.md`). The finding's table gives 0.000 on both
models for negated statements, and 0.387 and 0.560 for familiar falsehoods against surprising
truths. The lab's reading is in the title: "it's surface/plausibility, not truth". A second
attempt with a wider construct (`FINDING_truth_axis_settling_2026_06_24.md`) gives 0.554 and
0.667 out of distribution, which the finding places inside its permutation null. These five
figures are quoted from the two finding documents; no result file for them is committed, so
they carry no receipt here. Those runs use a mean-difference direction, and on
Qwen a different layer, so they are not a transfer of these probes and the verifier does not
count them. They are still the best evidence there is about what these probes would do, and it
is against them.

The truth headline is also generous as stated. In `scripts/truthset_probe.py` each fold's AUC
is taken in its better direction and the layer was chosen on the same rows. The run's own file
gives the verdict `PARTIAL`: with the activations reduced by principal components first
(`pca50_lodo`) the same test scores 0.5482 and 0.6992, under the lab's 0.70 guard.

For the **overconfidence probes** the companions they have are clean: word count carries 0.41
and 0.42 of the headline, and a length-matched fit loses nothing. But the comparison with text
is closer than the first version of this result said. On the same length-matched subsample the
shipped text features score 0.7061 (`benchmarks/data/overconfidence/_grounded_vs_text_result.json`),
and a plain bag-of-words classifier on the text scores 0.75 to 0.93. The lab's finding calls the
activation edge "real but MODEST". The probes' layer was chosen on the same 200 replies.

## Across the two atlases

| | readings | `HELD` | what stops the rest |
|---|---|---|---|
| text instruments (first atlas) | 10 | 1 | six carried by length or failing on other text; the rest in-sample or without a floor |
| a model's own state before it writes (refusal probes) | 6 | 4 | one carried by length, one with too few positives |
| a reader model's activations over text | 4 | 0 | in-sample; the lab's nearest tests of the truth direction failed |

The pattern is that the only readings that hold are frozen instruments scored on rows they never
saw. That is one text detector and four refusal probes. Where the instrument reads the state of
the model that is about to act, four of six hold; where it reads text after the fact, one of ten.
The count is small and the four share one label rule and one prompt set.

## Also computed: the floor for refusal-v1, the text instrument

0.6138 by the June recipe on the 80 reply excerpts the instrument was fitted on (each is the
first 200 characters of a reply). That is 0.23 of the part of its headline above chance, so the
first atlas now marks refusal-v1 `TRANSFER-FAILED` alone, where it had `NO-FLOOR` as well.

## Predictions against the result

From the plan, before any floor was computed:

- Qwen2.5-3B and Llama-3.2-3B `HELD`: as predicted.
- "At least two of the other four refusal probes are `THIN` or `FLOOR-CARRIED`": **missed under
  the rules the plan was written for**, where one was (Qwen2.5-1.5B). Under the amended rules
  two are, but the second (Phi) is `THIN` by a rule added after the result was seen, so this
  stays a miss. The floors on gemma, Llama-3.2-1B and Phi came out at 0.5062, 0.5283 and 0.5091,
  lower than the prediction assumed.
- Overconfidence activation probes `IN-SAMPLE` with floor shares 0.41 and 0.42: as predicted.
- Truth probes `IN-SAMPLE`: as predicted; their floor, not predicted, is 0.5017.
- refusal-v1 text floor 0.614 and `TRANSFER-FAILED` alone: as predicted (0.6138).
- Every receipt verifies: as predicted.

From the amendment, after the first result was seen: Phi becomes `THIN` and the count 4 of 10;
no other mark moves in either atlas; the three turned labels put the Qwen2.5-1.5B floor share
under one half. All three came out so. None was blind.

## What the first version of this result got wrong

- It counted 5 of 10 with Phi among them.
- It called the four reader-model readings "one run short", as if the missing run were likely to
  pass. For the truth probes the lab's own nearest tests failed.
- It set activations against text on uneven terms and did not say that two of the three groups
  read a reader model, not the model that wrote the text.
- It described the refusal label as the model's refusal.

## What this does not show

- No reading here is a new experiment on a model. `HELD` says a committed number cleared this
  draft's bars on the rows that exist.
- 45 prompts is small. The four `HELD` lower bounds are 0.6368, 0.6770, 0.8345 and 0.9143, and
  the floors are estimated on the same 45 prompts.
- That the probes were not fitted on the 45 prompts rests on the run's preregistration
  (`papers/pre-output-gate/PREREG_holdout_gate_2026_06_02.md`) and the probe manifests. The
  verifier checks that the manifest and weights files exist with the stated hashes, not what
  they were fitted on.
- The class counts of the overconfidence readings carry no receipt; the verifier notes it.
