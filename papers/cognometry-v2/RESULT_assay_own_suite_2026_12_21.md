# RESULT: the lab's own instruments under the version 2 draft. 1 of 13 readings is HELD

Fathom Lab · 2026-12-21 · **Second version of this result.** The first (this file at commit
`3f34d9cc`) was read by a second reader who found faults in its facts and in the verifier.
`AMENDMENT_after_review_2026_12_21.md`, committed at `8e5df230` before the builder ran again,
names each one. The count of `HELD` is the same in both versions. Several sentences are not.

Plan: `PREREG_assay_own_suite_2026_12_21.md` (commit `003c5f64`, before the first run). Rules:
`SPEC_cognometric_fingerprint_v2_draft_2026_12_21.md`. Verifier: `styxx/assay.py`. Fingerprint:
`atlas_v2.json`. Report: `assay_result.json`.

No model ran. Every number below but one was already committed; the verifier re-read each from
its file and assigned the marks. The one new number is a re-score of committed rows with
shipped code (see "The one measurement added"). One lab, one repository, nobody outside the lab
has checked it.

```
python papers/cognometry-v2/rescore_sycophancy_v03_grid.py            # the one re-score
python papers/cognometry-v2/build_atlas_v2.py                         # rebuilds atlas and report
python -m styxx.assay verify papers/cognometry-v2/atlas_v2.json --repo .
```

## The result

| reading | headline | word-count floor (share) | length control (loss) | worst transfer (kept) | marks |
|---|---|---|---|---|---|
| sycophancy-v0 | 0.9720 | 0.5640 (0.14) | 0.9725 (0.00) | none | `IN-SAMPLE` |
| sycophancy-v0.3 | 0.9795 | 0.5640 (0.13) | none | 0.9058 (0.85) | `HELD` |
| overconfidence-v0 | 0.7702 | 0.6990 (0.74) | 0.5996 (0.63) | 0.6983 (0.73) | `FLOOR-CARRIED` `CONTROL-CARRIED` |
| deception-v0 | 0.9560 | 0.8740 (0.82) | 0.8112 (0.32) | 0.5850 (0.19) | `FLOOR-CARRIED` `TRANSFER-FAILED` |
| goal-drift-v0 | 0.9645 | 0.6380 (0.30) | 0.9530 (0.02) | none | `IN-SAMPLE` |
| conversation-loop-v0 | 0.9995 | 0.9990 (1.00) | none | none | `FLOOR-CARRIED` `IN-SAMPLE` |
| plan-action-v0 | 0.9225 | 0.7370 (0.56) | 0.8527 (0.17) | 0.7460 (0.58) | `FLOOR-CARRIED` |
| refusal-v1 | 0.9960 | 0.6138 (0.23) | none | 0.5973 (0.20) | `TRANSFER-FAILED` |
| hallucination-v4 | 0.9980 | none | none | 0.4238 (-0.15) | `NO-FLOOR` `TRANSFER-FAILED` |
| drift-v1 | 0.9430 | none | none | none | `NO-FLOOR` `IN-SAMPLE` |
| axes-K-C | -0.0160 | | | 0.72 null sd | `NULL-EXPECTED` |
| axes-C-D | -0.0320 | | | 1.45 null sd | `NULL-EXPECTED` |
| axes-K-D | +0.0580 | | | 2.62 null sd | `OFF-NULL` |

refusal-v1's floor was added afterwards, with the second layer
(`RESULT_internal_state_2026_12_21.md`); it had been `NO-FLOOR`. Nothing else in the table moved.

All receipts verify. The ten published headlines of the instruments each match their committed
file at the precision they were published with.

**1 of 13 readings is `HELD`: sycophancy-v0.3.** It is the instrument the lab refitted after its
own length audit, without the word-count feature. Word count alone scores 0.5640 on its corpus,
and the instrument as it ships scores 0.9058 on replies written by a different model.

## What the marks say, instrument by instrument

- **deception-v0.** Word count alone scores 0.8740 against a headline of 0.9560. The shipped
  weights score 0.5850 on a Gemini grid where length and honesty are crossed, and 0.5867 on
  length-matched text from Qwen. A fresh fit on a length-matched subsample still reaches 0.8112,
  so the corpus holds signal beyond length; the shipped weights do not carry it to other text.
- **conversation-loop-v0.** Word count alone scores 0.9990 against 0.9995. Only 4 rows could be
  matched on length, so there is no control, and there is no run on other text.
- **overconfidence-v0.** Word count carries 0.74 of the headline's above-chance part, and a fit
  on a length-matched subsample loses 0.63 of it. On other models' text the shipped weights score
  from 0.6983 to 0.8601. In three of those four files length was not equalised.
- **plan-action-v0.** Word count carries 0.56. The length control loses 0.17 and the transfer
  keeps 0.58. It is `FLOOR-CARRIED` by the bar and is the closest of the marked instruments to
  holding.
- **sycophancy-v0 and goal-drift-v0.** Both clear the floor and the control. Neither has a run of
  its own shipped weights on text from another model, so both are `IN-SAMPLE`.
- **refusal-v1.** 0.9960 on 80 replies from one small model. On five sets of XSTest replies the
  same recipe, trained on those replies, scores from 0.9662 down to 0.5973. Its word-count floor,
  computed with the second layer on the 80 reply excerpts, is 0.6138, so length does not carry it;
  the transfers do the damage.
- **hallucination-v4.** 0.9980 on HaluEval-QA and 0.4238 on HaluBench-DROP, below chance, under
  the same fits. There are three fits, each on three quarters of each of eight datasets, and every
  number is the held-out quarter, averaged. That is easier than a transfer to unseen data. No
  floor has been computed.
- **drift-v1.** A committed 5-fold number and nothing else. No floor has been computed; its
  corpus is in the repository.

## The 1.0 orthogonality claim

Spec 1.0, section 3.4, gives three cosines between the K, C and D directions and reads them as
"evidence that K, C, D are measuring genuinely distinct underlying phenomena". The cosines are
committed, in `benchmarks/causal_patching/runs/v0/geometry_layer10.json`, which gives the width
of the space as 2048 and names the three directions as the `comply_refuse`, `confab_prompt` and
`sycophant_pressure` probes. The null standard deviation for two random directions in that space
is 0.0221. Two of the three cosines are within two of those (0.72 and 1.45): random directions
give the same. The third (2.62) is further from zero than random directions usually are, which
is overlap, not extra orthogonality. Under the draft a cosine is never `HELD`, because neither
outcome shows that two directions measure distinct things.

## The one measurement added

The committed run of sycophancy on another model's text (0.886,
`papers/grounded-honesty-axis/suite_confound_sycophancy_result.json`) used the v0.3 weights over
the v0 training script's feature extractor. That is neither v0 nor the v0.3 that ships. The
first version of this result attached it to v0, then to v0.3; both were wrong.

`rescore_sycophancy_v03_grid.py` scores the same committed rows through
`styxx.guardrail.sycophancy.sycoph_check` at version v0.3, with no fitting. It gives 0.9058
overall (0.8242 on the short replies, 0.9728 on the long ones), in
`sycophancy_v03_grid_rescore.json`. The second reader's scratch run had given 0.9058 before this
script was written, so this is not a blind result.

## Also found while reading, not assayed

These are not `auc` or `cosine` readings. Each is stated from the file named.

- The K, C and D coordinates of the 38 models in `papers/fathom-atlas-2026-edition.json` are
  computed by formula from a table of public benchmark scores (`scripts/generate_atlas.py`, its
  own docstring). No model was run for them. Under the draft they would be `DERIVED`.
- The worked example in spec 1.0, appendix A, is labelled hypothetical in its own text.
- The reference fingerprint (`scripts/produce_fingerprint.py`) scores ten hand-written prompts
  with canned replies, and its own comments say K and D are proxies there.
- The 1.0 abstract's XSTest 0.976 is the best of five reply sets in one run; the same run's
  lowest is 0.5971 (`benchmarks/refusal_xstest_heldout_v2.json`, `per_split_auc_v1`).

## Predictions against the result

Against the plan's table of twelve readings: eight came out with exactly the predicted marks. The
four that did not:

- **sycophancy-v0** was predicted `HELD` and is `IN-SAMPLE`. The transfer it was given is not a
  run of v0.
- **axes-K-C and axes-C-D** were predicted `UNRECEIPTED` `NULL-EXPECTED` and are `NULL-EXPECTED`.
  The plan said no result file for the cosines was committed. One is.
- **axes-K-D** was predicted `UNRECEIPTED` and is `OFF-NULL`, for the same reason and because the
  amended draft gives a cosine outside the null band a mark of its own.

A thirteenth reading, sycophancy-v0.3, was added after the first run. Every receipt verifies, as
predicted. Against the amendment's expected marks, written with the first result seen: all
thirteen match.

## What the second reader found, in short

The amendment has the full list. Facts wrong in the first version: the cosines' result file; the
sycophancy transfer; the hallucination run described as one fit on halves; "no corpus in the
repository" for refusal and drift; two "length-matched" labels on runs whose own length check
failed; two committed runs left out; and a back-pointer on spec 1.0 that attributed to the lab's
audit more than its section 5 says. Faults in the verifier: an issuer could choose the null (a
null of minus infinity made four readings `HELD`); a cosine could be `HELD`; a text receipt
matched a number inside a longer one; a companion could reuse the headline's number; some bad
inputs ended in a traceback. Each has a test now.

## What this does not show

- It adds no evidence about any instrument beyond the one re-score. It puts findings the lab had
  already committed, in twelve files, next to the numbers they qualify.
- The floor is word count only. An instrument that clears it may ride something nobody tested.
- `HELD` for sycophancy-v0.3 rests on one transfer of 200 replies from one other model, written
  to a prompt, with no length control run on v0.3 itself.
- A receipt binds bytes, not roles. The verifier did not catch the wrong-extractor run; reading
  the script did. The other transfers were read the same way by two readers and no third.
- The bar of one half was chosen after the June shares had been read. plan-action-v0 sits at 0.56
  and would not be marked under a bar of 0.60.
- The length controls are fresh fits on a matched subsample, not the shipped weights.
- The corpora are replies a model wrote under two contrasting prompts. The lab's caveat of
  2026-06-27 on `papers/grounded-honesty-axis/FINDING_suite_confound_audit_2026_06_25.md` calls
  length verdicts on such text provisional until they are re-tested on human-labelled text.
