# ERRATUM: one wrong number in the July 2026 consistency result

Fathom Lab, 2026-12-15. This corrects two sentences, on lines 26 to 28, of
`RESULT_consistency_oscillation_2026_07_23.md` in this folder. That file is certified, so it is left unedited, and the
row for this folder in `papers/INDEX.md` points here. The experiment was not run again.

## the wrong number

The result says that setting theta to 0 inside the trained FREE model drops the long-comparison accuracy "by 0.5143,
versus 0.0 on the adjacent model".

**The second number is wrong. It is 0.5143, not 0.0.** The receipt, `consistency_oscillation_result.json`, has:

| leaf | value |
|---|---|
| `result.within_model_reliance_cmp_long` | 0.5143 |
| `result.within_model_reliance_cmp_adj` | 0.5143 |
| `result.gap_long` (separately trained models) | 0.5143 |
| `result.gap_adj` (separately trained models) | 0.0 |

The only result leaf that holds 0.0 is `gap_adj`, which is a different measure.

## what changes

The next sentence says: "Trained-from-scratch and within-model measures point the same way." That is true of the long
comparison only.

- **Separately trained models:** a model trained without oscillation compares adjacent facts perfectly and falls to
  0.4857 at distance. This stands. It is the evidence that the deficit depends on distance.
- **Oscillation switched off inside a trained model:** the cost is the same at both distances. This shows that the
  trained FREE model relies on theta. It does not show that the reliance depends on distance.

## what does not change

The verdict, SUPPORT. The frozen rule needs the controls to pass, `gap_long` of at least 0.20 (it is 0.5143) and a
clamped long accuracy of at most 0.65 (it is 0.4857). The plan also requires the two measures to point the same way on
the FREE long model. The code does not check that last condition, but it holds.

## the certificate passed the wrong number

`CERT_consistency_oscillation.json` marks this 0.0 VERIFIED. The checker accepts a decimal when some leaf of the receipt
holds its value, and the leaf it recorded here is `config.seeds[0]`, a random seed. Run again on 2026-12-15 with styxx
8.0.3, the checker still matches the number to the seed and still returns OATH-HELD.

So a certificate of this kind shows that a number occurs in the receipt. It does not show that the sentence around the
number is true.

In the 241 certificates committed under `papers/` at `c81a5f65`, 69 of 6,890 VERIFIED numbers are bound to a seed value
on a line that never says "seed". Some of these are honest seed columns in a table. They were not judged one by one, so
69 is not a count of errors.

## how it was found

In a check of 28 studies whose plan and result share one commit
(`papers/NOTE_plan_and_result_in_one_commit_2026_12_15.md`). Nobody outside the lab has repeated the experiment or this
check.
