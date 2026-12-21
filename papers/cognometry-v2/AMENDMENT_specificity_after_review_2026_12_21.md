# AMENDMENT: what a second read of the lineup found

Fathom Lab · 2026-12-21 · Amends `RESULT_specificity_2026_12_21.md` (first version at
`2c932dbc`), spec section 5f and `styxx/assay.py`. `PREREG_specificity_2026_12_21.md` and
`analyze_specificity.py` are unchanged since they were sealed at `c95eb323`.

A second reader recomputed every table, every pairing count, the bootstrap, the leave-one-out
and the simulation with separate code. **No number differed.** The sealed rule was applied as
written. What follows is what the first version said that it should not have, and what it left
out.

## Wrong in the plan (left as sealed, corrected here)

1. **"Only what is specific to a probe and its own model moves the count."** True only when
   probe quality and target difficulty add. If the better probes belong to the more predictable
   models, the true pairing scores high with no probe reading anything of its own model. The p
   is still exact for "the probes are interchangeable"; a low p does not by itself show
   ownership. The plan's made-up data gave every probe the same quality, so it could not show
   this. `simulate_lineup_addendum.py` does: 0.1675 and 0.1425 of runs pass when quality and
   predictability are aligned, 0.0025 and 0.0125 when reversed, 0.045 and 0.0625 when quality
   differs alone.
2. **The made-up null was misnamed.** "Probes read the prompt only" should read "probes read
   only what all models share". A probe that reads only the prompt but has learned its own
   model's habits belongs with the scenarios where the probes carry something of their own; the
   plan's own section on habits says as much.
3. **"Can see a moderate effect at this size"** was drawn from made-up tables whose shortest row
   had 76 scored pairs in a typical run. The real primary rows have 74, 57, 35, 72, 21 and 19.
4. **"What has been seen" left two things out.** gemma's matched control (0.3125 on 16 pairs,
   committed, under the 20-pair minimum so not in the atlas) was known. And the six own cells of
   the crowd table were known in nearly identical form as the third layer's matched controls;
   only the thirty stranger cells were new. Both omissions cut against a pass.
5. **Prediction 3** did not say which label.

## Wrong or missing in the first version of the result

1. **It called the passes "looser" and the primary "the strictest of the six", chosen "for those
   reasons".** The plan made the crowd table primary because the raw direction was known and
   because of the harm-level worry, and named the label without argument. "Strictest" was
   framing added afterwards. It is gone.
2. **"These files cannot say which."** They say something. The null needs the 74 unlabelled
   replies dropped and the labels on which judges and rule differ; undo either and the primary
   passes. The table is now in the result, labelled post hoc.
3. **It did not say the passes depend on the statistic.** Under a rank sum inside rows, three of
   the five stop passing. Now in the result.
4. **"The primary table is also the shortest one."** It has the two shortest rows; its total of
   scored pairs is about that of the prompt-shown crowd table, which passed.
5. **"Found wrong on 19 of 237 rows"** described the third layer's label, not this one. Against
   this result's primary label the rule differs on 8 open rows; the larger difference is the 46
   open rows the judges left without a label.
6. **"gemma's does not beat strangers once the crowd is fixed, under any label."** Under the
   phrase rule it beats one of five.
7. **"No single model makes the null"** was true and incomplete: without Phi it is one pairing
   short of the bar, and without gemma and Phi it passes at 1 of 24.
8. **"This split was seen in the data, not predicted," with the matched controls offered as if
   they agreed independently.** The crowd diagonal is the matched control with coarser levels.
   It is the same quantity, not corroboration.
9. **The bootstrap interval leaned positive** (median of draws 0.1064 against an estimate of
   0.0784). The reflected interval is now beside it.
10. **"The own probes are ahead of the strangers in all six tables"** is true of the means only.

## The verifier

A fingerprint could dodge `STRANGER-MATCHED` in ways the first tests did not cover.

- **Rounding.** A receipt agrees at the stated precision. A headline stated as 0.78 over a file
  value of 0.7794, beside a tied stranger stated in full, was not marked. A stranger now matches
  when it is within half a unit of the coarser of the two stated precisions.
- A stranger's value must lie between 0 and 1. `strangers` on a cosine reading is refused, and
  a malformed list is refused on a reading that is at its null. The same `from` twice is refused
  whatever its case or spacing.
- **Not fixable by a verifier, now stated in 5f and to be checked by a reader:** an issuer can
  list only weak strangers, and a stranger's receipt can point at a cell that was not scored on
  the headline's rows.

No mark of any committed reading moved. The earlier layers' committed assay results regenerate
unchanged.

## What did not change

The sealed rule, the primary's numbers and its reading by that rule: the lineup does not pick
the owners (121 of 720, p 0.1681).
