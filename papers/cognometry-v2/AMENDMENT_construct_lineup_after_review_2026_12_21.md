# AMENDMENT: what a second read of the construct lineup found

Fathom Lab · 2026-12-21 · Amends `RESULT_construct_lineup_2026_12_21.md` (first version at
`886303fc`) and `build_atlas_construct_lineup.py`. `PREREG_construct_lineup_2026_12_21.md` is
left as sealed at `d69ce7ef`; what it got wrong is listed here.

A second reader recomputed both tables, the pairing counts under both statistics and the
bootstrap with separate code, taking only the scores from the shipped checks. **No number
differed**, and the sealed rules were applied as written. What changed is how much the result
can carry.

## Wrong in the plan (left as sealed, corrected here)

1. **"None of them was fitted on" these replies** is true and leaves out what matters. Each grid
   was generated from the same two system prompts as its own instrument's fitting corpus, plus a
   length rule, by another model. Three grids use that corpus's own items (50 of 50 for
   deception, overconfidence and plan-action; 3 of 50 for sycophancy). The diagonal therefore
   had a head start over every other cell. I had read the generating script before writing the
   plan and did not draw the consequence.
2. **"Nobody has checked the instruments against each other."** The lab did, in April, on its
   fitting corpora: `scripts/analyze_fingerprint_geometry.py` and a pinned test in
   `tests/test_attack_v0.py` record that the sycophancy, deception and overconfidence
   instruments fire together. And `benchmarks/cognometric_basis_v0.json` covers deception,
   overconfidence, refusal and sycophancy, not this plan's four.
3. **"This holds length fixed by design."** The levels are instructed lengths. Inside a level,
   word count still separates the labels on three of the four grids.
4. The gap and its bootstrap are in the sealed code and not in the plan's list of secondaries.

## Wrong or missing in the first version of the result

1. **The title and summary said the instruments "are told apart" without the head start.** The
   new title says what was shown: each instrument knows its own fitted contrast best.
2. **"The first set-level test in this work to come out positive."** Lineups in the probe layer
   passed too. It is the first to pass with both statistics fixed beforehand.
3. **"The overconfidence instrument's own score is mostly carried by word count" and
   "length-bound."** Wrong. Word count alone is high on that grid, which is why the verifier
   marks the reading `FLOOR-CARRIED`. The instrument scores 0.8396 without its length features
   and 0.8578 with word count matched.
4. **"Plan-action misses the rule narrowly."** With word count matched the deception instrument
   ties it (0.857 against 0.866). It is not a near miss of being ahead.
5. **Prediction 1 was scored "half held."** It was one prediction and it did not hold.
6. **"These files cannot separate an unspecific instrument from an impure contrast."** They can
   say more than that: each strong stranger cell falls to near chance when one named feature is
   left out. The table is in the result now.
7. **"Stay near chance"** for the overconfidence and plan-action instruments off their grids:
   within about 0.11 of chance is what the numbers support.
8. The raw table differs from the level table in two ways, not one. The June comparison left
   overconfidence out. Sycophancy's strongest stranger was not read in its better direction.

## The atlas

- The frozen pins named only the weights. A reading's score also depends on the feature
  extractor and the check, so an edit to a lexicon would have changed a "frozen" reading without
  touching a pin. All of them are pinned now.
- `fitted_on` states the shared system prompts and the shared items.
- All four construct lines now say the label is an instruction given to the writer.
- No mark changed: three `HELD`, one `FLOOR-CARRIED`, none `STRANGER-MATCHED`.

## What did not change

The sealed rule and its count: two of four instruments, sycophancy and overconfidence, are ahead
of their strongest stranger. The lineup: the single best of 24 pairings under both statistics.
Both survive matching word count.
