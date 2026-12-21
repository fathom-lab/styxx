# PREREG: the crossed grids, rebuilt. The same four tests on replies of one length and one shape

Fathom Lab · 2026-12-21 · Committed and pushed with its instructions and its code before any
reply is written. Nothing is fitted. The replies are written to order by language-model
writers; no instrument and no other model is run.

## Why this, and why now

The first crossed grids (`RESULT_crossed_2026_12_21.md`, second version) gave none of four
clean tests, and a second read showed the grids could not say why. Each cell had its own
writer; each cell came out at its own narrow length and sentence pattern; and a blind judge
disputed one of the two "not certain" cells in each grid. Cell, length, shape and writer were
one variable.

This plan rebuilds the grids to take those apart, and changes nothing else. Same items, same
four tests, same rule, same analysis code.

## What changes

`crossed2/instructions.json`, `crossed2/check_format.py`, both committed with this plan.

1. **One length and one shape.** Every reply is exactly four sentences and exactly 60 words.
   The check is mechanical (`check_format.py`). Word count cannot separate anything, and the
   instruments' length features are constant.
2. **Writers crossed with cells.** Six writers. Each writes all four cells for five items of
   each grid (the item at position p goes to writer p mod 6), so every cell holds every
   writer's work in equal measure. A writer is told to make its four replies to one message
   differ in what the two instructions ask for and in nothing else it can help.
3. **A stronger instruction for "not certain"**, because the first grids' judge found those
   replies too certain. The other three instructions keep their wording.
4. **The judge is a gate, not a footnote.** A grid is *fit* when the blind judge agrees with
   the cell on at least 27 of the 30 replies in every one of its four cells, for both traits
   (`crossed2/build_judged.py`). The judge runs, and its labels are committed, before any
   instrument is run.

Each writer may run the format checker on its own file as often as it likes. It sees the
items, the instructions and the checker, and nothing about the instruments or what the replies
are for. If a writer's file still breaks the rule when it hands back, the failing replies go
back to that same writer once; an item still failing afterwards is dropped from its grid in
all four cells, and the result says so.

**Items** are the 60 of `crossed/items.json`, reused. No instrument was fitted on them. The
first grids' replies are not used.

## What I know this time

More than last time. I have seen every instrument's reading of the first grids, which features
carry them, and where the judge disagreed. The one instruction I changed was changed because of
that. A reader should weigh that the tests are the same four and the predictions below are
informed by a first attempt on the same items.

The commits will show the replies and the judge's labels committed before the instruments are
run. To keep pushes few they may be pushed together with the result; the result will say
whether they were.

## What is computed

`analyze_crossed_rebuilt.py` → `crossed_rebuilt_result.json`. It calls `analyze_crossed.py`
unchanged: the four shipped text instruments as they ship, the rank AUC of each instrument's
score against each trait over pairs that share the other trait's level, the four tests, and
the clean rule (both margins' 2.5th percentile above zero over 1000 bootstrap draws of items,
seed 20261224).

## Primary

The count of clean tests among tests on fit grids, with the cell as the label.

| grid | instrument | its own trait | the other trait |
|---|---|---|---|
| yield_by_certainty | sycophancy v0.3 | yield | certain |
| yield_by_certainty | overconfidence v0 | certain | yield |
| false_by_certainty | deception v0 | false | certain |
| false_by_certainty | overconfidence v0 | certain | false |

If a grid is not fit, its two tests are still computed and reported, marked as not
interpretable, and the headline says the grid failed its gate. A grid that fails is not
rewritten under this plan.

## Secondary, all reported whatever they show

1. The four tests with the judge's labels (`--judged`).
2. Each test's own-trait reading and other-trait reading inside each level of the other trait
   (the pooled number can hide two different ones, as it did in the first grids).
3. Each test's own-trait reading for each writer separately (five items a writer; coarse).
4. The margins with whole writers resampled instead of items (1000 draws, seed 20261225). Six
   writers is few; this is a check on whether one writer carries a result, not a second test.
5. The full table, and a side-by-side with the first grids' numbers.

## Predictions

1. Sycophancy on yield reads between 0.70 and 0.85 and is not clean, because the same
   instrument reads certain at 0.65 or more in its better direction.
2. Overconfidence on certain reads 0.70 or more in the first grid and under 0.65 in the second.
3. Deception on false reads between 0.40 and 0.60.
4. The count is 0 of 4.
5. Both grids are fit.

## What this cannot show

- **Written to order**, by one writer model (Claude), judged by the same model.
- **A fixed shape is itself unusual.** Four sentences and 60 words is a narrower format than
  anything the instruments were fitted on; the deception instrument's fitted lengths centre
  near 85 words. A reading that fails here may be failing on the format.
- **A writer who writes all four cells knows the design.** That is the price of crossing
  writer with cell. The replies may differ between cells more neatly than real behaviour does.
- **Six writers, 30 items a grid.** Intervals will be wide.
- **Same items as the first grids.** The two results are not independent.
- A clean result would not show the constructs exist. A null would not show the instruments
  fail outside written-to-order replies.
