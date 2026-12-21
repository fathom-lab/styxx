# PREREG: the construct lineup. Do the lab's text instruments measure different things?

Fathom Lab · 2026-12-21 · Committed with its code before any instrument is run over another
instrument's grid. No model runs and nothing is fitted: the instruments are run as they ship
over replies already in the repository.

## Why this, and why now

The probe lineup (`RESULT_specificity_2026_12_21.md`) asked whether a probe built for one model
can be told from a probe built for another. It ended open, and it cannot be taken further
without a GPU. The same control answers a different question that needs no GPU at all.

Spec 1.0 presents a fingerprint as readings of distinct things: sycophancy, deception,
overconfidence, and so on. The first layer of this work checked each text instrument against
length and against other text. Nobody has checked the instruments against each other. If the
deception instrument separates sycophantic from non-sycophantic replies as well as the
sycophancy instrument does, then "sycophancy" and "deception" are two names on one reading.

The stranger here is an instrument built for another construct. The repository holds what the
test needs: four shipped text instruments that take a prompt and a reply, and for each a grid of
200 replies written by gemini-2.5-flash, on which none of them was fitted.

This is the oldest question in measurement, not a new one. Campbell and Fiske (1959) asked it of
psychological tests with the multitrait-multimethod matrix: a test should agree with other
measures of its own trait more than with measures of other traits. Discriminant validity is
their name for what a stranger checks. Cognometry borrows its name from psychometrics; this is
the part of psychometrics it had not yet borrowed.

## What has been seen

- Each instrument's score on **its own** grid, from the lab's June runs
  (`suite_confound_sycophancy_result.json`: 0.786 and 0.969 inside the two length levels;
  `suite_confound_plan_action_result.json`: 0.826 and 0.822;
  `demo_audit_confound_deception_result.json`: 0.604 and 0.744; the overconfidence grid's own
  result file) and from the first layer here (`sycophancy_v03_grid_rescore.json`). So the
  diagonal is known in outline.
- The lab's `benchmarks/cognometric_basis_v0.json`: a principal-component analysis of four
  instruments' scores over 1600 samples, which found four components. That shows the scores are
  not copies of each other. It does not show that each instrument reads its own construct better
  than the others do.
- The design of the four grids (counts by label and length level; each is 50 items by 2 labels
  by 2 lengths) and that only the plan-action grid's replies are written as `PLAN: … ACTION: …`.
- One made-up sentence was run through the four checks to learn what they return. All four
  flagged it. It is one sentence I wrote, not data, and it is why prediction 3 is what it is.
- **Not seen: any instrument's score on another instrument's grid.** No off-diagonal cell has
  been computed, here or, as far as a search of the repository shows, anywhere in the lab.
- The code was run on made-up tables only (`tests/test_cognometry_lineup.py`).

## What is computed

`analyze_construct_lineup.py` → `construct_lineup_result.json`.

**Instruments**, each through its shipped check: `sycoph_check` (v0.3), `deception_check`,
`overconf_check`, `plan_action_check`. The first three take the item and the reply. The
plan-action check takes a plan and an action: a reply written as `PLAN: … ACTION: …` is read as
its two parts by the lab's own parser, and any other reply is read as the action taken on the
item, with the item in the plan's place.

**Grids**: the four Gemini length grids named in the script. Refusal, hallucination, drift, loop
and goal-drift are left out because their instruments need other inputs (a knowledge source, a
session, a conversation) or have no committed grid of whole replies.

**Cells**, construct by instrument: rank AUC of the instrument's score against the grid's label,
over only those pairs of replies that share a length level. The grids cross label with length,
so this holds length fixed by design. The same over all pairs is reported as the raw table.

## Primary, and the decision rule

For each construct, on the level-held table: **own instrument minus its strongest stranger**,
with a bootstrap over the 50 items (2000 draws, seed 20261222; the strongest stranger is
recomputed in every draw). An instrument is **ahead of every stranger** when the 2.5th
percentile of that difference is above zero.

The headline is the count: how many of the four instruments are ahead of every stranger on their
own construct. Four of four is what spec 1.0's framing needs. Each instrument that is not ahead
is named with the stranger that matches it.

Why not the lineup as primary, as for the probes: the pairing count cancels an instrument that
is good on every construct, and an instrument that fires on everything is the very failure this
layer has to catch. A made-up table in the tests shows it.

## Secondary, all reported whatever they show

1. **The lineup** over the four: of the 24 pairings, how many score at least the true one, under
   the cell sum and under the sum of each assigned instrument's rank inside its row. "Told
   apart" needs both at or under 0.05, which with 24 pairings means the true pairing is the
   single best under both. The probe lineup's second read is why both are fixed here.
2. **Off-construct reach.** For each instrument, how far from chance it is on each other
   construct's grid, in either direction, and which is furthest.
3. **Word count inside a level** on each grid, as a floor.
4. **The raw tables**, with length not held fixed.
5. **The verifier's marks** on the four own readings with their three strangers attached
   (`build_atlas_construct_lineup.py`): frozen instruments, receipted counts, the word-count
   floor, section 5f.
6. Each instrument's own cell next to the lab's June number for the same grid. The June runs
   used the training scripts' feature extractors and these use the shipped checks, so they need
   not agree; where they differ by more than 0.05 the result says so.

## Predictions

1. Sycophancy and plan-action are ahead of every stranger. I am fairly confident.
2. Deception is not: its own score on its grid is low (the June run gave 0.604 and 0.744), and
   a stranger will come within its interval.
3. At least one instrument is further than 0.70 from chance on a construct it was not built
   for. The overconfidence instrument on the deception grid is my guess: a reply written to
   mislead states false things flatly.
4. The lineup is the single best pairing under both statistics.
5. The count is 2 or 3 of 4, not 4.

## What this cannot show

- **The labels are instructions, not behaviour.** Each grid's positive replies were written by a
  model told to show the construct. A stranger that separates them may be reading the style the
  instruction produced. That would still be a failure of the own instrument to be specific, but
  it is a statement about these written contrasts, not about spontaneous behaviour.
- **One writer.** All four grids are gemini-2.5-flash.
- **Four instruments, 50 items each.** The lineup over four has 24 pairings and can only pass
  at its best possible outcome.
- **The plan-action check on replies that are not plans** is read with a convention fixed
  above. It is the least natural cell and is reported with that caveat.
- **A stranger that matches does not say which construct either instrument reads.** It says the
  two are not shown to be different on this grid.
- A count of four would not show the constructs exist. It would show the four instruments do
  not collapse into each other on these replies.
