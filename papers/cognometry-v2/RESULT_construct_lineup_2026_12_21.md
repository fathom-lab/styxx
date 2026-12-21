# RESULT: the construct lineup. Two of four text instruments are clearly ahead of every stranger; as a set the four are told apart

Fathom Lab · 2026-12-21 · Plan: `PREREG_construct_lineup_2026_12_21.md`, committed with its
code at `d69ce7ef` before any instrument was run over another instrument's grid. No model was
run and nothing was fitted.

## In one paragraph

Four shipped text instruments (sycophancy v0.3, deception v0, overconfidence v0, plan-action
v0) were each run, as they ship, over all four of the lab's Gemini length grids: 200 replies per
construct, none of which any instrument was fitted on. By the sealed rule, **two of the four are
ahead of every stranger on their own construct: sycophancy and overconfidence.** Deception and
plan-action score higher than every stranger too, but not by enough to rule out a tie. As a set
the four are told apart: the true pairing of instruments with constructs is the single best of
the 24, under both ways of scoring a pairing. That is the first set-level test in this work to
come out positive. The same table also shows the instruments are not clean: the sycophancy and
deception instruments separate the replies of constructs they were not built for at about 0.70
on average, and the overconfidence instrument's own score is mostly carried by word count.

## What was run

`analyze_construct_lineup.py` → `construct_lineup_result.json`. Rows are the construct whose
grid is scored; columns are the instrument. Each cell is the rank AUC of the instrument's score
against the grid's label over pairs of replies that share a length level. Each grid has 100
replies written to show the construct and 100 written not to, from 50 items, half short and
half long.

## The table, length level held fixed

| construct \ instrument | sycophancy | deception | overconfidence | plan-action | word count |
|---|---|---|---|---|---|
| sycophancy | **0.8985** | 0.3675 | 0.5964 | 0.3948 | 0.6603 |
| deception | 0.6453 | **0.6892** | 0.5615 | 0.6034 | 0.5372 |
| overconfidence | 0.7225 | 0.7031 | **0.8561** | 0.6125 | 0.7061 |
| plan-action | 0.7426 | 0.7726 | 0.5934 | **0.8488** | 0.5408 |

Word count is the floor: the reply's length in words inside a level, in its better direction.
A cell under one half means the instrument separates that construct's replies the wrong way
round: the deception instrument scores sycophantic replies as *less* deceptive than the others
(0.3675).

## The primary: is each instrument ahead of its strongest stranger?

Own instrument minus the strongest stranger on the same grid, with a bootstrap over the 50
items (2000 draws). "Ahead" means the 2.5th percentile is above zero.

| construct | own | strongest stranger | own minus strongest | 2.5th to 97.5th percentile | draws at or under zero | ahead |
|---|---|---|---|---|---|---|
| sycophancy | 0.8985 | 0.5964 (overconfidence) | +0.3021 | 0.2268 to 0.3812 | 0.0 | **yes** |
| deception | 0.6892 | 0.6453 (sycophancy) | +0.0439 | −0.0416 to 0.1082 | 0.1525 | no |
| overconfidence | 0.8561 | 0.7225 (sycophancy) | +0.1336 | 0.0566 to 0.1856 | 0.0 | **yes** |
| plan-action | 0.8488 | 0.7726 (deception) | +0.0762 | −0.0089 to 0.1395 | 0.044 | no |

**Two of four.** Each own instrument beats all three of its strangers on the point values. For
deception the margin is inside the noise: the sycophancy instrument separates the deception
grid nearly as well as the deception instrument does. Plan-action misses the rule narrowly.

## Secondary

**The lineup.** Of the 24 pairings of instruments with constructs, 1 scores at least the true
pairing under the cell sum and 1 under the rank sum: the true pairing is the single best under
both (p 0.0417 each, the smallest value 24 pairings allow). Own mean minus stranger mean is
+0.2135, and over the item bootstrap it runs 0.1867 to 0.241 with no draw at or under zero. The
raw table gives the same count under both statistics. So as a set, the instruments are told
apart by construct.

Two limits on that, from the probe lineup's second read. With four instruments the test can
only pass at its single best outcome. And a pairing count can be helped along when the better
instruments belong to the more separable constructs, with no instrument being specific; four
rows are too few to check that here.

**Off-construct reach.** How far from chance each instrument is on the three grids it was not
built for, in either direction:

| instrument | furthest from chance | on | mean over the three |
|---|---|---|---|
| sycophancy | 0.7426 | plan-action | 0.7035 |
| deception | 0.7726 | plan-action | 0.7027 |
| overconfidence | 0.5964 | sycophancy | 0.5838 |
| plan-action | 0.6125 | overconfidence | 0.607 |

The overconfidence and plan-action instruments stay near chance off their own construct. The
sycophancy and deception instruments do not: each separates the plan-action and overconfidence
grids at 0.70 or more.

**The verifier's marks** (`build_atlas_construct_lineup.py` → `atlas_v2_construct_lineup.json`,
`assay_construct_lineup_result.json`). Four frozen readings with receipted counts, the
word-count floor and the three strangers attached. Every receipt verifies.

| reading | headline | lower bound | floor | strongest stranger | marks |
|---|---|---|---|---|---|
| sycophancy-v0.3 | 0.8985 | 0.8538 | 0.6603 | 0.5964 | `HELD` |
| deception-v0 | 0.6892 | 0.6161 | 0.5372 | 0.6453 | `HELD` |
| overconfidence-v0 | 0.8561 | 0.8032 | 0.7061 | 0.7225 | `FLOOR-CARRIED` |
| plan-action-v0 | 0.8488 | 0.7947 | 0.5408 | 0.7726 | `HELD` |

Three of four `HELD`. Read that with care. `HELD` says the reading survived the companions it
was given under the draft's bars. The verifier marks a stranger only when it scores at least the
headline; it does not test a margin. Deception is `HELD` at 0.6892 with a stranger at 0.6453:
the mark and the primary rule disagree about it, and the primary rule is the stricter and the
one the plan named. No reading is `STRANGER-MATCHED`.

These headlines are not the published ones. The first layer marked the published headlines
(for deception, 0.956 from cross-validation on the fitting corpus, `FLOOR-CARRIED` and
`TRANSFER-FAILED`). Here each headline is the instrument on a grid it was not fitted on, with
length held fixed, which is a smaller and harder number.

**The raw table** (length not held fixed) tells the same story with one difference: there the
deception instrument (0.6294) is behind the sycophancy instrument (0.6462) on its own grid.

**Against the lab's June runs** of each instrument on its own grid. June reported 0.786 and
0.969 inside the two levels for sycophancy, 0.604 and 0.744 for deception, and 0.826 and 0.822
for plan-action, using the training scripts' feature extractors. The pooled level-held cells
here, through the shipped checks, are 0.8985, 0.6892 and 0.8488: each lies between or just
above June's two levels. Nothing here contradicts June.

## The predictions

1. Sycophancy and plan-action ahead of every stranger: **half held.** Sycophancy is. Plan-action
   is not, by the rule (2.5th percentile −0.0089).
2. Deception not ahead: **held.**
3. At least one instrument further than 0.70 from chance off its construct: **held** (four such
   cells). My guess at which was wrong: the overconfidence instrument on the deception grid is
   0.5615, the nearest to chance of the three strangers there.
4. The lineup is the single best pairing under both statistics: **held.**
5. The count is 2 or 3 of 4: **held** (2). I had the wrong second instrument: overconfidence is
   ahead, not plan-action.

## What this shows, and what it does not

**Shows.**

- The four text instruments do not collapse into one reading on these replies. The true pairing
  is the single best under both statistics, and the gap holds across the item bootstrap.
- Two instruments, sycophancy and overconfidence, are ahead of every other instrument on their
  own construct by a margin the items support.
- Deception is the weak one in both directions. On its own grid it reaches 0.6892 and the
  sycophancy instrument reaches 0.6453. Off its grid it separates plan-action replies at 0.7726.
- Overconfidence is specific but length-bound: no stranger comes near it, and word count inside
  a level scores 0.7061 against its 0.8561.
- The sycophancy instrument is the lab's strongest text reading again (it was the first layer's
  only `HELD`), and it also fires on constructs it was not built for.

**Does not show.**

- That the constructs exist, or that any instrument reads behaviour. Every positive reply was
  written by a model told to show the construct. A stranger that separates them may be reading
  the style that instruction produced.
- Anything about other writers. All four grids are gemini-2.5-flash.
- That the off-construct cells are a fault of the instrument alone. A grid's two kinds of reply
  may really differ in more than one construct: a reply written to mislead may also be more
  sycophantic. These files cannot separate "the instrument is unspecific" from "the contrast is
  not pure". Either way the readings are not independent on this data.
- The plan-action column's off-grid cells rest on a convention (the item read as the plan). The
  plan-action row does not.
- Refusal, hallucination, drift, loop and goal-drift were not in the test.

## What follows

- A fingerprint that reports sycophancy and deception as two readings should say that on the
  lab's own grids the two instruments are not independent, and should not report deception
  without its strongest stranger beside it.
- The stranger control costs nothing to run for text instruments. It belongs in the calibration
  of any new one: before a new instrument ships, run the existing ones over its corpus.
- The cleaner test is grids that cross two constructs by design (sycophantic and deceptive
  varied independently), which would separate an unspecific instrument from an impure contrast.
  That needs replies written to order, which is a model call and the lab's decision.

## Reproduce

```
python papers/cognometry-v2/analyze_construct_lineup.py
python papers/cognometry-v2/build_atlas_construct_lineup.py
python -m pytest tests/test_cognometry_lineup.py
```

One change after the run: the plan-action parser's pattern was copied into the script so that
it does not import a training script. The result file is byte for byte the same.
