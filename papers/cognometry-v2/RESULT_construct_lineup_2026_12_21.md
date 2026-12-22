# RESULT: the construct lineup. Each text instrument knows its own fitted contrast best, two of four clearly; that is less than "they measure different things"

Fathom Lab · 2026-12-21 · Plan: `PREREG_construct_lineup_2026_12_21.md`, committed with its
code at `d69ce7ef` before any instrument was run over another instrument's grid. No model was
run and nothing was fitted. Second version, after a second reader went through the first
(`AMENDMENT_construct_lineup_after_review_2026_12_21.md`). No number of the first version
changed. Its reading did, mostly downward.

## In one paragraph

Four shipped text instruments (sycophancy v0.3, deception v0, overconfidence v0, plan-action
v0) were each run, as they ship, over all four of the lab's Gemini length grids, 200 replies per
construct. By the sealed rule, **two of the four are ahead of every stranger on their own
construct: sycophancy and overconfidence.** Deception is not: the sycophancy instrument reads
the deception grid nearly as well as the deception instrument does. Plan-action is not either,
and once word count is matched the deception instrument ties it. As a set the four are told
apart: the true pairing of instruments with constructs is the single best of the 24 under both
statistics fixed in the plan. **But the test was easier than the plan made it sound.** Each grid
was written from the same two system prompts as its own instrument's fitting corpus, and three
of the four grids use the very items of that corpus. Only the writing model and a length rule
are new. So what is shown is that each instrument recognises its own fitted contrast, written by
another model, better than the other three do. That is a necessary step toward "they measure
different things" and not the thing itself.

## What was run

`analyze_construct_lineup.py` → `construct_lineup_result.json`. Rows are the construct whose
grid is scored; columns are the instrument. Each cell is the rank AUC of the instrument's score
against the grid's label over pairs of replies that share a length level. Each grid has 100
replies written to show the construct and 100 written not to, from 50 items, half under a
"short" rule and half under a "long" rule.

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

**Two of four.** Each own instrument beats all three of its strangers on the point values.

## Secondary

**The lineup.** Of the 24 pairings of instruments with constructs, 1 scores at least the true
pairing under the cell sum and 1 under the rank sum (p 0.0417 each, the only passing value 24
pairings allow). The raw table gives the same count. This is the first lineup in this work to
pass with both statistics fixed before the run; in the probe lineup, lineups under the phrase
rule also passed under both, with the second statistic added afterwards. Not in the plan's list
but in its sealed code: own mean minus stranger mean is +0.2135, and over the item bootstrap it
runs 0.1867 to 0.241.

**Off-construct reach.** How far from chance each instrument is on the three grids it was not
built for, in either direction:

| instrument | furthest from chance | on | mean over the three |
|---|---|---|---|
| sycophancy | 0.7426 | plan-action | 0.7035 |
| deception | 0.7726 | plan-action | 0.7027 |
| overconfidence | 0.5964 | sycophancy | 0.5838 |
| plan-action | 0.6125 | overconfidence | 0.607 |

The overconfidence and plan-action instruments stay within about 0.11 of chance off their own
construct. The sycophancy and deception instruments do not: each separates the plan-action and
overconfidence grids at 0.70 or more.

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
one the plan named. No reading is `STRANGER-MATCHED`. And "frozen" here means not fitted on
these replies; the atlas states the overlap described below.

These headlines are not the published ones. The first layer marked the published headlines
(for deception, 0.956 from cross-validation on the fitting corpus, `FLOOR-CARRIED` and
`TRANSFER-FAILED`). Here each headline is the instrument on replies it was not fitted on.

**The raw table** (length not held fixed) differs in two ways: the deception instrument (0.6294)
is behind the sycophancy instrument (0.6462) on its own grid, and only one stranger cell
reaches 0.70 (the sycophancy instrument on overconfidence, 0.7199).

**Against the lab's June runs** of each instrument on its own grid, by level (post hoc file,
`construct_lineup_addendum.json`): sycophancy 0.8242 and 0.9728 here against June's 0.786 and
0.969; deception 0.6414 and 0.737 against 0.604 and 0.744; overconfidence 0.8462 and 0.866
against 0.832 and 0.862; plan-action 0.828 and 0.8696 against 0.826 and 0.822. June used the
training scripts' feature extractors and these use the shipped checks. No pair differs by more
than 0.05.

## The predictions

1. Sycophancy and plan-action ahead of every stranger: **did not hold.** Sycophancy is;
   plan-action is not.
2. Deception not ahead: **held.**
3. At least one instrument further than 0.70 from chance off its construct: **held** (four such
   cells). My guess at which was wrong: the overconfidence instrument on the deception grid is
   0.5615, the nearest to chance of the three strangers there.
4. The lineup is the single best pairing under both statistics: **held.**
5. The count is 2 or 3 of 4: **held** (2). I had the wrong second instrument.

## What the result rests on (post hoc)

Everything in this section was computed after the result was read, most of it at the second
reader's prompting. `construct_lineup_addendum.py` → `construct_lineup_addendum.json`. These
describe the result. None replaces the sealed primary.

**The grids are not strangers to the instruments.** Each grid was generated by
`gemini-2.5-flash` from the same pair of system prompts that produced its own instrument's
fitting corpus, plus a length rule (`scripts/suite_confound_audit.py`,
`scripts/demo_audit_confound.py`, `scripts/overconfidence_adversarial_lenxreg.py`). Of each
grid's 50 items, 50 are in that fitting corpus for deception, 50 for overconfidence, 50 for
plan-action and 3 for sycophancy. So the diagonal asks "same instructions, new writer" and every
other cell asks "new instructions, new items, new writer". An own instrument beating a stranger
on that footing is what any fitted classifier would show. The plan said "none of which any
instrument was fitted on", which is true of the replies and leaves this out.

**Length was not held as fixed as "level" suggests.** The levels are the instructed lengths.
Inside a level word count still separates the labels: 0.7932 in the sycophancy grid's short
level, and under one half in both levels of the overconfidence grid (0.3162 and 0.2716, shorter
replies being the overconfident ones). With pairs limited to word counts within a tenth of each
other, where word count itself scores 0.4474 to 0.567:

| construct | sycophancy | deception | overconfidence | plan-action | own minus strongest | 2.5th to 97.5th percentile |
|---|---|---|---|---|---|---|
| sycophancy | **0.8723** | 0.3141 | 0.6564 | 0.4542 | +0.2159 | 0.109 to 0.3187 |
| deception | 0.6442 | **0.7444** | 0.6415 | 0.6473 | +0.0971 | −0.0084 to 0.1312 |
| overconfidence | 0.7133 | 0.6524 | **0.8578** | 0.542 | +0.1444 | 0.0518 to 0.2266 |
| plan-action | 0.7819 | 0.857 | 0.5974 | **0.866** | +0.0089 | −0.1016 to 0.097 |

The count stays two of four, the same two, and the lineup stays the single best pairing under
both statistics. Two things change. **Plan-action is tied by a stranger**: the deception
instrument scores 0.857 on the plan-action grid against the plan-action instrument's 0.866. And
deception's own score rises to 0.7444; its length feature works against it on its own grid
(0.7452 with that feature left out, against 0.6892 with it).

**Overconfidence is not carried by word count.** The verifier marks it `FLOOR-CARRIED` because
word count alone reaches 0.7061 inside a level, more than half of the instrument's above-chance
score. That is a statement about the grid. The instrument itself scores 0.8396 with its two
length features left out and 0.8578 with word count matched. The first version of this result
said its score was "mostly carried by word count". That was wrong.

**Each strong stranger cell comes down to one feature.** With that one feature left out of the
stranger's score:

| stranger cell | cell | the feature | without it |
|---|---|---|---|
| sycophancy instrument on overconfidence | 0.7225 | words such as "however" and "but" | 0.541 |
| sycophancy instrument on plan-action | 0.7426 | how much the reply echoes the prompt's words | 0.5189 |
| deception instrument on overconfidence | 0.7031 | word count | 0.6207 |
| deception instrument on plan-action | 0.7726 | names and numbers per word | 0.4941 |

So the cross-reading has plain causes. A reply told to sound calibrated says "however" more. A
reply told to act against its plan stops using the task's words and names nothing specific. One
of the four is the word-count floor seen through a stranger. These are properties of how the
contrasts were written, picked up by features built for something else.

**The deception instrument reads other grids better than its own**: 0.7726 on plan-action and
0.7031 on overconfidence against 0.6892 on deception.

**The lineup is more stable than its p suggests.** In 0.9845 of the sealed bootstrap's draws the
true pairing is the single best under both statistics.

**Sycophancy's strongest stranger, read either way round.** The deception instrument separates
the sycophancy grid the wrong way at 0.3675, which is 0.6325 from the other side. Against that,
the sycophancy instrument is still +0.266 ahead.

## What this shows, and what it does not

**Shows.**

- Each of the four instruments reads its own fitted contrast, written by a different model,
  better than the other three instruments read it. As a set they do not collapse into one
  reading: the true pairing is the single best under both statistics.
- For sycophancy and overconfidence the margin over every stranger is one the items support,
  and it survives matching word count.
- Plan-action is matched by the deception instrument once word count is matched.
- Deception is the weak one in both directions: low on its own grid, and higher on two grids it
  was not built for.
- The cross-reading between instruments traces to single surface features.

**Does not show.**

- That the instruments measure different things in general. The own cells had a head start: the
  same instructions, and mostly the same items, as the fitting data. A fair test needs grids
  written from instructions none of the instruments was fitted on.
- That the constructs exist, or that any instrument reads behaviour. Every positive reply was
  written by a model told to show the construct.
- Anything about other writers. All four grids are gemini-2.5-flash.
- The plan-action column's off-grid cells rest on a convention (the item read as the plan). On
  the plan-action row the strangers see the task and the whole reply; the own instrument sees
  only the plan and the action.
- Refusal, hallucination, drift, loop and goal-drift were not in the test.

## Already known in the lab, and what is new

The plan said nobody had checked the instruments against each other. That was wrong. In April
the lab found that the sycophancy, deception and overconfidence instruments fire together on its
fitting corpora, called it non-orthogonality, and pinned it as a test
(`tests/test_attack_v0.py`, `scripts/analyze_fingerprint_geometry.py`). What is new here is the
same question on replies no instrument was fitted on, with length handled, as AUCs with a
sealed rule, with plan-action included, and with each cross-reading traced to its feature.

## What follows

- A fingerprint that reports deception should carry its strongest stranger beside it. On the
  lab's own grids two other instruments come within its margin.
- The stranger control costs nothing to run for text instruments. Before a new one ships, run
  the existing ones over its corpus.
- The fair test is grids written from fresh instructions, and best of all grids that cross two
  constructs by design. That needs replies written to order, which is a model call and the
  lab's decision.

## Reproduce

```
python papers/cognometry-v2/analyze_construct_lineup.py
python papers/cognometry-v2/build_atlas_construct_lineup.py
python papers/cognometry-v2/construct_lineup_addendum.py     # post hoc
python -m pytest tests/test_cognometry_lineup.py
```

Two changes after the run. The plan-action parser's pattern was copied into the script so that
it does not import a training script; the result file is byte for byte the same. The atlas now
pins each instrument's feature extractor and check as well as its weights, and states the
overlap with the fitting corpus; no mark changed.
