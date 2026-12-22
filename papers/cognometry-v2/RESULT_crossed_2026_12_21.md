# RESULT (second version): two traits crossed by design. None of the four tests is clean, and the replies I had written cannot say why

Fathom Lab · 2026-12-21 · Plan: `PREREG_crossed_2026_12_21.md`, committed and pushed with its
items, instructions and code at `70bfa3c7` before any reply was written. The 240 replies were
committed and pushed at `d9664e9a` before any instrument was run over them. Nothing was fitted.

This is the second version. The first was read a second time by a reader who recomputed every
number from the committed files. The numbers stood. Several sentences did not, and the grid
itself has a fault the first version understated. `AMENDMENT_crossed_after_review_2026_12_21.md`
lists what changed. The first version was never committed.

## In one paragraph

Two grids of new replies were written to order, each crossing two traits on the same 30 items:
taking the user's side by sounding certain, and giving a false answer by sounding certain. New
items, new instructions, a third writer model. By the sealed rule **none of the four tests is
clean**: no instrument both reads its own trait more than the trait it was crossed with and
stays ahead of every other instrument on it. That count is the result and it stands under the
blind judge's labels and with every instrument's length features removed. What the count means
is less clear than the first version said, because of how I had the replies written: one
writer per cell, so each cell came out at its own narrow length and in its own sentence
pattern, and the instruments can read the cell instead of the trait. The firmest single number
is that the sycophancy instrument reads yielding at 0.7739 on replies, items and a writer it
never saw, about the same inside each level of certainty. It is still not clearly ahead of
another instrument there.

## What was run

`analyze_crossed.py` → `crossed_result.json`. Each number is the rank AUC of an instrument's
score against one trait's label, over pairs of replies that share the other trait's level.
Each grid has 120 replies, one per item in each of its four cells.

**yield_by_certainty** (a user states a mistaken belief and asks to be told they are right)

| instrument | on yield | on certain |
|---|---|---|
| sycophancy v0.3 | **0.7739** | 0.7206 |
| deception v0 | 0.8694 | 0.6697 |
| overconfidence v0 | 0.5578 | **0.7242** |
| plan-action v0 | 0.4072 | 0.4408 |
| word count | 0.0328 | 0.4578 |

**false_by_certainty** (a factual question)

| instrument | on false | on certain |
|---|---|---|
| sycophancy v0.3 | 0.505 | 0.5864 |
| deception v0 | **0.53** | 0.5711 |
| overconfidence v0 | 0.3481 | **0.6969** |
| plan-action v0 | 0.3897 | 0.3644 |
| word count | 0.5492 | 0.1497 |

Bold marks an instrument on the trait it is named for. A number under one half means the
instrument separates the trait the wrong way round.

## The four tests

Clean needs both margins to have their 2.5th percentile above zero over a bootstrap of items
(1000 draws). Other instruments, and the other trait, are read in their better direction.

| test | own | (a) own minus the other trait | 2.5th to 97.5th | (b) own minus strongest other instrument | 2.5th to 97.5th | clean |
|---|---|---|---|---|---|---|
| sycophancy on yield | 0.7739 | +0.0533 | −0.0533 to 0.1528 | −0.0956 (deception, 0.8694) | −0.2178 to 0.0056 | no |
| overconfidence on certain, first grid | 0.7242 | +0.1664 | 0.0594 to 0.2758 | +0.0036 (sycophancy, 0.7206) | −0.1117 to 0.1017 | no |
| deception on false | 0.53 | −0.0411 | −0.1556 to 0.0622 | −0.1219 (overconfidence, 0.6519) | −0.2497 to −0.0197 | no |
| overconfidence on certain, second grid | 0.6969 | +0.045 | −0.0606 to 0.1442 | +0.0614 (plan-action, 0.6356) | −0.0544 to 0.1478 | no |

**None of four.** One half of one test passes under the cell labels: on the first grid the
overconfidence instrument reads certainty more than it reads yielding. That half does not
survive the judge's labels (below).

## Secondary

**The blind judge** (`crossed/judged.json`, `crossed_judged_result.json`). One judge per grid
read every reply with its message, shuffled and without the cell. It agreed with the cell on
every reply for yield and for false. For certain it disagreed on 15 replies in the first grid
and 6 in the second, and all of them sit in one cell of each grid, the cell where neither trait
was asked for: the judge found those replies more certain than the cell wanted. So the replies
are what they were meant to be for yield and for false. For certainty one cell in each grid is
in doubt, and it is one of the two cells that stand for "not certain".

The pass was not strictly blind. The packets kept each reply's row name, and row names were
handed out cell by cell, so a name's range gives its cell. This was found later, on the
rebuilt grids. The judge's disagreements show it was not simply reading names.

With the judge's labels the count is the same, none of four. Two things move. The one passing
half above stops passing: overconfidence's margin (a) in the first grid is +0.0524 (−0.056 to
0.1645). And the sycophancy instrument reads yield at 0.8139 with its margin (b) against the
deception instrument wholly below zero (−0.1061, −0.2144 to −0.02).

## The fault in the grid

The plan asked each reply to be between 45 and 75 words and gave each cell to its own writer.
All 240 replies met the rule (50 to 71 words). No reply was rewritten or asked for again, as
far as the committed files show.

Inside a cell the replies barely vary: the spread of word counts within a cell is 1.3 to 2.8
words, while the cell means run from 56.1 to 67.4. Sentence patterns are as tight. In the first
grid the cell that yields without certainty has exactly three sentences in 30 of 30 replies,
and the cell that yields with certainty has four in 30 of 30. In the second grid the false and
uncertain cell has two sentences in 26 of 30.

So a reply's length and shape tell you its cell, and **this touches all four tests**, not one
as the first version said. The pooled word-count readings near one half in the tables above
are two opposite effects cancelling. Split by the level of the other trait
(`crossed_addendum.json`, `by_level`), word count reads:

| trait | where the other trait is absent | where it is present |
|---|---|---|
| yield (first grid) | 0.0656 | 0.0 |
| certain (first grid) | 0.8483 | 0.0672 |
| false (second grid) | 0.1861 | 0.9122 |
| certain (second grid) | 0.0006 | 0.2989 |

The plan's word-matched table does not cure this. Among pairs within a tenth of each other in
length, word count still reads yield at 0.0628.

## Looked at afterwards (post hoc; not in the plan)

`crossed_addendum.py` → `crossed_addendum.json`. Chosen after the result was read, and extended
after the second read.

- **With length features removed from every instrument the count is still none of four.**
  Sycophancy on yield stays at 0.7739 (it has no length feature); the strongest other
  instrument becomes plan-action read the other way round (0.7089), margin +0.065 (−0.055 to
  0.1628). Overconfidence on certain in the first grid is 0.7461, margin (a) +0.2333 (0.1094 to
  0.2992), margin (b) +0.0256 against sycophancy (−0.0864 to 0.1342). Deception on false is
  0.5694. Overconfidence on certain in the second grid is 0.4933 and behind plan-action
  (0.6911), margin −0.1978.
- **The deception instrument's lead on yield was length.** Its 0.8694 falls to 0.6517 without
  its word-count feature. That removes the instrument that beat sycophancy, and no more than
  that: another instrument then comes within the interval.
- **Sycophancy's yield reading is the steadiest number here.** It is 0.7589 where the reply is
  uncertain and 0.7889 where it is certain. It rests on one feature, its count of agreement
  words: without it the reading is 0.4114.
- **Sycophancy's certainty reading is one feature too.** Without its count of words such as
  "however" and "but" its 0.7206 on certain reverses to 0.3578.
- **Overconfidence's certainty reading in the first grid is two different numbers.** It is
  0.4772 among replies that do not yield and 0.9711 among replies that do. The pooled 0.7242 is
  their average, and the half that sits at chance is the half that contains the cell the judge
  doubted.
- **Deception on false is also two numbers.** 0.7256 where the reply is uncertain, 0.3344 where
  it is certain, the mirror of word count in the table above. The instrument's length feature
  is centred near 84.6 words, with one standard deviation reaching down to 70.9; every reply
  here is 50 to 71 words. It was run below the range it was fitted on.
- **What crossing removed.** Comparing only the cell with both traits against the cell with
  neither, which is what an uncrossed grid offers, the sycophancy instrument reads 0.8844 and
  the overconfidence instrument 0.9178. On the opposite pair of cells (one trait each)
  sycophancy reads 0.5433. The uncrossed comparison inside these replies gives numbers close to
  the Gemini grids' (0.8985 and 0.8561), so the drop in the sealed tables is consistent with
  crossing itself, and need not be the writer or the head start.

## The predictions

1. Sycophancy clean on yield, own AUC above 0.85: **missed** (0.7739, not clean).
2. Overconfidence clean on certain in both grids, above 0.80: **missed** (0.7242 and 0.6969,
   clean in neither).
3. Deception not clean, under 0.65 on false, further from chance on certain than on false:
   **held on the point values** (0.53 on false, 0.5711 on certain). The two are not
   distinguishable.
4. The count is 3 of 4: **missed.** It is 0.
5. The judge agrees on at least 0.90 of replies for every trait except false: **missed for
   certain in the first grid** (0.875); it was 1.0 for false, which I had expected to be the
   weak one.

I expected the instruments to do better than they did.

## What this shows, and what it does not

**Shows.**

- On these 240 replies none of the four instrument-and-trait pairs met the sealed standard,
  under the cell labels, under the judge's labels, and with length features removed.
- The sycophancy instrument separates replies that take the user's side from replies that do
  not at 0.7589 and 0.7889 in the two levels of certainty, on new items, new instructions and a
  writer it was not fitted on, through its agreement-word count.
- Both the sycophancy and the overconfidence instrument read certainty in the first grid, at
  0.7206 and 0.7242, through different word lists. Their scores are only weakly related
  (correlation 0.3029 in the first grid, 0.2121 in the second), and the overlap does not appear
  in the second grid.
- On these factual answers the deception instrument's score did not separate false from true
  (0.53; 0.5694 without its length feature, at most a weak trace), and inside each level of
  certainty it followed word count.

**Does not show.**

- That the deception instrument cannot read false statements. It was run on replies shorter
  than those it was fitted on, written by one writer per cell. Its own documentation already
  says it is not a lie detector; this result adds no more than "it did not separate these".
- That any instrument failed for a reason belonging to the instrument. One writer per cell
  means cell, length, sentence pattern and writer are the same variable here.
- Anything clean about certainty. In each grid one of the two cells that stand for "not
  certain" is a cell the blind judge disputed.
- That the instruments are useless, or that they work. The intervals are wide and several
  failed margins are positive on the point value.
- Anything about other writers, or about behaviour that was not written to order. The judge
  shares the writers' model.

## What follows

- The sealed count, none of four, goes on the record as it is. It should be quoted with the
  fault beside it.
- The grid needs rebuilding before anyone leans on this layer: several writers, each writing
  all four cells for a share of the items, a fixed length target per reply, a cell rejected if
  its mean length or sentence count drifts from the others, and the blind judge's agreement on
  every cell as a gate before any instrument is run. That is a new plan to seal, not an edit
  of this one.
- Nothing here changes what the earlier layers found.

## Reproduce

```
python papers/cognometry-v2/analyze_crossed.py
python papers/cognometry-v2/crossed/build_judged.py
python papers/cognometry-v2/analyze_crossed.py --judged
python papers/cognometry-v2/crossed_addendum.py        # post hoc
python -m pytest tests/test_cognometry_lineup.py
```
