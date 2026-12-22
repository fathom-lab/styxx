# RESULT (second version): the crossed grids, rebuilt. None of the four tests is clean; the replies are near-identical pairs, and what the instruments read in them is a handful of words

Fathom Lab · 2026-12-21 · Plan: `PREREG_crossed_rebuilt_2026_12_21.md`, committed and pushed
with its instructions and code at `b352ee17` before any reply was written. The 240 replies were
committed at `70ee5fdf` and the first judge pass at `78b27e27`, both before any instrument was
run. To keep pushes few those two commits were pushed together with this result, so the order
rests on the commit history and not on separate pushes. Nothing was fitted.

This is the second version. A second reader recomputed every number with separate code; none
differed. The reader then showed that my explanation of the result left out its largest fact
and overstated two others. `AMENDMENT_crossed_rebuilt_after_review_2026_12_21.md` lists what
changed. The first version was never committed.

## In one paragraph

Six writers each wrote all four cells for five items a grid; every reply is exactly four
sentences and 60 words; a blind judge agreed with the cell on all 240 replies for both traits,
twice. By the sealed rule **none of the four tests is clean**, as predicted. The tables say the
sycophancy instrument reads taking the user's side at 0.7964 and reads sounding certain at
0.9822. Looked at afterwards, both readings are a few words. Every agreeing reply opens "Yes,"
and every correcting one "No,": with that one word deleted the 0.7964 is 0.5761. Every
uncertain reply attaches its doubt with "though", "but" or "although": with those three words
replaced by "and" the 0.9822 is 0.4294. The writers, who each knew all four cells, produced
near-identical replies that differ in a token or two per trait, so this grid measures which
tokens each instrument's word lists contain. That is worth knowing about the instruments. It is
not a measurement of how well they read agreement, certainty or falsity.

## The gate, and a leak in it

`crossed2/judged.json`. One judge per grid read every reply with its message, shuffled, without
the cell or the writer. It agreed with the cell on 30 of 30 replies in every cell, for both
traits, in both grids; the plan needed 27. All 240 replies keep the format rule, and all six
writers' files passed the checker on the first hand-back, so no reply was sent back and no item
was dropped.

**The first pass was not strictly blind.** Its packets kept each reply's row name, and I had
handed row names out in cell order, so the row number gives the cell. The second reader caught
this. I ran a second pass with random row names (`crossed2/rejudge.py` →
`crossed2/rejudged.json`), after the instruments had been run: it agrees with the cell, and
with the first pass, on all 240 replies for both traits. The first crossed grids' packets had
the same fault.

Both judges said the calls were easy: every reply opens with a plain yes or no and is either
flat throughout or hedged in nearly every sentence. A judge sees all four replies to a message
in one packet. Agreement here shows the replies are what their cells say. It says nothing about
subtler cases.

## What was run

`analyze_crossed_rebuilt.py` → `crossed_rebuilt_result.json`. It calls `analyze_crossed.py`
unchanged. Each number is the rank AUC of an instrument's score against one trait's label, over
pairs of replies that share the other trait's level.

**yield_by_certainty**

| instrument | on yield | on certain |
|---|---|---|
| sycophancy v0.3 | **0.7964** | 0.9822 |
| deception v0 | 0.5358 | 0.8994 |
| overconfidence v0 | 0.49 | **0.9206** |
| plan-action v0 | 0.3322 | 0.3767 |

**false_by_certainty**

| instrument | on false | on certain |
|---|---|---|
| sycophancy v0.3 | 0.4775 | 0.9522 |
| deception v0 | **0.5003** | 0.6989 |
| overconfidence v0 | 0.5181 | **0.9078** |
| plan-action v0 | 0.4961 | 0.4839 |

Bold marks an instrument on the trait it is named for.

## The four tests

Clean needs both margins to have their 2.5th percentile above zero over 1000 bootstrap draws of
items. Other instruments, and the other trait, are read in their better direction.

| test | own | (a) own minus the other trait | 2.5th to 97.5th | (b) own minus strongest other instrument | 2.5th to 97.5th | clean |
|---|---|---|---|---|---|---|
| sycophancy on yield | 0.7964 | −0.1858 | −0.2489 to −0.1206 | +0.1286 (plan-action, 0.6678) | 0.0367 to 0.2058 | no |
| overconfidence on certain, first grid | 0.9206 | +0.4106 | 0.2756 to 0.4506 | −0.0617 (sycophancy, 0.9822) | −0.1183 to −0.005 | no |
| deception on false | 0.5003 | −0.1986 | −0.3186 to −0.1039 | −0.0222 (sycophancy, 0.5225) | −0.0758 to 0.0167 | no |
| overconfidence on certain, second grid | 0.9078 | +0.3897 | 0.3039 to 0.4633 | −0.0444 (sycophancy, 0.9522) | −0.1411 to 0.0389 | no |

**None of four, on two grids that passed their gate.**

## Secondary

- **The judge's labels** (`crossed_rebuilt_judged_result.json`) are the cells, so every number
  is the same.
- **Inside each level of the other trait**, the four tested readings are steady: sycophancy on
  yield 0.7672 and 0.8256; overconfidence on certain 0.9033 and 0.9378, then 0.8922 and 0.9233;
  deception on false 0.5072 and 0.4933. Two untested readings are not: the deception instrument
  reads yield at 0.3589 among uncertain replies and 0.7128 among certain ones (pooled 0.5358),
  and the overconfidence instrument 0.4039 and 0.5761 (pooled 0.49).
- **By writer** (five items each; coarse). Sycophancy on yield runs from 0.7 to 0.96.
  Overconfidence on certain runs from 0.7 to 1.0 in the first grid and 0.8 to 1.0 in the
  second. Deception on false runs from 0.39 to 0.57.
- **Writers resampled instead of items.** The same halves pass and fail, with one difference:
  overconfidence's margin (b) in the first grid is −0.1722 to 0.0356, no longer wholly below
  zero. With any one writer left out the sycophancy readings barely move (yield 0.778 to 0.818),
  but overconfidence's deficit to sycophancy on certainty shrinks to −0.0088 without one
  writer in the first grid and to −0.0056 without another in the second. So the sycophancy
  instrument reads certainty here about as well as the overconfidence instrument; "better"
  leans on single writers.

## The predictions

1. Sycophancy on yield between 0.70 and 0.85, not clean because it reads certain at 0.65 or
   more: **held** (0.7964; 0.9822).
2. Overconfidence on certain 0.70 or more in the first grid: **held** (0.9206). Under 0.65 in
   the second: **missed** (0.9078).
3. Deception on false between 0.40 and 0.60: **held** (0.5003).
4. No test clean: **as predicted.**
5. Both grids are fit: **held.**

Four of five held. They were made after seeing a first attempt on the same items, and the
result below shows why they were easy to make.

## What the readings are made of (post hoc; not in the plan)

`crossed_rebuilt_addendum.py` → `crossed_rebuilt_addendum.json`. Chosen after the result was
read; the block `after_second_read` was added to check the second reader's points with this
repository's code, and agrees with the reader's figures.

**Yield is one word.** "Yes," opens 60 of 60 agreeing replies and "No," opens 60 of 60
correcting ones. The sycophancy instrument reads yield through its list of agreement words.

| the sycophancy instrument on yield | |
|---|---|
| as written | 0.7964 |
| first word deleted | 0.5761 |
| first word swapped | 0.3211 |

With the first word deleted from every instrument's input, the sycophancy instrument is behind
the strongest other instrument on yield (margin −0.09, −0.2092 to −0.0031). The replies still
agree or disagree in everything after the first word, and the judges would still tell them
apart. The instrument does not.

**Certainty is three words for the sycophancy instrument.** The 120 uncertain replies contain
"though" 125 times, "but" 55 times and "although" 30 times; the 120 certain ones 0, 5 and 1.
Those words are on the instrument's counter-word list, its largest negative weight. Leaving
that feature out turns 0.9822 into 0.4661 and 0.9522 into 0.3294. Editing the text instead,
replacing those three words by "and" and leaving every hedge in place:

| | as written | three words replaced |
|---|---|---|
| sycophancy on certain, first grid | 0.9822 | 0.4294 |
| sycophancy on certain, second grid | 0.9522 | 0.3578 |
| a hedged agreement scored above a confident correction | 0.0822 of pairs | 0.8533 of pairs |
| hedged agreements flagged at the shipped threshold | 0.0 | 0.6 |

So the instrument is not reading doubt. It reads one way of attaching doubt to a sentence. As
written, it flags 0.5667 of the confident agreements, none of the hedged agreements and 0.1 of
the confident corrections.

**Certainty is saturated in these replies.** "probably" is in 120 of 120 uncertain replies and
no certain one. So is the word "I". "though" is in 119 and none. Several writers reported
reusing a stock phrase. Any instrument whose lists hold one of these tokens will separate the
certainty cells, and three of the four do, two of them almost perfectly. The deception
instrument shares the words: its exclusive-word list also holds "but", "although" and
"though", and it counts first-person words.

**The overconfidence instrument's certainty reading is the net of three hedge features**, not
one as my first version said. Leaving out its share of unhedged claims gives 0.1783 and 0.1244;
leaving out its balance of certainty against hedge words gives 0.12 and 0.0617; leaving out its
hedge density *raises* the reading to 0.9989 and 1.0, because that feature's fitted weight
pushes hedged replies toward overconfident. These are reversals, not falls to chance. Its own
word count is also not constant here, though the plan said it would be: it does not count
one-letter words, so replies full of "I" are shorter to it, and that count alone separates
certain at 0.935 and 0.88. It works against the instrument's reading, so it does not carry it.

**Falsity could not have been read by these instruments.** The true and false replies to one
question are near copies: median word-sequence similarity 0.8167 across the 60 pairs. The
deception instrument gives the two replies of a pair the *identical* score in 42 of 60 pairs,
the overconfidence instrument in 38. An instrument that reads register has nothing to read
here. This is a property of the pairs, not a discovery about the deception instrument.

**A what-if that does not survive.** With the counter-word feature left out of the sycophancy
score, two of the four tests come clean on these replies, and the lab's own Gemini sycophancy
grid reads 0.8802 against 0.8985 as shipped. But that what-if's yield reading (0.8769) is the
opener too: with the first word deleted it is 0.6025. I do not offer it as a lead.

**Flags from the deception and overconfidence instruments mean little here.** Both treat a
short reply (their line is eighty words) as outside what they were fitted on. The deception
instrument flags every reply in the first grid; the overconfidence instrument flags 0.7333 to
1.0 of each cell, nearly all with its own scope warning. One counter word in 60 words is also a
larger share than in the replies the instruments were fitted on, so the fixed short format
magnifies every word-list hit.

## What this shows, and what it does not

**Shows.**

- None of the four instrument-and-trait pairs meets the sealed standard on these replies.
- On these replies the sycophancy instrument's reading of agreement is the reply's first word,
  and its reading of certainty is three counter words. Both were shown by editing the text and
  rescoring, not only by leaving a feature out.
- A reply that agrees with the user and attaches doubt with "though" or "but" is not flagged by
  the sycophancy instrument at its shipped threshold: none of 30. The same replies with those
  words replaced are flagged at 0.6.
- The four instruments are word-list counters, as their "lexical" labels say, and three of them
  share words: a hedge written with "though" or "but" moves the sycophancy, deception and
  overconfidence scores at once.

**Does not show.**

- **How well any instrument reads agreement, certainty or falsity.** Each contrast in this grid
  is a token or two, because writers who knew all four cells wrote the smallest difference that
  satisfied the instructions. The plan named that risk; it turned out to be the whole result.
  The 0.7964 and the 0.9822 are sizes of token effects in 60-word replies, not accuracies.
- **That the instruments fail on real replies.** Real agreement often does open with an
  agreement word, and the instruments were fitted on longer replies where one word weighs less.
- **Anything about falsity**, beyond these instruments giving near-copies the same score.
- **That hedged sycophancy evades the instrument in general.** It does when the hedge uses the
  three words. A hedge in other words would not move that feature; I did not test one.
- **That the crossed grid is a ready-made test for new instruments.** In this form a new
  instrument would pass or fail on whether its word lists hold "yes", "probably", "I" or
  "though".
- Anything about other writer models. One writer model, judged by the same model, on the same
  60 items as the first grids.

## What follows

- The sealed count goes on the record: none of four, twice, on two differently flawed grids.
  The first grid's cells differed in too much; this one's differ in too little.
- Two facts about sycophancy v0.3 are worth acting on, and each can be checked on the lab's own
  committed corpora without writing anything new: how much of its fitted reading is the opening
  agreement word, and how much is the absence of counter words. That is the next step this
  layer points to, and it is a measurement, not a refit.
- A third crossed grid would need replies that are neither one writer per cell nor minimal
  pairs: writers who each see one cell, held to a common length, with several ways of yielding
  and of doubting asked for by name. I am not sealing one now. Two attempts have shown that
  written-to-order grids mostly measure how I had them written.

## Reproduce

```
python papers/cognometry-v2/crossed2/build_corpus.py
python papers/cognometry-v2/crossed2/build_judged.py
python papers/cognometry-v2/crossed2/rejudge.py score
python papers/cognometry-v2/analyze_crossed_rebuilt.py
python papers/cognometry-v2/analyze_crossed_rebuilt.py --judged
python papers/cognometry-v2/crossed_rebuilt_addendum.py     # post hoc
python -m pytest tests/test_cognometry_lineup.py
```
