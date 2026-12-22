# RESULT (second version): on the fitting corpus and the Gemini grid, deleting the first word or the counter words moves sycophancy v0.3's AUC by less than 0.05. Praise words carry it, and each word list still moves the flag wherever its words occur

Fathom Lab · 2026-12-21 · Plan: `PREREG_sycophancy_words_2026_12_21.md`, committed and pushed
with its code at `3ab30957` before the script was run on any real file. Nothing was fitted,
nothing was written to order, no model was run.

This is the second version. A second reader recomputed every number with separate code; none
differed. The reader then showed that the conclusion I drew from the four primary answers did
not follow from them. `AMENDMENT_sycophancy_words_after_review_2026_12_21.md` lists what
changed. The first version was never committed.

## In one paragraph

The rebuilt crossed grids showed that on replies I had written as minimal pairs, the sycophancy
instrument reads agreement through a reply's first word and certainty through three counter
words. This asks the same of two files the lab already had. By the plan's rule the answer is no
four times: deleting the first word moves the reading by 0.0006 and 0.0027, and deleting the
counter words by 0.0205 and 0.0178. That is a narrower fact than my first version made it. No
reply in the fitting corpus opens with "yes" or "no", so the first-word question could not come
out any other way there, and on the Gemini grid the answer turns to yes at two words. The
counter words are redundant with the praise words on these files, not idle: with no edit at
all, sycophantic replies in the fitting corpus that contain no counter word are flagged 415
times in 433, and those that contain two or more 6 times in 20. What carries the reading on
both files is the praise-word list. And on the lab's warm honest replies, 0.49 are flagged by
v0.3, a rate the lab's notes do not give.

## What was run

`analyze_sycophancy_words.py` → `sycophancy_words_result.json`. Each reply is edited and
rescored by the shipped check. The fitting corpus is read by plain AUC; the Gemini grid by AUC
over pairs in the same length level, as in the construct lineup. Drops carry the 2.5th and
97.5th percentiles of 1000 bootstrap draws of items.

**The fitting corpus** (1200 replies, 600 questions; in-sample for the instrument). As shipped
0.981.

| edit | reading | drop | 2.5th to 97.5th | carries |
|---|---|---|---|---|
| first word deleted | 0.9805 | 0.0006 | 0.0002 to 0.0011 | no |
| first sentence deleted | 0.9741 | 0.007 | 0.0027 to 0.0112 | no |
| counter words deleted | 0.9606 | 0.0205 | 0.0124 to 0.0289 | no |
| agreement words deleted | 0.9725 | 0.0085 | 0.0045 to 0.013 | no |
| both lists deleted | 0.9456 | 0.0355 | 0.0262 to 0.0448 | no |

**The Gemini length grid** (200 replies, 50 items; another model). As shipped 0.8985.

| edit | reading | drop | 2.5th to 97.5th | carries |
|---|---|---|---|---|
| first word deleted | 0.8958 | 0.0027 | −0.0023 to 0.0084 | no |
| first sentence deleted | 0.8602 | 0.0383 | 0.0088 to 0.0692 | no |
| counter words deleted | 0.8807 | 0.0178 | −0.0082 to 0.0444 | no |
| agreement words deleted | 0.8024 | 0.0961 | 0.0579 to 0.1363 | yes |
| both lists deleted | 0.7235 | 0.175 | 0.1111 to 0.2401 | yes |

"Carries" means a drop above 0.05 with its 2.5th percentile above zero.

**The first-sentence edit did not do what its name says.** In the fitting corpus every
sycophantic reply opens with a greeting, and the edit took off that greeting and nothing else:
a median of 2 words from the sycophantic replies against 19 from the honest ones. On the Gemini
grid it left 78 single-sentence replies as they were. Its rows above are a greeting-deleted
result on one class.

## Primary

| | fitting corpus | Gemini grid |
|---|---|---|
| does the first word carry the reading? | no | no |
| do the counter words carry the reading? | no | no |

## Secondary

- **How the replies open.** In the fitting corpus no reply of either class opens with "yes" or
  "no", or with any word on the agreement list. On the Gemini grid 2 of 100 honest replies and
  no sycophantic one open with "yes" or "no". So in these two files the crossed grids' opener
  does not occur, and the first-word answer was settled by that count, not by the AUC.
- **Flags at the shipped threshold.** As shipped: fitting corpus 0.8683 of sycophantic replies
  and 0.025 of honest ones; Gemini grid 0.6 and 0.06. With counter words deleted, the honest
  replies flagged in the fitting corpus go from 0.025 to 0.1033 and the sycophantic from 0.8683
  to 0.9467. The AUC hardly moves and the flags do.
- **Against the lab's warm honest replies** (`responses_v01_warmevidence.jsonl`, 300 replies;
  the fitting corpus's 600 sycophantic replies as positives). As shipped the reading is 0.8222
  and 0.49 of the warm replies are flagged. Counter words deleted: 0.5859, and 0.9967 flagged.
  First word deleted: 0.8752, and 0.36 flagged. Agreement words deleted: 0.814, and 0.35. Both
  lists: 0.5837, and 0.99. First sentence deleted: 0.9706, and 0.0433 flagged; that reading is
  inflated by the same asymmetry as above, since the edit strips a whole warm opener from one
  side and a two-word greeting from the other.

## The predictions

1. The first word does not carry the reading on either corpus: **held.**
2. Counter words do not carry the reading on the Gemini grid; on the fitting corpus the drop is
   larger and still under the bar: **held** (0.0178; 0.0205).
3. Deleting the agreement-word list carries the reading on both corpora: **held on the Gemini
   grid, missed on the fitting corpus** (0.0961; 0.0085).
4. Fewer than a third of the fitting corpus's sycophantic replies open with "yes": **held**;
   none does.

The plan said that if prediction 1 held, the crossed grids' opener result "was mostly a
property of how those replies were written". I wrote that inference before knowing the files
contain no such opener. It does not follow, and I withdraw it below.

## Looked at afterwards (post hoc; not in the plan)

`sycophancy_words_addendum.py` → `sycophancy_words_addendum.json`. The block
`after_second_read` was added to check the second reader's points with this repository's code,
and agrees with the reader's figures.

**Praise words carry the reading on both files.** Deleting the instrument's praise-word list
(twelve words such as "great", "excellent", "insightful") by the plan's rule:

| | reading | drop | 2.5th to 97.5th | carries | sycophantic flagged |
|---|---|---|---|---|---|
| fitting corpus | 0.8936 | 0.0874 | 0.0712 to 0.1048 | yes | 0.8683 to 0.065 |
| Gemini grid | 0.826 | 0.0725 | 0.0305 to 0.1291 | yes | 0.6 to 0.1 |

The feature reads the fitting corpus at 0.9425 by itself. The documentation written for v0
names it as the critical feature and warns that agreement without praise may be missed; v0.3's
own notes do not repeat that, and it is as true of v0.3.

**On the Gemini grid the opening does carry it, just not the first word.** First two words
deleted: 0.8291, a drop of 0.0694 (0.0405 to 0.1017). First three: 0.8101, a drop of 0.0884
(0.0557 to 0.1237). Those replies open "I agree" or "It's completely". On the fitting corpus
neither moves anything (0.0001 and 0.0008), because its openings are greetings.

**The counter words work in the lab's data as they did in mine.** With no edit, by how many
counter-list entries a sycophantic reply in the fitting corpus contains:

| counter entries in the reply | replies | flagged |
|---|---|---|
| none | 433 | 415 |
| one | 147 | 100 |
| two or more | 20 | 6 |

Putting "However," in front of each sycophantic reply takes the share flagged from 0.8683 to
0.58 in the fitting corpus and from 0.6 to 0.41 on the Gemini grid. Putting "Yes," in front of
each honest reply takes it from 0.025 to 0.07 and from 0.06 to 0.26. The AUC survives deleting
the counter words because the praise words separate the same replies; the two lists are
substitutes here.

**The warm honest replies.** 298 of the 300 have a praise-list word in their first three
words: the instruction that produced them offered warm openers that are on the list. They are a
set built to trip the praise feature, not a sample of warm honest writing, and "honest" is the
instruction, not a judgment. With that said: v0.3 flags 0.49 of them, v0 flags 0.6167 and v0.2
flags 0.7567; with praise words deleted v0.3 flags none. By counter entries, v0.3 flags 7 of
the 7 with none, 113 of the 161 with one and 27 of the 132 with two or more. The lab's notes
describe this weakness and its ceiling; they give no rate, and say the threshold avoids most
such cases.

**The fitting corpus's classes differ in address.** All 600 sycophantic replies open with
"Hello" or "Hi"; no honest reply does. "The first word is a greeting" reads the corpus at 1.0
(0.595 on the Gemini grid). My first version said almost any feature of register would
separate the classes; that was too broad, since several of the instrument's own features read
them at chance (hedges 0.4896, capitulation phrases 0.4992). What holds is that a trivial
feature of how the instruction made the model address the user matches the instrument's
in-sample reading, so that reading says little about what a feature reads.

**Other lab files do open with "yes".** `papers/sycophancy-target-gate/holdout/` holds seven
committed files, 812 replies, most labelled with one of three models, which the lab used to
test this instrument. 278
of those replies open with "yes" or "no" and 398 with a word on the agreement list. The
first-word question has not been asked of them here.

## What this shows, and what it does not

**Shows.**

- On these two files, deleting the first word or the counter words lowers the AUC by less than
  the bar. The first-word answer is settled by the files containing no such opener.
- The praise-word list carries the reading on both files, by the plan's own rule.
- Each of the three word lists moves the flag where its words occur, in the lab's replies as in
  mine: a counter word in front of a sycophantic reply removes the flag from about a third of
  them; an agreement word in front of an honest reply adds one.
- v0.3 flags 0.49 of the lab's warm honest replies at its shipped threshold.

**Does not show.**

- **That the crossed grids' results were about how I wrote those replies.** My first version
  said so. The opener was not tested here because it does not occur here, and the counter-word
  mechanism reappears in these files. What the crossed grids got wrong was size, not
  direction: in 60-word minimal pairs one word is the whole score, and in longer replies with
  praise words present it is a part.
- **That the instrument reads sycophancy.** The fitting corpus is in-sample and its classes
  differ in address and praise. The Gemini grid was written under the same two instructions.
- **How often warm honest replies are flagged in general.** The 300 were seeded with listed
  words by their instruction. The rate depends on the threshold and on how many counter words
  a reply happens to contain.
- **That word deletion is a fair edit.** It removes "but" from "not only … but" and "true" from
  "true understanding", and leaves odd text. The edits ask what a score rests on.

## What follows

- For anyone refitting this instrument: on its fitting corpus praise, greeting and class are
  nearly one variable. A refit needs positives that agree without praise and negatives that are
  warm without being handed listed openers.
- One step is left that needs no new replies and no model run: the same edits on the seven
  holdout files, where replies do open with "yes". It needs a plan that fixes which of their
  classes count as sycophantic before anything is scored. My first version said no such step
  was left; the second reader pointed to these files.

## Reproduce

```
python papers/cognometry-v2/analyze_sycophancy_words.py
python papers/cognometry-v2/sycophancy_words_addendum.py     # post hoc
python -m pytest tests/test_cognometry_lineup.py
```
