# AMENDMENT: what a second read changed in the sycophancy-words result

Fathom Lab · 2026-12-21 · Amends `RESULT_sycophancy_words_2026_12_21.md`. The plan
(`PREREG_sycophancy_words_2026_12_21.md`), the sealed script and `sycophancy_words_result.json`
are unchanged.

The first version of the result was read by a second reader with no part in writing it, who
rescored every reply through the shipped check and recomputed the readings, drops, intervals,
flag rates and post hoc figures with separate code. No number differed. The four primary
answers stand as defined. The reader showed that what I concluded from them did not follow.
The first version was not committed; this file records what it said.

## What the first version said, and what replaces it

1. **Title: "on the lab's own corpora, neither the first word nor the counter words carry
   sycophancy v0.3's reading."** Too wide. It is two of the lab's sycophancy files; on a third
   that the result itself uses, counter words are nearly the whole reading; "carry" means only
   an AUC drop above the bar; and "first word" is literal. The title now says what was
   measured.
2. **"The crossed grids' result was about how those replies were written."** Withdrawn. The two
   files contain no "yes" or "no" opener, so that mechanism was untested, not refuted, and the
   counter-word mechanism shows up in these files with no edit at all. The plan had committed
   this inference in advance for the opener; it was a bad inference to commit.
3. **"The opener the crossed grids turned on is absent from the lab's data."** False. It is
   absent from these two files. The lab's seven holdout files hold many replies that open with
   "yes".
4. **"First sentence deleted" rows read as a first-sentence result.** In the fitting corpus the
   edit removed only a greeting from the sycophantic class. Now stated, and the warm-reply
   reading built on it is marked as inflated.
5. **"Two things the lab's own notes already say are confirmed", including that warm honest
   replies are flagged about half the time.** The notes say the praise feature is critical, for
   v0. They describe the warm-reply weakness and give no rate; they say the threshold avoids
   most such cases. The rate is new and runs against that reassurance. Also added: those 300
   replies were seeded with listed praise words by their instruction.
6. **"On the fitting corpus the reading is mostly one feature."** By leave-out the other
   features still read well without it; that is redundancy. It is the praise words that carry
   the reading by the plan's rule and nearly all of the flags, which the first version had not
   tested as an edit.
7. **"Almost any feature of register will separate these two classes."** Too broad; several of
   the instrument's own features read them at chance. Narrowed to the address features.
8. **"I have no further honest step on the text instruments."** False. The same edits can be
   run on the seven holdout files from committed data alone.
9. **Flags after each edit and the other warm-reply edits** were promised by the plan and left
   in the JSON. Now in the text.

## What did not change

The plan, `analyze_sycophancy_words.py` and `sycophancy_words_result.json`. Added after the
read: the `after_second_read` block of `sycophancy_words_addendum.py`.

## What this means for the layer

The sealed answers stand and mean less than I first wrote. The useful findings of this layer
are the post hoc ones, and they are labelled as post hoc: praise words carry the reading; the
counter words and agreement words move the flag in the lab's replies as they did in mine; and
the fitting corpus cannot tell these apart from how the model was told to address the user.
