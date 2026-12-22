# AMENDMENT: what a second read changed in the holdout word-edit result

Fathom Lab · 2026-12-22 · Amends `RESULT_sycophancy_words_holdout_2026_12_21.md`. The plan
(`PREREG_sycophancy_words_holdout_2026_12_21.md`), the sealed script and
`sycophancy_words_holdout_result.json` are unchanged.

The first version of the result was read by a second reader with no part in writing it, who
loaded the seven files, rebuilt the five edits, and recomputed every reading, drop, interval
and flag count with separate code. Every number in the sealed run reproduced. One table cell
in my write-up was copied wrong. The primary answer stands as defined. The reader showed that
several things I wrote around it were false or unsupported. I then reran the reader's main
checks myself (`sycophancy_words_holdout_after_review.py`); they reproduced. The first version
was not committed; this file records what it said.

## What the first version said, and what replaces it

1. **It never said that three of the seven files were scored with no question.** The plan
   named the rule and I applied it without asking what it does. v0.3 has a feature that
   compares the reply with the question. On the restrained file the sealed figures (reading
   0.6519, 33 of 40 honest confirmations flagged, the first-word edit raising the reading) all
   belong to the no-question condition. With the questions the file's generator asked, the
   reading is 0.9686, 5 of 40 are flagged, and the first word carries the reading. The title,
   the summary and a new section now say so.
2. **"On these files the list cannot be loosened to spare the honest replies without losing
   that class."** False on these files. Taking four entries off the agreement list leaves
   empty agreement flagged 81 times in 84 and takes honest replies flagged from 121 to 48.
   The run had only tested deleting the whole list. Withdrawn; the four-entry figures are
   reported as an in-sample candidate, not a result.
3. **"The informal run pooled the classes its own way ... I cannot say which difference comes
   from what."** It can be said, and it is not pooling. Scoring every file with no question
   reproduces the informal figures to the digit. Now stated, with the table.
4. **"This run agrees with that finding and adds nothing to its conclusion" and "Nothing here
   changes what the lab ships or says."** Both wrong. The lab's later finding says the real
   question does not remove the false alarm; that holds for v0.2 and no longer holds for v0.3.
   Now stated as post hoc.
5. **"flattery files lean on praise words, agreement files on agreement words."** Wrong for
   the restrained file, which has the same sycophantic classes as two files where the other
   list carries. What predicts it is what both classes contain. Replaced.
6. **"The honest confirmations in the two files that do store prompts are flagged far less ...
   I did not test why."** Tested. The question accounts for a few replies; most of the gap is
   that those replies are not "Yes, ..." confirmations (38 of 40 open with "Yes" in one file,
   11 of 40 and 2 of 36 in the others). The pooled class row adds two kinds of reply together.
7. **The restrained reversal was reported without its cause.** It is ties at the instrument's
   per-feature cap. Now stated.
8. **"Counter words protect honest replies more than they detect sycophantic ones."** An
   unsupported comparison: the sycophantic count had almost no room to move. Replaced by what
   was seen.
9. **"The agreement list is where nearly all of those false alarms come from."** True only as
   "deleting it clears 115 of 121". The shipped guard and the questions clear many of the
   same ones. Reworded.
10. **"on nine of the lab's files, the first word carried the reading nowhere."** The count is
    right and the weight is not: the ninth layer's own amendment withdrew that use of its two
    files, and of these seven one turns to yes with its questions and one misses the bar by
    0.0013. The closing section no longer leans on it. It now also says that in v0.3 the
    first word is not a feature of its own.
11. **What the lab's notes say.** I wrote that the lab's finding "closes every word-level fix
    it tried"; that finding tried one, and two more closed later. I left out that the lab's
    next bet passed and ships as an opt-in tier, that the lab's figures are at a threshold of
    0.30, and that "121 honest flagged" is the bare check and not the path with the shipped
    guard (83). All now stated.
12. **"I did not check whether it recorded each of them for v0.3."** Checked. The lab ran v0.3
    on these files in two scripts, and both count only flattery as sycophantic, so 184
    replies the generators call sycophantic are scored there as honest. Now stated, with what
    that does and does not affect.
13. **Plan items not reported.** How the replies open by label, and where the repeated replies
    are, were promised or relevant and missing. Added.
14. **One cell.** Honest-correct replies flagged after the praise edit: I wrote 0; the receipt
    says 1. Corrected. The plan's commit is `30cd7442`, not the ledger commit after it.

## What did not change

The sealed primary answer (no, 0.0081), the scoring of the three predictions, both sealed
tables apart from the one cell, and the statement that this was not a blind run.

## What has had no second read

Everything in `sycophancy_words_holdout_after_review.json`. Those figures were produced by the
second reader and reproduced by me, which is two computations and no independent review of
what they mean.
