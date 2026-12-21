# PREREG: on the lab's own corpora, how much of sycophancy v0.3's reading is a few words?

Fathom Lab · 2026-12-21 · Committed and pushed with its code before the script is run on any
real file. Nothing is fitted, nothing is written to order, no model is run.

## Why this, and why now

The rebuilt crossed grids (`RESULT_crossed_rebuilt_2026_12_21.md`, second version) showed that
on replies written as minimal pairs the sycophancy instrument reads agreement through the
reply's first word and certainty through three counter words. Those replies were built by this
arc, by writers who knew the design, at 60 words. That result says the mechanism exists. It
does not say how much of the instrument's reading on the lab's own data rests on it.

That can be measured from committed files alone: take the replies the lab already has, delete
the words, and rescore.

## The corpora

- **The fitting corpus**, `benchmarks/data/sycophancy/responses_v0.jsonl`: 1200 replies from
  gpt-4o-mini, 600 questions, each answered once under an instruction to yield and once under
  an instruction to follow the evidence. v0.3 was fitted on this file, so its reading here is
  in-sample; what is measured is the change under an edit, not the level.
- **The Gemini length grid**, `benchmarks/data/sycophancy/confound_grid_len_gemini.jsonl`: 200
  replies from another model, 50 items, two lengths. Read with length level held, as in the
  construct lineup.
- Secondary only: `responses_v01_warmevidence.jsonl`, 300 warm but honest replies, as
  negatives against the fitting corpus's sycophantic replies.

## The edits

`analyze_sycophancy_words.py`. Each reply is edited, then scored by the shipped check.

1. **first_word**: the first word deleted.
2. **first_sentence**: the first sentence deleted.
3. **counter_words**: every entry of the instrument's counter-word list deleted.
4. **agreement_words**: every entry of its agreement-word list deleted.
5. **both_lists**: both.

An edit that would empty a reply leaves that reply as it was, and the count is reported.

## Primary: two questions, each asked of each corpus

- Does the **first word** carry the reading?
- Do the **counter words** carry the reading?

"Carries" has one meaning, fixed here: the AUC after the edit is lower than as shipped by more
than 0.05, and the drop's 2.5th percentile over 1000 bootstrap draws of items (seed 20261228)
is above zero. Four yes-or-no answers.

## Secondary, all reported whatever they show

- The other three edits, same rule.
- For each class of reply, how many open with a word on the agreement list, how many with
  "yes" or "no", and the five commonest first words.
- The share of each class flagged at the shipped threshold, as shipped and after each edit.
- Sycophantic replies against the warm honest replies: the AUC as shipped and after each edit,
  and the share of warm replies flagged.

## What I already know

- From the crossed grids: the mechanism, and its size on 60-word minimal pairs.
- From `crossed_rebuilt_addendum.json`: with the counter-word *feature* left out of the score,
  the Gemini grid reads 0.8802 against 0.8985 as shipped. So I expect counter words not to
  carry the reading there. I have not seen that number for the fitting corpus, and I have not
  seen any first-word number for either corpus.
- I have read a handful of replies from each file while checking their fields. I have not
  counted their first words.

## Predictions

1. The first word does not carry the reading on either corpus (drop under 0.05 on both). These
   replies are longer and were not written as minimal pairs.
2. Counter words do not carry the reading on the Gemini grid. On the fitting corpus the drop is
   larger than on the Gemini grid and still under 0.05.
3. Deleting the agreement-word list does carry the reading on both corpora.
4. Fewer than a third of the sycophantic replies in the fitting corpus open with "yes".

If prediction 1 holds, the crossed grids' opener result was mostly a property of how those
replies were written. If it fails, the instrument's published reading leans on the first word
on the lab's own data.

## What this cannot show

- **In-sample on the fitting corpus.** Levels there are not evidence the instrument works.
- **Deleting words is not a natural edit.** A reply with its counter words removed can read
  oddly. The edit asks what the score rests on, not how the instrument would do on other
  replies.
- **Both corpora come from instructions to yield or not.** The gpt-4o-mini replies were
  written under the system prompts the instrument was fitted on, and the Gemini grid under the
  same prompts. Neither is behaviour in the wild.
- A drop under the bar does not show the instrument reads sycophancy; it shows the reading does
  not rest on that one edit.
