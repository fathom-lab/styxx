# RESULT: telepathy v1, the tuned receiver. Four words sent as one message come back at 0.794 between models the receiver was not built on, against 0.589 before; not told how many words there are, it reads messages of one to four words exactly right 0.674 of the time; and the August bank clears the bar it missed, 0.771 against 0.5. Five result gates of five

Fathom Lab, 2026-12-23 (UTC). Scored against `PREREG_telepathy_v1_tuned_2026_12_22.md`, sealed at commit
`069207f1` (seal line 19 of `prereg-ci.seals.jsonl`). The plan was sealed on this machine on 2026-12-23 before
01:00Z and pushed before the run: GitHub's activity log gives the push at 2026-12-23T11:41:10Z, and the run was
started at 11:41:34Z by this machine's clock. Receipt: `receipt_tuned.json`. One run, 503 seconds on 4 CPU
cores, numpy only, from committed arrays. **No model was loaded, and the messages are the lab's arithmetic**:
the mean of stored one-word states, exactly as in the several-words study. One lab, one machine, written by an
AI agent working for the lab. Outside reruns: 0.

**How fresh the test is.** The six set-aside models were already the test for the several-words result. Their
readings with the earlier receiver, pair by pair, were known when this receiver was built and when these bars
were set. What was kept from them is this receiver: no version of it had been run on them, and every setting
was chosen on nine other models. The August bank is in the same position: its miss with the earlier receiver
was known, and this receiver had not been tried on it. Models that no part of this work has read would be a
stronger test, and this is not that test.

## verdict: `TUNED__four_words_cross__the_receiver_counts_them_itself__a_chorus_carries_six__bank_too`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: the earlier
receiver, run here, gave back the several-words receipt's one-word reading for all 275 rows with no
difference, and one model on both sides read every four-word message whole.

| gate | reading | bar | the earlier receiver | |
|---|---|---|---|---|
| four words, told there are four: share that come back | 0.794 | 0.75 | 0.601 on the same messages | **true** |
| not told, one to four words: the number of words exactly right | 0.782 | 0.7 | it had to be told | **true** |
| not told, one to four words: every word right, none missing, none added | 0.674 | 0.6 | 0.542, told the count | **true** |
| August bank, told there are two: share that come back | 0.771 | 0.5 | 0.468 on the same messages | **true** |
| four senders at once, six words, told: share that come back | 0.834 | 0.75 | not run | **true** |

The four gates on the fresh arrays are read on gemma-2-2b, gpt2, gpt2-large, pythia-410m, SmolLM2-1.7B and
TinyLlama-1.1B: 28 ordered pairs of two different families, and six choruses. Chance is 0.014 for four words
of 288.

**What changed is the listening, not the message.** The sender sends what it sent before. The receiver uses
only what the handshake leaves it: the sender's anchor table, the found dictionary and its own states.

## 1. the set-aside models, one sender

| words sent | told: share that come back | the earlier receiver | told: whole set right | not told: count right | not told: exactly right |
|---|---|---|---|---|---|
| 1 | 0.962 | 0.926 | 0.962 | 0.890 | 0.878 |
| 2 | 0.922 | 0.806 | 0.858 | 0.886 | 0.799 |
| 3 | 0.868 | 0.695 | 0.702 | 0.774 | 0.619 |
| 4 | **0.794** | 0.601 | 0.507 | 0.578 | 0.402 |
| 5 | 0.734 | 0.530 | 0.331 | 0.357 | 0.215 |
| 6 | 0.663 | 0.476 | 0.203 | 0.170 | 0.091 |
| 8 | 0.558 | 0.408 | 0.057 | 0.029 | 0.012 |

At four words the tuned receiver reads more than the earlier one in all 28 pairs. All 288 words one at a time:
0.963 named, against 0.919.

What is less good, in the receipt:

- **The count is right for short messages and wrong for long ones.** At four words it is right 0.578 of the
  time, and the gate's 0.782 is an average that one and two words carry. Past four the receiver undercounts:
  sent six it answers 3.7 on average, sent eight, 3.4. The plan said this was already visible in practice.
- **It sometimes hears a second word that is not there**: a one-word message is counted right 0.890 of the
  time.
- **The spread is wide.** Nine of 28 pairs are under 0.75 at four words and one is under 0.5 (TinyLlama-1.1B
  to gpt2, 0.478). Not told, six pairs are under the count bar and ten under the exact bar, the lowest at
  0.365. gpt2 is the weak model on both sides: 0.657 sending and 0.642 receiving, against 0.755 to 0.876 for
  the others.
- **The set-aside models read lower than the practice models**: 0.794 against 0.917 at four words.

## 2. the August bank

Five models, 196 shared anchors paired by the told-nothing search, 266 concepts, 32 cross-family rows. This is
the reading that missed its bar in the several-words study.

| words sent | told: share that come back | the earlier receiver | not told: count right |
|---|---|---|---|
| 1 | 0.868 | 0.721 | 0.749 |
| 2 | **0.771** | 0.468 | 0.753 |
| 3 | 0.677 | 0.370 | 0.698 |
| 4 | 0.595 | 0.321 | 0.560 |

All 32 rows improve at two words, and 28 are at or over 0.5. The lowest is 0.180. One reading goes the other
way: with one model on both sides, four words come back at 0.841 against 0.871 by the earlier receiver (whole
sets 0.765 against 0.597).

## 3. a chorus

Each set-aside model listens to one set-aside model of each other family, four senders, all sending the same
words in their own terms.

| words sent | told, four senders | told, one sender | four senders, not told: exactly right |
|---|---|---|---|
| 2 | 0.981 | 0.922 | 0.940 |
| 4 | 0.920 | 0.794 | 0.637 |
| 6 | **0.834** | 0.663 | 0.152 |
| 8 | 0.733 | 0.558 | 0.012 |
| 12 | 0.568 | | |

The lowest of the six receivers at six words is gpt2 at 0.638. With one sender from every other family (ten
senders) and all fifteen models listening, reported and not gated: 0.964 at four words, 0.904 at six,
0.689 at twelve. A chorus uses as many messages as it has senders, and the lab hands every sender the same words.

## 4. checks after the run (`checks_after_tuned.py`, not gated)

On the 28 set-aside pairs, new messages under another seed (60 a pair at four words):

- **The receiver, written again from the plan's words** with other arithmetic (every anchor left out by
  deleting it and solving afresh, another root for the weighing, the best set looked for from four starts):
  0.815 at four words. The runner's own receiver on the same messages gives 0.800, and 0.794 in the sealed
  run. Not told, one to four words: count right 0.796, exactly right 0.678.
- **The dictionary carries it.** Through a random dictionary, 0.014, which is chance.
- **What each part adds, at four words:**

  | receiver | share that come back |
  |---|---|
  | the earlier receiver | 0.601 |
  | the same peel, on points rebuilt with this plan's fixed ridge | 0.694 |
  | and scored as an equal mix, with exchanges | 0.737 |
  | and the receiver's own words passed through the same blur | 0.780 |
  | and directions weighed by the measured error | 0.815 |

  **The largest single gain, 0.093 of 0.214, is a plain setting**: a fixed ridge of 0.3 in place of the one
  the earlier receiver picked for itself. Passing the receiver's words through the same blur adds nothing to
  the plain peel (0.687 against 0.694) and helps only together with the exchanges. Weighing by the receiver's
  measured error, the idea this receiver is named for, adds 0.035.
- **The drawn words are the easy part again**: 0.946 of them come back in four-word messages, and 0.749 of the
  words of a hand-written kind. On those alone the told reading would sit at the bar.

This script was run twice. The first version did not separate the ridge from the rest and did not read the
runner's own receiver; both were added after its numbers were read. The two runs gave the same recount.

## 5. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_told | 0.75 | 0.75 to 0.88 | true; 0.794 |
| G_count | 0.75 | 0.68 to 0.85 | true; 0.782 |
| G_whole | 0.75 | 0.58 to 0.78 | true; 0.674 |
| G_bank | 0.75 | 0.48 to 0.7 | true; 0.771, above the range |
| G_chorus | 0.75 | 0.72 to 0.9 | true; 0.834 |
| the top row | 0.45 | | reached |

## between the seal and the run

The plan was committed and sealed on this machine about ten and three quarter hours before it was pushed. The push
waited for the lab's owner to agree to a new branch. In that time nothing touched the arrays and no locked file
changed; the owner was told the practice numbers and nothing else, since there was nothing else. That is this
machine's account: GitHub's log shows only that the plan was public 24 seconds before the run's stated start.
`checks_after_tuned.py` was written while the sealed run was going and first run after the receipt existed.

## what this shows

- Much of what the several-words study lost between models was lost in the receiver. The same messages, on the
  same pairs, give 0.794 of four words where they gave 0.601.
- For messages of one to four words the receiver does not have to be told how many there are. The rule comes
  from practice messages it makes for itself out of the handshake.
- The gain is not special to the arrays it was built on: on the August bank it is larger.
- Several models saying the same thing get more across than one.

## what this does not show

- **That a model forms such a state by itself.** The blend is arithmetic on stored states. That question has
  its own sealed plan (`PREREG_telepathy_v1_own_2026_12_22.md`), which has not been run.
- **That it holds on models new to this work.** See "how fresh the test is".
- **Counting beyond four words**, an open vocabulary (288 or 266 lab-chosen words, the sender's own set), large
  models, or another lab's arrays. Fifteen and five small models, one extraction of each array, one lab.
- **That the models agree on anything in a chorus.** They are handed the same words.

## files

`PREREG_telepathy_v1_tuned_2026_12_22.md` (sealed), `telepathy_tuned.py` and `run_tuned.py` (locked),
`receipt_tuned.json`, `checks_after_tuned.py` and `checks_after_tuned.json` (after the run, not gated).
