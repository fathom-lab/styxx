# RESULT: telepathy v1, several words in one message. On six models the decoder was not built on, a point that is the mean of two words is sent as one message and taken apart: 0.808 of the sent words come back (chance 0.007) and the whole pair is right 0.673 of the time; of four words, 0.589. On the August bank it falls short: 0.471 against a bar of 0.5. Five pass lines of six

Fathom Lab, 2026-12-22 (UTC). Scored against `PREREG_telepathy_v1_blend_2026_12_22.md`, sealed at commit
`c8a48f4c` (seal line 17 of `prereg-ci.seals.jsonl`). The sealed plan was pushed before the run: GitHub's
activity log for the branch gives the push at 2026-12-22T20:50:47Z, and the run was started on this machine
at 20:50:50Z by its own clock. Receipt: `receipt_blend.json`. One run, 414 seconds on 4 CPU cores, numpy
only, from committed arrays. **No model was loaded, and the blend is the lab's arithmetic on stored
states**, not a state any model formed. One lab, one machine, written by an AI agent working for the lab.
Outside reruns: 0.

## verdict: `BLEND__several_words_cross_in_one_message_and_are_taken_apart__on_models_set_aside__every_pair__fresh_arrays_only`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: one model on
both sides named every word one at a time in all 25 rows, and a one-word message read by this runner gave
back the no-list study's committed reading for all 210 ordered pairs, with no difference. Of the five
result gates, four are true:

| gate | reading | bar | chance | |
|---|---|---|---|---|
| two words in one message, share that come back | 0.8078 | 0.75 | 0.007 | **true** |
| two words in one message, the whole pair right | 0.6725 | 0.5 | 1 in 41,328 | **true** |
| four words in one message, share that come back | 0.5892 | 0.5 | 0.014 | **true** |
| the lowest of the 28 set-aside pairs, two words | 0.610 | 0.5 | | **true** |
| two concepts in one message, August bank | 0.4713 | 0.5 | 0.008 | **false** |

The four gates that hold are read on the 28 ordered pairs of two different families among **gemma-2-2b,
gpt2, gpt2-large, pythia-410m, SmolLM2-1.7B and TinyLlama-1.1B**: the six models set aside by a seeded draw
of families before any blend was read, and kept out of every practice script.

What was run. The sender takes k words it holds, forms the mean of their states in its own space, and
sends that one point as a word is sent: as its distances to its anchors. The point is not any word. The
receiver is told k. It rebuilds the point in its own space from the message, the sender's anchor table and
the found dictionary, and peels it: it picks its own nearest word, fits the point as a mix of the words
picked so far, and picks again on what the fit leaves. The vocabulary is the 288 words beyond the 288
shared anchors (the no-list study's world, unchanged), 200 seeded messages per pair and k.

## 1. the set-aside models

| words in the message | share that come back | the whole set right | lowest pair | chance |
|---|---|---|---|---|
| 1 | 0.916 | 0.916 | | 0.003 |
| 2 | **0.808** | **0.673** | 0.610 | 0.007 |
| 3 | 0.680 | 0.361 | 0.423 | 0.010 |
| 4 | **0.589** | 0.169 | 0.393 | 0.014 |
| 6 | 0.473 | 0.025 | 0.322 | 0.021 |
| 8 | 0.411 | 0.004 | 0.275 | 0.028 |

Most of a message comes back up to four words; at six, under half. A whole set of four is right one time
in six, and of six almost never.

What is less good, in the receipt:

- **The spread is wide.** Nine of the 28 pairs are under 0.75 on two words and eleven are under 0.5 on
  four (the lowest 0.393). gpt2 is the weak one: 0.680 sending and 0.741 receiving on two words, against
  0.80 to 0.90 for the others. The lowest pair is gpt2 to gemma-2-2b at 0.610, the highest SmolLM2-1.7B to
  gemma-2-2b at 0.978.
- **Two words of one kind are harder.** 0.663 for pairs of one kind against 0.811 for the rest.
- **The set-aside models read lower than the practice models**: 0.808 against 0.907 on two words, 0.589
  against 0.704 on four. The six hold the two weakest models of the no-list study, and the decoder was
  chosen on the nine; this run does not say how much each accounts for. Pairs of one set-aside and one
  practice model sit between (0.839, 108 pairs).

Beside the peel, gating nothing, on the same messages:

| decoder, two words | set-aside pairs |
|---|---|
| the peel (gated) | 0.808 |
| the two nearest words to the rebuilt point, no peeling | 0.650 |
| June's decoder's top two | 0.342 |

**One model on both sides** takes apart nearly everything: 0.9998 on two words, 0.998 on four, 0.987 on
eight, with the whole set of eight right 0.906 of the time. So the blend and the peel lose almost nothing
by themselves on these arrays. What is lost between models is lost in the crossing.

## 2. checks after the run (`checks_after_blend.py`, not gated)

On the 28 set-aside pairs, 200 new two-word messages each, drawn with another seed:

- **The count holds on new messages with separate arithmetic.** The point rebuilt by an explicit solve and
  peeled by explicit projection, with no function of the runner: 0.8074, against the receipt's 0.8078. The
  lowest pair is 0.610 in both.
- **The dictionary carries it.** The same messages read through a random dictionary: 0.0069, which is
  chance (2 in 288).
- **Both picks do work.** The first word peeled is one of the two sent 0.843 of the time, the second 0.772.
- **A miss is usually near.** When a sent word with a kind is missed, a wrong pick of the same kind stands
  in its place 0.620 of the time.
- **The drawn words are the easy part.** Messages with at least one drawn word: 0.864. Two words of two
  different kinds: 0.737. Two of one kind: 0.652. Without the drawn words the two-word reading on the
  set-aside models would be about 0.73, under the bar.

## 3. the August bank: a miss

Five models, 196 shared anchors paired by the told-nothing search, a vocabulary of 266 concepts, 32
cross-family rows.

| words in the message | share that come back | the whole set right |
|---|---|---|
| 1 | 0.715 | 0.715 |
| 2 | **0.471**, bar 0.5 | 0.280 |
| 4 | 0.324 | 0.036 |

17 of the 32 rows are at or over 0.5 and the lowest is 0.148; the found dictionaries are 0.730 right on
average. The reading is far above chance (0.008) and under the bar. One model on both sides reads 0.929 on
two concepts there, against 0.9998 on the fresh arrays, so on the bank the blend itself is harder to take
apart, before any crossing. This is the second study in a row in which a reading that holds on one kind of
array does not clear its bar on the other.

## 4. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_two | 0.65 | 0.75 to 0.9 | true; 0.808 |
| G_pair | 0.75 | 0.55 to 0.8 | true; 0.673 |
| G_four | 0.60 | 0.5 to 0.7 | true; 0.589 |
| G_every | 0.65 | a pair with gpt2 could fall under 0.5 | true; lowest 0.610, a pair with gpt2 |
| G_bank | 0.35 | 0.35 to 0.6 | **false**; 0.471 |
| the top row | 0.15 | | not reached |

Every reading landed inside the range the author wrote down.

## between the seal and the run

Nothing that touches the arrays. The plan, runner and tests were committed (`c8a48f4c`), the seal line and
the ledger added (`bb04e61d`, `c1b684bf`), the branch pushed, and the run started three seconds after the
push. Before the seal the runner had been run on made-up data, and its pair function on seven pairs of the
nine practice models, as the plan lists. `checks_after_blend.py` was written and run after the receipt
existed; it is the first code, apart from the sealed run, to read a blended message on the set-aside
models.

## what this shows

- The channel between two models carries a point that is not any word. On models the decoder was not
  built on, the mean of two word states arrives well enough that 0.81 of its parts are named among 288
  words, and the whole pair two times in three.
- It degrades smoothly: most of a message comes back up to four words.
- The match between two models' spaces is close enough to linear that a mix made on one side can be
  unmixed on the other. A word-by-word lookup would not do this, and June's decoder, which reads a message
  as one word, gets 0.34.
- A missed part is usually replaced by a word of its kind.

## what this does not show

- **That a model's own state for two words together is their mean.** The blend was made by arithmetic on
  stored one-word states. No model was run. Whether the state a model forms for a phrase or a sentence can
  be taken apart this way is the question that matters next, and it needs the models and a GPU.
- **A receiver that is not told how many words to expect.** It is told k.
- **The same on the August bank.** Section 3: 0.471, a miss.
- **An open vocabulary.** 288 lab-chosen words, the same set the sender draws from, with a third of them
  (the drawn words) doing better than the rest.
- **Independence from everything earlier.** The set-aside models are new to this decoder only. Their
  one-word arrays, the shared anchors and the dictionaries were all used by earlier studies.
- **Anything about large models or another lab's arrays.** Fifteen and five small models, one extraction
  of each array, one lab, no outside rerun.

## files

`PREREG_telepathy_v1_blend_2026_12_22.md` (sealed), `run_blend.py` (locked), `receipt_blend.json`,
`checks_after_blend.py` and `checks_after_blend.json` (after the run, not gated).
