# PREREG: telepathy v1, the tuned receiver. It measures its own crossing error in the handshake, works out by itself how many words a message holds, and can listen to several senders at once

status: frozen 2026-12-23 (UTC; the evening of the 22nd where the lab is), before the tuned receiver was run
on any of the six set-aside models or on the August bank. What was seen is listed under "what was seen before
this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container with 4 CPU cores, numpy only. **No
model is run**: the messages are the lab's arithmetic on stored word states, as in the several-words study.
Outside reruns: 0.

## why

The several-words study (`RESULT_telepathy_v1_blend_2026_12_22.md`) sent the mean of k word states as one
message. On six set-aside models 0.808 of the words came back at two words and 0.589 at four, and on the
August bank it missed its bar (0.471 against 0.5). The receiver was told how many words to look for.

Two questions follow. Was the loss in the channel, or in how the receiver listened? And can the receiver do
without being told the count?

## what is new: the receiver only

Senders, messages, dictionaries, anchors, vocabularies and set-aside models are the several-words study's,
unchanged. The receiver (`telepathy_tuned.py`, locked) uses only what a handshake leaves it: the sender's
anchor table, the found dictionary and its own states.

1. **The same lens on both sides.** A rebuilt point is blurred: it holds what a mix of anchors can say. The
   receiver passes its own words through the same blur, from its own anchor table, and compares like with like.
2. **Its own error, measured.** Each anchor is left out once and rebuilt from the sender's row for it, and
   once from the receiver's own row. The differences are samples of the crossing's error. Directions with a
   large error are weighed down.
3. **The message's form.** An equal mix is scored as an equal mix, and the greedy set is improved by
   exchanging one word at a time.
4. **A count rule from practice.** The receiver makes 120 practice messages of 1 to 6 words from anchor rows,
   rebuilt without themselves and weighed with errors measured on the other half of the anchors, and picks
   the one number that says when another word stops paying.

Fixed for every pair: ridge 0.3, error floor 1.0, at most 8 words when not told. Nothing is tuned per pair
from a test word, and no label is used.

**chorus.** Several senders of different families, none of the receiver's own, send the same words, each in
its own terms. The receiver adds the points it hears, and its own words as heard through each.

## the arrays

- **F, fresh arrays**: fifteen models, 288 shared anchors, a vocabulary of the 288 other words, 225 ordered
  pairs. Gated on the 28 ordered cross-family pairs among the six models the several-words study set aside
  (gemma-2-2b, gpt2, gpt2-large, pythia-410m, SmolLM2-1.7B, TinyLlama-1.1B).
- **A, the August bank**: five models, two draws of 196 shared anchors, 266 other concepts, 32 cross-family
  rows, through dictionaries the told-nothing search finds in this run (0.730 right on average last time).
- **chorus**: each of the six set-aside models listens to one set-aside model of each other family (four
  senders), gated. Each of the fifteen listens to one model of every other family, reported.

100 seeded messages for each row and length, new draws. On the same messages the earlier receiver is read
beside the tuned one.

## the decision

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "the world is the several-words study's only if the earlier receiver, run here, gives back that study's one-word reading for every row (275 rows, largest difference at most 1e-4); and one model on both sides has to be read nearly whole",
                      "metric_means": "1 if the earlier receiver's one-word reading equals receipt_blend.json's for every row and four words sent by a model to itself come back at 0.95 or more for every fresh-array model; else 0"},
           "G_told": {"metric": "result.F.held_out.k4.recall", "op": ">=", "value": 0.75,
                      "power_basis": "the earlier receiver gave 0.589 on these pairs; 0.75 is the bar two words had to clear there, now asked of four; chance 4 in 288, 0.014; 28 pairs of 100 messages",
                      "metric_means": "set-aside models, told that there are four words: mean share of the four sent words that are among the four named"},
           "G_count": {"metric": "result.F.held_out.untold.count_right", "op": ">=", "value": 0.7,
                       "power_basis": "lengths 1, 2, 3 and 4 in equal parts; always giving one length scores 0.25; 28 pairs of 400 messages",
                       "metric_means": "set-aside models, not told: share of messages of 1 to 4 words whose number of words the receiver gets exactly right"},
           "G_whole": {"metric": "result.F.held_out.untold.untold_whole", "op": ">=", "value": 0.6,
                       "power_basis": "every word right, no word missing and none added, with nothing told; the earlier receiver, told the count, had 0.916, 0.673, 0.361 and 0.169 at these four lengths, 0.530 on average",
                       "metric_means": "set-aside models, not told: share of messages of 1 to 4 words named exactly, count and words"},
           "G_bank": {"metric": "result.A.all_cross_family.k2.recall", "op": ">=", "value": 0.5,
                      "power_basis": "the bar the several-words study missed on these arrays (0.471), asked again of a receiver that was never tried on them; chance 2 in 266; 32 rows of 100 messages",
                      "metric_means": "August bank, told that there are two concepts: mean share of the two that are among the two named"},
           "G_chorus": {"metric": "result.chorus.held_out.k6.recall", "op": ">=", "value": 0.75,
                        "power_basis": "six words in one message, where the earlier receiver gave 0.473 from one sender; 6 receivers of 100 messages, four senders each; chance 6 in 288",
                        "metric_means": "set-aside receivers hearing four set-aside senders of other families, told that there are six words: mean share of the six that are among the six named"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_told": true, "G_count": true, "G_whole": true, "G_bank": true, "G_chorus": true},
               "verdict": "TUNED__four_words_cross__the_receiver_counts_them_itself__a_chorus_carries_six__bank_too"},
              {"when": {"G_told": true, "G_count": true, "G_whole": true, "G_chorus": true},
               "verdict": "TUNED__four_words_cross__the_receiver_counts_them_itself__a_chorus_carries_six__fresh_arrays_only"},
              {"when": {"G_told": true, "G_count": true, "G_whole": true},
               "verdict": "TUNED__four_words_cross__the_receiver_counts_them_itself__a_chorus_falls_short"},
              {"when": {"G_told": true},
               "verdict": "TUNED__four_words_cross_when_told_the_count__not_when_untold"},
              {"when": {"G_count": true, "G_whole": true},
               "verdict": "TUNED__short_messages_are_read_untold__four_words_under_the_bar"},
              {"when": {}, "verdict": "TUNED__what_was_seen_on_practice_models_does_not_carry"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every
gate, whichever row is reached.

## what each row would and would not license

- **four_words_cross / counts_them_itself**: most of what the several-words study lost between models was
  lost in the listening. A receiver that learns its own error from the handshake reads four words from one
  message, and up to four without being told how many. It does **not** license: that any model forms such a
  mix by itself (that is the two-word study's question, sealed and not run); an open vocabulary; messages
  longer than were read; large models.
- **a_chorus_carries_six / falls_short**: whether several models saying the same thing get more across than
  one. It is addition of what independent senders get right, not agreement between them.
- **bank_too / fresh_arrays_only**: whether the receiver also helps on arrays it was never tried on.
- **when_told__not_when_untold / read_untold__four_words_under**: one half of the claim and not the other.
- **does_not_carry**: a loss, shipped as one: the gains belong to the practice models.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_told | 0.75 | 0.75 to 0.88. Practice gave 0.92; the earlier receiver dropped by 0.115 from practice to set-aside models at four words, and gpt2 is among them |
| G_count | 0.75 | 0.68 to 0.85 (practice 0.90) |
| G_whole | 0.75 | 0.58 to 0.78 (practice 0.86) |
| G_bank | 0.75 | 0.48 to 0.7. The dictionaries are wrong in a quarter of places, which also spoils the measured error |
| G_chorus | 0.75 | 0.72 to 0.9 (practice 0.93 with five or six senders) |
| the top row | 0.45 | |

## what was seen before this seal

- **Practice, nine models only** (Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen2.5-3B, Llama-3.2-1B, Llama-3.2-3B,
  Phi-3.5-mini, OLMo-2-1B, granite-3.1-2b, mamba-790m), fresh arrays, practice seeds, scratch scripts that are
  not committed. In order: several senders heard by the earlier receiver (four words 0.712 from one sender,
  0.808 from five); the vocabulary passed through each of two blurs, with and without exchanges; the error
  weighing at five floors and four ridges; the count rule with errors measured on all anchors, then on the
  other half. **Every setting was chosen on these rows**, mostly on four and six words.
- Then this runner's own functions on 19 cross-family practice pairs and 9 practice choruses, 50 messages a
  length:

  | words sent | told, tuned | told, earlier receiver | whole set, told | count right, untold | chorus, told | chorus, count right |
  |---|---|---|---|---|---|---|
  | 1 | 1.000 | 0.977 | 1.000 | 0.974 | 1.000 | 0.976 |
  | 2 | 0.989 | 0.894 | 0.980 | 0.958 | 0.997 | 0.991 |
  | 3 | 0.968 | 0.799 | 0.914 | 0.915 | 0.995 | 0.982 |
  | 4 | 0.923 | 0.694 | 0.779 | 0.771 | 0.969 | 0.900 |
  | 5 | 0.864 | 0.608 | 0.588 | 0.519 | 0.959 | 0.753 |
  | 6 | 0.791 | 0.538 | 0.371 | 0.272 | 0.934 | 0.524 |
  | 8 | 0.676 | 0.468 | 0.132 | 0.024 | 0.849 | 0.162 |

  All 288 words one at a time: 0.998 named, against 0.977 by the earlier receiver.
- **Already visible: past five words the receiver undercounts.** At eight it answers about four. The count
  gates are read on one to four words for that reason, and five, six and eight are reported.
- Everything on main in this folder, the several-words receipt included: the earlier receiver's readings on
  the set-aside models and on the bank.
- Not seen: any output of the tuned receiver on a set-aside model or on the bank.

## known limits, written before the run

- **The messages are arithmetic**: the mean of stored word states, equal weights. The receiver's third part
  uses that form. A state a model forms by itself may not have it.
- **How fresh the six set-aside models are.** Not fresh in general. They were the test for the several-words
  result, so their readings with the earlier receiver, pair by pair, were known to the author when this
  receiver was built and these bars were set. What was kept from them is this receiver: no version of it was
  run on them, and every setting was chosen on the other nine. The lab chose to work on the receiver because
  of how the earlier one did, on these six among others. A test on models no part of this work has read would
  be stronger. The bank is in the same position: its miss with the earlier receiver was known.
- A chorus sends k words several times over, so it uses several times the messages. The words are chosen by
  the lab and handed to every sender; the models do not agree on them.
- The vocabulary is closed (288 or 266 lab-chosen words, the sender's own set) and the anchors are shared.
- The receiver considers at most eight words when it is not told, and its rule is learned on one to six.
- Fifteen and five small models, one extraction of each array, one lab.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_tuned.py`, unmodified, writes
  `receipt_tuned.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed
  whatever it says.
- Any change to a locked file, a bar, a seed or a setting is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.
- Anything done between this seal and the run that touches these arrays is written into the RESULT.

## locked files (sha256)

- `run_tuned.py` `81273d7d8607dd4138bb47b1acbcedc2fe8c97b2da00598a99beaeb0a5fb5794`
- `telepathy_tuned.py` `d004a1a4d78412553289156a52a9d9e3b492ee1778934605fdd3274b71da9824`
- `run_blend.py` `818cd7422523a736c0626dc84f11587fa5e7ad5ce003a779bafe370019563db9`
- `run_nolist.py` `80163c0700ef3c4388a7e66aab93aed90ed634f50e1e13cf277ce56b18a0a150`
- `run_interpreter.py` `402a8317c6867fe6be5ed5d83bb41e89807f34ef4340766ff943289da995b829`
- `run_forward.py` `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The arrays: `reps_fresh.npz`, `reps_clean.npz`, `dictionaries_forward.npz`, the five August files
`run_landmarks.A_FILES` names, and `receipt_blend.json`, which the control reads (the receipt records each
sha256).

The smoke check behind this seal (`run_tuned.py --smoke`: made-up "models", 10 messages a length, code check
only) wrote verdict `INVALID__smoke`. On its made-up set-aside models, four words told: 0.857 against 0.690 by
the earlier receiver; untold, one to four words: count right 0.956, whole 0.892; six words from a chorus of
four: 0.756. On its made-up bank, two words told: 0.944 against 0.794. Those numbers test the code paths and
say nothing about any real model. In a made-up world whose error is the same in every direction the tuned
receiver did slightly worse than the earlier one (0.719 against 0.756 at four words): it helps where the error
has a shape it can learn.
