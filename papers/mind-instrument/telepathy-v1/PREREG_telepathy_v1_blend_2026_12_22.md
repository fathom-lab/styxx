# PREREG: telepathy v1, several words in one message. The sender blends words into one point, sends that point, and the receiver takes it apart, on models the decoder was not built on

status: frozen 2026-12-22 (UTC), before any blended message was read on the six set-aside models or on the
August bank. The decoder was chosen on the other nine models; what was seen there is listed in full under
"what was seen before this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab, one machine (a cloud container: 4 CPU cores, numpy 2.5.3, no scipy, no torch). Written by an AI
agent working for the lab. Outside reruns: 0.

## why

Every message in this folder so far has been one word. A channel that carries one of 288 known points is a
lookup. This plan asks whether the channel carries a point that is **not any word**, precisely enough for
the receiver to take it apart.

The sender takes k words it holds, forms the mean of their states in its own space, and sends that one
point exactly as a word is sent: as its distances to the sender's anchors. The receiver is told k. It
rebuilds the point in its own space and peels it: it picks its own nearest word, fits the point as a mix of
the words picked so far, and picks again on what the fit leaves, k times.

If two models' spaces only matched word by word, a blend would come out as noise. If the match is close to
linear, the parts come back.

## how the six models were set aside

Before any blend was read on any array, five of the eleven model families of the fresh arrays were drawn
by seed: `numpy.random.default_rng(20270102).permutation` over the family names in sorted order, the first
five. That gave gemma, gpt2, pythia, smollm and tinyllama: the models **gemma-2-2b, gpt2, gpt2-large,
pythia-410m, SmolLM2-1.7B and TinyLlama-1.1B**. The runner makes the draw again and stops if it differs.
Every practice script dropped those six models' arrays when it loaded the file.

They are set aside from the building of this decoder only. Their one-word arrays were read by every
earlier study in this folder.

## what is run (`run_blend.py`, numpy only, committed arrays)

**Fresh arrays (F)**: the fifteen models of the forward test, the no-list study's world unchanged: 288
shared anchors paired by the dictionaries the forward test's sealed run found, and a vocabulary of the other
288 words. For every ordered pair of models and every k in 1, 2, 3, 4, 6, 8: 200 seeded sets of k words,
drawn from the 288 without regard to kind. Each set is one message.

**August bank (A)**: five models, the no-list study's bank world unchanged: a seeded 196 shared anchors
paired by the told-nothing search, a vocabulary of the other 266 concepts, two draws of the anchors. No
blend of any kind has been read on the bank.

Readings per pair and k: **recall**, the share of the k sent words among the k the receiver peels (chance
k in 288); **whole**, how often all k are right. Beside the peel, gating nothing: the k nearest words to
the rebuilt point with no peeling, and June's decoder's top k; for two-word messages, pairs of one kind and
other pairs apart; one model on both sides.

## the decision

The gated rows on F are the 28 ordered pairs of two different families **among the six set-aside models**.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "June's VOID-PIPELINE bar of 0.99 for one model on both sides (20 rows); and a one-word message read by this runner must give back the no-list study's committed reading for all 210 ordered pairs, to 0.0001",
                      "metric_means": "1 if every model, sending to itself, names at least 0.99 of the words one at a time, and every pair's one-word reading here equals receipt_nolist.json's name_top1_rebuild for that pair to within 0.0001; else 0"},
           "G_two": {"metric": "result.F.held_out.k2.recall", "op": ">=", "value": 0.75,
                     "power_basis": "chance is 2 in 288, 0.007; the bar asks that three of every four sent words come back from a two-word message; 28 pairs of 200 messages",
                     "metric_means": "set-aside models, fresh arrays: mean share of the two blended words that are among the two the receiver peels"},
           "G_pair": {"metric": "result.F.held_out.k2.whole", "op": ">=", "value": 0.5,
                      "power_basis": "a random pair of words is the sent pair once in 41,328; the bar asks that the whole pair is right more often than not",
                      "metric_means": "set-aside models, fresh arrays: share of two-word messages for which both peeled words are the two sent"},
           "G_four": {"metric": "result.F.held_out.k4.recall", "op": ">=", "value": 0.5,
                      "power_basis": "chance is 4 in 288, 0.014; the bar asks that most of four blended words come back",
                      "metric_means": "set-aside models, fresh arrays: mean share of four blended words that are among the four the receiver peels"},
           "G_every": {"metric": "result.F.held_out.k2.recall_min", "op": ">=", "value": 0.5,
                       "power_basis": "the lowest of the 28 set-aside pairs; a pair under 0.5 loses more of a two-word message than it keeps",
                       "metric_means": "set-aside models, fresh arrays: the lowest pair's two-word recall"},
           "G_bank": {"metric": "result.A.all_cross_family.k2.recall", "op": ">=", "value": 0.5,
                      "power_basis": "a second kind of array (sentence-final states of concepts, five models), chance 2 in 266; 32 cross-family rows of 200 messages; the bank's one-word reading by the same decoder was 0.717 in the no-list study",
                      "metric_means": "August bank: mean share of the two blended concepts that are among the two the receiver peels, through dictionaries found over 196 shared anchors"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_two": true, "G_pair": true, "G_four": true, "G_every": true, "G_bank": true},
               "verdict": "BLEND__several_words_cross_in_one_message_and_are_taken_apart__on_models_set_aside__every_pair__bank_too"},
              {"when": {"G_two": true, "G_pair": true, "G_four": true, "G_every": true},
               "verdict": "BLEND__several_words_cross_in_one_message_and_are_taken_apart__on_models_set_aside__every_pair__fresh_arrays_only"},
              {"when": {"G_two": true, "G_pair": true, "G_four": true},
               "verdict": "BLEND__several_words_cross_in_one_message__on_models_set_aside__not_for_every_pair"},
              {"when": {"G_two": true, "G_pair": true},
               "verdict": "BLEND__two_words_cross_in_one_message__four_do_not"},
              {"when": {"G_pair": true},
               "verdict": "BLEND__a_two_word_message_is_usually_whole__under_the_recall_bar"},
              {"when": {}, "verdict": "BLEND__a_blend_is_not_taken_apart_on_models_set_aside"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every
gate, whichever row is reached.

## what each row would and would not license

- **several_words_cross_in_one_message_and_are_taken_apart**: between models the decoder was not built on,
  a point that is the mean of two or four word states arrives well enough that most of its parts are named.
  It licenses "the channel carries points between the words, not only the words". It does **not** license:
  that a model's own state for a phrase or a sentence is such a mean (the blend is made by the lab's
  arithmetic on the sender's arrays, and no model was run); a receiver that is not told k; anything beyond
  a vocabulary of 288 lab-chosen words.
- **every_pair / not_for_every_pair**: whether the lowest of the 28 set-aside pairs keeps at least half of
  a two-word message.
- **bank_too / fresh_arrays_only**: whether two blended concepts also come back on the bank's arrays.
- **two_words_cross__four_do_not**: the capacity is under four.
- **a_blend_is_not_taken_apart_on_models_set_aside**: a loss, shipped as one: what was seen on the nine
  practice models did not carry to the six.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_two | 0.65 | 0.75 to 0.9. The practice models read about 0.90, but the set-aside six hold gpt2 and pythia-410m, the weakest receivers of the no-list study |
| G_pair | 0.75 | 0.55 to 0.8 (practice about 0.80) |
| G_four | 0.60 | 0.5 to 0.7 (practice about 0.70) |
| G_every | 0.65 | the lowest practice pair seen was 0.81; a pair with gpt2 receiving could fall under 0.5 |
| G_bank | 0.35 | 0.35 to 0.6. The bank's one-word reading is 0.717 and its found dictionaries are 0.73 right |
| the top row | 0.15 | |

## what was seen before this seal

- **Practice, nine models only** (Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen2.5-3B, Llama-3.2-1B, Llama-3.2-3B,
  Phi-3.5-mini, OLMo-2-1B, granite-3.1-2b, mamba-790m), fresh arrays, a practice seed (990002), scratch
  scripts that are not committed. Twelve cross-family pairs, 100 messages per k, three decoders:

  | k | June's top k | k nearest to the rebuilt point | peel | whole set right (peel) |
  |---|---|---|---|---|
  | 1 | 0.943 | 0.979 | 0.979 | 0.979 |
  | 2 | 0.403 | 0.765 | 0.917 | 0.848 |
  | 3 | 0.298 | 0.581 | 0.822 | 0.593 |
  | 4 | 0.239 | 0.483 | 0.730 | 0.326 |
  | 6 | 0.187 | 0.372 | 0.579 | 0.055 |
  | 8 | 0.177 | 0.332 | 0.509 | 0.008 |

  The lowest pair's two-word recall by peel was 0.810. One model on both sides: peel 0.994 or more at
  every k. **The peel was chosen as the gated decoder on these rows.** Then this runner's own pair function
  on six practice pairs and one same-model pair, 200 messages per k: 0.897 at k = 2, 0.686 at k = 4, and
  its one-word reading equal to the no-list receipt's for each pair.
- Also on the nine practice models, on the way here: with no anchor word in common (the cloud-fit study's
  setting), a pairing or rotation chosen with sight of both vocabularies carried 0.41 to 0.45 across
  families at 144 anchors a side, 0.25 to 0.30 at 96 and about 0.10 at 48, and 0.61 to 0.73 for one model
  on both sides at 144. That is not part of this plan; it is listed because it was seen.
- Everything on main in this folder, including the no-list receipt (one-word readings for every pair of
  all fifteen models, the set-aside six included) and the cloud-fit receipt.
- Not seen: a blended message of any kind on any of the six set-aside models; a blended message of any
  kind on the bank.

## known limits, written before the run

- **The blend is the lab's arithmetic.** It is the mean of the sender's stored word states. No model was
  run, and nothing here shows that a model's own state for two words together is that mean.
- The receiver is told how many words the message holds.
- The vocabulary is 288 (or 266) lab-chosen words, the same set the sender draws from, and the anchors are
  shared, with dictionaries found by earlier runs on the same arrays.
- The peel was picked among three decoders on the practice models. The set-aside models are new to it, the
  words are not.
- Fifteen and five small models, one extraction of each array, one lab.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_blend.py`, unmodified, writes
  `receipt_blend.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed
  whatever it says.
- Any change to a locked file, a bar, a seed or the set-aside models is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.
- Anything done between this seal and the run that touches these arrays is written into the RESULT.

## locked files (sha256)

- `run_blend.py` `818cd7422523a736c0626dc84f11587fa5e7ad5ce003a779bafe370019563db9`
- `run_nolist.py` `80163c0700ef3c4388a7e66aab93aed90ed634f50e1e13cf277ce56b18a0a150`
- `run_interpreter.py` `402a8317c6867fe6be5ed5d83bb41e89807f34ef4340766ff943289da995b829`
- `run_forward.py` `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The arrays: `reps_fresh.npz` `ac4f2ac897cdf78d0478539db3f0d97496196c28c12814ce06d6671db286b27e`, `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91`, `dictionaries_forward.npz`, the five August files `run_landmarks.A_FILES` names, and `receipt_nolist.json`, which the control reads (the receipt records each sha256).

The smoke check behind this seal (`run_blend.py --smoke`: made-up "models" on two made-up word sets, code
check only) wrote verdict `INVALID__smoke`. On the made-up fifteen-model world, with dictionaries that have 8
of every 96 anchors wrong by construction, over the 28 pairs among its set-aside names: two-word recall
0.912 (whole pair 0.843), four-word recall 0.672, eight-word recall 0.350. On the made-up five-model
bank: two-word recall 0.763, four-word 0.491. One model on both sides named every word one at a time in
all 20 rows. Those numbers test the code paths and say nothing about any real model.
