# PREREG: telepathy v1, a model's own state for two words. Nobody averages anything: a model reads a phrase that holds two words, and the one state it formed is sent. Does the other model get both?

status: frozen 2026-12-22 (UTC), before any model was run on any phrase of this plan. No array this plan
scores exists yet. What was seen is listed under "what was seen before this seal". Every file the study runs
is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container with no torch, no transformers and
no access to the model hub. The extraction has to run on the machine that holds the fifteen models; the
scoring is numpy only and runs anywhere. Outside reruns: 0.

## why

The several-words study (`RESULT_telepathy_v1_blend_2026_12_22.md`) sent the mean of two word states and
found both words again across models: 0.808 of the words and 0.673 of the whole pairs on six set-aside
models. Its first known limit is that **the mean was the lab's arithmetic on stored states**. No model was
run, and nothing said that a model reading two words forms a state that holds both.

This plan removes the arithmetic. Each model reads phrases like "a hammer and a rose together". One state of
that one pass is sent, as a word is sent: as its distances to the sender's anchors. The receiver, who knows
only that two words are in it, takes it apart.

**The trap this plan is built around.** A state read on the second word is mostly about the second word. A
reading that finds the second word and never the first would still score 0.5 on "share of the words that come
back", and would show nothing new. So that share gates nothing here. The gates are on the FIRST word, the one
the model has already moved past, and on the whole pair. The same share, and the second word's, are reported.

## the models

The fifteen of `extract_fresh_meta.json`, at the revisions recorded there. They are on the lab's laptop from
the last extraction. **The extraction downloads nothing** (`local_files_only`).

- **Set aside, six**: gemma-2-2b, gpt2, gpt2-large, pythia-410m, SmolLM2-1.7B, TinyLlama-1.1B. The same six
  the several-words study set aside by a seeded draw of families. The gates are read on the ordered pairs of
  two different families among them (28 when all six are there), and one gate on each of them alone.
- **Practice, nine**: the rest. The runner uses them to pick the sender's reading, below.

At least 4 of the six and 7 of the nine must be present, or the run is `INVALID`. None is substituted.

## the phrases

`own_pairs.py` (locked) fixes them. The words are the 576 of the forward test: 288 anchors and 288 others.

- **Calibration, 576 pairs of anchor words.** Two seeded rings through all anchors.
- **Test, 288 pairs of the other words.** One seeded ring: every word is the first word of one pair and the
  second word of one other. No test word is in a calibration pair.
- **Seven frames**: the earlier single-word templates with a second slot ("a X and a Y", "the X and the Y",
  "I saw a X and a Y", ...), each followed by " together".

Two states are read from each pass, at the layer rule of every extraction here (0.66 of the depth), made unit
length and averaged over the seven frames, as the word states were:

- **word**: on the last token of the second word;
- **after**: on the last token of " together", which is neither word.

Averaging over frames is the only averaging, and both words are in every frame, in the same order. The two
orders of a pair are never averaged: a mean of "X and Y" and "Y and X" would bring the lab's arithmetic back.

## what the sender does before it sends

A state of a phrase is not in the place where the word states are, so the sender may first turn it into a
point of its own word space. Three readings, all from its own states of its own anchor words:

- **plain**: take away the mean of its anchor words, as for a word;
- **centre**: take away the mean of its states for the 576 anchor pairs;
- **fitted**: a ridge map from its states for the 576 anchor pairs to the means of the two words' own states.
  The strength is picked by leaving anchor words out, in eight folds of words.

Two states and three readings make a menu of six. **No person picks one.** The runner scores all six on the
ordered cross-family pairs among the practice models, keeps the one with the highest mean share of whole
pairs (the first in the menu's order if equal), and reads every gate with that one on the set-aside models.
All six are reported for every group.

`fitted` is trained to say the mean of two words. What it cannot do is put a word there that the state does
not hold: the test words are in none of its training pairs, and it is given one state and nothing else.

## what the receiver does

Exactly what it did in the several-words study: it rebuilds the point in its own space through the committed
found dictionary and peels it, told that there are two words (`run_blend.rebuilder`, `run_blend.peel`,
unchanged, locked). Its vocabulary is the 288 other words.

## compared, on the same 288 pairs, gating nothing but the ratio

- **arithmetic**: the lab's mean of the two word states, sent the same way. What the last study did.
- **second_alone**: the second word's own state, peeled into two. What a state holding only the last word
  would give: its first-word share is the honest zero.
- the same picks scored against another pair's first word: chance, measured.

## the decision

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "the phrases are only comparable with the stored word states if the same models, layers and numerics are read again: 24 stored words per model at a cosine of at least 0.999; and the decoder has to work on these very pairs when they are sent as the last study sent them",
                      "metric_means": "1 if the pair list is the plan's, every present model's 24 control words match the committed arrays at a cosine of at least 0.999, shapes are right, at least 4 set-aside and 7 practice models are present, the arithmetic mean sent by a model to itself gives at least 0.95 of whole pairs for every model, and across the set-aside models at least 0.70 of the words; else 0"},
           "G_own": {"metric": "result.same_model.first", "op": ">=", "value": 0.5,
                     "power_basis": "one model on both sides, 6 set-aside models of 288 pairs; chance 2 in 288, 0.007; the bar asks that the state holds the first word readably more often than not",
                     "metric_means": "set-aside models, each sending to itself: mean share of pairs whose first word is one of the two words peeled"},
           "G_first": {"metric": "result.held_out.first", "op": ">=", "value": 0.25,
                       "power_basis": "28 ordered pairs of 288 phrases; chance 0.007; a state that holds only the second word gives chance; 0.25 is thirty-six times that",
                       "metric_means": "set-aside models, two different families: mean share of pairs whose first word is one of the two words peeled"},
           "G_whole": {"metric": "result.held_out.whole", "op": ">=", "value": 0.25,
                       "power_basis": "a random pair of words is the sent pair once in 41,328; the arithmetic mean gave 0.673 in the last study",
                       "metric_means": "set-aside models, two different families: mean share of pairs for which both words peeled are the two in the phrase"},
           "G_half": {"metric": "result.held_out.whole_over_arithmetic", "op": ">=", "value": 0.5,
                      "power_basis": "the bar of every search gate in this folder, half of what the better-informed way delivers",
                      "metric_means": "the whole-pair share of the model's own state over the whole-pair share of the arithmetic mean on the same pairs and models"},
           "G_every": {"metric": "result.held_out.first_min", "op": ">=", "value": 0.0694,
                       "power_basis": "ten times chance (20 in 288) for the lowest of the 28 ordered pairs",
                       "metric_means": "set-aside models, two different families: the lowest ordered pair's first-word share"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__extraction_or_inputs"},
              {"when": {"G_first": true, "G_whole": true, "G_half": true, "G_every": true},
               "verdict": "OWN__a_models_own_two_word_state_crosses_and_is_taken_apart__at_least_half_as_well_as_the_arithmetic__every_pair"},
              {"when": {"G_first": true, "G_whole": true, "G_every": true},
               "verdict": "OWN__a_models_own_two_word_state_crosses_and_is_taken_apart__under_half_of_the_arithmetic__every_pair"},
              {"when": {"G_first": true, "G_whole": true},
               "verdict": "OWN__a_models_own_two_word_state_crosses_and_is_taken_apart__not_for_every_pair"},
              {"when": {"G_first": true},
               "verdict": "OWN__the_first_word_crosses__the_pair_is_rarely_whole"},
              {"when": {"G_own": true},
               "verdict": "OWN__the_state_holds_both_words_at_home__the_first_word_does_not_cross"},
              {"when": {}, "verdict": "OWN__the_first_word_is_not_read_from_the_state"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every
gate, whichever row is reached.

## what each row would and would not license

- **crosses_and_is_taken_apart**: a state a model formed by itself on reading two words was sent as one
  message, and another model named both. It licenses "one thought holding two words crosses, not made by us".
  It does **not** license: sentences or meaning beyond which two words were there; who did what to whom; that
  the state is the mean of the two words; a receiver that is not told there are two; an open vocabulary;
  large models. If the menu entry kept is a `fitted` one, the claim has to say that the sender's reading was
  trained on its own anchor pairs.
- **at_least_half / under_half / every_pair / not_for_every_pair**: how much of what the arithmetic gives the
  model's own state gives, and whether the weakest pair of models is above ten times chance.
- **the_first_word_crosses__the_pair_is_rarely_whole**: the state carries a trace of the word the model has
  passed; a message of two words is not delivered.
- **holds_both_words_at_home__does_not_cross**: the state holds the first word for the model that made it,
  and that part is lost between models. The several-words result then stays arithmetic only.
- **the_first_word_is_not_read_from_the_state**: a loss, shipped as one. Either the state at this layer holds
  little of the first word or these six readings cannot find it; the run would not say which.
- **INVALID**: no other number is read.

## the author's prior, written before the extraction

| gate | chance it holds | what the author expects |
|---|---|---|
| G_own | 0.50 | 0.3 to 0.7. Small models carry earlier nouns forward, but at two thirds of the depth the state is already turning toward the next token |
| G_first | 0.50 | 0.15 to 0.45, if `fitted` works at all |
| G_whole | 0.40 | 0.1 to 0.4 |
| G_half | 0.20 | the arithmetic reads about 0.67; half of it is 0.33 |
| G_every | 0.40 | the lowest pair will hold gpt2 |
| the top row | 0.12 | |
| any of the three "crosses and is taken apart" rows | 0.40 | |

The author expects `after/fitted` or `word/fitted` to be kept, and `plain` to find the second word and
nearly never the first. This table is scored in the RESULT.

## what was seen before this seal

- Everything on main in this folder, the several-words receipt included: the arithmetic mean of two words was
  read on all fifteen models, the set-aside six among them, on other pairs of the same 288 words.
- The phrases as text. No model has been run on them by this work.
- On seven practice models' stored word states, that storing one byte a value changes no state's direction by
  more than a cosine of 0.99995. The new states are stored that way to keep the two files near 25 MB each.
- **The two comparisons, on this plan's own 288 test pairs and the real word states**, read to see that the
  control's bars can be met. Across the 28 set-aside pairs of models: arithmetic, 0.806 of the words and 0.669
  of whole pairs (first word 0.808, second 0.805); second_alone, first word 0.002, second word 0.942. A model
  sending to itself gets every arithmetic pair whole. No phrase state went into it: there is none.
- The whole scoring on noise in the place of the phrase states, with the real word states: described at the end.
- Not seen: any state of any model on any phrase of two words.

## known limits, written before the run

- **"Set aside" is about this decision only.** The six models' word states, and their words' arithmetic
  means, were read by earlier studies, and the receiver's decoder was built on the nine practice models. What
  is new to everyone is the phrase states, of all fifteen models.
- The receiver is told that there are two words.
- The phrases are bare lists: "a X and a Y together". Nothing in them relates the words.
- A third of the test words were drawn by seed with no part-of-speech filter, so some phrases are
  ungrammatical ("a gone and a ruby together").
- mamba-790m is read one block deeper than the others, as in the earlier extraction (its hidden-state list
  has no embedding entry). It is a practice model.
- Fifteen small models, one extraction on one machine, one lab, 288 lab-chosen words, shared anchors.

## rules for the run

On the laptop, from the repository root, at this plan's commit, with LF line ends
(`git -c core.autocrlf=false`), nothing upgraded and nothing downloaded:

1. `python papers/mind-instrument/telepathy-v1/extract_pairs_own.py --check`. It opens each model, reads
   "river" and "window" (in no word set), and prints the projected time. All fifteen should open.
2. `python papers/mind-instrument/telepathy-v1/extract_pairs_own.py --out DIR`, with DIR outside the checkout.
   If it stops, the same command goes on from the last finished model. A model that failed may be tried again
   the same way; the attempts are reported. `--accept-missing` only if it cannot be made to run.
3. `DIR/pairs_own_word.npz`, `DIR/pairs_own_after.npz` and `DIR/extract_pairs_own_meta.json` are committed
   into this folder as written, whatever they hold. **No value in them is looked at and nothing is scored on
   the laptop.** The commit message lists everything done there between the seal and the run.

Then, anywhere: one run of `python papers/mind-instrument/telepathy-v1/run_own.py`, unmodified, writes
`receipt_own.json`. A run that crashes is rerun whole; nothing in it is random but the seeded lists. The
receipt is committed whatever it says.

Any change to a locked file, a bar, a seed, the menu or the set-aside models is an amendment, sealed with
`prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_own.py` `0f2fc9a9fae10ee5b9aead49fdf9892ab238407cca30a1947cd23a289f875716`
- `own_pairs.py` `0e6eadb503b3690f33c92018c3e6eac6ba3ea8b2b733d017d59e6274f721f484`
- `extract_pairs_own.py` `9e3ad6474d3b25254aaa842249790d849197e3928ba35fcd00c39ef8e666a000`
- `extract_reps_clean.py` `fd52834589d69975022cbb1d285acbb51e23313d39189c4d2dfed526bac44800`
- `fresh_words.py` `861e4b9637118936a2deb8f2fba4cabd5aa722b4c371bf0c30a530f1bcda0ca1`
- `run_blend.py` `818cd7422523a736c0626dc84f11587fa5e7ad5ce003a779bafe370019563db9`
- `run_nolist.py` `80163c0700ef3c4388a7e66aab93aed90ed634f50e1e13cf277ce56b18a0a150`
- `run_interpreter.py` `402a8317c6867fe6be5ed5d83bb41e89807f34ef4340766ff943289da995b829`
- `run_forward.py` `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The committed arrays it reads: `reps_fresh.npz`, `reps_clean.npz`, `dictionaries_forward.npz` and
`extract_fresh_meta.json`, as on main. The receipt records the sha256 of each array file and of the three new
files.

## the checks behind this seal

- **Made-up models** (`run_own.py --smoke`; verdict `INVALID__smoke`). Fifteen made-up models whose phrase
  state is a private linear mix of the two words, an offset and noise. `after/centre` was kept, with 0.686 of
  pairs whole on the made-up set-aside models against 0.858 for the arithmetic. In that made-up world the
  arithmetic control reads 0.920 for one model on both sides, under the bar of 0.95 that the real arrays meet.
- **Noise in the place of the phrase states, real word states.** Every reading of the menu gave the first word
  at 0.006 to 0.009 on the set-aside models (chance 0.007) and no whole pair, and the table read
  `OWN__the_first_word_is_not_read_from_the_state`. So nothing in the scoring makes a word that is not sent.
- **A made-up state that holds only the second word**: `centre` and `fitted` find the second word above 0.9
  and the first under 0.05 (a test in `tests/test_telepathy_v1.py`).
- **The extraction against a stand-in model**: the right tokens are read, a frame cut differently by a
  tokenizer is read in a pass of its own, a failed model stops the final files, a second start opens only what
  is missing, and a wrong layer or word states that are not the stored ones are caught. Its `open_model`, the
  one part that touches torch, has not been run by its author.

These numbers test the code and say nothing about any real model.
