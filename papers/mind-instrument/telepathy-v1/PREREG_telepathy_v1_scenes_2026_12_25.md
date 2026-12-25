# PREREG: telepathy v1, new sentences and scenes. Two models that have swapped their words unlabelled: does one still say who did what to whom when nobody here has read the sentences before, and can it say a whole scene of three nouns?

status: frozen 2026-12-25 (UTC), before any model was read on any sentence of this plan. No array it scores exists yet.
What was seen is listed under "what was seen before this seal". Every file the study runs is listed under "locked files"
with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container with no torch, no transformers and no access to
the model hub. The extraction has to run on the machine that holds the models; the scoring is numpy only and runs
anywhere. Outside reruns: 0.

## why

The words-first study read whole sentences 0.507 of the time from one model and 0.904 from five, each noun out of 5,175
words. But its messages had been read once before by a receiver that missed, and the new receiver was written knowing
that. **Only sentences nobody has read can settle it.** That is the first half here: the same receiver, unchanged, on 192
new events of 96 nouns that are in no sentence any study here has used.

The second half goes further: "the painter pushed the bottle near the temple today". Three nouns and a verb, one state.

## the sentences

`scene_set.py` (locked). The 96 nouns were picked by hand by the author from the 4,791 words of the vocabulary study's
list that are in none of the lab's hand-written sets: words that name one person, animal, thing or place. Nothing was
looked at but the list. Some are near each other in meaning (`writer`, `author`, `poet`).

- **new events**: 192, each in both voices, four openings, the frame, verbs and closing word of the sentence study. The
  shared tellings are the sentence study's 1,536, already stored.
- **scenes**: 3,072 shared scenes of the 192 anchor nouns, each read once with one of four openings; 192 test scenes of
  the 96 new nouns, each read with all four. Active voice only. Every noun stands equally often in every slot, so "the
  temple pushed the poet near the duck" is as likely as anything: sense cannot help.

## the models

**The test: gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b**, 30 ordered pairs of two
families. They have been read and scored on other sentences. **The older six** are read too and gate nothing. Nothing is
downloaded. At least 5 of the first six must be there, or the run is `INVALID`; none is substituted.

## what crosses, and the receiver

As in `PREREG_telepathy_v1_swap_2026_12_25.md`: distances only. The table of the 288 anchors in hidden order; the swap of
5,175 unlabelled words; the distances among the shared sentences, with which anchors, verb and voice (or opening) each
has; and for a message one state's distances to the shared sentences. **The test's 96 nouns cross in the swap, unlabelled
among the 5,175, and are in no shared sentence.**

Two nouns are read by `telepathy_swap.py`, byte for byte the receiver of that study. Three nouns by
`telepathy_scene.py`: the same with a third slot, the same ridge, floor and folds. No setting is chosen from any scene.

## the decision

`whole` is the share of messages with every noun in its place and the verb right (and the voice, for events). For a scene
a guess is right one time in 2.2 trillion.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "with the shared sentences' nouns dealt to the wrong sentences, or the dictionary of anchors shuffled, nothing may be read",
                      "metric_means": "1 if words and sentences are the plans', the stored shared tellings read again match at a cosine of at least 0.999 in every model, at least 5 fresh models are present, and neither a shuffled dictionary nor shuffled sentences give more than 0.01 whole on the fresh pairs; else 0"},
           "G_new": {"metric": "result.new.fresh.whole", "op": ">=", "value": 0.4,
                     "power_basis": "30 ordered pairs of 384 messages each",
                     "metric_means": "new events, fresh models, two different families: mean share of messages with both nouns, their roles, the verb and the voice right, each noun out of 5,175 words"},
           "G_new_swap": {"metric": "result.new.above_no_swap", "op": ">=", "value": 0.2,
                          "power_basis": "the same messages, pairs, dictionaries and list, with the receiver's own words in place of the sender's",
                          "metric_means": "new events, fresh models: mean share wholly right, minus the same share for a receiver that was sent no words first"},
           "G_new_chorus": {"metric": "result.new.chorus.fresh.whole", "op": ">=", "value": 0.75,
                            "power_basis": "6 receivers of 384 messages, each hearing the other fresh models",
                            "metric_means": "new events: fresh receivers hearing the other fresh models, five when all are present: mean share wholly right"},
           "G_scene": {"metric": "result.scenes.fresh.whole", "op": ">=", "value": 0.15,
                       "power_basis": "30 ordered pairs of 192 scenes each",
                       "metric_means": "scenes, fresh models, two different families: mean share of messages with all three nouns in their places and the verb right, each noun out of 5,175 words"},
           "G_scene_spell": {"metric": "result.scenes.above_spelling", "op": ">=", "value": 0.1,
                             "power_basis": "the same scenes and pairs, with the names from a receiver that knows only how its words are spelled and is given the true dictionary",
                             "metric_means": "scenes, fresh models: mean share wholly right, minus the same share when the names come from spelling alone"},
           "G_scene_chorus": {"metric": "result.scenes.chorus.fresh.whole", "op": ">=", "value": 0.5,
                              "power_basis": "6 receivers of 192 scenes, each hearing the other fresh models",
                              "metric_means": "scenes: fresh receivers hearing the other fresh models, five when all are present: mean share wholly right"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__extraction_or_inputs"},
              {"when": {"G_new": true, "G_new_swap": true, "G_new_chorus": true, "G_scene": true, "G_scene_spell": true, "G_scene_chorus": true},
               "verdict": "SCENES__new_sentences_cross__and_whole_scenes_of_three_nouns"},
              {"when": {"G_new": true, "G_new_swap": true, "G_scene_chorus": true},
               "verdict": "SCENES__new_sentences_cross__scenes_only_from_a_chorus"},
              {"when": {"G_new": true, "G_new_swap": true},
               "verdict": "SCENES__new_sentences_cross__scenes_do_not"},
              {"when": {"G_new_chorus": true},
               "verdict": "SCENES__new_sentences_need_a_chorus"},
              {"when": {}, "verdict": "SCENES__new_sentences_do_not_cross__the_second_look_was_flattered"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

The lowest pair of each half; each noun's place by itself; two or more nouns of three; one pass over one wording; the
sender reading itself; the readings without the swap and from spelling; the older six.

## what each row would and would not license

- **new_sentences_cross**: what the words-first study read holds on sentences nobody had read. It does **not** license
  sentences in general (one frame, 16 known verbs), a noun that was never swapped, or that the receiver understands the
  event: the sentence is taken apart in the sender's own terms, and the second model brings the names.
- **whole_scenes_of_three_nouns**: one state of one model carries three nouns in their places and a verb, well enough for
  a model of another family to say all four. At the bar that is about one scene in seven, and the write-up says so.
- **scenes_only_from_a_chorus**: several models that read the same scene are needed.
- **scenes_do_not**: a loss for the second half, shipped as one.
- **need_a_chorus**, **the_second_look_was_flattered**: the words-first study's reading from one sender does not hold up on
  new sentences, and its write-up gets that added at the top.
- **INVALID**: no other number is read.

## the author's prior, written before the extraction

| gate | chance it holds | what the author expects |
|---|---|---|
| G_new | 0.80 | 0.4 to 0.6 |
| G_new_swap | 0.90 | 0.25 to 0.45 |
| G_new_chorus | 0.90 | 0.8 to 0.95 |
| G_scene | 0.55 | 0.05 to 0.35 |
| G_scene_spell | 0.60 | spelling gives under 0.02 |
| G_scene_chorus | 0.60 | 0.3 to 0.8 |
| the top row | 0.45 | |

## what was seen before this seal

- Everything the sentence, vocabulary and words-first studies report, on these twelve models. The bars for the new events
  are the words-first study's, with the first one lowered from 0.5 to 0.4 because that reading was 0.507.
- How well each model's distances name the words of the vocabulary list, the 96 nouns among them, as a whole. The
  rehearsal below shows that the older six name nearly all of these 96 rightly; for the test's six that was not looked at.
- **Not seen: any state of any model for any sentence here.** No model has been read on a sentence with three nouns for this
  work, so the bars for scenes are guesses.

## known limits, written before the run

- One frame for each half, one closing word, sixteen verbs that both sides are told.
- The nouns are the author's pick from a list, common English words.
- The same six models as before. What is new is the sentences.
- Not every ordered three of the 5,175 words is compared: the reader takes the nearest words a slot and then lets each slot
  choose again among all of them. On a made-up list of 30 words it found the best three in 20 of 20 tries.
- All of it is read on one laptop by one lab.

## rules for the run

On the laptop, from the repository root, at this plan's commit, with LF line ends (`git -c core.autocrlf=false`), nothing
upgraded and nothing downloaded:

1. `python papers/mind-instrument/telepathy-v1/extract_scenes.py --check`
2. `python papers/mind-instrument/telepathy-v1/extract_scenes.py --out DIR`, with DIR outside the checkout. The same
   command goes on where it stopped and tries again whatever failed.
3. `DIR/scene_shared.npz`, `DIR/scene_test.npz` and `DIR/extract_scenes_meta.json` are committed into this folder as
   written, whatever they hold. **No value in them is looked at and nothing is scored on the laptop.** The commit message
   lists everything done there between the seal and the run.

Then, anywhere: one run of `python papers/mind-instrument/telepathy-v1/run_scenes.py`, unmodified, writes
`receipt_scenes.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it says.

Any change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a
`seen` level.

## locked files (sha256)

- `run_scenes.py` `cb8268681e1d64252ccd548c14086216654dd57a4da068da74ce2a4a33db4956`
- `telepathy_scene.py` `69290898036d7ea55738328d20bcb6d5074770c4094169f96c8b3d698c4cb930`
- `scene_set.py` `67829f72c23d60909fd4387d3e8be38eaf17f69737367f6e4bdc439915027509`
- `extract_scenes.py` `9bf7b358f79e440ce331abfa346f032bde78ceb77bca2694f3533e0ad06781aa`
- `run_swap.py` `c679ed1b69a5964d08936aeab98f235b96cdeddb42eb629095b5c4bcb645aa51`
- `telepathy_swap.py` `0a6237d1b947fca0dfdf4f09facc2b580ec5a1893b37e9375ff993cc9092e923`
- `run_vocab.py` `3ff4508c124a69fd1242a519abd3e0c1126db1e8514ebab62a54b39ded7422e2`
- `telepathy_vocab.py` `9022ef730e44b38fd851dea6165a4f850111d6b12ba69405b9b7137cb94752da`
- `vocab_set.py` `637b2c2d21ff71caefc5162429b0c2ebf7087074c9c5cc139020d0a391103f3b`
- `extract_vocab.py` `f8b88eb6f76ca48f40c4d5db2b5dc1ffe045e6edea501627a354f75246b230c4`
- `telepathy_phrase.py` `4e6ed89016db68286fdf2e03e1d6fc4a169eddfaa8597fd2031c6fa85a1bda30`
- `run_sentence.py` `a4b6c62b28aefe1484cd9c98cc7573b48395466dd957292acb9d078eaa9e3e2e`
- `telepathy_sentence.py` `15e46b34eba40d455184837ea483cc587419d14c59356f68c0c82497656b4ff0`
- `sentence_set.py` `c2855215d81d93ca0b3e4ce7d33ee0668a01b973886a33c60d7d91879dbb2c7c`
- `extract_sentences.py` `fe80c0b6d613a7fc22bcf551e939fb294cf3285912dd44695e32369f95da35b9`
- `extract_pairs_own.py` `9e3ad6474d3b25254aaa842249790d849197e3928ba35fcd00c39ef8e666a000`
- `extract_reps_clean.py` `fd52834589d69975022cbb1d285acbb51e23313d39189c4d2dfed526bac44800`
- `own_pairs.py` `0e6eadb503b3690f33c92018c3e6eac6ba3ea8b2b733d017d59e6274f721f484`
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

## the checks behind this seal

`run_scenes.py --smoke` (the older six models' real words, and made-up sentences that are a private linear mix of their
nouns; code check only) wrote verdict `INVALID__smoke`. New events read whole 0.987, scenes 0.980, from five senders 0.998 and
0.998; shuffled sentences and dictionaries 0.000. Those numbers test the code and say nothing about a real sentence.
