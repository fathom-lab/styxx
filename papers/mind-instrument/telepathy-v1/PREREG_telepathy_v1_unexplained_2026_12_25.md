# PREREG: telepathy v1, nothing explained. Two models have read sentences and swapped their words. Nobody tells either what any of the other's sentences say, or which ones they have in common. Does one still read the other's new sentences?

status: frozen 2026-12-25 (UTC), before the method was run on any pair of the six test models. The messages and the test
models' states are not new: see "what was seen before this seal". Every file the study runs is listed under "locked files"
with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container, numpy only. Nothing is read anew and nothing is
downloaded: every array was committed for an earlier study. Outside reruns: 0.

## why

In every sentence study here so far the receiver was given a key: 1,536 shared sentences, and for each of the sender's which
two nouns, which verb and which voice it has. **That key is what is taken away here.** What is left is what two readers of
the same language could have without ever being introduced: each has read sentences and knows what its own say, the two
lists may overlap, and nobody points at the overlap.

## what the receiver gets

- As before: distances among the sender's 288 anchor words in a hidden order, and the sender's distances from 5,175
  unlabelled words to them.
- The distances among the sentences on the sender's list, in an order that says nothing, and from each of them to the
  sender's anchors. **No label for any, and no word on which of them the receiver has read too.**
- For a message, one state's distances to the sentences on that list.

What it has of its own: its states for its own words and for its own list of sentences, and what the sentences on its own
list say. It also knows the form they all have (two nouns, one of 16 verbs, one of two voices).

## the lists, cut from the sentence study's 1,536 shared sentences

| name | the sender has read | the receiver has read | in common |
|---|---|---|---|
| `same` | 1,536 | the same 1,536, in another order | all, and nobody says so |
| `half` | 1,024 | 1,024 | 512 |
| `quarter` | 1,024 | 768 | 256 |
| `none` | 768 | 768 | 0 (a control) |

The receiver is never told which of the four it is in.

## the method (`telepathy_unexplained.py`, locked)

1. **Mend the dictionary.** The search finds which anchor is which as before. The 5,175 words are named with it, and the
   named words then say how far every anchor is from thousands of words in both models, which settles the anchors again.
2. **Match.** Each of the sender's sentences is taken for the one of the receiver's own that lies most alike among the
   anchors. From the surest guesses come a turn between the two models and a reading of the sender's sentences in the
   sender's own words, each judged on sentences it was not fitted on; the next guess has to please both. 14 steps.
3. **Teach.** From the guesses it trusts the receiver learns to read the sender. It reads every sentence on the sender's list
   with a reader that has not used it, keeps the guess where the sentence bears it out, and takes its own reading elsewhere.
   7 rounds. So it also labels sentences it has never read.

`telepathy_swap.py`, unchanged, then learns from those labels and reads the messages. One method and one setting for all
lists. `told` is the same reading from the same list with the true labels, and the same names.

## the test

**gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b**, 30 ordered pairs of two families; at least
5 must be there. The messages are the scenes study's 384 new events of 96 nouns that are in no shared sentence, "the painter
pushed the bottle today", each noun out of 5,175 words.

`whole` is the share of messages with both nouns in their roles, the verb and the voice right.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1, "power_basis": "with the anchors dealt at random, or two lists with nothing in common, nothing may be read", "metric_means": "1 if words and sentences are the plans', at least 5 fresh models are present, and neither control gives more than 0.02 whole for any of the six senders; else 0"},
           "G_same": {"metric": "result.same.read.whole", "op": ">=", "value": 0.35, "power_basis": "30 ordered pairs of 384 messages each", "metric_means": "both have read the same 1,536 sentences in hidden orders and nothing is said about any: mean share of messages with both nouns, their roles, the verb and the voice right, each noun out of 5,175 words"},
           "G_short": {"metric": "result.same.short_of_told", "op": "<=", "value": 0.1, "power_basis": "the same messages, pairs, lists and names, with the true labels in place of the receiver's own", "metric_means": "same list: mean share wholly right for a receiver that is told what every sentence says, minus the same share for one that is told nothing"},
           "G_every": {"metric": "result.same.found_min", "op": ">=", "value": 0.5, "power_basis": "30 ordered pairs of 1,536 sentences each", "metric_means": "same list: the lowest pair's share of the sender's sentences that are taken for the right one of the receiver's"},
           "G_half": {"metric": "result.half.read.whole", "op": ">=", "value": 0.2, "power_basis": "30 ordered pairs of 384 messages each", "metric_means": "1,024 sentences each, 512 in common, and nobody says so: mean share of messages wholly right"},
           "G_unread": {"metric": "result.half.never_read_right", "op": ">=", "value": 0.4, "power_basis": "30 ordered pairs of 512 sentences each", "metric_means": "half in common: of the sender's sentences the receiver has never read, the mean share it labels wholly right, both nouns out of 192, the verb and the voice"},
           "G_chorus": {"metric": "result.half.chorus.whole", "op": ">=", "value": 0.6, "power_basis": "6 receivers of 384 messages, each hearing the other fresh models", "metric_means": "half in common: receivers hearing the other fresh models, five when all are present, nothing explained by any: mean share wholly right"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__inputs_or_controls"},
              {"when": {"G_same": true, "G_short": true, "G_every": true, "G_half": true, "G_unread": true, "G_chorus": true}, "verdict": "UNEXPLAINED__no_sentence_explained__with_half_in_common"},
              {"when": {"G_same": true, "G_short": true, "G_half": true}, "verdict": "UNEXPLAINED__no_sentence_explained__with_half_in_common__in_part"},
              {"when": {"G_same": true}, "verdict": "UNEXPLAINED__no_sentence_explained__needs_the_same_list"},
              {"when": {}, "verdict": "UNEXPLAINED__needs_to_be_told"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

The lowest pair of every reading; the quarter list; how many of the common sentences are found; how right the labels are; the
dictionary before and after mending; five senders on each list.

## what each row would and would not license

- **no_sentence_explained**: a model reads who did what to whom from another model's state when no sentence was ever explained
  to it, given that both have read the same sentences in any order. It does **not** license two models with nothing in
  common: that is the control, and it is expected to read nothing. The 288 anchor words are still the same words on both
  sides, though nobody says which is which, and all sentences have one form that the receiver knows.
- **with_half_in_common**: the same when half of what each has read is unknown to the other and nobody says which half; and the
  receiver labels most of the other half too. **in_part**: the first three hold and one of the finer ones does not.
- **needs_the_same_list**: only the first holds.
- **needs_to_be_told**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_same | 0.85 | 0.4 to 0.5 |
| G_short | 0.85 | 0.02 to 0.08 |
| G_every | 0.75 | one pair out of thirty may lock on to the wrong thing |
| G_half | 0.75 | 0.2 to 0.4 |
| G_unread | 0.75 | 0.4 to 0.75 |
| G_chorus | 0.80 | 0.6 to 0.85 |
| the top row | 0.55 | |

These six models' dictionaries come out of the search worse than the older six's (0.87 against 0.92 right in the words-first
study).

## what was seen before this seal

- **The messages and the test pairs have been scored before**, with the key: 0.479 whole from one sender, 0.866 from five
  (`receipt_scenes.json`). So `told` is roughly known, and the bars for `same` and `half` are set below it. What has not been
  looked at on any test pair is everything this study adds: the mended dictionary, the match, and the labels it gives.
- The method was built on nine practice models (`sentence_shared.npz`, never the test's six) and its last rule, how a guess is
  kept or dropped, was chosen on four pairs of the older six. A first version failed on one pair of seven of the older six,
  and evening out the anchors fixed it.
- The rehearsal on all 28 pairs of the older six, with these files but for three later changes named below
  (`practice_unexplained.json`):

| list | nothing explained, whole | told, whole | common sentences found | never read, labelled right | five senders, nothing explained |
|---|---|---|---|---|---|
| `same` | 0.531 (lowest pair 0.393) | 0.556 | 0.968 (lowest 0.906) | none | 0.878 |
| `half` | 0.381 (lowest pair 0.193) | 0.449 | 0.940 (lowest 0.732) | 0.734 | 0.792 |
| `quarter` | 0.172 (lowest pair 0.000) | 0.431 | 0.805 (lowest 0.090) | 0.356 | 0.410 |

  The dictionary of anchors went from 0.906 right to 0.991. Both controls read 0.000. With `quarter` five pairs read nothing at all, so it
  gates nothing. After that run three things were changed that touch no number: a guard for models with few directions, and
  the runner now also stores the labels and the readings. Four rows run again with the locked files came out the same to the
  last digit.

- Tried and dropped: two lists with nothing in common read nothing in every version tried; a tenth in common read 0.002.

## known limits, written before the run

- One form of sentence, 16 verbs that both sides know, common English nouns, small open models.
- The lists are cut from one list of 1,536 in which every noun appears in 16 sentences, so the parts not in common still use
  the same 192 nouns. Two models that had read different texts would not be so lucky.
- That two models have read the same sentences is an assumption about them, met here because the lab had them read it.
- What crosses is a table of distances, not something a model says, and the second model names the event and does not act on it.
- There is a wrong answer that is nearly as good as the right one: every sentence taken for its twin in the other voice, "the
  bottle was pushed by the painter" for "the painter pushed the bottle". On made-up models that weigh both nouns alike the
  method falls for it. On the older six it never did. A pair that does will read near zero, and G_every is there to show it.
- One lab, one laptop's extraction.

## rules for the run

One run of `python papers/mind-instrument/telepathy-v1/run_unexplained.py`, unmodified, after this plan's seal is pushed,
writes `receipt_unexplained.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever
it says. Any change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a
`seen` level.

## locked files (sha256)

- `run_unexplained.py` `2e3df1dd8499fbc4a791f3b88a8354e210d3394194e27b9c1e719a6064bf1977`
- `telepathy_unexplained.py` `8f2eb38f715bbafd3491b63052494f8445ed9cd2aff11d1582b756cb06f404c4`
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
