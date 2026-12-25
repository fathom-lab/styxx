# PREREG: telepathy v1, words first, then sentences. The near miss read again by a receiver whose sender has first sent its words, one at a time and without labels. Can another model say who did what to whom, with 5,175 words to choose from for each noun?

status: frozen 2026-12-25 (UTC), before the receiver named here was run on any model of the test. **The messages are not
new.** They are the sentence study's, scored once this morning by another receiver, which missed. What was seen is listed
under "what was seen before this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab. No model is run for this plan: numpy only, from committed arrays, and
it runs anywhere. Outside reruns: 0.

## why

The sentence study missed. From the one state a model forms on reading "the barrel was pushed by the fox today", another
model named both nouns in their roles 0.237 of the time out of 288 nouns, against a bar of 0.25. The verb came through
every time, and once both nouns were found their roles were right 0.99 of the time. So what was lost was the nouns.

On the nine practice models (none of the test's) the loss has one main cause. The receiver guessed, from its own state for
the word "fox" alone, how the sender writes a fox into a sentence. That guess is poor across models: 0.41 of events right
even with a perfect dictionary, against 0.60 when the sender's own states for single words are used. And a sender can hand
those over without saying what they are: the vocabulary study shows a receiver can name them by itself.

So: **words first, then sentences.**

## what crosses, and the receiver

Distances only, from a sender that fits nothing.

1. Once a pair: the sender's distances among its 288 anchor words, in an order the receiver is not told, by three sets of
   96, as in the vocabulary study.
2. **The swap, once a pair**: for each of its 5,175 other words, that word's distances to those anchors, in an order drawn
   by seed. No word is labelled. The receiver names every entry with `telepathy_vocab.py`, unchanged.
3. Once a pair: the sender's distances among its states for 1,536 shared tellings, and for each telling which of its anchor
   nouns acts and is acted on, which verb and which voice, as in the sentence study.
4. The message: one state's distances to those 1,536.

The receiver (`telepathy_swap.py`, locked) fits how the sender's place for a telling depends on the **sender's** words in it,
finds which two entries of the sender's list, which of 16 verbs and which of two voices would have made the message, and
says the names it gave those entries. The form (`order`), ridge, floor, folds and weights are the sentence study's. The
messages, 384 tellings of 192 events with 96 nouns that are in no shared telling, are the sentence study's.

**What the second model does here, plainly.** It finds the dictionary of anchors and names the words. The rest is done in
the sender's own terms. So the reading can be no better than the sender's sentences read with its own words, which is
reported as `own_names`, and the test is how much of that is left once the names have to cross. And **the test's 96 nouns
do cross in the swap**, unlabelled among 5,175, before any sentence does. They are in no shared sentence.

## the models

**The test: gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b**, 30 ordered pairs of two
families. They were new to this work in the sentence study, and three studies have now scored them. **The older six** are read too and gate nothing; the rehearsal
below ran on them.

## the decision

`whole` is the share of messages with who acted, whom, the verb and the voice all right: one in 856,814,400.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "with the shared tellings' nouns dealt to the wrong tellings, or the dictionary of anchors shuffled, nothing may be read",
                      "metric_means": "1 if words and sentences are the plans', shapes and the extraction's own controls are right, at least 5 fresh models are present, and neither a shuffled dictionary nor shuffled tellings give more than 0.01 whole on the fresh pairs; else 0"},
           "G_whole": {"metric": "result.fresh.whole", "op": ">=", "value": 0.5,
                       "power_basis": "30 ordered pairs of 384 messages each",
                       "metric_means": "fresh models, two different families: mean share of messages with both nouns, their roles, the verb and the voice right, each noun out of 5,175 words"},
           "G_every": {"metric": "result.fresh.whole_min", "op": ">=", "value": 0.25,
                       "power_basis": "the lowest of the 30 ordered pairs",
                       "metric_means": "fresh models, two different families: the lowest ordered pair's share of messages wholly right"},
           "G_swap": {"metric": "result.above_no_swap", "op": ">=", "value": 0.2,
                      "power_basis": "the same messages, pairs, dictionaries and list of 5,175, with the receiver's own words in place of the sender's",
                      "metric_means": "fresh models: mean share wholly right, minus the same share for a receiver that was sent no words first"},
           "G_spell": {"metric": "result.above_spelling", "op": ">=", "value": 0.3,
                       "power_basis": "the same messages and pairs, with the entries named by a receiver that knows only how its words are spelled and is given the true dictionary",
                       "metric_means": "fresh models: mean share wholly right, minus the same share when the names come from spelling alone"},
           "G_one": {"metric": "result.one_pass.fresh.whole", "op": ">=", "value": 0.15,
                     "power_basis": "30 ordered pairs of 384 messages, each the state of one pass over one wording",
                     "metric_means": "fresh models, two different families: mean share wholly right when the message is a single pass and not a mean of four"},
           "G_chorus": {"metric": "result.chorus.fresh.whole", "op": ">=", "value": 0.75,
                        "power_basis": "6 receivers of 384 messages, each hearing the other fresh models",
                        "metric_means": "fresh receivers hearing the other fresh models, five when all are present, that read the same sentence: mean share wholly right"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__inputs"},
              {"when": {"G_whole": true, "G_every": true, "G_swap": true, "G_spell": true, "G_one": true, "G_chorus": true},
               "verdict": "SWAP__words_first_then_who_did_what_to_whom__out_of_five_thousand__every_pair"},
              {"when": {"G_whole": true, "G_swap": true, "G_spell": true},
               "verdict": "SWAP__words_first_then_who_did_what_to_whom__out_of_five_thousand__not_every_line"},
              {"when": {"G_whole": true},
               "verdict": "SWAP__sentences_cross__the_swap_or_the_model_is_not_shown_to_be_why"},
              {"when": {"G_chorus": true},
               "verdict": "SWAP__one_sender_is_not_enough__a_chorus_is"},
              {"when": {}, "verdict": "SWAP__sentences_still_do_not_cross"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

The sender's own reading with its own names (the ceiling); how many of the 5,175 entries, and of the 96 nouns, are named
right; the reading with the true dictionary; each noun by itself; how often the nouns are the wrong way round; the older
six.

## what each row would and would not license

- **words_first_then_who_did_what_to_whom**: two small models with no shared label but the anchor sets, the shared
  sentences' make-up and distances can pass one new event, told in a form both know, with both nouns out of 5,175. It does
  **not** license: free sentences (one frame, two voices, 16 known verbs, one closing word); new sentences (these messages
  missed under another receiver first, so this is a second look at them, and a run on new ones is what would settle it);
  that the receiver understands the event; that a noun it had never been sent could be named; large models.
- **not_every_line**: as above, less what missed, named in the write-up.
- **the_swap_or_the_model_is_not_shown_to_be_why**: the claim loses its reason.
- **a_chorus_is**: only several models that read the same sentence are enough.
- **sentences_still_do_not_cross**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_whole | 0.75 | 0.45 to 0.65 |
| G_every | 0.65 | the lowest holds Qwen3-0.6B |
| G_swap | 0.90 | 0.25 to 0.45 |
| G_spell | 0.85 | spelling gives 0.03 to 0.12 |
| G_one | 0.80 | 0.15 to 0.35 |
| G_chorus | 0.85 | 0.75 to 0.95 |
| the top row | 0.50 | |

## what was seen before this seal

- **Everything the sentence and vocabulary studies report on the test's six models**, which bears on this directly: read by
  themselves with 288 nouns to choose from, 0.681 of events (lowest 0.479, Qwen3-0.6B); single words named
  out of 5,175, 0.953 (lowest pair 0.854), hand-written nouns 0.927. The bars were set with those numbers known, and the
  first two gates are roughly what they multiply to, less a margin. **This receiver has not been run on any of the six, and
  neither has any reading of a sentence out of more than 288 nouns.**
- On the nine practice models, with a closed list of 288 and one name an entry: 0.604 on 16 of the 64 pairs, against 0.353
  for the sentence study's receiver on the same pairs. Tried and dropped there: the receiver's own reading of sentences as
  a guide to its words (0.364), both models' words together (0.591), and ten changes of ridge, floor, weights and
  kernel, none better than what was in place.
- **A whole rehearsal on the older six**: whole 0.580 (lowest 0.378), without the swap 0.228, spelling 0.090, one pass 0.288, five
  senders 0.894, the senders' own names 0.653, the 96 nouns named right 0.943, shuffled dictionary and tellings 0.0. They are
  therefore no test here.
- On those six, looking at 1,000 entries a side gave the same means as looking at all 5,175 (0.653 for the senders' own
  names, 0.580 across pairs, lowest 0.378).

## known limits, written before the run

- The same 384 messages, the same six models, the same laptop.
- 96 of the 5,175 words are the test's nouns, and the receiver is not told which, but every one of them is on the list.
- A sender hands over 5,175 rows of 288 numbers before it says anything. That is a large handshake.

## rules for the run

After this plan and its seal are pushed: one run of `python papers/mind-instrument/telepathy-v1/run_swap.py`, unmodified,
writes `receipt_swap.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it
says.

Any change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a
`seen` level.

## locked files (sha256)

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
