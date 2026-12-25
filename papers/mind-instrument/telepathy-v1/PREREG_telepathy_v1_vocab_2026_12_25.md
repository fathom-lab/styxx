# PREREG: telepathy v1, a whole vocabulary. A model reads one of 5,175 words and sends 288 numbers. Can a model it has never been matched with say which word it was, and still when the message is 32 bytes?

status: frozen 2026-12-25 (UTC), before any model was read for this plan. No array it scores exists yet. What was seen
is listed under "what was seen before this seal". Every file the study runs is listed under "locked files" with its
sha256.

One lab. Written by an AI agent working for the lab, on a cloud container with no torch, no transformers and no access to
the model hub. The extraction has to run on the machine that holds the models; the scoring is numpy only and runs
anywhere. Outside reruns: 0.

## why

Every reading so far picks from a short closed list: 96 words, then 288. That is the plainest objection to all of it.
Two things came out on the practice models on 2026-12-25, before this seal:

- With the phrase study's way of weighing directions by the receiver's own measured errors, and the dictionary found for
  each pair, one model names another's word out of 288 in 0.996 of tries. The no-list study's reading of the same 64
  pairs gave 0.948. There is little left to learn at 288 words.
- 64 of the numbers, cut to 4 bits each, still gave 0.937.

So this plan makes the list as long as the lab can make it without choosing a word, and sends the short message too.

## the words

`vocab_set.py` (locked). Every word the lab had already written down for some other purpose: the forward test's 576, the
sentence study's 96 nouns, and the 5,199 words of `concept_pool.json`, recorded 2026-09-01 from one corpus by eight
stated filters. With repeats out, 5,463: the 288 shared anchors and **5,175 others. Each of the 5,175 is sent once by
every sender, and all 5,175 are the candidates.** The list holds `abolished` beside `abolition`: it is not picked to be
easy to tell apart. It is still a closed list, and still words the lab knows about.

## the models

**The test: the six fresh models of the sentence plan**, gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and
mamba-1.4b, 30 ordered pairs, every pair of two families. The sentence study reads the same six on other texts, on the
same machine, at about the same time; see "what was seen". **The six set aside in the earlier studies** are read too and
gate nothing. **Nothing is downloaded.** At least 5 of the fresh six must be there, or the run is `INVALID`; none is
substituted. No practice model is read: nothing is left to choose.

## what crosses, and the receiver

A sender fits nothing. Once per pair it sends its table of distances among its own 288 anchors, in an order the receiver
is not told, by the three sets of 96. For each word it sends the word's distance to each of its anchors. The receiver
finds which of its own anchors each of the sender's is with the forward test's search, from the two tables alone, and then
reads with `telepathy_vocab.py` (locked): the phrase receiver, one word in place of two, with that receiver's ridge, floor
and folds. Nothing is tuned here.

**The short message** is 64 of the 288 numbers, drawn by seed, at 4 bits each, on a grid cut from the table the receiver
already holds: 32 bytes a word. The table itself is not counted in that. It is sent once per pair, at full precision.

## the decision

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "a model reading its own distances must name nearly every word, a receiver with its dictionary shuffled must name none, and reading words together must give the states that reading them alone gives",
                      "metric_means": "1 if the words are the plan's, shapes are right, 24 words read together match the same words read alone and, for the older six, the committed arrays, each at a cosine of at least 0.999, at least 5 fresh models are present, every model names at least 0.95 of its own words, and a shuffled dictionary names at most 0.01 on the fresh pairs; else 0"},
           "G_name": {"metric": "result.fresh.top1", "op": ">=", "value": 0.5,
                      "power_basis": "30 ordered pairs of 5,175 words each; chance one in 5,175",
                      "metric_means": "fresh models, two different families: mean share of words named right out of 5,175"},
           "G_every": {"metric": "result.fresh.top1_min", "op": ">=", "value": 0.2,
                       "power_basis": "the lowest of the 30 ordered pairs",
                       "metric_means": "fresh models, two different families: the lowest ordered pair's share of words named right"},
           "G_near": {"metric": "result.fresh.top10", "op": ">=", "value": 0.75,
                      "power_basis": "30 ordered pairs of 5,175 words each; chance ten in 5,175",
                      "metric_means": "fresh models, two different families: mean share of words among the receiver's first ten of 5,175"},
           "G_short": {"metric": "result.short.fresh.top1", "op": ">=", "value": 0.25,
                       "power_basis": "30 ordered pairs of 5,175 words each; chance one in 5,175",
                       "metric_means": "fresh models, two different families: mean share of words named right from the 32-byte message"},
           "G_spell": {"metric": "result.above_spelling", "op": ">=", "value": 0.3,
                       "power_basis": "the same words, pairs and receiver, with every word of the receiver replaced by its letters and the true dictionary given",
                       "metric_means": "fresh models: mean share named right, minus the same share for a receiver that knows only how its words are spelled"},
           "G_chorus": {"metric": "result.chorus.fresh.top1", "op": ">=", "value": 0.8,
                        "power_basis": "6 receivers of 5,175 words, each hearing the other fresh models",
                        "metric_means": "fresh receivers hearing the other fresh models, five when all are present, that read the same word: mean share named right"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__extraction_or_inputs"},
              {"when": {"G_name": true, "G_every": true, "G_near": true, "G_short": true, "G_spell": true, "G_chorus": true},
               "verdict": "VOCAB__a_word_crosses_out_of_five_thousand__every_pair__in_32_bytes_too__more_than_spelling"},
              {"when": {"G_name": true, "G_spell": true},
               "verdict": "VOCAB__a_word_crosses_out_of_five_thousand__more_than_spelling"},
              {"when": {"G_name": true},
               "verdict": "VOCAB__a_word_crosses_out_of_five_thousand__spelling_may_carry_it"},
              {"when": {"G_near": true},
               "verdict": "VOCAB__the_word_is_among_the_first_ten__not_named"},
              {"when": {"G_chorus": true},
               "verdict": "VOCAB__one_sender_is_not_enough__a_chorus_is"},
              {"when": {}, "verdict": "VOCAB__the_short_list_was_carrying_it"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

The share right with a list of 288, 1,000 and 2,500 drawn from the same words, so the fall with length can be read; with
16 to 192 anchors; for the 288 hand-written nouns and the pool's words apart; how much of each found dictionary is right,
and the reading with the true one; how many misses begin with the same four letters as the word sent (`abolished` for
`abolition` is a near miss in meaning and in spelling both, and this study cannot tell which); the older six models.

## what each row would and would not license

- **a_word_crosses_out_of_five_thousand**: from distances to 288 shared anchors, one small model can say which word
  another read, out of 5,175, and the pair was never matched by hand. It does **not** license: an open vocabulary (the
  receiver ranks words it is given; it does not produce one); words outside this list; that the receiver "understands";
  phrases or sentences; large models; models of a kind not here.
- **in_32_bytes_too**: the message is 32 bytes a word after a table is shared once.
- **more_than_spelling**: a receiver that knows only letters does much worse. It does not say that spelling plays no part.
- **spelling_may_carry_it**: what the claim loses, in those words.
- **the_short_list_was_carrying_it**: a loss, shipped as one. The earlier readings then stand only for short lists.
- **INVALID**: no other number is read.

## the author's prior, written before the extraction

| gate | chance it holds | what the author expects |
|---|---|---|
| G_name | 0.70 | 0.4 to 0.85 |
| G_every | 0.65 | the lowest pair holds bloom |
| G_near | 0.70 | 0.65 to 0.95 |
| G_short | 0.60 | 0.15 to 0.5 |
| G_spell | 0.75 | spelling alone names 0.02 to 0.2 |
| G_chorus | 0.75 | 0.75 to 0.98 |
| the top row | 0.45 | |
| any "crosses" row | 0.70 | |

## what was seen before this seal

- The arrays of the fifteen earlier models on the forward test's 576 words. The numbers under "why" are from the nine
  practice models among them. **This receiver was not run on the six set-aside models or on any fresh one.**
- On the practice models: ridges of 0.3, 1 and 3 and floors of 0.05, 0.2 and 1 all gave 0.989 to 0.998, so the phrase
  study's 1 and 0.2 were kept; other splits of the short message (0.90 at 24 bytes, 0.76 to 0.78 at 16, 0.97 at 64);
  fewer anchors (0.49 with 16, 0.76 with 32, 0.93 with 64); a shuffled dictionary (0.002). Two
  steps were tried and dropped: letting the receiver correct its own dictionary changed nothing, and telling it about
  the rounding of the short message made the 32-byte reading worse (0.891).
- The words, as text.
- The laptop session has reported that the sentence extraction, which reads the same six models, was under way. The
  author has seen no array of it and no number from it.
- Not seen: any state of any fresh model; any state of any model for the 4,887 words of the pool that are not among the
  576; those words were chosen without looking at one.

## known limits, written before the run

- Five of the six fresh models have a relative among those read before, and all twelve are small.
- 288 shared anchors is a large handshake, and which 96 words each set holds is known to both sides.
- A word is read in seven short frames and averaged. This is a model's state for a word on its own, not in running text.
- Words are common English words of one corpus, three to fourteen letters.
- All of it was read on one laptop by one lab.

## rules for the run

On the laptop, from the repository root, at this plan's commit, with LF line ends (`git -c core.autocrlf=false`), nothing
upgraded and nothing downloaded, after the sentence extraction has finished:

1. `python papers/mind-instrument/telepathy-v1/extract_vocab.py --check`
2. `python papers/mind-instrument/telepathy-v1/extract_vocab.py --out DIR`, with DIR outside the checkout. The same command
   goes on where it stopped and tries again whatever failed.
3. `DIR/vocab_*.npz` and `DIR/extract_vocab_meta.json` are committed into this folder as written, whatever they hold. **No
   value in them is looked at and nothing is scored on the laptop.** The commit message lists everything done there
   between the seal and the run.

Then, anywhere: one run of `python papers/mind-instrument/telepathy-v1/run_vocab.py`, unmodified, writes
`receipt_vocab.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it says.

Any change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a
`seen` level.

## locked files (sha256)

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

`run_vocab.py --smoke` (made-up "models" that see one shared space turned and with noise of their own, 1,488 words, code
check only) wrote verdict `INVALID__smoke`. Between the made-up fresh models 0.984 of words were named and every one with
the true dictionary; the short message gave 0.603, spelling 0.0005, a shuffled dictionary 0.0006, and a model reading
itself 1. Spelling reads nothing there because a made-up word's place has nothing to do with its letters. Those numbers
test the code and say nothing about a real model.
