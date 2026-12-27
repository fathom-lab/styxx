# PREREG: telepathy v1, told once. Two models that have no sentence in common, nothing explained, and every event told only once: can one still work out what the other's sentences say, and then read new ones?

status: frozen 2026-12-26 (UTC), before the method was run on any pair of the six test models. What was seen is listed under
"what was seen before this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container, numpy only. Nothing is read anew and nothing is
downloaded: every array was committed for an earlier study. Outside reruns: 0.

## why

`RESULT_telepathy_v1_strangers_2026_12_26.md` took the shared sentences away, and leaned on something else: every event stood
on the sender's list twice, once in the active and once in the passive, and the first noun of one telling was found as the last
noun of the other. Its write-up says that without the second telling the first noun is almost lost. Nobody tells a stranger
everything twice. So here **every event is told once**.

## what the receiver gets

- The sender's list, **576 sentences that tell 576 different events, half in the active and half in the passive**, as distances among
  its sentences and to its 288 anchor words, in an order that says nothing.
- The sender's words, as distances to its anchor words. Nobody says which is which. The words are found and named as in the
  studies before.
- What it has of its own: its states for its own words and for its own list, and what the 191 sentences on its own list say.
  They tell the 191 other events, once each.

No sentence and no event is on both lists, none is told twice on either, and nothing about any of the sender's is explained. (The
shared sentences tell 767 different events. The study before says 768: two of them are the same.)

## the method (`telepathy_once.py`, locked)

1. **It begins as the strangers study does**, with what it knows of its own way of reading and with the two even heaps, active
   and passive, and looks for the last noun, the verb and the voice only.
2. **It does this eight times**, each time with one half of the anchors (they are parted four times, by chance). Which heap is the
   active one, and what each heap of sentences with one verb is called, is settled once, by all eight together.
3. **Then it looks for the first noun, by what a noun does to a sentence.** Inside a model a noun leaves much the same mark on a
   sentence whether it stands first or last (seen on the older models, not known for these). The last nouns are found by then, so their
   marks tell what to look for. The two marks are taken to be half alike, for every model.
4. **It goes on from the mean of the eight, five times**, each part read again with the others taken away.

**It says that it has understood if two halves that share no anchor name at least 0.2 of the last nouns alike** at the first pass. If
not, it reads nothing, and that counts as nothing read. From the mean odds it learns to read the sender, with the same tie between
a noun's two places, and reads the messages as before.

## the test

**gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b**, 30 ordered pairs of two families. At least 5 models
must be there. The messages are the words-first study's 384 new sentences of 96 nouns that are in no shared sentence, each noun out
of 5,175 words. `whole` is the share with both nouns in their roles, the verb and the voice right.

Control: for each of the six senders the receiver's anchors are dealt at random, and it must say that it has not understood.

Labels are counted in the receiver's words: the sender's word it has in mind, by the receiver's own dictionary. A receiver is
**right about itself** if it says "understood" and at least 0.3 of the nouns it gave the sender's list are right, or
says "not understood" and they are not. A receiver that hears several senders listens to those it says it has understood.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1, "power_basis": "6 senders, their own lists, with the receiver's anchors dealt at random", "metric_means": "1 if none of the six receivers with randomly dealt anchors says that it has understood, no pair of lists has an event in common and no list tells an event twice; the inputs' own controls have to hold before anything is run"},
           "G_self": {"metric": "result.right_about_itself", "op": ">=", "value": 0.9, "power_basis": "36 lists: 30 ordered pairs, and 6 with the anchors dealt at random", "metric_means": "share of lists where the receiver is right about itself: it says understood and at least 0.3 of the nouns are right, or says not understood and they are not"},
           "G_claims": {"metric": "result.claimed_and_wrong", "op": "<=", "value": 1, "power_basis": "the same 36 lists", "metric_means": "number of lists where it says that it has understood and fewer than 0.3 of the nouns are right"},
           "G_most": {"metric": "result.understood", "op": ">=", "value": 0.7, "power_basis": "30 ordered pairs", "metric_means": "share of pairs where the receiver says that it has understood"},
           "G_list": {"metric": "result.labels.whole", "op": ">=", "value": 0.2, "power_basis": "30 ordered pairs of 576 sentences each, understood or not", "metric_means": "mean share of the sender's sentences, none of whose events the receiver has read about, labelled wholly right: both nouns, the verb and the voice"},
           "G_new": {"metric": "result.read.whole", "op": ">=", "value": 0.06, "power_basis": "30 ordered pairs of 384 messages each, silence counted as nothing read", "metric_means": "mean share of new sentences read wholly right, each noun out of 5,175 words"},
           "G_chorus": {"metric": "result.chorus.whole", "op": ">=", "value": 0.2, "power_basis": "6 receivers of 384 messages, each hearing the other fresh models it has understood, all of them strangers", "metric_means": "mean share of new sentences read wholly right"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__controls"},
              {"when": {"G_self": true, "G_claims": true, "G_most": true, "G_list": true, "G_new": true, "G_chorus": true}, "verdict": "TOLD_ONCE__sentences_cross__with_no_event_in_common_and_none_told_twice"},
              {"when": {"G_list": true}, "verdict": "TOLD_ONCE__a_list_is_worked_out__with_no_event_in_common_and_none_told_twice"},
              {"when": {}, "verdict": "TOLD_ONCE__neither"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

Each pair's labels, by part; how far the halves agree; what the strangers study's own method makes of the same lists; what
would have been read where the receiver said that it had not understood; the readings when told; the lowest pairs.

## what each row would and would not license

- **sentences_cross**: two models with no sentence and no event in common, nothing explained and nothing told twice, can work out
  enough of each other's sentences for one to read the other's new ones, at the rates in the receipt. It does **not** license two
  models with nothing at all in common: see the limits.
- **a_list_is_worked_out**: a good part of the sender's list is labelled rightly, and new sentences come through less than the
  bars, or the receiver's word on itself cannot be trusted. The gates say which.
- **neither**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_self | 0.75 | 0.85 to 1.0. The risk is a receiver with the last nouns and hardly any first ones |
| G_claims | 0.75 | 0 to 2 |
| G_most | 0.75 | 0.73 to 1.0. Qwen3-0.6B is where it may go wrong, as before |
| G_list | 0.70 | 0.18 to 0.35 |
| G_new | 0.65 | 0.05 to 0.13 |
| G_chorus | 0.70 | 0.18 to 0.4 |
| the top row | 0.45 |  |

## what was seen before this seal

- **The 384 messages, these pairs and the shared sentences have been used before.** On the test models the strangers study read the
  same messages whole 0.169 of the time, and 7 of the 30 pairs were not understood, all of them to or from Qwen3-0.6B.
- **Nothing in this method has been run on a test model**, not even the look at how alike a noun's two marks are.
- The method was made on the older six, with the labels in view, over a day of tries: other ways to find the first noun, other
  weights and orders of the steps, other lengths of the two lists. 576 sentences for the sender is the longest list for which the
  receiver still has some of its own, and shorter ones did worse.
- **A first rehearsal was stopped after 7 of its 28 pairs.** In one of them, gemma-2-2b to TinyLlama, the receiver took active
  for passive and said that it had understood, and in three with gpt2 hardly any first noun was found. The voice and the names of the verbs have since
  been settled by all eight readings together. That mended the first and part of the second.
- The rehearsal on all 28 pairs of the older six, with the locked files (`practice_once.json`):

| | rehearsal |
|---|---|
| says it has understood, of 28 pairs | 1.000 |
| right about itself, of 34 lists | 1.000, and 0 false claims |
| the sender's sentences labelled wholly right | 0.302, lowest pair 0.054; the strangers study's method on the same lists 0.006 |
| their nouns, verb, voice | 0.582, 0.852, 0.998 |
| new sentences whole, from one stranger | 0.103, lowest pair 0.008; 0.320 when told |
| new sentences whole, from the four or so strangers each receiver has | 0.278 |

  By sender, the list labelled wholly right: gemma-2-2b 0.144, gpt2 0.103, gpt2-large 0.665,
  pythia-410m 0.488, SmolLM2-1.7B 0.300, TinyLlama-1.1B 0.143. So it depends on who sends. With gpt2, gemma-2-2b or
  TinyLlama as the sender the last nouns and the voice are found and most first nouns are not, and nothing tried on gpt2 and
  gemma-2-2b mended that. Two halves of the anchors agreed on 0.436 or more of the last nouns in every pair, and on 0.013 or
  less with the anchors dealt at random. The bars for the list, for new sentences and for several strangers are set at about two thirds
  of these figures.

- **The same with scenes of three nouns was tried and left out.** On the older models the noun of the place is found and
  the other two are mixed up with each other, and whole scenes came to about 0.15 of the list.

## known limits, written before the run

- **"Strangers" is about sentences.** The two still have the 288 anchor words in common (nobody says which is which), and
  both lists are about the same 192 nouns and the same 16 verbs, in one form of sentence that the receiver knows.
- It takes it that the sender's list uses every noun and every verb about equally often, and as many actives as passives, as it does.
- "Understood" is about the last nouns. A receiver can say it, be right, and still have few of the first nouns.
- Small open models, common English nouns, one laptop's extraction, one lab.
- What crosses is a table of distances. The receiver names the event and does not act on it.

## rules for the run

One run of `python papers/mind-instrument/telepathy-v1/run_once.py`, unmodified, after this plan and its seal line are on the remote,
writes `receipt_once.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it says.
Any change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_once.py` `d27d37335efb80aabcbedb81b1478470a893f388fb99e5615e413f8f11a2aa7a`
- `telepathy_once.py` `7a1efa7ca355359f235efa6860ffacdb840c9a842b07456c620523cc6584d0a7`
- `run_strangers.py` `2fe7bba2e4810cab705535b8c2c8eadb0cde913d78be3e4ed309bba05cf2a50e`
- `telepathy_strangers.py` `7654d529bfb2672618ce9c3ccf04b65732d87e98992e61a5a6635d36c60b35fe`
- `run_retry.py` `d03cd6b8dc7cb33124c38cfe1eb32fe74453ef3ca3d8dbb1899ef1282a4d3e2e`
- `telepathy_retry.py` `9c9e658f0bf5ef1c0a540bc34a152c617adbbd01bba2f73dbd0cbd29f2e3d2b5`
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
