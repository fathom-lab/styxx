# PREREG: telepathy v1, two strangers. Two models that have no sentence in common, and nothing explained: can one work out what the other's sentences say, and then read new ones?

status: frozen 2026-12-26 (UTC), before the method was run on any pair of the six test models. What was seen is listed under
"what was seen before this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container, numpy only. Nothing is read anew and nothing is
downloaded: every array was committed for an earlier study. Outside reruns: 0.

## why

`RESULT_telepathy_v1_unexplained_2026_12_25.md` took the explanations away: one model read another's new sentences though nobody
had told it what any of the other's sentences say. But the two had read some of the same sentences, and the method lived on
finding out which. With nothing in common it read nothing, and the write-up says so. So this is the wall that was left: **no
sentence in common at all.**

## what the receiver gets

- The sender's list, 768 sentences or so, as distances among its sentences and to its 288 anchor words, in an order that says nothing.
- The sender's words, as distances to its anchor words. Nobody says which is which. The words are found and named as in the
  studies before.
- What it has of its own: its states for its own words and for its own list, and what the sentences on its own list say.

It is told nothing about any sentence of the sender's, and **it has read none of them**: the 1,536 shared sentences tell 768
events, each in both voices ("the painter pushed the bottle today", "the bottle was pushed by the painter today"). The events are
dealt into two halves, one for the sender and one for the receiver, anew for every sender.

## the method (`telepathy_strangers.py`, locked)

1. **It reads the stranger as if it were itself.** From its own list it learns where a sentence lies among the anchor words,
   given what it says, and asks that of the sender's sentences. That finds some of the last nouns and little else. It works because in
   every one of these models a sentence lies near the words it is about.
2. **It looks inside the sender for two even heaps**: the one direction in which the sender's sentences part most evenly. On the
   older models that is active against passive, though nothing in the step mentions voice. Which heap is the active one it
   settles by three things it can see in its own list too.
3. **It pairs the two tellings of each event**, which lie close together in the sender. The first noun of one is the last of
   the other.
4. **It lets every part help the others**, as odds and not as answers: last noun, verb and voice, then the first noun. Each
   part is read again with the others taken away, by a reader fitted on the sender's other sentences and by its own way of
   reading. Sentences with one verb are gathered into heaps, and the heaps are named by its own reading and by how far verbs
   lie from each other in itself.

It does this four times, each time with one half of the anchors (the anchors are parted twice, by chance), and takes the mean.
**It says that it has understood if two halves that share no anchor name at least 0.2 of the nouns alike.** If they do not, it reads
nothing, and that counts as nothing read. From the mean odds it learns to read the sender, and `telepathy_swap.py`, unchanged,
reads the messages.

## the test

**gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b**, 30 ordered pairs of two families. At least 5 models
must be there. The messages are the words-first study's 384 new sentences of 96 nouns that are in no shared sentence, each noun out
of 5,175 words. `whole` is the share with both nouns in their roles, the verb and the voice right.

Control: for each of the six senders the receiver's anchors are dealt at random, and it must say that it has not understood.

Labels are counted in the receiver's words: the sender's word it has in mind, by the receiver's own dictionary. A receiver is
**right about itself** if it says "understood" and at least 0.3 of the nouns it gave the sender's list are right, or
says "not understood" and they are not. A receiver that hears several senders listens to those it says it has understood.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1, "power_basis": "6 senders, their own lists, with the receiver's anchors dealt at random", "metric_means": "1 if none of the six receivers with randomly dealt anchors says that it has understood and no pair of lists has an event in common; the inputs' own controls have to hold before anything is run"},
           "G_self": {"metric": "result.right_about_itself", "op": ">=", "value": 0.9, "power_basis": "36 lists: 30 ordered pairs, and 6 with the anchors dealt at random", "metric_means": "share of lists where the receiver is right about itself: it says understood and at least 0.3 of the nouns are right, or says not understood and they are not"},
           "G_claims": {"metric": "result.claimed_and_wrong", "op": "<=", "value": 1, "power_basis": "the same 36 lists", "metric_means": "number of lists where it says that it has understood and fewer than 0.3 of the nouns are right"},
           "G_most": {"metric": "result.understood", "op": ">=", "value": 0.7, "power_basis": "30 ordered pairs", "metric_means": "share of pairs where the receiver says that it has understood"},
           "G_list": {"metric": "result.labels.whole", "op": ">=", "value": 0.35, "power_basis": "30 ordered pairs of about 768 sentences each, understood or not", "metric_means": "mean share of the sender's sentences, none of which the receiver has read, labelled wholly right: both nouns, the verb and the voice"},
           "G_new": {"metric": "result.read.whole", "op": ">=", "value": 0.15, "power_basis": "30 ordered pairs of 384 messages each, silence counted as nothing read", "metric_means": "mean share of new sentences read wholly right, each noun out of 5,175 words"},
           "G_chorus": {"metric": "result.chorus.whole", "op": ">=", "value": 0.45, "power_basis": "6 receivers of 384 messages, each hearing the other fresh models it has understood, all of them strangers", "metric_means": "mean share of new sentences read wholly right"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__controls"},
              {"when": {"G_self": true, "G_claims": true, "G_most": true, "G_list": true, "G_new": true, "G_chorus": true}, "verdict": "STRANGERS__sentences_cross__with_none_in_common"},
              {"when": {"G_list": true}, "verdict": "STRANGERS__a_list_is_worked_out__with_none_in_common"},
              {"when": {}, "verdict": "STRANGERS__neither"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

Each pair's labels, by part; how far the halves agree; the three clues to the voice; what would have been read where the receiver
said that it had not understood; the readings when told; the lowest pairs.

## what each row would and would not license

- **sentences_cross**: two models with no sentence in common, and nothing explained, can work out enough of each
  other's sentences for one to read the other's new ones, at the rates in the receipt. It does **not** license two models with
  nothing at all in common: see the limits.
- **a_list_is_worked_out**: a good part of the sender's list is labelled rightly, and new sentences come through
  less than the bars, or the receiver's word on itself cannot be trusted. The gates say which.
- **neither**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_self | 0.85 | 0.92 to 1.0 |
| G_claims | 0.90 | 0 |
| G_most | 0.75 | 0.75 to 1.0. Qwen3-0.6B is where it may go wrong, as in the study before |
| G_list | 0.75 | 0.35 to 0.55 |
| G_new | 0.75 | 0.15 to 0.3 |
| G_chorus | 0.75 | 0.45 to 0.75 |
| the top row | 0.50 | |

## what was seen before this seal

- **The 384 messages, these pairs and the shared sentences have been used before**: read with the key 0.492 of the time whole
  (`receipt_unexplained.json`), and 0.474 with nothing explained when the two had read the same sentences. On the test models the
  studies before also saw which pairs are hard: those with Qwen3-0.6B.
- **Nothing in this method has been run on a test model**, not even the search for two heaps.
- The method was made on the older six, on one cut of the lists, with the labels in view, over an evening of tries. The four
  readings and their mean came last, after they lifted four pairs. Its settings are not tuned further.
- The rehearsal on all 28 pairs of the older six, with the locked files and new cuts of the lists (`practice_strangers.json`):

| | rehearsal |
|---|---|
| says it has understood, of 28 pairs | 1.000 |
| right about itself, of 34 lists | 1.000, and 0 false claims |
| the sender's sentences labelled wholly right | 0.516, lowest pair 0.126 |
| their nouns, verb, voice | 0.780, 0.825, 0.999 |
| new sentences whole, from one stranger | 0.214, lowest pair 0.065; 0.340 when told |
| new sentences whole, from the four or so strangers each receiver has | 0.615 |

  Two halves of the anchors agreed on 0.342 or more of the nouns in every pair, and on 0.077 or less with the anchors dealt at
  random. The weak spot is the verb where gpt2 is one of the two. The run first counted the labels in the sender's words in place of
  the receiver's. That was put right, and the lists with dealt anchors were worked out again; the file says so.

## known limits, written before the run

- **"Strangers" is about sentences.** The two still have the 288 anchor words in common (nobody says which is which), and
  both lists are about the same 192 nouns and the same 16 verbs, in one form of sentence that the receiver knows.
- **Every event is told in both voices on both lists**, and the method leans on it: without the second telling the first noun
  is almost lost. It also takes it that the sender's list uses every noun and every verb equally often, as its own does.
- Small open models, common English nouns, one laptop's extraction, one lab.
- What crosses is a table of distances. The receiver names the event and does not act on it.

## rules for the run

One run of `python papers/mind-instrument/telepathy-v1/run_strangers.py`, unmodified, after this plan's seal is pushed, writes
`receipt_strangers.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it says. Any
change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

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
