# PREREG: telepathy v1, trust. When a receiver says that it has understood a stranger, can it be believed?

status: frozen 2026-12-27 (UTC), before the method was run on any pair of the six test models. What was seen is listed under
"what was seen before this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container, numpy only. Nothing is read anew and nothing is
downloaded: every array was committed for an earlier study. Outside reruns: 0.

## why

In `RESULT_telepathy_v1_once_2026_12_26.md` a receiver works out what a stranger's sentences say, with nothing in common and every
event told once, and says whether it has understood. That word could not be relied on. gpt2-medium, hearing pythia-1.4b, said it
had understood and had who and whom the wrong way round throughout. Others said so with the last nouns right and hardly any
first noun. This study is about that word. The number it is after is **false confidence: of all the times the receiver is sure,
how often it is wrong.**

## what the receiver gets

What it got in that study and nothing more: the sender's list of 576 sentences as distances, its own list of the other 191 events, the
sender's words as distances, and what its own sentences say. No sentence or event is on both lists, none is told twice, and nothing
of the sender's is explained. The lists are dealt anew, twice, so there are **60 lists**: two deals for each of 30 ordered pairs.

## the method (`telepathy_trust.py`, locked)

The list is worked out as in that study, by eight readings and their mean. What is new is what has to hold before it says so.

1. **Which voice is which.** One direction parts the sender's sentences into two heaps, and they are active and passive. To tell which
   is the active one it asks three things: in which heap the verb weighs more, which heap lies nearer to the words, and what its own
   way of reading says. That an active sentence carries its verb more strongly than a passive one was seen in all six older models.
   Each sign counts by how sure it is, at most 4, and they are added up.
2. **Whether the first nouns are there.** Two more readings go through all the steps with one half of the anchors each, and never
   see each other or the main reading. Where nothing holds them they settle on different first nouns.

**It says "I have understood this list" if** halves of the anchors name at least 0.2 of the last nouns alike, the two that read alone name at
least 0.25 of the first nouns alike, and the voice leans by 4 or more. From a list it has not claimed it reads nothing.

**It says "I am sure of this sentence"**, in a list it has claimed, if the main reading and the two that read alone take it to say the same.

**It says "I am sure of this message"**, when it has claimed two senders or more in one deal, if the best reading of all of them together
lies at least 16 clear of the next best one, and at least one of them alone reads the same.

A claimed list is **wrong** if fewer than half of its nouns are right in their roles. (The study before asked for 0.3.) A sentence or a
message is wrong if any of its four parts is: who, whom, the verb, the voice.

## the test

**gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b**, 30 ordered pairs of two families. At least 5 models
must be there. The messages are the words-first study's 384 new sentences of 96 nouns that are in no shared sentence, each noun out
of 5,175 words.

Control: for each of the six senders the receiver's anchors are dealt at random, and it must not claim the list.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1, "power_basis": "6 senders, their own lists, with the receiver's anchors dealt at random", "metric_means": "1 if none of the six receivers with randomly dealt anchors claims the list, no pair of lists has an event in common and no list tells an event twice; the inputs' own controls have to hold before anything is run"},
           "G_lists": {"metric": "result.lists.false_confidence", "op": "<=", "value": 0.1, "power_basis": "the lists claimed, of 60: two deals of 30 ordered pairs", "metric_means": "false confidence on lists: of the lists it says it has understood, the share with fewer than half of the nouns right in their roles; 1 if it claims none"},
           "G_backwards": {"metric": "result.lists.claimed_backwards", "op": "<=", "value": 0, "power_basis": "the same lists", "metric_means": "number of lists it says it has understood with active and passive the wrong way round"},
           "G_claims": {"metric": "result.lists.share", "op": ">=", "value": 0.15, "power_basis": "60 lists", "metric_means": "share of the lists that it says it has understood"},
           "G_sentences": {"metric": "result.sentences.false_confidence", "op": "<=", "value": 0.25, "power_basis": "the sentences it vouches for in the lists it claims", "metric_means": "false confidence on sentences: of those it says it is sure of, the share with who, whom, the verb or the voice wrong; 1 if it is sure of none"},
           "G_messages": {"metric": "result.messages.false_confidence", "op": "<=", "value": 0.2, "power_basis": "the new messages it vouches for, where it has claimed two senders or more in one deal", "metric_means": "false confidence on new messages, each noun out of 5,175 words: of those it says it is sure of, the share with any part wrong; 1 if it is sure of none"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__controls"},
              {"when": {"G_lists": true, "G_backwards": true, "G_claims": true, "G_sentences": true, "G_messages": true}, "verdict": "TRUST__its_word_holds__on_lists_sentences_and_messages"},
              {"when": {"G_lists": true, "G_backwards": true, "G_claims": true}, "verdict": "TRUST__on_lists_only"},
              {"when": {}, "verdict": "TRUST__not_yet"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate. Where it is
never sure, its false confidence counts as 1.

## reported, gating nothing

Each list's labels, signs and claim; the lists that were right and not claimed; what the study before would have said of the same
readings, by its own signs, held to the same line of one half; how many messages come through whole, from one and from several.

## what each row would and would not license

- **its_word_holds**: with small models and simple sentences, a receiver can say which strangers, which of their sentences and which new
  messages it has understood, and be wrong no more often than the receipt says. It does **not** license that it understands
  more than before, or that it knows everything it has right: what it does not claim is reported beside it.
- **on_lists_only**: its word on whole lists holds, and its word on single sentences or messages does not. The gates say which.
- **not_yet**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_lists | 0.70 | 0 to 0.1. A list just short of one half is the likeliest miss |
| G_backwards | 0.85 | 0. It rests on the sign of the verb holding in models it was not seen in |
| G_claims | 0.80 | 0.15 to 0.4 |
| G_sentences | 0.70 | 0.12 to 0.25 |
| G_messages | 0.60 | 0.05 to 0.25, on few messages |
| the top row | 0.40 |  |

## what was seen before this seal

- **These pairs, these messages and the shared sentences have been used before**, and the told-once run on these six models was
  read closely: which pairs were not understood (all to or from Qwen3-0.6B), and that pythia-1.4b to gpt2-medium came out backwards.
  That failure is why this study exists. The lists are dealt anew here, but the pair will be in it again.
- **Nothing in this method has been run on a test model**: neither how strongly they carry the verb, nor two readings alone.
- The three signs and the lines of 0.2 for the last nouns, 4 and 16 were set on the older six, on the lists of the told-once rehearsal, with the labels
  in view. There all 28 voices leaned the right way, and every list whose first nouns were alike by 0.2 or more had 0.59 or more of its
  nouns right in the main reading.
- The rehearsal on all 28 pairs of the older six, with the locked files and one new deal (`practice_trust.json`):

| | rehearsal |
|---|---|
| lists it says it has understood, of 28 | 9, and 0 of them wrong |
| lists that were right and not claimed | 5 |
| lists with active and passive the wrong way round | 0 |
| the study before, by its own signs, on the same readings | 28 claimed, 15 of them wrong (0.536), 1 backwards |
| sentences it is sure of, in the lists it claims | 1,054 of 5,184, 0.159 of them wrong |
| new messages it is sure of, from several strangers | 108 of 1,152, 0.102 of them wrong |
| new messages whole, sure or not: from one it claims, from several | 0.227, 0.412 |

  **The run itself asked for 0.2 of the first nouns alike, and claimed one list that was wrong** (gemma-2-2b to TinyLlama, 0.208 alike, 0.464 of
  the nouns right). The line was then set to 0.25 and the claims were counted again from the stored readings; the table is that
  count. It gives up two lists that were right. For the messages, 12, 20 and 24 were looked at beside 16, which was kept. None of the six lists with dealt anchors was claimed: their first nouns were alike by 0.009 at most.

## known limits, written before the run

- **"Strangers" is about sentences.** The two still have the 288 anchor words in common (nobody says which is which), and
  both lists are about the same 192 nouns and the same 16 verbs, in one form of sentence that the receiver knows.
- **The sign that settles the voice is something seen in six models**, not something known of language models at large.
- The two deals of one pair are not two independent tries: the models are the same.
- Small open models, common English nouns, one laptop's extraction, one lab.
- What crosses is a table of distances. The receiver names the event and does not act on it.

## rules for the run

One run of `python papers/mind-instrument/telepathy-v1/run_trust.py`, unmodified, after this plan and its seal line are on the remote,
writes `receipt_trust.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it says.
Any change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_trust.py` `8da7eb4f49992c867d535813170e2173abbc33001bcd88d9a35be9e33e7b5cdc`
- `telepathy_trust.py` `2fff572d9c7e3a1d037125280ded3d0ba80edd33402324e781ffb41cfdb2c6ef`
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
