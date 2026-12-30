# PREREG: telepathy v1, ask. "Say that again?": a receiver that asks for what it is not sure of

status: frozen 2026-12-28 (UTC), before any message was read twice from a test model. What was seen is listed under "what was seen before
this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container, numpy only. Nothing is read anew and nothing is
downloaded: every array was committed for an earlier study. Outside reruns: 0.

## why

`PREREG_telepathy_v1_sure_2026_12_28.md` is about a receiver that says which new messages it has understood, and it stays silent about most of
them. In every study so far the sender speaks and the receiver takes what it gets. People do not talk like that. When they are not sure
they say "say that again?", and they get the same thing in other words. This is the first study here in which **something goes back the
other way**.

## what the receiver gets

What it gets in that study, with the same lists and the same claims: `run_sure.py` works them out and keeps them, and this study goes on from
there. And one thing more, when it asks: the other telling of the same event. If it heard the active it gets the passive, and the
other way about, from the same strangers, again as distances. It is told that the two tell the same event. It is not told what either says.

## the method (`telepathy_ask.py`, locked)

The 384 new messages are 192 events, each in both voices. In each talk every event is said once, in a voice drawn at random, by all the
strangers whose lists the receiver has claimed.

1. **It is sure at once** if the rule of that study holds: read with all it has and with each half of its anchors alone it comes out the
   same, one stranger alone says the same, the next best reading lies at least 12 away, and each noun is heard in other events. That is
   asked of at least 2 other events here and not of 3 messages, since each noun is in 4 of the 192.
2. **If it is not, it asks**, and reads the two tellings as one: who, whom and the verb are the same in both, the voice is the other one.
   The noun that stands last is the one it reads best, and what stood last in one stands first in the other.
3. **It is sure now** if the same rule holds for the two read as one, or it says that it still is not.

## the test

The six test models of that study, gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, in its two deals: a talk for
every receiver that has claimed two strangers or more. An event is **wrong** if who, whom, the verb or the voice it was first said in is
wrong. Each noun is one of 5,175 words.

Control: the same talks with the answers dealt at random, so that each one belongs to another event. A receiver that listens is not sure of
those.

```gates
{"gates": {"G_talks": {"metric": "result.talks", "op": ">=", "value": 3, "power_basis": "12 receivers in all: 6 models in 2 deals", "metric_means": "number of receivers that have claimed two strangers or more in one deal, so that there is somebody to ask"},
           "G_understands": {"metric": "result.whole.gain", "op": ">=", "value": 0.12, "power_basis": "192 events in every talk", "metric_means": "how many more of the events come out whole, each noun out of 5,175 words, once the receiver has asked for the other telling of all it was not sure of, than from the first telling alone; mean over the talks"},
           "G_speaks": {"metric": "result.in_the_end.share", "op": ">=", "value": 0.1, "power_basis": "192 events in every talk", "metric_means": "share of the events it says it is sure of in the end, at once or after asking"},
           "G_believed": {"metric": "result.in_the_end.false_confidence", "op": "<=", "value": 0.15, "power_basis": "the events it is sure of in the end", "metric_means": "false confidence: of the events it says it is sure of, the share with who, whom, the verb or the voice wrong; 1 if it is sure of none"},
           "G_listens": {"metric": "result.answers_to_another_question.share", "op": "<=", "value": 0.04, "power_basis": "the same talks, with the answers dealt at random so that each belongs to another event", "metric_means": "share of the events it says it is sure of after an answer that belongs to another question"}},
 "outcomes": [{"when": {"G_talks": false}, "verdict": "INVALID__nobody_to_ask"},
              {"when": {"G_talks": true, "G_understands": true, "G_speaks": true, "G_believed": true, "G_listens": true}, "verdict": "ASK__it_asks_and_then_it_understands__and_can_be_believed"},
              {"when": {"G_understands": true, "G_listens": true}, "verdict": "ASK__asking_helps__its_word_does_not_hold_or_it_says_too_little"},
              {"when": {}, "verdict": "ASK__not_yet"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

Every talk by itself; what it was sure of at once; how much is whole from the first telling and in the end, sure or not.

## what each row would and would not license

- **it_asks_and_then_it_understands**: with small models and simple sentences, a receiver that can ask for the other telling understands more
  of a stranger's new sentences than one that cannot, says so for more of them, and is wrong no more often than the receipt says. It does
  **not** license that it knows what to ask, that it would ask in words, or that two tellings beat two more strangers.
- **asking_helps**: more comes through, and its word is worth less than was asked for, or it still says too little.
- **not_yet**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_talks | 0.95 | 5 to 9 talks |
| G_understands | 0.85 | 0.15 to 0.3 |
| G_speaks | 0.70 | 0.07 to 0.22 |
| G_believed | 0.80 | 0.04 to 0.15 |
| G_listens | 0.93 | 0.005 to 0.03 |
| the top row | 0.50 |  |

## what was seen before this seal

- **These models, these messages and both tellings of them have been used before**, one telling at a time. The words-first, strangers, told-once and trust
  studies read them all, and their results are known to the author.
- **`run_sure.py` has not been started on the test models at this seal.** Its plan is sealed in the same commit.
- **No message has been read twice from a test model**, by this or any other method.
- The method was tried on the older six, on two deals with the labels in view, and the lines were kept as that study has them: 2 other events
  was chosen beside 1 and 3, and 12 beside 8, 16, 20 and 24. The second deal of the rehearsal was in no such choice.

| | rehearsal, 11 talks of 192 events |
|---|---|
| sure at once | 91 of 2,112 (0.043), 0.077 of them wrong |
| sure in the end | 547 of 2,112 (0.259), 0.044 of them wrong |
| events whole, sure or not: first telling, in the end | 0.294, 0.572 |
| sure after an answer to another question | 25 of 2,112 (0.012) |

  With lists dealt twice, on the same readings as the rehearsal of that study (`practice_ask.json`).

## known limits, written before the run

- **The answer is a new sentence, not the same one again.** What is gained is what a second telling holds. Whoever answers has to have one.
- It asks about everything it is not sure of, and it always asks the same thing. It does not say which word it missed.
- The receiver is told that the answer belongs to its question.
- It leans on words coming back in other events. In a talk where no word returned it would be sure of nothing.
- All the limits of the study it goes on from: the 288 anchor words in common, one form of sentence, small models, one lab, and a
  table of distances for a channel.

## rules for the run

One run of `python papers/mind-instrument/telepathy-v1/run_ask.py`, unmodified, after `run_sure.py` has written its receipt, and after this plan and
its seal line are on the remote, writes `receipt_ask.json`. A run that crashes is rerun whole; every draw is seeded. If the controls of
`run_sure.py` fail this study is not run. The receipt is committed whatever it says. Any change to a locked file, a bar, a seed or
the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_ask.py` `0cf95b9dbd631b0f3e2e814d166b7cc3536e051072758c4a25281eb9570d6c65`
- `telepathy_ask.py` `07912c5ff84f59d2a4ce9038c8bd66e8ab373574048b4f5033686c7a1bffb091`
- `run_sure.py` `a3c25027a4ae50630d2af94e86403f54492cc97db9fd880f97c5842c299b7ed7`
- `telepathy_sure.py` `fdebeed84ba06eea443bc63f27c674e2ac5cecc3e976b1ae37e99c872c85efc0`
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
