# PREREG: telepathy v1, what. "The what?": a receiver that asks for the one word it did not get

status: frozen 2026-12-28 (UTC), before any talk of this kind was run on a test model. What was seen is listed under "what was seen before
this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container, numpy only. Nothing is read anew and nothing is
downloaded: every array was committed for an earlier study. Outside reruns: 0.

## why

Somebody who mishears a sentence does not have it all said again. They ask "the what followed the reporter?" and get one word. To do
that they have to know which word they missed. In `PREREG_telepathy_v1_ask_2026_12_28.md` a receiver asks to have it all said another way,
always the same thing, and it needs several strangers to be sure. Here **two strangers talk by themselves, and the receiver asks for
a word of its own choosing**.

## what the receiver gets

One new sentence from one stranger whose list it has claimed in `run_sure.py`, as distances. The list is the one worked out there: 576
sentences of the stranger's that nobody explained, with nothing in common with the receiver's own. Then, for each noun it asks for, that
one word from the same stranger, by itself, as distances to the stranger's other words. That is a word as the vocabulary study read it from
the model, not something made up here. The receiver makes of it whatever its own dictionary says, right or wrong.

## the method (`telepathy_what.py`, locked)

1. The receiver takes the best reading of the sentence. For who and for whom it looks how far the next best reading lies that has
   another noun there.
2. If that is less than 8 for one of them, it asks for the noun it doubts most, takes the word it gets as settled, and reads the
   sentence again with it. That can also settle the other noun. If not, it asks for that one too.
3. Who did it, to whom, the verb and the voice it has from the sentence alone. It never gets to ask for those.

## the test

One talk for every list claimed by the sealed run of `run_sure.py`: **gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and
mamba-1.4b**, 30 ordered pairs, two deals. In each talk the 192 new events are each said once, in a voice drawn at random. An event is
**whole** if who, whom, the verb and the voice are all right, each noun out of 5,175 words.

Two things to hold it against, on the same sentences:

- **as many words, said at random**: any noun of any event, without being asked for. What is above that comes from knowing what to ask.
- **another sentence**: the same questions and the right words, with the sentence of another event. What is left then the words did alone.

```gates
{"gates": {"G_talks": {"metric": "result.talks", "op": ">=", "value": 5, "power_basis": "60 lists", "metric_means": "number of lists that are claimed, and so of talks"},
           "G_whole": {"metric": "result.whole.in_the_end", "op": ">=", "value": 0.6, "power_basis": "192 events in every talk", "metric_means": "share of the events that come out whole in the end, each noun out of 5,175 words, from one stranger alone; mean over the talks"},
           "G_words": {"metric": "result.words_an_event", "op": "<=", "value": 1.6, "power_basis": "192 events in every talk; there are two nouns in each", "metric_means": "how many words it asked for, an event; mean over the talks"},
           "G_knows_what": {"metric": "result.whole.asking_over_random", "op": ">=", "value": 0.08, "power_basis": "the same events, with as many words said at random in each talk", "metric_means": "how many more events come out whole than when the same number of words is said without being asked for"},
           "G_the_sentence": {"metric": "result.whole.after_another_sentence", "op": "<=", "value": 0.1, "power_basis": "the same events, with the right words and the sentence of another event", "metric_means": "share of the events that come out whole when the words are right and the sentence belongs to another event"}},
 "outcomes": [{"when": {"G_talks": false}, "verdict": "INVALID__nobody_to_talk_to"},
              {"when": {"G_talks": true, "G_whole": true, "G_words": true, "G_knows_what": true, "G_the_sentence": true}, "verdict": "WHAT__it_knows_what_it_missed__and_has_it_when_told"},
              {"when": {"G_whole": true, "G_the_sentence": true}, "verdict": "WHAT__the_words_help__it_asks_too_much_or_no_better_than_at_random"},
              {"when": {}, "verdict": "WHAT__not_yet"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

Every talk by itself; how many words it asked for in how many events, and how many of those came out whole; how often it understood
the single words.

## what each row would and would not license

- **it_knows_what_it_missed**: with small models and simple sentences, a receiver that understands a stranger's list in part can tell which word of a
  new sentence it did not get, and with that word has the sentence. It does **not** license that a question is put in words, that it would
  do this in free talk, or that a sentence is needed to pass two words on.
- **the_words_help**: more comes through, and not for knowing what to ask, or not as much as was asked for.
- **not_yet**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_talks | 0.97 | 15 to 28 |
| G_whole | 0.85 | 0.6 to 0.85 |
| G_words | 0.85 | 1.3 to 1.6 |
| G_knows_what | 0.85 | 0.08 to 0.2 |
| G_the_sentence | 0.97 | 0.01 to 0.05 |
| the top row | 0.65 |  |

## what was seen before this seal

- **These models, these messages and these words have been used before**, sentences and words apart from each other. The vocabulary study found the word that a
  stranger says by itself 0.953 of the time, out of the same 5,175. So the words are expected to come through, and the question is about
  the rest.
- **`run_sure.py` was started at 00:16:04Z, as its own plan has it, and had worked out 13 of its 66 lists at this seal.** It prints the
  name of each list and nothing else until the end. No result of it has been seen, and neither has any of `run_ask.py`.
- **No talk of this kind has been run on a test model.**
- The method was tried on the older six. The line of 8 was chosen on four pairs of the first practice deal beside 4, 16 and 32, with the labels in view. More
  comes out whole with a higher line, and more words are asked for. All 26 claimed lists of both practice deals were then run once:

| | rehearsal, 26 talks of 192 events |
|---|---|
| events whole: at first, in the end | 0.128, 0.786 |
| words asked for, an event | 1.43 |
| events whole with as many words said at random | 0.620 |
| events whole with the right words and another sentence | 0.021 |
| whole where it asked for nothing, for one word | 153 of 367, 1,577 of 2,117 |

## known limits, written before the run

- **Two words said by themselves would give both nouns.** What the sentence adds is who did it to whom, by what verb, and part of the
  nouns for nothing. The gain is counted in words that need not be said.
- The question itself does not cross as a thought. The receiver points at who or at whom, and the stranger knows what that means.
- It asks for nouns only. Where it has the verb or the voice wrong it does not find out.
- Only lists that it claims are talked about, so the strangers it understands least are not in this.
- All the limits of the study it goes on from: the 288 anchor words in common, one form of sentence, small models, one lab, and a
  table of distances for a channel.

## rules for the run

One run of `python papers/mind-instrument/telepathy-v1/run_what.py`, unmodified, after `run_sure.py` has written its receipt, and after this plan and
its seal line are on the remote, writes `receipt_what.json`. A run that crashes is rerun whole; every draw is seeded. If the controls of
`run_sure.py` fail this study is not run. The receipt is committed whatever it says. Any change to a locked file, a bar, a seed or
the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_what.py` `04ea809fc59295d08598eb509d5efcfd5db143099510946661a87b7abbb7edce`
- `telepathy_what.py` `d3e8a271323e61a1505ad37c90dc15ff814f0b6ce9ed1704df267e5cd3c1a7b7`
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
