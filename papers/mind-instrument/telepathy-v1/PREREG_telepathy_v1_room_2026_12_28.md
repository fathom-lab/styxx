# PREREG: telepathy v1, room. Models that say back what they heard, and mend what they had misunderstood

status: frozen 2026-12-28 (UTC), before any of this was worked out for a test model. What was seen is listed under "what was seen before
this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container, numpy only. Nothing is read anew and nothing is
downloaded: it goes on from what `run_sure.py` and `run_what.py` stored. Outside reruns: 0.

## why

In `RESULT_telepathy_v1_what_2026_12_28.md` a receiver asks for the nouns it did not get, and what is left wrong most often is the verb. On
the older models the reason is plain, and it is not that the verb is hard to hear. **A receiver that has a stranger's verb wrong has it
wrong every time.** Whenever that one says "reached" it hears "passed", and whenever it says "passed" it hears "reached". It has misunderstood
the word. It has no doubt about it, so it does not ask, and to hear more sentences does not help.

People find such things out in company. Somebody says a thing, the others say back what they took it for, and the odd one out notices.

## what the receiver gets

All the models of a deal are in one room and hold a round of talk. Each one says each of its 16 verbs, in one new sentence. Each of
the others answers with a new sentence of its own that has the verb it took the first one for. Everybody listens. The sentences are the
384 messages of the earlier studies, as each model has them, and what a listener takes each for is what it took it for in `run_sure.py`,
where it was the only one listening.

A listener uses nothing but what it heard itself, which answer belongs to which sentence, and which verbs it said itself. Nobody is
told a verb, and nobody is told that it was wrong. Two models of one family do not hear each other in these studies, nor here.

## the method (`telepathy_room.py`, locked)

1. For a listener every verb of every speaker is a point, by what it takes that verb for. Two points are tied each time that the one was
   the answer to the other.
2. The ties are settled for all of them at once (the leading 16 eigenvectors of the table of ties), with the listener's own verbs held
   fixed. Each verb of a stranger is then put with one of its own, one to one, the best first.
3. From then on it takes that verb of that stranger for this one.

## the test

**gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b** in one room, for each of the two deals of `run_sure.py`: 30 ordered
pairs, 60 lists. 20 rounds are held, each anew and each with other sentences, and the figures are means over them. The gates are read on
the lists that `run_sure.py` claimed, as in `what`. All six are in the room, those too that nobody claims to understand.

- **verbs right**: share of the 384 messages of a stranger whose verb the listener has right.
- **a verb is misunderstood** if the listener most often takes it for another one. It is mended if it takes it for the right one after the round.
- **whole**: the events of the talks in `what`, as they came out in the end there, with the verb put right or wrong by the round.
- **the control**: the same rounds, with the answers of each listener dealt among the 16 sentences at random.

```gates
{"gates": {"G_ctrl": {"metric": "result.verbs.claimed.after_dealt_answers", "op": "<=", "value": 0.15, "power_basis": "the same lists and rounds, answers dealt at random; one in 16 is 0.063", "metric_means": "share of the verbs heard right after rounds whose answers belong to other sentences"},
           "G_mended": {"metric": "result.misunderstood.mended", "op": ">=", "value": 0.6, "power_basis": "every misunderstood verb of the claimed lists, 20 rounds", "metric_means": "share of the misunderstood verbs that are taken for the right one after a round"},
           "G_right": {"metric": "result.verbs.claimed.after", "op": ">=", "value": 0.95, "power_basis": "384 messages in each claimed list, 20 rounds", "metric_means": "share of the messages whose verb is heard right after a round; mean over the claimed lists"},
           "G_no_harm": {"metric": "result.worse", "op": "<=", "value": 0.1, "power_basis": "the claimed lists", "metric_means": "share of the claimed lists in which verbs are heard right less often after a round than before, by more than 0.01"},
           "G_whole": {"metric": "result.whole.gain", "op": ">=", "value": 0.04, "power_basis": "192 events in every talk of the study before", "metric_means": "how many more events of those talks come out whole with the verbs as they are taken after a round; mean over the talks"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__mended_by_answers_that_are_none"},
              {"when": {"G_ctrl": true, "G_mended": true, "G_right": true, "G_no_harm": true, "G_whole": true}, "verdict": "ROOM__they_say_it_back__and_what_was_misunderstood_is_mended"},
              {"when": {"G_mended": true, "G_no_harm": true}, "verdict": "ROOM__most_of_it_is_mended__less_comes_of_it_than_asked"},
              {"when": {}, "verdict": "ROOM__not_yet"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

Every pair by itself, with the verbs it had misunderstood; all 60 lists together; verbs that were right and are spoilt by a round; and rooms of
two, three, four and five.

## what each row would and would not license

- **what_was_misunderstood_is_mended**: with small models and simple sentences, models that say back to each other what they heard can find out, with no label
  and by listening alone, which verbs of the others they had misunderstood, and take them right from then on. It does **not** license
  that a model does this by itself in free talk, that two are enough, or that what all of them have wrong is found.
- **less_comes_of_it_than_asked**: most of the misunderstood verbs are mended and few lists are worse, and a bar is missed.
- **not_yet**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_ctrl | 0.97 | 0.04 to 0.1 |
| G_mended | 0.75 | 0.6 to 0.95. In the test room one or two are hardly understood by anybody |
| G_right | 0.70 | 0.93 to 0.99 |
| G_no_harm | 0.75 | 0 to 0.15 |
| G_whole | 0.75 | 0.03 to 0.08. No more than 0.099 is to be had |
| the top row | 0.50 |  |

## what was seen before this seal

- **The messages of the test models have been read before, and the errors that this study goes after were counted.** `checks_after_what.json` gives them:
  341 of 3,456 events had the verb wrong in the end. That bounds what can be gained. The bar on whole events was set with that known.
- **Which verbs a test model takes for which was not looked at**, nor whether it does so every time. That was seen on the older models only.
- Nothing of this study has been worked out for a test model. It would take three seconds, so this rests on the author's word. The seal line is
  pushed before the run.
- The write-ups of the test models show single messages in which "passed" and "reached" are taken for each other.
- The method was tried on the older six, on the lists and talks of the practice runs of `sure` and `what`, where the idea was found too. In rooms of
  two it does harm there. With one member put in who is not understood by anybody and understands nobody, the others are mended nearly as well
  (0.946 of verbs right instead of 0.969). The method was not tuned. A first version put together what all six had
  heard; the second, this one, uses what one listener hears. The rehearsal, all 26 claimed lists:

| | rehearsal, 26 claimed lists of 56, 20 rounds |
|---|---|
| verbs heard right on the claimed lists: before, after | 0.881, 0.985 |
| the same on all 56 lists | 0.848, 0.968 |
| with the answers dealt at random | 0.059 |
| misunderstood verbs, and the share mended | 50, 0.895 |
| claimed lists worse after a round | 0.000 |
| events whole in the talks of `what`: before, after | 0.786, 0.877 |
| verbs right on all lists after a round of two, three, four, five, six | 0.832, 0.894, 0.925, 0.948, 0.972 (before: 0.848) |

## known limits, written before the run

- **What everybody has wrong in the same way is not found.** The room agrees on it.
- The listener is told which sentence an answer belongs to, and knows that an answer is meant to have the same verb. That is agreed beforehand.
- Everybody knows its own 16 verbs apart. They are the same 16 for all, and that each has its fellow is known too.
- The answers are picked by the program from sentences that each model has read. No model makes up what to say.
- Only verbs are mended. There are 16 of them and thousands of nouns.
- The sentences of a round are among the 384 on which the verbs are then counted, 16 of them for each speaker and up to 80 more in its answers.
- What a listener heard comes from stored readings, each made as a message from one stranger.
- All the limits of the studies it goes on from: the 288 anchor words in common, one form of sentence, small models, one lab, and a table
  of distances for a channel. The two deals are not two independent tries.

## rules for the run

One run of `python papers/mind-instrument/telepathy-v1/run_room.py`, unmodified, after this plan and its seal line are on the remote, writes
`receipt_room.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it says. Any change to
a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_room.py` `529b0b3f71c4780fb549fae42a822f0f60857e97619c3e5724904d9f5ab96247`
- `telepathy_room.py` `a04f6da017db31c949ff5d70528f14dc207c059f84e9009a25fea42a81ae2c32`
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
