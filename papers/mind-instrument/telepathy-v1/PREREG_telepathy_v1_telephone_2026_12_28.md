# PREREG: telepathy v1, telephone. Six strangers in a circle, and whether what the first one meant comes home

status: frozen 2026-12-28 (UTC), before any model has read a sentence of this game. What was seen is listed under "what was seen before
this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container with no models. The game is played on the lab's laptop, which has the
models and a GPU, once its owner says so. Nothing is downloaded. Outside reruns: 0.

## why

In the studies so far a message goes one step: one model says it, another understands it or does not. And what is said was read
before the study, so an answer could only be picked from sentences that were there. Children play a game that asks for more. One
whispers something, the next one passes on what it understood, and at the end everybody laughs at what came out. **Here six models
play it, and each has to understand a stranger and say it again in a sentence that it has never read.** What comes home cannot be a
copy. Only what was understood gets through.

## what a listener gets

A new sentence of one stranger, as the distances from the speaker's state for it to the speaker's list, as in every study since `once`. The speaker's own
network has just read that sentence for the first time. The listener may ask for a noun it did not get, as in `what`, and gets that one word.
It takes the stranger's verbs as it does since `room`. Then it has understood something, right or wrong, and says that to the next one.

What a listener knows of a speaker is what the sealed runs of `run_sure.py` and `run_room.py` had found, with no sentence explained and none in common.
It is packed in `telephone_listeners.npz` (24 listeners). Nothing is learned during the game.

## the game (`telepathy_telephone.py`, `run_telephone.py`, locked)

- **gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b** sit in a circle. There are two circles for each of the two deals of `run_sure.py`, dealt at
  random, with no two neighbours in common. All six play, those too that nobody claimed to understand.
- From every seat of every circle 32 messages set out, 768 in all: **384 of known nouns**, the 96 of the earlier messages in pairs that have never been in a
  sentence, and **384 of any nouns** of the 5,175 words. The verbs are dealt evenly.
- At each of six steps the speaker says what it understood, as active or as passive as a coin falls, in the four wordings of the earlier studies. After the sixth
  it is back with the one who began.
- The game is played in two ways over the same first sentences: **asks**, with the line of doubt of `what` (8), and **careful**, with twice that line (16),
  which asks for more words.

A message is **right** at a step if who, whom and the verb are those it set out with. The voice is not counted, because each speaker chooses its own.
It is **home** if it is right after the sixth step.

## the control

- The models are the same: 12 sentences of the earlier studies are read again each time a model is opened, and the lowest cosine to the
  stored states has to be 0.999 or more.
- Every hearing is worked out again on another machine from the stored states, and 0.98 of them have to come out the same. (They are stored
  at one byte a value.)
- What was told at each step is what was heard at the step before.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1, "power_basis": "six models, every step", "metric_means": "the models, the files and the hearings are what they should be"},
           "G_home": {"metric": "result.asks.known.home", "op": ">=", "value": 0.2, "power_basis": "384 messages from 24 seats", "metric_means": "share of the messages of known nouns that are as they began after six steps, asking with the line of 8"},
           "G_careful": {"metric": "result.careful.known.home", "op": ">=", "value": 0.5, "power_basis": "384 messages from 24 seats", "metric_means": "the same, asking with the line of 16"},
           "G_proof": {"metric": "result.careful.known.proof", "op": ">=", "value": 0.95, "power_basis": "the messages that came home, about half of 384 or more", "metric_means": "of the messages that came home, share that every one of the six had understood right"},
           "G_wear": {"metric": "result.asks.known.wear", "op": "<=", "value": 0.05, "power_basis": "384 messages at the first step, and those still right at each later one", "metric_means": "how much less often a message that is still right is understood at the later steps than at the first; mean of the later five"},
           "G_sentence": {"metric": "result.words_with_another_sentence", "op": "<=", "value": 0.1, "power_basis": "768 messages at the first step", "metric_means": "share right after one step with the right words and the sentence of another message, asking with the line of 16"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__not_the_game_that_was_planned"},
              {"when": {"G_ctrl": true, "G_home": true, "G_careful": true, "G_proof": true, "G_wear": true, "G_sentence": true}, "verdict": "TELEPHONE__it_comes_home__and_that_is_proof_that_all_had_it"},
              {"when": {"G_home": true, "G_sentence": true}, "verdict": "TELEPHONE__some_comes_home__it_wears_out_or_is_no_proof"},
              {"when": {}, "verdict": "TELEPHONE__not_yet"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate. The gates are read on the known
nouns.

## reported, gating nothing

The messages of any nouns; how many are right after each step; every circle from every seat; what goes wrong first, the nouns or the verb; and
what came out in the end of messages that went wrong, the first ten of each way in the order of the game.

## what each row would and would not license

- **it_comes_home**: with small models and simple sentences, what one model meant can pass through five strangers, each of which understands it and
  says it anew, and come back as it was, and one who gets its own message back can take it that all of them had it. It does **not** license that they
  choose what to talk about, that the sentence is made up by the models themselves, or that longer messages would come through.
- **it_wears_out**: some come home, and a bar is missed.
- **not_yet**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the game

| gate | chance it holds | what the author expects |
|---|---|---|
| G_ctrl | 0.92 | lowest cosine above 0.9995 |
| G_home | 0.75 | 0.2 to 0.45 |
| G_careful | 0.75 | 0.45 to 0.8 |
| G_proof | 0.75 | 0.94 to 0.99 |
| G_wear | 0.80 | -0.03 to 0.05. The sentences told on are of known nouns, and no harder than the first |
| G_sentence | 0.90 | 0.03 to 0.08 |
| the top row | 0.45 |  |

## what was seen before this seal

- **Every single step of this game has been studied before on these models**, with stored sentences: how a stranger's list is worked out, how a sentence of it is
  heard, how a word is asked for, how verbs are put right. In `room`, whole events in the talks on claimed lists came to 0.905 with the line of 8.
- No step between two test models that was not claimed has been scored with questions, and no two steps in a row have been scored for any test model.
- **No model has read a sentence of this game.** The machine this was written on has no models.
- The rehearsal is on the older six, from states that they read for earlier studies. There a message can be told on only while it is right, because
  nobody has read the sentences that a mistake leads to. So it says how many come home and nothing of what becomes of the others:

| | asks | careful |
|---|---|---|
| messages (each of 192 events many times over) | 768 | 768 |
| right after each of the six steps | 0.848, 0.746, 0.647, 0.546, 0.460, 0.400 | 0.945, 0.905, 0.857, 0.820, 0.781, 0.756 |
| of those still right, understood at each step | 0.848, 0.880, 0.867, 0.843, 0.843, 0.870 | 0.945, 0.957, 0.947, 0.957, 0.952, 0.968 |
| words asked for at a step | 1.49 | 1.81 |
| right with the sentence of another message, one step | | 0.050 |

- The path from the game to the receipt was tried with a made-up model, whose states for new sentences are noise, cut off once and started again. With that,
  between 0.06 and 0.13 of a few dozen messages were right in the end: **the nouns pass as words, and the verb and who did it can fall right by luck.**
- The bars were set from the rehearsal, well below it, because the test models have been the harder six in every study.

## known limits, written before the game

- **Words cross by themselves.** A listener that asks for both nouns has both nouns. What it must understand is who did what to whom, and by which verb. The
  careful way asks for nearly two words a sentence. The way that asks less is there for that reason.
- What a model understood is put in the fixed form of sentence by the program. No model makes up a wording.
- The questions do not cross as thoughts, and which sentence answers which is agreed beforehand.
- All the limits of the studies it goes on from: the 288 anchor words in common, one form of sentence, 16 verbs, small models, one lab, and a
  table of distances for a channel.
- The circles share models and listeners, so the 768 messages are not 768 independent tries.

## rules for the game

One run of `python papers/mind-instrument/telepathy-v1/run_telephone.py --out DIR`, unmodified, on the laptop, after this plan and its seal line are on the remote and
after the laptop's owner has said yes to it. `--check` may be run before it and reads one sentence of nouns that are in no set. A game that is cut short is started
again with the same DIR and goes on from the states it has kept; every draw is seeded. If a model does not open there is no game: none is
replaced. `telephone_told.npz` and `telephone_meta.json` are committed as they are, and then
`python papers/mind-instrument/telepathy-v1/run_telephone.py --score` is run once and writes `receipt_telephone.json`, which is committed whatever it says. Any
change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_telephone.py` `9255888ca1ee0b0ffc4b01c70faca2bda96dcff9e637e438a2735bee6dcc7a31`
- `telepathy_telephone.py` `f0173ceada2327ef5524e23bc8ff70922f95b83282b34d1a19ec4cf3e4852fe4`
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
- `telephone_listeners.npz` `4e4b22fea78b40cff1473395c8c1f091f7fc2122067294682fbe85c81d409b17`
