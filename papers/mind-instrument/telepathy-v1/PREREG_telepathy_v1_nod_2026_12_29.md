# PREREG: telepathy v1, nod. A message goes from every stranger to every other one, each speaker finds out whether it was understood, and what does not get through goes round by way of somebody else

One lab. Written by an AI agent working for the lab, on a cloud container with no models. The game is played on the lab's laptop, which has the
models and a GPU, once its owner says so. Nothing is downloaded. Outside reruns: 0.

## why

In `telephone` a message went round a circle of six. 0.365 of the messages were still right with few questions, 0.708 with many. Each stranger cost about as much
as the one before, and nobody on the way knew that anything had gone wrong. On a longer road nothing would be left. People do not talk like that.
**Who has been told something says it back, who has told it nods, and who cannot get through to somebody asks a friend to tell them.**

## what is new

- **The nod.** The listener says what it understood in a sentence of its own, which it has never read before. The speaker hears that as it would hear any
  stranger, and holds it against what it meant. The same: it nods. Not the same: it tells the message again in the other voice, and the listener hears both
  tellings together and asks for both nouns. That is all: two tries, and a yes or none.
- **Going round.** With no nod the speaker tells somebody else, and that one, once it has its nod, tells the listener. If that one gets no nod
  either, the next friend is asked. If nobody gets through, the listener keeps what it understood last, and the message goes on without a nod.

## the game (`telepathy_nod.py`, `run_nod.py`, locked)

- **gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b.** A message sets out from one of them and is handed on until **every one of the six has told it
  to every other one**: 30 times, and then it is back with the one who began. There are 12 such roads, from every seat in each of the two deals of `run_sure.py`, each drawn at random.
- On each road 32 messages set out, 384 in all: **192 of known nouns**, the 96 of the earlier messages, in pairs that have never been in a
  sentence, those of `telephone` included, and **192 of any nouns** of the 5,175 words. The verbs are dealt evenly.
- Every message goes the same road in four ways:
  - `asks`: told once, no nod. The listener asks for a noun it doubts (line 8). This is the first way of `telephone`. A message that is wrong is
    lost here and goes no further, which spares the laptop much reading. (In `telephone` 1 of 384 came right again by luck.)
  - `twice`: told in both voices, both nouns asked for, no nod. **This is what the nod is held against**: all that a listener ever gets in
    the way below, given to it each time, with nobody checking.
  - `nod`: with the nod, and nobody goes round.
  - `round`: with the nod, and going round.
- A message is **right** at a step if who, whom and the verb are those it set out with, and **home** if it is right after the last step.

What a listener knows of a speaker is what the sealed runs of `run_sure.py` and `run_room.py` had found, with no sentence explained and none in common, both ways
for every pair (`nod_listeners.npz`, 60 listeners). The verbs are as most of the twenty rounds of `run_room.py` left them, where `telephone` took the first
round. Nothing is learned during the game.

## the control

- The models are the same: 12 sentences of the earlier studies are read again each time a model is opened, and the lowest cosine to the
  stored states has to be 0.999 or more.
- Every step is played again on another machine from the stored states, nod and going round and all, and 0.98 of them have to come out the same. (The
  states are stored at one byte a value.)
- **A nod has to mean something**: at the first step the speaker hears the listener say back another message, with the right words if it asks.
  It should not nod to that.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1, "power_basis": "six models, every step", "metric_means": "the models, the files and the steps are what they should be"},
           "G_home": {"metric": "result.known.round.home", "op": ">=", "value": 0.7, "power_basis": "192 messages, 12 roads", "metric_means": "share of the messages of known nouns that are as they began after every one has told every other one, with the nod and going round"},
           "G_gain": {"metric": "result.known.round_over_twice", "op": ">=", "value": 0.15, "power_basis": "192 messages, 12 roads, the same ones both ways", "metric_means": "how many more come home than with everything told twice and nobody checking"},
           "G_nodded": {"metric": "result.known.round.nodded_all_the_way", "op": ">=", "value": 0.75, "power_basis": "192 messages, 12 roads", "metric_means": "share of the messages that got a nod at every step"},
           "G_known": {"metric": "result.known.round.home_if_nodded_all_the_way", "op": ">=", "value": 0.9, "power_basis": "the messages that got a nod at every step, about 150 or more", "metric_means": "share of those that are home"},
           "G_nod": {"metric": "result.nods_to_another_message", "op": "<=", "value": 0.05, "power_basis": "384 messages at the first step", "metric_means": "share nodded to when another message is said back"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__not_the_game_that_was_planned"},
              {"when": {"G_ctrl": true, "G_home": true, "G_gain": true, "G_nodded": true, "G_known": true, "G_nod": true}, "verdict": "NOD__it_gets_through__and_they_know"},
              {"when": {"G_home": true, "G_gain": true, "G_nod": true}, "verdict": "NOD__going_round_gets_it_through"},
              {"when": {}, "verdict": "NOD__not_yet"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate. The gates are read on the known
nouns.

## reported, gating nothing

The messages of any nouns; how many are right after each step, each way; `nod` without going round; how many of the messages that missed a nod came
home all the same; the words asked for; how often it goes round; both deals. After the score, not gated: everything counted again by separate code, and the first ten messages
of `round` that went wrong, in the order of the game, with what became of them.

## what each row would and would not license

- **it_gets_through_and_they_know**: with small models and simple sentences, strangers who check on each other and help each other can pass a message
  from each to every other and get it back as it was, where one that is only handed on is lost, and they know of nearly every message whether it got through. It
  does **not** license that the nod is a thought, that the models chose to help, or that longer messages would come through.
- **going_round_gets_it_through**: it comes home more often than with everything told twice, and one of the two bars on the nods is missed.
- **not_yet**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the game

| gate | chance it holds | what the author expects |
|---|---|---|
| G_ctrl | 0.93 | lowest cosine above 0.9999, 0.99 played again the same |
| G_home | 0.80 | 0.7 to 0.95 |
| G_gain | 0.85 | 0.2 to 0.45 |
| G_nodded | 0.80 | 0.8 to 0.98 |
| G_known | 0.70 | 0.88 to 0.98. A nod is wrong when two take a word for each other in the same way |
| G_nod | 0.95 | 0 to 0.02 |
| the top row | 0.50 |  |

## what was seen before this seal

- **The idea comes from the outcome of `telephone`**, on the same six models: which pairs misunderstand each other there had been seen.
- **How well the nod works was first looked at on the stored states of `telephone`**: of what the next one had understood right and told on, a speaker who
  asks for both nouns would have nodded to 0.967 (known nouns), and of what it had understood wrong to 0.016. Nobody had looked at that when `telephone` was scored.
- **The method was then chosen on the older six and on the test six**, both on sentences that they read for earlier studies. How many times it is told, and going round, were
  settled there. The figures below for the test six are from that, and not a test.
- **No model has read a sentence of this game.** The machine this was written on has no models.
- In both, a sentence that nobody has read is heard as a stored one of the same speaker, verb and voice would be. That is a stand-in and may be kinder than
  the real thing. Messages of any nouns could not be tried at all:

| | asks | twice | nod | round |
|---|---|---|---|---|
| older six, home after 28 steps, of 384 | 0.034 | 0.701 | 0.716 | 0.932 |
| older six, a nod at every step | | | 0.651 | 0.992 |
| older six, home if so | | | 1.000 | 0.940 |
| test six, home after 30 steps, of 384 | 0.047 | 0.586 | 0.620 | 0.948 |
| test six, a nod at every step | | | 0.523 | 0.979 |
| test six, home if so | | | 1.000 | 0.968 |
| words asked for at a step, test six | 1.56 | 2.00 | 3.96 | 4.58 |

- On the stored sentences of the test six a speaker who hears another message said back, with the right words, nodded in 0 of 369 cases where the verbs differ. In the
  game they always do.
- The path from the game to the receipt was tried with a made-up model, cut off once and started again, **and scored with the table above**. The table of `telephone` had
  not been tried so, and could not read its receipt.
- The bars were set below the rehearsals, because sentences that nobody has read may be harder.

## known limits, written before the game

- **A noun that is asked for crosses by itself**, as the place it has among the speaker's own words, and the listener's dictionary makes a word of it. One
  word at a time is far easier than a sentence. What cannot be asked for is the verb, and who did it to whom.
- **The nod is one bit that is agreed on beforehand** and does not cross as a thought. So is who turns to whom, and that a sentence answers another.
- Going round costs time: every step takes more tellings and more words. `twice` gets both tellings and both nouns, but nobody says anything back to it, and it goes nowhere else.
- A speaker who has a word of the listener wrong in the same way as the listener has it wrong nods to a mistake.
- What a model understood is put in the fixed form of sentence by the program. No model makes up a wording, and none decides to ask a friend: the rule does.
- All the limits of the studies it goes on from: the 288 anchor words in common, one form of sentence, 16 verbs, small models, one lab, and a
  table of distances for a channel.
- The roads share models and listeners, so the 384 messages are not 384 independent tries.

## rules for the game

One run of `python papers/mind-instrument/telepathy-v1/run_nod.py --out DIR`, unmodified, on the laptop, after this plan and its seal line are on the remote and
after the laptop's owner has said yes to it. `--check` may be run before it and reads one sentence of nouns that are in no set. A game that is cut short is started
again with the same DIR and goes on from the states it has kept; every draw is seeded. If a model does not open there is no game: none is
replaced. `nod_told.npz` and `nod_meta.json` are committed as they are, and then
`python papers/mind-instrument/telepathy-v1/run_nod.py --score` is run once and writes `receipt_nod.json`, which is committed whatever it says. Any
change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_nod.py` `1291e733f00dbdf80451917c3fae63e6fc265c160b3a306b622778465806e52a`
- `telepathy_nod.py` `02dae297687648691f0e19d960591772190627d177b662febdc3731a4a477462`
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
- `nod_listeners.npz` `4b2afe106be3c7c32c09e97825bae55bde1f659ff12b513a87e705ad1aa89934`
