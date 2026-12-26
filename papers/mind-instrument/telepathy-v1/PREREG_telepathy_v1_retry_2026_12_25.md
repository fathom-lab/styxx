# PREREG: telepathy v1, a receiver that knows when it has understood. Whole scenes of three nouns, nothing explained: does it work out another model's scenes, and does it say so, rightly, when it has not?

status: frozen 2026-12-26 (UTC), before the method was run on any pair of the six test models, and before any list of scenes
was matched for them by any method. What was seen is listed under "what was seen before this seal". Every file the study runs
is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container, numpy only. Nothing is read anew and nothing is
downloaded: every array was committed for an earlier study. Outside reruns: 0.

## why

The study before this one (`RESULT_telepathy_v1_unexplained_2026_12_25.md`) took the key away: nobody tells the receiver what any
of the sender's sentences say. It passed, and it had a hole. With half of the sentences in common, four pairs of thirty locked
on to the wrong thing, read nothing right, **and had no way of knowing**. A reader that is wrong without knowing it is of little
use. So here the receiver has to do one thing more: say whether it has understood.

And it has to do it on longer sentences: "the painter pushed the bottle near the temple today". Three nouns and a verb.

## what the receiver gets

As in that study: distances only, no label for any of the sender's scenes, and no word on which of them it has read too. What it
has of its own is its states for its own words and for its own list, and what the scenes on its own list say.

## the lists, cut from the scenes study's 3,072 shared scenes, 1,536 on each side

| name | in common |
|---|---|
| `same` | all 1,536, in another order |
| `half` | 768 |
| `quarter` | 384 |
| `none` | 0: here the only right answer is that it has not understood |

The receiver is never told which of the four it is in.

## the method (`telepathy_retry.py`, locked)

1. Up to twelve **attempts** at matching the sender's scenes with its own, by the study before's method, each with settings drawn
   beforehand.
2. For each, its **sense**: on the 300 surest guesses, how much of the sender's states the guessed nouns explain where the fit has
   not seen them. The attempt with the most sense is kept.
3. **Understood, or not**: if the two attempts with the most sense pair at least 0.6 of the scenes alike, it has understood, and
   it stops trying (after three attempts at the earliest). If that has not happened after twelve, it says that it has not
   understood, and reads nothing.
4. Where it has understood it teaches itself on, as in the study before, and `telepathy_scene.py`, unchanged, reads the messages.

None of this uses a true label. A silent receiver is scored as having read nothing.

## the test

**gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b**, 30 ordered pairs of two families on four lists:
120 cells. At least 5 models must be there. The messages are the scenes study's 192 new scenes of 96 nouns that are in no shared
scene, each noun out of 5,175 words. `whole` is the share with all three nouns in their places and the verb right.

A receiver is **right about itself** in a cell if it says "understood" and has found at least half of the common scenes, or says
"not understood" and has not. A receiver that hears five senders listens to those it says it has understood, and to no other.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1, "power_basis": "6 senders, the same list, with the receiver's anchors dealt at random", "metric_means": "1 if none of the six receivers with randomly dealt anchors says that it has understood; the inputs' own controls have to hold before anything is run"},
           "G_self": {"metric": "result.right_about_itself", "op": ">=", "value": 0.9, "power_basis": "120 cells: 30 ordered pairs on four lists", "metric_means": "share of cells where the receiver is right about itself: it says understood and has found at least half of the common scenes, or says not understood and has not"},
           "G_claims": {"metric": "result.claimed_and_wrong", "op": "<=", "value": 2, "power_basis": "the same 120 cells, 30 of them with nothing in common", "metric_means": "number of cells where it says that it has understood and has found less than half of the common scenes, or there are none"},
           "G_same": {"metric": "result.same.understood", "op": ">=", "value": 0.8, "power_basis": "30 ordered pairs of 1,536 scenes each", "metric_means": "same list: share of pairs where the receiver says that it has understood"},
           "G_scene": {"metric": "result.same.read.whole", "op": ">=", "value": 0.08, "power_basis": "30 ordered pairs of 192 scenes each, silence counted as nothing read", "metric_means": "same list, nothing explained: mean share of new scenes with all three nouns in their places and the verb right, each noun out of 5,175 words"},
           "G_unread": {"metric": "result.half.never_read_right", "op": ">=", "value": 0.25, "power_basis": "up to 30 ordered pairs of 768 scenes each, those it says it has understood", "metric_means": "half in common: of the sender's scenes the receiver has never read, the mean share it labels wholly right, three nouns out of 192 and the verb"},
           "G_chorus": {"metric": "result.same.chorus.whole", "op": ">=", "value": 0.4, "power_basis": "6 receivers of 192 scenes, each hearing the other fresh models it has understood", "metric_means": "same list, nothing explained by any: mean share of new scenes wholly right"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__controls"},
              {"when": {"G_self": true, "G_claims": true, "G_same": true, "G_scene": true, "G_unread": true, "G_chorus": true}, "verdict": "RETRY__knows_when_it_has_understood__and_whole_scenes_cross_unexplained"},
              {"when": {"G_self": true, "G_claims": true}, "verdict": "RETRY__knows_when_it_has_understood__but_reads_little"},
              {"when": {"G_same": true, "G_scene": true}, "verdict": "RETRY__whole_scenes_cross_unexplained__but_it_does_not_know"},
              {"when": {}, "verdict": "RETRY__neither"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

How far the two best attempts agreed in every cell; how many attempts it took; what the first attempt alone would have found;
the share of cells understood in each list; the quarter list; the lowest pairs; the readings when told.

## what each row would and would not license

- **knows_when_it_has_understood**: on these lists the receiver's word on itself can be trusted, both ways, and with it whole
  scenes cross with nothing explained. It does **not** license two models with nothing in common, or that it knows whether a
  single reading is right: it speaks of the whole list, not of a message.
- **knows__but_reads_little**: its word can be trusted, and the scenes themselves come through less than the bars.
- **whole_scenes_cross__but_it_does_not_know**: the scenes cross and its word on itself cannot be trusted.
- **neither**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_self | 0.80 | 0.92 to 1.0. Qwen3-0.6B is where it may go wrong |
| G_claims | 0.85 | 0 or 1 |
| G_same | 0.85 | 0.85 to 1.0 |
| G_scene | 0.75 | 0.08 to 0.2: two of the six barely hold a scene by themselves |
| G_unread | 0.75 | 0.25 to 0.55 |
| G_chorus | 0.80 | 0.45 to 0.7 |
| the top row | 0.50 | |

## what was seen before this seal

- **The 192 messages and these pairs have been scored before with the key**: 0.239 whole from one sender, 0.783 from five
  (`receipt_scenes.json`), with gemma-3-1b and Qwen3-0.6B barely able to send a scene. The bars for reading are set from that.
- **On the test models the study before saw how well two-noun lists match, never a list of scenes.** That Qwen3-0.6B is the hard
  one there is known.
- The idea, the settings' ranges and the bar of 0.6 come from tries on the older six models, first on two-noun lists, then on
  scenes. In those tries two attempts agreed at 0.74 or more wherever the match was good and at 0.47 or less with nothing in
  common.
- The rehearsal on all 28 pairs of the older six, with the locked files (`practice_retry.json`):

| list | says it has understood | nothing explained, whole | told, whole | never read, labelled right (where understood) | several senders, nothing explained |
|---|---|---|---|---|---|
| `same` | 1.000 | 0.143 | 0.147 |  | 0.561 |
| `half` | 0.821 | 0.099 | 0.152 | 0.518 | 0.351 |
| `quarter` | 0.679 | 0.017 | 0.133 | 0.178 | 0.052 |
| `none` | 0.000 | | | | |

  It was right about itself in 111 of 112 cells. It never claimed to have understood where it had not. Once it stayed silent
  though it had. The two best attempts agreed at 0.541 or more where the match was right and at 0.495 or less where it was not, which
  is closer than the tries before had shown. A first rehearsal was stopped after a few cells: with the same list on both sides
  the receiver threw away a third of its right pairings, and the rule on near misses was added for that.

## known limits, written before the run

- One form of sentence, 16 verbs that both sides know, common English nouns, small open models, one laptop's extraction, one lab.
- The lists are cut from one list of the lab's, so scenes not in common are still about the same 192 nouns.
- "Understood" is a word for two attempts agreeing. Two attempts could agree on the same wrong answer. The study counts how often.
- What crosses is a table of distances, and the second model names the scene and does not act on it.

## rules for the run

One run of `python papers/mind-instrument/telepathy-v1/run_retry.py`, unmodified, after this plan's seal is pushed, writes
`receipt_retry.json`. A run that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it says. Any
change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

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
