# PREREG: telepathy v1, sure. Can a receiver tell how well it understands each stranger, and be sure only when it should be?

status: frozen 2026-12-28 (UTC), before the new rules were run on any reading of the six test models. What was seen is listed under
"what was seen before this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container, numpy only. Nothing is read anew and nothing is
downloaded: every array was committed for an earlier study. Outside reruns: 0.

## why

`RESULT_telepathy_v1_trust_2026_12_27.md` was a partial miss. When the receiver said that it had understood a stranger's list it was right 17
times of 17. But of the new messages it was sure of 0.265 were wrong, against a line of 0.2, and it said nothing of 15 lists that it had
right. It judged every stranger by itself. This study goes after both. **The line that was missed is asked for again, unchanged.**

## what the receiver gets

What it got there and nothing more. The sender's list of 576 sentences as distances, its own list of the other 191 events, the sender's words as
distances, and what its own sentences say. No sentence or event is on both lists, none is told twice, and nothing of the sender's
is explained. As there, several strangers send the same 384 new messages. The lists are dealt anew, twice, with seeds that no
study has used, so there are **60 lists**: two deals for each of 30 ordered pairs.

## the method (`telepathy_sure.py`, locked)

Each list is worked out exactly as in the study before, by the same code. What the receiver makes of it is new: it asks the strangers about
each other. No label is used in any of this.

1. **How well it understands each stranger.** It reads the same new messages from every stranger. Two readings that are wrong are
   seldom wrong in the same way, since each noun is one of 5,175. So the share of nouns that two strangers' messages come out alike is
   about the share it has right from the one times the share it has right from the other. With five strangers there are ten such
   products for five numbers, and the numbers that fit them best are its own guess at how much it has right from each. It does
   this for the noun that stands first and for the one that stands last.
2. **Which way round.** What is known of active and passive in one list counts for all of them, by how often two strangers' messages
   come out in the same voice.
3. **Which messages to be sure of.** All of these have to hold: the strangers whose lists it claims are read together, and once
   more with each half of the anchors alone, and all three readings say the same; one of those strangers alone says the same; the
   next best reading lies at least 12 away; and each of the two nouns is heard in at least 3 other messages.

**It says "I have understood this list" if** halves of the anchors name at least 0.2 of the last nouns alike, the two that read alone name at
least 0.1 of the first nouns alike, it takes itself to have at least 0.2 of the first nouns of that stranger's new messages right, and the
voice leans by 4 or more, by all the strangers together. **It says "I am sure of this sentence"** as in the study before.

A claimed list is **wrong** if fewer than half of its nouns are right in their roles. A sentence or a message is wrong if any of its
four parts is: who, whom, the verb, the voice. All of that is as before.

## the test

**gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b**, 30 ordered pairs of two families. At least 5 models
must be there. The messages are the 384 new sentences of 96 nouns that are in no shared sentence, each noun out of 5,175 words.

Control: for each of the six senders the receiver's anchors are dealt at random. That list then stands among the four true strangers of
the same receiver, and it must not be claimed.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1, "power_basis": "6 senders, their own lists, with the receiver's anchors dealt at random", "metric_means": "1 if none of the six receivers with randomly dealt anchors claims the list, no pair of lists has an event in common and no list tells an event twice; the inputs' own controls have to hold before anything is run"},
           "G_lists": {"metric": "result.lists.false_confidence", "op": "<=", "value": 0.1, "power_basis": "the lists claimed, of 60: two deals of 30 ordered pairs", "metric_means": "false confidence on lists: of the lists it says it has understood, the share with fewer than half of the nouns right in their roles; 1 if it claims none"},
           "G_backwards": {"metric": "result.lists.claimed_backwards", "op": "<=", "value": 0, "power_basis": "the same lists", "metric_means": "number of lists it says it has understood with active and passive the wrong way round"},
           "G_claims": {"metric": "result.lists.share", "op": ">=", "value": 0.3, "power_basis": "60 lists; the study before claimed 0.283 of them", "metric_means": "share of the lists that it says it has understood"},
           "G_sentences": {"metric": "result.sentences.false_confidence", "op": "<=", "value": 0.25, "power_basis": "the sentences it vouches for in the lists it claims", "metric_means": "false confidence on sentences: of those it says it is sure of, the share with who, whom, the verb or the voice wrong; 1 if it is sure of none"},
           "G_messages": {"metric": "result.messages.false_confidence", "op": "<=", "value": 0.2, "power_basis": "the new messages it is sure of, where it has claimed two senders or more in one deal; the study before missed this same line with 0.265", "metric_means": "false confidence on new messages, each noun out of 5,175 words: of those it says it is sure of, the share with any part wrong; 1 if it is sure of none"},
           "G_speaks": {"metric": "result.messages.share", "op": ">=", "value": 0.015, "power_basis": "4,608 messages: 384 for each of 6 receivers in each of 2 deals, heard or not; the study before was sure of 102 of them, 0.022, and two thirds of that is asked for", "metric_means": "share of all the new messages that it says it is sure of"},
           "G_knows": {"metric": "result.knows_itself.off", "op": "<=", "value": 0.1, "power_basis": "60 lists, two shares each", "metric_means": "how far the shares of first and of last nouns that it takes itself to have right in each stranger's new messages lie from the shares it has right, on average; no label is used to get them"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__controls"},
              {"when": {"G_lists": true, "G_backwards": true, "G_claims": true, "G_sentences": true, "G_messages": true, "G_speaks": true, "G_knows": true}, "verdict": "SURE__its_word_holds__and_it_knows_how_well_it_understands"},
              {"when": {"G_lists": true, "G_backwards": true, "G_messages": true}, "verdict": "SURE__its_word_holds_on_lists_and_new_messages__not_every_line"},
              {"when": {"G_lists": true, "G_backwards": true}, "verdict": "SURE__on_lists_only"},
              {"when": {}, "verdict": "SURE__not_yet"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate. Where it is
never sure, its false confidence counts as 1.

## reported, gating nothing

Each list's labels, signs and claim; its own guess at how well it understands beside what is so; the lists that were right and not
claimed; what the study before would have claimed and been sure of, by its own rules, on the same readings; what each part of
the rule for messages does (`checks_after_sure.py`).

## what each row would and would not license

- **its_word_holds**: with small models and simple sentences, a receiver that hears several strangers say the same things can tell how
  well it understands each of them, and what it is sure of is wrong no more often than the receipt says. It does **not** license that it
  understands more than before, that it can do this with one stranger alone, or that it would hold where no word comes back.
- **not_every_line**: the miss of the study before is mended, and something else was missed: it claims or speaks less than was asked for,
  or knows itself less well, or its word on single sentences does not hold. The gates say which.
- **on_lists_only**: the miss of the study before is not mended.
- **not_yet**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_lists | 0.75 | 0 to 0.1. It claims more, and nearer to the line, than the study before |
| G_backwards | 0.93 | 0 |
| G_claims | 0.75 | 0.28 to 0.45 |
| G_sentences | 0.50 | 0.18 to 0.3. The lists it adds are the weaker ones, and deal 2 below read 0.259 |
| G_messages | 0.80 | 0.05 to 0.18. These six were harder than the older six last time |
| G_speaks | 0.60 | 0.01 to 0.035 |
| G_knows | 0.85 | 0.04 to 0.1 |
| the top row | 0.2 |  |

## what was seen before this seal

- **These pairs, these messages and the shared sentences have been used before, and the trust run on these six models was read closely.** That
  includes every message it was sure of and had wrong (one noun off, often to a word near it), how often each sender was claimed, and that
  mamba-1.4b's lists were mostly right and not claimed. That is why this study exists. The lists are dealt anew, but the models, the
  messages and the kind of failure are the same.
- **None of the new rules has been run on a reading of a test model**, not on the stored ones either.
- The rules and their lines were chosen on the older six, on two deals with the labels in view: the told-once rehearsal and deal 1 below.
  Looked at and left out: how far off a message lies from its best reading, what messages with one noun in common have left
  over, naming two words where it cannot settle on one, and asking that each noun be said by two strangers alone.
  For the messages 8 and 16 were looked at beside 12.
- **Deal 2 below was not looked at until the rules and lines were fixed**, and they were
  not changed after it. The pass lines and the odds of this plan were set after it. It is the nearest thing to a fair guess at the run. The one list claimed wrongly is in it: SmolLM2-1.7B to gpt2, with 0.487 of its nouns right.

| | deal 1 | deal 2 | both |
|---|---|---|---|
| lists it says it has understood, of 28 in a deal | 12, 0 wrong | 14, 1 wrong | 26, 1 wrong |
| lists that were right and not claimed | 1 | 2 | 3 |
| new messages it is sure of | 110 of 2,304, 0.100 wrong | 121 of 2,304, 0.041 wrong | 231 of 4,608, 0.069 wrong |
| the study before, on the same readings: lists | 11, 0 wrong | 12, 0 wrong | 23, 0 wrong |
| the study before, on the same readings: messages | 139 of 2,304, 0.165 wrong | 167 of 2,304, 0.228 wrong | 306 of 4,608, 0.199 wrong |
| sentences it is sure of, in the lists it claims | 1,139, 0.181 wrong | 1,047, 0.259 wrong | 2,186, 0.218 wrong |
| how far off it is about itself: first nouns, last nouns | 0.055 and 0.038 | 0.056 and 0.036 | 0.055 and 0.037 |

  None of the six lists with dealt anchors was claimed: their first nouns were alike by 0.026 at most, and it took itself to have at most 0.081
  of the first nouns of their messages right (`practice_sure.json`).

## known limits, written before the run

- **It needs several strangers who say the same things.** With fewer than three it cannot tell how well it understands any of them.
- **"Heard in other messages" leans on the messages coming back to the same words.** Here each of the 96 nouns is in eight of the 384. In a talk
  where no word returned it would be sure of nothing.
- Strangers that go wrong in the same way, as two models of one family may, make it think better of them than it should.
- "Strangers" is about sentences. The two still have the 288 anchor words in common (nobody says which is which), and both lists are
  about the same 192 nouns and the same 16 verbs, in one form of sentence that the receiver knows.
- The two deals of one pair are not two independent tries: the models and the messages are the same.
- Small open models, common English nouns, one laptop's extraction, one lab.
- What crosses is a table of distances. The receiver names the event and does not act on it.

## rules for the run

One run of `python papers/mind-instrument/telepathy-v1/run_sure.py`, unmodified, after this plan and its seal line are on the remote, writes
`receipt_sure.json`. Each list is kept in a file as soon as it is worked out, so **a run that is cut short is started again with the same
command and goes on from the lists it has**; every draw is seeded, and a restart is disclosed. The receipt is committed whatever it says.
Any change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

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
