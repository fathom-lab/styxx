# PREREG: telepathy v1, signals of their own. Two models that share no code are told only right or wrong until they have one. Does it name words that never came up, and can a third model that took no part read it?

status: frozen 2026-12-25 (UTC), before the author had any array of the six test models. What was seen is listed under
"what was seen before this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab. Numpy only: it needs no model and no GPU, only the word states that
the sentence study's extraction writes. Outside reruns: 0.

## why

In every study here so far the lab designed the message: distances to words both sides share. Here nobody designs it.
The question comes from a note the lab's owner passed on, under the name "first contact".

## the game

`telepathy_signals.py` (locked). A sender and a receiver see the same line-up of 32 words. The sender knows which is
meant and sends a string of 64 symbols from an alphabet of 16. The receiver picks a word. Both are told right or wrong,
1,500 rounds of 256 line-ups, and nothing else. No dictionary, no shared anchors, no state of the other's.

**What learns, plainly.** Not the language models. Each player is one small linear layer, started at random, that reads
48 numbers of its model's stored state for a word. What the two sides share is the game: both look at the same words at
the same time. That is a strong thing to share, and it is all they share.

## the words

The 672 words of the sentence study, split by seed: 480 come up in the game, **192 never do**. Everything is read on the
192, with both layers frozen. Chance is 1 in 192.

## the third model

It is of a third family, one a game, taken in turn, and took no part.

- **Taught**: it is shown 128 words of the game with their strings, then reads the strings of the 192.
- **Cold**: it is shown 96 strings and told which 96 words they are about, in no order. Nothing else: no example, no
  layer, no word about how the code was made. It lines up which strings are alike with which words are alike *to it*, with
  the forward test's search. Of six tries it keeps the one whose two tables agree best, which it can see for itself.
  Chance is 1 in 96.

## the models

**The test: the six fresh models of the sentence plan**, 30 ordered pairs. At least 5 must be there. The six older
set-aside models are run too, 28 pairs, and gate nothing. The practice models choose nothing here: every setting is fixed
in the locked file.

## the decision

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "a sender whose states are dealt to the wrong words can still learn the played words by rote, so it must name no new word and leave nothing for a listener to line up",
                      "metric_means": "1 if the words are the plan's, shapes are right, the older models' stored words were read again at a cosine of at least 0.999, at least 5 fresh models are present, and with the sender's states dealt to the wrong words at most 0.03 of new words are named and at most 0.05 of strings are read cold, over one game a fresh sender; else 0"},
           "G_new": {"metric": "result.fresh.new", "op": ">=", "value": 0.5,
                     "power_basis": "30 games of 192 words; chance 0.0052",
                     "metric_means": "fresh models: mean share of the 192 words that never came up that the receiver names right from the string, out of the 192"},
           "G_every": {"metric": "result.fresh.new_min", "op": ">=", "value": 0.25,
                       "power_basis": "the lowest of the 30 games",
                       "metric_means": "fresh models: the lowest game's share of new words named right"},
           "G_short": {"metric": "result.fresh.short.new", "op": ">=", "value": 0.3,
                       "power_basis": "30 games of their own, 8 symbols of 16 in place of 64, 192 words",
                       "metric_means": "fresh models: mean share of new words named right with strings of 4 bytes"},
           "G_noise": {"metric": "result.fresh.noise.25", "op": ">=", "value": 0.35,
                       "power_basis": "the 30 games' strings with each symbol replaced by a random one with chance 0.25",
                       "metric_means": "fresh models: mean share of new words named right from the disturbed strings"},
           "G_taught": {"metric": "result.fresh.taught.128", "op": ">=", "value": 0.5,
                        "power_basis": "30 games, one listener each, 192 words; chance 0.0052",
                        "metric_means": "fresh models: mean share of new words a third model names right after being shown 128 words with their strings"},
           "G_cold": {"metric": "result.fresh.cold", "op": ">=", "value": 0.4,
                      "power_basis": "30 games, one listener each, 96 strings; chance 0.0104",
                      "metric_means": "fresh models: mean share of 96 strings a third model gives the right word with no example at all"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__inputs_or_controls"},
              {"when": {"G_new": true, "G_every": true, "G_short": true, "G_noise": true, "G_taught": true, "G_cold": true},
               "verdict": "SIGNALS__two_models_make_a_code__it_names_new_words__a_third_reads_it_cold__it_survives_noise"},
              {"when": {"G_new": true, "G_cold": true},
               "verdict": "SIGNALS__two_models_make_a_code__it_names_new_words__a_third_reads_it_cold"},
              {"when": {"G_new": true, "G_taught": true},
               "verdict": "SIGNALS__two_models_make_a_code__it_names_new_words__a_third_must_be_taught"},
              {"when": {"G_new": true},
               "verdict": "SIGNALS__two_models_make_a_code__it_names_new_words__for_themselves"},
              {"when": {"G_taught": true},
               "verdict": "SIGNALS__the_strings_carry_new_words__the_partner_does_not_name_them"},
              {"when": {}, "verdict": "SIGNALS__the_code_is_mostly_rote"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate.

## reported, gating nothing

The share right in the game's first and last tenth; noise at 0.1 and 0.5; half and three quarters of the symbols lost; a
listener shown 32, 64 and 256 words; the cold answers used as lessons for 96 further strings; how well the two tables
agree in a cold reading, for true and for scrambled senders, since a listener can see that number; **a listener that knows
words only by their letters**, taught and cold; the older six models.

## what each row would and would not license

- **two_models_make_a_code__it_names_new_words**: two small linear layers on two unrelated models' states, told only right
  or wrong, settle on strings that also name words they never used. It does **not** license: that language models talk to
  each other; that they want to, or do so by themselves; that the code has grammar or anything like language in it; that
  it would appear without a shared line-up of words.
- **a_third_reads_it_cold**: for a set of 96 known words, how alike the strings are is enough for a model that took no
  part to say which is which. It does not license reading an unknown code about unknown things, and the listener knows
  the set. If letters alone read as well, the claim is about spelling, and the write-up says so.
- **a_third_must_be_taught / for_themselves**: what the claim loses, in those words.
- **mostly_rote**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the arrays exist here

| gate | chance it holds | what the author expects |
|---|---|---|
| G_new | 0.75 | 0.45 to 0.8 |
| G_every | 0.70 | the lowest holds bloom |
| G_short | 0.75 | 0.3 to 0.6 |
| G_noise | 0.70 | 0.3 to 0.6 |
| G_taught | 0.75 | 0.45 to 0.8 |
| G_cold | 0.65 | uneven: most games far over a half, some near nothing |
| the top row | 0.50 | |
| any row with a new word in it | 0.80 | |

## what was seen before this seal

On the **nine practice models only**, on the forward test's 576 words (384 in the game, 192 not), while the code was
being written:

- the game at 4 to 256 places and 2 to 32 symbols; 64 of 16 was kept because a listener could read it cold, and shorter
  codes mostly could not be (0.01 to 0.05 at 4 and 8 bytes, 0.09 to 0.37 at 16);
- with this file, ten trios: new words 0.764 (lowest 0.661), 4-byte strings 0.585, a quarter of the symbols replaced
  0.599, taught 128 words 0.763, cold 0.874 with one of ten at 0.229 or under, the letters-only listener not tried; two scrambled senders,
  0.00 and 0.01 new, 0.01 and 0.00 cold;
- the number of tries (6) and the rule for picking one came from eight trios where the best-agreeing try was always the
  best try; a step that refined a cold reading made it worse and was dropped; the cold answers used as lessons gave 0.258.

The arrays of the older set-aside models are in this folder and have been read by earlier studies. **This game was not run
on them or on any fresh model.** The laptop session has said that the extraction this study needs is running. The author
has seen no array and no number of it.

## known limits, written before the run

- The players share the line-up. Joint attention is given, not found.
- The listener's search was built to line up models' word spaces, on earlier studies of these word sets.
- Hand-written kinds make some words easier to line up than a random list would.
- Five of the six fresh models have a relative among those read before, and all are small.
- One listener a game. One seed a game.

## rules for the run

It runs once `sentence_words.npz` and `extract_sentences_meta.json` are in this folder: one run of
`python papers/mind-instrument/telepathy-v1/run_signals.py`, unmodified, writes `receipt_signals.json`. A run that crashes
is rerun whole; every draw is seeded. The receipt is committed whatever it says.

Any change to a locked file, a bar, a seed or the models is an amendment, sealed with `prereg-ci seal --amends` and a
`seen` level.

## locked files (sha256)

- `run_signals.py` `c874078bdf1e9b3613c9522f16a890bced6282ba33fb1f4ae4f2c89bcfca991a`
- `telepathy_signals.py` `7b7dc61292f20f91c861afaf3598b773cbdb0abf6dfa506a64e0f8e3dc89d4d3`
- `run_sentence.py` `a4b6c62b28aefe1484cd9c98cc7573b48395466dd957292acb9d078eaa9e3e2e`
- `telepathy_sentence.py` `15e46b34eba40d455184837ea483cc587419d14c59356f68c0c82497656b4ff0`
- `telepathy_phrase.py` `4e6ed89016db68286fdf2e03e1d6fc4a169eddfaa8597fd2031c6fa85a1bda30`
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

The arrays: `sentence_words.npz` and `extract_sentences_meta.json`, not in the folder yet; `reps_fresh.npz` and
`reps_clean.npz`, as on main. The receipt records the sha256 of each.

## the checks behind this seal

`run_signals.py --smoke` (six made-up "models" that see one shared space turned and with noise of their own, code check
only) wrote verdict `INVALID__smoke`. Between them the game named 0.915 of the new words, 0.701 with 4-byte strings and
0.753 with a quarter of the symbols replaced; a listener shown 128 words read 0.853; a scrambled sender left 0.005.
**The cold reading failed there** (0.075, and 0.231 on the other three): a made-up space with 56 even kinds gives the
search little to hold. Letters read nothing. The noise readings were keyed by
hundredths after that smoke, because a plan's table cannot read a key with a dot in it. Those numbers test the code and say nothing about a real model.
