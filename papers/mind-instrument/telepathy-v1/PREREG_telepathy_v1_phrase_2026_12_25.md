# PREREG: telepathy v1, the phrase receiver. The two-word thought a model formed by itself crossed whole one time in five. The receiver now learns how the sender builds phrases and asks which two words would have built what it was sent

status: frozen 2026-12-25 (UTC; the night of the 24th where the lab is), before this receiver was run on any of the
six set-aside models. What was seen is listed under "what was seen before this seal". Every file the study runs is
listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container with 4 CPU cores, numpy only. No model is
run by this plan: it reads the states fifteen models formed on the lab's laptop on 2026-12-24 for phrases such as
"a hammer and a rose together". Outside reruns: 0.

## why

The two-word study (`RESULT_telepathy_v1_own_2026_12_24.md`) missed. Between six set-aside models the first word of
a phrase came back 0.345 of the time and both words 0.199, under its bar of 0.25. Even one model reading its own
states got only 0.508. That RESULT could not say whether the state lacks the first word or the readings miss it.

The reading was a ridge map from the state to the mean of two word states. This plan turns the question round. A
map from words to states can be fitted on the same 576 shared phrases, its errors can be measured, and a state can
then be read by asking which ordered pair of words predicts it best. If the words are in the state, that should find
more of them; if they are not, it cannot.

## what is new: the receiver, and what the handshake holds

Models, phrases, states, dictionaries, vocabulary and the set-aside models are the two-word study's, unchanged. The
receiver is `telepathy_phrase.py` (locked).

- **The handshake.** The sender gives the distances among its own states for the 576 phrases of anchor words, and
  which two anchors each phrase holds. The earlier study used the same 576 phrases, at the sender: this moves the
  learning to the receiver and adds no phrase and no label. It does add a table: 576 by 576 distances.
- **The message.** One state's distances to those 576 states. **The sender fits nothing.**
- **The receiver** draws the sender's phrase space from the distances, finds its own words for each phrase through
  the found dictionary, fits how the place depends on the first and on the second word (one linear part each),
  measures its errors on phrases whose words it left out, and scores all 82,656 ordered pairs of its 288 other words.
- **The state read** is the one on " together", which is neither word. A second reading, with the state on the second
  word beside it, is reported and gates nothing.
- **A chorus** adds the scores from four senders of other families that read the same phrase.

A whole pair now means **both words in the right order**, which is stricter than the earlier study's unordered pair.

## the decision

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "the states are the two-word study's only if its own reading, run here on the 28 set-aside pairs, gives back its committed receipt (largest difference at most 1e-4); and a receiver with a wrong dictionary, or with the phrases' words dealt out wrongly, must read nothing",
                      "metric_means": "1 if the pair list is the plan's, all fifteen models are present, the earlier reading equals receipt_own.json on the 28 pairs, and the wrong dictionary and the wrong phrases each give at most 0.01 of whole pairs on the set-aside models; else 0"},
           "G_home": {"metric": "result.same_model_held_out.after.whole", "op": ">=", "value": 0.6,
                      "power_basis": "6 models of 288 phrases; the earlier reading gave 0.508 of unordered pairs; chance one in 82,656",
                      "metric_means": "set-aside models, each reading its own states: mean share of phrases whose two words are named in order"},
           "G_whole": {"metric": "result.held_out.after.whole", "op": ">=", "value": 0.4,
                       "power_basis": "28 ordered pairs of 288 phrases; the earlier reading gave 0.199 of unordered pairs and missed a bar of 0.25; 0.4 is twice what it gave",
                       "metric_means": "set-aside models, two different families: mean share of phrases whose two words are named in order"},
           "G_every": {"metric": "result.held_out.after.whole_min", "op": ">=", "value": 0.2,
                       "power_basis": "the lowest of the 28 ordered pairs has to reach what the earlier reading gave on average",
                       "metric_means": "set-aside models, two different families: the lowest ordered pair's share of phrases named in order"},
           "G_ordinary": {"metric": "result.held_out.after.whole_hand_written", "op": ">=", "value": 0.3,
                          "power_basis": "the earlier study's first-word pass was carried by drawn words; this is read on the 132 phrases whose two words are both of a hand-written kind, 28 ordered pairs",
                          "metric_means": "set-aside models, two different families, phrases of two hand-written words: mean share named in order"},
           "G_chorus": {"metric": "result.chorus.held_out.whole", "op": ">=", "value": 0.65,
                        "power_basis": "6 receivers of 288 phrases, four senders of other families each",
                        "metric_means": "set-aside receivers hearing four set-aside senders of other families that read the same phrase: mean share named in order"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_home": true, "G_whole": true, "G_every": true, "G_ordinary": true, "G_chorus": true},
               "verdict": "PHRASE__a_models_own_two_word_thought_crosses_in_order__every_pair__ordinary_words_too__a_chorus_carries_most"},
              {"when": {"G_whole": true, "G_every": true, "G_ordinary": true},
               "verdict": "PHRASE__a_models_own_two_word_thought_crosses_in_order__every_pair__ordinary_words_too"},
              {"when": {"G_whole": true, "G_ordinary": true},
               "verdict": "PHRASE__a_models_own_two_word_thought_crosses_in_order__not_for_every_pair"},
              {"when": {"G_whole": true},
               "verdict": "PHRASE__a_models_own_two_word_thought_crosses_in_order__carried_by_the_drawn_words"},
              {"when": {"G_home": true},
               "verdict": "PHRASE__the_state_holds_both_words_at_home__they_do_not_cross_well_enough"},
              {"when": {}, "verdict": "PHRASE__what_was_seen_on_practice_models_does_not_carry"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every gate,
whichever row is reached.

## what each row would and would not license

- **crosses_in_order**: one state a small model formed on reading two words tells another model which two words they
  were and which came first, at least twice as often as the earlier reading did. It does **not** license: that a
  message usually arrives (at the bar it fails more often than not from one sender); sentences, or any relation
  between the words beyond their order in a list; a receiver that needs no shared phrases (it needs 576, with known
  words); an open vocabulary; large models; new models.
- **holds_both_words_at_home**: the miss was in the reading and the crossing is the harder part.
- **a_chorus_carries_most**: several models that read the same phrase get more across than one. They were handed the
  same phrase; it is not agreement between them.
- **does_not_carry**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_home | 0.80 | 0.62 to 0.78 (practice 0.735) |
| G_whole | 0.75 | 0.38 to 0.54 (practice 0.529). The earlier reading lost little from practice to these six (0.215 to 0.199) |
| G_every | 0.75 | the lowest pair will hold gpt2; 0.18 to 0.33 (practice lowest 0.330) |
| G_ordinary | 0.75 | 0.28 to 0.45 (practice 0.437) |
| G_chorus | 0.75 | 0.6 to 0.8 (practice 0.807, with four or five senders) |
| the top row | 0.50 | |

## what was seen before this seal

- **Practice, nine models only** (Qwen2.5-0.5B, Qwen2.5-1.5B, Qwen2.5-3B, Llama-3.2-1B, Llama-3.2-3B, Phi-3.5-mini,
  OLMo-2-1B, granite-3.1-2b, mamba-790m), in scratch scripts that are not committed, on the same 288 test phrases the
  gates use. In order: one model on both sides, separate ridge maps for each word against the turned-round reading,
  three sets of states, three ridges, two floors; then across 20 of the 64 cross-family practice pairs, two ridges and
  three floors; then a product term and three curved kernels, none of which helped; then senders added one at a time;
  then the whole of it on all 64 pairs with half and three quarters of the phrases. **Every setting was chosen on
  these rows.** They are the phrases' own words, so a setting could be fitted to these 288 phrases as well as to
  these nine models.
- The runner on those nine models (`practice_phrase.json`, committed with this plan):

  | | first word | second word | both, in order | lowest |
  |---|---|---|---|---|
  | one model on both sides | 0.777 | 0.941 | 0.735 | 0.611 |
  | two families, 64 pairs | 0.620 | 0.849 | 0.529 | 0.330 |
  | the same, both words of a hand-written kind | | | 0.437 | |
  | a chorus of four or five | 0.848 | 0.949 | 0.807 | 0.760 |
  | a wrong dictionary, or wrong phrases | 0.004 | 0.003 | 0.000 | |

  The earlier reading gave these nine 0.438 at home and 0.215 across, in either order.
- With 288 of the 576 phrases the practice pairs read 0.301, with 432 phrases 0.432, with all 0.529. It had not
  levelled off.
- Everything in the two-word RESULT and its after-run checks, for the set-aside models too: the earlier reading pair
  by pair, a map asked for one word at a time, hand-written and drawn words apart.
- Not seen: any output of this receiver on a set-aside model, as sender or receiver.

## known limits, written before the run

- **The six set-aside models are not fresh, and neither are the phrases.** Their states for these 288 phrases were
  read by the two-word study, and its miss is why this receiver was built. What was kept from them is this receiver.
  A test on phrases and models that no part of this work has read would be stronger, and this is not that test.
- The receiver learns from 576 phrases whose words it is told. That is supervision by shared words, as in every study
  here, and a larger handshake than a word needs.
- The receiver knows there are two words, that they are different, and the form of the phrase.
- The phrases are bare lists, seven frames averaged, some of them ungrammatical.
- Fifteen small models, one extraction on one machine, one lab, 288 lab-chosen words, shared anchors.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_phrase.py`, unmodified, writes `receipt_phrase.json`. A run
  that crashes is rerun whole; every draw is seeded. The receipt is committed whatever it says.
- Any change to a locked file, a bar, a seed or a setting is an amendment, sealed with `prereg-ci seal --amends` and a
  `seen` level.
- Anything done between this seal and the run that touches these arrays is written into the RESULT.

## locked files (sha256)

- `run_phrase.py` `f0f4af0c2c311b383147ec4cef6106e1ff6c1f1c36320de7ff0393e3103adda1`
- `telepathy_phrase.py` `4e6ed89016db68286fdf2e03e1d6fc4a169eddfaa8597fd2031c6fa85a1bda30`
- `run_own.py` `0f2fc9a9fae10ee5b9aead49fdf9892ab238407cca30a1947cd23a289f875716`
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

The arrays: `reps_fresh.npz`, `reps_clean.npz`, `dictionaries_forward.npz`, `pairs_own_word.npz`, `pairs_own_after.npz`,
`extract_pairs_own_meta.json`, and `receipt_own.json`, which the control reads (the receipt records each sha256).

The smoke check behind this seal (`run_phrase.py --smoke`, made-up "models", code check only) wrote verdict
`INVALID__smoke`. In that world both words enter a phrase through one and the same turn of the space, so their order can
hardly be seen: on " together" the receiver named 0.325 of pairs in order and 0.289 the wrong way round, 0.613
together, against 0.627 in either order by the earlier reading. With the second word's state beside it, 0.675 in
order. A wrong dictionary and wrong phrases gave none. Those numbers test the code and say nothing about a real model.
They do show that this receiver is no better than the earlier one in a world that is as simple as the earlier one
assumed.
