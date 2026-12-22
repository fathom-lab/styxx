# PREREG: telepathy v1, the forward test. Six models and two word sets this work has never read: does the label-free handshake hold before anyone has looked?

status: frozen 2026-12-22 (UTC), before any of the six new models was loaded and before any model was put
through either new word set. No array this plan scores exists yet. What was seen is listed under "what was
seen before this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. Written by an AI agent working for the lab, on a cloud container with no torch, no transformers
and no access to the model hub (4 CPU cores, numpy 2.5.3). The extraction has to run on a machine with the
models; the scoring is numpy only and runs anywhere. Outside reruns: 0.

## why

Every telepathy v1 result so far was read on arrays that existed before its plan was written: June's ten
models and June's 192 words (in two extractions), and the August bank in five models. The searches'
settings were fixed with June's same-family pairs in view. The plans were sealed before each run, but the
models and the words were the lab's own from the start, and the results' known limits say so each time:
"ten models", "hand-picked categories", "the lab's words".

A result of that kind predicts something. If models of different families hold the same geometry of word
meanings, closely enough for a dictionary to be found from distances alone, then a model no part of this
work has touched should join the same network, and words nobody chose for the purpose should cross as
well. This plan writes that prediction down, with numbers, before the extraction.

## the models

June's ten (`extract_reps_clean.MINDS`), and six of families June's study never held. The six were named
from the author's memory of the public model hub, which this machine cannot reach: **none of them has been
checked to exist, to be open or to load**. The extraction's first step checks that.

| name | repository | family | why this one |
|---|---|---|---|
| SmolLM2-1.7B | `HuggingFaceTB/SmolLM2-1.7B` | smollm | a small recent model from a maker not in the ten |
| TinyLlama-1.1B | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | tinyllama | Llama-2's design trained from scratch by another group |
| OLMo-2-1B | `allenai/OLMo-2-0425-1B` | olmo | a research institute's open model |
| granite-3.1-2b | `ibm-granite/granite-3.1-2b-instruct` | granite | an enterprise model, another maker again |
| mamba-790m | `state-spaces/mamba-790m-hf` | mamba | **not a transformer**: a state-space model |
| deepseek-coder-1.3b | `deepseek-ai/deepseek-coder-1.3b-base` | deepseek | trained mostly on code |

Each new model counts as its own family, so every pair with a new model in it is a cross-family pair.

Rules, fixed here:

- `extract_reps_fresh.py --check` is run first. A model that does not load there, or whose states are not
  finite in the run, is left out and recorded. **No model is substituted.**
- At least 4 of the 6 must be present. With fewer the run is `INVALID`; naming other models then takes an
  amendment sealed before any array of theirs is read.
- `trust_remote_code` is never passed. The layer is the locked extractor's rule (0.66 of the depth).

## the words

Three sets of 96 anchor words and 96 probe words (`fresh_words.py`, locked):

- **J**, June's words. For the ten old models the committed clean arrays are used as they are
  (`reps_clean.npz`). For the six new models these are arrays nobody has seen.
- **N**, new kinds: 16 hand-written categories of 12 words, none of June's 16 categories, no word of June's
  192 and no word of the August bank. A seeded draw, not a choice, makes 8 categories the anchors (time,
  stationery, shape, spice, dish, landform, relative, bird) and 8 the probes (fabric, insect, sea animal,
  device, metal, gem, room, subject). 5 of the 192 words are in the lab's 462-word pooled battery of
  September. This work has read no model on this set, and the repository holds no arrays for it.
- **R**, drawn words: 192 words drawn by seed from the lab's recorded pool of 5199 eligible words
  (`papers/disjoint-worlds/concept_pool.json`: one corpus, eight stated filters), after removing June's
  words, the August bank, the pool's own battery and the N words. **No categories and no part-of-speech
  filter**: it holds verbs, adjectives, a fragment or two and one profanity, as drawn. The first 96 drawn
  are anchors, the next 96 probes. This work has read no model on this set either.

sha256 of each list, one word to a line: J `17176e51d7d6…`, N `251d158217b3…`, R `9c2b4f219b2f…`
(`fresh_words.sha`; the extraction records the full values and the scoring refuses arrays whose record
differs).

## what is run

**Extraction** (`extract_reps_fresh.py`, on a machine with the models; once). The model loop is the locked
`extract_reps_clean.extract`, called unchanged: eight templates, the last token's state at 0.66 of the
depth, unit-normalised, the mean of templates 1 to 7. Sixteen models, 576 words each. For the ten old
models it also extracts June's words again and holds them against the committed clean arrays.

**Scoring** (`run_forward.py`, numpy only). For every ordered pair of the models present, on each word set:

1. the told-nothing search (`telepathy_landmarks.search`, unchanged, with June's finder as one of its
   starts as in every earlier run) finds a dictionary from the two anchor distance tables, both in hidden
   orders;
2. the network vote (`telepathy_vote.vote`, unchanged) is taken in private orders and read as in the vote
   study: an anchor is certified at a share of at least 0.75;
3. impostors: a model holding its 96 probe words in the place of its 96 anchor words. On J each new model
   in turn; on N every model in turn. Its dictionaries with every other model are found by the same search
   and put to the vote;
4. **a fixed line.** A pair whose mean share is at least **0.577** is called honest and a pair below it an
   impostor. The line was set from `receipt_clean_searches.json` before this plan: half way between the
   lowest honest cross-family pair (0.7685) and the highest impostor pair (0.3854) of the clean run. It is
   not fitted to anything in this run.

No setting of the search or the vote is new. The told search (which is told the eight groups) is not run.

## the decision

Means are over cross-family ordered pairs. "Forward cells" are the pairs with a new model in them on J and
all pairs on N: the cells where the model, the words or both are new.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "the fresh extraction is the sealed clean one again only if its June tables for the ten old models match the committed clean arrays' (largest difference at most 0.01) and its own row-by-row control holds (cosine at least 0.999); at least 4 new models; June's VOID-PIPELINE bar of 0.99 for the search on a model's own hidden copy",
                      "metric_means": "1 if the ten old models are present and their June distance tables match the clean run's, the extraction's control holds and was not partial, the word lists are the plan's, at least 4 new models are present with finite arrays, and the search recovers every new model's June anchors and every model's N anchors from its own hidden copy at >= 0.99; else 0"},
           "G_models": {"metric": "result.models.top1_over_true_dictionary", "op": ">=", "value": 0.5,
                        "power_basis": "the bar of every earlier search gate in this folder: half of what the true dictionary delivers; at least 4 new models give at least 92 ordered pairs",
                        "metric_means": "June's words, ordered pairs with at least one new model: mean top-1 through the told-nothing search's dictionary over mean top-1 through the true dictionary"},
           "G_kinds": {"metric": "result.kinds.top1_over_true_dictionary", "op": ">=", "value": 0.5,
                       "power_basis": "the same bar; at least 14 models give at least 172 cross-family ordered pairs",
                       "metric_means": "the new kinds, every cross-family ordered pair: the same ratio"},
           "G_drawn": {"metric": "result.drawn.top1_over_true_dictionary", "op": ">=", "value": 0.5,
                       "power_basis": "the same bar, on a word set with no categories, where the search failed on made-up data (made_up_landmarks.txt)",
                       "metric_means": "the drawn words, every cross-family ordered pair: the same ratio"},
           "G_vote": {"metric": "result.network.top1_gain_vote", "op": ">", "value": 0.0,
                      "power_basis": "the vote study's gate: the mean decides; at least 264 forward-cell pairs",
                      "metric_means": "forward cells: mean top-1 through the voted dictionary minus mean top-1 through the search's dictionary"},
           "G_cert": {"metric": "result.network.cert_ok", "op": ">=", "value": 1,
                      "power_basis": "the vote study's gate and line, unchanged: a share of at least 0.75, at least 0.95 right, on at least 0.2 of anchors",
                      "metric_means": "forward cells: 1 if the anchors with a share of at least 0.75 are at least 0.2 of all anchors and at least 0.95 of them are paired right by the voted dictionary, else 0"},
           "G_line": {"metric": "result.network.line_balanced_accuracy", "op": ">=", "value": 0.95,
                      "power_basis": "a line fixed from the clean run (0.577) and applied unfitted; honest forward-cell pairs against at least 468 impostor pairs; 0.95 leaves room for one pair in twenty on each side",
                      "metric_means": "the mean of two shares: honest forward-cell pairs whose mean share is at least 0.577, and impostor pairs whose mean share is below 0.577"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__extraction_or_inputs"},
              {"when": {"G_models": true, "G_kinds": true, "G_drawn": true, "G_vote": true, "G_cert": true,
                        "G_line": true},
               "verdict": "FORWARD__holds_on_new_models_new_kinds_and_drawn_words__network_holds"},
              {"when": {"G_models": true, "G_kinds": true, "G_drawn": false, "G_vote": true, "G_cert": true,
                        "G_line": true},
               "verdict": "FORWARD__holds_on_new_models_and_new_kinds__network_holds__not_on_drawn_words"},
              {"when": {"G_models": true, "G_kinds": true},
               "verdict": "FORWARD__searches_hold_on_new_models_and_new_kinds__a_network_reading_falls_short"},
              {"when": {"G_models": true, "G_kinds": false},
               "verdict": "FORWARD__holds_on_new_models__not_on_new_words"},
              {"when": {"G_models": false, "G_kinds": true},
               "verdict": "FORWARD__holds_on_new_words__not_on_new_models"},
              {"when": {}, "verdict": "FORWARD__does_not_hold"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. Where a verdict says a network
reading falls short, the receipt's `gates` say which, and whether the drawn words held.

## what each row would and would not license

- **holds_on_new_models_new_kinds_and_drawn_words__network_holds**: the handshake, its certificate and the
  impostor line were predicted for models and words this work had not read, and held. The limits "the lab's ten
  models" and "hand-picked categories" come off the searches' result. It would not license: free
  generation, sentences, an open vocabulary (the receiver still picks among 96 candidates), models much
  larger than these, or a result anyone outside the lab has rerun.
- **…__not_on_drawn_words**: the same for new models and new hand-written kinds. The result then depends on
  the word set having kinds, and has to say so wherever it is quoted.
- **searches_hold…__a_network_reading_falls_short**: dictionaries are found for new models and new kinds;
  the vote, the certificate or the fixed line does not carry over as sealed and is quoted only for the
  arrays it was read on.
- **holds_on_new_models__not_on_new_words / holds_on_new_words__not_on_new_models / does_not_hold**: the
  earlier results were narrower than they read. They ship as losses next to the earlier numbers.
- **INVALID**: no other number is read. If the cause is the extraction it may be run again whole under this
  plan; if fewer than 4 new models load, see "the models".

Reported in full, gating nothing: every cell apart (old with old, new with old, new with new, on each word
set); each new model's own means, so one weak model is visible and not averaged away; the vote and the
certificate on the drawn words; the fixed line on J and on N apart; AUC; every pair's row; every impostor
pair's share. On J, old with old was read before (`receipt_clean_searches.json`) and is not a forward cell.

## the author's prior, written before the extraction

| gate | chance it holds | what the author expects |
|---|---|---|
| G_models | 0.85 | top-1 near 0.75 with new models on June's words, against 0.845 among the old ten. mamba-790m and deepseek-coder are the likeliest weak partners; one failing model would not sink the mean |
| G_kinds | 0.80 | close to June's words, 0.75 to 0.85. The categories are of the same sort |
| G_drawn | 0.45 | the search leans on groups. Real words drawn at random still cluster by part of speech and topic, so it may hold, lower: 0.4 to 0.7 where it works |
| G_vote | 0.85 | a gain of 0.02 to 0.04, as before |
| G_cert | 0.75 | certified anchors right 0.97 or more on June's words; less sure on the new kinds |
| G_line | 0.60 | the line was set on a ten-model network; sixteen models give more routes, which should lower impostor shares and move honest ones little. Weak new models are the risk |
| every gate | 0.20 | |

The table was written before the code check below was read. That check, on made-up data, showed a case the
table had not pictured for the drawn words: a pair search that half fails and a vote that repairs it. G_drawn
stays on the pair search, the bar every search gate in this folder has used. If the drawn words go that way,
the verdict's "not on drawn words" is about the pair search, and the RESULT gives the voted reading beside
it and says which claim it supports.

Whatever comes out, this table is scored in the RESULT.

## what was seen before this seal

- Everything on main in this folder, and on this branch the clean re-extraction and the clean-array run
  (`RESULT_telepathy_v1_clean_searches_2026_12_21.md`), from which the fixed line was set.
- The word lists themselves, as text. No model was read on N or R by this work, and no file in the
  repository holds arrays for them.
- The code check of this runner on made-up data (`run_forward.py --smoke`), described at the end.
- Not seen: any state of any of the six new models; any model's state for any N or R word.
- Another session of the lab, on the laptop, was at work on its own follow-up to the clean arrays when this
  was written. The author has not seen its plan or results. If it has read any of the six models or these
  word sets, this seal's "not seen" is wrong for the lab as a whole and the RESULT must say so.

## known limits, written before the run

- The six models were picked by one hand, from memory, for being small, open and unlike the ten. Six is
  few, and all are under 3 billion parameters.
- N's categories were written by the same author who has read every earlier result. They are new words, not
  a new kind of word set. R is the set that tests that, and R comes from one corpus through filters a
  person chose.
- The templates are noun frames ("a {w}", "I saw a {w}"). R's verbs and adjectives sit in them
  ungrammatically. That is part of what R tests and may lower its ceiling.
- The fresh arrays are stored as float16 to keep the file small; the old models' June arrays are the
  committed float32 ones.
- A closed set of 96 candidates, single words, one lab, one extraction on one machine.

## rules for the run

- Extraction: `--check` first, then one run of `extract_reps_fresh.py --out DIR`. Its two files are
  committed as written, whatever they hold. A crashed extraction is rerun whole into a new DIR.
- Scoring: one run of `python papers/mind-instrument/telepathy-v1/run_forward.py`, unmodified, writes
  `receipt_forward.json` and `dictionaries_forward.npz`. With `--cache DIR` a finished batch of searches is
  kept and read back if the run is interrupted; every job draws from its own seed, so the result is the one
  a whole run gives. The receipt is committed whatever it says.
- Any change to a locked file, a model, a word, a setting, a bar or the line is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_forward.py` `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15`
- `extract_reps_fresh.py` `ad4dd345bef4f5946c7930d8cae24624ce8a948653e6b4d4ba94a367eb3658ae`
- `fresh_words.py` `861e4b9637118936a2deb8f2fba4cabd5aa722b4c371bf0c30a530f1bcda0ca1`
- `extract_reps_clean.py` `fd52834589d69975022cbb1d285acbb51e23313d39189c4d2dfed526bac44800`
- `telepathy_vote.py` `2a171a40a50995d16775cd5252dd2b3042140c9648f6e03a7bdd8490b37fcb6d`
- `run_vote.py` `27c37a8bb3e86b59fbbd930056968195562a40ffc56e6131369a5157ae86bdba`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

Read by the scoring and committed already: `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91`. Read by `fresh_words.py`: `papers/disjoint-worlds/concept_pool.json` `2a78975f927d4fa215b8802c5038fdebb8a15089719bc6d86ef71565f2d8e3e6`.

The smoke check behind this seal (`run_forward.py --smoke`: eight made-up "models", five "old" and three
noisier "new" ones, on three made-up word sets; code check only) wrote verdict `INVALID__smoke`. On that
made-up world: new models on the first clustered set 0.777 (0.901 of the true dictionary), the second
clustered set 0.793, the vote +0.026 over the forward cells with 0.567 of anchors certified at 0.987 right,
and the fixed line sorting all 88 honest and 154 impostor pairs (lowest honest share 0.690, highest impostor
share 0.501, with eight models and so fewer routes than the run will have). On the made-up set with no
clusters the pair search read 0.487 of the true dictionary, just under the bar: it found the whole
dictionary in 24 of 52 pairs and next to nothing in the others; the vote then lifted top-1 from 0.487 to 0.924
with low shares throughout. These numbers test the code paths and say nothing about any real model.
