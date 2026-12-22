# PREREG: telepathy v1 on the clean arrays. Do the searches, the vote, the certificate and the impostor reading hold without the bare-word template?

status: frozen 2026-12-21, after the sealed clean re-extraction ran on a machine with the models
(`RESULT_telepathy_v1_clean_reps_2026_12_21.md`, receipt `receipt_clean_reps.json`, arrays `reps_clean.npz`)
and before any search or vote was run on those arrays. What was seen is listed under "what was seen before
this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab. The arrays were extracted on the lab's laptop by another session; this plan, its code and its run
are on a cloud container (4 CPU cores, 15 GB, no GPU, numpy 2.5.3, no scipy, no torch). Written by an AI
agent working for the lab. Outside reruns: 0.

## why

Four results of this folder were read from June's arrays, which the lab's census lists as exposed to the
bare-word template for 7 of 10 models:

| result | on June's arrays | sealed plan |
|---|---|---|
| the told search, cross-family top-1 | 0.7949 | `PREREG_telepathy_v1_search_2026_12_21.md` |
| the told-nothing search, cross-family top-1 | 0.7757 | `PREREG_telepathy_v1_landmarks_2026_12_21.md` |
| the network vote, top-1; certified anchors right | 0.8083; 0.9924 on 0.682 of anchors | `PREREG_telepathy_v1_vote_2026_12_21.md` |
| impostors told apart | AUC 1.0, 180 of 180 pairs | the same |

Every one of them carried the caution that the clean re-extraction had not run. It has now. Its plan gated
June's own finder only: that passes on the clean arrays at 0.2000 (0.1441 on June's arrays), and the true
dictionary delivers 0.8969 there (0.8322). It scored none of the four results above. Its arrays are
committed, so they can be scored here with no model.

## what is run (`run_clean_searches.py`)

The same locked job functions, with the same seeds, as the three sealed runs, on `reps_clean.npz`:

1. **Control.** June's finder is replayed on the clean arrays with June's draws, and every one of the 90
   rows of `receipt_clean_reps.json` (top-1, dictionary accuracy, true-dictionary top-1) must come out
   equal; the array file's sha256 must be the one that receipt records; and both searches must recover every
   model's anchors from its own copy in a hidden order at 0.99 or better.
2. **The told search** (`run_search._job`, seed 20261222): 90 ordered pairs.
3. **The told-nothing search** (`run_vote._find`, which replays `run_landmarks._job`'s draws, seed
   20261223): 90 ordered pairs.
4. **The vote** on the told-nothing search's 90 dictionaries (`telepathy_vote.vote`, private orders), read
   as in the vote study: certified means a share of at least 0.75.
5. **Impostors**: each model in turn holding its 96 probe words in the place of its 96 anchor words, its 18
   dictionaries found by the told-nothing search (`run_vote._find_impostor`, seed 20261224) and put to the
   vote with the nine honest models.

No setting, bar or line is new. The August bank is not part of this study: its extraction was already clean.

## the decision

All readings are means over the 80 cross-family ordered pairs on the clean arrays.

```gates
{"gates": {"G_recon": {"metric": "result.recon.ok", "op": ">=", "value": 1,
                       "power_basis": "the arrays and the scoring are the sealed clean run's only if all 90 rows of receipt_clean_reps.json are re-derived exactly and the array file hashes to the value that receipt records; June's VOID-PIPELINE bar of 0.99 for both searches",
                       "metric_means": "1 if every row of receipt_clean_reps.json is re-derived, the arrays' sha256 matches it, and both searches recover every model's anchors from its own hidden copy at >= 0.99, else 0"},
           "G_told": {"metric": "result.told.top1_over_true_dictionary", "op": ">=", "value": 0.5,
                      "power_basis": "the search study's bar: half of what the true dictionary delivers, which on the clean arrays is half of 0.8969",
                      "metric_means": "mean top-1 through the told search's dictionary over mean top-1 through the true dictionary"},
           "G_nothing": {"metric": "result.nothing.top1_over_true_dictionary", "op": ">=", "value": 0.5,
                         "power_basis": "the same bar, for the search that is told nothing",
                         "metric_means": "mean top-1 through the told-nothing search's dictionary over mean top-1 through the true dictionary"},
           "G_vote": {"metric": "result.vote.top1_gain_vote", "op": ">", "value": 0.0,
                      "power_basis": "the vote study's gate: the mean decides, the sign test over 40 unordered pairs is reported",
                      "metric_means": "mean top-1 through the voted dictionary minus mean top-1 through the told-nothing search's dictionary"},
           "G_cert": {"metric": "result.vote.cert_ok", "op": ">=", "value": 1,
                      "power_basis": "the vote study's gate and line, unchanged: a share of at least 0.75, at least 0.95 right, on at least 0.2 of anchors",
                      "metric_means": "1 if the anchors with a share of at least 0.75 are at least 0.2 of all anchors and at least 0.95 of them are paired right by the voted dictionary, else 0"},
           "G_imp": {"metric": "result.vote.impostor_auc", "op": ">=", "value": 0.9,
                     "power_basis": "the vote study's gate: 80 honest cross-family pairs against 180 impostor pairs",
                     "metric_means": "the chance that the mean share of an honest cross-family pair is above the mean share of an impostor pair, ties counted half"}},
 "outcomes": [{"when": {"G_recon": false}, "verdict": "INVALID__clean_run_not_rederived"},
              {"when": {"G_told": true, "G_nothing": true, "G_vote": true, "G_cert": true, "G_imp": true},
               "verdict": "CLEAN_ARRAYS__searches_hold__vote_corrects_certifies_and_spots_impostors"},
              {"when": {"G_told": true, "G_nothing": true},
               "verdict": "CLEAN_ARRAYS__searches_hold__a_network_reading_falls_short"},
              {"when": {"G_told": true, "G_nothing": false},
               "verdict": "CLEAN_ARRAYS__only_the_told_search_holds"},
              {"when": {"G_told": false, "G_nothing": true},
               "verdict": "CLEAN_ARRAYS__only_the_told_nothing_search_holds"},
              {"when": {}, "verdict": "CLEAN_ARRAYS__searches_do_not_hold"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. Where the verdict says a network
reading falls short, the receipt's `gates` say which of the three.

## what each row would and would not license

- **searches_hold__vote_corrects_certifies_and_spots_impostors**: the four results stand on arrays with no
  bare-word template, and the caution "read from June's arrays" comes off them. The clean numbers replace
  the June-array ones wherever a result is quoted. It would not license: a claim beyond these ten models,
  96 anchor words, seven sentence frames and a closed set of 96 candidates; fresh words; an outside rerun.
- **searches_hold__a_network_reading_falls_short**: the searches stand; the vote, its certificate or the
  impostor reading does not hold as sealed on clean arrays, and that one is withdrawn as a result of the
  models and kept as a result of June's arrays.
- **only_the_told_search_holds / only_the_told_nothing_search_holds / searches_do_not_hold**: the
  June-array results leaned on the bare-word state. They ship as losses and the June-array numbers must not
  be quoted without this beside them.
- **INVALID**: no other number is read.

Reported in full, gating nothing: every reading beside its June-array value from the committed receipts;
per pair, both searches' and the vote's dictionary accuracy and top-1; sign tests against June's finder;
certified counts at shares of 0.5, 0.75, 0.9 and 1.0; the vote through third families only; per impostor
pair its share beside the honest pair in the same seat.

## the author's prior, written before the run

All five hold. On the clean arrays the two models' distance matrices agree more at the true dictionary
(0.9079 against 0.8907) and the true dictionary delivers more (0.8969 against 0.8322), so the searches have
a clearer signal to climb, not a weaker one. The author expects both searches' top-1 to come out above
their June-array values and would be surprised by anything under 0.70. The least sure is the impostor
reading: the bare-word state may have been part of what made a model's probe words look unlike its anchor
words, in which case impostor shares rise on clean arrays.

## what was seen before this seal

- Everything on main in this folder: the six plans, five receipts and their RESULTs on June's arrays and
  the August bank.
- The clean run's RESULT, receipt and after-run checks in full: June's finder on the clean arrays (top-1
  0.2000, dictionary 0.2078), the true dictionary's top-1 (0.8969), the agreement at the truth (0.9079), the
  per-category and per-tokenizer-class tables, the pairs that moved most.
- A re-scoring of the committed clean arrays with the clean plan's own command on this machine, which gave
  that receipt again in all 90 rows.
- The code check of this runner on a made-up world (`--smoke`), which reads no model's arrays.
- Not seen: either search, the vote or an impostor on the clean arrays, for any pair.

## known limits, written before the run

- The clean arrays are the mean of seven sentence frames chosen by one hand; another set could move the
  numbers. One extraction, on one machine; Phi-3.5-mini's states differ from June's in the fourth decimal
  for a reason that was not tested.
- The searches' settings were fixed on made-up data and on June's arrays' same-family pairs. They were not
  re-tuned here and must not be.
- Closed set, single words, ten models, one lab.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_clean_searches.py`, unmodified, writes
  `receipt_clean_searches.json`. A run that crashes is rerun whole. The receipt is committed whatever it
  says.
- Any change to a locked file, a setting, a bar or the arrays is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_clean_searches.py` `a19dd9bef916cc85e1db271a250f515fdd7988942441fedfb3092cbed8407e28`
- `telepathy_vote.py` `2a171a40a50995d16775cd5252dd2b3042140c9648f6e03a7bdd8490b37fcb6d`
- `run_vote.py` `27c37a8bb3e86b59fbbd930056968195562a40ffc56e6131369a5157ae86bdba`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `run_search.py` `b9be29cefa358699f94613e2f656e5ad3887e17ee965b5dd3b087b075b252b61`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The arrays: `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91` (the value `receipt_clean_reps.json` records).

The smoke check behind this seal (`run_clean_searches.py --smoke`: made-up "models", code check only) wrote
verdict `INVALID__smoke`; on that made-up world the told search read 0.898, the told-nothing search 0.898, the
vote 0.919, with 0.742 of anchors certified at 0.987 right and no impostor pair's share reaching an honest
pair's, the numbers `run_vote.py --smoke` gives on the same world. They test the code paths and say nothing
about any real model.
