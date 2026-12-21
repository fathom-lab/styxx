# PREREG: telepathy v1. Does the word cross between two models, or only its kind, what holds the channel back, and does a network of models agree on a better dictionary?

status: frozen 2026-12-21, before any number of this study was computed on any model's representations.
What was run before this seal is listed under "what was seen before this seal". Every file the study runs is
listed under "locked files" with its sha256; a change to any of them after this seal is an amendment, sealed
with what had been seen.

One lab, one machine (a cloud container: 4 CPU cores, 15 GB, no GPU, numpy 2.5.3, no scipy, no torch).
Written by an AI agent working for the lab. Outside reruns: 0.

## what "telepathy" means here

The word is the lab's name for one protocol, `PREREG_telepathy_v0_2026_06_10.md` in the folder above, and
nothing more. Two language models each hold their own representations of 96 anchor words. A dictionary
between the two sets of anchors is found from the two models' anchor-to-anchor distances alone, with no
labels. The sender then encodes a new word, one of 96 probe words that are not anchors, as its 96 distances
to the sender's own anchors, and sends those 96 numbers. The receiver reads them through the dictionary and
picks, among its own 96 candidate words, the one whose distances to its own anchors correlate best. No
claim is made about people, brains or anything that is not two sets of stored arrays.

## why

The June study passed its gate: over cross-family pairs of ten models, the receiver picked the sent word
0.1441 of the time against a chance of 0.0104, and 0.8322 of the time when it was handed the true
dictionary (`telepathy_v0_result.json`). Three things have happened to that result since, all in this
repository, and none has been tested on it:

1. **Kind and word were never separated.** The anchors are 8 categories of 12 words and so are the probes.
   The lab's November erratum (`papers/real-convergence/ERRATUM_real_convergence_2026_11_10.md`) found that
   most of the agreement between models on such word sets is agreement about categories: shuffling words
   inside their own category left 0.63 to 0.69 of a raw agreement of 0.88 to 0.93. The June null for
   telepathy v0 was a dictionary scrambled over all 96 anchors. It cannot tell a channel that carries the
   word from a channel that carries the word's category.
2. **The wall was named and never measured.** June's three findings (`FINDING_telepathy_v0`,
   `FINDING_gavagai_scale`, `FINDING_matcher_v1`) conclude that the dictionary finder is the bottleneck
   and that the indeterminacy of translation at this scale "is a property of the interpreter's
   algorithm". That sentence says a better search would find a better dictionary. It holds only if the
   true dictionary scores higher than the found one on the criterion the search climbs. Nobody compared
   the two scores.
3. **Every dictionary was found by two models alone.** June had ten models and 90 pairwise dictionaries,
   each found without reference to the others. If two models' dictionary is wrong in places where the
   route through a third is right, the ten can correct one another, with no label. That was not tried.
4. **The extraction is exposed.** The same erratum and its census
   (`CENSUS_start_token_exposure_2026_11_10.md`, row 5) list `run_telepathy_v0.py` among the scripts that
   average in a bare-word template, for 7 of its 10 models. This study cannot fix that: it has no models.
   It reports its readings by tokenizer class, and a second preregistration sealed beside this one
   (`PREREG_telepathy_v1_clean_reps_2026_12_21.md`) locks the re-extraction for a machine that has them.

## the data

`papers/mind-instrument/telepathy_reps.npz`, as committed: ten models, 192 rows each (the 96 anchors of
`styxx.mind.BATTERY`, then the 96 probes of `run_telepathy_v0.PROBES`), sha256
`ca7295cf96bff6f13ca4e8cd59265e93981b8047eba9e657af60c3e01c03e614`. Nothing is collected and no model is loaded. 80 of the 90
ordered pairs of models are cross-family (families as in `run_gavagai_v0.FAMILY`); every gate reads the
mean over those 80.

## the run (`run.py`, `telepathy_lib.py`)

1. **v0, replayed.** `telepathy_lib.py` ports `profiles`, `decode_acc` and `translate` from the June runners, with
   its own assignment solver in place of scipy's. `run.py` replays the June loop draw for draw (seed 0) to
   get the same dictionary for each ordered pair, and re-derives every row of `telepathy_v0_result.json`.
2. **Readings.** For each ordered pair and each dictionary, from the 96 x 96 score matrix:
   `top1` and `top5` (June's), `kind` (the picked word is in the sent word's category; chance 1/8), and
   **`within_kind`**: among the 12 candidates of the sent word's own category, the best-scored one is the
   sent word (chance 1/12). `within_kind` is the reading of the word once its kind is given.
3. **Broken channel** (June's null): the dictionary replaced by a random permutation with no fixed point.
4. **Kind scramble**: v0's dictionary followed by a permutation that sends every receiver anchor to
   another anchor of its own category. It keeps, for every sender anchor, which category v0's dictionary
   sent it to, and removes which word.
5. **Nulls as means.** Each of 1000 draws gives every cross-family pair its own scrambled dictionary; the
   null value is the mean reading over the 80 pairs, as for the observed value. p = (1 + draws at or above
   the observed mean) / 1001.
6. **The criterion at two dictionaries.** v0's refinement assigns anchors by the correlation between the
   sender's row of distances and the receiver's row read through the current dictionary. Its criterion at
   a dictionary is the mean of that correlation over the 96 anchors (the "label-free objective" of
   `FINDING_matcher_v1`). It is computed for each cross-family ordered pair at the dictionary v0 found and
   at the true dictionary.

7. **The network consensus** (`telepathy_lib.net_consensus`). v0's 90 pairwise dictionaries, each model's
   anchors in a hidden order, are stacked into one symmetric matrix of 960 rows; its top 96 eigenvectors
   give every model's anchors a shared set of coordinates (permutation synchronisation: Pachauri, Kondor
   and Singh, NeurIPS 2013), and each ordered pair is matched again in those coordinates. It has no
   setting to tune and reads no label. The same message is then decoded through the consensus dictionary.
   It uses all ten models, same-family ones included, so its dictionary for a pair is no longer the work of
   that pair alone.

Seeds: 20261221 for this study's draws, 0 for the replay of June's.

## the decision

```gates
{"gates": {"G_recon": {"metric": "result.recon.ok", "op": ">=", "value": 1,
                       "power_basis": "the ports are the June apparatus only if they return June's numbers; 90 rows of four readings each, compared at the four decimals the June receipt stores",
                       "metric_means": "1 if all 90 rows of telepathy_v0_result.json (top1, top5, oracle_top1, oracle_top5) are re-derived exactly, else 0"},
           "G_pipe": {"metric": "result.pipe.ok", "op": ">=", "value": 1,
                      "power_basis": "June's VOID-PIPELINE control (bar 0.99), on all ten models instead of the first",
                      "metric_means": "1 if every model decodes itself at >= 0.99 with the true dictionary and the dictionary finder recovers >= 0.99 of each model's anchors from its own copy in a hidden order, else 0"},
           "G_K1_bar": {"metric": "result.K1.within_kind", "op": ">=", "value": 0.1667,
                        "power_basis": "twice the chance of 1/12; 80 ordered pairs of 96 probes each, so a mean at chance has a standard error near 0.003 if trials were independent and the bar sits far outside it",
                        "metric_means": "mean over the 80 cross-family ordered pairs of within_kind under v0's dictionary"},
           "G_K1_null": {"metric": "result.K1.p_broken", "op": "<", "value": 0.01,
                         "power_basis": "1000 draws of the broken channel; the smallest reachable p is 1/1001",
                         "metric_means": "p of the observed mean within_kind against the broken-channel means"},
           "G_K2": {"metric": "result.K2.p_kind_scramble", "op": "<", "value": 0.01,
                    "power_basis": "1000 kind scrambles of v0's dictionaries; the smallest reachable p is 1/1001. A dictionary whose word-level pairing does no work decodes as well after the scramble as before",
                    "metric_means": "p of the observed mean top1 (v0's dictionary) against the mean top1 of its kind scrambles"},
           "G_I_search": {"metric": "result.I1.share_truth_higher", "op": ">=", "value": 0.9,
                          "power_basis": "72 of 80 ordered pairs; under a coin flip per pair the chance of 72 or more is below 1e-13",
                          "metric_means": "share of the 80 cross-family ordered pairs where the criterion at the true dictionary is strictly above the criterion at the dictionary v0 found"},
           "G_I_objective": {"metric": "result.I1.share_truth_higher", "op": "<=", "value": 0.1,
                             "power_basis": "8 of 80 or fewer; the mirror of G_I_search",
                             "metric_means": "the same share, read from the other side"},
           "G_net_gain": {"metric": "result.NET.top1_gain", "op": ">", "value": 0.0,
                          "power_basis": "the consensus dictionary must decode better than v0's on the gate June used, mean cross-family top-1",
                          "metric_means": "mean cross-family top1 through the consensus dictionaries minus the same mean through v0's pairwise dictionaries"},
           "G_net_sign": {"metric": "result.NET.sign_p", "op": "<", "value": 0.05,
                          "power_basis": "40 unordered cross-family pairs, each the mean of its two directions, as in June's matcher v1 gate; a two-sided sign test reaches p < 0.05 from 27 of 40",
                          "metric_means": "two-sided exact sign test over the 40 unordered cross-family pairs of consensus top1 against v0 top1, ties left out"}},
 "outcomes": [{"when": {"G_recon": false}, "verdict": "INVALID__v0_not_rederived"},
              {"when": {"G_pipe": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_K2": true, "G_I_search": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "WORD_CROSSES__dictionary_carries_words__SEARCH_LIMITED__NETWORK_HELPS"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_K2": true, "G_I_search": true}, "verdict": "WORD_CROSSES__dictionary_carries_words__SEARCH_LIMITED__NETWORK_NO_GAIN"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_K2": true, "G_I_objective": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "WORD_CROSSES__dictionary_carries_words__OBJECTIVE_LIMITED__NETWORK_HELPS"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_K2": true, "G_I_objective": true}, "verdict": "WORD_CROSSES__dictionary_carries_words__OBJECTIVE_LIMITED__NETWORK_NO_GAIN"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_K2": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "WORD_CROSSES__dictionary_carries_words__WALL_MIXED__NETWORK_HELPS"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_K2": true}, "verdict": "WORD_CROSSES__dictionary_carries_words__WALL_MIXED__NETWORK_NO_GAIN"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_I_search": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "WORD_CROSSES__dictionary_carries_kinds_only__SEARCH_LIMITED__NETWORK_HELPS"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_I_search": true}, "verdict": "WORD_CROSSES__dictionary_carries_kinds_only__SEARCH_LIMITED__NETWORK_NO_GAIN"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_I_objective": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "WORD_CROSSES__dictionary_carries_kinds_only__OBJECTIVE_LIMITED__NETWORK_HELPS"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_I_objective": true}, "verdict": "WORD_CROSSES__dictionary_carries_kinds_only__OBJECTIVE_LIMITED__NETWORK_NO_GAIN"},
              {"when": {"G_K1_bar": true, "G_K1_null": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "WORD_CROSSES__dictionary_carries_kinds_only__WALL_MIXED__NETWORK_HELPS"},
              {"when": {"G_K1_bar": true, "G_K1_null": true}, "verdict": "WORD_CROSSES__dictionary_carries_kinds_only__WALL_MIXED__NETWORK_NO_GAIN"},
              {"when": {"G_K2": true, "G_I_search": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "WORD_NOT_SHOWN__dictionary_carries_words__SEARCH_LIMITED__NETWORK_HELPS"},
              {"when": {"G_K2": true, "G_I_search": true}, "verdict": "WORD_NOT_SHOWN__dictionary_carries_words__SEARCH_LIMITED__NETWORK_NO_GAIN"},
              {"when": {"G_K2": true, "G_I_objective": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "WORD_NOT_SHOWN__dictionary_carries_words__OBJECTIVE_LIMITED__NETWORK_HELPS"},
              {"when": {"G_K2": true, "G_I_objective": true}, "verdict": "WORD_NOT_SHOWN__dictionary_carries_words__OBJECTIVE_LIMITED__NETWORK_NO_GAIN"},
              {"when": {"G_K2": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "WORD_NOT_SHOWN__dictionary_carries_words__WALL_MIXED__NETWORK_HELPS"},
              {"when": {"G_K2": true}, "verdict": "WORD_NOT_SHOWN__dictionary_carries_words__WALL_MIXED__NETWORK_NO_GAIN"},
              {"when": {"G_I_search": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "KIND_ONLY__SEARCH_LIMITED__NETWORK_HELPS"},
              {"when": {"G_I_search": true}, "verdict": "KIND_ONLY__SEARCH_LIMITED__NETWORK_NO_GAIN"},
              {"when": {"G_I_objective": true, "G_net_gain": true, "G_net_sign": true}, "verdict": "KIND_ONLY__OBJECTIVE_LIMITED__NETWORK_HELPS"},
              {"when": {"G_I_objective": true}, "verdict": "KIND_ONLY__OBJECTIVE_LIMITED__NETWORK_NO_GAIN"},
              {"when": {"G_net_gain": true, "G_net_sign": true}, "verdict": "KIND_ONLY__WALL_MIXED__NETWORK_HELPS"},
              {"when": {}, "verdict": "KIND_ONLY__WALL_MIXED__NETWORK_NO_GAIN"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. A verdict has four parts: the
word (K1), the dictionary (K2), the wall (I) and the network. Its last part is **NETWORK_HELPS** when
`G_net_gain` and `G_net_sign` both hold and **NETWORK_NO_GAIN** otherwise.

## what each part of a verdict would and would not license

- **WORD_CROSSES**: over v0's label-free channel, on these stored arrays, the receiver tells the sent word
  from the 11 other words of its category at twice chance or better. It would not license a claim about
  sentences, about models outside these ten, or about arrays extracted without the bare-word template.
- **WORD_NOT_SHOWN** and **KIND_ONLY**: the reading of the word inside its kind did not clear twice chance,
  or did not beat the broken channel. June's 0.1441 would then be read as: the channel carries which kind
  of thing was sent, and this study does not show it carrying which thing. The June finding's sentences
  that say novel content or abstract thoughts cross (`FINDING_telepathy_v0_2026_06_10.md`, "Result" T3 and
  "What this establishes") would need a dated note; this study edits no June file.
- **dictionary_carries_words**: v0's dictionary decodes better than the same dictionary with its word-level
  pairing scrambled inside categories, so the words it pairs matter. **dictionary_carries_kinds_only**: it
  does not; what v0's dictionary contributes to the decode is its category-level pairing.
- **SEARCH_LIMITED**: in at least 72 of 80 pairs the true dictionary scores higher on v0's own criterion
  than the dictionary v0 found. June's sentence stands on these arrays: the found dictionary is not the
  criterion's best, and the truth is one dictionary that scores higher. It does not say the truth is the
  criterion's best, or that a search that finds it is easy.
- **OBJECTIVE_LIMITED**: in at most 8 of 80 pairs. The dictionary v0 found already scores at least as high
  as the truth, so no search of that criterion recovers the truth from distances among 96 anchors, and
  June's sentence would be withdrawn for this criterion: the limit would be in what these distances
  determine, not in the algorithm.
- **WALL_MIXED**: neither. Reported as the share, with no reading built on it.
- **NETWORK_HELPS**: ten models, sharing only label-free pairwise dictionaries, settle on dictionaries that
  decode better than the ones each pair found alone, in most pairs. It would not license a claim that the
  gain comes from unrelated models: same-family models are in the network. **NETWORK_NO_GAIN**: at
  this accuracy of the pairwise dictionaries, agreement across models adds nothing that shows in the
  decode. A gain in the mean that fails the sign test is reported as not shown.
- **INVALID rows**: the ports are not the June apparatus, or the pipeline fails on a model against itself.
  No other number is read.

## reported in full, gating nothing

Per ordered pair: every reading under v0's dictionary and under the true one, the dictionary's accuracy and
kind accuracy, the criterion and the raw agreement of the two distance matrices at both dictionaries, and
the dictionary v0's refinement settles on when it is started at the truth. Over cross-family pairs: the
three null distributions for all four readings, including the true dictionary under a kind scramble (what
a dictionary that knew only kinds would deliver); readings by probe category; and readings by tokenizer
class: both models put a start token before the text (Llama-3.2-1B and 3B, measured by the erratum;
gemma-2-2b, assumed from its published tokenizer settings and not checked on any lab machine), one does,
neither does. With 4 ordered cross-family pairs in the first class, that table decides nothing.

## the author's prior, written before the run

G_K1 passes: with top-1 at 0.144 and top-5 at 0.387, a within-kind reading between 0.2 and 0.3 is likely.
G_K2 passes, with less confidence: v0's dictionary pairs 0.166 of anchors exactly and 0.383 by kind
(`gavagai_v0_result.json`, on the 96-word arrays), so the scramble removes little. On the wall the author
leans SEARCH_LIMITED, because on made-up data the truth always outscored the found dictionary, and holds
that weakly: made-up data has no reason to share the failure of real models. On the network the author
leans NETWORK_NO_GAIN: on made-up data the consensus helped where pairwise dictionaries were about
half right and not where they were as poor as June's cross-family ones.

## what was seen before this seal

- The committed June receipts and findings named above, including every per-pair value in them.
- `python run.py --prefreeze`, which computes the two controls and nothing else: all 90 June rows
  re-derived (90 of 90 equal), and every self-pair control at 1.0.
- Made-up data only (noisy rotations of one hidden set of clustered points; no model's arrays):
  - two other dictionary finders, each meant as an arm against v0's (a relaxed quadratic-assignment
    search, and the Wasserstein-Procrustes discoverer of `papers/disjoint-worlds`). Neither did better
    than v0's finder at any noise level tried and neither became an arm: `dropped_arms.py` holds them and
    re-runs every made-up-data number named here. Its output on the build machine is
    `dropped_arms_made_up_data.txt`.
  - the network consensus against the pairwise dictionaries it is built from, ten made-up models: 0.673
    against 0.555 where pairs were about half right, 0.252 against 0.238 and 0.112 against 0.115 where
    they were poorer. It was kept as a gated part because it did better somewhere.
  - the criterion at the truth and at the found dictionary, on 12 made-up pairs: the truth scored higher
    in 12 of 12, and refinement started at the truth stayed at the truth. The best of 33 starts picked by
    the criterion raised the accuracy in 0 of 12 and lowered it in 1.
- Not seen: `within_kind`, `kind`, any kind scramble, the criterion, or any other new reading on any
  model's arrays. The second preregistration was sealed in the same commit, before this run.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run.py`, unmodified, writes `receipt.json`. A run
  that crashes is rerun whole. The receipt is committed whatever it says, with a RESULT beside it.
- `run.py` refuses to overwrite a receipt.
- Any change to a locked file, to the arrays, to a bar or to the number of draws is an amendment, sealed
  with `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The smoke check behind this seal (`run.py --smoke`: ten made-up "models", noisy rotations of one hidden set
of points, code check only) wrote verdict `INVALID__smoke`. On that made-up world the within-kind reading was
0.533, the kind scramble cut top-1 from 0.458 to 0.310, the truth outscored the found dictionary in 80 of
80 pairs, and the network consensus raised top-1 by 0.033 (28 of 40 pairs better). Those numbers test the
code paths and say nothing about any real model.
