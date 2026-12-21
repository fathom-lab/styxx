# PREREG: telepathy v1, the search. Does a two-level search get past June's wall on cross-family pairs?

status: frozen 2026-12-21, after the sealed study beside it ran (`RESULT_telepathy_v1_2026_12_21.md`) and
before the search was run on any cross-family pair. What was seen is listed under "what was seen before
this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab, one machine (a cloud container: 4 CPU cores, 15 GB, no GPU, numpy 2.5.3, no scipy, no torch).
Written by an AI agent working for the lab. Outside reruns: 0.

## why

The sealed study found, on the June arrays, that the true dictionary between two models outscores the one
June's finder reaches in 80 of 80 cross-family pairs (0.9585 against 0.6925 on June's own criterion), and
that June's refinement, started at the truth, stays there. The receiver picks the sent word 0.1441 of the
time through June's dictionary and 0.8322 through the true one. The wall is the search. This study asks
whether a search built for the shape of the problem gets past it, with no label.

## the search (`telepathy_search.py`)

It reads the two models' 96 x 96 anchor distance matrices and nothing else. It is told that the anchors
come in 8 groups of 12, the battery's design (June's matcher v1 was told the same). It is told no word, no
group's name and no group's members.

1. Each model's anchors are split into 8 groups of 12 from that model's own distances.
2. All 40320 ways of pairing the two models' groups are scored by the agreement of the two 8 x 8 tables of
   mean distances between groups. The best 6 are kept.
3. For each kept pairing, words are paired inside each pair of groups by their mean distances to the 8
   groups; then June's refinement, 300 sweeps of low-temperature annealing over swaps, and June's
   refinement again.
4. Among those 6 candidates and June's own dictionary for the pair, the one with the highest agreement
   between the two distance matrices (their correlation at the dictionary) is returned. The choice reads no
   label, and June's dictionary is always a candidate.

Both models' anchors are put in a hidden order before the search and the result is put back for scoring.
Every setting (6 pairings, 300 sweeps, the temperatures, 16 coordinates, 8 starts) was fixed before the
development run below and not changed after it. The message and the receiver's decoding are June's,
unchanged.

## the run (`run_search.py`)

The sealed study's replay gives June's dictionary for each of the 90 ordered pairs and re-derives June's 90
rows. The search runs on each ordered pair; the same probe messages are decoded through its dictionary.
Self-pair control: the search on each model against its own copy in a hidden order. Seed 20261222.

## the decision

```gates
{"gates": {"G_recon": {"metric": "result.recon.ok", "op": ">=", "value": 1,
                       "power_basis": "the baseline is June's only if June's 90 rows are re-derived exactly",
                       "metric_means": "1 if all 90 rows of telepathy_v0_result.json are re-derived exactly, else 0"},
           "G_pipe": {"metric": "result.pipe.ok", "op": ">=", "value": 1,
                      "power_basis": "June's VOID-PIPELINE bar of 0.99, for the search, on all ten models",
                      "metric_means": "1 if the search recovers >= 0.99 of every model's anchors from its own copy in a hidden order, else 0"},
           "G_S_gain": {"metric": "result.S.top1_gain", "op": ">", "value": 0.0,
                        "power_basis": "the search must decode better than June's dictionary on June's own gate reading",
                        "metric_means": "mean cross-family top1 through the search's dictionaries minus the same mean through June's (0.1441)"},
           "G_S_sign": {"metric": "result.S.sign_p", "op": "<", "value": 0.05,
                        "power_basis": "40 unordered cross-family pairs, each the mean of its two directions; a two-sided sign test reaches p < 0.05 from 27 of 40",
                        "metric_means": "two-sided exact sign test over the 40 unordered cross-family pairs of search top1 against June's top1, ties left out"},
           "G_S_half": {"metric": "result.S.top1", "op": ">=", "value": 0.4161,
                        "power_basis": "half of 0.8322, what the true dictionary delivers on these arrays (receipt.json, T1.oracle_top1); a search that has passed the wall recovers at least half of what lies behind it",
                        "metric_means": "mean cross-family top1 through the search's dictionaries"}},
 "outcomes": [{"when": {"G_recon": false}, "verdict": "INVALID__v0_not_rederived"},
              {"when": {"G_pipe": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_S_gain": true, "G_S_sign": true, "G_S_half": true},
               "verdict": "WALL_PASSED__search_reaches_half_of_the_true_dictionary"},
              {"when": {"G_S_gain": true, "G_S_sign": true},
               "verdict": "SEARCH_HELPS__short_of_half_of_the_true_dictionary"},
              {"when": {}, "verdict": "SEARCH_NO_GAIN"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict.

## what each row would and would not license

- **WALL_PASSED**: on the June arrays, a label-free search told only the battery's design finds
  cross-family dictionaries through which the receiver picks the sent word at least 0.4161 of the time,
  against June's 0.1441. It would not license: a claim about arrays without the bare-word template (the
  second sealed plan); a claim about word sets that do not come in equal groups, since the search is told
  the group design; or "telepathy" as anything but June's protocol.
- **SEARCH_HELPS**: better than June's dictionary in most pairs and short of half of the true dictionary.
- **SEARCH_NO_GAIN**: what worked inside families does not carry across them. The loss ships.
- **INVALID rows**: no other number is read.

Reported in full, gating nothing: per pair, the search's dictionary accuracy, kind accuracy and every
reading; the agreement score at the search's, June's and the true dictionary; which candidate was chosen;
how pure the found groups are; and the same-family pairs, which were the development set and are not a
result.

## the author's prior, written before the run

WALL_PASSED, with real doubt about how far. Inside families the search found 0.972 of the dictionary where
June's finder found 0.350. Across families the true dictionary scores 0.94 or more on June's criterion in
every pair, so the target is there; whether groups pair up as cleanly between a GPT-2 and a Phi as between
two Qwens is not known. A cross-family top-1 between 0.4 and 0.8 would not surprise the author.

## what was seen before this seal

- Everything in `receipt.json` and `RESULT_telepathy_v1_2026_12_21.md`, including June's per-pair readings
  and the true dictionary's score in every cross-family pair.
- The search on made-up data (noisy rotations of one hidden clustered set; no model's arrays). In a
  prototype with these settings, not committed: dictionary accuracy 0.47 to 0.92 where June's finder gave
  0.03 to 0.28, over 8 made-up pairs. With the locked files, `run_search.py --smoke` (ten made-up
  "models"): top-1 0.898 against 0.458, dictionary accuracy 0.874 against 0.281, 40 of 40 pairs better,
  every self-pair at 1.0, verdict `INVALID__smoke`. Before the prototype, plain annealing from June's
  dictionary and from random starts, which reached the truth in some made-up worlds and not in others;
  that led to the two-level design.
- **The search on the 10 same-family ordered pairs of the June arrays** (`run_search.py --dev`, twice, the
  second time with the locked files; no setting changed between them): dictionary accuracy 0.972 against
  June's 0.350, top-1 0.975 against 0.4625; every found group was one true category in every model
  involved. That is development, and those 10 pairs are not part of the gate.
- Not seen: the search, the grouping, the group pairing or any part of them on any cross-family pair.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_search.py`, unmodified, writes
  `receipt_search.json`. A run that crashes is rerun whole. The receipt is committed whatever it says.
- Any change to a locked file, a setting, a bar or the arrays is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `run_search.py` `b9be29cefa358699f94613e2f656e5ad3887e17ee965b5dd3b087b075b252b61`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`
