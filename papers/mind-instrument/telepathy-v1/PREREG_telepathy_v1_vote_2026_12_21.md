# PREREG: telepathy v1, the network vote. Can a network of models correct its own dictionaries, tell which pairings to trust, and notice a model that holds other words, with no labels?

status: frozen 2026-12-21, after the three studies beside it ran (`RESULT_telepathy_v1_2026_12_21.md`,
`RESULT_telepathy_v1_search_2026_12_21.md`, `RESULT_telepathy_v1_landmarks_2026_12_21.md`) and before any
vote was computed on any real dictionary. What was seen is listed under "what was seen before this seal".
Every file the study runs is listed under "locked files" with its sha256.

One lab, one machine (a cloud container: 4 CPU cores, 15 GB, no GPU, numpy 2.5.3, no scipy, no torch).
Written by an AI agent working for the lab. Outside reruns: 0.

## why

Every accuracy in the three studies was read with the true pairing in hand. A pair of models that found a
dictionary without labels has no such key, and the search's own score does not certify what it found
(`checks_after_run.json`: a made-up receiver that shares only the design reaches an agreement of 0.8227).
`RESULT_telepathy_v1_landmarks` lists this under what it does not show: "that a pair can tell from the
inside whether its dictionary is right".

One way was tried on made-up data and dropped (`made_up_vote.py`, part 1): searching again in new hidden
orders and comparing. The search is close to deterministic, so its reruns agree with each other whether or
not the dictionary is right.

A second way uses what a pair alone lacks: the other models. With ten models every pair's dictionary can be
reached by many routes (directly, backwards, and through each third model), and the routes can be put to a
vote. The first study tried a network consensus on June's dictionaries and it gained nothing
(`NETWORK_NO_GAIN`); those dictionaries were 0.17 right. The told-nothing search's are 0.84 right on the
June words. This study asks three things of the vote on those dictionaries:

1. does it **correct** them (the receiver picks the sent word more often through the voted dictionary);
2. does it **certify** them (anchors on which the routes agree are paired right);
3. does it **notice an impostor** (a model that holds other words gets a low share).

## the vote (`telepathy_vote.py`)

For an ordered pair (a, b) and each of a's anchors, the opinions are: the pair's own dictionary; the
inverse of the dictionary found from b to a; and for every third model c, the route a to c to b and the
inverse route b to c to a read backwards. Each opinion is one vote, unweighted. The voted dictionary is the
one-to-one assignment with the most votes. An anchor's **share** is the fraction of opinions that agree
with its voted pairing; an anchor is **certified** when its share is at least 0.75. With ten models there
are 18 opinions per anchor; with five, 8.

The vote is computed with every model's anchors in its own private order and read in true order
afterwards, so no tie can be broken by position. It reads dictionaries and nothing else.

## what is voted on (`run_vote.py`)

- **The dictionaries are the sealed ones.** The 90 dictionaries of the June words and the 20 of the August
  bank that the told-nothing search found in `receipt_landmarks.json` are found again with the same seeds,
  and every pair's dictionary accuracy and top-1 is checked against that receipt. No dictionary is searched
  for anew or chosen.
- **J, the June words**: ten models, 96 anchors, 96 probes, 80 cross-family ordered pairs. **Gated.**
- **A, the August bank**: five models, 392 anchors, 70 probes, 16 cross-family ordered pairs. **Reported,
  gating nothing**: on a made-up network of five models the certified anchors were right 0.81 of the time,
  not 0.97 as with ten (below), so no bar is set there.
- **Impostors (June words).** Each of the ten models in turn is replaced by the same model holding the 96
  probe words in the place of the 96 anchor words: other words, in 8 other categories of 12, in the same
  model. The told-nothing search finds its 18 dictionaries with the nine honest models (both directions,
  hidden orders), and those are put to the vote with the honest models' sealed dictionaries. 180 impostor
  pairs in all. A pair's score is its mean share.

Seed 20261224.

## the decision

```gates
{"gates": {"G_recon": {"metric": "result.recon.ok", "op": ">=", "value": 1,
                       "power_basis": "the vote is on the sealed dictionaries only if all 110 rows of receipt_landmarks.json are found again exactly",
                       "metric_means": "1 if every ordered pair's dictionary accuracy and top-1, both word sets, equals its row in receipt_landmarks.json, else 0"},
           "G_gain": {"metric": "result.J.top1_gain_vote", "op": ">", "value": 0.0,
                      "power_basis": "on made-up networks of ten the vote raised dictionary accuracy by 0.07 to 0.08; the sign test over the 40 unordered cross-family pairs is reported and the mean decides",
                      "metric_means": "mean over the 80 cross-family ordered pairs of the June words of top-1 through the voted dictionary minus top-1 through the search's dictionary"},
           "G_cert": {"metric": "result.J.cert_ok", "op": ">=", "value": 1,
                      "power_basis": "on made-up networks of ten, anchors with a share of at least 0.75 were right 0.97 of the time and were 0.27 to 0.41 of all anchors; the bar is 0.95 right on at least 0.2 of anchors, so a certificate that covers almost nothing does not pass",
                      "metric_means": "1 if, over all anchors of the 80 cross-family ordered pairs of the June words, the anchors with a share of at least 0.75 are at least 0.2 of all anchors and at least 0.95 of them are paired right by the voted dictionary, else 0"},
           "G_imp": {"metric": "result.J.impostor_auc", "op": ">=", "value": 0.9,
                     "power_basis": "80 honest cross-family pairs against 180 impostor pairs; on made-up networks the two sets did not overlap (AUC 1.0) but the gap was narrow on uneven groups",
                     "metric_means": "the chance that the mean share of an honest cross-family pair of the June words is above the mean share of an impostor pair, ties counted half"}},
 "outcomes": [{"when": {"G_recon": false}, "verdict": "INVALID__dictionaries_not_reproduced"},
              {"when": {"G_gain": true, "G_cert": true, "G_imp": true}, "verdict": "NETWORK_VOTE__corrects__certifies__spots_impostors"},
              {"when": {"G_gain": true, "G_cert": true, "G_imp": false}, "verdict": "NETWORK_VOTE__corrects__certifies__misses_impostors"},
              {"when": {"G_gain": true, "G_cert": false, "G_imp": true}, "verdict": "NETWORK_VOTE__corrects__does_not_certify__spots_impostors"},
              {"when": {"G_gain": true, "G_cert": false, "G_imp": false}, "verdict": "NETWORK_VOTE__corrects__does_not_certify__misses_impostors"},
              {"when": {"G_gain": false, "G_cert": true, "G_imp": true}, "verdict": "NETWORK_VOTE__no_gain__certifies__spots_impostors"},
              {"when": {"G_gain": false, "G_cert": true, "G_imp": false}, "verdict": "NETWORK_VOTE__no_gain__certifies__misses_impostors"},
              {"when": {"G_gain": false, "G_cert": false, "G_imp": true}, "verdict": "NETWORK_VOTE__no_gain__does_not_certify__spots_impostors"},
              {"when": {}, "verdict": "NETWORK_VOTE__no_gain__does_not_certify__misses_impostors"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict.

## what each part would and would not license

- **corrects**: on the June words, ten models that each found their dictionaries pairwise do better by
  voting than alone. It would not say the vote helps a network of three or five (the August bank is
  reported), or a network where most dictionaries are wrong (the first study's consensus gained nothing on
  June's 0.17-right dictionaries).
- **certifies**: on the June words, an anchor on which at least three quarters of the routes agree is
  paired right at least 0.95 of the time, and such anchors are at least a fifth of all. A model could then
  act on a pairing without a key. It would not make the share a probability, and it says nothing about
  anchors below the line beyond their reported accuracy.
- **spots_impostors**: a model holding other words, one in ten, is told apart from honest cross-family
  pairs by its mean share. It would not cover an impostor holding near-synonyms of the anchors, a network
  where honest models are few, or a model that answers adversarially; the impostor here is passive.
- Every **no_gain / does_not_certify / misses_impostors** ships as written. A vote that cannot certify
  leaves the earlier limit standing.
- **INVALID**: no other number is read.

Reported in full, gating nothing: per pair and per word set, the search's and the vote's dictionary
accuracy and top-1, the true dictionary's top-1, the mean share, and certified counts at shares of 0.5,
0.75, 0.9 and 1.0; top-1 when the message is cut to the certified anchors only; the accuracy of anchors
below the line; the rank correlation of a pair's mean share with its dictionary accuracy; the sign test;
the vote on the June words with hops only through models of a third family (neither the sender's nor the
receiver's); per impostor pair, its mean share beside the honest pair in the same seat.

## the author's prior, written before the run

The vote will correct a little on the June words (made-up: dictionary 0.70 to 0.78; the code check's made-up
worlds: top-1 0.898 to 0.919) and certify: errors the search makes are mostly swaps inside a kind, and different
third models should swap differently. The weak point is systematic swaps, two near words that every model
confuses the same way; those would be certified and wrong, and the 0.95 bar could fail on them. The
impostor gate is the least sure. Words of other categories give the search a real structure to match (8
groups of 12 again), and where every honest model sends its "dog" to the impostor's same word, the routes
agree for a reason that is not a shared dictionary. On made-up data the honest and impostor shares did not
overlap, but there the impostor's points were random draws, and real words are not.

## what was seen before this seal

- Everything in `receipt.json`, `receipt_search.json`, `receipt_landmarks.json` and their RESULTs,
  including the accuracy of every dictionary this study votes on.
- `made_up_vote.py`, output in `made_up_vote.txt`. Part 1 (dropped): three searches of one made-up pair
  agree with each other on all anchors whether the pair shares its points (dictionary right on 0.81 and
  0.70) or not (right on 0.05 and 0.06). Part 2: on made-up networks of ten "models" of unequal noise the
  vote raised dictionary accuracy from 0.70 to 0.78 (even groups) and from 0.59 to 0.66 (uneven groups);
  anchors with a share of at least 0.75 were right 0.97 and 0.98 of the time and were 0.41 and 0.27 of all
  anchors; on a made-up network of five, 0.61 to 0.63, with certified anchors right 0.81 of the time.
  Part 3: with one model in ten replaced by an impostor holding other points from the same clusters,
  honest pairs' mean share was never below 0.57 (even) and 0.48 (uneven) and impostor pairs' never above
  0.47 and 0.46.
- The share line of 0.75, the unweighted vote and the use of both directions were chosen on those made-up
  networks. A weighted vote and a second round of voting were tried there, in a prototype that is not
  committed, and gave the same accuracy to within 0.015; they are not used.
- Not seen: a vote on any real dictionary, in either word set; any dictionary between an impostor and a
  real model.

## known limits, written before the run

- The gated numbers are on the June arrays, exposed to the bare-word template for 7 of 10 models by the
  lab's census. The sealed re-extraction (`PREREG_telepathy_v1_clean_reps_2026_12_21.md`) had not run when
  this was written. The August bank is clean and is reported, with five models.
- Same-family models help each other: inside a family the search's dictionaries are 0.97 right. The
  third-family-only vote is reported so the reader can see how much of the vote that is.
- The vote needs a network. Two models alone still cannot tell.
- The 70 August probes are not fresh (`ADDENDUM_battery_and_holdout_limits_2026_09_01.md`).

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_vote.py`, unmodified, writes
  `receipt_vote.json`. A run that crashes is rerun whole. The receipt is committed whatever it says.
- Any change to a locked file, a setting, a bar or the arrays is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `telepathy_vote.py` `2a171a40a50995d16775cd5252dd2b3042140c9648f6e03a7bdd8490b37fcb6d`
- `run_vote.py` `27c37a8bb3e86b59fbbd930056968195562a40ffc56e6131369a5157ae86bdba`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The smoke check behind this seal (`run_vote.py --smoke`: made-up "models" in both word sets, code check
only) wrote verdict `INVALID__smoke`; on those made-up worlds the vote took top-1 from 0.898 to 0.919 on the
ten-model set, certified 0.742 of anchors at 0.987 right, and no impostor pair's share reached an honest
pair's. Those numbers test the code paths and say nothing about any real model.
