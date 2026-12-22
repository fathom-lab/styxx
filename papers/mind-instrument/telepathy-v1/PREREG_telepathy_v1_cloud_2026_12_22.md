# PREREG: telepathy v1, first contact with a cloud fit. Two models that hold no anchor word in common fit their two clouds of anchors onto each other instead of pairing them one to one

status: frozen 2026-12-22 (UTC), before any reading of this plan was taken on the splits it scores. The
method was built on other splits of one of the two arrays, and what was seen there is listed in full under
"what was seen before this seal". Every file the study runs is listed under "locked files" with its sha256.

One lab, one machine (a cloud container: 4 CPU cores, numpy 2.5.3, no scipy, no torch). Written by an AI
agent working for the lab. Outside reruns: 0.

## why

First contact (`PREREG_telepathy_v1_contact_2026_12_22.md`, on main) gave each of two models a different
half of the anchor words, with no word in common, and kept the handshake unchanged. On the August bank a
word crossed for 7 of 16 pairs and for 9 it did not: mean 0.267, against 0.679 for a pairing chosen with
sight of both vocabularies. The write-up said the limit there was the search across models.

Looking at why (on practice splits, listed below): the old search climbs the agreement of the two distance
tables under a one-to-one pairing of anchors. When the two sides hold different words, no pairing is a
dictionary, and in the pairs that failed **a wrong pairing scored higher on that agreement than the sighted
one**. More searching cannot fix a score that prefers the wrong answer.

This plan tests a different handshake for that case (`telepathy_cloud.py`). Each side turns its own
distance table into coordinates. The handshake is a rotation of the sender's coordinates onto the
receiver's, chosen so that the two clouds of anchors lie on each other. Nothing is paired one to one. A
word is sent as before, as its distances to the sender's anchors; the receiver places it in the sender's
coordinates, rotates it into its own, and picks its own candidate in the nearest direction.

## what is run (`run_cloud.py`, numpy only, committed arrays)

Every row: two models, each holding a seeded half of the anchors, **no anchor word in common**. The
handshake reads the two anchor distance tables and nothing else.

**August bank (A)**: five models, 462 concepts. Each side holds 196 of the 392 anchors. The 70 probe
concepts are the candidates, held by both sides (chance 0.0143). Three seeded splits per ordered pair: 48
cross-family rows. The old handshake (`telepathy_landmarks.search`, then June's decoder) runs on the same
split in every cross-family row.

**Fresh arrays (F)**: the fifteen models of the forward test, each holding 576 words. Each side holds 144
of the 288 anchors (June's 96, the new kinds' 96, the drawn words' 96, mixed by the seeded split). The other
288 words are the candidates, held by both sides (chance 0.0035). One seeded split per ordered pair: 200
cross-family rows. The old handshake also runs on a seeded 40 of them.

Also read, gating nothing: June's decoder through the one-to-one pairing the rotation implies; random
rotations (chance); two ceilings that are not label-free (the sender pairs each of its anchors with the
receiver's nearest anchor in its own space, and that pairing gives a rotation, or is read by June's
decoder); the same model on both sides; same-family pairs.

## the decision

Means over cross-family rows.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "June's VOID-PIPELINE bar of 0.99: one model on both sides with the same anchors and the rotation that changes nothing must return every word; 5 rows on A and 15 on F; and no scored row may share an anchor word",
                      "metric_means": "1 if every model names at least 0.99 of the candidates when it is on both sides with the same anchors and the identity rotation, and no row's two sides share an anchor word; else 0"},
           "G_bank": {"metric": "result.A.top1", "op": ">=", "value": 0.5,
                      "power_basis": "chance is 1 in 70, 0.0143; first contact read 0.267 with the old handshake and 0.679 with a sighted pairing; the bar asks that most words cross; 48 cross-family rows of 70 words",
                      "metric_means": "August bank: mean share of the 70 candidate concepts the receiver picks right when the two models hold 196 anchors each with none in common, through the cloud fit"},
           "G_every": {"metric": "result.A.top1_min", "op": ">=", "value": 0.1429,
                       "power_basis": "ten times chance, the bar first contact and the interpreter used for 'a word crosses'; under the old handshake 9 of 16 rows were below it; the minimum is over 48 rows",
                       "metric_means": "August bank: the lowest row's share of candidates picked right"},
           "G_beats": {"metric": "result.A.gain_over_old_search", "op": ">=", "value": 0.15,
                       "power_basis": "the old handshake on the same 48 splits is the comparison; 0.15 is a little over a third of the gap between first contact's 0.267 and its sighted 0.679",
                       "metric_means": "August bank: mean top-1 through the cloud fit minus mean top-1 through the told-nothing search and June's decoder, on the same rows"},
           "G_fresh": {"metric": "result.F.top1", "op": ">=", "value": 0.25,
                       "power_basis": "chance is 1 in 288, 0.0035, so the bar is 72 times chance; the method never saw these arrays; 200 cross-family rows of 288 words",
                       "metric_means": "fresh arrays: mean share of the 288 candidate words the receiver picks right when the two models hold 144 anchors each with none in common, through the cloud fit"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_bank": true, "G_every": true, "G_beats": true, "G_fresh": true},
               "verdict": "CLOUD_FIT__a_word_crosses_for_every_pair_with_no_shared_anchor__beats_the_old_search__holds_on_arrays_it_never_saw"},
              {"when": {"G_bank": true, "G_every": true, "G_beats": true},
               "verdict": "CLOUD_FIT__a_word_crosses_for_every_pair_with_no_shared_anchor__beats_the_old_search__bank_only"},
              {"when": {"G_bank": true, "G_beats": true},
               "verdict": "CLOUD_FIT__most_words_cross_on_the_bank__not_for_every_pair"},
              {"when": {"G_beats": true},
               "verdict": "CLOUD_FIT__better_than_the_old_search__most_words_still_do_not_cross"},
              {"when": {}, "verdict": "CLOUD_FIT__no_better_than_the_old_search"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every
gate, whichever row is reached.

## what each row would and would not license

- **a_word_crosses_for_every_pair / beats_the_old_search**: on the bank, with no anchor word in common, the
  cloud fit carries most words, no row falls under ten times chance, and it is at least 0.15 above the old
  handshake on the same splits. It licenses "the search gap first contact reported is mostly a property of
  the old search's score, not of the models". It does **not** license: anything without anchors at all;
  anything about models that do not hold the candidate words (both sides still hold them); independence
  from the practice splits (same arrays, see below).
- **holds_on_arrays_it_never_saw / bank_only**: whether the same code, unchanged, also clears 0.25 on the
  fresh arrays. This is the only reading here on data the method was not built on.
- **most_words_cross_on_the_bank__not_for_every_pair**: the mean holds and some row does not.
- **better_than_the_old_search__most_words_still_do_not_cross**: a gain, short of the bar.
- **no_better_than_the_old_search**: a loss, shipped as one.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_bank | 0.85 | 0.6 to 0.7. The practice splits read 0.68 |
| G_every | 0.60 | the lowest practice row of 16 was 0.47; 48 rows give three times the chances of a miss, and a miss here is a row near zero |
| G_beats | 0.90 | a gain of 0.3 to 0.4 |
| G_fresh | 0.35 | 0.1 to 0.5. Nothing like it has been run. On June's words alone, with 48 anchors a side, the old handshake read 0.088; here each side has 144 anchors of three unlike sets, and the candidates are 288. The code check below read chance on its made-up fresh world, which lowered this from 0.45 |
| the top row | 0.22 | |

The author expects the cloud fit to stay well under the sighted rotation (0.89 on the practice splits).

## what was seen before this seal

All of it on the **August bank**, with a practice seed (990001) that this run does not use: one split for
each of the 16 cross-family ordered pairs, 196 anchors a side, none shared. The practice scripts were
scratch files and are not committed; what they showed:

- The old handshake on the first four practice rows read 0.71, 0.03, 0.03, 0.74. In the two failed rows
  the pairing it found scored 0.745 and 0.775 on the agreement it climbs; the sighted pairing scored 0.703
  and 0.666. Annealing from the sighted pairing drifted to a wrong one in one of the two.
- A rotation fitted on the sighted pairing, read by cosine in 32 dimensions, gave 0.84 to 0.99 on those
  rows (June's decoder through the same pairing 0.60 to 0.94).
- Rotations from random starts, refined by nearest neighbours, did not find the right fit (mean 0.19 on four
  rows). But the right fit had the lowest cloud distance in 16 dimensions in every row looked at.
- Starting from paired groups instead, and choosing by cloud distance in 16 dimensions: 0.545 over the 16
  rows, lowest 0.229. Three last fits were compared on those rows: one-to-one (0.589), nearest neighbours in
  fewer dimensions (not finished), and the weighted one (0.682, lowest 0.471). The weighted one was kept.
  **The method's settings were chosen on these 16 rows.**
- The module as locked here, on those 16 rows: 0.682, lowest 0.471; June's decoder through the implied
  pairing 0.587.
- Everything on main in this folder, including first contact's receipt (bank: 0.267 found, 0.679 sighted;
  June's words: 0.088) and the no-list study.
- Not seen: any split under this plan's seed; the cloud fit on the fresh arrays in any form; the cloud fit
  on June's words; first contact of any kind on the fresh arrays' new kinds or drawn words.

So the bank rows of this plan are new splits of arrays the method was tuned on: the same five models and
the same 392 anchors, cut differently. They are a fair test that the practice numbers were not luck of the
split, and not a test on new data. The fresh arrays are.

## known limits, written before the run

- Both sides hold the candidate words. The receiver picks from a closed list of 70 or 288.
- The two sides hold halves of one lab-chosen anchor list, so both clouds are drawn from the same set of
  concepts. Two models whose anchors come from different domains are not tested.
- Each side still shows its whole anchor distance table in the handshake, and the receiver uses the
  sender's table to place a sent word.
- The fit is a rotation in 32 dimensions of classical-scaling coordinates. Nothing here says it is the
  best such handshake; it is the first one tried that the practice rows did not break.
- Five and fifteen small models, one extraction of each array, one lab.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_cloud.py`, unmodified, writes
  `receipt_cloud.json`. A run that crashes is resumed from its cache of finished rows or rerun whole; every
  draw is seeded and a row does not depend on any other row. The receipt is committed whatever it says.
- Any change to a locked file, a bar, a seed or a split rule is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.
- Anything done between this seal and the run that touches these arrays is written into the RESULT.

## locked files (sha256)

- `run_cloud.py` `54275f690c7a2bf4b54cde41d1c827fea815b9314b16e1bb378feadeef162f23`
- `telepathy_cloud.py` `9c7a4d3660ed1c13470e70198f267c952f18319b059d872634fb5bad72f35914`
- `run_nolist.py` `80163c0700ef3c4388a7e66aab93aed90ed634f50e1e13cf277ce56b18a0a150`
- `run_forward.py` `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The arrays: `reps_fresh.npz` `ac4f2ac897cdf78d0478539db3f0d97496196c28c12814ce06d6671db286b27e`, `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91`, `dictionaries_forward.npz` (loaded with the fresh arrays and not used; the receipt records its sha256) and the five August files `run_landmarks.A_FILES` names.

The smoke check behind this seal (`run_cloud.py --smoke`: made-up "models" on two made-up word sets, code
check only) wrote verdict `INVALID__smoke`. On the made-up five-model bank (100 anchors a side, none shared,
40 candidates): the cloud fit 0.453 over 16 rows (lowest 0.025; the old handshake 0.069 on the 4 rows
that ran it, the sighted rotation 0.797, random rotations 0.030). On the made-up six-model fresh world (144
anchors a side, 288 candidates): the cloud fit 0.004, **at chance** (0.0035), with the sighted rotation at 0.608.
That made-up world is 32 equal lumps at random centres plus scattered points, which gives a cloud with little
shape to fit; it shows the code path can fail honestly and says nothing about any real model, in either
direction. The identity control named every word in all 11 rows and no row shared an anchor.
