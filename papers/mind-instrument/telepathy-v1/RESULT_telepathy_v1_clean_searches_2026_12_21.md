# RESULT: telepathy v1 on the clean arrays. The searches, the vote, the certificate and the impostor reading all hold without the bare-word template, and every accuracy is higher than it was on June's arrays

Fathom Lab, 2026-12-21. Scored against `PREREG_telepathy_v1_clean_searches_2026_12_21.md`, sealed at commit
`ce988679` (seal line 11 of `prereg-ci.seals.jsonl`) and pushed before the run. Receipt:
`receipt_clean_searches.json`. One run, 856 seconds on 4 CPU cores, numpy only, from the committed arrays
`reps_clean.npz` of the sealed clean re-extraction (`RESULT_telepathy_v1_clean_reps_2026_12_21.md`). No
model was loaded here; the arrays were extracted on the lab's laptop by another session. One lab, written
by an AI agent working for the lab. Outside reruns: 0.

## verdict: `CLEAN_ARRAYS__searches_hold__vote_corrects_certifies_and_spots_impostors`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. All six gates are true.

The control held. June's finder was replayed on the clean arrays and all 90 rows of
`receipt_clean_reps.json` came out equal; the array file hashes to the value that receipt records; both
searches recover every model's anchors from its own hidden copy (1.000 and 1.000).

What was run: the locked job functions of the three June-array studies, with the same seeds, on the clean
arrays. No setting, bar or line was changed. Means over the 80 cross-family ordered pairs:

| reading | June's arrays | **clean arrays** | sealed gate on the clean arrays |
|---|---|---|---|
| June's finder (the June gate), top-1 | 0.1441 | 0.2000 | (the clean re-extraction's own plan) |
| the true dictionary, top-1 | 0.8322 | 0.8969 | |
| **the told search**, top-1 | 0.7949 | **0.8574** | 0.956 of the true dictionary; bar 0.5: **true** |
| **the told-nothing search**, top-1 | 0.7757 | **0.8453** | 0.943 of the true dictionary; bar 0.5: **true** |
| **the network vote**, top-1 | 0.8083 | **0.8775** | gain 0.0322 over the search; bar above 0: **true** |
| anchors paired right: told; told-nothing; vote | 0.8906; 0.8444; 0.9150 | 0.8965; 0.8599; 0.9284 | |
| anchors with a share of at least 0.75 ("certified") | 0.682 of all | 0.691 of all | at least 0.2: **true** |
| certified anchors that are paired right | 0.9924 (5194 of 5234) | **0.9977** (5292 of 5304) | at least 0.95: **true** |
| impostor pairs told from honest pairs (AUC) | 1.0 | **1.0** | at least 0.9: **true** |
| lowest honest share; highest impostor share | 0.733; 0.277 | 0.769; 0.385 | |

## 1. the searches hold

- The told search reads 0.8574, against 0.2000 for June's finder on the same arrays: better in all 40
  unordered cross-family pairs. 26 of 80 dictionaries are right in all 96 anchors (24 on June's arrays).
- The told-nothing search reads 0.8453: better than June's finder in all 40 pairs; 12 of 80 dictionaries
  fully right (6 on June's arrays). It gives up 0.012 to the search that is told the eight groups.
- Every one of the 80 pairs clears half of what the true dictionary delivers, for both searches. The lowest
  pair of the told-nothing search is Phi-3.5-mini to gpt2 at 0.5625 (0.2500 on June's arrays; its true
  dictionary delivers 0.6146); of the told search, gpt2 to Phi-3.5-mini at 0.5312.
- Pair by pair against June's arrays, the told-nothing search is higher in 52 of 80 ordered pairs, lower in
  24, level in 4 (mean +0.070). The told search: 53 higher, 16 lower. The largest drops are 0.083 (pythia-410m
  to Qwen2.5-3B, 0.8125 to 0.7292) for the told-nothing search and 0.115 for the told search.
- Most of the rise is two models. Mean top-1 of the told-nothing search over the pairs a model is in:
  Phi-3.5-mini 0.605 to 0.794, gpt2-large 0.662 to 0.837; the other eight move by 0.01 to 0.07. gpt2 stays
  the weakest partner (0.693 to 0.710).

## 2. the vote corrects

- Top-1 rises from 0.8453 to 0.8775 and closes 0.62 of the gap the search left to the true dictionary. Of
  the 40 unordered pairs 33 are better, 5 worse, 2 level (sign test p = 0.000004). On June's arrays: 34, 2, 4.
- Anchors paired right rise from 0.860 to 0.928.
- Not every reading improves. 11 of 80 ordered pairs decode worse through the voted dictionary (largest
  loss 0.052), and the vote leaves fewer dictionaries right in all 96 anchors than the search found: 6
  against 12. On June's arrays it was the other way (16 against 6). The vote lifts the weak pairs and takes
  a little from the best ones.
- Through third families only (no route through a relative of either model): 0.8727.

## 3. the share certifies

- 5304 of 7680 anchors have a share of at least 0.75 and 5292 of them are paired right: **0.9977**. The 12
  that are certified and wrong sit in 6 ordered pairs, all with gpt2 or gpt2-large on one side.
- At a share of 0.9 or more: 3636 anchors, **none wrong**. At 1.0: 2958, none wrong. At 0.5: 7011 at 0.964.
- Every pair has between 0.60 and 0.79 of its anchors certified. Anchors under the line are right 0.774 of
  the time.
- A pair's mean share tracks how right its dictionary is with a rank correlation of 0.615 (0.455 on June's
  arrays).

## 4. an impostor is told apart

- Each model in turn held its 96 probe words in the place of its 96 anchor words. Over the 180 pairs with an
  impostor in them, no share reaches an honest pair's: the highest impostor share is 0.385 and the lowest
  honest share is 0.769. Every impostor pair sits below the honest pair in the same seat (180 of 180), and
  no impostor anchor is certified.
- The margin is narrower than on June's arrays, where the highest impostor share was 0.277 and the mean
  0.193 (clean: 0.239). The plan's prior named this before the run: the bare-word state may have been part
  of what made a model's probe words look unlike its anchor words.

## the prior, scored

The plan's prior was that all five hold, that both searches come out above their June-array values, and
that neither search's mean falls under 0.70; all three happened (10 single pairs of the told-nothing
search are under 0.70, 4 after the vote). It named the impostor reading as the least sure and
expected impostor shares to rise; they rose and the reading still separates completely.

## what this licenses, and what it does not

It licenses, by the plan's first row: the four results stand on arrays with no bare-word template, and the
caution "read from June's arrays" comes off them. Where a result of this folder is quoted, the clean-array
numbers above replace the June-array ones.

It does not license:

- **Anything beyond this setting.** Ten open-weight models of at most 3.8 billion parameters, 96 anchor
  words and 96 probe words in hand-picked categories, single words, and a receiver that picks from a closed
  list of 96 candidates. Chance is 0.0104; nothing here is free generation or a sentence.
- **An outside result.** One lab. The arrays were extracted once, on one machine, as the mean of seven
  sentence frames chosen by one hand. Nobody outside the lab has rerun any of it.
- **A claim about why.** The clean arrays read higher than June's, most of all for Phi-3.5-mini and
  gpt2-large. That fits the bare-word state having hurt those two, and it was not tested.
- **The hub.** The shared-language study (`RESULT_telepathy_v1_hub_2026_12_21.md`) was mixed on June's
  arrays and was not rerun here.
- **Settings that never saw these arrays' relatives.** The searches' settings were fixed on made-up data
  and on June's arrays' same-family pairs. They were not re-tuned for this run.
- **Private use.** A certified pairing is right 0.998 of the time in this closed setting. That is a reading
  of agreement between routes, not a guarantee, and 12 certified anchors are wrong.

## rerunning it

```
python papers/mind-instrument/telepathy-v1/run_clean_searches.py --out /tmp/receipt_clean_searches_again.json
python -m pytest tests/test_telepathy_v1.py -q
```

About 15 minutes on 4 CPU cores, numpy only, no model and no download. The runner refuses to write over
the committed receipt. The draws are seeded, so a rerun under the same numpy should give the same receipt
apart from its timing.
