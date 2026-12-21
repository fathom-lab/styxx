# RESULT: telepathy v1, the network vote. With no labels, the models correct each other's dictionaries, the pairings their routes agree on are right 0.992 of the time, and a model holding other words is told apart every time

Fathom Lab, 2026-12-21. Scored against `PREREG_telepathy_v1_vote_2026_12_21.md`, sealed at commit
`8f822ab4` (seal line 9 of `prereg-ci.seals.jsonl`) and pushed before the run. Receipt: `receipt_vote.json`.
One run, 1701 seconds on 4 CPU cores, numpy only, from committed arrays. No model was loaded and nothing
was collected. One lab, one machine, written by an AI agent working for the lab. Outside reruns: 0.

## verdict: `NETWORK_VOTE__corrects__certifies__spots_impostors`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: the 110
dictionaries voted on are the told-nothing search's sealed ones, found again with the same seeds and equal
to `receipt_landmarks.json` in every row.

For each pair of models and each anchor, the network offers many routes to the same pairing: the pair's
own dictionary, the one found in the other direction, and two through every third model. Each route is one
vote. An anchor's share is the fraction of routes that agree. Nothing reads a label. Gates are on the June
words (ten models, 18 routes per anchor); the August bank (five models, 8 routes) was reported, gating
nothing. Means over cross-family ordered pairs:

| reading | June words, 80 pairs | August bank, 16 pairs |
|---|---|---|
| the receiver picks the sent word, search's dictionary | 0.7757 | 0.7768 |
| the receiver picks the sent word, **voted dictionary** | **0.8083** | **0.8179** |
| the same through the true dictionary | 0.8322 | 0.8482 |
| anchors paired right, search; vote | 0.8444; 0.9150 | 0.6052; 0.7632 |
| anchors with a share of at least 0.75 ("certified") | 0.682 of all | 0.299 of all |
| certified anchors that are paired right | **0.9924** (5194 of 5234) | **0.9925** (1864 of 1878) |
| anchors below the line that are paired right | 0.749 | 0.665 |

## 1. the vote corrects (gate: gain above 0)

- June words: top-1 rose by 0.0327. Of the 40 unordered cross-family pairs 34 are better, 2 worse, 4 level.
  The vote closes 0.58 of the gap the search had left to the true dictionary (0.0565 to 0.0238).
  16 of 80 voted dictionaries are right in all 96 anchors (the search: 6). 79 of 80 pairs now clear the
  earlier studies' 0.4161 bar; the one that does not is Phi-3.5-mini to gpt2, 0.2500 to 0.3333.
- August bank, not gated: top-1 rose by 0.0411; 6 of 8 unordered pairs better, none worse, 2 level
  (sign test p = 0.031). Dictionary 0.605 to 0.763 with five models. The largest moves are the Qwen pairs:
  Qwen2.5-1.5B to Llama-3.2-1B 0.7143 to 0.9000, Qwen2.5-3B to gemma-2-2b 0.5571 to 0.7000.
- Not every ordered pair gains: 9 of 80 June pairs and 1 of 16 August pairs decode slightly worse through
  the voted dictionary (largest loss 0.042).

## 2. the share certifies (gate: at least 0.95 right on at least 0.2 of anchors)

- June words: 5234 of 7680 anchors have a share of at least 0.75, and 5194 of them are paired right:
  **0.9924**. The 40 that are certified and wrong sit in 22 of the 80 pairs. Every pair has at least half
  of its anchors certified (0.51 to 0.81).
- Raising the line removes the errors: at 0.9, 3128 anchors, 4 wrong; **at a share of 1.0, 2612 anchors,
  none wrong**. Lowering it to 0.5 gives 7029 anchors at 0.949.
- August bank, not gated, and against the author's expectation (a made-up network of five gave 0.81):
  1878 of 6272 anchors certified, 1864 right, **0.9925**; at 0.9 and above, 274 anchors, none wrong.
- **A pair's mean share tracks how right its dictionary is** on the bank (rank correlation 0.959) and less
  so on the June words (0.455), where every pair's share is high.
- Cutting the message to certified anchors only: June words 0.8014 (below the full voted dictionary's
  0.8083); August bank 0.8277 (above its 0.8179). No clear gain from dropping the uncertified anchors.

## 3. an impostor is told apart (gate: AUC at least 0.9)

Each of the ten June models in turn was replaced by the same model holding the 96 probe words in the place
of the 96 anchor words: other words, in 8 other categories of 12. The search found it dictionaries with
all nine honest models, as it will for any two matrices, and those went to the vote.

- **AUC 1.0.** The lowest mean share of any honest cross-family pair is 0.733; the highest of any of the
  180 impostor pairs is 0.277. All 180 impostor pairs sit below the honest pair in the same seat.
- **No impostor anchor was certified**: of 17,280 impostor pairings, none reached a share of 0.75.
- Impostor shares are not zero (mean 0.193; by seat 0.154 to 0.267): different honest models do sometimes
  send the same word to the same wrong word.

## reported, gating nothing

- **Hops through third families only** (no model of the sender's or the receiver's family may vote), June
  words: top-1 0.8007, dictionary 0.8992, certified 0.669 of anchors at 0.9872. Most of the vote's effect
  survives without same-family help.
- **Same-family pairs**: the vote does not help where the search was already near the ceiling. June words,
  10 pairs: top-1 0.9792 to 0.9729. August bank, 4 pairs: 0.9179 to 0.9179.
- **A dropped arm** (`made_up_vote.py`, part 1): searching the same pair again in new hidden orders and
  comparing cannot certify anything. The reruns agree on every anchor whether the dictionary is 0.81 right
  or 0.05 right.

## what this does not show

- **Anything about the June words on clean arrays.** The gated numbers are read from the June arrays the
  lab's census lists as exposed for 7 of 10 models; the sealed re-extraction had not run when this was
  written. The August bank column is clean and passes every bar, but it was not gated, has five models,
  and its 70 probes are not fresh.
- **That two models alone can tell.** The certificate comes from the network. With five models it held;
  with three or four it has not been tried.
- **A calibrated probability.** A share of 0.75 was a line drawn on made-up data before the run. The
  shares here are not probabilities and the line was not tuned on real pairs.
- **A hard impostor.** The impostor held words of other categories and was passive. One holding
  near-synonyms of the anchors, a network where most models are impostors, or a model that answers to
  deceive, has not been tried.
- **An open set, sentences, people, or models outside these.** As in the studies beside this one.
- **Independence from its development.** The line, the unweighted vote and the use of both directions were
  chosen on made-up networks; no vote on a real dictionary was computed before the seal. The accuracy of
  every dictionary voted on had been seen.
