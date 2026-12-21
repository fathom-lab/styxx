# RESULT: telepathy v1, the hub. A crowd's consensus gives a newcomer better dictionaries than pairing on the June words, worse ones on the August bank, and it is not a better partner than the newcomer's best single model

Fathom Lab, 2026-12-21. Scored against `PREREG_telepathy_v1_hub_2026_12_21.md`, sealed at commit `651a2815`
(seal line 10 of `prereg-ci.seals.jsonl`) and pushed before the run. Receipt: `receipt_hub.json`. One run,
2888 seconds on 4 CPU cores, numpy only, from committed arrays. No model was loaded and nothing was
collected. One lab, one machine, written by an AI agent working for the lab. Outside reruns: 0.

## verdict: `HUB__crowd_beats_pairing_on_the_june_words_only__not_the_best_single_partner`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. One of three gates passed. The
control held: the 110 dictionaries the crowds were built from are the told-nothing search's sealed ones,
found again and equal to `receipt_landmarks.json` in every row.

The question was whether the average of many models is a better thing to align to than any one model. For
each model in turn (the newcomer), the models of every other family built one shared anchor geometry with
no labels, and the newcomer joined it by one search. Its dictionary to each member is then the route
through the hub.

| reading | June words, 10 newcomers, 160 routes | August bank, 5 newcomers, 32 routes |
|---|---|---|
| top-1 through the sealed pairwise dictionaries | 0.7757 | 0.7768 |
| top-1 through the **route over the hub** | **0.8034** | **0.7509** |
| top-1 through the true dictionary | 0.8322 | 0.8482 |
| gate: route minus pairwise above 0 | **+0.0277, passed** | **-0.0259, failed** |
| newcomers better; worse; level | 10; 0; 0 (sign test p = 0.002) | 1; 3; 1 (p = 0.63) |
| the newcomer's anchors paired right by its join | 0.917 | 0.516 |
| the same by its sealed pairwise dictionaries, mean over members | 0.845 | 0.601 |
| the same by its best single partner | 0.951 | 0.811 |
| gate: join minus best single partner above 0 (June words) | **-0.034, failed** | (not gated) -0.294 |

## what passed: on the June words the crowd beats pairing

All ten newcomers decode better through the hub than through their pairwise dictionaries; 105 of 160
routes are better, 35 worse, 20 level. The largest gains are where pairing was weakest: Phi-3.5-mini's
routes rise from 0.605 to 0.682, pythia-410m's from 0.810 to 0.858. The newcomer cost one search.

It does not beat the fifth study's vote, which reached 0.8083 on the same pairs with the newcomer voting
too. The hub is a second way to pool the network, not a better one.

## what failed

- **The August bank.** Routes through the hub decode *worse* than pairing, 0.751 against 0.777, and the
  newcomer's join pairs 0.516 of its anchors right where its pairwise dictionaries average 0.601. Crowds
  there are 3 or 4 models whose own dictionaries are 0.61 right; in the two Llamas' crowds (gemma and two
  Qwens) the members themselves sat in the hub at 0.57 and 0.61 right. A hub that blurred is harder to
  join than a single sharp model. The largest loss is Qwen2.5-3B to Llama-3.2-3B, 0.786 to 0.600. This is
  the word set with the clean extraction, so the June-words pass does not carry over to it.
- **The best single partner.** On the June words the join to the full hub is right on 0.917 of anchors;
  the newcomer's best single partner gives 0.951. The join is above the best partner for 3 of 10 newcomers
  (gemma-2-2b, gpt2, Qwen2.5-0.5B) and above the *mean* partner for 8 of 10. The author expected this gate
  to fail and it did. The crowd is better than a typical model and not better than the right one.

## the size of the hub (June words, reported, gating nothing)

Mean share of the newcomer's anchors paired right by its join, by the number of models in the hub:

| hub size | 1 | 2 | 3 | 5 | 7 | full (7 to 9) |
|---|---|---|---|---|---|---|
| join accuracy | 0.859 | 0.856 | 0.850 | 0.905 | 0.896 | 0.917 |

Flat up to three models, then higher. Not a steady climb, and per newcomer the curves cross (Qwen2.5-1.5B
starts at 1.0 with a hub of one and ends at 0.906). It is consistent with a hub that needs several members
before the average is sharper than its parts, and with the August bank's hubs of 3 and 4 being too small.
It does not establish that.

## reported, gating nothing

- Anchors paired right by the routes: June words 0.907 (pairwise 0.844, vote 0.915); August bank 0.497
  (pairwise 0.605, vote 0.763).
- Members' own accuracy in the hub after joining once more: June words 0.917; August bank 0.731.
- A dropped arm (`made_up_hub.py`, part 1): a crowd that builds its hub by joining one at a time, which
  would cost N - 1 searches in all. On made-up data it was unreliable and it was not run on real arrays.
- The run wrote `dictionaries_landmarks.npz`: the 110 sealed dictionaries as found again.

## what this does and does not show

- **It does not show a shared geometry that the average recovers.** The one test of that built here, the
  join against the best single partner, failed, and the clean word set failed outright.
- **It does show** that with ten models on the June words, pooling through a consensus helps a newcomer
  over pairing, by about as much as voting does (0.803 against the vote's 0.808; true dictionary 0.832).
- The June arrays carry the November erratum's caution (7 of 10 models exposed to the bare-word template);
  the sealed re-extraction had not run when this was written.
- Small crowds were only tried as they come on the bank (3 and 4 models, weak dictionaries). Whether a
  larger clean crowd would pass is not known; there are five clean models.
- Closed set, single words, one lab, one machine. The design was chosen on made-up networks, where it
  looked better than it turned out on the bank; no hub was built from a real model before the seal.
