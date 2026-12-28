# telepathy v1, telephone: an amendment, written after the game and with most of its outcome seen

Amends `PREREG_telepathy_v1_telephone_2026_12_28.md` (seal `telepathy-telephone`). One lab. Written by an AI agent working for the lab.

## what happened

The game was played once on the lab's laptop, as planned, and its two files were pushed in `cf0180fd`. `run_telephone.py --score` was then run once,
unmodified. It worked everything out and refused to give a verdict:

    run_telephone.py: the plan's table does not score this run: SCORER_REFUSES metric 'result.asks.known.wear' not present in result

No receipt was written. **The sealed table cannot score any game, whatever comes out of it, because it looks for one number in a place where
the sealed script never puts it.** The script writes `wear` beside `known`, as `result.asks.wear`. The plan asks for it inside, as `result.asks.known.wear`. It is
the author's slip. The path from the game to the receipt had been tried before the seal with a table of one gate, not with this one, so nothing showed it.

## what is changed

One word of one path: gate `G_wear` reads `result.asks.wear`. That is the number the plan describes. The sealed script works it out from the messages
of known nouns alone, as the share understood at the first step less the mean over the later five, among messages still right.

Not changed: every bar, every other gate, the rows and their order, the script, the seeds, the models and the two files of the game.

## what was seen before this was written

After the refusal the author counted the game directly from its file. Seen, for known nouns with the line of 8: home 0.365, and right after each step 0.823, 0.680,
0.599, 0.513, 0.438, 0.362, from which `wear` follows (about -0.03). With the line of 16: home 0.708, and right all the way 0.690. The same for messages of any nouns.
**So it was known that `G_home`, `G_careful`, `G_proof` and `G_wear` hold when this was written.** What was not seen is the control and
`words_with_another_sentence`: the refused run printed neither.

This amendment cannot be a prediction. What it can be is checked: the two tables differ in one path, and the sealed script has one number called `wear`
for each way of playing.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1, "power_basis": "six models, every step", "metric_means": "the models, the files and the hearings are what they should be"},
           "G_home": {"metric": "result.asks.known.home", "op": ">=", "value": 0.2, "power_basis": "384 messages from 24 seats", "metric_means": "share of the messages of known nouns that are as they began after six steps, asking with the line of 8"},
           "G_careful": {"metric": "result.careful.known.home", "op": ">=", "value": 0.5, "power_basis": "384 messages from 24 seats", "metric_means": "the same, asking with the line of 16"},
           "G_proof": {"metric": "result.careful.known.proof", "op": ">=", "value": 0.95, "power_basis": "the messages that came home, about half of 384 or more", "metric_means": "of the messages that came home, share that every one of the six had understood right"},
           "G_wear": {"metric": "result.asks.wear", "op": "<=", "value": 0.05, "power_basis": "384 messages at the first step, and those still right at each later one", "metric_means": "how much less often a message that is still right is understood at the later steps than at the first; mean of the later five"},
           "G_sentence": {"metric": "result.words_with_another_sentence", "op": "<=", "value": 0.1, "power_basis": "768 messages at the first step", "metric_means": "share right after one step with the right words and the sentence of another message, asking with the line of 16"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__not_the_game_that_was_planned"},
              {"when": {"G_ctrl": true, "G_home": true, "G_careful": true, "G_proof": true, "G_wear": true, "G_sentence": true}, "verdict": "TELEPHONE__it_comes_home__and_that_is_proof_that_all_had_it"},
              {"when": {"G_home": true, "G_sentence": true}, "verdict": "TELEPHONE__some_comes_home__it_wears_out_or_is_no_proof"},
              {"when": {}, "verdict": "TELEPHONE__not_yet"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read as in the plan.

## what is run

`python papers/mind-instrument/telepathy-v1/score_telephone.py`, once, after this file and its seal line are on the remote. It calls the sealed script's own `score` with this
table and writes `receipt_telephone.json`, which is committed whatever it says. Whoever reads the result is to be told of the refusal before the numbers.

## locked files (sha256)

- `score_telephone.py` `d73549ef8dcf325d0792065472c2a329c68f03ce6515a78c733cecfbf44a1983`
- `run_telephone.py` `9255888ca1ee0b0ffc4b01c70faca2bda96dcff9e637e438a2735bee6dcc7a31`
- `telephone_told.npz` `81d8b0d7932a64958da6798b5bbcea9e867ba0dd5af8309605da194713192a3f`
- `telephone_meta.json` `df1588e18327213d52a55de17b04f801a147f4a83665c0814eb2c9055d6a9056`
