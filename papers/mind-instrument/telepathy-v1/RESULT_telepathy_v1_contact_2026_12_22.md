# RESULT: telepathy v1, first contact. With no anchor word in common, a word still crosses on the August bank (0.267, chance 0.014) and not on June's short list (0.088, under the bar). One result gate of four

Fathom Lab, 2026-12-22 (UTC). Scored against `PREREG_telepathy_v1_contact_2026_12_22.md`, sealed at commit
`9b824d23` (seal line 13 of `prereg-ci.seals.jsonl`) and pushed before the run. Receipt:
`receipt_contact.json`. One run, 1460 seconds on 4 CPU cores, numpy only, from committed arrays. No model
was loaded. One lab, one machine, written by an AI agent working for the lab. Outside reruns: 0.

## verdict: `FIRST_CONTACT__a_word_crosses_with_no_shared_anchor__august_bank_only`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held (the same model
holding the same words in hidden orders is paired with itself in all 35 rows). Of the four result gates,
one is true:

| gate | reading | bar | |
|---|---|---|---|
| a word crosses with no shared anchor, June's words | 0.0882 | 0.1042 (ten times chance) | **false** |
| a word crosses with no shared anchor, August bank | 0.2670 | 0.1429 (ten times chance) | **true** |
| the kind crosses with no shared anchor, June's words | 0.354 | 0.5 | **false** |
| half-shared keeps half of all-shared, on both word sets | June 0.383, bank 0.587 | 0.5 on both | **false** |

What was run: each model holds only half of the anchor words, and the two halves share all, half or none
of their words. Nothing tells the models which words they share, or that any are shared. The handshake is
the one every earlier study used: the told-nothing search pairs the sender's anchors with the receiver's
from the two distance tables alone, and a word is decoded by June's correlation through that pairing. Means
over cross-family ordered pairs:

| | all shared | half shared | **none shared** | chance |
|---|---|---|---|---|
| **June's words**, ten models, 48 anchors a side (6 of each kind), 96 candidates, 240 rows | 0.7245 | 0.2776 | **0.0882** | 0.0104 |
| — the kind of the word | 0.904 | 0.623 | 0.354 | 0.125 |
| — the sibling pairing (not label-free) | 0.819 | 0.522 | 0.256 | |
| — the same model on both sides | 1.000 | 0.697 | 0.157 | |
| **August bank**, five models, a random 196 anchors a side, 70 candidates, 16 rows | 0.7777 | 0.4562 | **0.2670** | 0.0143 |
| — the sibling pairing (not label-free) | 0.840 | 0.765 | 0.679 | |
| — the same model on both sides | 1.000 | 0.977 | 0.803 | |

Random pairings of the same halves read chance on every line (0.010 to 0.015).

## 1. on the bank, a word crosses with no anchor word in common, and it is all or nothing

- **0.2670** over the 16 cross-family pairs, against a chance of 0.0143. The mean hides two groups. In 7
  of 16 pairs the search locks on and the receiver picks 0.29 to 0.74 of the words (mean 0.569). In the
  other 9 it finds nothing useful (0.00 to 0.06).
- The four Llama-3.2 and gemma-2 pairs read **0.69 to 0.74 with no shared anchor**, against 0.78 for the
  whole set with every anchor shared. Between those models an agreed anchor list is close to unnecessary.
- 12 of the 16 pairs have a Qwen2.5 model on one side. 3 of them lock on (0.29, 0.41, 0.41) and 9 do not.
- The two sides were dealt random halves of the bank, with no regard to kinds. Nothing was arranged for
  them.

## 2. the information is there even where the search loses it

The sibling pairing is a ceiling that is not label-free: the sender, which can read both vocabularies in
its own space, pairs each of its anchors with the receiver's nearest free anchor.

- On the bank with no shared anchor it reads **0.679** across families (0.54 to 0.87 in every one of the 16
  pairs, the 9 failed ones included). The found pairing agrees with it in 0.08 of anchors.
- **The same model on both sides, no shared anchor: 0.803 through the found pairing** (0.74 to 0.89 in all
  five models) and 0.971 through the sibling pairing. Inside one model the search finds the stand-ins;
  across two models it finds them in under half of the pairs.
- So on the bank the limit at level none is the search across models, not what a pairing can carry.

## 3. on June's short list it does not cross

- **0.0882** with no shared anchor, under the bar of 0.1042. 93 of 240 rows clear ten times chance (mean
  0.199 among them); the median row is 0.031. The kind crosses 0.354 of the time, under its bar of 0.5.
- This is not the search alone: the sibling pairing reads only 0.256 here and the same model only 0.157.
  48 anchors in 8 kinds of 6 leave an anchor few close stand-ins on the other side; the bank's 196 give it
  many. The search pairs anchors within their kind 0.48 of the time at this level.
- Halving the anchors costs by itself: with all 48 shared the reading is 0.7245, against 0.845 with all 96
  (`receipt_clean_searches.json`). 8 of 240 rows read under ten times chance even with every anchor shared.

## 4. half-shared falls short of the bar

- June's words: 0.2776 with half the anchors shared, 0.38 of the all-shared reading; the search pairs 0.45
  of the shared words right. Bank: 0.4562, 0.59 of the all-shared reading, with 0.31 of the shared words
  paired right and 3 of 16 pairs failing. The gate needed both word sets at 0.5 or more.
- Not knowing which words are shared costs more than the author expected: the unshared half misleads the
  search about the shared half.

## the prior, scored

The plan gave June's words a 0.75 chance and the bank 0.45, and expected 0.15 to 0.35 on June's words. It
came out the other way round: June's words 0.088 (false), the bank 0.267 (true). The kind gate was given
0.80 and failed. The half-shared gate was given 0.50 and failed on June's words. The top row was given 0.25
and was not reached. The one thing the prior had right is that the sibling pairing reads well above the
found pairing with no shared anchor.

## what this licenses, and what it does not

By the plan's row for this verdict: it holds on the bank's random split and not on June's words.

It licenses: on a word set of a few hundred, two models of different families that hold **no anchor word in
common** can still pass a new word well above chance through a pairing found from distances alone; and
within reach of one side's knowledge of both vocabularies, most of the word-level reading survives (0.68
of 70).

It does not license:

- **"No shared vocabulary".** The candidate words are held by both sides and the receiver picks from a
  closed list of 70. What is not shared is the reference points.
- **A dependable handshake.** 9 of 16 bank pairs get nothing, and nothing in this study tells the two
  models which case they are in.
- **June's words.** There it fails, at 48 anchors a side.
- **Two unrelated vocabularies.** The two sides hold halves of one list, in one language, from one lab.
- **More than these models.** Five small models on the bank, ten on June's words; one extraction each.
- The same-model and sibling readings are not handshakes between two models and are quoted only as what
  they are.

## what it opens

The gap on the bank between what the search finds across models (0.267) and what a pairing can carry
(0.679) is a search problem with a known ceiling. Two ways at it, neither tried here: a search built for
two different word sets, and a third model that holds both vocabularies and stands between the two as an
interpreter, so that each link is an ordinary same-word handshake.

## rerunning it

```
python papers/mind-instrument/telepathy-v1/run_contact.py --out /tmp/receipt_contact_again.json
python -m pytest tests/test_telepathy_v1.py -q
```

About 25 minutes on 4 CPU cores, numpy only, no model and no download. The runner refuses to write over the
committed receipt. Every row draws from its own seed, so a rerun under the same numpy should give the same
receipt apart from its timing.
