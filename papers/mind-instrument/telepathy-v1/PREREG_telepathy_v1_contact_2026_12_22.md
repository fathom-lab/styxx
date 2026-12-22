# PREREG: telepathy v1, first contact. Two models that do not hold the same anchor words: does a word still cross, and how much, as the words they share go from all to none?

status: frozen 2026-12-22 (UTC), before the handshake was run between different word sets on any real
array. What was seen is listed under "what was seen before this seal". Every file the study runs is listed
under "locked files" with its sha256.

One lab, one machine (a cloud container: 4 CPU cores, numpy 2.5.3, no scipy, no torch). Written by an AI
agent working for the lab. Outside reruns: 0.

## why

Every study in this folder gave both models **the same anchor words**. The dictionary was label-free in one
sense only: the models were not told which of their anchors was which. They were still told, in effect,
that they held the same list. Two models that meet without an agreed list do not have that. One knows
"dog, apple, truck"; the other knows "cat, pear, bus".

If the handshake works because models hold a common geometry of meaning, and not because they were handed
a common list, something should still cross: an anchor with no partner on the other side still has a
stand-in there, a word that sits where it sits. This plan asks how much crosses as the shared words go
from all, to half, to **none**.

## what is run (`run_contact.py`, numpy only, committed arrays)

Two word sets, three levels each.

- **J**, June's words on the clean arrays (`reps_clean.npz`), ten models, 96 candidates. Of June's 96
  anchors (8 kinds of 12) **each side holds 48: 6 of each kind**. Level *full*: the same 48. Level *half*:
  3 of the 6 in each kind are the same words. Level *none*: **no word in common** (the sides hold the two
  halves of every kind). Three independent seeded splits per ordered pair and level.
- **A**, the August bank (`papers/disjoint-worlds`, five models, sentence-final arrays, 392 anchors, 70
  candidates under the lab's seed-343 split). **Each side holds a random 196 of the 392 anchors**, with no
  regard to kinds. Level *full*: the same 196. *half*: 98 the same. *none*: no word in common. One seeded
  split per ordered pair and level.

For every ordered pair of models, every level and every split:

1. each side builds its distance table from the anchors **it** holds, centred on those anchors alone;
2. the told-nothing search (`telepathy_landmarks.search`, unchanged, with June's finder as one of its
   starts) pairs the sender's anchors with the receiver's, both tables in hidden orders. Nothing says which
   words are shared, or that any are;
3. each of the candidate words is sent as its distances to the sender's anchors and decoded by June's
   correlation through that pairing (`telepathy_lib.decode_scores`, unchanged).

The candidate words are held by both sides, as in every earlier study: the receiver can only pick a word
it knows. What the sides no longer share is the reference points.

Also read, gating nothing:

- **the same model on both sides** at every level: with no second model, what the split alone costs;
- **the sibling pairing**, a ceiling that is *not* label-free: the sender, which can read both vocabularies
  in its own space, pairs each of its anchors with the receiver's nearest free anchor (a shared word with
  itself). It says what a pairing could carry if the search found it;
- **chance**: 20 random pairings of the same two halves per row;
- how many shared words the search paired right, how many anchors it paired within their kind (J), and
  which of the search's starts won.

## the decision

Means over cross-family ordered pairs (80 on J, times three splits; 16 on A). The bars for a word are
June's own: ten times chance.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "June's VOID-PIPELINE bar of 0.99: the same model holding the same words in hidden orders is a copy, and the search must pair it with itself; 30 such rows on J and 5 on A",
                      "metric_means": "1 if, for every same-model row at level full, the search pairs at least 0.99 of the anchors with themselves; else 0"},
           "G_word_J": {"metric": "result.J.none.top1", "op": ">=", "value": 0.1042,
                        "power_basis": "June's own gate bar for this protocol, ten times the chance of 1 in 96; 240 cross-family rows",
                        "metric_means": "June's words, no anchor word in common: mean share of the 96 candidate words the receiver picks right through the found pairing"},
           "G_word_A": {"metric": "result.A.none.top1", "op": ">=", "value": 0.1429,
                        "power_basis": "the same rule on the bank: ten times the chance of 1 in 70; 16 cross-family rows, each a 196-anchor handshake",
                        "metric_means": "the August bank, no anchor word in common: mean share of the 70 candidate words the receiver picks right through the found pairing"},
           "G_kind_J": {"metric": "result.J.none.kind", "op": ">=", "value": 0.5,
                        "power_basis": "the candidate words come in 8 kinds of 12, so chance is 0.125; 0.5 is four times chance and is the weaker claim (the kind crosses) kept apart from the stronger (the word crosses)",
                        "metric_means": "June's words, no anchor word in common: mean share of candidate words decoded into the right kind"},
           "G_half": {"metric": "result.half_ok", "op": ">=", "value": 1,
                      "power_basis": "the bar this folder uses for a search: half of the reference reading, here the same handshake with every anchor shared",
                      "metric_means": "1 if on both word sets the top-1 with half the anchors shared, and nothing saying which, is at least half of the top-1 with all of them shared; else 0"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_word_J": true, "G_word_A": true, "G_half": true},
               "verdict": "FIRST_CONTACT__a_word_crosses_with_no_shared_anchor__both_word_sets__half_shared_holds"},
              {"when": {"G_word_J": true, "G_word_A": true},
               "verdict": "FIRST_CONTACT__a_word_crosses_with_no_shared_anchor__both_word_sets__half_shared_falls_short"},
              {"when": {"G_word_J": true},
               "verdict": "FIRST_CONTACT__a_word_crosses_with_no_shared_anchor__june_words_only"},
              {"when": {"G_word_A": true},
               "verdict": "FIRST_CONTACT__a_word_crosses_with_no_shared_anchor__august_bank_only"},
              {"when": {"G_kind_J": true},
               "verdict": "FIRST_CONTACT__only_the_kind_crosses_with_no_shared_anchor"},
              {"when": {"G_half": true},
               "verdict": "FIRST_CONTACT__nothing_crosses_with_no_shared_anchor__half_shared_holds"},
              {"when": {}, "verdict": "FIRST_CONTACT__nothing_crosses_without_shared_anchors"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every
gate, whichever row is reached.

## what each row would and would not license

- **a_word_crosses_with_no_shared_anchor__both_word_sets**: two models that hold no reference word in
  common still pass a new word at ten times chance or better, through a pairing found from distances
  alone, on both word sets. It licenses "the handshake does not need an agreed anchor list". It does **not**
  license: that the word crosses *well* (the bar is ten times chance, and the RESULT gives the number next
  to the full-overlap one); that nothing is shared (the candidate words are, and on J the two sides hold the
  same 8 kinds by construction); anything beyond these models and word sets.
- **…june_words_only**: it holds where the two sides were dealt the same kinds in equal numbers, and not on
  a random split of a larger bank. Then the result leans on that arrangement and has to say so.
- **…august_bank_only**: it holds on the bank's random split and not on June's words.
- **only_the_kind_crosses**: with no shared anchor the receiver learns what sort of thing was sent and not
  which. The word-level result of this folder then needs shared anchors, and that is the finding.
- **nothing_crosses…**: without shared anchors the protocol carries nothing. A loss, shipped as one.
- **half_shared_holds / falls_short**: whether an unknown half-overlap keeps at least half of the reading.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_word_J | 0.75 | 0.15 to 0.35 with no shared anchor, against roughly 0.75 with all 48 shared |
| G_kind_J | 0.80 | 0.6 to 0.9 |
| G_word_A | 0.45 | the least sure. Real words have close siblings (a bank holds "cow" and "pig"), which should help; the split ignores kinds, which on made-up data hurt the search badly. Anywhere from 0.05 to 0.5 |
| G_half | 0.50 | June's words likely; the bank is the risk, for the same reason |
| the top row | 0.25 | |

The sibling pairing is expected to read well above the found pairing at level none. If it does, the
information is there and the search is what loses it; the RESULT says which.

## what was seen before this seal

- Everything on this branch: the earlier studies' receipts on these same arrays, with **the same anchors on
  both sides**. At level full with all 96 anchors the clean arrays read 0.845 (told-nothing search) and the
  bank 0.777; this plan's level full uses half the anchors and was not run.
- Made-up data only (`made_up_contact.py`, `made_up_contact.txt`): on a June-like made-up world with
  sub-kinds, top-1 0.784, 0.458 and 0.328 at full, half and none, with the kind at 0.776 at none; on a
  bank-like made-up world with uneven clusters and no sub-structure, 1.000, 0.300 and 0.142, where the
  sibling pairing read 0.775 at none. A soft coupling in place of the hard pairing was tried there and
  dropped (mixed; the file says how).
- The code check of the runner on made-up data, described at the end. There the same model on both sides
  read little better than two models at level none while the sibling pairing read far higher: on made-up
  data the search, not the second model, is what loses the word.
- Not seen: the handshake between different anchor sets, or any reading at 48 or 196 anchors, on any real
  array; the sibling pairing on any real array.

## known limits, written before the run

- The candidate words are shared and the receiver picks from a closed list (96 or 70).
- On J the two sides hold the same kinds in equal numbers, which a party that knows nothing could not
  arrange. A removes that and is harder for it.
- "No shared anchor" is tested by splitting one list. Two parties with lists drawn from different sources
  could differ more than two halves of one list do.
- The pairing is forced to be one-to-one over all the anchors a side holds. With no shared word that is a
  stand-in for each anchor, right or not, and the search cannot say "no partner".
- The search's settings were fixed on other data and are not tuned here. Ten and five small models, one
  lab, arrays from one extraction each.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_contact.py`, unmodified, writes
  `receipt_contact.json`. A run that crashes is rerun whole. The receipt is committed whatever it says.
- Any change to a locked file, a level, a bar or a split rule is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_contact.py` `cd91b1d6798a9e73648faa3f1214a8345315b20cfee4fd51ba5b38270fc02450`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The arrays: `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91` and the five August files `run_landmarks.A_FILES` names; the receipt records the sha256 of each.

The smoke check behind this seal (`run_contact.py --smoke`: made-up "models" on two made-up word sets, code
check only) wrote verdict `INVALID__smoke`. On those made-up worlds, at full, half and none: the clustered
ten-model set read 0.865, 0.497 and 0.221 (kind 0.560 at none; sibling pairing 0.376; the same model on both
sides 0.295); the uneven five-model set read 0.972, 0.394 and 0.080 (sibling pairing 0.753; the same model
0.125), so the half-shared gate was false there. The same-model control was 1.000 in all 35 rows. Those
numbers test the code paths and say nothing about any real model.
