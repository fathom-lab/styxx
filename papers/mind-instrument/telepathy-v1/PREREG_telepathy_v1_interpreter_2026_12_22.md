# PREREG: telepathy v1, the interpreter. Two models share no anchor word and never meet; a third model that holds both lists stands between them. Does a word cross, for every pair, and does the interpreter have to know the word?

status: frozen 2026-12-22 (UTC), before any path through an interpreter was run on any real array. What was
seen is listed under "what was seen before this seal". Every file the study runs is listed under "locked
files" with its sha256.

One lab, one machine (a cloud container: 4 CPU cores, numpy 2.5.3, no scipy, no torch). Written by an AI
agent working for the lab. Outside reruns: 0.

## why

First contact (`RESULT_telepathy_v1_contact_2026_12_22.md`) gave two models different anchor words and let
them pair their lists directly. With no word in common, 7 of the 16 pairs on the August bank locked on and
9 got nothing; on June's short list it failed. The same result said the information was there: a pairing
chosen with sight of both lists carried 0.68.

People in that position use an interpreter. This plan asks whether models can. The sender X holds list S1,
the receiver Y holds list S2, with no word in common, and X and Y exchange nothing directly. A third model
C holds both lists. X and C make the ordinary handshake over S1; C and Y make it over S2. Then a word X
knows is passed to Y through C.

Two questions are new. Does it work **for every pair**, the pairs where direct contact got nothing
included? And does the interpreter have to **know the word**? A translator who decodes and re-says a word
must hold it. This plan also tests an interpreter that holds none of the candidate words and never picks
one.

## what is run (`run_interpreter.py`, numpy only, committed arrays)

Two word sets.

- **J**, June's words on the clean arrays (`reps_clean.npz`), ten models, 96 candidates. June's 96 anchors
  (8 kinds of 12) are cut into two lists of 48, 6 of each kind in each.
- **A**, the August bank (`papers/disjoint-worlds`, five models, 392 anchors, 70 candidates under the lab's
  seed-343 split). A seeded shuffle of the 392 anchors is cut into two lists of 196, with no regard to
  kinds; and, for two interpreters in a row, into three lists of 130.

Three independent seeded splits per word set and layout. Each party centres its distance tables on the list
it is using.

**The handshakes.** For every split, every list and every ordered pair of models, the told-nothing search
(`telepathy_landmarks.search`, unchanged) pairs the two models' tables over that list, both in hidden
orders. These are same-words handshakes of the kind every earlier study ran, at half the list length. The
interpreter is told which of its words belong to which list: it has agreed one list with each party. X and
Y have agreed nothing with each other.

**Three ways the interpreter passes a word on**, for every sender X, receiver Y and third model C:

- **guide.** C never sees a message. In its own space it pairs every S1 word with its nearest free S2 word
  (one-to-one, `telepathy_lib.lsa`) and that pairing, read through the two found dictionaries, is handed
  over. Y decodes X's own message with it (`telepathy_lib.decode_scores`).
- **blind.** X's message for a word (its distances to X's S1 anchors) goes to C. C **rebuilds the word as a
  point in its own space**: from X's own anchor table, which the handshake already showed it, C writes the
  word as a weighted mix of X's S1 anchors; it then makes the same mix of **its own copies** of those words
  (the X-C dictionary says which is which). That point stands in for a word C does not hold. C sends on the
  point's distances to its S2 words, which is what an ordinary sender sends, and Y decodes it through the
  C-Y dictionary with June's decoder, unchanged. C holds no candidate word, never picks a word, and its
  arrays for the candidate words are not read. The mix has one setting, a ridge; C picks it per handshake
  from a fixed list of six (`RIDGES`) by leaving out X's anchors one at a time and keeping the ridge whose
  rebuilt points land closest to its own words. No candidate word enters that choice.
- **relay.** C holds the candidate words. It decodes the message, picks a word, and sends that word afresh
  as its own distances to its S2 anchors. This is the interpreter that knows the word.

**Two in a row** (A only): X holds list T1, C1 holds T1 and T2, C2 holds T2 and T3, Y holds T3; four
different models; both interpreters blind. C2 rebuilds from what C1 sent on, with C1's table, the same way.

Also read, gating nothing:

- **direct**: the first-contact pairing of X's S1 against Y's S2 on these same splits, no interpreter;
- **blind with the true dictionaries** in place of the found ones: what the two searches cost;
- **likeness**: a simpler blind interpreter, the first one written. It scores the message against its own
  S2 words as if they were the candidates and forwards the scores; Y reads them with the sign turned;
- **a council**: Y adds up what it got through every available interpreter before picking;
- the readings over **any** third model, beside the gated readings below;
- how much of each dictionary the search got right; and one model in all three seats.

## the decision

A row is one sender, one receiver, one interpreter and one split. The gated readings use rows where sender
and receiver are of different families **and the interpreter is of a third family**, neither the sender's
nor the receiver's. An interpreter from the sender's own family is close to the sender itself reading both
lists, which first contact already measured as its ceiling; it is reported and not gated. That leaves 24
sender-receiver-interpreter triples on A (72 rows) and 492 on J (1,476 rows). Two in a row uses every
ordered four of different models on A with sender and receiver of different families (96 fours, 288 rows);
with three families among five models its interpreters cannot both be of a third family.

The bars for a word are June's own: ten times chance.

```gates
{"gates": {"G_ctrl": {"metric": "result.control.ok", "op": ">=", "value": 1,
                      "power_basis": "June's VOID-PIPELINE bar of 0.99: with one model in all three seats and an interpreter that holds the word, both handshakes are with a copy and the word must come back; 30 such rows on J and 15 on A",
                      "metric_means": "1 if, in every row with one model as sender, interpreter and receiver, the relay arm returns at least 0.99 of the candidate words; else 0"},
           "G_word_A": {"metric": "result.A.blind.top1", "op": ">=", "value": 0.1429,
                        "power_basis": "June's rule on the bank, ten times the chance of 1 in 70, the bar first contact used; 72 rows, each two 196-anchor handshakes",
                        "metric_means": "the August bank, sender and receiver with no anchor word in common, a blind interpreter of a third family: mean share of the 70 candidate words the receiver picks right"},
           "G_word_J": {"metric": "result.J.blind.top1", "op": ">=", "value": 0.1042,
                        "power_basis": "June's own gate bar, ten times the chance of 1 in 96, the bar direct first contact missed at 0.0882; 1,476 rows",
                        "metric_means": "June's words, sender and receiver with no anchor word in common, a blind interpreter of a third family: mean share of the 96 candidate words the receiver picks right"},
           "G_every": {"metric": "result.every_pair_ok", "op": ">=", "value": 1,
                       "power_basis": "direct first contact was all or nothing: 9 of 16 pairs on the bank got 0.06 or less. The claim an interpreter would add is that no pair is left out, so the bar is on the worst pair, not the mean; 16 ordered pairs on A and 80 on J, each a mean over its third-family interpreters and three splits",
                       "metric_means": "1 if on both word sets every cross-family ordered pair of sender and receiver reads at least ten times chance through blind third-family interpreters (mean over those interpreters and splits); else 0"},
           "G_blind": {"metric": "result.blind_keeps_ok", "op": ">=", "value": 1,
                       "power_basis": "the share is fixed here, before the run: 0.8. An interpreter that must know the word is a relay of two ordinary handshakes; the new claim is that it need not, and it is only worth making if little is lost",
                       "metric_means": "1 if on both word sets the blind arm's mean top-1 is at least 0.8 of the relay arm's on the same rows; else 0"},
           "G_chain": {"metric": "result.A.chain.top1", "op": ">=", "value": 0.1429,
                       "power_basis": "the same ten-times-chance bar on the bank; 288 rows, each three 130-anchor handshakes and two blind interpreters",
                       "metric_means": "the August bank, three lists of 130, two blind interpreters in a row between a sender and a receiver of different families: mean share of the 70 candidate words the receiver picks right"}},
 "outcomes": [{"when": {"G_ctrl": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_word_A": true, "G_word_J": true, "G_every": true, "G_blind": true, "G_chain": true},
               "verdict": "INTERPRETER__a_word_crosses_for_every_pair__interpreter_need_not_know_it__two_in_a_row_hold"},
              {"when": {"G_word_A": true, "G_word_J": true, "G_every": true, "G_blind": true},
               "verdict": "INTERPRETER__a_word_crosses_for_every_pair__interpreter_need_not_know_it__two_in_a_row_fall_short"},
              {"when": {"G_word_A": true, "G_word_J": true, "G_every": true},
               "verdict": "INTERPRETER__a_word_crosses_for_every_pair__knowing_the_word_carries_more"},
              {"when": {"G_word_A": true, "G_word_J": true},
               "verdict": "INTERPRETER__a_word_crosses_on_average__some_pairs_left_out"},
              {"when": {"G_word_A": true, "G_chain": true},
               "verdict": "INTERPRETER__a_word_crosses__august_bank_only__two_in_a_row_hold"},
              {"when": {"G_word_A": true},
               "verdict": "INTERPRETER__a_word_crosses__august_bank_only"},
              {"when": {"G_word_J": true},
               "verdict": "INTERPRETER__a_word_crosses__june_words_only"},
              {"when": {}, "verdict": "INTERPRETER__nothing_crosses_through_a_blind_interpreter"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict. The receipt's `gates` give every
gate, whichever row is reached.

## what each row would and would not license

- **a_word_crosses_for_every_pair__interpreter_need_not_know_it**: two models with no reference word in
  common pass a word through a third model of another family, at ten times chance or better for every
  pair on both word sets, and the third model does it without holding the word, at 0.8 or more of what it
  carries when it does. It licenses "an interpreter that shares one list with each side is enough, and it
  can be blind". It does **not** license: that nothing is shared (sender and receiver both hold the
  candidate words; the interpreter holds both anchor lists and is told which is which; on J the two lists
  hold the same kinds); that the word crosses *well* (the RESULT gives the number beside the ordinary
  handshake's); secrecy from the interpreter (a blind interpreter does not hold the word, but nothing here
  tests whether it could work it out); anything beyond these models and word sets.
- **…two_in_a_row_hold / fall_short**: whether a second blind interpreter still leaves ten times chance.
- **…knowing_the_word_carries_more**: it works for every pair, and a blind interpreter loses more than a
  fifth of what one that knows the word carries.
- **…on_average__some_pairs_left_out**: the mean clears the bar and at least one pair does not. The
  interpreter then does not fix first contact's all-or-nothing, and the RESULT names the pairs.
- **…august_bank_only / june_words_only**: one word set clears the bar.
- **nothing_crosses_through_a_blind_interpreter**: a loss, shipped as one. The relay arm's reading then
  says whether an interpreter that knows the word still works.
- **INVALID**: no other number is read.

## the author's prior, written before the run

| gate | chance it holds | what the author expects |
|---|---|---|
| G_word_A | 0.85 | blind 0.35 to 0.65 on the bank; relay 0.5 to 0.65 |
| G_word_J | 0.80 | blind 0.2 to 0.45 on June's words; relay 0.4 to 0.55. At 48 anchors the found dictionaries were 0.85 right on average, with whole pairs wrong |
| G_every | 0.35 | the least sure. At 48 anchors first contact's full-overlap rows had a floor of 0.000 on J: some same-words handshakes fail outright, and a pair whose only third-family routes run through one of those is left out. The mean over 5 to 8 interpreters may or may not cover it |
| G_blind | 0.40 | on made-up data the rebuilt point kept 0.95 of the relay on the bank-like world and 0.63 on the June-like one, so June's 48 anchors are the risk. A wrong pick by a relay loses the word outright while a rebuilt point degrades gently, which should favour blind on real models, where the relay's own picks are wrong a quarter of the time |
| G_chain | 0.60 | 0.15 to 0.4; three shorter handshakes and two blind hops |
| the top row | 0.15 | |

## what was seen before this seal

- Everything on this branch, on these same arrays. In particular first contact's receipt: with half the
  anchors and **the same words on both sides** the handshake read 0.7245 on J and 0.7777 on A, with 0.849
  and 0.728 of the dictionary right and a floor over rows of 0.000 on J and 0.614 on A; with no word in
  common, 0.0882 and 0.2670, and the sibling pairing chosen by the sender 0.256 and 0.679. The legs of an
  interpreter's path are those same-words handshakes on new splits, so the author knew roughly what each
  leg carries before choosing the bars. The bars are June's ten times chance and were not moved.
- Made-up data only: the code check of this runner, described at the end, and the comparison that chose
  the blind arm (`made_up_interpreter.py`, `made_up_interpreter.txt`). The likeness interpreter was written
  first and read 0.318 and 0.682 on the two made-up worlds against a relay at 0.812 and 0.993; the rebuild
  read 0.508 and 0.939, so the rebuild is the arm this plan gates. Its list of ridges and the
  leave-one-out rule were fixed there. No real array was read to choose between them.
- Not seen: any path through a third model, blind, guided or relayed, on any real array; any handshake at
  130 anchors on the bank; any reading on this plan's splits.

## known limits, written before the run

- The candidate words are shared by sender and receiver, and the receiver picks from a closed list (96 or
  70). In the relay arm the interpreter holds them too.
- The interpreter is told which of its words form the list it shares with each side. It is not told the
  order; each handshake is still label-free.
- "No shared anchor" is tested by splitting one list, as in first contact. On J both lists hold the same
  8 kinds in equal numbers.
- The gated rows need a third family. On A that leaves one or two interpreters per pair; on J between five
  and eight.
- The blind interpreter uses the sender's whole anchor table, not only the message. The handshake already
  gives it that table; a sender that showed no table could not be interpreted this way.
- The rebuilt point is measured in the frame of the list the interpreter shares with the sender, and the
  receiver's frame is centred on the other list. Nothing corrects for that.
- "Blind" means the interpreter's arrays for the candidate words are never read and it never names a word.
  It does not mean the interpreter could not identify the word if it tried and held it.
- Five and ten small models, one lab, arrays from one extraction each. The search's settings were fixed on
  other data and are not tuned here.

## rules for the run

- One run of `python papers/mind-instrument/telepathy-v1/run_interpreter.py --cache DIR`, unmodified, writes
  `receipt_interpreter.json`. `--cache` keeps finished handshakes on disk so that a run killed part-way
  picks up where it stopped; every handshake is seeded by its own job, so the receipt does not depend on
  how often the run was restarted. The receipt is committed whatever it says.
- Any change to a locked file, a list size, a bar or a split rule is an amendment, sealed with
  `prereg-ci seal --amends` and a `seen` level.

## locked files (sha256)

- `run_interpreter.py` `402a8317c6867fe6be5ed5d83bb41e89807f34ef4340766ff943289da995b829`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`

The arrays: `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91` and the five August files `run_landmarks.A_FILES` names; the receipt records the sha256 of each.

The smoke check behind this seal (`run_interpreter.py --smoke`: made-up "models" on two made-up word sets,
1,260 handshakes, code check only) wrote verdict `INVALID__smoke`. On those made-up worlds, gated rows, blind,
guide, relay and likeness: the clustered ten-model set read 0.489, 0.368, 0.763 and 0.284, with the direct
pairing at 0.235 and blind at 0.64 of relay; the uneven five-model set read 0.934, 0.753, 0.993 and 0.707,
with the direct pairing at 0.265 and blind at 0.94 of relay, and two blind interpreters in a row at 0.764.
Every pair cleared the bar on both, so on made-up data the every-pair gate was true and the blind-keeps gate
false. With one model in all three seats the relay and the blind arm both returned every word in all 45
rows. Those numbers test the code paths and say nothing about any real model.
