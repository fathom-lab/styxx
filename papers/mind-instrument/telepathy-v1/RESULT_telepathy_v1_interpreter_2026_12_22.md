# RESULT: telepathy v1, the interpreter. Two models that share no anchor word pass a word through a third model that holds both lists: 0.671 on the August bank (chance 0.014) and 0.307 on June's words (chance 0.010), for every pair, with an interpreter that never holds the word. Five gates of six

Fathom Lab, 2026-12-22 (UTC). Scored against `PREREG_telepathy_v1_interpreter_2026_12_22.md`, sealed at
commit `b53f6816` (seal line 14 of `prereg-ci.seals.jsonl`) and pushed before the run. Receipt:
`receipt_interpreter.json`. One run, 3816 seconds on 4 CPU cores, numpy only, from committed arrays. No
model was loaded. One lab, one machine, written by an AI agent working for the lab. Outside reruns: 0.

## verdict: `INTERPRETER__a_word_crosses_for_every_pair__knowing_the_word_carries_more`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: with one model
in all three seats, an interpreter that holds the word returned every word in all 45 rows. Of the five
result gates, four are true:

| gate | reading | bar | |
|---|---|---|---|
| a word crosses through a blind interpreter, August bank | 0.6708 | 0.1429 (ten times chance) | **true** |
| a word crosses through a blind interpreter, June's words | 0.3066 | 0.1042 (ten times chance) | **true** |
| every pair of sender and receiver clears its bar, on both word sets | worst pair 0.571 on the bank, 0.166 on June's words | 0.1429 and 0.1042 | **true** |
| the blind interpreter keeps 0.8 of what one that knows the word carries, on both | bank 1.05, June's words 0.57 | 0.8 on both | **false** |
| two blind interpreters in a row, August bank | 0.3613 | 0.1429 | **true** |

What was run. The sender X holds anchor list S1 and the receiver Y holds S2, with **no word in common**,
and X and Y exchange nothing directly. A third model C holds both lists and has made the ordinary
handshake with each side over the list they share (same words, hidden orders, the told-nothing search).
A word X knows is then passed to Y through C. The gated rows use a sender and receiver of different
families and an interpreter of a **third** family.

Three interpreters were run:

- **blind**: C does not hold the word. From X's message and X's anchor table it rebuilds the word as a
  point in its own space, and sends on that point's distances to its S2 words. C's arrays for the
  candidate words are never read.
- **relay**: C holds the candidate words. It decodes the message, picks a word and sends that word afresh.
- **guide**: C sees no message. It hands over a pairing of S1 words with their nearest S2 words.

Mean share of the candidate words the receiver picks right:

| | **blind** | relay | guide | no interpreter, same splits | chance |
|---|---|---|---|---|---|
| **August bank**, five models, two lists of 196, 70 candidates, 72 rows | **0.671** | 0.637 | 0.595 | 0.232 | 0.014 |
| **June's words**, ten models, two lists of 48, 96 candidates, 1,476 rows | **0.307** | 0.540 | 0.189 | 0.058 | 0.010 |

For scale: two models that hold **the same** half-list read 0.778 on the bank and 0.725 on June's words
(first contact's receipt, other splits).

## 1. through an interpreter the word crosses for every pair

- First contact was all or nothing: on these splits the direct pairing reads 0.232 on the bank with 9 of
  16 pairs at the bar, and 0.058 on June's words with 10 of 80.
- Through a blind third-family interpreter **all 16 pairs on the bank read 0.57 to 0.81**, and **all 80
  pairs on June's words read 0.17 to 0.44**. The seven bank pairs the direct pairing left under the bar
  read 0.61 to 0.81.
- On the bank every one of the 72 rows clears the bar; the lowest is 0.371.
- On June's words 167 of 1,476 rows do not, and 27 read zero. Those are rows where one of the two
  handshakes failed: the weaker dictionary is 0.20 right in them, against 0.84 in the rest. The gate is on
  a pair's mean over its five to eight interpreters and three splits, and it holds. A pair with only one
  interpreter to turn to would sometimes get nothing.

## 2. the interpreter does not have to know the word, on the bank

- On the bank the blind interpreter carries **more** than the one that holds the word: 0.671 against
  0.637, higher in 40 of 72 rows. A relay that picks the wrong word loses it outright. A rebuilt point
  that is a little off still lands near the right word.
- On June's words it is the other way round: 0.307 against 0.540, and the blind arm is higher in 30 of
  1,476 rows. With 48 anchors a point is rebuilt from too little. So the gate, which needed 0.8 on both
  word sets, is **false**, and the verdict says knowing the word carries more.
- With one model in all three seats the blind interpreter returns every word on the bank (1.000) and
  0.887 on June's words. What is lost across models is the difference between models, not the method.
- The first blind interpreter written, which forwards likeness scores, reads 0.386 and 0.179. The rebuild
  was chosen over it on made-up data before the seal (`made_up_interpreter.txt`).

## 3. two blind interpreters in a row still carry a word

- Bank, three lists of 130, four different models, neither interpreter holding the word: **0.361** over
  288 rows, against a chance of 0.014. Each of the 16 sender-receiver pairs reads 0.248 to 0.563 as a mean
  over its 18 rows, so all 16 clear the bar.
- 58 of the 288 rows are under the bar, the lowest at chance. Two interpreters that both hold the word
  read 0.546 on the same rows.

## 4. what the search costs, and what a council adds

- With the true dictionaries in place of the found ones the blind arm reads 0.807 on the bank and 0.390
  on June's words. The two searches cost 0.14 and 0.08. At these list lengths the found dictionaries are
  0.71 to 0.78 right on the bank and 0.83 to 0.88 on June's words.
- If the receiver adds up what reaches it through every available interpreter before picking, it reads
  0.743 on the bank and 0.400 on June's words. That uses interpreters of any family; with third-family
  interpreters only, 0.693 and 0.367.
- The guide, which never sees a message, reads 0.595 on the bank. The same kind of pairing chosen by the
  sender itself read 0.679 in first contact.

## the prior, scored

| gate | the author's chance | expected | what happened |
|---|---|---|---|
| word, August bank | 0.85 | blind 0.35 to 0.65, relay 0.5 to 0.65 | held; blind 0.671, just above the range; relay 0.637 |
| word, June's words | 0.80 | blind 0.2 to 0.45, relay 0.4 to 0.55 | held; 0.307 and 0.540 |
| every pair | 0.35 | the least sure | held. The failed handshakes are there, as feared, and the mean over interpreters covers them |
| blind keeps 0.8 of relay | 0.40 | June's 48 anchors the risk | false, on June's words, as the risk was written. On the bank blind is ahead, which the author thought possible and did not expect |
| two in a row | 0.60 | 0.15 to 0.4 | held; 0.361 |
| the top row | 0.15 | | not reached: five of six |

## what this does and does not show

It shows that, on these models and word sets, two models with no reference word in common can pass a word
through a third model of another family that shares one list with each of them, for every pair tested,
and that on the larger word set the third model does it as well without holding the word as with.

It does not show:

- that nothing is shared. Sender and receiver both hold the candidate words and the receiver picks from a
  closed list of 70 or 96. The interpreter holds both anchor lists and is told which list is which;
- contact between strangers. The two lists are halves of one list, and on June's words both halves hold
  the same 8 kinds in equal numbers;
- that the word crosses as well as it does with a shared list: 0.671 against 0.778 on the bank, 0.307
  against 0.725 on June's words;
- secrecy from the interpreter. "Blind" means it does not hold the word and never names one. Nothing here
  tests whether an interpreter that did hold the candidate list could name the word from the point it
  rebuilt;
- that a pair can rely on any one interpreter. On June's words about one row in nine is under the bar;
- anything beyond five and ten small open models, one lab and one extraction of each array. On the bank a
  pair has only one or two third-family interpreters.

## files

`run_interpreter.py` (locked), `receipt_interpreter.json` (every row: `result.detail`),
`made_up_interpreter.py` and `.txt` (made-up data, before the seal). To repeat the run, see the README.
