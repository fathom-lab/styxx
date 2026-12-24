# RESULT: telepathy v1, a model's own state for two words. A model reads "a hammer and a rose together", the one state it formed is sent, and another model names the first word 0.345 of the time (chance 0.007) and both words only 0.199 of the time, under the bar of 0.25 and at 0.297 of what the lab's arithmetic gives. Three result gates of five

Fathom Lab, 2026-12-24 (UTC). Scored against `PREREG_telepathy_v1_own_2026_12_22.md`, sealed at commit
`bfbe1f9f` (seal line 18 of `prereg-ci.seals.jsonl`). GitHub's activity log gives the push of the plan at
2026-12-22T22:32:18Z and the push of the extracted states at 2026-12-24T07:24:35Z (commit `da8abe39`). Receipt:
`receipt_own.json`. One scoring run of the unmodified runner, started at 08:45:52Z on this machine's clock, 188
seconds on 4 CPU cores, numpy only. **Here the models were run**: fifteen of them, on the lab's laptop, on
phrases that hold two words. Nobody averaged the two words. One lab, one extraction, written by an AI agent
working for the lab. Outside reruns: 0.

## verdict: `OWN__the_first_word_crosses__the_pair_is_rarely_whole`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: all fifteen models
are present, each read its 24 stored words back at a cosine of 1.0 as recorded (bar 0.999), and the arithmetic
mean of the two words, sent on these same pairs, reads what the plan had seen (0.806 of the words, bar 0.7; every
pair whole for one model on both sides).

| gate | reading | bar | |
|---|---|---|---|
| one model on both sides, the first word comes back | 0.587 | 0.5 | **true** |
| two different families, the first word comes back | 0.345 | 0.25 | **true** |
| two different families, both words come back | 0.199 | 0.25 | **false** |
| that share over the arithmetic mean's share | 0.297 | 0.5 | **false** |
| two different families, the lowest of 28 pairs, first word | 0.229 | 0.0694 | **true** |

The gates are read on gemma-2-2b, gpt2, gpt2-large, pythia-410m, SmolLM2-1.7B and TinyLlama-1.1B, on 288
phrases for each of 28 ordered pairs. Chance is 0.007 for one word and one in 41,328 for the pair.

The reading kept was `after/fitted`, picked by the runner on the nine practice models: the state on the token
" together", which is neither word, turned into a point of the sender's word space by **a map trained on the
sender's own 576 pairs of anchor words**. No test word is in those pairs.

## 1. what the state gives up, and what gets lost on the way

| | first word | second word | both |
|---|---|---|---|
| one model on both sides, its own state | 0.587 | 0.850 | 0.508 |
| two families, its own state | **0.345** | 0.582 | **0.199** |
| two families, the lab's arithmetic mean | 0.808 | 0.805 | 0.669 |
| two families, the second word's state alone | 0.002 | 0.942 | 0.002 |

The loss comes in two steps. About half the pairs are already gone at home, where the arithmetic loses none:
the reading does not find the first word in the sender's own state. Crossing to another model then takes the
pair from 0.508 to 0.199. The receiver was told there were two words.

The first word is found more often than chance for every pair of models, and is at or over 0.25 in 26 of the 28.
Both words are at or over 0.25 in 5 of the 28; the best, gemma-2-2b to SmolLM2-1.7B, is 0.458. The second word
comes back more often than the first in all 28.

The six set-aside models read about the same as the nine practice models (0.371 first, 0.215 both).

## 2. the menu of six readings, two families, set-aside models

| state, reading | first word | second word | both |
|---|---|---|---|
| on the second word, plain | 0.009 | 0.934 | 0.008 |
| on the second word, centred on pairs | 0.010 | 0.936 | 0.009 |
| on the second word, fitted | 0.188 | 0.746 | 0.137 |
| after both words, plain | 0.021 | 0.067 | 0.001 |
| after both words, centred on pairs | 0.050 | 0.418 | 0.019 |
| after both words, fitted (kept) | 0.345 | 0.582 | 0.199 |

**Without a trained map the first word is not there to be read.** A state read on the second word, sent as every
earlier study sends a word, gives the second word and the first at about chance. This is the trap the plan was
built around: that reading would score 0.47 on "share of the words that come back" and mean nothing.

## 3. checks after the run (`checks_after_own.py`, not gated)

- **Fitted, rebuilt and peeled again by another route**, with the map's strength picked on other folds: 0.345
  first, 0.582 second, 0.199 both, lowest pair 0.229. The same as the receipt. It picked the same strength.
- **The map does not make the words up.** Fitted on the same states with the targets shuffled among the pairs, it
  gives the first word at 0.008 across models and 0.006 at home: chance.
- **The dictionary carries it.** Through a random dictionary, 0.008.
- **Asked for one word only.** A map trained to say just the first word names it 0.602 of the time at home and
  0.405 across; one for just the second, 0.920 and 0.701. So asking for one word at a time recovers a little
  more across models and hardly more at home. This was tried after the result, on the test models, and is a lead,
  not a finding.
- **The drawn words carry the pass.** First words drawn by seed with no filter come back at 0.539 (96 phrases);
  first words of a hand-written kind, 0.248 (192 phrases). On the hand-written kinds alone the first-word gate
  would sit at its bar, just under.

## 4. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_own | 0.50 | 0.3 to 0.7 | true; 0.587 |
| G_first | 0.50 | 0.15 to 0.45 | true; 0.345 |
| G_whole | 0.40 | 0.1 to 0.4 | **false**; 0.199 |
| G_half | 0.20 | under half | **false**; 0.297 |
| G_every | 0.40 | the lowest pair holds gpt2 | true; 0.229, gpt2 to gemma-2-2b |
| the top row | 0.12 | | not reached |
| any "crosses and is taken apart" row | 0.40 | | not reached |

The author expected a fitted reading to be kept, and it was; and `plain` to find the second word and nearly never
the first. That is right on the second word's token and wrong after it, where `plain` finds neither.

## between the seal and the run

The laptop's commit message (`da8abe39`) lists what was done there: one `--check`, one run of 70 minutes with no
restart, nothing downloaded or upgraded, the three files copied in as written, nothing scored and no array value
read. It says the lab's owner typed yes before the run. That account is the laptop session's own; what is checked
here is that the commit adds only those three files, that their hashes are the ones it states, that the pair list
is the plan's, and that every locked file has its sealed bytes. In the same time this machine ran the
tuned-receiver study on arithmetic messages, which read no phrase state and changed nothing here.

## what this shows

- One state that a small model forms by itself after reading two words holds both of them about half the time, by
  a linear reading trained on other words. A second model, told nothing but the distances, finds the first word
  0.345 of the time.
- The several-words result (0.673 of whole pairs) was a result about the lab's arithmetic. **It does not carry
  over to the states models form**, not at this layer with these readings: 0.199.

## what this does not show

- That a message of two words is delivered. It is not: four times in five at least one word is missing.
- Whether the state lacks the first word or the readings miss it. One layer (0.66 of the depth), two tokens and
  three linear readings were tried.
- That a better receiver would not help. The tuned receiver (`PREREG_telepathy_v1_tuned_2026_12_22.md`, a
  separate study) was not used, because this plan names the earlier one.
- Anything about sentences, relations between the words, large models or open vocabularies. The phrases are bare
  lists, the vocabulary is 288 lab-chosen words, the anchors are shared, and some phrases are ungrammatical.

## files

`PREREG_telepathy_v1_own_2026_12_22.md` (sealed), `extract_pairs_own.py`, `own_pairs.py`, `run_own.py` (locked),
`pairs_own_word.npz`, `pairs_own_after.npz`, `extract_pairs_own_meta.json` (from the laptop, as written),
`receipt_own.json`, `checks_after_own.py` and `checks_after_own.json` (after the run, not gated).
