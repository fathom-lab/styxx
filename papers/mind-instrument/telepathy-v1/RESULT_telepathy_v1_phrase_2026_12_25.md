# RESULT: telepathy v1, the phrase receiver. One state a model formed by itself on reading "a hammer and a rose together" tells another model both words, in the right order, 0.479 of the time from one sender and 0.755 from four; the earlier reading of the same states gave 0.199. Five result gates of five

Fathom Lab, 2026-12-25 (UTC). Scored against `PREREG_telepathy_v1_phrase_2026_12_25.md`, sealed at commit `955c1811`
(seal line 20 of `prereg-ci.seals.jsonl`). GitHub's activity log gives the push of the sealed plan at
2026-12-25T04:08:59Z, and the run was started at 04:09:00Z by this machine's clock. Receipt: `receipt_phrase.json`. One
run, 313 seconds on 4 CPU cores, numpy only. **The states are the ones fifteen models formed on the lab's laptop on
2026-12-24**; no model was run for this study and nobody averaged two words. One lab, one extraction, written by an AI
agent working for the lab. Outside reruns: 0.

**How fresh the test is.** Neither the six set-aside models nor the 288 test phrases are new. The two-word study read
these same states and missed, and that miss is why this receiver was built. The nine practice models it was built on read
the same 288 phrases. What was kept from the six is this receiver: no version of it had been run on them. Phrases and
models that no part of this work has read would be a stronger test, and this is not that test.

## verdict: `PHRASE__a_models_own_two_word_thought_crosses_in_order__every_pair__ordinary_words_too__a_chorus_carries_most`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: the two-word study's own
reading, run here on the 28 set-aside pairs, gave back its committed receipt with no difference, and a receiver with a
wrong dictionary, or with the phrases' words dealt out wrongly, named no phrase.

| gate | reading | bar | the earlier reading | |
|---|---|---|---|---|
| one model on both sides, both words in order | 0.796 | 0.6 | 0.508 | **true** |
| two different families, both words in order | 0.479 | 0.4 | 0.199 | **true** |
| the lowest of the 28 ordered pairs | 0.295 | 0.2 | 0.073 | **true** |
| two families, both words of a hand-written kind | 0.370 | 0.3 | | **true** |
| four senders of other families, both words in order | 0.755 | 0.65 | not run | **true** |

The earlier reading's figures count a pair in either order; these ask for the order too. The gates are read on
gemma-2-2b, gpt2, gpt2-large, pythia-410m, SmolLM2-1.7B and TinyLlama-1.1B, 288 phrases a pair. A guess is right once
in 82,656.

**What changed is the question the receiver asks.** The two-word study fitted a map from a state to the words. This one
fits how words make a state, on the same 576 shared phrases, measures where that fit goes wrong, and asks which ordered
pair of its 288 other words would best have made the state it was sent. The learning moves from the sender to the
receiver. The sender fits nothing: it sends distances to its own states for the shared phrases.

## 1. the set-aside models

| | first word | second word | both, in order |
|---|---|---|---|
| one model on both sides | 0.818 | 0.972 | 0.796 |
| two families, one sender | 0.571 | 0.829 | **0.479** |
| two families, four senders | 0.792 | 0.948 | **0.755** |

- All 28 pairs read more than they did before. 22 are at or over the bar of 0.4 and 11 at or over 0.5.
- **The order comes with the words.** Both words the wrong way round: 0.00025 of messages.
- With the state on the second word sent beside it (reported, not gated), 0.543. The second word is being read there, so
  only the first word says much; it is found 0.567 of the time, as often as without it.
- Four senders go up one at a time as 0.497, 0.651, 0.716, 0.755. With one sender from every other family (ten) and all
  fifteen models listening, 0.843.

What is less good, in the receipt:

- **From one sender a phrase still fails to arrive whole more often than it arrives.**
- **Ordinary words are harder.** Phrases of two hand-written words come back at 0.370, phrases of two drawn words at
  0.732. Seven of the 28 pairs are under 0.3 on the hand-written ones.
- **gpt2 is the weak model** on both sides: 0.389 sending and 0.346 receiving, against 0.441 to 0.610 for the others. The
  two lowest pairs hold it, and so does the lowest chorus (0.622).
- **The set-aside models read lower than the practice models** between families (0.479 against 0.529) and higher at home
  (0.796 against 0.735).

## 2. checks after the run (`checks_after_phrase.py`, not gated)

- **The receiver written again** from the plan's words, with other arithmetic, no cut in rank and errors measured on
  other folds of words: 0.476 in order, 0.564 first, 0.830 second, lowest pair 0.278.
- **What each part carries**, on the same messages:

  | receiver | both, in order |
  |---|---|
  | a map from states to each word, fitted at the receiver | 0.300 |
  | words to states, errors not weighed | 0.127 |
  | words to states, errors weighed, each word named by itself | 0.391 |
  | the whole receiver: errors weighed, the two words named together | 0.479 |

  Turning the question round is worth nothing by itself, and is worse than the plain map, until the receiver weighs
  directions by the errors it measured.
- **More shared phrases would help.** With 144 of the 576 phrases it reads 0.112, with 288 0.290, with 432 0.404, with
  all 0.479. It has not levelled off.
- **The misses are near misses.** When a first word of a hand-written kind is missed, the word named instead is of the
  same kind 0.576 of the time, and for second words 0.739, where a random word would be 0.038 of the time.

The check was written after the result and its parts were chosen then. No part was tried and left out.

## 3. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_home | 0.80 | 0.62 to 0.78 | true; 0.796, above the range |
| G_whole | 0.75 | 0.38 to 0.54 | true; 0.479 |
| G_every | 0.75 | 0.18 to 0.33, the lowest pair holds gpt2 | true; 0.295, gpt2 and TinyLlama-1.1B, both ways |
| G_ordinary | 0.75 | 0.28 to 0.45 | true; 0.370 |
| G_chorus | 0.75 | 0.6 to 0.8 | true; 0.755 |
| the top row | 0.50 | | reached |

## what this shows

- **The two-word miss was mostly a miss of the reading.** A state that a small model forms after reading two words holds
  both, and their order, four times in five by this reading of its own states. The two-word RESULT could not say which it
  was. That study's sealed verdict stands for the reading it sealed.
- Another model, given distances and 576 shared phrases, finds both words in order about half the time, and three times
  in four when four models read the same phrase.
- How words build a state can be learned from phrases of other words, at the receiver, in its own terms.

## what this does not show

- **That it holds on phrases or models new to this work.** See "how fresh the test is".
- **Sentences.** The phrases are lists of two words in seven fixed frames, averaged. Nothing in them says who did what.
- **A cheap handshake.** It takes 576 phrases whose words the receiver is told, and a table of their distances.
- That a receiver could do it without knowing there are two words, or with a vocabulary past 288 lab-chosen words.
- That the models agree in a chorus: they read the same phrase.
- Anything about large models. Fifteen small ones, one extraction, one lab.

## files

`PREREG_telepathy_v1_phrase_2026_12_25.md` (sealed), `telepathy_phrase.py` and `run_phrase.py` (locked),
`practice_phrase.json` (before the seal), `receipt_phrase.json`, `checks_after_phrase.py` and `checks_after_phrase.json`
(after the run, not gated). The states are the two-word study's: `pairs_own_after.npz`, `pairs_own_word.npz`.
