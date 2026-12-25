# RESULT: telepathy v1, signals of their own. Told only right or wrong, two models' small readers settle on a code nobody designed. It names 0.685 of words that never came up, out of 192. A third model that took no part, shown 96 strings and no key, reads 0.617 of them. Six result gates of six

Fathom Lab, 2026-12-25 (UTC). Scored against `PREREG_telepathy_v1_signals_2026_12_25.md`, sealed at commit `f0539446`
(seal line 23) and pushed at 2026-12-25T07:01:11Z by GitHub's activity log, before the arrays it needs were pushed from
the laptop (08:22Z). The run was started here at about 09:38Z. Receipt: `receipt_signals.json`. One run, 1,126 seconds,
numpy only. One lab, written by an AI agent working for the lab. Outside reruns: 0.

**What learned, first of all.** Not the language models. Each player is one small linear layer that reads 48 numbers of a
model's stored state for a word. The two sides share no dictionary and no code. They do share the game: both look at the
same 32 words at the same time.

## verdict: `SIGNALS__two_models_make_a_code__it_names_new_words__a_third_reads_it_cold__it_survives_noise`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: with the sender's states dealt
to the wrong words, the game is still learned part of the way by rote (0.579 at the end), names 0.003 of new words and
leaves a listener 0.016.

| gate | reading | bar | chance | |
|---|---|---|---|---|
| new words the partner names, of 192 | 0.685 | 0.5 | 0.005 | **true** |
| the lowest of the 30 games | 0.568 | 0.25 | 0.005 | **true** |
| the same with 4-byte strings | 0.541 | 0.3 | 0.005 | **true** |
| a quarter of the symbols replaced at random | 0.538 | 0.35 | 0.005 | **true** |
| a third model, shown 128 words first | 0.600 | 0.5 | 0.005 | **true** |
| a third model, cold, 96 strings | 0.617 | 0.4 | 0.010 | **true** |

The gates are read on gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, 30 games.

## 1. the code

- The players are right 0.701 of the time in the first tenth of the game and 0.967 in the last, where a guess is 0.031.
- **It is not rote.** The 192 words never came up. Every one gets a string of its own, and the partner names 0.685 of them.
- It wears out slowly: 0.633 with a tenth of the symbols replaced, 0.538 with a quarter, 0.277 with half. With half of them
  lost 0.500, with three quarters lost 0.294.
- The older six set-aside models: 0.740.

## 2. the third model

- **Cold is all or little.** Over 30 games it reads 0.617 on average. In 19 it gets at least half of the 96 strings right.
  In 6 it gets a tenth or less, which is close to nothing. The older six models: 0.828.
- **It depends on who listens**: pythia-1.4b reads 0.890, gemma-3-1b 0.304.
- **It cannot be sure it has it.** A listener can see how well its table and the strings' table agree. In games it read at
  least half right that number runs from 0.586 up, in the others up to 0.639, and with a scrambled sender up to 0.649. The
  ranges overlap, so a listener could be wrong and not know.
- What it was given matters: the 96 words, in no order. It was not given one string's meaning.
- Taught, it needs a good deal: 0.186 after 32 words, 0.356 after 64, 0.600 after 128, 0.809 after 256. After 256 it reads
  the code better than the partner it was made with.
- **It is not spelling.** A listener that knows words only by their letters reads 0.010 cold, which is chance, and 0.039
  after 128 lessons.
- Using its cold answers as lessons for 96 further strings mostly fails: 0.109.

## 3. checks after the run (`checks_after_signals.py`, not gated)

- **Played again** by a player written a second time, with other random numbers, one game a sender and other listeners: 0.687
  of new words (lowest 0.599), 0.563 cold (lowest 0.208). The cold reading uses the same search as the sealed run, so that
  part is a second draw and not a second implementation.
- Given the wrong 96 words, a listener's own agreement number is 0.572 on average against 0.618 with the right ones.

## 4. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_new | 0.75 | 0.45 to 0.8 | true; 0.685 |
| G_every | 0.70 | the lowest holds bloom | true; 0.568, gemma-3-1b to bloom-560m |
| G_short | 0.75 | 0.3 to 0.6 | true; 0.541 |
| G_noise | 0.70 | 0.3 to 0.6 | true; 0.538 |
| G_taught | 0.75 | 0.45 to 0.8 | true; 0.600 |
| G_cold | 0.65 | uneven, most games far over a half | true; 0.617, uneven, 19 of 30 over a half |
| the top row | 0.50 | | yes |

The practice models had read higher on every line (0.764 of new words, 0.874 cold).

## 5. what this licenses, and what it does not

It licenses the row: two small linear layers on two unrelated models' states, told only right or wrong, settle on strings
that also name words they never used, and for a known set of 96 words the likeness among the strings is often enough for
a model that took no part to say which is which.

It does **not** license:

- that language models talk to each other, or would by themselves. People set up the game, the line-up and the reward.
- that the code is a language. It has no order, no grammar and nothing it says beyond which word.
- reading an unknown code about unknown things. The listener knew the set.
- that it can be read secretly or that it is safe from being read. Neither was the question. That a third model often
  reads it cold is a reason not to think of such a code as private.

## 6. disclosures

- The arrays are the sentence study's word states, read on the laptop by its own account between 05:19Z and 08:16Z. The
  sentence and vocabulary results were known when this run was started. Every file was sealed before either.
- The split draws some hand-written kinds into the 96 cold words, which helps a search that works by likeness.

## rerunning it

`python papers/mind-instrument/telepathy-v1/rerun.py --only signals`, about 19 minutes on 4 cores, no GPU.
