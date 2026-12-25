# RESULT: telepathy v1, words first, then sentences. Once two models have swapped their words unlabelled, one can say who did what to whom from the state the other formed 0.507 of the time, each noun out of 5,175. Five models together, 0.904. The weakest pair misses its bar: five result gates of six

Fathom Lab, 2026-12-25 (UTC). Scored against `PREREG_telepathy_v1_swap_2026_12_25.md`, sealed at commit `93bf66e2` (seal
line 24) and pushed at 2026-12-25T12:03:08Z by GitHub's activity log, one second before the run was started. Receipt:
`receipt_swap.json`. One run, 686 seconds, numpy only. One lab, written by an AI agent working for the lab.
Outside reruns: 0.

**This is a second look at messages that missed.** The 384 messages are the sentence study's, scored this morning by
another receiver at 0.237 out of 288 nouns. The plan was written knowing that, and knowing how well each of these models
reads its own sentences. New sentences are what would settle it, and none has been read.

## verdict: `SWAP__words_first_then_who_did_what_to_whom__out_of_five_thousand__not_every_line`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: with the dictionary of anchors
shuffled, or the shared sentences' nouns dealt to the wrong sentences, 0.000 of messages are read.

| gate | reading | bar | |
|---|---|---|---|
| whole message right: both nouns, their roles, the verb, the voice | 0.507 | 0.5 | **true** |
| the lowest of the 30 pairs | 0.216 | 0.25 | **false** |
| more than the same receiver that was sent no words first | +0.344 | 0.2 | **true** |
| more than names from spelling alone | +0.471 | 0.3 | **true** |
| from one pass over one wording | 0.250 | 0.15 | **true** |
| five senders that read the same sentence | 0.904 | 0.75 | **true** |

A guess is right one time in 856,814,400. The first line is close to its bar: 0.007 over.

## 1. what the swap does

- **Without it 0.163, with it 0.507**, on the same messages, dictionaries and list of 5,175. Every one of the 30
  pairs gains. The largest is pythia-1.4b to gemma-3-1b, 0.115 to 0.719; gpt2-medium to Qwen3-0.6B goes from
  0.047 to 0.544.
- The verb and the voice are right in every message, and the nouns are the wrong way round in 0.0004 of them.
- One noun by itself is right 0.720 of the time.

## 2. what is left to lose

- **The ceiling is the sender reading itself**: 0.586, with its own words and the same 5,175 to choose from. What another
  model names from the same message is 0.507 of all, so the names cost 0.079. Of the test's 96 nouns 0.926 were named
  right in the swap. A perfect dictionary of anchors would give 0.542.
- **The miss is one sender.** Qwen3-0.6B reads 0.326 of its own sentences, and its five pairs are the five lowest, 0.216
  to 0.318. The pair under the bar is Qwen3-0.6B to bloom-560m. The other 29 are over it.
- With five senders the weakness goes: the lowest receiver has 0.883.

## 3. checks after the run (`checks_after_swap.py`, not gated)

- **Counted again by separate code**, from the sender's states in place of their distances, over all 26.8 million pairs of
  words for every message: 0.507, lowest 0.216, and no pair differs.
- **What is said in place of a missed noun is mostly its neighbour in meaning.** The commonest: `ghosts` for `ghost`,
  `rifle` for `pistol`, `clerk` for `cashier`, `electrician` for `carpenter`, `necklace` for `bracelet`, `janitor` for
  `cleaner`. 0.474 of the misses are another of the 96 test nouns. The study does not measure meaning; this is what the
  list of misses looks like.

## 4. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_whole | 0.75 | 0.45 to 0.65 | true; 0.507 |
| G_every | 0.65 | the lowest holds Qwen3-0.6B | **false**; 0.216, and it does |
| G_swap | 0.90 | 0.25 to 0.45 | true; 0.344 |
| G_spell | 0.85 | spelling gives 0.03 to 0.12 | true; spelling 0.036 |
| G_one | 0.80 | 0.15 to 0.35 | true; 0.250 |
| G_chorus | 0.85 | 0.75 to 0.95 | true; 0.904 |
| the top row | 0.50 | | no |

## 5. what this licenses, and what it does not

It licenses the row: two small models of different families that share 288 anchor words and 1,536 sentences, and have
swapped 5,175 unlabelled words, can pass one event told in a form both know, about half the time, and nine times in ten
when five models read it.

It does **not** license:

- that every pair can do it. One pair of 30 is under the bar.
- **that the second model understood the sentence.** What it brings is the names. The sentence is taken apart in the
  sender's own terms, by arithmetic the receiver does on the sender's distances.
- sentences in general: one frame, two voices, 16 known verbs, one closing word.
- a noun that was not sent beforehand. All 96 were in the swap, unlabelled and unannounced among 5,175.
- new sentences. These were read, and missed, before.
- a small message. The swap alone is 5,175 rows of 288 numbers.

## 6. disclosures

- The receiver and its rehearsal were written after the sentence study's result was known. It was developed on the nine
  practice models and rehearsed on the six older ones (0.580 there in the rehearsal, 0.585 in this run, whose searches start
  from other seeds). Nothing was changed after the seal.
- The commit that carries the plan also puts this morning's three results on the branch for the first time.

## rerunning it

`python papers/mind-instrument/telepathy-v1/rerun.py --only swap`, about 12 minutes on 4 cores, no GPU.
