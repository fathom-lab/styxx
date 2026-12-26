# RESULT: telepathy v1, told once. With no event in common, nothing explained and nothing told twice, one model works out 0.237 of another's sentences whole, where the method before gets 0.005, and then reads new ones 0.076 of the time, against 0.282 when told, and 0.305 when several strangers say them. Six result gates of six

Fathom Lab, 2026-12-26 (UTC). Scored against `PREREG_telepathy_v1_once_2026_12_26.md`, committed at `f7a8c653` (seal line 29)
and pushed, with its seal line, before the run, which was started at 22:11:31Z. Receipt: `receipt_once.json`. 3,355 seconds, numpy
only. One lab, written by an AI agent working for the lab. Outside reruns: 0.

**What is new.** In the strangers study every event stood on the sender's list twice, in the active and in the passive, and the
first noun of one telling was found as the last noun of the other. Here every event is told once, and the two lists still have no
sentence and no event in common.

## verdict: `TOLD_ONCE__sentences_cross__with_no_event_in_common_and_none_told_twice`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The controls held: no event is on both lists or twice on
one, and with the anchors dealt at random none of the six receivers says that it has understood.

| gate | reading | bar | |
|---|---|---|---|
| right about itself, of 36 lists | 0.944 | 0.9 | **true** |
| says it has understood and has not, lists | 1 | at most 1 | **true** |
| says it has understood, of 30 pairs | 0.767 | 0.7 | **true** |
| the stranger's sentences labelled wholly right | 0.237 | 0.2 | **true** |
| new sentences whole, one stranger | 0.076 | 0.06 | **true** |
| new sentences whole, several strangers | 0.305 | 0.2 | **true** |

The gates are read on gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, 30 ordered pairs of two
families. The sender's list has 576 sentences and the receiver's own the other 191 events. The messages are 384 new sentences, every noun
out of 5,175 words. Silence counts as nothing read. The last three bars were set at about two thirds of what the rehearsal on the
older six models read, and are lower than the strangers study's (0.35, 0.15 and 0.45).

## 1. what came across

| sender | understood by | its sentences labelled wholly right | last noun | first noun | verb | new sentences whole | when told |
|---|---|---|---|---|---|---|---|
| gpt2-medium | 5 of 5 | 0.206 | 0.800 | 0.263 | 0.805 | 0.054 | 0.421 |
| pythia-1.4b | 5 of 5 | 0.540 | 0.691 | 0.618 | 0.996 | 0.246 | 0.445 |
| Qwen3-0.6B | 0 of 5 | 0.005 | 0.296 | 0.022 | 0.707 | 0.000 | 0.123 |
| bloom-560m | 5 of 5 | 0.285 | 0.808 | 0.337 | 0.929 | 0.080 | 0.331 |
| gemma-3-1b | 4 of 5 | 0.120 | 0.549 | 0.255 | 0.726 | 0.015 | 0.156 |
| mamba-1.4b | 4 of 5 | 0.268 | 0.731 | 0.377 | 0.866 | 0.064 | 0.213 |

- Of the stranger's own sentences: the last noun is right 0.646 of the time and the first 0.312, out of 192, the verb 0.838, out of 16,
  and the voice 0.964.
- New sentences come through whole 0.076 of the time from one stranger. Told what every sentence on the same list says, the
  reader gets 0.282.
- **The strangers study's own method, on the same lists, labels 0.005 of them wholly right.**
- The lowest pairs, by labels: pythia-1.4b to gpt2-medium 0.000, Qwen3-0.6B to gemma-3-1b 0.000, Qwen3-0.6B to mamba-1.4b 0.004, Qwen3-0.6B to gpt2-medium 0.005.
- **Seven of the 30 pairs were not understood, all of them to or from Qwen3-0.6B**, and nothing was read there. In one of them, mamba-1.4b to
  Qwen3-0.6B, 0.430 of the nouns were right all the same, so it counts as wrong about itself.
- **One receiver was sure of itself and had it backwards.** gpt2-medium, hearing pythia-1.4b, took the active for the passive. In 0.745 of the
  list it had both nouns right and in each other's place, so who and whom are the wrong way round, and none is wholly right, on
  the list or among the new ones. Its halves agreed all the same, on 0.748 of the last nouns, and it said that it had understood.
  The plan allows one such claim, and this is the one. Three of its eight readings leaned the wrong way, and they
  outweighed the other five. (In the table above this pair counts as wrong in both nouns, which pulls pythia-1.4b down.)
- Over the 23 pairs that said they had understood, 0.304 of the list is labelled wholly right, and new sentences come through 0.100 of the time
  against 0.324 when told.
- Two halves of the anchors agreed on 0.270 or more of the last nouns where it said that it had understood, and on 0.010 or less with
  the anchors dealt at random.

| receiver | strangers understood | new sentences whole, hearing them together |
|---|---|---|
| gpt2-medium | 4 of 5 | 0.357 |
| pythia-1.4b | 4 of 5 | 0.245 |
| Qwen3-0.6B | 3 of 5 | 0.198 |
| bloom-560m | 4 of 5 | 0.365 |
| gemma-3-1b | 4 of 5 | 0.391 |
| mamba-1.4b | 4 of 5 | 0.276 |

## 2. what the first noun is found by

Inside a model a noun leaves a like mark on a sentence whether it stands first or last. The method takes the two marks to be half
alike, a number set on the older six. This is the same thing measured directly, by separate code that is told every label:

| model | the same noun, first and last (cosine) | two different nouns | a noun's nearest is itself, of 192 |
|---|---|---|---|
| gpt2-medium | 0.487 | -0.000 | 0.745 |
| pythia-1.4b | 0.592 | -0.002 | 0.922 |
| Qwen3-0.6B | 0.352 | 0.001 | 0.521 |
| bloom-560m | 0.606 | -0.001 | 0.932 |
| gemma-3-1b | 0.607 | -0.001 | 0.781 |
| mamba-1.4b | 0.497 | -0.001 | 0.854 |

The tie is there in every model, and weakest in Qwen3-0.6B, the one that nobody could read. It is not the whole story: bloom-560m and
gemma-3-1b have the strongest tie by the cosine, and pythia-1.4b is read far better than either.

## 3. checks after the run (`checks_after_once.py`, not gated)

- Asked of the sentences as text, no pair of lists has a sentence or an event in common, and no list tells an event twice
  (0, 0 and 0 over all pairs).
- The stored labels, counted again: 0.237 wholly right. 0.443 have one noun wrong.
- **Every eighth message read again by separate code**, starting from the odds the run stored: 0.067 against the run's 0.067, over
  all pairs, those not understood included. It agrees with the run on which messages are right in 0.997 of cases. **How the odds
  are worked out has not been written a second time.**
- The pair in the middle, bloom-560m to Qwen3-0.6B (0.047 whole): the first twelve of 24 messages at even steps, none left out.

| sent | said, by a stranger |
|---|---|
| the rocket followed the twin | the vessel followed the twin |
| the athlete pushed the package | the opponent pushed the package |
| the professor reached the teenager | the professor reached the girl |
| the tourist watched the girl | the consumer watched the girl |
| the deer replaced the telephone | the livestock replaced the telephone |
| the photographer guarded the wife | the leader guarded the wife |
| the farm dropped the manager | the pastor crushed the manager |
| the witness moved the twin | the offspring moved the sub |
| the boy moved the cave | the cave moved the dungeon |
| the whale carried the actor | the painter passed the actor |
| the teenager joined the market | the neighbours joined the sample |
| the cow covered the surgeon | the physician covered the surgeon |

## 4. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_self | 0.75 | yes | 0.85 to 1.0. The risk is a receiver with the last nouns and hardly any first ones | 0.944 |
| G_claims | 0.75 | yes | 0 to 2 | 1 |
| G_most | 0.75 | yes | 0.73 to 1.0. Qwen3-0.6B is where it may go wrong, as before | 0.767 |
| G_list | 0.70 | yes | 0.18 to 0.35 | 0.237 |
| G_new | 0.65 | yes | 0.05 to 0.13 | 0.076 |
| G_chorus | 0.70 | yes | 0.18 to 0.4 | 0.305 |
| the top row | 0.45 | yes | | |

## 5. what this does and does not show

- It shows that two models need no sentence and no event in common, nobody to explain any, and no second telling, for one to work out
  a good part of what the other's sentences say, and to go on and read some new ones about words that are on neither list.
- **It costs a lot.** Told every event twice, the strangers study labelled 0.418 of the list whole and read 0.169 of the new sentences
  from one stranger and 0.596 from several. Here it is 0.237, 0.076 and 0.305. (The lists differ in length too: 768 sentences there, 576
  here.) One stranger alone is read poorly.
- **It is the first noun that goes missing.** It is wrong in 0.688 of the list, and in 0.320 it is the only thing wrong.
- **They are strangers in their sentences, not in everything.** The 288 anchor words are the same words on both sides, though nobody
  says which is which. Both lists are about the same 192 nouns and 16 verbs, in one form of sentence that the receiver knows.
- It takes it that every noun and verb is used about equally often, and that half the sentences are passive, as on its own list.
- "Understood" is about the last nouns. It does not say that the first ones came through.
- The messages and these pairs had been scored before. What is new is the lists, not the messages.
- The receiver names the event. It does not act on it.
- Small open models, common English nouns, one laptop's extraction, one lab.

## 6. deviations

None. The plan and its seal line were on the remote before the run, and the run was made once, unmodified.
