# RESULT: telepathy v1, two strangers. With no sentence in common and nothing explained, one model works out 0.418 of another's sentences whole, and then reads new ones 0.169 of the time, against 0.300 when told, and 0.596 when several strangers say them. Six result gates of six

Fathom Lab, 2026-12-26 (UTC). Scored against `PREREG_telepathy_v1_strangers_2026_12_26.md`, committed at `28ceb71d` (seal line 28)
and pushed before the run, which was started at 03:19:13Z. Receipt: `receipt_strangers.json`. 2,242 seconds, numpy only.
One lab, written by an AI agent working for the lab. Outside reruns: 0.

**What is new.** In the study that took the explanations away, the two models had still read some of the same sentences, and
with none in common that method read nothing. Here they have none in common. The receiver works out what the stranger's
sentences say from its own way of reading and from how they lie among each other.

## verdict: `STRANGERS__sentences_cross__with_none_in_common`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The controls held: no event is on both lists, and with
the anchors dealt at random none of the six receivers says that it has understood.

| gate | reading | bar | |
|---|---|---|---|
| right about itself, of 36 lists | 0.972 | 0.9 | **true** |
| says it has understood and has not, lists | 0 | at most 1 | **true** |
| says it has understood, of 30 pairs | 0.767 | 0.7 | **true** |
| the stranger's sentences labelled wholly right | 0.418 | 0.35 | **true** |
| new sentences whole, one stranger | 0.169 | 0.15 | **true** |
| new sentences whole, several strangers | 0.596 | 0.45 | **true** |

The gates are read on gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, 30 ordered pairs of two
families. Each side has read about 768 sentences. The messages are 384 new ones, every noun out of 5,175 words. Silence counts as
nothing read.

## 1. what came across

| sender | understood by | its sentences labelled wholly right | nouns | verb | new sentences whole | when told |
|---|---|---|---|---|---|---|
| gpt2-medium | 5 of 5 | 0.606 | 0.810 | 0.893 | 0.306 | 0.432 |
| pythia-1.4b | 5 of 5 | 0.664 | 0.825 | 0.964 | 0.358 | 0.467 |
| Qwen3-0.6B | 0 of 5 | 0.017 | 0.156 | 0.538 | 0.000 | 0.202 |
| bloom-560m | 5 of 5 | 0.566 | 0.814 | 0.832 | 0.203 | 0.320 |
| gemma-3-1b | 4 of 5 | 0.263 | 0.526 | 0.795 | 0.047 | 0.154 |
| mamba-1.4b | 4 of 5 | 0.395 | 0.626 | 0.888 | 0.098 | 0.227 |

- Of the stranger's own sentences: the nouns are right 0.626 of the time, out of 192, the verb 0.818, out of 16, and the voice 0.982.
- New sentences come through whole 0.169 of the time from one stranger. Told what every sentence on the same list says, the
  reader gets 0.300.
- The lowest pairs, by labels: Qwen3-0.6B to gpt2-medium 0.008, Qwen3-0.6B to gemma-3-1b 0.010, Qwen3-0.6B to pythia-1.4b 0.014, Qwen3-0.6B to bloom-560m 0.021.
- **Seven of the 30 pairs were not understood, all of them to or from Qwen3-0.6B.** Hardly any of its own sentences could be worked out by any
  receiver. In all seven the receiver said that it had not understood, and read nothing. In one of them, mamba-1.4b to Qwen3-0.6B, 0.316 of
  the nouns were right all the same, just over the plan's line, so it counts as wrong about itself: the one list of 36.
- Over the 23 pairs that were understood, 0.538 of the list is labelled wholly right, and new sentences come through 0.220 of the time
  against 0.331 when told.
- Two halves of the anchors agreed on 0.332 or more of the nouns where it said that it had understood, and on 0.066 or less with the
  anchors dealt at random.

| receiver | strangers understood | new sentences whole, hearing them together |
|---|---|---|
| gpt2-medium | 4 of 5 | 0.552 |
| pythia-1.4b | 4 of 5 | 0.622 |
| Qwen3-0.6B | 3 of 5 | 0.500 |
| bloom-560m | 4 of 5 | 0.568 |
| gemma-3-1b | 4 of 5 | 0.669 |
| mamba-1.4b | 4 of 5 | 0.667 |

## 2. active and passive, found with nothing told

The method looks inside the sender for the one direction in which its sentences part most evenly into two heaps. Nothing in
that step mentions voice. Separate code that searches again, on all 1,536 shared sentences, finds active against passive in
every model: gpt2-medium 0.999, pythia-1.4b 1.000, Qwen3-0.6B 1.000, bloom-560m 0.999, gemma-3-1b 0.996, mamba-1.4b 0.993 of the sentences fall in the heap of their voice.
Which heap is the active one was settled rightly in 29 pairs of 30. The other is Qwen3-0.6B to pythia-1.4b, which was not understood.

## 3. checks after the run (`checks_after_strangers.py`, not gated)

- Asked of the sentences as text, no pair of lists has a sentence or an event in common (0 and 0 over all pairs).
- The stored labels, counted again: 0.418 wholly right. 0.325 have one noun wrong.
- **Every eighth message read again by separate code**, starting from the odds the run stored: 0.143 against the run's 0.142, over
  all pairs, those not understood included. It agrees with the run on which messages are right in 0.992 of cases. **How the odds
  are worked out has not been written a second time.**
- The pair in the middle, mamba-1.4b to pythia-1.4b (0.143 whole): the first twelve of 24 messages at even steps, none left out.

| sent | said, by a stranger |
|---|---|
| the rocket followed the twin | the dome followed the twin |
| the athlete pushed the package | the student pushed the package |
| the professor reached the teenager | the student reached the physician |
| the tourist watched the girl | the student watched the girl |
| the deer replaced the telephone | the wolves replaced the telephone |
| the photographer guarded the wife | the pastor guarded the wife |
| the farm dropped the manager | the nursery dropped the manager |
| the witness moved the twin | the jury moved the twin |
| the boy moved the cave | the slave moved the cave |
| the whale carried the actor | the whale carried the actress |
| the teenager joined the market | the grandson joined the tournament |
| the cow covered the surgeon | the baby covered the surgeon |

## 4. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_self | 0.85 | yes | 0.92 to 1.0 | 0.972 |
| G_claims | 0.90 | yes | 0 | 0 |
| G_most | 0.75 | yes | 0.75 to 1.0 | 0.767 |
| G_list | 0.75 | yes | 0.35 to 0.55 | 0.418 |
| G_new | 0.75 | yes | 0.15 to 0.3 | 0.169 |
| G_chorus | 0.75 | yes | 0.45 to 0.75 | 0.596 |
| the top row | 0.50 | yes | | |

## 5. what this does and does not show

- It shows that two models need no sentence in common, and nobody to explain any, for one to work out much of what the
  other's sentences say, and to go on and read new ones about words that are on neither list.
- **They are strangers in their sentences, not in everything.** The 288 anchor words are the same words on both sides, though nobody
  says which is which. Both lists are about the same 192 nouns and 16 verbs, in one form of sentence that the receiver knows.
- **It leans on every event being told twice**, in the active and in the passive. Without the second telling the first noun was
  almost lost on the older models. It also takes it that every noun and verb is used equally often.
- A good part of the nouns comes from something true inside each model: a sentence lies near the words it is about.
- The messages and these pairs had been scored before, with the key and with sentences in common. What is new is that both are
  gone, not the messages.
- The receiver names the event. It does not act on it.
- Small open models, common English nouns, one laptop's extraction, one lab.

## 6. deviations

- **The run was first started too early.** At 03:17:45Z the plan had been pushed and its seal line had not: the command that writes
  the line had been cut off, unnoticed. The run was stopped at 03:18:22Z, after 37 seconds, before it had printed or saved
  anything. The line was then written, pushed and checked on the remote, and the run started again from the beginning at
  03:19:13Z, with the same files.
- The rehearsal first counted labels in the sender's words; `practice_strangers.json` says what was counted again. That was before
  the seal.
