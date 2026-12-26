# RESULT: telepathy v1, nothing explained. One model reads who did what to whom from another's state 0.474 of the time when nobody ever told it what any of the other's sentences say, against 0.492 when told. With only half of what they have read in common, 0.301. Six result gates of six

Fathom Lab, 2026-12-25 (UTC). Scored against `PREREG_telepathy_v1_unexplained_2026_12_25.md`, committed at `6625bc70` (seal
line 26) and pushed at about 20:23Z. The run was started at 20:24:38Z. Receipt: `receipt_unexplained.json`. One run,
2,372 seconds, numpy only. One lab, written by an AI agent working for the lab. Outside reruns: 0.

**What is new.** In every sentence study here before, the receiver held a key: 1,536 shared sentences, and what each of the
sender's says. Here it holds none. It gets the sender's sentences as distances in an order that says nothing, and has to work
out by itself what they say, from its own reading of its own list.

## verdict: `UNEXPLAINED__no_sentence_explained__with_half_in_common`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The controls held: with the anchors dealt at random,
or two lists with nothing in common, no message is read (at most 0.000 for any sender).

| gate | reading | bar | |
|---|---|---|---|
| new events, same list: whole | 0.474 | 0.35 | **true** |
| same list: how far short of a receiver that is told | 0.019 | at most 0.1 | **true** |
| same list: sentences found, lowest pair | 0.871 | 0.5 | **true** |
| new events, half in common: whole | 0.301 | 0.2 | **true** |
| half in common: sentences it never read, labelled right | 0.677 | 0.4 | **true** |
| half in common: five senders, whole | 0.731 | 0.6 | **true** |

The gates are read on gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, 30 ordered pairs of two
families, 384 messages each, every noun out of 5,175 words.

## 1. the three pairs of lists

| what the two have read | whole | lowest pair | told | common sentences found | of those it calls common, rightly paired | never read, labelled right | five senders |
|---|---|---|---|---|---|---|---|
| the same 1,536 | 0.474 | 0.266 | 0.492 | 0.962 | 0.999 |  | 0.886 |
| 1,024 each, 512 in common | 0.301 | 0.000 | 0.386 | 0.834 | 0.868 | 0.677 | 0.731 |
| 1,024 and 768, 256 in common | 0.120 | 0.000 | 0.401 | 0.698 | 0.614 | 0.266 | 0.398 |

- `told` is the same reading from the same list with every label given.
- **Nobody tells the receiver which sentences are common.** With half in common it sorts them out by itself, and then labels the
  others, which it has never read, wholly right 0.677 of the time: both nouns out of 192, the verb and the voice.
- The lowest pairs. Same list: gemma-3-1b to pythia-1.4b 0.266, gemma-3-1b to bloom-560m 0.276, gemma-3-1b to Qwen3-0.6B 0.289. Half: gpt2-medium to Qwen3-0.6B 0.000, Qwen3-0.6B to gemma-3-1b 0.000, gemma-3-1b to Qwen3-0.6B 0.000. Quarter: gpt2-medium to Qwen3-0.6B 0.000, Qwen3-0.6B to gpt2-medium 0.000, Qwen3-0.6B to gemma-3-1b 0.000.
- **With half in common four of the 30 pairs read nothing at all**, every one of them to or from Qwen3-0.6B, and the lists there
  never line up. The other 26 pairs read 0.348 against 0.394 when told. The gate for every pair was set on the same list, where all
  30 hold, not on this one.
- The dictionary of anchors was 0.869 right as the search found it and 0.995 once the swapped words had mended it (lowest pair
  0.955). The 5,175 words were then named right 0.972 of the time.

## 2. checks after the run (`checks_after_unexplained.py`, not gated)

- **Every eighth message read again by separate code**, from states in place of distances and over all 26.8 million pairs of
  words, starting from the labels the run stored: same list 0.422 against the run's 0.422, half in common 0.286 against 0.286. It
  agrees with the run on which messages are right in 1.000 and 0.996 of cases. This checks the reading. **The matching itself has not
  been written a second time.**
- The stored labels, counted again: 0.958 right on the same list and 0.761 with half in common, as the receipt says. On the same
  list a wrong label nearly always has one noun wrong and the rest right.
- A first version of this check gave 0.000 because it named the words twice. That was a mistake in the check, not in the run.
- The pair in the middle on the same list, bloom-560m to mamba-1.4b (0.508 whole): the first twelve of 24 messages at even steps
  through the list, none left out.

| sent | said, with nothing explained |
|---|---|
| the rocket followed the twin | the aircraft followed the twin |
| the athlete pushed the package | the athlete pushed the package |
| the professor reached the teenager | the instructor reached the teenager |
| the tourist watched the girl | the tourist watched the girl |
| the deer replaced the telephone | the elk replaced the telephone |
| the photographer guarded the wife | the photographer guarded the wife |
| the farm dropped the manager | the farm dropped the manager |
| the witness moved the twin | the witness moved the twin |
| the boy moved the cave | the boy moved the cave |
| the whale carried the actor | the whale carried the actor |
| the teenager joined the market | the grandson joined the market |
| the cow covered the surgeon | the cow covered the surgeon |

## 3. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_same | 0.85 | yes | 0.4 to 0.5 | 0.474 |
| G_short | 0.85 | yes | 0.02 to 0.08 | 0.019, a little better |
| G_every | 0.75 | yes | one pair may lock on to the wrong thing | none did on the same list |
| G_half | 0.75 | yes | 0.2 to 0.4 | 0.301 |
| G_unread | 0.75 | yes | 0.4 to 0.75 | 0.677 |
| G_chorus | 0.80 | yes | 0.6 to 0.85 | 0.731 |
| the top row | 0.55 | yes | | |

Not foreseen: the four pairs that read nothing with half in common. On the older six all 28 pairs had worked there.

## 4. what this does and does not show

- It shows that the key was not needed: two models that have read some of the same sentences can find out which, and what the
  rest say, from distances alone, well enough to go on and read new sentences about words that are in none of them.
- **It is not two strangers.** With nothing in common the method reads nothing, and with a quarter in common it reads 0.120, with
  many pairs at or near zero. The 288 anchor words are the same words on both sides, though nobody says which is which, and the
  receiver knows the form every sentence has and the 16 verbs.
- The two lists were cut from one list of the lab's, so even the sentences not in common are about the same 192 nouns.
- The messages and these pairs had been scored before, with the key. What is new is that the key is gone, not the messages.
- The receiver names the event. It does not act on it.
- Small open models, one form of sentence, one laptop's extraction, one lab.

## 5. deviations

- None in the run. After the seal and before the run, the rehearsal's file `practice_unexplained.json` lost the line that named the
  plan, because `prereg-ci` read it as a receipt written before its seal. No number in it changed and it is not a locked file.
