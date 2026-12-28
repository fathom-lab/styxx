# RESULT: telepathy v1, sure. It says "I have understood" of 18 lists and is wrong about none, and of the new messages it is sure of 0.071 are wrong, where the study before missed with 0.265. It knows how well it understands each stranger to within 0.045. Seven result gates of seven

Fathom Lab, 2026-12-28 (UTC). Scored against `PREREG_telepathy_v1_sure_2026_12_28.md`, committed at `f6637d90` (seal line `telepathy-sure`)
and pushed, with its seal line, before the run, which was started at 00:16:04Z. Receipt: `receipt_sure.json`. 7,671 seconds, numpy only.
One lab, written by an AI agent working for the lab. Outside reruns: 0.

**The line that the trust study missed is met, and it is the same line.** The receiver does not understand more than it did. It asks the
strangers about each other: how often two of them come out alike tells it how well it understands each, with no label.

## verdict: `SURE__its_word_holds__and_it_knows_how_well_it_understands`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The controls held: no event is on both lists or twice on
one, and none of the six lists with the anchors dealt at random was claimed.

| gate | reading | bar | |
|---|---|---|---|
| lists it says it has understood: share wrong | 0.000 | at most 0.1 | **true** |
| of those, with active and passive the wrong way round | 0 | 0 | **true** |
| share of the 60 lists that it claims | 0.300 | 0.3 | **true** |
| sentences it is sure of: share wrong | 0.173 | at most 0.25 | **true** |
| new messages it is sure of: share wrong | 0.071 | at most 0.2 | **true** |
| share of all the new messages that it is sure of | 0.033 | 0.015 | **true** |
| how far off it is about how well it understands each stranger | 0.045 | at most 0.1 | **true** |

Read on gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, 30 ordered pairs of two families, with the
lists dealt twice: 60 lists. A list it claims is wrong if fewer than half of its nouns are right in their roles. A sentence or a message is
wrong if who, whom, the verb or the voice is.

## 1. what it says, and how often it is wrong

| what it says | how many | wrong | false confidence |
|---|---|---|---|
| "I have understood this list" | 18 of 60 | 0 | **0.000** |
| the study before, on the same readings | 16 of 60 | 1 | 0.062 |
| "I am sure of this new message" | 154 of 4,608 | 11 | **0.071** |
| the study before, on the same readings | 111 of 4,608 | 17 | 0.153 |
| "I am sure of this sentence", in the lists it claims | 2,409 of 10,368 | 416 | **0.173** |

**On messages it is sure more often than the study before and wrong half as often**, on the same readings: 154 and 0.071 beside 111 and 0.153.
That study's own run had 102 and 0.265. So part of the drop from 0.265 is in the new deal of the lists and not in the new rule; the
fair comparison is the one on the same readings.

**On lists it says a little more, and the gain is small.** 18 claims beside 16, and 13 lists that were right are still left unclaimed. The bar was
0.3 and it read 0.300: one list fewer would have missed it.

**It does not hold for every receiver by itself.** gpt2-medium in deal 2 was sure of 17 messages and 5 were wrong, which is 0.294.

| receiver | strangers it claims | messages whole, sure or not | sure of | of those wrong |
|---|---|---|---|---|
| bloom-560m, deal 1 | gpt2-medium, pythia-1.4b | 0.372 | 44 | 1 |
| gemma-3-1b, deal 1 | gpt2-medium, pythia-1.4b, mamba-1.4b | 0.307 | 12 | 1 |
| mamba-1.4b, deal 1 | gpt2-medium, pythia-1.4b | 0.341 | 15 | 0 |
| gpt2-medium, deal 2 | pythia-1.4b, bloom-560m | 0.312 | 17 | 5 |
| bloom-560m, deal 2 | gpt2-medium, pythia-1.4b | 0.432 | 29 | 2 |
| gemma-3-1b, deal 2 | gpt2-medium, pythia-1.4b | 0.336 | 10 | 0 |
| mamba-1.4b, deal 2 | gpt2-medium, pythia-1.4b | 0.365 | 27 | 2 |

## 2. how well it understands each stranger, by its own account

No label is used for its own guess: it comes from how the strangers' messages agree. Each pair of figures is its guess, then what is so.

| sender | lists claimed | of those wrong | right and not claimed | first nouns right: its guess, so | last nouns right: its guess, so | nouns right on the list |
|---|---|---|---|---|---|---|
| gpt2-medium | 6 of 10 | 0 | 3 | 0.192, 0.123 | 0.794, 0.776 | 0.630 |
| pythia-1.4b | 10 of 10 | 0 | 0 | 0.398, 0.340 | 0.855, 0.832 | 0.797 |
| Qwen3-0.6B | 0 of 10 | 0 | 0 | 0.011, 0.007 | 0.116, 0.102 | 0.158 |
| bloom-560m | 1 of 10 | 0 | 5 | 0.104, 0.055 | 0.731, 0.711 | 0.521 |
| gemma-3-1b | 0 of 10 | 0 | 0 | 0.128, 0.060 | 0.318, 0.274 | 0.367 |
| mamba-1.4b | 1 of 10 | 0 | 5 | 0.160, 0.084 | 0.476, 0.433 | 0.492 |

Over the 60 lists it is off by 0.062 for the first nouns and 0.027 for the last ones, and by less than a tenth in 0.892 of all.
With the anchors dealt at random it took itself to have 0.060 of the first nouns right at most.

**Its guess for the first nouns runs high** for every one of the six, by up to 0.08, which is what happens when strangers make the same mistake: it takes that for
understanding. For the last nouns it is closer. The order of the strangers it has right: the senders it takes itself to
understand best are the ones it does.

## 3. checks after the run (`checks_after_sure.py`, not gated)

- Asked of the sentences as text, no pair of lists has a sentence or an event in common, and no list tells an event twice
  (0, 0 and 0 over all 60).
- Every claim and every sure message settled again by separate code from what each reading was taken to say: 18 lists, 0 wrong;
  154 messages, 11 wrong; 0 settled otherwise than by the runner. How the odds of a list are worked out has not been written a second time.
- Its guess worked out another way, from every three strangers by dividing: 0.063 and 0.035 off, where the best fit is 0.062 and 0.027 off.
- What each part of the rule for messages does. Without it, the receiver would have been sure of:

| | how many | wrong | false confidence |
|---|---|---|---|
| without halves | 318 | 31 | 0.098 |
| without one alone | 163 | 14 | 0.086 |
| without clear | 284 | 31 | 0.109 |
| without heard again | 171 | 25 | 0.146 |

- **Where it was sure of a message and wrong**, all 11 times: one noun of the two is wrong and everything else is right, mostly by a word near it, as rocket and missile:

| receiver | sent | what it was sure it had heard |
|---|---|---|
| bloom-560m | the sailor faced the choir | the priest faced the choir |
| gemma-3-1b | the sailor faced the choir | the priest faced the choir |
| bloom-560m | the frog covered the pig | the monkey covered the pig |
| bloom-560m | the wagon covered the surgeon (passive) | the wagon covered the physician (passive) |
| gpt2-medium | the girl replaced the tourist | the girlfriend replaced the tourist |
| gpt2-medium | the tourist watched the girl (passive) | the tourist watched the girlfriend (passive) |
| gpt2-medium | the reporter dropped the bride (passive) | the reporter dropped the actress (passive) |
| gpt2-medium | the driver dropped the rocket (passive) | the driver dropped the missile (passive) |
| gpt2-medium | the officer touched the rocket (passive) | the officer touched the missile (passive) |
| mamba-1.4b | the reporter dropped the bride (passive) | the reporter dropped the actress (passive) |
| mamba-1.4b | the flag guarded the restaurant (passive) | the flag guarded the hotel (passive) |

## 4. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_lists | 0.75 | yes | 0 to 0.1. It claims more, and nearer to the line, than the study before | 0.000 |
| G_backwards | 0.93 | yes | 0 | 0 |
| G_claims | 0.75 | yes | 0.28 to 0.45 | 0.300 |
| G_sentences | 0.50 | yes | 0.18 to 0.3. The lists it adds are the weaker ones, and deal 2 below read 0.259 | 0.173 |
| G_messages | 0.80 | yes | 0.05 to 0.18. These six were harder than the older six last time | 0.071 |
| G_speaks | 0.60 | yes | 0.01 to 0.035 | 0.033 |
| G_knows | 0.85 | yes | 0.04 to 0.1 | 0.045 |
| the top row | 0.2 | yes | | |

## 5. what this does and does not show

- It shows that a receiver which hears several strangers say the same things can tell, with no label, how well it understands each, and which
  of their new messages it has: with small models and simple sentences.
- It does not show that it understands more. It says more of what it knows and less of what it does not.
- With none wrong in 18 lists the true rate could still be as high as about 0.15 (95%, if they were independent, which they are not quite).
- It is sure of 154 messages of 4,608. Of most of them it still says nothing.
- "Heard in other messages" leans on words coming back: each noun is in eight of the 384 messages here.
- With fewer than three strangers it cannot tell how well it understands any of them.
- The models, the messages and the shared sentences have been used before. The lists are dealt anew. The two deals of one pair are not two
  independent tries.
- "Strangers" is about sentences: the 288 anchor words, the 192 nouns, the 16 verbs and the form of the sentence are the same on both sides,
  and nobody says which is which.
- Small open models, common English nouns, one laptop's extraction, one lab. What crosses is a table of distances.

## 6. deviations

- None from the plan. The run went from beginning to end once. While it ran, a third plan (`PREREG_telepathy_v1_what_2026_12_28.md`) was written and sealed,
  and tried on the older models on the same machine; the run prints no result until it ends.
