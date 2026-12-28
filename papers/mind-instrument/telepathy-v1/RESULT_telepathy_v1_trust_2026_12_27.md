# RESULT: telepathy v1, trust. When it says "I have understood" it is right 17 times of 17, where the receiver before, held to the same line, was wrong 15 times of 46. Of the sentences it is sure of 0.192 are wrong. Of the new messages it is sure of 0.265 are wrong, against a bar of 0.2: a miss. Four result gates of five

Fathom Lab, 2026-12-27 (UTC). Scored against `PREREG_telepathy_v1_trust_2026_12_27.md`, committed at `9e71a98e` (seal line `telepathy-trust`)
and pushed, with its seal line, before the run, which was started at 03:37:39Z and, after the machine
restarted, again at 04:36:23Z (section 6). Receipt: `receipt_trust.json`. 6,994 seconds, numpy
only. One lab, written by an AI agent working for the lab. Outside reruns: 0.

**The number this study is after is false confidence: of all the times the receiver is sure, how often it is wrong.** In the study
before, a receiver that had who and whom the wrong way round throughout said that it had understood, and others said so with
hardly any first noun right. Nothing it reads is new here. What is new is when it speaks.

## verdict: `TRUST__on_lists_only`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The controls held: no event is on both lists or twice on
one, and none of the six lists with the anchors dealt at random was claimed.

| gate | reading | bar | |
|---|---|---|---|
| lists it says it has understood: share wrong | 0.000 | at most 0.1 | **true** |
| of those, with active and passive the wrong way round | 0 | 0 | **true** |
| share of the 60 lists that it claims | 0.283 | 0.15 | **true** |
| sentences it is sure of: share wrong | 0.192 | at most 0.25 | **true** |
| new messages it is sure of: share wrong | 0.265 | at most 0.2 | **FALSE** |

Read on gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, 30 ordered pairs of two families, with the
lists dealt twice: 60 lists. A list it claims is wrong if fewer than half of its nouns are right in their roles. A sentence or a message is
wrong if who, whom, the verb or the voice is.

## 1. what it says, and how often it is wrong

| what it says | how many | wrong | false confidence |
|---|---|---|---|
| "I have understood this list" | 17 of 60 | 0 | **0.000** |
| "I am sure of this sentence", in those lists | 2,116 of 9,792 | 407 | **0.192** |
| "I am sure of this new message", from several strangers | 102 of 1,920 | 27 | **0.265** |
| the study before, by its own signs, on the same readings and held to the same line | 46 of 60 | 15 | 0.326 |

**The last line is a miss.** A quarter of the new messages it was sure of were wrong, and the plan allowed a fifth. So its word holds on whole
lists and on sentences inside them, and it does not yet hold on new messages.

**What it pays for this is silence.** 15 lists were right and it did not claim them. It says nothing about most strangers. That was the
trade the plan made, and it is a large one: about as many right lists were left unclaimed as were claimed.

| sender | lists claimed | of those wrong | right and not claimed | first nouns the two alone have alike | nouns right | voice the right way |
|---|---|---|---|---|---|---|
| gpt2-medium | 5 of 10 | 0 | 3 | 0.211 | 0.591 | 1.000 |
| pythia-1.4b | 9 of 10 | 0 | 1 | 0.592 | 0.782 | 1.000 |
| Qwen3-0.6B | 0 of 10 | 0 | 0 | 0.026 | 0.184 | 1.000 |
| bloom-560m | 3 of 10 | 0 | 3 | 0.215 | 0.516 | 1.000 |
| gemma-3-1b | 0 of 10 | 0 | 0 | 0.151 | 0.352 | 1.000 |
| mamba-1.4b | 0 of 10 | 0 | 8 | 0.143 | 0.542 | 1.000 |

**Which way round, active or passive, came out right in all 60 lists.** By the signs of the study before, on the same readings, four would
have been backwards, and one of those claimed: pythia-1.4b to gemma-3-1b in the second deal. The new receiver had that list right, with
0.804 of the nouns, and did not claim it, because its signs leaned by 2.3 and the line is 4. pythia-1.4b to gpt2-medium, the pair that
was backwards in the study before, came out right in both deals and was claimed in both.

Four of the 17 claims have fewer than 0.6 of the nouns right. The lowest has 0.512, and the line is one half.

With the anchors dealt at random the two that read alone had 0.012 of the first nouns alike at most. Over all 60 lists, how alike they were
goes with how many nouns were right: correlation 0.843.

| receiver | strangers it claims | messages whole, sure or not | sure of | of those wrong |
|---|---|---|---|---|
| bloom-560m, deal 1 | gpt2-medium, pythia-1.4b | 0.396 | 21 | 5 |
| gemma-3-1b, deal 1 | gpt2-medium, pythia-1.4b | 0.232 | 11 | 3 |
| gpt2-medium, deal 2 | pythia-1.4b, bloom-560m | 0.331 | 24 | 7 |
| pythia-1.4b, deal 2 | gpt2-medium, bloom-560m | 0.104 | 9 | 6 |
| bloom-560m, deal 2 | gpt2-medium, pythia-1.4b | 0.383 | 37 | 6 |

## 2. what tells active from passive

One direction parts the sender's sentences into two heaps, and they are active and passive. What was seen in all six older models is that an
active sentence carries its verb more strongly than a passive one, and the receiver leans on it. This is the same thing looked
at directly in the test models, by separate code that is told every label (1 would be a sentence that lies just as far along its verb's
mark as the average one):

| model | active | passive | t |
|---|---|---|---|
| gpt2-medium | 1.099 | 0.893 | 18.5 |
| pythia-1.4b | 1.122 | 0.858 | 25.4 |
| Qwen3-0.6B | 1.056 | 0.899 | 12.0 |
| bloom-560m | 1.101 | 0.884 | 18.8 |
| gemma-3-1b | 1.084 | 0.857 | 13.8 |
| mamba-1.4b | 1.034 | 0.916 | 9.5 |

It holds in all six, which no one had looked at before the seal. By itself, from the receiver's own uncertain labels, this sign pointed the
right way in every one of the 60 lists.

## 3. checks after the run (`checks_after_trust.py`, not gated)

- Asked of the sentences as text, no pair of lists has a sentence or an event in common, and no list tells an event twice
  (0, 0 and 0 over all 60).
- Every claim counted again from what the run stored: 17 lists, 0 wrong, 0 backwards; 2,116 sentences, 407 wrong; 102 messages, 27 wrong.
  How the odds are worked out has not been written a second time.
- **Where it was sure of a message and wrong**, all 27 times: one noun of the two is wrong and everything else is right. The noun it says is
  often close to the one that was sent, as journalist is to reporter. The first 14, none left out:

| receiver | sent | what it was sure it had heard |
|---|---|---|
| bloom-560m | the tunnel watched the clock | the interval watched the clock |
| bloom-560m | the newspaper crushed the widow | the woman crushed the widow |
| bloom-560m | the monkey followed the reporter | the monkey followed the journalist |
| bloom-560m | the clock matched the passenger (passive) | the clock matched the driver (passive) |
| bloom-560m | the bottle passed the guitarist (passive) | the drink passed the guitarist (passive) |
| gemma-3-1b | the frog crushed the book | the monkey crushed the book |
| gemma-3-1b | the wagon covered the surgeon | the coach covered the surgeon |
| gemma-3-1b | the tunnel watched the clock | the interval watched the clock |
| bloom-560m | the package faced the dancer | the product faced the dancer |
| bloom-560m | the assistant carried the owl | the mentor carried the owl |
| bloom-560m | the reporter dropped the bride | the actress dropped the bride |
| bloom-560m | the statue reached the student | the sculpture reached the student |
| bloom-560m | the tunnel watched the clock | the corridor watched the clock |
| bloom-560m | the coach followed the orchestra (passive) | the taxi followed the orchestra (passive) |

## 4. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_lists | 0.70 | yes | 0 to 0.1. A list just short of one half is the likeliest miss | 0.000 |
| G_backwards | 0.85 | yes | 0. It rests on the sign of the verb holding in models it was not seen in | 0 |
| G_claims | 0.80 | yes | 0.15 to 0.4 | 0.283 |
| G_sentences | 0.70 | yes | 0.12 to 0.25 | 0.192 |
| G_messages | 0.60 | **no** | 0.05 to 0.25, on few messages | 0.265 |
| the top row | 0.40 | **no** | | |

## 5. what this does and does not show

- It shows that a receiver can tell which strangers it has understood, with small models and simple sentences: 17 claims and none of them
  wrong. With none wrong in 17 the true rate could still be as high as about one in six (95%, if the lists were independent, which they are not quite).
- It shows that who and whom need not come out backwards: the way a sentence carries its verb settled it in all 60 lists.
- **It does not show a receiver whose word on a new message can be taken.** One in four it was sure of was wrong. In the rehearsal it was
  one in ten, with two senders for each receiver as here. Why it is worse here is not known.
- It does not understand more than the receiver before. It says less, and what it says can be relied on more.
- The sign for active and passive is something seen in a handful of small models. It is not known of language models at large.
- The two deals of one pair are not two independent tries: the models, and the messages, are the same.
- **They are strangers in their sentences, not in everything.** The 288 anchor words are the same words on both sides, though nobody
  says which is which. Both lists are about the same 192 nouns and 16 verbs, in one form of sentence that the receiver knows.
- These pairs and messages had been scored before, and the failure this study answers was seen on one of these pairs.
- The receiver names the event. It does not act on it.
- Small open models, common English nouns, one laptop's extraction, one lab.

## 6. deviations

- **The run was cut short once and made again from the beginning.** It was started at 03:37:39Z. At about 03:55Z the cloud machine it ran on
  restarted, after 9 of the 66 lists. Nothing had been saved; the log had printed one line for each of the 9, and they were seen.
  The plan says that a run that crashes is rerun whole. The locked files were checked against the plan and the run was started
  again at 04:36:23Z. It printed the same nine lines and went on to the end.
- Nothing else. The plan and its seal line were on the remote before the first start.
