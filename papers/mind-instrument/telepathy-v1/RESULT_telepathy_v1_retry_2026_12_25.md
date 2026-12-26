# RESULT: telepathy v1, a receiver that says whether it has understood. It is right about itself 118 times of 120 and never claims to have understood when it has not. **But it understands too few: 22 of 30 pairs that read the same scenes, 0.733 against a bar of 0.8.** Five result gates of six

Fathom Lab, 2026-12-26 (UTC). Scored against `PREREG_telepathy_v1_retry_2026_12_25.md`, committed at `9ced8683` (seal line 27)
and pushed at 00:04Z. The run was started right after. Receipt: `receipt_retry.json`. One run, 5,089 seconds, numpy
only. One lab, written by an AI agent working for the lab. Outside reruns: 0.

**What is new.** The study before this one read another model's sentences with nothing explained, and where it had
misunderstood it did not know. Here the receiver makes up to twelve attempts, keeps the one whose reading hangs together
best, and says whether it has understood. And the sentences are longer: "the painter pushed the bottle near the temple today".

## verdict: `RETRY__knows_when_it_has_understood__but_reads_little`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The row's name says "reads little" because one of the
four gates on what comes across failed. The gate that failed is the share of pairs understood. The three on the readings hold.
The controls held: with the anchors dealt at random, none of the six receivers says that it has understood.

| gate | reading | bar | |
|---|---|---|---|
| right about itself, cells of 120 | 0.983 | 0.9 | **true** |
| says it has understood and has not, cells | 0 | at most 2 | **true** |
| same list: says it has understood, of 30 pairs | 0.733 | 0.8 | **FALSE** |
| new scenes, same list: whole | 0.114 | 0.08 | **true** |
| half in common: scenes it never read, labelled right | 0.601 | 0.25 | **true** |
| same list: several senders, whole | 0.511 | 0.4 | **true** |

The gates are read on gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, 30 ordered pairs of two
families, on four lists, 192 messages each, every noun out of 5,175 words.

## 1. the miss

- **All eight pairs that were not understood on the same list are to or from Qwen3-0.6B.** None of their twelve attempts found
  more than 0.139 of the scenes, so more attempts of this kind would not have helped. The other two pairs with it, and all
  20 pairs without it, were understood. The plan had named Qwen3-0.6B as where it might go wrong, and the bar was set with it in the test.
- In every one of the eight the receiver said that it had not understood, and read nothing.
- Where it understood, whole scenes come through 0.155 of the time against 0.161 when told.
- Qwen3-0.6B and gemma-3-1b hardly hold a scene by themselves: told everything, 0.016 and 0.031 of their scenes are read whole.

## 2. the lists

| in common, of 1,536 | says it has understood | whole, silence counted as nothing | told, whole | common scenes found | by the first attempt alone | never read, labelled right (where understood) | several senders |
|---|---|---|---|---|---|---|---|
| all 1,536 | 0.733 | 0.114 | 0.145 | 0.729 | 0.669 |  | 0.511 |
| 768 | 0.600 | 0.086 | 0.143 | 0.611 | 0.571 | 0.601 | 0.442 |
| 384 | 0.433 | 0.031 | 0.135 | 0.492 | 0.440 | 0.319 | 0.206 |
| none | 0.000 | | | | | | |

- With nothing in common it never said that it had understood, in 30 pairs of 30.
- It was wrong about itself in 2 cells of 120, both times by staying silent though its match was right: gemma-3-1b to mamba-1.4b, a quarter in common, 0.536 found, two attempts alike on 0.482; mamba-1.4b to gemma-3-1b, a quarter in common, 0.810 found, two attempts alike on 0.429.
- The two best attempts agreed on 0.626 or more where it said yes. The most they agreed on where the match was wrong is 0.359.
- What the further attempts bought is small: 0.669 to 0.729 of the common scenes found on the same list, 0.571 to 0.611 at half,
  0.440 to 0.492 at a quarter. The gain is in knowing, more than in finding.

## 3. checks after the run (`checks_after_retry.py`, not gated)

- **Every twelfth message read again by separate code**, starting from the labels the run stored: same list 0.179 against the
  run's 0.165, half 0.111 against 0.101, quarter 0.062 against 0.062, over the pairs that were understood. It agrees with the run on
  which messages are right in 0.986, 0.990 and 0.990 of cases. **The matching itself has not been written a second time.**
- Judged by the labels in place of the match, the receiver is right about itself in 0.983 of cells.
- The pair in the middle on the same list, bloom-560m to gpt2-medium (0.109 whole): the first ten of 24 messages at even steps, none
  left out.

| sent | said, with nothing explained |
|---|---|
| the guitarist pushed the hotel near the forest | the musician pushed the hotel near the forest |
| the author replaced the office near the reporter | the politician replaced the office near the reporter |
| the host moved the bee near the customer | the control moved the deer near the customer |
| the station faced the dancer near the sailor | the station faced the earring near the sailor |
| the temple replaced the assistant near the farm | the temple replaced the spokesman near the farm |
| the painter covered the pig near the frog | the painter covered the pig near the frog |
| the rocket moved the market near the owl | the machine moved the market near the hedgehog |
| the agent moved the governor near the priest | the defendant moved the ministers near the priest |
| the fence replaced the bride near the sheep | the auction replaced the bride near the sheep |
| the curtain replaced the coach near the actor | the atop replaced the broadcaster near the actor |

## 4. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_self | 0.80 | yes | 0.92 to 1.0 | 0.983 |
| G_claims | 0.85 | yes | 0 or 1 | 0 |
| G_same | 0.85 | **no** | 0.85 to 1.0 | 0.733, below what was expected |
| G_scene | 0.75 | yes | 0.08 to 0.2 | 0.114 |
| G_unread | 0.75 | yes | 0.25 to 0.55 | 0.601, above it |
| G_chorus | 0.80 | yes | 0.45 to 0.7 | 0.511 |
| the top row | 0.50 | **no** | | |

## 5. what this does and does not show

- It shows that a receiver can tell, from distances alone and with nobody to ask, whether it has understood a list.
  On these 120 cells its yes was always right.
- It speaks of the whole list, not of a message. Where it has understood, most single scenes are still read with a noun wrong.
- "Understood" means that two attempts agree. In another setting two attempts could agree on the same mistake.
- It does not show two models with nothing in common: there it stays silent, as it should.
- The 192 messages and these pairs had been scored before with the key. The lists of scenes had not been matched before.
- The receiver names the scene. It does not act on it.
- Small open models, one form of sentence, one laptop's extraction, one lab.

## 6. deviations

None. The rehearsal on the older six is in `practice_retry.json`: there 28 pairs of 28 were understood on the same list.
