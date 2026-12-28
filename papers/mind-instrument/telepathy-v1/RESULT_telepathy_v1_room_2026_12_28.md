# RESULT: telepathy v1, room. Six models say back to each other what they heard, and each finds out what it had misunderstood. Verbs heard right go from 0.900 to 0.992, and whole events in the talks of `what` from 0.822 to 0.905. Four result gates of four

Fathom Lab, 2026-12-28 (UTC). Scored against `PREREG_telepathy_v1_room_2026_12_28.md`, committed at `d26b8b3b` (seal line `telepathy-room`)
and pushed, with its seal line, before the run, which was started at 03:44:00Z. Receipt: `receipt_room.json`. 3 seconds, numpy only.
One lab, written by an AI agent working for the lab. Outside reruns: 0.

**What was left wrong in `what` was not misheard, it was misunderstood.** A receiver that has a stranger's verb wrong has it wrong every time: whenever
that one says "passed" it hears "reached". It has no doubt about it, so it does not ask. Here every model says each of its verbs, all the others
say back what they took it for, and everybody listens. **Nobody is told a verb, and nobody is told that it was wrong.** Each listener puts
its own understanding right from what it hears.

## verdict: `ROOM__they_say_it_back__and_what_was_misunderstood_is_mended`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen.

| gate | reading | bar | |
|---|---|---|---|
| verbs right after rounds whose answers belong to other sentences (the control) | 0.062 | at most 0.15 | **true** |
| misunderstood verbs that are mended | 0.938 | 0.6 | **true** |
| verbs heard right after a round | 0.992 | 0.95 | **true** |
| lists in which verbs are heard right less often than before | 0.000 | at most 0.1 | **true** |
| how many more events come out whole in the talks of `what` | 0.083 | 0.04 | **true** |

Read on the 18 lists of 60 that `run_sure.py` claimed. All six test models are in the room. The figures are means over 20 rounds, each
held anew with other sentences.

## 1. before a round of talk and after

| | before | after a round | after answers dealt at random |
|---|---|---|---|
| verbs heard right, the 18 claimed lists | 0.900 | **0.992** | 0.062 |
| verbs heard right, all 60 lists | 0.806 | **0.985** | 0.061 |
| events whole in the talks of `what` | 0.822 | **0.905** | 0.056 |

On the claimed lists 28 verbs were misunderstood. 10 of the 18 lists had none, and they stay as they were.

| sender | receiver | verbs misunderstood | verbs right before | after | whole before | whole after |
|---|---|---|---|---|---|---|
| gpt2-medium | bloom-560m, deal 1 | 0 | 1.000 | 1.000 | 0.880 | **0.880** |
| gpt2-medium | gemma-3-1b, deal 1 | 3 | 0.812 | 1.000 | 0.734 | **0.906** |
| gpt2-medium | mamba-1.4b, deal 1 | 0 | 1.000 | 1.000 | 0.922 | **0.922** |
| pythia-1.4b | gpt2-medium, deal 1 | 1 | 0.938 | 0.938 | 0.880 | **0.879** |
| pythia-1.4b | Qwen3-0.6B, deal 1 | 0 | 1.000 | 1.000 | 0.885 | **0.885** |
| pythia-1.4b | bloom-560m, deal 1 | 0 | 1.000 | 1.000 | 0.906 | **0.906** |
| pythia-1.4b | gemma-3-1b, deal 1 | 5 | 0.688 | 1.000 | 0.635 | **0.927** |
| pythia-1.4b | mamba-1.4b, deal 1 | 0 | 1.000 | 1.000 | 0.901 | **0.901** |
| mamba-1.4b | gemma-3-1b, deal 1 | 6 | 0.625 | 1.000 | 0.557 | **0.917** |
| gpt2-medium | bloom-560m, deal 2 | 0 | 1.000 | 1.000 | 0.865 | **0.865** |
| gpt2-medium | gemma-3-1b, deal 2 | 3 | 0.812 | 1.000 | 0.740 | **0.911** |
| gpt2-medium | mamba-1.4b, deal 2 | 2 | 0.875 | 1.000 | 0.807 | **0.911** |
| pythia-1.4b | gpt2-medium, deal 2 | 0 | 0.987 | 0.987 | 0.938 | **0.938** |
| pythia-1.4b | Qwen3-0.6B, deal 2 | 4 | 0.750 | 0.994 | 0.719 | **0.942** |
| pythia-1.4b | bloom-560m, deal 2 | 0 | 1.000 | 1.000 | 0.911 | **0.911** |
| pythia-1.4b | gemma-3-1b, deal 2 | 0 | 1.000 | 1.000 | 0.948 | **0.948** |
| pythia-1.4b | mamba-1.4b, deal 2 | 0 | 1.000 | 1.000 | 0.927 | **0.927** |
| bloom-560m | gpt2-medium, deal 2 | 4 | 0.719 | 0.938 | 0.646 | **0.811** |

**It reaches the strangers that nobody claims to understand too.** On the ten lists of Qwen3-0.6B, none of them claimed, verbs heard right go from 0.543 to 0.968.
gemma-3-1b had 15 of the 16 verbs of Qwen3-0.6B wrong in deal 1, and heard 0.062 right, which is what chance gives. After a round it hears 0.893.

## 2. how many it takes

Verbs heard right on all lists, after a round among some of the six, every choice of them (before: 0.806):

| two | three | four | five | six |
|---|---|---|---|---|
| 0.791 | 0.903 | 0.957 | 0.971 | 0.984 |

**Two are not enough.** Between two there is no telling who has misunderstood, and a round does not help. It takes a third. The first two of these
figures hang on rounding (see section 3): for two they lie between 0.791 and 0.805 on six kinds of processor arithmetic, and for three between 0.902 and 0.905.

## 3. checks after the run (`checks_after_room.py`, not gated)

- Counted again from what was stored, message by message: 6,223 of 6,912 verbs right before (0.900), 0.992 after, 28 misunderstood
  and 0.938 of them mended, whole 0.822 and 0.905.
- The rounds worked out another way, by moving each verb to where most of the answers put it, with no eigenvectors: 0.986 right on the claimed
  lists and 0.978 on all. The result does not hang on the method.
- **26 of the 28 misunderstood verbs were taken for the same wrong one every time.** The other two were taken for it half of the time, and those are the
  ones that a round seldom mends:

| from, to | said | taken for | how often | mended in |
|---|---|---|---|---|
| gpt2-medium, gemma-3-1b, deal 1 | reached | carried | 24 of 24 | 20 of 20 |
| gpt2-medium, gemma-3-1b, deal 1 | passed | reached | 24 of 24 | 20 of 20 |
| gpt2-medium, gemma-3-1b, deal 1 | carried | passed | 24 of 24 | 20 of 20 |
| pythia-1.4b, gpt2-medium, deal 1 | moved | pushed | 12 of 24 | 2 of 20 |
| pythia-1.4b, gemma-3-1b, deal 1 | reached | passed | 24 of 24 | 20 of 20 |
| pythia-1.4b, gemma-3-1b, deal 1 | passed | carried | 24 of 24 | 20 of 20 |
| pythia-1.4b, gemma-3-1b, deal 1 | carried | matched | 24 of 24 | 20 of 20 |
| pythia-1.4b, gemma-3-1b, deal 1 | matched | dropped | 24 of 24 | 20 of 20 |
| pythia-1.4b, gemma-3-1b, deal 1 | dropped | reached | 24 of 24 | 20 of 20 |
| mamba-1.4b, gemma-3-1b, deal 1 | followed | moved | 24 of 24 | 20 of 20 |
| mamba-1.4b, gemma-3-1b, deal 1 | pushed | replaced | 24 of 24 | 20 of 20 |
| mamba-1.4b, gemma-3-1b, deal 1 | touched | covered | 24 of 24 | 20 of 20 |
| mamba-1.4b, gemma-3-1b, deal 1 | covered | pushed | 24 of 24 | 20 of 20 |
| mamba-1.4b, gemma-3-1b, deal 1 | replaced | followed | 24 of 24 | 20 of 20 |
| mamba-1.4b, gemma-3-1b, deal 1 | moved | touched | 24 of 24 | 20 of 20 |
| gpt2-medium, gemma-3-1b, deal 2 | pushed | matched | 24 of 24 | 20 of 20 |
| gpt2-medium, gemma-3-1b, deal 2 | matched | dropped | 24 of 24 | 20 of 20 |
| gpt2-medium, gemma-3-1b, deal 2 | dropped | pushed | 24 of 24 | 20 of 20 |
| gpt2-medium, mamba-1.4b, deal 2 | passed | dropped | 24 of 24 | 20 of 20 |
| gpt2-medium, mamba-1.4b, deal 2 | dropped | passed | 24 of 24 | 20 of 20 |
| pythia-1.4b, Qwen3-0.6B, deal 2 | pushed | faced | 24 of 24 | 19 of 20 |
| pythia-1.4b, Qwen3-0.6B, deal 2 | touched | moved | 24 of 24 | 20 of 20 |
| pythia-1.4b, Qwen3-0.6B, deal 2 | faced | pushed | 24 of 24 | 20 of 20 |
| pythia-1.4b, Qwen3-0.6B, deal 2 | moved | touched | 24 of 24 | 19 of 20 |
| bloom-560m, gpt2-medium, deal 2 | pushed | moved | 12 of 24 | 5 of 20 |
| bloom-560m, gpt2-medium, deal 2 | joined | matched | 24 of 24 | 20 of 20 |
| bloom-560m, gpt2-medium, deal 2 | carried | joined | 24 of 24 | 20 of 20 |
| bloom-560m, gpt2-medium, deal 2 | matched | pushed | 24 of 24 | 20 of 20 |
- **Does it hang on the machine?** Where the ties speak for two readings as often, rounding decides. The run was made again with six kinds of processor
  arithmetic (`OPENBLAS_CORETYPE`: Prescott, Nehalem, Sandybridge, Haswell, Zen, SkylakeX). All 1,200 tables of the room of six come out the same
  each time, and so does every gated figure. Only the small rooms of section 2 move.

## 4. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_ctrl | 0.97 | yes | 0.04 to 0.1 | 0.062 |
| G_mended | 0.75 | yes | 0.6 to 0.95 | 0.938 |
| G_right | 0.70 | yes | 0.93 to 0.99 | 0.992 |
| G_no_harm | 0.75 | yes | 0 to 0.15 | 0.000 |
| G_whole | 0.75 | yes | 0.03 to 0.08 | 0.083 |
| the top row | 0.50 | yes | | |

## 5. what this does and does not show

- It shows that models which say back to each other what they heard can find out, with no label and by listening alone, which verbs of the
  others they had misunderstood, and take them right from then on: with small models and simple sentences.
- **What is misunderstood the same way on both sides is not found**: if everybody takes one member's "passed" for "reached", and that one takes
  theirs so too, every answer fits. If everybody has it wrong and that one has them right, the answers speak for both as often, and chance
  decides. Tests on made-up models show both.
- The listener knows which sentence an answer belongs to, and that an answer is meant to have the same verb. That is agreed beforehand. So is
  that everybody has the same 16 verbs, and each model knows its own apart.
- The answers are picked by the program from sentences that each model has read. No model makes up what to say, and the hearings come from
  stored readings, each made as a message from one stranger.
- Only verbs are mended, and there are 16. For the thousands of nouns it has not been tried.
- The errors of the test models had been counted before the plan, though not which verb was taken for which. No more than 0.099 was to be had on whole events.
- The sentences of a round are among the 384 on which the verbs are then counted.
- The models, the messages and the shared sentences have been used before. The two deals of one pair are not two independent tries.
- "Strangers" is about sentences: the 288 anchor words, the 192 nouns, the 16 verbs and the form of the sentence are the same on both sides,
  and nobody says which is which.
- Small open models, common English nouns, one laptop's extraction, one lab. What crosses is a table of distances.

## 6. deviations

- None from the plan. The run went from beginning to end once.
- **One known limit in the sealed plan was too simple.** It says that what everybody has wrong in the same way is not found. That holds if it is so on
  both sides; otherwise it is left to chance, as section 5 says. A test that took the plan at its word passed on the machine the study
  was written on and failed on another. The test and this write-up were put right after the run. The plan, the method, the
  receipt and the bars are as they were.
