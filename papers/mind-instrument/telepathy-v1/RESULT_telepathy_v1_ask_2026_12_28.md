# RESULT: telepathy v1, ask. "Say that again?" When it may ask for the other telling, the events it has whole go from 0.365 to 0.705, and those it is sure of from 0.049 to 0.350, with 0.028 of them wrong. Four result gates of four

Fathom Lab, 2026-12-28 (UTC). Scored against `PREREG_telepathy_v1_ask_2026_12_28.md`, committed at `f6637d90` (seal line `telepathy-ask`)
and pushed, with its seal line, before the run. It went straight on from `run_sure.py`. Receipt: `receipt_ask.json`. 153 seconds, numpy only.
One lab, written by an AI agent working for the lab. Outside reruns: 0.

**This is the first study here in which something goes back the other way.** When the receiver is not sure of a message it asks the strangers to
say it the other way round, active for passive, and reads the two as one.

## verdict: `ASK__it_asks_and_then_it_understands__and_can_be_believed`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen.

| gate | reading | bar | |
|---|---|---|---|
| talks, of 12 receivers | 7 | 3 | **true** |
| how many more events come out whole after asking | 0.339 | 0.12 | **true** |
| share of the events it is sure of in the end | 0.350 | 0.1 | **true** |
| of those, share wrong | 0.028 | at most 0.15 | **true** |
| sure after an answer to another question | 0.018 | at most 0.04 | **true** |

7 talks of 192 events each, with the test models' strangers and claims of `receipt_sure.json`. Every event is said once, in a voice drawn at random.
Each noun is one of 5,175 words. An event is wrong if who, whom, the verb or the voice it was first said in is.

## 1. before asking and after

| | from the first telling | in the end |
|---|---|---|
| events whole, sure or not | 0.365 | **0.705** |
| events it is sure of | 66 of 1,344 (0.049) | **470 of 1,344 (0.350)** |
| of those wrong | 0.061 | **0.028** |

It asked 1,278 times. It was sure of seven times as many events as before asking, and it was wrong less often.

| receiver | strangers it claims | whole, first telling | whole in the end | sure at once | sure in the end | of those wrong | sure after a wrong answer |
|---|---|---|---|---|---|---|---|
| bloom-560m, deal 1 | gpt2-medium, pythia-1.4b | 0.427 | 0.745 | 22 | 90 | 1 | 5 |
| gemma-3-1b, deal 1 | gpt2-medium, pythia-1.4b, mamba-1.4b | 0.333 | 0.630 | 7 | 57 | 5 | 0 |
| mamba-1.4b, deal 1 | gpt2-medium, pythia-1.4b | 0.385 | 0.771 | 7 | 76 | 1 | 4 |
| gpt2-medium, deal 2 | pythia-1.4b, bloom-560m | 0.286 | 0.708 | 9 | 76 | 3 | 5 |
| bloom-560m, deal 2 | gpt2-medium, pythia-1.4b | 0.432 | 0.698 | 8 | 65 | 2 | 2 |
| gemma-3-1b, deal 2 | gpt2-medium, pythia-1.4b | 0.333 | 0.661 | 3 | 48 | 0 | 5 |
| mamba-1.4b, deal 2 | gpt2-medium, pythia-1.4b | 0.359 | 0.719 | 10 | 58 | 1 | 3 |

## 2. does it listen

With the answers dealt at random, so that each belongs to another event, it was sure of 24 of 1,344 (0.018) after asking.

That is few, and all of them were wrong. The receiver is told that the answer belongs to its question, and it does not find out by itself when that is
not so; it mostly stays unsure, because the two do not fit together.

## 3. checks after the run (`checks_after_ask.py`, not gated)

- 1,344 events in 7 talks, each once in a talk; 0 answers belong to another event, and 0 of the dealt ones to their own.
- Everything it was sure of settled again by separate code from what each reading was taken to say: 66 at once, 470 in the end, 13 wrong;
  0 settled otherwise than by the runner. How two tellings are read as one has not been written a second time.
- What asking did, event by event: 491 went from wrong to whole and 35 from whole to wrong. 456 were whole both times, 362 never.
- **Where it was sure and wrong**, all 13 times: one word is off, by a word near it. In three of them it is the verb, passed and reached:

| receiver | sent | what it was sure it had heard |
|---|---|---|
| bloom-560m | the market dropped the whale (passive) | the market dropped the sheep (passive) |
| gemma-3-1b | the author moved the mayor (passive) | the writer moved the mayor (passive) |
| gemma-3-1b | the editor passed the monkey (passive) | the editor reached the monkey (passive) |
| gemma-3-1b | the mayor passed the driver | the mayor reached the driver |
| gemma-3-1b | the newspaper crushed the widow | the newspaper crushed the wife |
| gemma-3-1b | the statue reached the student (passive) | the statue passed the student (passive) |
| mamba-1.4b | the duck joined the widow (passive) | the duck joined the wife (passive) |
| gpt2-medium | the girl replaced the tourist | the girlfriend replaced the tourist |
| gpt2-medium | the reporter dropped the bride (passive) | the reporter dropped the actress (passive) |
| gpt2-medium | the tourist watched the girl (passive) | the tourist watched the girlfriend (passive) |
| bloom-560m | the frog covered the pig | the monkey covered the pig |
| bloom-560m | the patient crushed the editor (passive) | the patient crushed the professor (passive) |
| mamba-1.4b | the son touched the theater (passive) | the grandson touched the theater (passive) |

## 4. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_talks | 0.95 | yes | 5 to 9 talks | 7 |
| G_understands | 0.85 | yes | 0.15 to 0.3 | 0.339 |
| G_speaks | 0.70 | yes | 0.07 to 0.22 | 0.350 |
| G_believed | 0.80 | yes | 0.04 to 0.15 | 0.028 |
| G_listens | 0.93 | yes | 0.005 to 0.03 | 0.018 |
| the top row | 0.50 | yes | | |

## 5. what this does and does not show

- It shows that a receiver that may ask for the other telling understands about twice as many of the strangers' new sentences, says so for seven times
  as many, and is seldom wrong when it does: with small models and simple sentences.
- **The answer is a new sentence, not the same one again.** What is gained is what a second telling holds, and somebody has to have one.
- It always asks the same thing, and about everything it is not sure of. It does not say what it missed. (That is the next study, `what`.)
- It does not show that asking beats two more strangers, which was not tried.
- Only receivers that had claimed two strangers or more are in this: 7 of 12.
- 35 events of 1,344 were whole before it asked and were not after.
- The models, the messages and the shared sentences have been used before. The lists are dealt anew. The two deals of one pair are not two
  independent tries.
- "Strangers" is about sentences: the 288 anchor words, the 192 nouns, the 16 verbs and the form of the sentence are the same on both sides,
  and nobody says which is which.
- Small open models, common English nouns, one laptop's extraction, one lab. What crosses is a table of distances.

## 6. deviations

- None. This plan was sealed with that of `sure`, before either was run.
- To run it again, `run_sure.py` has to be run first: the readings of the lists that it goes on from are named by hash in the receipt and are too large
  to be kept in the repository.
