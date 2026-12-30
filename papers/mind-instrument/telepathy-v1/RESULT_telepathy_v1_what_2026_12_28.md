# RESULT: telepathy v1, what. "The what?" One stranger says a new sentence once. The receiver asks for the one word it did not get, and the events it has whole go from 0.173 to 0.822, for 1.33 words an event. Four result gates of four

Fathom Lab, 2026-12-28 (UTC). Scored against `PREREG_telepathy_v1_what_2026_12_28.md`, committed at `48daea30` (seal line `telepathy-what`)
and pushed, with its seal line, before the run. It went on from the lists of `run_sure.py` after that had ended. Receipt: `receipt_what.json`. 101 seconds, numpy only.
One lab, written by an AI agent working for the lab. Outside reruns: 0.

**Two models that share no sentence, and to whom nothing was explained, talk by themselves.** One says a new sentence. The other knows which word it
missed, asks for that word, and has the sentence.

## verdict: `WHAT__it_knows_what_it_missed__and_has_it_when_told`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen.

| gate | reading | bar | |
|---|---|---|---|
| talks, one for each list claimed | 18 | 5 | **true** |
| events whole in the end | 0.822 | 0.6 | **true** |
| words asked for, an event | 1.33 | at most 1.6 | **true** |
| more whole than with as many words said at random | 0.204 | 0.08 | **true** |
| whole with the right words and another sentence | 0.017 | at most 0.1 | **true** |

18 talks of 192 events each, one for every list that `receipt_sure.json` claims. Two models talk by themselves. Every event is said once, in a voice
drawn at random, and is whole if who, whom, the verb and the voice are right, each noun out of 5,175 words.

## 1. before asking and after

| | events whole |
|---|---|
| from the sentence alone | 0.173 |
| **in the end, with 1.33 words asked for an event** | **0.822** |
| with as many words said at random, unasked | 0.618 |
| with the right words and the sentence of another event | 0.017 |

It asked for nothing in 227 events and had 90 of them whole, for one word in 1,858 and had 1,570 whole, and for both in 1,371 and had 1,182 whole.

**What it asked for matters.** The same number of words, said at random, gives 0.618. What is above that comes from knowing what it did not know. And the words
by themselves are not the sentence: with the right words and the sentence of another event 0.017 come out whole.

It is not a good judge of when to ask for nothing. Of the 227 events it asked nothing about it had 90 whole.

| sender | receiver | whole at first | whole in the end | words an event | as many at random | words understood |
|---|---|---|---|---|---|---|
| gpt2-medium | bloom-560m, deal 1 | 0.151 | **0.880** | 1.33 | 0.625 | 0.969 |
| gpt2-medium | gemma-3-1b, deal 1 | 0.094 | **0.734** | 1.31 | 0.500 | 0.990 |
| gpt2-medium | mamba-1.4b, deal 1 | 0.068 | **0.922** | 1.35 | 0.672 | 1.000 |
| pythia-1.4b | gpt2-medium, deal 1 | 0.193 | **0.880** | 1.29 | 0.688 | 1.000 |
| pythia-1.4b | Qwen3-0.6B, deal 1 | 0.208 | **0.885** | 1.41 | 0.734 | 1.000 |
| pythia-1.4b | bloom-560m, deal 1 | 0.229 | **0.906** | 1.32 | 0.672 | 0.979 |
| pythia-1.4b | gemma-3-1b, deal 1 | 0.162 | **0.635** | 1.23 | 0.479 | 1.000 |
| pythia-1.4b | mamba-1.4b, deal 1 | 0.224 | **0.901** | 1.24 | 0.688 | 1.000 |
| mamba-1.4b | gemma-3-1b, deal 1 | 0.031 | **0.557** | 1.77 | 0.536 | 1.000 |
| gpt2-medium | bloom-560m, deal 2 | 0.172 | **0.865** | 1.30 | 0.635 | 0.969 |
| gpt2-medium | gemma-3-1b, deal 2 | 0.099 | **0.740** | 1.34 | 0.500 | 0.990 |
| gpt2-medium | mamba-1.4b, deal 2 | 0.141 | **0.807** | 1.33 | 0.615 | 1.000 |
| pythia-1.4b | gpt2-medium, deal 2 | 0.281 | **0.938** | 1.26 | 0.693 | 1.000 |
| pythia-1.4b | Qwen3-0.6B, deal 2 | 0.177 | **0.719** | 1.38 | 0.536 | 1.000 |
| pythia-1.4b | bloom-560m, deal 2 | 0.260 | **0.911** | 1.27 | 0.698 | 0.979 |
| pythia-1.4b | gemma-3-1b, deal 2 | 0.312 | **0.948** | 1.23 | 0.703 | 1.000 |
| pythia-1.4b | mamba-1.4b, deal 2 | 0.266 | **0.927** | 1.26 | 0.703 | 1.000 |
| bloom-560m | gpt2-medium, deal 2 | 0.042 | **0.646** | 1.34 | 0.448 | 0.979 |

Two events of every talk, the same two each time and chosen before the run (the sixth and the seventy-eighth):

| from, to | said | heard at first | asked for | in the end |
|---|---|---|---|---|
| gpt2-medium, bloom-560m | the assistant dropped the singer | the competitor dropped the singer | assistant and singer | the assistant dropped the singer |
| gpt2-medium, bloom-560m | the host guarded the tunnel | the operator guarded the tunnel | host | the host guarded the tunnel |
| gpt2-medium, gemma-3-1b | the assistant dropped the singer | the fellow dropped the singer | assistant | the assistant dropped the singer |
| gpt2-medium, gemma-3-1b | the host guarded the tunnel | the operator guarded the tunnel | host | the host guarded the tunnel |
| gpt2-medium, mamba-1.4b | the assistant dropped the singer | the fellow dropped the singer | assistant and singer | the assistant dropped the singer |
| gpt2-medium, mamba-1.4b | the host guarded the tunnel | the monitor guarded the tunnel | host | the host guarded the tunnel |
| pythia-1.4b, gpt2-medium | the assistant dropped the singer | the actress dropped the singer | assistant | the assistant dropped the singer |
| pythia-1.4b, gpt2-medium | the host guarded the tunnel | the keeper guarded the tunnel | host | the host guarded the tunnel |
| pythia-1.4b, Qwen3-0.6B | the assistant dropped the singer | the producer dropped the singer | assistant and singer | the assistant dropped the singer |
| pythia-1.4b, Qwen3-0.6B | the host guarded the tunnel | the keeper guarded the tunnel | host and tunnel | the host guarded the tunnel |
| pythia-1.4b, bloom-560m | the assistant dropped the singer | the actress dropped the singer | assistant | the assistant dropped the singer |
| pythia-1.4b, bloom-560m | the host guarded the tunnel | the keeper guarded the tunnel | host and tunnel | the host guarded the tunnel |
| pythia-1.4b, gemma-3-1b | the assistant dropped the singer | the apprentice reached the singer | assistant | the assistant reached the singer |
| pythia-1.4b, gemma-3-1b | the host guarded the tunnel | the boss guarded the tunnel | host and tunnel | the host guarded the tunnel |
| pythia-1.4b, mamba-1.4b | the assistant dropped the singer | the actress dropped the singer | assistant | the assistant dropped the singer |
| pythia-1.4b, mamba-1.4b | the host guarded the tunnel | the boss guarded the tunnel | host and tunnel | the host guarded the tunnel |
| mamba-1.4b, gemma-3-1b | the assistant dropped the singer | the commander dropped the actress | assistant and singer | the assistant dropped the singer |
| mamba-1.4b, gemma-3-1b | the host guarded the tunnel | the monk guarded the corridor | host and tunnel | the host guarded the tunnel |
| gpt2-medium, bloom-560m | the singer was dropped by the assistant | the girlfriend was dropped by the consultant | assistant and singer | the singer was dropped by the assistant |
| gpt2-medium, bloom-560m | the host guarded the tunnel | the liaison guarded the tunnel | host | the host guarded the tunnel |
| gpt2-medium, gemma-3-1b | the singer was dropped by the assistant | the girlfriend was pushed by the consultant | assistant and singer | the singer was pushed by the assistant |
| gpt2-medium, gemma-3-1b | the host guarded the tunnel | the agent guarded the tunnel | host | the host guarded the tunnel |
| gpt2-medium, mamba-1.4b | the singer was dropped by the assistant | the novelist was passed by the assistant | assistant and singer | the singer was passed by the assistant |
| gpt2-medium, mamba-1.4b | the host guarded the tunnel | the partnership guarded the tunnel | host | the host guarded the tunnel |
| pythia-1.4b, gpt2-medium | the singer was dropped by the assistant | the correspondent was dropped by the assistant | assistant and singer | the singer was dropped by the assistant |
| pythia-1.4b, gpt2-medium | the host guarded the tunnel | the boss guarded the tunnel | host and tunnel | the host guarded the tunnel |
| pythia-1.4b, Qwen3-0.6B | the singer was dropped by the assistant | the reporter was dropped by the assistant | assistant and singer | the singer was dropped by the assistant |
| pythia-1.4b, Qwen3-0.6B | the host guarded the tunnel | the boss guarded the tunnel | host and tunnel | the host guarded the tunnel |
| pythia-1.4b, bloom-560m | the singer was dropped by the assistant | the correspondent was dropped by the assistant | assistant and singer | the singer was dropped by the assistant |
| pythia-1.4b, bloom-560m | the host guarded the tunnel | the boss guarded the tunnel | host and tunnel | the host guarded the tunnel |
| pythia-1.4b, gemma-3-1b | the singer was dropped by the assistant | the correspondent was dropped by the assistant | assistant and singer | the singer was dropped by the assistant |
| pythia-1.4b, gemma-3-1b | the host guarded the tunnel | the boss guarded the tunnel | host and tunnel | the host guarded the tunnel |
| pythia-1.4b, mamba-1.4b | the singer was dropped by the assistant | the reporter was dropped by the assistant | assistant and singer | the singer was dropped by the assistant |
| pythia-1.4b, mamba-1.4b | the host guarded the tunnel | the boss guarded the tunnel | host and tunnel | the host guarded the tunnel |
| bloom-560m, gpt2-medium | the singer was dropped by the assistant | the filmmaker was dropped by the assistant | singer | the singer was dropped by the assistant |
| bloom-560m, gpt2-medium | the host guarded the tunnel | the construct guarded the tunnel | host | the host guarded the tunnel |

## 2. checks after the run (`checks_after_what.py`, not gated)

- Counted again as text: 0.173 at first, 0.822 in the end, 0.618 with words at random, 0.017 with another sentence.
  4,600 words were asked for and 4,600 said at random; the other sentence was its own 0 times.
- Where it asked for one word, it had that noun wrong in 1,399 of 1,858 events. In 419 it had both right already and asked for nothing it needed, and in 40 it asked for the wrong one.
- What is still wrong in the end, of 3,456 events: the verb in 341, who in 169, whom in 153, the voice in 0. The verb is what is left most often, and it cannot ask for it.

## 3. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_talks | 0.97 | yes | 15 to 28 | 18 |
| G_whole | 0.85 | yes | 0.6 to 0.85 | 0.822 |
| G_words | 0.85 | yes | 1.3 to 1.6 | 1.33 |
| G_knows_what | 0.85 | yes | 0.08 to 0.2 | 0.204 |
| G_the_sentence | 0.97 | yes | 0.01 to 0.05 | 0.017 |
| the top row | 0.65 | yes | | |

## 4. what this does and does not show

- It shows that a receiver can tell which word of a stranger's new sentence it did not get, and with that word has the sentence: with small models and simple
  sentences.
- **Two words said by themselves would give both nouns.** The sentence adds who did it to whom and by what verb, and saves two words in three
  events. That is the size of the gain in words.
- **A single word crosses almost without loss** (0.953 in the vocabulary study, 0.99 here), and that is known from before. The word it gets is a word as
  the stranger's model has it, read for that study, and not something made here.
- The question does not cross as a thought. The receiver points at who or at whom, and the stranger is taken to know what that means.
- Only lists it had claimed are in this: 18 of 60, from four of the six senders. None from Qwen3-0.6B or gemma-3-1b, and one each from bloom-560m and mamba-1.4b.
- The models, the messages and the shared sentences have been used before. The lists are dealt anew. The two deals of one pair are not two
  independent tries.
- "Strangers" is about sentences: the 288 anchor words, the 192 nouns, the 16 verbs and the form of the sentence are the same on both sides,
  and nobody says which is which.
- Small open models, common English nouns, one laptop's extraction, one lab. What crosses is a table of distances.

## 5. deviations

- None. The plan was sealed at 00:48Z, while `run_sure.py`, on whose lists this goes on, was at its 14th list of 66. That run prints the names of the lists and
  nothing else until it ends, and no result of it had been seen.
- To run it again, `run_sure.py` has to be run first: the readings of the lists that it goes on from are named by hash in the receipt and are too large
  to be kept in the repository.
