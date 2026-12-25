# RESULT: telepathy v1, sentences. From the one state a model forms on reading "the barrel was pushed by the fox today", another model names the verb every time and both nouns in their right roles 0.237 of the time. The bar was 0.25. Four result gates of six; from five senders, 0.599

Fathom Lab, 2026-12-25 (UTC). Scored against `PREREG_telepathy_v1_sentence_2026_12_25.md`, sealed at commit `7e9d8c00`
(seal line 21) and pushed at 2026-12-25T05:12:13Z by GitHub's activity log. The states were read on the lab's laptop from
05:19Z to 08:16Z; the run was started here at 09:04Z. Receipt: `receipt_sentence.json`. One run, 1,595 seconds on 4 CPU
cores, numpy only. One lab, one extraction, written by an AI agent working for the lab. Outside reruns: 0.

**How fresh the test is.** The 96 nouns, the sentences and the six test models were all new to this work. No study in this
folder had read any of gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b or mamba-1.4b. Five of the six have a
relative among the models read before.

## verdict: `SENTENCE__held_at_home__one_sender_is_not_enough__a_chorus_is`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: all 21 models present, stored
words read again at a cosine of 1.0, and a receiver with a wrong dictionary or wrong tellings named no event.

| gate | reading | bar | |
|---|---|---|---|
| one model on both sides, both nouns in their roles | 0.681 | 0.5 | **true** |
| two families, both nouns in their roles | 0.237 | 0.25 | **false** |
| passive tellings: roles right, once both nouns are found | 0.996 | 0.9 | **true** |
| the verb | 1.000 | 0.5 | **true** |
| the lowest of the 30 ordered pairs | 0.055 | 0.1 | **false** |
| five senders of other families | 0.599 | 0.5 | **true** |

**This is a miss on the question the plan put first**, by 0.013, and the lowest pair misses by more. A near miss is a
miss: one small model's state for a sentence does not, a quarter of the time, tell another small model who did what to
whom. Chance is 1 in 82,656.

## 1. what crossed

- **The verb and the voice, always**: 1.000 each, over 30 pairs of 384 messages. That is weaker than it sounds. The
  shared tellings teach the 16 verbs and the two voices directly; even a receiver with a shuffled noun dictionary read
  them. It says those parts of the state are plain. It says nothing about nouns.
- **Each noun about half the time**: who acted 0.487, who was acted on 0.482, out of 288.
- **Once both nouns are found, the roles are nearly always right**: 0.996 in the passive, 0.992 in the active. Both nouns
  the wrong way round: 0.001 of messages.
- **Five senders that read the same telling: 0.599**, lowest receiver 0.362.
- The older six set-aside models, on the same new sentences: 0.313 from one sender, 0.636 from a chorus. They would have
  passed both missed bars (lowest pair 0.102). Those gates were on the fresh six, and the fresh six missed them.

## 2. the state holds places, not roles

The plan said in advance how this would be read. A receiver taught from one voice only, reading the other, gets the event
**the wrong way round** 0.97 to 0.98 of the time it finds both nouns (right way 0.031 and 0.015; the plan's line for
"where it stands" was 0.25 or under). And of the four forms on the menu, the practice models chose the one that knows
only which noun was named first and which last.

So the receiver gets the roles right by reading the word order and the voice together, and working the roles out. **That
one state at 0.66 of the depth marks a noun by who acted is not shown here. The evidence is against it**, for this
position, this depth and these models.

## 3. checks after the run (`checks_after_sentence.py`, not gated)

- **Counted again** by separate code, from the states and not their distances: 0.237, lowest 0.055, verb 1.000. No pair
  differs.
- **The dictionary was a large part of the loss.** The search matched 0.729 of the shared nouns rightly between the fresh
  six (0.809 between the older six). With the true dictionary the same receiver reads 0.354, lowest 0.159, over both
  missed bars. The plan's receiver has to find its dictionary, so this changes no gate. It says where to work.
- A receiver that found both nouns as often and guessed the roles would read 0.119.

## 4. also in the receipt, gating nothing

- **Spelling does not do it.** The same receiver with its nouns replaced by their letters, and given the true dictionary,
  named no event at all (0.000), each noun 0.045 of the time.
- One pass in place of the mean of four wordings: 0.116.
- 11 of 30 pairs are at or over 0.25. Qwen3-0.6B is the weak model on both sides (0.126 sending, 0.129 receiving, 0.479 at
  home) and pythia-1.4b the strong one (0.395 and 0.352).

## 5. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_home | 0.60 | 0.4 to 0.75 | true; 0.681 |
| G_both | 0.45 | 0.10 to 0.45 | false; 0.237 |
| G_who | 0.75 | near 1 if the voice is read | true; 0.996 |
| G_verb | 0.80 | 0.5 to 0.95 | true; 1.000, above the range |
| G_every | 0.35 | the lowest pair holds bloom or mamba | false; 0.055, and the pair is gemma-3-1b to Qwen3-0.6B |
| G_chorus | 0.55 | 0.35 to 0.75 | true; 0.599 |
| the top row | 0.25 | | no |
| any "crosses" row | 0.42 | | no |

Role or position: 0.55 was given to position, and it came out so in both directions.

## 6. what this licenses, and what it does not

It licenses the plan's row: the state holds the event for the model that made it, one other model does not get it often
enough, and several senders together get it more often than not. It does **not** license "who did what to whom crosses
between models" from one sender; that a state marks roles; other sentence shapes; verbs outside the 16; large models.

## 7. disclosures

- The laptop session's record of everything done between the seal and the run is in the message of commit `97fd5bc6`. All
  21 models read, one start, nothing downloaded, no array opened. That is its own account.
- **Four agents of that session read this plan and its code before any array existed.** Their notes reached the author
  after the run had been started, in summary. All 18 locked files matched. Their main points: roles can be read from word
  order plus voice (the plan says so, and section 2 bears it out); the bar of 0.25 lies near what finding both nouns half
  the time and guessing roles would give (section 3 gives that number for this run); the scorer does not check that the
  plan it reads is the sealed one, and needs a system that forks. The author checked the plan's bytes against its seal by
  hand before the run. None of these changed the run.
- Before the seal the laptop session had opened some of the six models to see whether they load, on two made-up texts.
- The whole-vocabulary study was started while this run's last stage was going. They share no output.

## rerunning it

`python papers/mind-instrument/telepathy-v1/rerun.py --only sentence`, about 27 minutes on 4 cores, no GPU.
