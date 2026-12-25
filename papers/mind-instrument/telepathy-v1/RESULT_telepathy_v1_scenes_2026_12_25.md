# RESULT: telepathy v1, new sentences and scenes. On sentences nobody had read, one model says who did what to whom from the state another formed 0.479 of the time, each noun out of 5,175, and 0.866 from five. Whole scenes of three nouns: 0.239 from one, 0.783 from five. Six result gates of six

Fathom Lab, 2026-12-25 (UTC). Scored against `PREREG_telepathy_v1_scenes_2026_12_25.md`, sealed at commit `a8635e06` (seal
line 25) and pushed at 2026-12-25T12:48:37Z by GitHub's activity log. The sentences were read on the lab's laptop from
15:49Z to 16:50Z by that session's own record, in the message of commit `96351a6d`. The run was started here at 17:10:56Z.
Receipt: `receipt_scenes.json`. One run, 2,216 seconds, numpy only. One lab, written by an AI agent working for the lab.
Outside reruns: 0.

**What this settles.** This morning's words-first study read whole sentences 0.507 of the time, but on sentences that had
been read once before. Here the same receiver, byte for byte, reads sentences and nouns that no study in this folder had
used, and gets 0.479.

## verdict: `SCENES__new_sentences_cross__and_whole_scenes_of_three_nouns`

Computed by `styxx.prereg_ci.rescore` from the sealed table, not chosen. The control held: with the dictionary of anchors
shuffled, or the shared sentences' nouns dealt to the wrong sentences, 0.000 of messages are read, in both halves.

| gate | reading | bar | |
|---|---|---|---|
| new events: both nouns, their roles, the verb and the voice | 0.479 | 0.4 | **true** |
| more than the same receiver that was sent no words first | +0.268 | 0.2 | **true** |
| new events from five senders | 0.866 | 0.75 | **true** |
| scenes: all three nouns in their places and the verb | 0.239 | 0.15 | **true** |
| more than names from spelling alone | +0.238 | 0.1 | **true** |
| scenes from five senders | 0.783 | 0.5 | **true** |

A guess is right one time in 857 million for an event and one in 2.2 trillion for a scene. The gates are read on
gpt2-medium, pythia-1.4b, Qwen3-0.6B, bloom-560m, gemma-3-1b and mamba-1.4b, 30 ordered pairs of two families.

## 1. new events: "the painter pushed the bottle today"

- Whole 0.479, the lowest of 30 pairs 0.312. Without the swap of words 0.211, from spelling 0.021, from one pass over one
  wording 0.262.
- The sender reading itself gets 0.502, so the names cost 0.023. The 96 new nouns were named right 0.973 of the time.
- With five senders the lowest receiver has 0.815.

## 2. scenes: "the painter pushed the bottle near the temple today"

- Whole 0.239, about one scene in four. At least two of the three nouns are right in 0.602.
- **The last noun carries.** The noun after "near" is right 0.879 of the time, who acted 0.452, who was acted on 0.448.
  The state is read right after it.
- **It rests on some senders.** pythia-1.4b's own reading is 0.552 and gpt2-medium's 0.443, but gemma-3-1b's is 0.068 and
  Qwen3-0.6B's 0.031, and the pairs those two send are the lowest, down to 0.016. No gate asked for every pair, and
  **not every pair can do this**.
- **Five together make up for it**: 0.783, lowest receiver 0.745, though two of the six models are near zero by themselves.
- Without the swap 0.054, from spelling 0.001, from one pass 0.188.

## 3. checks after the run (`checks_after_scenes.py`, not gated)

- **Counted again by separate code**, from the senders' states in place of their distances: new events 0.479, scenes
  0.238. The largest gap in any one of the 30 pairs is 0.0000 for events and 0.0104 for scenes. The two codes
  look for three nouns in different ways and neither tries every three, which is where scenes can differ. The names come
  from the vocabulary study's recount in both.
- **What is said in place of a missed noun is mostly a neighbour in meaning**: `musician` for `guitarist`, `writer` for
  `author`, `governor` for `mayor`, `missile` for `rocket`. The study does not measure meaning.
- The pair in the middle for scenes, bloom-560m to pythia-1.4b (0.214 whole), the first twelve of 24 scenes at even steps through
  the list, none left out:

| sent | said |
|---|---|
| the guitarist pushed the hotel near the forest today | the musician pushed the hotel near the forest today |
| the author replaced the office near the reporter today | the politician replaced the staff near the reporter today |
| the host moved the bee near the customer today | the layer moved the bee near the customer today |
| the station faced the dancer near the sailor today | the station faced the boxer near the sailor today |
| the temple replaced the assistant near the farm today | the temple replaced the assistant near the farm today |
| the painter covered the pig near the frog today | the painter covered the pig near the frog today |
| the rocket moved the market near the owl today | the machinery moved the market near the owl today |
| the agent moved the governor near the priest today | the defendant moved the kings near the priest today |
| the fence replaced the bride near the sheep today | the fence replaced the wife near the sheep today |
| the curtain replaced the coach near the actor today | the atop replaced the escort near the actor today |
| the boy watched the butterfly near the criminal today | the boyfriend watched the ladybug near the criminal today |
| the village matched the bottle near the detective today | the village matched the grammar near the detective today |

## 4. the author's prior, scored

| gate | chance given | expected | came out |
|---|---|---|---|
| G_new | 0.80 | 0.4 to 0.6 | true; 0.479 |
| G_new_swap | 0.90 | 0.25 to 0.45 | true; 0.268 |
| G_new_chorus | 0.90 | 0.8 to 0.95 | true; 0.866 |
| G_scene | 0.55 | 0.05 to 0.35 | true; 0.239 |
| G_scene_spell | 0.60 | spelling gives under 0.02 | true; 0.001 |
| G_scene_chorus | 0.60 | 0.3 to 0.8 | true; 0.783 |
| the top row | 0.45 | | yes |

The bar for new events was 0.4 where the words-first study asked 0.5. At 0.5 this reading would have missed.

## 5. what this licenses, and what it does not

It licenses the row: two small models of different families that share 288 anchor words and a set of sentences whose
make-up both know, and have swapped 5,175 unlabelled words, can pass new sentences of two nouns about half the time and
of three nouns about a quarter, and most of the time when five models read them.

It does **not** license:

- that every pair can do it; for scenes some cannot.
- **that the second model understood anything.** It brings the names. The sentence is taken apart in the sender's own
  terms, by arithmetic on the sender's distances. The receiving model does not think or act on the thought.
- sentences in general. One frame for each half, 16 verbs that both sides are told, one closing word.
- a noun that never crossed in the swap, large models, or models of a kind not here.
- a small message. The two sides share a large table first.

## 6. disclosures

- The six test models had been read and scored on other sentences before. What is new is the sentences and the nouns.
- The 96 nouns were picked by hand, by the author, from a list.
- Everything done on the laptop between the seal and the run, and what that session did not see, is in the message of
  commit `96351a6d`. It opened no array and scored nothing, by its own account. All 28 locked files matched there and here.
- The recount below was written after the seal and before the arrays were seen.

## rerunning it

`python papers/mind-instrument/telepathy-v1/rerun.py --only scenes`, about 37 minutes on 4 cores, no GPU.
