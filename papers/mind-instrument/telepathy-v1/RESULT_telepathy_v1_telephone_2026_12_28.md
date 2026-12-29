# RESULT: telepathy v1, telephone. Six models pass a message round a circle, each says what it understood in a sentence it has never read, and 0.708 come home as they began, 0.365 when fewer words are asked for. Every gate holds, under an amendment written with most of the outcome seen

Fathom Lab, 2026-12-28 (UTC). Plan: `PREREG_telepathy_v1_telephone_2026_12_28.md` (seal line `telepathy-telephone`, pushed before the game). Amendment:
`PREREG_telepathy_v1_telephone_amended_2026_12_28.md` (seal line `telepathy-telephone-amended`, pushed after the game). Receipt: `receipt_telephone.json`. The game was played on the lab's
laptop from 12:22:55Z to 12:53:20Z, once. One lab, written by an AI agent working for the lab. Outside reruns: 0.

## read this before the numbers

**The sealed plan could not be scored as it was sealed.** Its table looks for one number, `wear`, inside `known`, and the sealed script writes it beside
`known`. So the scorer refused, as it would have for any game, and wrote no receipt. That is the author's slip: the path to the receipt had been
tried before the seal with a table of one gate, not with this one. The amendment changes that one path and nothing else, no bar among it. **It was
written after the author had counted the game from its file and knew that four of the six gates hold.** The control and the sixth had not been seen.

So five gates are read exactly where the sealed plan put them, against the bars it set before the game. `G_wear` has the bar of the sealed plan and a path
that was put right afterwards.

## verdict: `TELEPHONE__it_comes_home__and_that_is_proof_that_all_had_it`

Computed by `styxx.prereg_ci.rescore` from the amended table.

| gate | reading | bar | |
|---|---|---|---|
| the models, the files and the hearings are what they should be (the control) | ok | ok | **true** |
| home, known nouns, asking with the line of 8 | 0.365 | 0.2 | **true** |
| home, known nouns, asking with the line of 16 | 0.708 | 0.5 | **true** |
| of those home, right with every one of the six on the way | 0.974 | 0.95 | **true** |
| how much worse a message is understood later than at the first step (the amended path) | -0.026 | at most 0.05 | **true** |
| right words with the sentence of another message, one step | 0.006 | at most 0.1 | **true** |

The control: the six models give the stored states again with a cosine of 0.999996 or more, every message began as dealt, what was told on is what was
heard, and 0.996 of the hearings come out the same when worked out again here from what the laptop stored.

## 1. what came home

A message is right as long as who, whom and the verb are those it set out with. Right at every step so far:

| | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| known nouns, line of 8 | 0.823 | 0.680 | 0.599 | 0.513 | 0.438 | 0.362 |
| known nouns, line of 16 | 0.932 | 0.872 | 0.833 | 0.792 | 0.729 | 0.690 |
| any nouns, line of 8 | 0.690 | 0.542 | 0.398 | 0.323 | 0.253 | 0.193 |
| any nouns, line of 16 | 0.836 | 0.727 | 0.646 | 0.557 | 0.484 | 0.424 |

| | known, line of 8 | known, line of 16 | any, line of 8 | any, line of 16 |
|---|---|---|---|---|
| messages | 384 | 384 | 384 | 384 |
| home | 140 | 272 | 76 | 168 |
| share home | 0.365 | 0.708 | 0.198 | 0.438 |
| words asked for at a step, of two nouns | 1.51 | 1.84 | 1.62 | 1.89 |

**A message does not wear out.** One that is still right is understood as well at the sixth step as at the first (0.823 at the first, 0.849 on
average later). Each stranger costs about the same, so what is lost is lost by the number of hands.

**One that comes home has been understood by all.** Of 272 known messages that came home with the line of 16, 265 were right all the way, and of 140
with the line of 8, 139. The others went wrong and came right again by luck.

**With any nouns of the 5,175 it is harder**: 0.198 and 0.438. No gate was set on it.

## 2. how much of this is words that were asked for

Most of the nouns. With the line of 8 a listener asked for 75.7% of the nouns of known messages, with the line of 16 for
92.0%. It gets each by itself, as the place that this word has among the speaker's own words, and turns it into a word of its own with the
dictionary it had worked out. No spelled word is passed, but one word at a time is far easier than a sentence. Of the nouns it did not ask for it had 0.705 and 0.864 right. **What it cannot ask for is the verb, and who did it to whom.** The verb was right in 0.981
and 0.982 of the hearings. Before it asked anything, a listener had 0.089 and 0.084 of the known messages whole.

So the higher share home of the careful way is bought with words. The way that asks less is the one that says more about understanding, and there a little
more than a third come home.

## 3. checks after the game (`checks_after_telephone.py`, not gated)

- Counted again by separate code, as text, message by message: the same number home and the same shares at every step, both ways, for both kinds.
  This checks the counting. The hearings themselves were worked out again by the same code that the laptop ran.
- What is wrong at the first mistake in known messages: with the line of 8 whom 107, who 83, the verb 29, both nouns 22, a noun and the verb 3; with the
  line of 16 the verb 39, who 38, whom 35.
- Neighbours differ: with the line of 8 from 0.625 (Qwen3-0.6B heard by pythia-1.4b) to 0.891 (pythia-1.4b heard by mamba-1.4b), with the line of 16 from 0.740
  (bloom-560m heard by mamba-1.4b) to 0.969 (pythia-1.4b heard by mamba-1.4b).

The first ten known messages of each way that went wrong, in the order of the game, as the plan promises:

**The line of 8:**

| began with | set out | came home as | first wrong at step |
|---|---|---|---|
| bloom-560m | the surgeon matched the son | the surgeon matched the wife | 6 |
| bloom-560m | the manager touched the frog | the manager touched the monkey | 1 |
| bloom-560m | the musician pushed the office | the musician pushed the shop | 6 |
| bloom-560m | the assistant carried the book | the assistant carried the keyboard | 6 |
| bloom-560m | the newspaper replaced the witness | the newspaper replaced the supervisor | 5 |
| bloom-560m | the statue reached the professor | the yoyo reached the professor | 5 |
| bloom-560m | the infant followed the turtle | the infant followed the rake | 6 |
| bloom-560m | the wagon joined the photographer | the printer joined the photographer | 1 |
| bloom-560m | the bottle covered the monkey | the ing covered the leopard | 5 |
| pythia-1.4b | the patient covered the passenger | the patient covered the rider | 1 |

**The line of 16:**

| began with | set out | came home as | first wrong at step |
|---|---|---|---|
| pythia-1.4b | the deer matched the reporter | the whale matched the reporter | 5 |
| pythia-1.4b | the detective followed the dancer | the rectangular followed the dancer | 4 |
| pythia-1.4b | the drummer replaced the painter | the drummer replaced the pet | 4 |
| gemma-3-1b | the restaurant replaced the farm | the rectangular replaced the pub | 1 |
| gemma-3-1b | the guitarist faced the student | the musician faced the student | 5 |
| gemma-3-1b | the choir reached the tunnel | the choir reached the crate | 4 |
| gemma-3-1b | the newspaper watched the rat | the newspaper watched the elf | 4 |
| mamba-1.4b | the tank reached the guitarist | the vessel reached the musician | 1 |
| mamba-1.4b | the duck passed the magazine | the duck passed the cartridge | 5 |
| mamba-1.4b | the agent pushed the author | the manager pushed the author | 6 |

About half of them drift to something near in meaning (guitarist, musician). The others go further off (turtle, rake). A few land on a word that is no such thing ("rectangular", "ing"): any of the 5,175 words can be heard.

## 4. the author's prior, scored

| gate | chance given | held | expected | read |
|---|---|---|---|---|
| G_ctrl | 0.92 | yes | lowest cosine above 0.9995 | 0.999996 |
| G_home | 0.75 | yes | 0.2 to 0.45 | 0.365 |
| G_careful | 0.75 | yes | 0.45 to 0.8 | 0.708 |
| G_proof | 0.75 | yes | 0.94 to 0.99 | 0.974 |
| G_wear | 0.80 | yes, by the amended path | -0.03 to 0.05 | -0.026 |
| G_sentence | 0.90 | yes | 0.03 to 0.08 | 0.006 |
| the top row | 0.45 | yes, by the amended path | | |

`G_sentence` came out below what the author expected. No one had a prior on the table being unreadable, and there should have been one.

## 5. what this does and does not show

- It shows that what one small model meant by a simple sentence can pass through five strangers, each of which works it out and says it anew, and
  come back as it was, and that one that comes back can be taken as understood by all of them.
- It is no copy. The six models read 5,859 sentences for the game, and the pairs of known nouns that set out had never been in a sentence before.
- The program puts what was understood in one fixed form of sentence, active or passive. **No model makes up a wording, and none chooses what to talk about.**
- A noun that is asked for crosses by itself, as said above, and not out of the sentence. The questions do not cross as thoughts, and which sentence answers which is agreed beforehand.
- What a listener knows of its neighbour was worked out in earlier studies, in a room of six. Here nothing is learned.
- The circles share models and listeners, so the messages are not independent tries. By circle and seat between 2 and 11 of 16 known messages came home with
  the line of 8, and between 8 and 16 with the line of 16.
- The 288 anchor words, one form of sentence and 16 verbs are common to all. Small open models, common English nouns, one laptop, one lab. What
  crosses is a table of distances.

## 6. deviations

- **The amendment**, as told at the top. `run_telephone.py --score` was run once and refused. `score_telephone.py` was run once after the amendment's seal line was on
  the remote. It calls the same scoring code with the amended table. The refused run and the scored one work out the same numbers from the same files.
- The game itself: none. By the laptop session's account it was started once, was not cut short, changed no file and downloaded nothing, though no switch was
  set that forbids downloads. It hashed the two files and did not look into them.
- Parts 1 to 4 of `checks_after_telephone.py` were written before the game's files had reached the machine this was written on. Part 5, the nouns that were not asked for, was added after the score.
