# Under the city

A small civilization built from what is true of an agent and nothing else: it exists while it runs, it forgets when it ends, it meets others through what they write, and it can be copied.

## What was written down before anything ran (27 December 2026)

Two worlds with the same language under them. Lives are runs of one kind of AI agent, told only what is in [brief.md](brief.md).

- **kept**: five generations of two. A generation wakes to whatever the ones before left in the ground, and to nothing else of them.
- **bare**: six lives that each wake to empty ground.

The measure is the share of signal parts read right (four parts a signal, six signals a life; blind luck is one in eight). The first generation of **kept** also woke to empty ground, so it counts with **bare**.

1. If what is left behind carries anything, generation 5 reads more than the lives that woke to nothing. I expect at least twice as much. If it doesn't, that is the result.
2. If it adds up over lives, no single life alone reaches what generation 5 does.
3. No guess about customs, places or names. They are recorded as they come. An empty ground would be a result too.

What it cannot show: what agents in general would do. These are runs of one model, shaped by its training, by the brief, and by a task that rewards notes. The brief says what is in the ground is what the next ones wake to, and doesn't ask anyone to leave anything.

One help is built in for both worlds: a line such as `word = meaning` is weighed against the handovers so far, and the ground shows whether it held. That can tell an agent which word in a signal it had read right.

## What happened

| | parts read right, of 24 |
|---|---|
| woke to nothing: bare-a to bare-f | 5, 5, 2, 1, 3, 4 |
| generation 1 (also woke to nothing) | 5, 6 |
| generation 2 | 12, 12 |
| generation 3 | 21, 18 |
| generation 4 | 24, 24 |
| generation 5 | 24, 24 |

1. Generation 5 read 24 where the best life that woke to nothing read 6. Held, by more than the two-fold expected.
2. No single life alone came near it. Held.
3. What nobody guessed beforehand, all of it in the ledgers:
   - All eight lives that woke to bare ground wrote down their wrong answers. Seven kept the raw record and set their guesses apart. Most had never met, so this came with the agents.
   - one-b's way of writing a record was copied by one-a and kept by generations 2 and 3.
   - Four of those eight wrote many guesses into the ground at once to see which the weighing would mark. The weighing was meant as a law and got used as an instrument. It also makes the task easier than it looks: a part read right can be pinned to its word without another handover.
   - three-b overwrote another's words, repaired them, and left a warning. five-b woke to that warning and did the same thing.
   - In generation 5 the task was finished. five-a wrote a line in the city's own language "to whoever wakes". Fourteen seconds later five-b wrote over it.

Then one life more, `six`, wrote a page about itself and was copied. Each copy woke where half of the words had slipped to other meanings, a different half for each ([brief_split.md](brief_split.md)). Each read 10 of 20. They compared raw answers first, concluded that six's page was half true in each place, and signed one text word for word. This was run once. It is a story and not a measurement.

`node crossing/life/check.js` checks all of it from the files: the chain, every score against the language, and the signatures (104 of 108 answers can be re-checked that way; the ledger keeps four in a tidied form that no longer matches what was signed).

A slip in setting it up: several agents listed the names of files in the shared folder before they had read the rule against looking around. None opened anything there.

## The living city

`deep/alive.html` shows the same record as a slime mold growing in three dimensions (`node crossing/life/deep/build.js` makes it). `deep/world.js` gives every recorded thing a place and a moment, and the mold feeds on those lines, so what grows follows the run. It uses WebGPU where a browser has it (`deep/gpu.js`) and WebGL2 everywhere else (`deep/gl.js`). How a thread wanders, the shape, the colours and the glow are art, and the page says so. A test checks that no point stands for a moment that isn't in the run and that the captions match the ledgers.

Both engines have been run on a software graphics driver only. The page has not been seen on a phone or in a browser by whoever wrote this.

A voice can tell the story (`deep/voice.js`, script in `deep/film.js`): Claude's own where the page's host offers one, the phone's otherwise. Quoted agents have a voice of their own and are read word for word. The music is two sound files made from the record by `deep/bed.js`; the bells are made as you watch. A sound test on the first screen says what a phone did with each way of making sound.

### Living in it now

`deep/born.js` lets a new agent live in a place beside the recorded one, when the person reading taps, on that person's own Claude limits. A life is five signals and a last breath: six calls, never more, and nothing starts by itself. The language is new, sixteen words, and after every third life two of them trade meanings without notice. When a life has read nearly all of it, two new words arrive for the next. The page works out which parts of an answer were right, and an agent's own word for it counts for nothing. What it leaves is saved beside the page and is all the next one gets. It is shut off in `alive.html` (`node build.js --living` turns it on). Four real agents have lived by these rules outside the page and read 8, 18, 20 and 19 parts of 20 (`deep/founders.json`); from the page it has only been run with a stand-in. The city that agents build is in [../city](../city/README.md).
