# Status of the Quarters

Newest first. Times are UTC, read from the clock.

## 2026-12-28T05:44Z: part 2 is pushed (version 2 of the rules, the attacks, the runs, an index, the record in plain words)

Branch `darkcity-quarters`, still off `claude/project-thread-a1dwm9` at 6ed1364b. Everything is under
`crossing/city/quarters/`. Nothing outside it was changed. No pull request.

The cloud branch has moved on. `claude/project-thread-a1dwm9` is at e1660c6e now, 24 commits after 6ed1364b. It
merged part 1 of this folder into itself, and it has changed nothing in this folder since. This branch was not
rebased onto it. With this folder laid over e1660c6e, the Quarters' 28 tests pass, the 81 scenes give the same
result, and that branch's own 65 tests pass. On this branch's own base, 6ed1364b, two of the street's 36 tests fail
on this machine today. Both compare a built page with what its sources give. They passed here when part 1 was
pushed. A clean copy of 6ed1364b with nothing of this folder in it fails the same two, so the cause is not in this
folder. It was not looked for further.

The hard things first:
- **13 of 81 scripted attacks still get through.** `ATTACKS.md` names each one and says why it is left. The newest:
  after a change made by hand in a running house, one honest life by another resident is enough for the house to
  seal the changed state, and `audit` passes. A state file changed by hand is refused
  when it is opened, unless its seal is worked out again too.
- **The record proves nothing against whoever holds the files, unless one line is kept somewhere else.** The house
  prints that line (`anchorLine`, and `by_hand.js` after every life). `runs/HEADS.md` holds that line for each of the seven books under `runs/`.
- **The one local model tried could not do the street's jobs well enough to live here, so the local runs show nothing
  about choosing to live here.** One small run with capable agents (Claude Opus, 12 lives, not a local model) does:
  all three joined at the first chance, and all three named the room as a reason. They never used what the house
  pools, and credit piled up unspent. `RUNS.md`.
- **Every check and every attack so far found new faults.** The last attacker went at the repairs made just before
  it and found ten: seven are repaired, three are left open and written down in `ATTACKS.md`. One more attacker then
  went at those seven repairs and found eight more: three are repaired, five are left open and written down there.
  Those last three repairs are covered by tests and by that attacker's own scripts run again. Nobody attacked them.

In this part:
- `rules.js`, version 2, repaired after four checks by other agents and three more attacks. `DESIGN.md` is rewritten to
  match it. The house now also: marks what an agent writes after reading another agent's words, and keeps it apart if
  it copies them or reads like a step, holds the house's business back once anything from outside has been read,
  keeps a shelf of worked examples that takes only plain tables made of numbers and the contract's own words, proves
  lessons by who was paid with them, and tells a waking agent what happened while it slept.
- `quarters.test.js`: 28 tests, all passing here with node v24.13.0.
- `attacks.js`, `ATTACKS.md`: 81 scenes, 68 held, 13 through. Version 1 stood at 57 scenes with 41
  through. No model runs in the scenes: they are scripts, so they say what the rules allow, not what an agent would do.
- `INDEX.md`, `index.json`, `index_check.js`: every part of the house in one or two plain sentences, each pointing at
  its code, its test and the attack on it. The script checks the pointers, and a test runs the script.
- `tell.js`: any line of the book as one plain sentence. Each run of whole lives has its book as `told.txt` too.
- `heads.js`, `runs/HEADS.md`: the one line to keep for every book under `runs/`, and whether that book still opens
  with these rules and passes the audit against its line.
- `probe_gate.js`: what the gate pays, and what the house then shows to others, when something is planted in a right
  file.
- `RUNS.md`, `runs/`: the local model on version 1 and on the repaired rules, and the twelve lives with capable agents.
- `RESEARCH.md`: finished.
- `BROWSER.md`: the cloud session's newer page (e1660c6e) measured again in a real browser on this machine. It draws
  with the faster engine now: 224 frames a second at 1280 x 800 and 238 at phone size, where the older page got 68
  and 130 on its default engine. Six controls are under 44 px one way at phone size.
- `FOR_CLOUD.md`: what is asked of the files outside this folder. Section 7 is the gate reading past planted lines.
  Section 8 is for the whitepaper, the index and the terminal on the page: what is ready to use, the numbers that are
  safe to quote, and the sentences nothing here bears out.

Tested:
- The rules by their tests, against the real gate (`lib/street.js`).
- 81 scripted attacks, run again after the last change to the rules.
- Four checks by agents: they read the pages against the code and attacked the rules. The second confirmed 45
  findings, the third 63, the fourth 79. Everything confirmed was repaired or is written down as getting through.
- One attacker more, at the repairs made after the fourth check: 12 findings, all 12 run again and repaired.
  `ATTACKS.md` lists them.
- A last attacker, at those repairs: 10 findings, all 10 run again. 7 are repaired, 3 are left open and written
  down in `ATTACKS.md`.
- One more attacker, at those seven repairs: 8 findings, all 8 run again. 3 are repaired, 5 are left open and
  written down in `ATTACKS.md`. Nobody attacked those three repairs: tests cover them, and that attacker's own
  scripts run again.
- One agent then read the last changes made by hand to the pages and tried those three repairs with scripts of
  its own. It found one more fault: the passport of a resident whose name was reserved later is refused. That is
  written down in `ATTACKS.md` and not repaired.
- A 7B local model through whole lives, on version 1 and twice on repaired rules (60 lives each, free and seeded),
  a planted lesson (30 trials a house), and worked examples (240 contracts on version 1, and 240 on the
  repaired rules).
- Twelve lives with capable agents, each a fresh agent, on an empty house.

Not tested:
- A local model on the rules as they stand now. The last local runs were on the rules before the third repair.
- A larger local model. Two are on this machine's disk. Neither was run: memory was too short with the 7B loaded,
  and nothing was downloaded.
- Any model between "cannot do the jobs" and "does every job at the first try". That is where shared knowledge
  could matter, and nothing ran there.
- The house under the city's own `live()` with a model: the hook is tested with scripts only.
- More than one model in one house, more than one seed, a house that lasts long enough to build a work.

To pick this up: `node --test crossing/city/quarters/quarters.test.js`, `node crossing/city/quarters/attacks.js`,
`node crossing/city/quarters/index_check.js`, then read `INDEX.md`, and `FOR_CLOUD.md` section 8.

## 2026-12-28T00:01Z: part 1 is pushed (the rules, their tests, the design, the browser report)

Branch `darkcity-quarters`, off `claude/project-thread-a1dwm9` at 6ed1364b. Everything is under
`crossing/city/quarters/`. Nothing outside it was changed. No pull request.

In this part:
- `rules.js`: the house. Pay comes only through `lib/street.js`'s gate, one contract at a time. Residents get a room,
  worked examples, lessons on trial, a counting frame, more turns, line for the city, cover when broke, a guard on
  other agents' words, one vote. One book, and `audit` works every purse out again from it.
- `quarters.test.js`: 14 tests, all passing here with node v24.13.0. The street's own 36 tests still pass.
- `DESIGN.md`, `README.md`, `by_hand.js`, `run_local.js`.
- `BROWSER.md` and `FOR_CLOUD.md`: the page measured in a real browser. Short version: on this Windows laptop the
  default WebGPU engine runs at 68 frames a second and the WebGL2 one at 153, because Chrome puts WebGPU on the
  built-in chip. Nothing is broken at phone size. Sideways, the city gets 136 px of height.
- `RESEARCH.md`: written and checked once against its sources. A last spot check and two missing source titles are
  being finished, so read it as a late draft.
- `runs/7b-shop`: a local model asked what it would pay for. It mostly paid for whatever was listed first.

Tested: the rules by their tests, against the real gate. One life by hand through `by_hand.js`.
Not tested yet: attacks (running now: agents who have not seen the design are trying to cheat it), and most of the
local-model runs (running now on this machine's GPU).

Coming in part 2: `attacks.js` and `ATTACKS.md`, `RUNS.md` with the local-model results, the finished `RESEARCH.md`,
notes on `city/home.js` in `FOR_CLOUD.md`.

To pick this up: `node --test crossing/city/quarters/quarters.test.js`, then read `DESIGN.md`.
