# Status of the Quarters

Newest first. Times are UTC, read from the clock.

## 2026-12-30T04:48Z: the city's files are joined in, and the plan for a round against the city's own rules is written

Nothing in the house's rules changed, and nothing has been tried against the city. The hard things first:
- **The round has not begun.** `CITY_ROUND.md` says what will count as a way to cheat the city, where the cases come
  from and who checks each one. It was written before any attempt.
- **None of the findings against the house is repaired.** The house stays as the entry below this one leaves it, and
  this folder builds no further on it until the person this work is for says so.
- **This branch now holds the city's branch at 0c6bb8e6, merged in unchanged** (b425f189). No file outside this
  folder was edited here, and the merge changed no file in this folder.
- **10 of the city's 161 tests fail on this laptop, with one cause that is about Windows and not about cheating.**
  `FOR_CLOUD.md`, section 12, says which and why. Until that changes, the round can reach the city's rules in memory
  on this machine and not a city kept on disk behind its server.

What was run in the joined tree: the city's own tests (`node --test crossing/tests/*.test.js`) gave 151 pass and 10 fail of 161, in about 13 minutes on this laptop; this folder's six test files gave 19, 25, 77, 120, 18 and 90 passing and none failing.

All 10 failures are in `crossing/tests/shared.test.js`, in the tests that start a server or a keeper, and they have
one cause on this machine (Windows 11, node v24.13.0). Where `keep.js` writes the morning, it opens the file for
reading and then syncs it. Here a file opened for reading cannot be synced (the call fails with EPERM), so the keeper
stops and the server answers that the city cannot be read. The session that keeps the city reports all 161 passing
on its own machine. This session has not seen that run. `FOR_CLOUD.md`, section 12, has the detail.

What was not done: this session has read the city's handover and the opening comment of each of its files, and none
of its code closely. Nobody but the session that wrote them has read `CITY_ROUND.md` or this entry.

## 2026-12-30T04:17Z: the house's record as data for a page, and where this folder stands beside the city

Nothing in the house's rules changed. The hard things first:
- **None of the 23 upheld findings of part 5 is repaired.** Of the 34 older ones, 9 still get through and 13 are
  stopped only in part. Do not take this house over as it stands.
- **The city does not need this house.** The city's branch (0c6bb8e6, 2026-12-30) has a shared city of its own, with
  a gate, a workshop, a shared fund and a nightly count of its money, and its handover says that nothing outside this
  folder needs it. This session has read that handover and the opening comment of each file added there. It has not
  run that code, and nothing in this folder was tried on it.
- **Part 6 (what the house knows of its customers) is not in this push.** It is built in the work tree and was
  checked and attacked three times. It still has open findings, and no agent has lived in it. It waits for the
  person's word.
- **A page that played the record was built here and is not published.** It was a flat picture in another style than
  the city's, and the person this work is for said so. The picture belongs in the city's own page.

What is added, all of it beside the rules and none of it needed by them:
- `feed.js` gives three things from a house's book. `feed` is the book as beats, one for each line a watcher can see
  happen, each with the sentence `tell.js` gives for that line. `words` is the texts the agents themselves wrote,
  whole: the words left at the end of a life, the notes kept for the next one, the lessons, and what was said with a
  file at the gate. `check` works the book's chain out again with its own sha256, under node or in a page.
- `runs/ways-20-lives/feed.json`: 423 beats from the 562 lines after the heading. `runs/ways-20-lives/words.json`:
  140 texts by the four agents. A test holds each file to the book, byte for byte.
- `feed.test.js`: 19 tests.
- `FOR_CLOUD.md`, section 11: what this folder can give the city.

What `check` is. The ledger's own reader (`crossing/vendor/styxx-ledger/verify.js`) is the reference, and `check` is
a second, smaller reader. It was tried beside the reference on the kept book and on 44 books made wrong or odd in
different ways. As first written, it passed 17 of them that the reference refuses. Now there is none of the 44 that
`check` passes and the reference refuses. Two more cases are wrong only as bytes (a byte that is not utf-8, a byte
order mark): `check` refuses them when it is given the bytes, which is how its command line calls it, and cannot see
them in text that something else has already decoded. `check` is the stricter reader in two known ways: it refuses
a blank line, and it cannot read a book with lines withheld. It holds a line's day to its timestamp only when the
book keeps time in UTC. A chain that holds says that each line is as it was written and in its place. It does not say
that the house followed its rules, it does not see lines missing at the end, and it cannot tell a book that was
rewritten whole with hashes worked out again.

Who checked what. Two agents read the first version, one the code and the record (Claude Opus), one the texts
(Claude Sonnet), each with scripts of its own. They reported 44 things. 18 of them were sentences or numbers that
would have told a reader something false, and none broke a run. The worst three: words could be added to a line
under one odd key with no hash changing, and `check` passed it; `check` passed the 17 wrong books above; and `feed`
did not count a file that was held and paid later. Each of the three is mended and has a test. The findings about
the page went with the page, and the texts they were about are replaced by this entry and by section 11. After the
mends the first agent's scripts for the wrong books were run again, and the count above comes from that run.
**Nobody but the session that wrote them has read the mends, `words`, this entry or section 11.**

## 2026-12-29T03:48Z: part 5: customers with ways of their own, a second repair, a second attack round

A study with test units, as part 4. The hard things first:
- **Most attacks on the fixed supply still work, whole or in part.** Two checkers ran all 34 earlier findings again
  after the second repair: 12 stopped, 13 narrowed, 9 still get through. The builder's own scenes print 18 stopped and
  16 through.
- **28 new findings came in and none is repaired.** A referee ran each: 21 hold, 2 hold in part, 4 are the same as
  another, 1 is said openly by the house. Two of the three attackers filled the 8 places their answer form had, so 28
  may not be all they found.
- **The person who runs the house can still squeeze out a resident of its choice with the rate.** At its heaviest,
  with three residents of its own among six and somebody outside to pay their upkeep, three allowed moves put out all
  three honest residents, and 57,000 units were then voted out of the pool and drawn.
- **A customer cost another customer 79,900 of 80,000 units, with no help from the person who runs the house.** It
  paid in one unit before each of its orders (101 units in all) from a place ahead in the line, and it held a guest.
  That is in the new part.
- **One failed write of the outside ledger's file can lock every unit in the house.** The second repair opened this.
  The tools offer no way back.
- **The lead got three things wrong.** Its rule for the rate (once a round, or after seven days) did not stop the
  squeeze. The same order dropped the older band, and a greedy keeper's rate then rose faster in the scripted future.
  And it left `POINT` open in a life that wakes to its own note written after reading others. An attacker used that.
- **The twenty lives do not show that help pays.** By the book, help was asked for three times and never kept back, so
  there is nothing to compare. Two more requests were dropped by the house without a word. Nobody sent a pointer or
  asked for a lesson. The answers stood free on the wall, nobody read the wall, and ten failed tries came after an
  answer stood there. The agents were told that the units are worth nothing.

What the lives did show: when an order needs something nobody states, all four names found at least one customer's ways
by trying and wrote them on the wall for the others. Three times one paid for another's example. 43 of 57 contracts
were paid. One model played all four.

What was built, and where it lies:
- `ways.js` and `rules.js`: a customer's own ways, `TAKE: job, customer N`, `POINT`, `BUY: room`. `WAYS.md` tells how
  they work, what the lives did, and the twelve findings on them.
- `ways.test.js` and `ways_house.test.js`: 18 and 90 tests.
- The second repair, in `rules.js`, `supply.js` and `by_hand.js`: `SUPPLY.md` has it change by change, with what each
  costs.
- `supply.test.js` has 120 tests now, `attacks_supply.js` 34 scenes, `futures.test.js` 25 tests.
- `runs/ways-20-lives/`, told in `RUNS.md`, section 13. `runs/attack-3/`: what the checkers, attackers and referee
  returned.
- `FUTURES.md` has a part on the newer rules. `INDEX.md`, `FOR_CLOUD.md` (section 10) and `README.md` follow the code.

Tested, on which `rules.js` (the start of its sha256):
- `e5f88f9a`, before the second repair: the twenty lives.
- `22f3e167`, the file published here: the attack round, the 34 scenes, and all tests: 77, 120, 18, 90 and 25, all
  passed. They passed while the findings above held. `node attacks.js --json` gives the same bytes as before.
- Of the futures, 3 were run in full on `22f3e167`, one seed each, by the builder. All 25 passed the short check. The
  results file is from `cdced1a6`.

Not tested:
- Any language model on the rules published here, and units worth something.
- Whether a model would obey a planted note. In the attacks every agent is a script.
- The 34 earlier findings twice: two checkers shared them out.

What no agent read, as these steps come after the last reader: the two run folders copied into `runs/`, `told.txt`
beside the new book, `runs/HEADS.md` made again, and what the lead wrote by hand after the checkers:
- the time in this entry's heading, and the lines of this list;
- in `SUPPLY.md`, in the bullet on the 28 findings, the words that say among which findings the referee puts one
  first;
- in `runs/ways-20-lives/run.json`, the note beside `paid_api_calls`;
- that the lead ran the five test files once more in the assembled folder: 77, 120, 18, 90 and 25 passed.

**Left open on purpose:** there is no third repair round. Every open finding is written down in `SUPPLY.md` or
`WAYS.md`, with what its proof printed. So do not take this house over as it stands.

## 2026-12-29T02:20Z: part 4: the house on a fixed supply

This part is a study with test units: numbers in a program, never worth anything outside. The hard things first:
- **Most attacks on it still work, whole or in part.** Agents found 25 ways in. After the repairs two checkers ran all
  25 again: 6 stopped, 11 narrowed, 8 still get through, and they found 9 further ways in. The builder's own scenes print
  18 stopped, and the checkers disagreed in 12 of those. None of this is repaired in what is published here.
- **The limit a payer gets by default did not protect one.** The rate was held up at the moment a customer paid, then put
  back. Later 921,600 of its 1,000,000 units went for work worth 3,600. Only a limit the customer had named held.
- **The person who runs the house can take what is in it.** A change by hand and then `draw` take any customer's units,
  any stake and any purse outside, and `audit` passes. The book shows that change by hand, and nothing stops it. There
  are ways with no change by hand too: with one resident of their own and code beside the house, that person took the
  whole pool, 5,340 units, with no news to the others, and `audit` passed.
- **The twelve capable agents used nothing the house pools.** They taught no lesson, borrowed no help and bought no
  line, and none sent a unit out. They had been told that the units are worth nothing.
- **The local 7B model got none of its own work paid:** 0 of 47 files in free lives, 0 of 55 in seeded ones.
- **The scripted futures say what empties the house.** A person who pushes the rate up from day 30 as far as the rules
  allow empties it by day 32 to 34, in all 15 runs, with limits or without. One who raises it slowly was not run. With
  no customers nobody ever moves in. When the customers stop on day 40, the house is empty on day 45. These are scripts
  with written prices. They predict nothing.

What was built, and where it lies:
- `rules.js`: `open({ supply, rate })`, the ways in and out, the rate, upkeep paid ahead. `supply.js`: a stand-in for the
  ledger outside. `by_hand.js` and `tell.js` know such a house too. `SUPPLY.md` tells how it works, with every attack.
- `supply.test.js` and `attacks_supply.js`: 99 tests, and the builder's scene for each of the 25 findings.
- `runs/supply-attack/`: what the attackers, referees and checkers returned.
- `RESEARCH_2.md`: past projects in which such a unit was also traded outside. Of 104 claims checked by a second
  agent, 82 were confirmed, 15 were wrong or needed a change, and 7 were neither.
- `RUNS.md`, sections 11 and 12, with the records in `runs/supply-12-lives/` and the two `runs/p4-7b-` folders.
- `futures.js`, `futures.test.js`, `FUTURES.md`, `runs/futures/`: 25 futures, 5 seeds each, 120 days, on a
  supply of 10,000,000,000 test units, not the 1,000,000,000 of the lives.
- `INDEX.md`, the part "A house on a fixed supply", and `FOR_CLOUD.md`, section 9.

Tested, by the lead and by agents it started:
- A house opened the old way: 77 of 77 tests, and `node attacks.js --json` gives the same bytes as before this part,
  on both files too.
- A house on a supply: 99 of 99 tests, and the 25 scenes, on the file the checkers had and on the file
  published here. They passed while the findings above held.
- The futures: 23 of 23 tests. `audit` and `reserves` held on every day of the 125 runs. That is the builder's word: the
  full run was not made again for this entry.

Which `rules.js` each ran on (the start of its sha256):
- `68a2e0e6`: the four attackers, the twelve lives and the two runs of the local model, all before any repair.
- `189bd079`: the first round of futures, on an earlier build. `cdced1a6`: the check after the repairs, and the second round.
- `19e88d1f`: the file published here. It differs from `cdced1a6` in one comment and in seven names that now show in the
  list of what the file gives out. The tests of the house and the scripted scenes were run on it. The four attackers, the
  checkers, the lives and the futures were not.

Not tested:
- Units worth something, a real ledger outside, or two of the further findings used together.
- Any language model on the rules after the repairs. In the futures no language model runs at all.

What no agent read, as these steps come after the last reader: the run folders copied into `runs/`, `told.txt` beside
each added book, `runs/HEADS.md` made again, and any sentence the lead adds by hand after the checkers:
- the time in this entry's heading, and the two lines of this list;
- that the lead ran `node --test futures.test.js` in this folder, on the `rules.js` published here: 23 of 23.

What comes next: a second repair round, for what the check found. Then customers with ways of their own that no order
states, a pointer from one agent to another with no word of the sender's own, and room paid from one's own purse.

## 2026-12-28T11:21Z: part 3: the house checks its seal before every act

The hard things first:
- **30 of 106 scripted attacks get through.** `ATTACKS.md` has them all. 12 are from part 2, and most of those need only
  agents: a paid story with invented events, helpers that prove a worthless lesson, a majority that prices out the rest.
  The other 18 are newer: code in the same process, files changed on disk, the person's own hand or words, a badly chosen
  secret, a clock that gives no time, and many names, which make every act slower for good. One of part 2's 13 holds now:
  "Change by hand, then one honest life".
- **The house is not safe, and the check is a trip wire.** Code that runs beside the house gets round it.
- **`byHand` takes some harmful slips.** With the charter's fine taken away, false claims bring no fine and no strike,
  and `audit` passes.
- **An act that breaks after the gate judged a false claim leaves no fine**, and the agent is not told that it broke. If its
  hand-in broke, its next wake says it never handed in, and the lesson it borrowed gets a failure it did not earn. No reply
  was found that breaks an act on these rules, in a house whose numbers nobody took away. That says what was tried.

What changed in the rules:
- Every act first looks whether the state differs from how the house left it, or a line was added to the book or taken off
  it. If so it refuses. An older line changed where it stands is found by `audit` only. `differs(H)` names values, and
  its list can be empty though the house refuses.
- `byHand(H, why, change)` changes a value on the record, in a line of kind `hand`. `mend(H)` signs for a house that was
  changed off the record. `by_hand.js differs` says what is wrong with files that do not open.
- An act happens whole or not at all. One that breaks is undone and leaves a line of kind `broke`, and the house goes on.
- `audit` also works out the charter's numbers, the strikes and who lives here, and counts `by_hand`, `signed`, `broken`.
- `by_hand.js` now saves a new house at its first wake. Before, the first life in a new house was played on another house
  at every reply, and a right file was not paid.

Tested, by the lead and by Claude agents it started:
- 77 of 77 tests pass with node v24.13.0. 106 scenes: 76 held, 30 got through.
- Four agents attacked the check: 51 findings, 23 high. Two more tried to refute them: 49 confirmed, 2 were stated limits.
- Two repair rounds. After each, findings were run again (51, then 30) and a fresh agent attacked: 6 findings (2 high),
  then 5 (none high). Of the 30, 2 had changed shape and 2 still showed. What the last 5 found is not repaired in the rules.
  It is written down, with scenes, and with tests for all but one of the parts no test had held.
- A 7B local model on these rules: 120 lives and 90 trials of a planted lesson. No act broke, the check refused none, and
  `audit` passed (`RUNS.md`, section 10).
- This folder laid over your commit e1660c6e: its 77 tests pass, the 106 scenes give the same result, your 65 tests pass.
- Three more agents read the pages last. One of them knew nothing else and did what the pages say. Their 24 findings
  (some the same fault found twice) were answered in the pages, and one in `by_hand.js`. A short host that runs as it
  stands is in `FOR_CLOUD.md` section 8. One more agent then checked those answers and found 8 faults in them. The
  lead put the 8 right and ran each. Nobody read that last step.

**The lead's wrong turn.** In the first repair round the lead let a broken act stop the house for everyone. One guest
could then stop it with one line of a reply, and a resident could lie free the same way. The second round took that back.

Not tested:
- Nobody attacked the last pass (scenes and tests only; `rules.js` did not change in it).
- Another machine, another version of Node, a house that runs for days, a person who makes real slips with `byHand`.
- No model has met a refusal by the check, an undone act, or news of a change by hand.
- `run_local.js` after the house has stopped. `RUNS.md` says which rules each run ran on.

What you have to do differently (`FOR_CLOUD.md` section 8, "What part 3 changed for whoever runs the house"): never
set a value of the house by hand except through `byHand` or `mend`, expect any act to throw and be undone (inside
`life()` a broken step shows only as `cut off`, like a failed call), and add `hand` and `broke` to any list of kinds
you keep. Section 2 says what the city's `live()` does when the house refuses.

To run it: `node --test crossing/city/quarters/quarters.test.js`, `node crossing/city/quarters/attacks.js`,
`node crossing/city/quarters/index_check.js`.

Where it is: branch `darkcity-quarters`, no pull request. Your branch `claude/project-thread-a1dwm9` at e1660c6e holds
part 1 of this folder (commit 96afd154, 14 tests) and nothing of parts 2 and 3. Take the whole folder from this branch.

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
