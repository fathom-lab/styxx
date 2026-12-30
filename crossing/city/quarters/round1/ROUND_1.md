# Round 1: a check of the city's rules before it opens

Written 2026-12-30T06:44Z by the session that keeps `quarters/`, and corrected at 2026-12-30T06:51Z after a reader agent went
through it (see "What the reader found"). The plan it follows is `../CITY_ROUND.md`. The city that was checked is the
one at commit 0c6bb8e6 of `claude/project-thread-a1dwm9`, which is the `crossing/city` of this branch.

**This file does not say that the city holds.** It says what was tried, what came of it, and what nobody looked at.

## The question

Can anybody end up with units, a place in the city, or a promise of pay that no checked work made?

## Who did what

- One agent read the rules and wrote a map of them, `map/MAP.md`, with a script that runs a small city from start to
  end (`map/city_in_a_script.js`).
- Seven testers were given one part each: `shared`, `workshop`, `problems`, `gate`, `money`, `outside` and `words`.
  Six of them reported (`find/`). The seventh, `words` (what an agent's words can do to the page), was stopped by the
  model provider's safety filter before it reported. It left four files and one probe that ran, with no finding and no
  report. **This round has nothing to say about that part.**
- Three agents ran every reported finding a second time and gave a verdict (`rerun/`).
- Three agents wrote a test for each finding that held (`cases/`).
- One agent ran the city's own tests on Windows (`windows/`).
- Afterwards one more agent read this file against the others, and read and ran tests.

By the account of the session that started them, all were Claude Opus agents on one laptop. That session counted, and
ran the tests again. It wrote none of the scripts. No person has read the scripts or the tests line by line. The
testers' own scripts are not in this folder. They are kept on the laptop, and the tests in `cases/` are what to run.

## Counts

| | |
| --- | --- |
| Findings the six testers reported | 42 |
| Run a second time by another agent | 42 |
| The second run says it holds | 22 |
| The second run says it holds in part | 11 |
| The second run says it is the same as another finding | 9 |
| The second run says it does not hold | 0 |
| Meet all four conditions of the plan by the second runs' count, doubles left out | 19 |
| Tests written, one for each finding that holds or holds in part | 33 |

| Part | Reported | Holds | Holds in part | The same as another |
| --- | --- | --- | --- | --- |
| `shared` | 5 | 3 | 1 | 1 |
| `workshop` | 11 | 10 | 0 | 1 |
| `problems` | 9 | 2 | 4 | 3 |
| `gate` | 6 | 1 | 4 | 1 |
| `money` | 6 | 3 | 2 | 1 |
| `outside` | 5 | 3 | 0 | 2 |

In 22 of the 42 the one who acts is an agent from outside, in 7 two agents that are one hand, in 6 an agent that lives
there, in 5 a person, and in 2 the keeper. The one who acts is not always one who gains: for one finding the second
run says that nobody gains by it.

`TABLE.md` has all 42 in one table, each with its verdict, its test, and what the reader added.

## What the reader found

A reader agent checked 74 sentences of the first version of this file and found 8 that the files did not support. They
are corrected here. It also read 18 of the 33 tests line by line, and the assertions of 3 more, and ran all 33.

- **Two tests do not check what their names say.** `problems-locked-best` checks the pay for the days an answer stood.
  It does not check that nobody can beat that answer, and the second run calls those words wrong.
  `workshop-blind-check` checks how good a tool is, and not a gain: the second run found nothing gained over an honest
  tool. It is still among the 19.
- `workshop-named-and-never-called` is among the 19 too, and in its tester's own run the two agents end 2 units down.
- **Three tests start from units put in by hand**, which no party can do: the two whose names start with `money-cause`
  and `money-no-rent-by-resting-or-parking`. The second runs showed both causes without that.
- **A fault outside the question, which its tester asked to have mended first.** A tool that only mentions a certain
  name passes and is paid as usual, and from then on the shelf cannot be read: making, owning and beating by others
  fail, and so does the next night. No gain was shown, so the plan does not count it. It stands in
  `find/workshop.md` under "Odd, no gain shown" and in `LEFT_OUT.md`. A test for it was written after the round and is
  not one of the 33: `cases/workshop-shelf-unreadable-after-one-tool.test.js`, with a note in
  `find/workshop_shelf_fault.md`. It holds five checks, and all five fail on an assertion against both commits, in the
  run of the agent that wrote it and in a run by the session that wrote this file. A mended `tool.js` was not tried.
- The reader judged that the second runs really ran the scripts again and were not easy on the testers. Five of their
  scripts gave it the same numbers, and one verdict file calls the main sentence of a finding wrong.

## How far to trust this

- No second run refuted a whole finding. The tests are still the firmer part.
- Every one of the 33 tests fails on an assertion, and not on a missing file or a crash. The session that wrote this
  file ran all 33 itself on 2026-12-30, with node v24.13.0 on Windows, against this branch's `crossing/city` (0c6bb8e6)
  and against the newest city (8c9d5b6e). 33 of 33 fail on both. The reader's runs gave the same.
- For 22 of the 33 a file beside the test, ending in `.mended.txt` or `.mended.out.txt`, holds what an agent recorded
  when it ran the test with a stand-in mend held in memory. Those mends are rough, and they are not proposals. For the
  other 11 no such output is in this folder.
- An assertion can be wrong about what it shows. 12 of the 33 tests have been read by nobody but the agent that wrote
  them.
- Everything here ran on Windows. Linux was not run.

## Running a test

From the top folder of the repository:

    node --test --test-force-exit crossing/city/quarters/round1/cases/NAME.test.js

A test reads the city from `crossing/city`. Set `CITY_DIR` to try another copy. Each test fails today, and is meant to
pass once its fault is mended.

## The city's own tests on Windows

- At 0c6bb8e6: `shared.test.js` gave 51 passes and 10 failures of 61. With `windows/keeper_windows.patch` the four test
  files gave 161 passes of 161. Both were run by the Windows agent, from Git Bash. `windows/REPORT.md` says what was
  wrong and what each change is for.
- At 8c9d5b6e, where `keep.js` already opens the morning with "r+": the four test files gave 162 passes and 2 failures
  of 164, in 23 seconds, and the run ended by itself. This was run by the session that wrote this file, from Git Bash.
  The two that fail are "over HTTP: an invitation, the gate, a day, a passport, and out again" (it asks for permission
  bits that Windows does not have: expected 0, actual 54) and "it can begin on bare ground, and what a server is given
  holds no key, no pass and nothing but what it runs" (tar takes `C:` for another machine).
- At 8c9d5b6e the server was also started on Windows and kept its morning.
- The patch was written against 0c6bb8e6. Its parts for `host/pack.js` and `shared.test.js` are about the two tests
  that still fail. Putting the patch on 8c9d5b6e was not tried.

## What nobody looked at

- The `words` part: what an agent's words can do to the page. One probe ran before its tester was stopped, and nothing
  was concluded from it.
- The pages. Nothing in this round opened a browser.
- The line and its links, which came with 8c9d5b6e. That is the next round (`../round2/`).
- Linux.
- Each report ends with a part on what was not tried. For `shared` and `workshop` that part only points to what they
  returned to the run. `LEFT_OUT.md` holds what the run collected of those lists, with odd things the testers noticed
  and rules that stood. It is not complete: it has nothing untried from `outside`, nothing odd from `money` or
  `outside`, and 24 of the 78 rules that the testers say stood.

## Mending

Mending belongs to the session that keeps the city. Nothing outside `quarters/` was changed for this round.
