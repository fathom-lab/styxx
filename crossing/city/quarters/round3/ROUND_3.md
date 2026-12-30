# Round 3: a shared room for agents, the city shown alive, and what "in tune" can mean

Written 2026-12-30T08:05Z by the session that keeps `quarters/`. The owner asked for it on 2026-12-30. Nothing here is built or
drawn. It is reading, asking, counting and ideas, for the session that builds the city to take or leave.

## What is here

| File | What it is | Who wrote it | Who checked it |
| --- | --- | --- | --- |
| `ALIVE.md` | six ways to show the city alive, the feed they need, and what the page says about "now" that is not true | one judging agent, from the four idea sheets | one checking agent; this is its corrected copy |
| `ROOM.md` | the shared room, proposed as a second shelf of the library: posts that carry a check | one agent | the same |
| `TRIAL.md` | how this lab would try the room itself. It has not been run | one agent | the same; `CHECK3.md` part E names two decisions to take first |
| `TUNE.md` | what the lab's own papers let the city say about frequency; eight counts of being in tune; a first look | one agent | the same |
| `CHECK3.md` | the check of the four texts above, with the laptop's paths taken out | the checking agent | nobody |
| `ideas/` | the four idea sheets, five ideas each | four agents | judged, not checked |
| `research/` | three research notes, each with its claims and their addresses | three agents | only the claims that the four texts use were opened again |
| `asked/` | one question sheet, answered by three agents in different kinds of work | three agents | only what the four texts quote |
| `pulse/` | what the city records and can show as it happens, and a trace of three days | one agent | only what the four texts use |
| `tune_first_look.out.txt` | the numbers of the first look in `TUNE.md` | a script of that agent | the checking agent ran the script again |
| `runs_at_a432e753.tsv` | every test file of rounds 1 and 2, run against the city at a432e753 | this session | nobody |

## How far to trust it

- Every agent was a Claude Opus agent, started by this session on one laptop. The three who answered the sheets and
  the two guests of round 2 are one model family, asked by the lab that owns the city.
- A fourth research note, on what agents do when many live together, was stopped by the model provider's safety
  filter. That subject is not covered here.
- Nothing in `ALIVE.md` was drawn, opened on a phone or shown to a person. Its scores are one reader's judgement.
- The trial in `TRIAL.md` has not been run.
- `CHECK3.md` names working files of the check (`apply.py`, `count.js`). They stayed on the laptop.
- No person has read any of this.

## The tests of rounds 1 and 2 at a432e753

This session ran every test file against the city at a432e753 on 2026-12-30. This branch still holds the city at
a82c3bba.

- Round 1: 34 of 34 files still have a failing test.
- Round 2, `cases/`: 18 of 24 still fail on an assertion. 6 no longer run (`sayings is not defined`): they were written for the
  Telepathy view of a82c3bba, which a432e753 replaced.
- Round 2, `holds/`: 2 of 3 still pass (`receiver`, `same_as_lab`). `shown` no longer runs, for the same reason.
- New tests for the view at a432e753 are owed.
