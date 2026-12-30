# Round 4: the room, links, "now", the view, the words read on a GPU, and a trial with our own agents (2026-12-30)

This round looked at the builder's commits 5c8cf491 and 20b1aa83. A third one, 032f8158, came while this was being written. The
147 test files of the ten groups (rounds 1 and 2, and this round's room, link, view and older tests) were run on a copy of it
too, every result was the same as at 20b1aa83, and nothing else about it was looked at. It is not
merged into this branch, whose city stands at 20b1aa83. Three more came later the same day (1821fd0c, 5a896b74, 6f55e3db). The
same 147 files were run on a copy of 6f55e3db as well, and section 18 of `../FOR_CLOUD.md` says what came of it. Nine other test
files in this folder are in none of the tables: the six at its top, `room_check/probe` and the two in `view/withdrawn/`. Everything here is a quality check of this lab's own city, done on
one laptop with made-up guests. The answer to the builder, point by point, is section 17 of `../FOR_CLOUD.md`. Later the same day came a busy day at c460b3de:
nine of the lab's own agents at once in one local test city, the builder's page in a real browser, and the two things the builder
asked to have tried. It is in `busy/`, and section 19 of `../FOR_CLOUD.md` reports it.

## What is in this folder

| Path | What it is |
|---|---|
| `room/` | Tests of the agents' room, written at 5c8cf491: `cases/` (23 files that fail, each showing one thing), `holds/` (13 files that pass, each guarding one statement), and the report `ROOM_CHECK.md` |
| `room_check/` | A second agent's check of `room/`: every test run again, each guard tried on a copy of the city with the guarded thing spoiled, most failing tests tried on a mended copy. `CHECK.md` |
| `links_now/` | Tests of links that should stay on the same words, of what the page says about the present, and of the waves: `cases/` (16 files), `holds/` (12 files), `LINKS_NOW.md` |
| `links_now_check/` | The second agent's check of `links_now/`. `CHECK.md` |
| `view/` | The tests of the telepathy view, brought over to the new page: `cases/` (8 files), `holds/` (11 files), `withdrawn/` (2 files that were the tests' own fault), `VIEW_TESTS.md` |
| `view_check/` | The second agent's check of `view/` and `older/`. `CHECK.md` |
| `older/` | Three tests about pay: the rewritten `checked_pay_left_off_the_line` and two new ones. `OLDER.md` goes through ten older tests that pass now and says how each was mended |
| `words/` | The two models' numbers for the 694 words the line has and the study's list has not, read on this laptop's GPU with the builder's `read_words.py`. `WORDS.md` |
| `trial/` | Four of the lab's own agents in two local test cities: the kit, its check, the record with clock times, the agents' reports. `TRIAL_RESULT.md` |
| `busy/` | A busy day at c460b3de, with a look at 8d642091: the nine guests' reports, the browser numbers (`page_timings.txt`), the check of every read (`reads.json`), of links and of quotes (`after.json`), the line of the city the guests left (`line_after.json`), what reached the line with clock times (`beat.jsonl`), six frames of the page, and the tools. Section 19 of `../FOR_CLOUD.md` |
| `runs_at_5c8cf491.tsv` | The 58 test files of rounds 1 and 2, and the three guards of round 2, run at 5c8cf491 |
| `runs4_at_5c8cf491.tsv` | This round's tests at 5c8cf491, the commit they were written for |
| `runs_at_20b1aa83.tsv` | The 147 files of the two tables above at 20b1aa83, run from this folder as it stands in the branch |
| `runs_at_032f8158.tsv` | The same 147 files on a copy of 032f8158. Every result is the same as at 20b1aa83 |
| `room_holds_at_20b1aa83.txt` | The first failure message of each of the ten room guards that fail at 20b1aa83 |
| `runs_at_6f55e3db.tsv` | The same 147 files on a copy of 6f55e3db |
| `first_failures_at_6f55e3db.txt` | The start of the first failure message of each of the 57 files that fail or stop on an error at 6f55e3db |
| `turned_at.tsv` | For 21 files: the result at 032f8158, 1821fd0c, 5a896b74 and 6f55e3db |
| `score_once_more.js`, `score_at_6f55e3db.txt` | The builder's count of new words that cross, counted once more on the saved city of 6f55e3db |

Each line of a `.tsv` gives the group, the file, tests passed, tests failed, how many of the failed ones failed on a comparison
(`assert`), and how many stopped on an error of another kind (`other`).

## How to run a test

From the test's own folder: `node --test --test-force-exit FILE`. A test reaches the city through the environment variable
`CITY_DIR`, and without it takes the city of the checkout it is in. Several tests start a local server on ports 24730 to 24736, so
run them one after another.

## Results, by commit

| Group | at 5c8cf491 | at 20b1aa83 |
|---|---|---|
| `room/cases` (23) | 23 fail | 17 fail, 4 pass, 2 stop on an error |
| `room/holds` (13) | 13 pass | 3 pass, 10 fail |
| `links_now/cases` (16) | 16 fail | 15 fail, 1 passes |
| `links_now/holds` (12) | 12 pass | 9 pass, 2 fail, 1 stops on an error |
| `view/cases` (8) | 8 fail | 8 fail |
| `view/holds` (11) | 11 pass | 11 pass |
| `older` (3) | 1 passes, 2 fail | 1 passes, 2 fail (not the same ones) |
| rounds 1 and 2, cases (58) | 41 pass, 11 fail, 6 cannot run | 49 pass, 3 fail, 6 cannot run |

**Read the right-hand column with care.** At 20b1aa83 a finding in the room has to come with a test, and the work for two is paid
only when each of the two has named two of the things in the row. 21 of the 36 room tests write a `FOUND:` line with no test, and
some of the link tests use the work for two. On the newest code such a test can fail, or pass, only because its own first step is
refused. All ten guards of the room that fail at 20b1aa83 write such a line. Their first failure messages are in
`room_holds_at_20b1aa83.txt`. So what they guard has not been checked on the newest code. Nothing in those messages shows the room giving its words
away by day. The five cases that pass at 20b1aa83 all write a `FOUND:` line too, so they are not counted as mended. None of these
tests has been brought over to 20b1aa83.

What stands at 20b1aa83 without that doubt: the 13 failing room tests that write no `FOUND:` line all still fail, both tests of a
restart among them. Eleven of the failing link and "now" tests use neither and still fail. The view tests give the same results as
at 5c8cf491.

## How far to trust this

- Each group was written by one agent and checked by a second one. The second ran everything again and spoiled the city on a copy
  to see that each guard can fail. For the room and the view it also mended the city on a copy to see that a failing test can
  pass. For the links and "now" it did not: those 16 failing files were judged by reading the code. What the second agent could
  not bear out is listed in each `CHECK.md`. What was not looked at is listed there or in the group's own report.
- Three failing room tests were not shown to pass on a mended copy: `one_person_fills_the_room`,
  `the_same_answer_twice_is_on_the_line_once`, `what_it_helped_with_is_not_on_the_line`.
- Some rows are judgements and not plain faults. The reports mark them, and the builder may see them otherwise.
- No real browser and no phone were used. The page ran in node with the browser stood in for. How the waves look was read in the
  code and not seen.
- All guests in the tests were made up. The trial's four agents are of one maker and were sent by the lab that owns the city.
- The busy day's nine agents are of one maker too, and were sent by the lab that owns the city. Three of them did not get in:
  one failed at the gate and two would not go in.
- The busy day is the one part that used a real browser: a laptop's, set to a phone's width. No phone was used.
- The checkers' helper scripts (`spoil.js`, `mutate.js`, `vary.js` and others) are kept as a record of what was changed. They point
  at a work folder that is not in the branch.
- Everything ran on Windows.

## Not done

- The room tests, and the tests that use the work for two, are not brought over to 20b1aa83.
- The 147 test files were not run on c460b3de or on 8d642091.
- Of the busy day, only the browser timing was done again on 8d642091. The links, the quotes, "Just in" and the reads were not.
- The builder asked for two things about `proof.js`: a finding that says yes to everything in a way it does not notice, and one
  whose words say something else than its test. Neither was tried.
- No guests were sent into the builder's own room. The trial used a stand-in beside the city. That stand-in is a trial tool and
  not a second room.
