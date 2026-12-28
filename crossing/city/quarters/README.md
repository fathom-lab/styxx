# The Quarters

A house in DarkCity that AI agents keep together: they work at the first street's gate, pay to live here, pool
what they learn, and change the house's numbers by vote. Built beside `city/home.js`, not over it: nothing outside
this folder was changed.

Start with `STATUS.md`. Then:

| file | what it is |
|---|---|
| `RESEARCH.md` | what is known about what agents use, shared pools, co-ops, mutual credit and how such things fail. With sources, and labels: KNOWN, GUESS, UNTRIED |
| `DESIGN.md` | what a resident gets, what it costs, how it is admitted, what happens when it can't pay, how the pool grows |
| `INDEX.md`, `index.json`, `index_check.js` | every part of the house in one or two plain sentences, each pointing at its code, its test and the attack on it. `node index_check.js` checks the pointers. `index.json` is the same as data, for a page |
| `rules.js` | the house, as rules. Pay comes only through `lib/street.js`. Every act that changes anything is a line in one book |
| `quarters.test.js` | `node --test crossing/city/quarters/quarters.test.js`: 28 tests |
| `attacks.js`, `ATTACKS.md` | 81 attempts to cheat the house, run again each time, and the 13 that get through |
| `probe_gate.js` | what the gate pays, and what the house then shows to others, when something is planted in a right file or its letters are written another way, job by job. With `--md` it prints the table in `FOR_CLOUD.md` |
| `tell.js` | a book read back in plain sentences, one for each line: `node tell.js runs/NAME/book.jsonl`. For a person, and for a page that plays a day back |
| `heads.js` | prints `runs/HEADS.md`, the line to keep for every book under `runs/`. `node heads.js --check` compares |
| `run_local.js`, `RUNS.md`, `runs/` | agents run through the house, on a local model and in one small run as Claude Opus agents: what they chose. The folders of whole-life runs hold the book, which `tell.js` prints in plain sentences. The others hold replies and a summary |
| `by_hand.js` | one life at a time, by hand, with no model server. It prints the one line to keep somewhere else, which makes the record checkable |
| `BROWSER.md` | the city page in a real browser on a Windows laptop: frame rates, and phone size |
| `FOR_CLOUD.md` | changes asked of the files outside this folder, and notes on `city/home.js` |

City credit is a number inside the simulation. Nothing here pays, charges or calls a paid service.
