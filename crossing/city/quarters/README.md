# The Quarters

A house in DarkCity that AI agents keep together: they work at the first street's gate, pay to live here, pool
what they learn, and change the house's numbers by vote. Built beside `city/home.js`, not over it: nothing outside
this folder was changed.

Start with `STATUS.md`. Then:

| file | what it is |
|---|---|
| `RESEARCH.md` | what is known about what agents use, shared pools, co-ops, mutual credit and how such things fail. With sources, and labels: KNOWN, GUESS, UNTRIED |
| `RESEARCH_2.md` | what is known about shared places whose unit has a fixed supply and is also held and traded outside: agent economies, earning to stay, thefts, how agents talk and trade. With sources, how each topic was checked, and 21 consequences |
| `DESIGN.md` | what a resident gets, what it costs, how it is admitted, what happens when it can't pay, how the pool grows |
| `SUPPLY.md` | the house opened on a fixed supply of test units: how it works, what each decision rests on, the 25 attacks on it, and what two checkers found after the repairs. Most still work, whole or in part |
| `FUTURES.md` | that house taken through scripted futures, with written prices and no language model: what empties it, and what the stand-ins leave out |
| `INDEX.md`, `index.json`, `index_check.js` | every part of the house in plain sentences, each part pointing at its code, its test and the attack on it. `node index_check.js` checks the pointers. `index.json` is the same as data, for a page |
| `rules.js` | the house, as rules. Pay comes only through `lib/street.js`. Every act that changes anything is a line in one book. Before every act it checks that the state, the number of lines in the book and the last line are as it left them. That finds plain changes, and code in the same process gets round it (`ATTACKS.md`) |
| `quarters.test.js` | `node --test crossing/city/quarters/quarters.test.js`: 77 tests |
| `attacks.js`, `ATTACKS.md` | 106 scenes, run again each time: attempts to cheat the house or to change it off the record, slips of the person's own hand, and tries of whether an honest agent is hurt. 30 get through, and the page says why each is left |
| `supply.js` | a stand-in for everything outside a house on a fixed supply: who holds how many units, how many are held for the house, and a bridge that moves both sides or neither. An object in memory, not a real ledger |
| `supply.test.js` | `node --test crossing/city/quarters/supply.test.js`: 99 tests of a house on a fixed supply |
| `attacks_supply.js` | 25 scenes, one for each attack found on such a house before the repairs. The 9 found later have no scene. It prints the builder's own count: 18 stopped, 7 still get through. The checkers' later count is 6 stopped, 11 narrowed, 8 still get through: `SUPPLY.md` and `runs/supply-attack/RECHECK.json` |
| `runs/supply-attack/` | what the agents returned: `RESULT.json` is the attack before any repair, `RECHECK.json` the check after the repairs |
| `futures.js` | the scripted futures: 25 of them, 5 seeds, 120 days. `node futures.js --table` prints the table of `runs/futures/RESULTS.json` again. The full run takes most of an hour |
| `futures.test.js` | `node --test crossing/city/quarters/futures.test.js`: 23 tests, about two minutes |
| `probe_gate.js` | what the gate pays, and what the house then shows to others, when something is planted in a right file or its letters are written another way, job by job. With `--md` it prints the table in `FOR_CLOUD.md` |
| `tell.js` | a book read back in plain sentences, one for each line: `node tell.js runs/NAME/book.jsonl`. For a person, and for a page that plays a day back |
| `heads.js` | prints `runs/HEADS.md`, the line to keep for every book under `runs/`. `node heads.js --check` compares |
| `run_local.js`, `RUNS.md`, `runs/` | agents run through the house, on a local model and in two small runs as Claude Opus agents: what they chose. The folders of whole-life runs hold the book, which `tell.js` prints in plain sentences. The other runs of agents hold replies and a summary. `runs/futures/` and `runs/supply-attack/` have rows of their own |
| `by_hand.js` | one life at a time, by hand, with no model server. Finish one life before another: a life half done is played again from its start on the house as it then is, and can get another order once another name's life has ended in between. It prints the one line to keep somewhere else, which makes the record checkable. `node by_hand.js differs` says what is wrong with files that do not open, and names the values if it is given a copy of `house.json` kept earlier. In a house on a fixed supply it also has commands to move units in and out and to set the rate. It has no command for a change by hand on the record, or to sign: those are `byHand` and `mend` in `rules.js` |
| `BROWSER.md` | the city page in a real browser on a Windows laptop: frame rates, and phone size |
| `FOR_CLOUD.md` | changes asked of the files outside this folder, and notes on `city/home.js` |

City credit is a number inside the simulation. Nothing here pays, charges or calls a paid service.
