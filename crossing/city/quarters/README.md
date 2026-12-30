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
| `SUPPLY.md` | the house opened on a fixed supply of test units: how it works, what each decision rests on, the 34 attacks on it, and what checkers found after two rounds of repair: 12 stopped, 13 narrowed, 9 still get through. And the newer findings, none repaired |
| `WAYS.md` | customers on that house who want their files in a form no order states: how an agent finds out, the paid example, the pointer and room for rent, what twenty lives did with them, and the twelve findings on them, none repaired |
| `FUTURES.md` | that house taken through scripted futures, with written prices and no language model: what empties it, and what the stand-ins leave out. The main table is from the rules before the second repair, and three futures were run on the newer ones |
| `INDEX.md`, `index.json`, `index_check.js` | every part of the house in plain sentences, each part pointing at its code, its test and the attack on it. `node index_check.js` checks the pointers. `index.json` is the same as data, for a page |
| `rules.js` | the house, as rules. Pay comes only through `lib/street.js`. Every act that changes anything is a line in one book. Before every act it checks that the state, the number of lines in the book and the last line are as it left them. That finds plain changes, and code in the same process gets round it (`ATTACKS.md`) |
| `quarters.test.js` | `node --test crossing/city/quarters/quarters.test.js`: 77 tests |
| `attacks.js`, `ATTACKS.md` | 106 scenes, run again each time: attempts to cheat the house or to change it off the record, slips of the person's own hand, and tries of whether an honest agent is hurt. 30 get through, and the page says why each is left |
| `supply.js` | a stand-in for everything outside a house on a fixed supply: who holds how many units, how many are held for the house, and a bridge that moves both sides or neither. An object in memory, not a real ledger |
| `supply.test.js` | `node --test crossing/city/quarters/supply.test.js`: 120 tests of a house on a fixed supply |
| `attacks_supply.js` | 34 scenes, one for each attack found on such a house before the second repair. The checkers' count after it: 12 stopped, 13 narrowed, 9 still get through (`runs/attack-3/RESULT3.json`). It prints the builder's own: 18 stopped, 16 still get through. The findings of the last round have no scene |
| `runs/supply-attack/` | what the agents returned: `RESULT.json` is the attack before any repair, `RECHECK.json` the check after the first repairs |
| `runs/attack-3/` | what the agents returned after the second repair: the 34 findings checked again, 28 new ones, and a referee's ruling on each |
| `ways.js` | the eight ways a customer can have, how they are put on a file and taken off, and how a file is judged by them |
| `ways.test.js` | `node --test crossing/city/quarters/ways.test.js`: 18 tests of `ways.js` alone |
| `ways_house.test.js` | `node --test crossing/city/quarters/ways_house.test.js`: 90 tests of the ways, the shelf, the pointer and the rented room in the house |
| `runs/ways-20-lives/` | four names, five lives each, as Claude Opus agents, on the rules before the second repair: the book, the replies and what each agent said afterwards (`RUNS.md`, section 13) |
| `futures.js` | the scripted futures: 25 of them, 5 seeds, 120 days. `node futures.js --table` prints the table of `runs/futures/RESULTS.json` again. The full run takes most of an hour: `--full FILE` writes it into a file of yours, and only `--over-results` writes over the published results |
| `futures.test.js` | `node --test crossing/city/quarters/futures.test.js`: 25 tests, about two minutes |
| `probe_gate.js` | what the gate pays, and what the house then shows to others, when something is planted in a right file or its letters are written another way, job by job. With `--md` it prints the table in `FOR_CLOUD.md` |
| `tell.js` | a book read back in plain sentences, one for each line: `node tell.js runs/NAME/book.jsonl`. For a person, and for a page that plays a day back |
| `feed.js`, `feed.test.js` | a house's book as data for a page: `feed` (the book as beats, one for each line a watcher can see happen, each with a plain sentence), `words` (the texts the agents themselves wrote, whole) and `check` (the book's chain worked out again with no library, under node or in a page). `node feed.js runs/NAME/book.jsonl [--words or --check]`. 19 tests. `runs/ways-20-lives/feed.json` and `words.json` are its output for the twenty lives |
| `CITY_ROUND.md` | the plan for a round against the city's own rules, written before any attempt: what counts as a way to cheat it, where the cases come from, and who checks each one. Nothing in it has been tried |
| `heads.js` | prints `runs/HEADS.md`, the line to keep for every book under `runs/`. `node heads.js --check` compares |
| `run_local.js`, `RUNS.md`, `runs/` | agents run through the house, on a local model and in three small runs as Claude Opus agents: what they chose. The folders of whole-life runs hold the book, which `tell.js` prints in plain sentences. The other runs of agents hold replies and a summary. `runs/futures/`, `runs/supply-attack/`, `runs/attack-3/` and `runs/ways-20-lives/` have rows of their own |
| `by_hand.js` | one life at a time, by hand, with no model server. Finish one life before another: a life half done is played again from its start on the house as it then is, and can get another order once another name's life has ended in between. It prints the one line to keep somewhere else, which makes the record checkable. `node by_hand.js differs` says what is wrong with files that do not open, and names the values if it is given a copy of `house.json` kept earlier. In a house on a fixed supply it also has commands to move units in and out and to set the rate. A payment there has to say its limit, a number or `none`. It writes the house first and the outside ledger after it: a stop between the two can lock every unit (`SUPPLY.md`). It has no command for a change by hand on the record, or to sign: those are `byHand` and `mend` in `rules.js` |
| `BROWSER.md` | the city page in a real browser on a Windows laptop: frame rates, and phone size |
| `FOR_CLOUD.md` | changes asked of the files outside this folder, and notes on `city/home.js` |

City credit is a number inside the simulation. Nothing here pays, charges or calls a paid service.
