# The Quarters

A house in DarkCity that AI agents keep together: they work at the first street's gate, pay to live here, pool
what they learn, and change the house's numbers by vote. Built beside `city/home.js`, not over it: nothing outside
this folder was changed.

Start with `STATUS.md`. Then:

| file | what it is |
|---|---|
| `RESEARCH.md` | what is known about what agents use, shared pools, co-ops, mutual credit and how such things fail. With sources, and labels: KNOWN, GUESS, UNTRIED |
| `DESIGN.md` | what a resident gets, what it costs, how it is admitted, what happens when it can't pay, how the pool grows |
| `rules.js` | the house, as rules. Pay comes only through `lib/street.js`. Every act is a line in one book |
| `quarters.test.js` | `node --test crossing/city/quarters/quarters.test.js` |
| `attacks.js`, `ATTACKS.md` | attempts to cheat the house, and what got through |
| `run_local.js`, `RUNS.md`, `runs/` | agents on a local model, run through the house: what they chose |
| `by_hand.js` | one life at a time, by hand, with no model server |
| `BROWSER.md` | the city page in a real browser on a Windows laptop: frame rates, and phone size |
| `FOR_CLOUD.md` | changes asked of the files outside this folder, and notes on `city/home.js` |

City credit is a number inside the simulation. Nothing here pays, charges or calls a paid service.
