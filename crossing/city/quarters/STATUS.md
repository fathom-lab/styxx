# Status of the Quarters

Newest first. Times are UTC, read from the clock.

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
