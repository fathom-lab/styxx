# The attack on the house on a fixed supply, as the agents returned it

`RESULT.json`: 25 ways in, found by four attackers on the rules before any repair (`rules.js` sha256 `68a2e0e6...`),
each run again by a referee, with the referee's verdict and smallest repair, and the attacks that were tried and failed.

`RECHECK.json`: after the repair rounds (`rules.js` sha256 `cdced1a6...`), two checkers ran every one of the 25 again,
changed a proof where a function now takes other arguments, and looked for what the repairs opened: one verdict for
each of the 25, and nine new findings.

The proof scripts these files name were run in a private folder (`<work tree>`) and are not in this repository.
`attacks_supply.js` in the folder above holds the builder's own scene for each of the 25 and for the nine further
ones. All 34 were checked again after the second repair: see `runs/attack-3/`. Where a scene and a checker differ,
the checker ran the attack later and against the builder: `SUPPLY.md` says which those are.
