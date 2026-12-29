# The attack round after the second repair

RESULT3.json is what six agents returned, word for word, on `rules.js` with sha256 `22f3e16720228f2c1a300f8aa91e7c116db823b6a3404ada07a5e202b966b6b2`.

- `recheckers`: two checkers ran each of the 34 earlier findings again (the 25 of `runs/supply-attack/RESULT.json` and the 9 further ones of `RECHECK.json`, here N1 to N9). They split them, so no finding was checked twice. Their verdicts: 12 stopped, 13 narrowed, 9 still get through. They also reported 8 findings of their own (`new_findings`).
- `attackers`: three attackers tried the part added last (customers with ways of their own, the shelf kept by customer, the pointer, room for rent) and the second repair itself. Each lists what it found and what it tried that failed. The answer form had room for 8 findings each, and two of the three filled it, so there may be more than they list.
- `referee`: one referee ran every proof of those findings again: 28 findings, 20 by the attackers and 8 by the checkers, of which 21 hold, 2 hold in part, 4 are the same as another, 1 is said openly by the house, and 0 do not hold.

Folder paths in the file were shortened to `<work tree>`; nothing else was changed. The proof scripts the paths name were not published: each finding gives what its script did and what it printed.
