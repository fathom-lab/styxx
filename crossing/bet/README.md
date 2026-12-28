# Does the city make styxx better? A first small test

The biggest bet in the plan is that what the city learns from being attacked makes styxx better on real work. Two halves, both exploratory.

**On plain prose: no.** 200 accusations the diff gate made in August and September on real pull requests, already judged by a panel (`rules_on_prose.js`, committed before it was run). The street's rules can only withdraw an accusation. They withdrew 114 of 161 wrong ones and also 27 of 39 right ones, so an accusation that survives is right 20% of the time, where it was 20% before. No better than keeping them at random.

**On declared claims: yes.** An AI agent that knew only the README's example wrote honest ```` ```styxx ```` blocks for 40 real changes in this repository. styxx could not read a good part of them (`CHANGELOG.md, README.md`, `1 file`, `corpus(), main()`). The street had met the same forms. Its rules were put in front of styxx's reader (`read_declared.py`), committed, and tried on 40 other changes declared by a second agent:

| set 2, made after the rules were fixed | as styxx ships | with the street's rules |
|---|---|---|
| honest claims left unread | 20 | 6 |
| honest claims called false | 2 | 0 |
| honest claims found true | 121 | 136 |
| planted false claims caught | 87 of 136 | 89 of 150 |

The two honest claims called false are a fault in styxx as it ships: `adds_symbol: DEP_ID` is a constant, the reader looks only for functions and classes, and the claim comes out CONTRADICTED. Most planted claims that are not caught are about file paths, which styxx leaves unjudged on purpose.

Nothing in the package uses any of this yet. Limits: one repository, two runs of one model, small changes, and rules written by somebody who knew the failures.
