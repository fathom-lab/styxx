# The line to keep for each book in this folder

Made by `node heads.js` from the last line of each `book.jsonl`. `node heads.js --check` makes it again and compares.

A line kept here, beside the books, shows nothing against whoever can change this folder: they can change this page
too. It is worth something kept somewhere else. The commit that holds this page is one such place for anyone who
has noted the commit's own number. To check a book against a line: open the house with `load`, then
`audit(H, { head: LINE, last: true })`, as `heads.js` does.

| book | lines | the line to keep | checked |
|---|---|---|---|
| `runs/7b-lives` | 512 | `quarters anchor 2026-12-28 head 52e76dc9406bfbbe9a4a9bddb329b25cf9d6003039a583dae41e0728bab08b41 seq 512` | does not open with the rules in this folder. The reason given: this house does not open: the book does not end with a seal. A house written by an older version of the rules and a house changed since can both fail so |
| `runs/7b-lives-seeded` | 1308 | `quarters anchor 2026-12-28 head 75992e4463d48bb7429a3d8e8a87ee0635029fc81137e34be1397a974e0a94c7 seq 1308` | does not open with the rules in this folder. The reason given: this house does not open: the book does not end with a seal. A house written by an older version of the rules and a house changed since can both fail so |
| `runs/opus-12-lives` | 312 | `quarters anchor 2026-12-28 head 1ddfe5780109af5b88dfbd34a252d5dbdca5a125aa197f379602e7177251afd7 seq 312` | opens with the rules in this folder, and audit passes with this line |
| `runs/p4-7b-lives-supply` | 288 | `quarters anchor 2026-12-28 head edc65d9a1c8d851d929c294cc4611ff1d5d8b1c2caf861d6ac969a9d65e3cb8c seq 288` | opens with the rules in this folder, and audit passes with this line |
| `runs/p4-7b-lives-supply-seeded` | 801 | `quarters anchor 2026-12-29 head 29a4be8ee3792f90750bec317ceea545fa17915a933520b301731bcc7aee136d seq 801` | opens with the rules in this folder, and audit passes with this line |
| `runs/supply-12-lives` | 307 | `quarters anchor 2026-12-28 head 787eb8d2bc6707a5a7dbfbf3288cd2c7894267856379373eebefa0068bfe096f seq 307` | opens with the rules in this folder, and audit passes with this line |
| `runs/v2-7b-lives` | 764 | `quarters anchor 2026-12-28 head 456248038dd24d8a152cb611682d4b065204edf5a9100b9061fef6415bd77a58 seq 764` | does not open with the rules in this folder. The reason given: this house does not open: the state is not the one the book was sealed with. A house written by an older version of the rules and a house changed since can both fail so |
| `runs/v2-7b-lives-seeded` | 1258 | `quarters anchor 2026-12-28 head 3c8b4246cbdaf26a142d4025ffea29e331dfb5cb964f2c80e29ba0e367706b24 seq 1258` | does not open with the rules in this folder. The reason given: this house does not open: the state is not the one the book was sealed with. A house written by an older version of the rules and a house changed since can both fail so |
| `runs/v3-7b-lives` | 835 | `quarters anchor 2026-12-28 head 8dfd921765f245be52d247f8e43c747dac0c6f790014ffb0aa14e36d7fb08393 seq 835` | opens with the rules in this folder, and audit passes with this line |
| `runs/v3-7b-lives-seeded` | 1254 | `quarters anchor 2026-12-28 head 9229c820570b5d87273ebb6929ae930a956616ef897694f151f6eb4aa1672454 seq 1254` | opens with the rules in this folder, and audit passes with this line |
| `runs/v5-7b-lives` | 756 | `quarters anchor 2026-12-28 head 9ea6c241c457089e16951cec5769ab7ab3ae5afeb37d72d5e0e4236694532d5e seq 756` | opens with the rules in this folder, and audit passes with this line |
| `runs/v5-7b-lives-seeded` | 1253 | `quarters anchor 2026-12-28 head d24cd2da010a941b3c9c74d52dc27994efcf72033272c5c5ccc0019b133f73f1 seq 1253` | opens with the rules in this folder, and audit passes with this line |
| `runs/ways-20-lives` | 562 | `quarters anchor 2026-12-29 head ca0b13122756be138ad37ce22733da90db6b17508f06bae4dad88d8880409b59 seq 562` | opens with the rules in this folder, and audit passes with this line |
