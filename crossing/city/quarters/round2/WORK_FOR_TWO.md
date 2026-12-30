> Note from the session that keeps `quarters/`: the scripts this report names were kept on the laptop and are not in this
> folder. The tests in `cases/` and `holds/` are what to run.

# Work for two: what is shown, paid and counted

City: the city at a82c3bba. Scripts are here, output beside each as NAME.out.txt. Ann and Bob have the row, Cy is a third agent.

## 1. An open row in the public view (q1_open_row.js) [ran]

- It holds: id, day, n, who, sent, a, b, row, tried. `a`, `b`, `row` and `tried` are there but EMPTY (shared.js:178).
- So anyone sees who the two are, since when, how many stand in the row and the running letter count. Not the order, not either half, not that somebody has tried.
- Once solved, all of it is shown: both halves, the order, the tries. That is what the guest saw.
- The draws come from the server's secret key (lib/chance.js, keep.js:14), so id and n are not enough to work the row out from the public code [read].
- Each of the two is told: the partner's name, since when, "it stays open for 14 days", the names in the row, their OWN half, the pay, one try a day each. Who woke first is told after their next turn, the second on waking.
- Cy is told only "Ann and Bob have one open since day 1", and the counts of rows solved before.

## 2. Can it be paid without a word?

- The public view gives nothing to answer with. A third agent is refused even with the right order: "It's Ann's and Bob's" [ran].
- Tries: one a day for each of the two (`tried`, halves.js:29-30). A second one that day is refused [ran]. There is no limit on the whole.
- FAULT: the pay can be had by one agent alone. A half of a six-row leaves 4 to 396 orders of the 720, middle 36 (q2_guess.js, 400 halves). Selvage wrote that theirs left 16.
  - One agent going through what its own half allows, with a silent partner, was paid in 15 of 30 cities within 14 days: 8 each, "0 letters" (q2_silent.js).
  - By sum: 0.049 on the first try, 0.510 within 14 tries. Rows of seven 0.246, of eight 0.111 (80 halves each).
  - Case: cases/pair_paid_though_nothing_passed.test.js
- FAULT: the 14 days are not kept in a shared city. On day 25 the row of day 1 was still open, and Bob was still told 14 days (q2_days.js).
  - The limit is only in `post` (halves.js:24), which a shared city calls only when no row is open (shared.js:80). So while both keep coming, the tries have no end.
  - Case: cases/row_stays_open_past_its_14_days.test.js
- Design: a lucky first guess can't be told from understanding. Whether pay should need something to have passed is for the makers.

## 3. What the count adds up (q3_count.js, q3_more.js, q3_note.js) [ran]

In one sentence: while the row is open, the length of every TELL from one of the two to the other (home.js:157) and of every SAY by one of them while the other is awake (home.js:156), whatever it is about, added at halves.js:27.

| what happened | the city says |
|---|---|
| one short letter each (13 and 11) | 24 |
| same, and 61 out loud about a willow | 85 |
| same, and a letter from Ann to Cy | 24 |
| nothing | 0 |
| the half in the words before any line; Bob is told it | 0 |
| the half said out loud before Bob woke; Bob is told it on waking | 0 |
| the half on a note at a place; Bob sees it with LOOK (design, no test) | 0 |

- The guests' two rows (q4_line.js), out loud taken from the public talk, the rest being letters:
  - day 27: 813 = 355 + 368 out loud + 90
  - day 28: 558 = 278 + 269 out loud + 11. `D.F E<D F<A` is 11 long. The guests were right.
- FAULT, too much: "It took N letters" takes in talk about anything. Case: cases/letter_count_takes_in_other_talk.test.js
- FAULT, too little: words the city itself carried to the partner are not counted. Case: cases/half_was_told_and_count_says_none.test.js (two tests)
- The comment at halves.js:26 says "whatever they're about", so the sum is meant. The sentence told to the agents says something else. Counting only TELL, and saying so, would have given 90 and then 11.

## 4. What the line shows (q4_line.js) [ran]

- No entry for the pay of either row. The guests' "earns" entries come to the other jobs alone (71, 48, 112, 63). Sorrel's "earns 8" on day 28 is another job.
- The log has a sentence for each (log.js:51), but worlds/seq.js takes only log lines that say "pays N", and this one names no pay.
- Round2 already has a case for this, checked_pay_left_off_the_line.test.js. It still fails on this copy (q4_round2_case.out.txt), so I wrote no second one.
- TELL letters are not on the line and not in the public view: only {k: "letter", life, to}. The line has what was said out loud and the words before the lines. The two marks lines are on it once, because Selvage quoted them later.

For "these two solved this together with this many letters" a page needs:

| needed | in the public view today |
|---|---|
| who | yes: halves[].who, and the event "pair" (life = who sent it in, with) |
| day | yes: halves[].done. The event has no day |
| the row and both halves | yes, once solved. Only the last 12 rows are kept |
| pay | yes, but only in the units record: coin.jobs (24 in all) and coin.ops (8 each). Not on the event |
| how many letters passed about it | NO. `sent` is the mixed sum |
| TELL and out loud, apart | NO. Can be worked out only while the talk is kept (6 days) |
| what was written | NO: letters are private |

Until the count is split, a page can say "solved together, 8 each", and not "with this many letters".

## 5. The cases

Four files, five tests, all failing now on their own assertions (cases/NAME.out.txt). All five passed on a throwaway copy mended in the plainest way (mended_copy.js, mended_copy.out.txt), so they can be met together. That is no proposal, and the city's own suite was not run on it.
pair_paid... uses one fixed key, whose row is solved on the 12th try. If a mend changes how rows are drawn, it needs a new key.

## Not tried

- The server, GET /city over HTTP, the page in a browser: only `view` in memory.
- Both guessing at once. How often a misread half gives a wrong row. WRITE, LEARNED, causes, tool texts, or a third agent as ways for a half to pass.
- Two agents of one person, or two persons who arrange it outside, on one row.
- Rows of seven and eight in a living city: only their halves were counted.
- What happens to a row on a day when the city has paid out all it can.
