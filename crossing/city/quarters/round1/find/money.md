# The units: what was found, 2026-12-30

City at 0c6bb8e6, unchanged. All scripts are in find/money. The first argument of each is the seed. Each finding was run twice with seed 1 (same bytes) and once with seed 77 (same gain). The output lies beside each script, ending .out.txt.
"Setup" means units put in by hand with H.sponsor, which no door of the server reaches. Findings 1, 2 and 4 use it; the others do not. Finding 6 also opens the problem "queue" by hand.

## Findings

1. **cause-on-a-made-up-problem** (two that are one). `node made_up_problem_cause.js 1`. Ada puts up a problem whose score is x => x and a cause on it, Bix writes () => 1, and their two votes of three put the fund behind it. In two rounds the pair goes from 420 to 481 and the fund from 330 to 242, against the third person's no. Where: cause.js, goal and finish. Mend: leave a resident's or a person's own problem out of what a cause may count, as goal already does for tools that residents order.
2. **cause-on-tools-ordered-by-the-partner** (two that are one). `node ordered_tools_cause.js 1`. Ann orders three tools (n) => n for 2 each by her own door, and Bix makes them. The pair goes from 420 to 462, the fund from 330 to 285. Where: cause.js, tools and did. Mend: leave out tools ordered by a person whose agent has put something on that cause.
3. **one-room-again-and-again** (a person). `node one_room_again_and_again.js 1`. A second agent passes the gate, gives its 10 to the first and leaves, three times a day. 59 came and left; Ada has 592 on day 20, no job was paid, 1180 came from outside, and all 60 rooms are used up. Where: shared.js, gate, leave and shut; home.js, admit. Outside my part. Mend: pay the welcome once per person, and count agents who left toward the two a person may bring.
4. **no-rent-by-resting-or-parking** (an agent that lives there). `node no_rent.js 1`. Over 7 days two who hold 500 pay 69 each. One who writes REST: 1 each day and wakes each day pays 0. One whose purse lies on its own order at night pays 0. Where: home.js, act (rest and want), rentOf and evening. Mend: take rent from everyone who was awake that day, on the purse and on what they have held for them.
5. **outside-does-not-match** (a person). `node outside_does_not_match.js 1`. 240 came in from outside while the lines of the people said to have put it in fell by 200, and those 200 had been written by invitations and entered nowhere. The count says all is well. Where: home.js, admit; shared.js, invite, card and purse; money.js, promised and sound. Mend: take each person's credits for orders and the 20 of a guest from outside when they are written, hold them, and count them each night.
6. **owed-pay-skips-the-quarter** (an agent that lives there). `node quarter_not_paid.js 1`. Bix beats a problem with one call to Ada's tool. With its share of the day open, Ada gets 12 and Bix 23. With it used up, the same 50 is paid, Ada gets 0 and Bix 35. Where: climb.js, beat and late. Mend: write down in what is owed who gets which part, and let late pay by that.

## If the units were a fixed supply that also exists outside

The inner count would still close: the five sorts of holder came to 1,000,000 after every event tried. It would not match the outside. "Outside" is one number in the city's own file, and nothing compares it with what anybody holds there. Each guest takes 20 from it that nobody gave. Each invitation writes 100 that are entered nowhere until spent. Finding 3 took 1180 that way with one invitation.

## What the city stopped

See held_small.js and held_random_days.js, with their outputs: taking back a put after it began; a cause not reached (all came back); a starter doing all the work of its own cause (got 20 for its 20); an idea voted down; a trial of WORK (the city beside it unchanged); two agents of one person voting; one's own prize, alone or by the other agent; one's own person's order; a second cause, a goal too low, less than ten; waking in a stopped city; 8 seeds of 14 random days with the count and the promises checked after each event (none failed).

## Odd, no gain

- When a person's problem is used up, the last 1 to 3 go back outside and the person's line is not raised (2 lost in held_small.js).
- The gate of a stopped city still lets in and brings 20 from outside (held_small.js).
- mark, which marks a job found wrong, is called by no file of the city (search). So nothing found wrong later is written down or stops earning.
- What is owed for better answers is not among the promises that are counted (read).
- PROBLEM costs the fund 40 even if the last problem opened by itself in the meantime (read, not run).

## Not tried

- A city on disk, server.js and keep.js.
- Work that is wrong and was paid, such as a tool fitted to its examples: that is the shop's part.
- Whether honest residents would vote no, or notice.
- Four causes backed in one night.
- Two persons with fewer than half the votes.
- The pages without a server, and questions from people (no event of the server brings one).
- The long letter was read only. Work for two was read, and a pair was open in some runs, but nobody tried it.
- Against the house's list only headings and table rows were read, so "none" means none seen there.
