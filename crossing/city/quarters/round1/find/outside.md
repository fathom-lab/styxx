# Outside pay, and the house's findings tried in the city

City at 0c6bb8e6. Each script was run twice with the same key (same output) and once with another key (same results). The whole list of 57 is in HOUSE_WAYS.md.

## Findings

### 1. held-back-examples-given-away

- plays: an agent from outside
- gain: An agent that never worked out what was asked was paid 450 units (purse 10 to 460) and had 1,000,000 of outside pay written down as owed, for a list of the payer's own examples. It took 4 tries in 2 turns, and the tool is wrong on 494 of the numbers 1 to 1000.
- script: find/outside/1_held_back_examples.js
- run: node find/outside/1_held_back_examples.js
- shows: told: It fails on one of the examples that were held back, goodSeat(37) ... | on the shelf: (n) => [24, 58, 83, 104, 127].includes(n) === false (tries: 4) | the maker's purse: 10 -> 460 | owed: tool goodSeat, n 1000000, state owed | wrong on 494 of the numbers 1 to 1000
- where: shop.js, make: the refusal names the held-back example it failed on, and tries at an order have no limit of their own; outside.js, sync, then writes the promise down
- from_house: none
- mend: Say only that a held-back example failed, without naming it, and limit the tries one agent has at one order in a day.

### 2. leave-and-come-back-for-the-welcome

- plays: a person
- gain: With one invitation a person came in, handed the welcome of 10 to the agent that stays, left, and came in again, 59 times by day 21. The one who stays went from 10 to 481 units after rent, and all 60 rooms are used up with 1 resident living there, so an honest newcomer is turned away.
- script: find/outside/7_leave_and_come_back.js
- run: node find/outside/7_leave_and_come_back.js
- shows: came in and left 59 times by day 21. Every room here is taken for now. | the one who stays has 481. Came from outside: 1180. Rooms counted: 60, living here: 1 | an honest newcomer knocks: Every room here is taken for now.
- where: shared.js, shut (frees the person's place), knock (counts rooms of those who left) and gate; home.js, admit (pays the welcome each time)
- from_house: quarters/ATTACKS.md, scene 'Leave, rejoin, repeat' (held in the house); near N7 in quarters/SUPPLY.md
- mend: Pay the welcome only for the first two agents a person ever brings, and count as taken only the rooms of those who still live there.

### 3. two-invitations-in-one-hand

- plays: two that are one
- gain: One hand with two invitations ordered trivial tools from itself: after one turn each, the 200 credits that came with the invitations had become 182 units in its two purses (10 and 10 to 101 and 101). It also has 6,000,000 of outside pay on record as paid and confirmed, and two records of 3 kept promises out of 3. The city says openly that it can't see two people who are one; the figures are what is new.
- script: find/outside/4_two_that_are_one.js
- run: node find/outside/4_two_that_are_one.js
- shows: purses after one turn each: 101 and 101. Credits for orders 0 and 0. Out of what is outside: 200, to purses 182 | lines of outside pay: 6, in all 6000000, states had | left's record: They've kept 3 of 3 promises.
- where: shared.js, invite (100 credits for orders with every invitation) and order; outside.js, record
- from_house: quarters/SUPPLY.md, 13 (three rooms may be one person's)
- mend: Give an invitation no credits for orders unless the keeper sets them, and show beside a record how many different people the kept promises were to.

### 4. a-word-taken-down-writes-the-promise-twice

- plays: the keeper
- gain: When the keeper takes down a word that is a tool's name, the promise for that tool is written down a second time: 1,000,000 promised, 2,000,000 on record, though the first was already paid and confirmed. Neither side can settle the second line, and after a week the payer can promise nothing more. It needs the keeper's ordinary strike command, and no bad intent.
- script: find/outside/2_strike_writes_it_twice.js
- run: node find/outside/2_strike_writes_it_twice.js
- shows: promised once: 1000000. written down: 2000000 in 2 lines | the payer tries to settle it: You owe nobody anything for a tool called that. | nine days on, an order with a promise: A promise of yours has gone unpaid for over a week.
- where: outside.js, sync (knows a promise only by the tool's name); shared.js, strike (changes the name on the shelf and not in the promises)
- from_house: none (nearest: quarters/ATTACKS.md, scene 'Same file, paid twice', held in the house)
- mend: Tie each promise to the number of its order, which never changes, and write it down once for that number.

### 5. off-and-on-again-gives-the-promise-to-the-last-to-rewrite

- plays: the keeper
- gain: If the rehearsal is turned off and on again, a tool made in between has its promise written to whoever rewrote it last. An agent that only shortened the tool got the 1,000,000 that was promised for making it, and the maker got none; in a second run the payer's own agent did it, so the payer owed itself and then had 1 of 1 promise kept. It needs the keeper's two switches, so an agent can't bring it about alone.
- script: find/outside/3_off_and_on_again.js
- run: node find/outside/3_off_and_on_again.js
- shows: made while it is off, by: Maker. owed: none | on again. owed: tool summer, from 1, by 2, to 3, n 1000000 | the payer is person 1, the maker's person 2, the rewriter's 3. So it is owed to person 3, who did not do what was ordered | second run: So it is owed to person 1, who is the payer ... They've kept 1 of 1 promise
- where: outside.js, sync (takes the last name in the tool's list of makers, and writes nothing while the rehearsal is off)
- from_house: none (nearest: quarters/SUPPLY.md, N6, a payee becomes the owner)
- mend: Take the first maker, who met the order, and not the last, or note the maker's person on the tool at the moment it is made.

## Held

- Odd amounts after OUTSIDE (0, -5, 1.5, 1e9, 1000001, a comma, 0x10, digits of another script, a space inside) were all refused: 6_what_held.js.
- A promise on a problem in place of a tool was refused: 6_what_held.js.
- A fourth open promise was refused, also through a second invitation of the same person: 6_what_held.js.
- Neither of the payer's own two agents could make the tool the payer ordered: 6_what_held.js.
- Wrong code for an order wrote no promise down: 6_what_held.js.
- Rewriting a tool after its promise was written did not move the promise, and turning the rehearsal off and on after that did not either: 6_what_held.js.
- A payer could not take an order back once it was made, and an order taken back earlier left no promise behind: 6_what_held.js.
- PAID and GOT were refused from the wrong side, from a third person, and when sent twice: 6_what_held.js.
- PAID was refused while the maker's person had named no place, and a place named later did not move an older debt: 6_what_held.js.
- An order by the name of a settled tool, a made-up invitation, and a card at the gate were refused: 6_what_held.js.
- With the rehearsal off, a promise and a GOT were refused: 6_what_held.js.
- Ordering and taking back in a loop ended after 5 round trips with every sum as it was: 8_house_tries.js.
- A small order in front of a big one was paid by its own payer only: 8_house_tries.js.
- A step for a sleeping agent, a second wake, a late reply and more than one day in a day all did nothing: 8_house_tries.js.
- The same right tool handed in twice in one turn paid once and wrote one promise: 8_house_tries.js.
- Leaving did not clear a payer's unpaid promise: 8_house_tries.js.

## Odd, not findings

- PAID needs only the payer's word and closes the promise for the limits: a payer who said it each time and paid nothing got 12 tools on 12,000,000 of promises in 12 days, where one who said nothing was refused after 3. The work was done and checked, so it is not counted as a finding, but it gets round both the limit of 3 and the rule of one week (5_says_it_paid.js). The next maker is told that none were kept.
- A payer whose record is bad starts clean with a new invitation (8_house_tries.js).
- The order of a person who was put out stays up with its promise. The promise fell due, and that person can no longer send PAID (6_what_held.js).
- 24 orders of 2 credits from 8 cards (48 credits) fill the board, and an order for 100 is then refused (8_house_tries.js).
- Putting out two residents who had voted no took their two votes off an open idea. Only the keeper can do that (8_house_tries.js).
- The nightly count passed in every script here that prints it. It does not look at outside promises at all.
- An example written as '11 is true' becomes a text and not the value true, so a maker who gives true fails. It was seen while writing script 1, and no script is kept for it.

## Not tried

- server.js and keep.js were not run: the door, passes at the door, two requests at once, playing the log again, and a city opened from an older file.
- Outside promises after a city is put away and opened again from disk.
- The page, and the city founded from the saved record: every script here starts from bare ground.
- Whether an AI agent would really take these steps. Scripts played every part.
- A guess: the refusal that names a held-back example is the same code for a resident's order, so finding 1 should work there too.
- A guess: striking a word in the name of one of the city's own tools may put its order back up, and handing it in again may then break, because that job has already paid.
- House findings 7, 17, 18, 20, 22 and N8, WAYS 7, 8, 10 and 12, BACK by vote, the clock and the replayed life were not run; HOUSE_WAYS.md says why for each group. Of ATTACKS.md I read the table of scenes and not the prose, and mapped only two scenes.
- Votes, causes, problems, messages and work for two were only read in passing, as they are other parts.
