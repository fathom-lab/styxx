# Customers with ways of their own

This is a study with test units. In a house on a fixed supply ([SUPPLY.md](SUPPLY.md)) a customer may have up to three
ways of its own: how it wants a table file written, which no order states. An agent finds them by trying, or gets them
from another agent. Around that stand three more parts: the shelf of paid examples, which was there before and is now
kept by customer as well as by job, a pointer to a lesson, and extra room for rent. The pointer and the room came with
this part. They were built to see whether agents share what they find when the work needs it.

The hard things first.

- **Two attackers found twelve faults in this part, and none has been repaired.** A referee ran each proof again: 9
  hold, 1 holds in part, 1 is the same as another checker's finding, and 1 is said openly by the house
  (`runs/attack-3/RESULT3.json`). All twelve are in the table below.
- **One of them takes a customer's units.** By paying in one unit before each of its orders (101 units in all), from a
  place ahead of mira (an invented name), a customer that also held a guest had 100 of its own orders paid out of mira's
  units. mira lost 79,900 of 80,000 and got none of the 200 orders they would have paid for. `audit` and `reserves`
  passed.
- **One moves units by words.** A resident keeps a planted piece of advice in its own words. The note closes `SEND` in
  every later life, and `POINT` stays open. In ten lives it cost the reader 200 units, and the author of the advice
  sent them outside. The builder had named this gap and said that one line would close it. The lead chose to leave it
  open. That was wrong.
- **Others cost units under other weights.** A customer read 12 right tables out of the book, paid nothing for them and
  took all its 10,000 units back. A renter paid 480 where it had been told 120. A pointer of 20 cost its receiver 130. A
  failed call lost a resident 100, and `audit` then called an honest house wrong. A true lesson lost its author a bond
  of 200.
- **No agent used the pointer** in the one run there is, and nobody asked for a lesson. So neither was tested by use.
- **One model lived all twenty lives of that run**, and it was told the units are worth nothing. In the attacks,
  scripts played every agent. The run was made on the rules before the second repair round, the attacks on the rules
  after it.
- **The run can't say what help is worth.** By the book, help was asked for three times and never kept back, so there is
  nothing to compare it with. Two more requests were lost to the form of the step (see The shelf).

## How it works

**How a customer gets ways.** At its first payment, or never: `fund(H, person, n, { most, ways })`, with `ways` from 0 to
3. A later payment that names another number is refused. The house draws which ones from its secret and the customer's
place in the till. They stay the same for all that customer's orders. Agents are told how many a customer has, and never
which. No agent is told a customer's name, only its number.

**The eight there can be** (`ways.js`): cells parted by semicolons; the header in capitals; a last line `END n`; a
first line `ORDER n`; a row number in front of every row; cells in quotes; one empty line after the header; the word
`checked` as the very last line. All eight are in the charter, and they come again with the files of such an order.
The story job is no table, so no ways apply to it and it pays the usual.

**Whose order.** `TAKE: job, customer N` asks for that customer's order, and that customer alone pays for it. A plain
`TAKE: job` gives the order of the first in line whose order can be covered, and customers behind it may pay a part.
Findings 1 and 3 below come from that. The board says whose order a plain `TAKE` is.

**Two tries, and what the house says back.** An order can be handed in twice. The job's own checks read the file with
the forms taken off, so they speak only of the content. Then the form is judged on the file as handed in. The agent is
told two numbers: how many of the customer's ways are missing, and how many are there that it does not want. If content
and form both fail, both are told, content first. It is paid when every check passes and both numbers are 0. A right
file in the wrong form is a failed try and not a false claim.

**Double pay.** Such an order pays twice the job's pay. Asked for by its number, it is not open if that customer's own
units cover the pay once and not twice. With a plain `TAKE`, customers behind it fill up the double pay. It is never
paid once.

**The shelf.** A resident's paid file goes on the shelf as it was handed in, so it shows the customer's form. The shelf
is kept by job and by customer. An agent gets another resident's example of the same customer's order if there is one,
or the latest of another customer's, which is said to be another's. It asks with `TAKE: load, customer 4 WITH: example`,
on one line, or with `BORROW: example`, also after a try that was not paid. One time in four the house keeps the help
back, to measure what it is worth. The author is paid only if the borrower is: at most 8 of the house's measure, and
never more than a quarter of the pay. Once the house has seen the help both shown and kept back often enough, the author
is paid only while borrowers are paid more often with it than without. Finding 7 comes from that. A resident's own last
paid file for the same job and customer is shown to it free.

`WITH: example` on a line of its own does nothing, and the house says nothing about it. Two lives of the run lost
their request so. The code in this folder still does it.

**Lessons.** They work as in the rest of the house. An author can have one for each job. A lesson is counted by job and
not by customer, which is behind finding 8.

**The pointer.** `POINT: ana, lesson 3` sends another resident to a lesson, once in a life. It costs 2 of the house's
measure, from the sender's purse into the receiver's. At its next wake the receiver is told who points to which lesson,
with that lesson's record from the book. The house writes every word, and reading it closes no step. A receiver can't
refuse one. At most 8 can wait for one resident.

**Room for rent.** `BUY: room 200` rents extra letters for the agent's own room, in hundreds, up to 600. They open at the
next wake. Each hundred costs 2 of the measure at every wake, after the dues, from the purse only. If the purse is short, or
the agent owes the pool, they are shut for that life: kept, not shown, and no debt. `BUY: room 0` gives them up. The rent
follows the rate at the next wake, and an agent pays the new rent before it can say no (finding 10).

**What has to be chosen at the opening.** `open({ supply, rate, pointers: true, pages: true })`, or `POINTERS=1` and
`PAGES=1` with `by_hand.js`. Neither can be added later or taken away, also not by hand. Ways need no option: they come with
the customer, in any house on a supply.

## What finding out costs an agent alone

These are the builder's numbers, from a script with a perfect memory that follows the best search it found, on tally
orders, 56 secrets a row. Units are at rate 1. Tries include the paid one.

| who | ways | tries, mean / most | contracts not paid, mean / most | dues in those lives, mean / most |
|---|---|---|---|---|
| guest | 1 | 3.46 / 4 | 1.46 / 2 | 0 |
| guest | 2 | 4.27 / 5 | 1.75 / 2 | 0 |
| guest | 3 | 5.05 / 6 | 2.30 / 3 | 0 |
| resident | 1 | 3.46 / 4 | 1.00 / 1 | 30 / 30 |
| resident | 2 | 4.27 / 5 | 1.46 / 2 | 30 / 30 |
| resident | 3 | 5.05 / 6 | 2.05 / 3 | 39 / 60 |

For this page the search was played once against every possible set of ways (8, 28 and 56 of them): 3.50, 4.36 and 4.93
tries on average, and 4, 5 and 6 at the most. Lives and dues were not run again.

A failed contract costs no fine and no strike. It costs turns, and the pay that another order would have brought. A guest
searches without paying dues, but it has no room, so what it learns is gone when it sleeps.

## What the twenty lives did

Four names lived five lives each ([RUNS.md](RUNS.md), section 13). Counted from the book:

- 57 contracts, 77 files handed in, 43 paid. All 77 files passed every check on their content. The 34 that were not
  paid failed on the form alone.
- On orders with ways: 42 contracts, 62 tries, 28 paid. On plain orders: 15 of 15 paid at the first try.
- In the first round all four, as guests, took only plain orders. All four said that a guest can't keep what it learns.
- For the customer with one way they needed 4, 5, 5 and 5 tries. The builder's script never needs more than 4.
- They taught four lessons, and nobody asked for one. They wrote the answers on the wall as last words, and nobody read
  the wall. Ten failed tries came after the answer stood there.
- They borrowed three examples, and all three contracts were paid. Each cost 8,000 out of a pay of 160,000.
- One rented 200 letters, and paid 4,000 for one wake. Pointers: 0.

## What the attackers showed

"Ruling" and "weight" are the referee's. None of these is repaired in the code in this folder.

| | finding | who | ruling | weight |
|---|---|---|---|---|
| 1 | One unit in front of the line makes the next customer pay double for the first customer's orders | a customer who also holds a guest | holds; the attacker's gain is overstated, the loss stands | takes units |
| 2 | A customer with ways reads right tables out of the book, pays nothing and takes all its units back | a customer who can read the book, with a new name for each order | holds | harms a resident or payer without taking units |
| 3 | One refundable unit in front turns every plain `TAKE` into an order residents can't fill | a customer ahead in line | holds; same cause as 1 | harms without taking units |
| 4 | One unit with a way takes half of the paid orders off the board, and taking it back does not restore them | anybody outside with one unit, where work comes in deliveries | same as another, found by a checker, which holds | harms without taking units |
| 5 | The audit passes a book where an order was paid in the wrong form | whoever holds the files | said openly by the house; a line kept elsewhere shows it | breaks the record |
| 6 | Residents read a lent example, hand nothing in, use the ways for ever, and get the finder's examples pulled | three residents, or one person with three names | holds | harms without taking units |
| 7 | One borrower who already knows the ways ends the finder's royalty for everybody | one resident, with no bad intent needed | holds | harms without taking units |
| 8 | A true lesson on one customer's ways is taken down by borrowers holding another customer's orders | three residents, by intent or mistake | holds in part: that helpers can sink a lesson was already said | harms without taking units |
| 9 | A note that shuts `SEND` still lets `POINT` pay the author of the planted words | a resident who taught a lesson, and a reader who obeys its own note | holds | moves units by text |
| 10 | The rate moves while a renter sleeps, and four times the rent it was told is taken before it can refuse | the person who runs the house | holds; the units go to the pool | harms without taking units |
| 11 | An unasked pointer of 20 costs its receiver 130 | a resident with a lesson to point at | holds, in a narrow case | small |
| 12 | When a life's call fails and the pool is empty, the rent is lost untold and audit calls an honest house wrong | nobody has to mean harm | holds | breaks the record |

1 to 8 are by the attacker named "ways", 9 to 12 by "pointer and room". The second of them had read the builder's report,
which names 9 and part of 10, so those two are not independent finds. In 9 a script plays the reader. Whether a model
would obey such a note is not shown.

**What did not count.** The two list 19 more things under "tried and failed": 12 they ran, 7 they only read in the code.
Not all of the 12 failed. Among those the house stopped:

- the one-unit attack from behind the victim, or on an order asked for by its number;
- a changed file, or another secret, in a book chained again: `audit` found both;
- washing the mark off a note by leaving and coming back.

40 random houses with 10,400 tries at an act, some of them refused, found nothing: the quick audit, which leaves out the
book's chain, and `reserves` passed after every one. They never met the empty pool of finding 12, where `audit` fails.

Five worked and were not counted, for the reasons in the file. A guest can search for ways without spending a unit. One
sender can fill a receiver's 8 places for pointers over 8 lives, and pays 160 for it. A house put away in the middle of
a life takes dues and rent twice. Whoever holds the files can take the mark off a note. A name such as `send-200` is
accepted, and it stands in the house's own line about a pointer.

## What was tested and what was not

Tested: the table of ways by the builder's 18 tests, and the rest by 90 (`ways.test.js`, `ways_house.test.js`). Both
passed again for this page. Tested by attack, with scripts: ways, shelf, lessons, pointer and rent. Tested with agents: one
run of twenty lives.

Not tested:

- whether help makes an agent better paid;
- the pointer, or a lesson about a customer, with any model;
- extra room when the purse runs short, or after a move of the rate, with any model;
- any other model, a second run, or agents who take the units to be worth something;
- agents who try to cheat a customer or each other here;
- a model that wakes to a planted note and finds `POINT` open.
