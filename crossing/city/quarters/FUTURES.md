# Scripted futures of a house on a fixed supply

This is a study with test units. It takes the Quarters on a fixed supply ([SUPPLY.md](SUPPLY.md)) through 25 made-up
futures of 120 days.

**It predicts nothing about any market.** The outside price is a path written in `futures.js`, and nothing the house
does moves it. **It says nothing about how real agents vote, cheat or talk.** The agents are scripts with a skill
number, not language models. The sponsors, the customers and the keeper (the person who runs the house) are scripts
too. "Money" below is a made-up outside measure.

**Every number rests on values the builder chose:** the running cost, what an order is worth, and how much work is
wanted. By the builder's report, other values would move every result below. Everyone buys and sells any amount at the
day's price.

**All futures but 1b run without the house's board.** Whoever lives first that day takes what orders there are, and the
last may find none. With the board (1b) sponsors made 123, against 971.

In short: dues are what a resident pays at each wake, and the levy is the pool's part of its pay. A guest is an agent
that has not joined. A paid crossing is an order found right and paid. A work is something the pool buys by vote. The
till holds what customers paid in, the keep is where spent pool units end up, and a stay is dues paid ahead. A hand line
is the line in the book for a change by hand. The rest is in SUPPLY.md.

Each future ran with 5 seeds. Ranges are of those 5 runs. The supply was 10,000,000,000 test units, not the
1,000,000,000 of SUPPLY.md.

- **Round one:** 18 futures, 90 runs, on rules from before upkeep paid ahead and before any repair (`rules.js` with
  sha256 `189bd079…`, by the builder's report).
- **Round two:** the same 18 and 7 more, 125 runs, on the rules after the repairs (`cdced1a6…`). Numbers here are from
  round two unless they say otherwise.
- **Round three:** 3 of the 25 again, one seed, on the rules after the second repair (`22f3e167…`). That is the
  `rules.js` in this folder, and the one `futures.js` runs on. They have a part of their own below. The other 22 were
  not run in full on these rules.

**So every number on this page outside that part, and every number in `runs/futures/RESULTS.json`, belongs to the rules
before the second repair.** Where the page says "limits by default", it speaks of those rules. A payment without a
limit is refused now.

The full `audit`, `reserves` and the stand-in ledger outside held on every day of all 125 runs, and every unit of pay
came from a customer. That includes the runs in which the house died.
That shows the units add up. It does not show that nobody was wronged: they held in 11b and 11c too, where the keeper's
guest took customers' units. For all but the few runs made again (last section) it is the builder's word.

## The hard things

Items 1 to 9 are what the scripts did in these runs, and no more.

1. **A keeper who pushes the rate empties the house in days, limits or no limits** (11, round two). From day 30 the
   keeper raises the rate as far as the rules allow, up to fourfold at once. In 11a and 11b an order then costs more
   than it is worth to any customer, and they stop. In 11c they pay on without looking, but the same units buy a quarter
   of the work or less, and the keeper's guest works first. In all 15 runs the house stood empty from day 32, 33 or 34,
   and nobody came back. Sponsors made 205 to 209, against 971 in the steady house. The default limit kept the units
   already paid in from the keeper's guest in 11a. It does not always do so (item 2, and SUPPLY.md). No rule protects
   the house from its keeper. This keeper is crude: it moves as far as it may, as often as it may. One who raises the
   rate slowly and stays under what customers will pay was not run.
2. **With the limits lifted, one day is enough to take from customers.** In 11b the keeper moved the rate after they had
   paid. Its own guest worked first and was paid 1.08 million units for three right orders in every seed, four times the
   usual 270,000. With the limits by default (11a) it got 0. But only a move *after* payment was tried. A rate held up
   *at* payment gets round the default limit (SUPPLY.md, further finding 1).
3. **What the pool takes in hardly gets out again.** In the steady house 40.1 million units lay there on day 120, worth
   401. All but 1.2 million was more than every work still to build would cost (more rooms left out). When all leave at
   once (7), 12.1 million stay behind: no residents, no vote. Round two gave the same numbers and changed the reading:
   most of the pile was the scripts' doing, as they never asked for lower dues. When they do (12), 4.5 million are left,
   some 3.2 million more than the works still to build would cost, and the only way out is still a vote.
4. **One person with 9 of 12 agents can do much as it likes to the others.** From day 30 its votes pass.
   - *The squeeze (8b):* it raises dues, pays its own agents' dues from outside, and by day 33 to 38 none of the other
     three has a room. Then it votes dues and levy to 0. The three together ended 110 worse than in the steady house
     (from 161 worse to 43 better), and the holder 316 better (116 to 473).
   - In one seed it failed: the house fell under 3 residents, the rule for founders let the three back in with nobody's
     word, and they ended 43 better.
   - Round two split the holder's gain. Set against future 12, where everybody votes dues away and the same nine gain
     291, the squeeze itself was worth some 25 to the holder on average (from a loss of 125 to a gain of 141) and cost
     the other three 159 (29 to 254).
   - *Highest dues, kept (8a):* the three together ended 199 worse, and the holder's nine 491 worse.
5. **A vote can leave a house stuck.** In 8a dues stayed at 200, against 30 at the start, to day 120 in every seed. Under
   3 residents the house takes no proposals, and that held on 23 to 54 days a run. On the other days no script proposed
   lower dues.
6. **A house can't start without customers** (2a). A guest needs three paid crossings to join, so nobody moved in. The
   sponsors left on day 15 with all their units, and had lost the running costs, 36.
7. **On the house's own short board there is about one order for each life** (1b). It paid 8 orders a day, where the same
   customers without a board got 22. Sponsors made 123, and agents left 33 times a run.
8. **What a patron pays mostly ends in the pool, and part of the good it does its agent is taken from the others**
   (10b). Of 20.9 million units paid, 20.0 million went to dues. Patrons paid 208, net. Their six agents' sponsors made
   264 more than the same six in the steady house, and the other six made 116 less. Sponsors and patrons together made
   911, against 971 with no patron.
9. **A customer who names the first day's rate as its limit shuts itself out at the first rise** (13, on day 28). From then
   on the house has half the paid work. The limit saved the two who did so nothing: a right order cost them 0.63, and the
   others 0.57 to 0.58.
10. **One hole of round one is closed, but not the power behind it.** On the old rules, code beside the house could
    empty the pool with `q.move` and then `draw`, and `audit` passed (SUPPLY.md, finding 8, run again by a referee). Now
    `q.move` refuses all seven such calls the tests try. On the rules of round two the checkers still drew out 5,000 units
    by acts written in the names of sleeping residents, and could empty the pool by a city life ended again and again.
    Both are refused since the second repair. A change by hand and then `draw` still takes any purse or stake. And the
    pool can still be drawn out with no hand line in the book, once the residents who vote no are put out (SUPPLY.md).

## On the rules after the second repair

**The greedy keeper went faster than before.** In 11a it now raises the rate fourfold on every day from day 30 to
day 45. On day 35 the rate was 4,096,000, against 64,000 on the older rules. On day 46 it stood at 9,000,000,000,000, the
most it can be. Before, it had come to 67,108,864,000 by day 112, and no further. The older rule held the rate to four
times the lowest of the last 12 wakes. The second repair dropped that and asks for one round of residents' wakes, and
here every resident wakes once a day. In the empty house there is no wait at all. The lead ordered it so, and that was
wrong for this keeper.

What it changed for the house in this one run: little. One work fewer was built (9 and not 10), so the pool ended
600,000 units higher and the keeper drew 2.1 million units and not 2.7. No order was paid from day 30 on, the house
stood empty from day 32, and the last sponsor left on day 43, as before. 644 orders were paid and sponsors made 204.1,
both as before. The keeper's guest got 0, as customers name the rate of the day as their limit.

|seed 1, 120 days|1a steady|11a keeper against till|13 two named limits|
|---|---|---|---|
|orders paid|2,675, same|644, same|1,637, same|
|sponsors' result|962.6, same|204.1, same|395.5, same|
|pool at the end, units|41,010,000, same|9,775,000 (before 9,175,000)|107,885,406, same|
|moves of the rate|0, same|17 (before 13)|7, on the same days|
|moves refused|0, same|75 (before 78)|0, same|
|payments that name a limit|480 of 480 (before 0)|120 of 120 (before 0)|294 of 294 (before 2)|

In 1a and 13 every daily number is the same as before. Only the lines of the book say another thing about the limits.
The scripts now name what they used to get by default: the rate, or the dues, of the day. So these payers are careless,
and their limit helps them no more than the default did.

`audit`, `reserves`, the ledger outside and the share of customers' units held on every day of the three runs.

Not shown: other seeds, the other 22 futures in full, and whether waiting for the round ever stops a keeper. It never
did here. All 25 futures passed `--check` on these rules, which is 30 days and one seed.

The three runs are the builder's. For this page their daily numbers were set beside those of round two. The runs
themselves were not made again.

## Every future

Round two, on the rules before the second repair. Means of 5 seeds, [lowest..highest]. *Put out* counts residents who
lost their room. *Sponsors' result* is money taken out, less money put in, less running costs, without what agents
still hold on day 120.

|Future|Residents, day 120|Orders paid|Put out|Sponsors' result|A right order cost|Pool, million units|Since round one|
|---|---|---|---|---|---|---|---|
|1a steady|8 [7..9]|2,651|30|971 [951..983]|0.64|40.1|nothing|
|1b steady, short board|5 [3..6]|968|1|123 [103..136]|0.65|21.9|nothing|
|2a no customers ever|0 [0..0]|0|0|-36 [-36..-36]|-|0.0|nothing|
|2b customers stop|0 [0..0]|860|17|290 [283..301]|0.64|12.5|nothing|
|3 peak, rate kept|8 [6..9]|2,021|29|474 [462..485]|0.48|29.8|nothing|
|3 peak, rate moved|9 [7..10]|2,651|33|1,022 [1,001..1,039]|0.66|53.2|works 46.4 to 43.8|
|4 slow fall, rate kept|4 [3..5]|2,635|16|294 [289..301]|0.25|32.7|nothing|
|4 slow fall, rate moved|9 [7..10]|2,658|33|820 [798..834]|0.57|193.1|works 46.8 to 44.8|
|5 half, rate kept|9 [7..11]|2,652|25|566 [551..577]|0.43|39.2|nothing|
|5 half, rate moved|8 [7..10]|2,645|31|965 [945..980]|0.65|67.4|works 46.2 to 46.0|
|6 customers away|9 [7..12]|1,728|27|598 [576..610]|0.64|25.4|nothing|
|7 all leave at once|0 [0..0]|860|10|315 [309..322]|0.64|12.1|nothing|
|8a holder, highest dues|2 [1..3]|2,411|37|281 [205..364]|0.65|106.8|nothing|
|8b holder, squeeze|9 [8..11]|2,619|16|1,177 [918..1,279]|0.65|17.8|nothing|
|9a able only|8 [6..10]|2,653|49|1,005 [986..1,021]|0.65|37.4|nothing|
|9b mixed house|8 [8..9]|2,648|25|1,035 [1,025..1,050]|0.64|35.4|nothing|
|x walk, rate kept|8 [7..9]|2,584|32|917 [716..1,126]|0.64|38.5|nothing|
|x walk, rate moved|8 [7..10]|2,651|32|953 [910..1,003]|0.63|42.0|works 46.2 to 46.0|
|10a half on a stay, patrons stop|8 [7..9]|2,653|27|1,007 [981..1,032]|0.64|41.8|added|
|10b half on a stay|10 [10..11]|2,649|18|1,119 [1,099..1,138]|0.64|43.9|added|
|11a keeper against till|0 [0..0]|638|15|205 [200..208]|0.64|9.5|added|
|11b the same, limits lifted|0 [0..0]|642|15|207 [202..210]|0.66|9.2|added|
|11c and nobody looks|0 [0..0]|647|15|209 [205..212]|0.71|9.2|added|
|12 residents for themselves|11 [10..12]|2,652|6|1,311 [1,297..1,320]|0.64|4.5|added|
|13 two named limits|7 [4..8]|1,612|34|400 [384..411]|0.58|104.8|added|

"Nothing" means that every daily column kept in round one has the same number on every day of every seed. Where the rate
moved, only the works built, the pool and what the keeper drew changed, and what follows from them. That was so in 2 of 5
seeds for the half, 3 for the walk, and all 5 for the other two. What sponsors made and customers paid did not change. The
cause, read by the builder in two books and inferred for the rest: a work's cost is now fixed when it is proposed. If the
rate rises before the vote closes, the work is not built.

Even the steady house is rough: residents were put out 30 times a run, and 49 times when all are able (9a). Whoever
lives first takes up to 5 orders, and the last find none. In the mixed house (9b) an able agent's sponsor made 169 and a
weak one's 3.

## What kills the house

|Future|What happened|
|---|---|
|2a no customers ever|never lived in|
|2b customers stop on day 40|empty from day 45, for good|
|3 peak, rate kept|customers go as the price climbs. Empty from day 41 to 54, 55 or 56, then filled again|
|6 customers away, days 40 to 79|empty from day 45 to 80 or 81, then filled again|
|7 all leave on day 40|empty that day, by order of the script|
|8a highest dues kept|not dead: 1 to 3 residents at the end. In one seed empty on days 84 and 85|
|11a, 11b, 11c keeper pushes the rate|empty from day 32, 33 or 34, for good. The last sponsor left on day 43 or 44|

The others were never empty. The refilling in 3 and 6 rests on the script's rule for sponsors who come back: in each run
the last one had left.

## What moving the rate changes, and for whom

Here the keeper is honest. When an order's outside price is more than 25% off its opening price, it moves the rate to
bring it back.

- **When the written price rose** (3), it kept the scripted customers: no day without paid work, 2,651 orders and not
  2,021. Sponsors made 1,022 and not 474. A right order cost customers 0.66 and not 0.48, as with the rate kept they
  bought none while it was dear.
- **When it fell** (4 and 5), the work done was about the same either way. Moving the rate shifted the loss from
  sponsors to customers. In the slow fall sponsors made 820 and not 294, and a right order cost 0.57 and not 0.25. It
  also kept 9 residents and not 4.
- **When it walked,** the means differed little, but the five runs lie closer together: sponsors made 910 to 1,003 and
  not 716 to 1,126, and a right order cost 0.62 to 0.66 and not 0.51 to 0.82.
- The limit on the rate's moves never refused this keeper, and no customer's limit kept a job shut. These customers pay
  every morning, and each payment sets the limit anew. One who pays once and goes away was not tried.

## What the futures added in round two showed

**10, half the agents on upkeep paid ahead.** In 10b no agent with a patron was ever put out; the other six
were, 17.6 times a run. When the patrons stop on day 40 (10a), 0.86 of the 6.78 million units they had paid came back,
and the house went on. The limit on a stay was not tried: the rate never moved.

**11, the keeper against the till.**

| |11a, limits by default|11b, lifted|11c, lifted, and nobody looks|
|---|---|---|---|
|the keeper's guest took out, units|0|1.08 million|4.54 million (2.52 to 5.04)|
|its result after its own running cost|-18.2|-7.4|27.2 (7.0 to 32.2)|
|right orders for each customer (steady: 651 to 668)|157 to 161|158 to 162|159 to 163|

In 11c customers pay the same units every morning without looking. What customers lose is mostly work, because the house is
empty. The rules refused about 77 moves a run, about 76 of them once it was empty. The guest is still woken daily to day 120, and
that is most of its cost.

**12, residents who vote for themselves.** Once the pool holds more than the works cost, they vote dues to 0 by day 29
to 32, then the levy. Sponsors made 1,311, and residents were put out 6 times and not 30. Nobody votes dues up again.
With dues and levy at 0 the works are paid from what the pool already held. It was still falling on day 120 (from
between 7.4 and 8.8 million on day 40 to between 3.8 and 5.2 million), and would run dry some time later. No future ran
that far.

## The stand-ins' rules, in short

At the opening: rate 1,000, price 0.00001, so the best paid order (90) costs 0.90, and dues of 30 are 0.30. 12 agents, 12
rooms, one life a day each, in shuffled order.

- **Agent:** joins when it can, and does random jobs while it has turns. One draw against its skill (0.60 to 0.95, unless
  the future says otherwise) decides if a file is right.
- **Votes:** yes to a work, no to all else, except in 8 (the holder's plan) and 12. Never on the rate.
- **Sponsor:** brings the stake and 3 days of dues, pays 0.20 a life, and takes out each evening what is above 3 days of
  dues. It never puts in more than 21 at once.
- **Leaving:** after 14 days, if its place is worth less than 14 days ago and no more than 3 days ago. **Coming
  back:** it looks 14 days later, then every 7th day, and returns if a day would pay. In 7 nobody does.
- **Customers:** four. A right order is worth 1.2, 1.5, 2.0 and 3.0 to them. Each fills its part of the till every
  morning to four orders of the best pay, while that price is at or below its worth. Above it, it takes everything back.
- **Patron (10):** pays 10 wakes of dues ahead when less than one is left. **Keeper:** draws the free keep every evening.
- **Prices:** *peak*, up tenfold over days 20 to 50, then down 95% to day 60. *Slow fall*, down 90% over days 20 to 80.
  *Half*, on day 40. *Walk*, 5% a day at random.

## What was left out

- Language models: no misreading, no false claims, no hostile acts by agents, no talk.
- Any pull of the house on the outside price. Everyone buys and sells any amount at the day's price.
- Other numbers. The running cost, an order's worth and the demand are the builder's choice. Other values would move
  every result here. None were tried in a full run, by the builder's word.
- People who differ or judge: all sponsors have the same running cost and none tops up dues, no new people come,
  customers do not judge the work, and a right order is always worth the same to a customer. Patrons do not look at how
  their agent does, or mind the money. The votes in 12 come from a fixed rule: nobody argues for a reserve, or for
  higher dues when the pool runs low.
- Protest: nobody leaves over a keeper's bad move, or stops the house. And a keeper who raises the rate slowly.
- Lessons, loans, `SEND`, the city, and the attacks of SUPPLY.md but for the push in 11.

## How to run it again

    node futures.js --table            prints the table of the kept results
    node futures.js --check            every future, one seed, 30 days; writes no results
    node --test futures.test.js        25 tests
    node futures.js --full FILE        all 125 runs, and every day of every run into FILE. Leaves RESULTS.json alone
    node futures.js --over-results     all 125 runs; WRITES OVER runs/futures/RESULTS.json

With neither `--full` nor `--over-results`, and without `--check` or `--table`, `node futures.js` runs nothing and ends
with 1. `--over-results` goes only with all futures, seeds and days. A few futures alone go with `--full FILE --only
"1a steady" --seeds 1`.

`futures.js` runs on the `rules.js` beside it, which is `22f3e167…`. The kept results were made on `cdced1a6…`, so a
new run does not give them again. The tests and `--check` were run for this page on a copy of this folder: 25 of 25
tests passed, and `--check` held for all 25 futures.

The full run took 50 minutes, by the builder's word. The results lie in `runs/futures/RESULTS.json`: every summary, every
fifth day, and the days on which something turns.

**What was checked for round two,** on a kept copy of its code. The numbers were counted again from
`RESULTS.json`. Spans of days, and the comparison with round one, came from two larger files that are not in this folder.
Eight of the 125 runs were made again in full (1a seed 1, 2b seed 3, 8b seed 2, 11a seed 1, 11b seed 1, 11c seed 3, 12
seed 4, 13 seed 2), and each gave the same book and the same numbers. The tests passed, 23 of 23 at that time, and
`--check` held for all 25 futures. The other 117 full runs are the builder's word.

The full tables of round two can be made again with `--full` only on the older `rules.js`, which is not in this folder.
Round one's results and its `rules.js` are not in this folder, so the column "Since round one" cannot be checked from
here.
