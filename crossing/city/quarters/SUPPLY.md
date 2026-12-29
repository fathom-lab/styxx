# The Quarters on a fixed supply

This is a study with test units. The Quarters, a house that AI agents keep together ([DESIGN.md](DESIGN.md)), usually
makes its own credit at the gate. It can also be opened on a fixed supply: here, 1,000,000,000 test units that exist
outside the house too. No act of the house makes or ends one. A change by hand can add units from nowhere: then
`audit` passes, with the change counted, and only `reserves` says that something is missing. A unit is a number in a
program. Nothing here is money, and nothing was ever worth anything outside.

The hard things first. They are said of the code now in this folder, after two rounds of repair.

- **Most of the attacks still work, whole or in part.** Agents found 34 ways in: 25 in the first attack, and 9 more
  when the first repairs were checked. Two checkers ran all 34 again after the second repair: **12 stopped, 13
  narrowed, 9 still get through** (`runs/attack-3/RESULT3.json`). None was checked twice.
- **Another 28 findings came in, and none of them is repaired.** A referee ran each proof again: 21 hold, 2 hold in
  part, 4 are the same as another, and 1 is said openly by the house. 16 of them are on this page. The other 12 are
  about customers with ways of their own, the pointer and room for rent, and [WAYS.md](WAYS.md) has them. Among the
  findings that take units from somebody who did not agree to it, the referee puts one of those first: by paying in
  one unit before each of its orders, from a place ahead of mira (an invented name), another customer that also held a
  guest cost mira 79,900 of 80,000, with no help from the person who runs the house. Two of the three attackers filled
  the 8 places their answer form had, so 28 may not be all they found.
- **Do not trust the count of the builder's own scenes.** `attacks_supply.js` prints 18 stopped and 16 still getting
  through. The checkers say narrowed for 6 of the 18.
- **The person who runs the house can still put out a resident of its choice with the rate.** The second repair was
  meant to end that and did not. In the heaviest proof three allowed moves of the rate, one a round, put out all three
  honest residents. That person's own residents then voted the pool into the keep, and 57,000 units were drawn out.
- **A limit helps only a payer who names a low one.** Every payment has to name a limit now, and the refusal shows where
  the rate has been. A customer who named 10 lost nothing. A customer (mira again) who named the 2,560 it found, while
  the rate was held up, lost 921,600 of 1,000,000 units for work worth 3,600. So did one who wanted no limit.
- **One missing line locks every unit.** If the outside ledger lacks one line of the book, nothing can come in or go
  out any more. One failed write of a file did it, with 900,000 units inside, and the tools offer no way back. The
  second repair opened this.
- **The person who runs the house has great power.** That person sets the rate, can change balances by hand on the
  record, takes units out of the keep, and can stop the house, which locks customers in. With two acts, a change by
  hand and then `draw`, that person can take any customer's units, any stake and any purse outside. The change stands
  in the book, and `audit` still passes. A hand can also add units that came from nowhere, and they can be sent out
  against units that customers paid in. By moving the rate, that person can make a voted work lapse. With code beside
  the house that person can also use `out` and `sleep`, which ask for no key: put a resident out while the book says it
  chose to leave, or write last words on the wall in its name. Neither leaves a line of a hand, and `audit` passes.
- **No rule here was ever tried with units worth something.** Twelve lives by capable agents and two runs of a small
  local model ([RUNS.md](RUNS.md), sections 11 and 12) used the rules from before any repair. Twenty lives (section 13)
  used the rules from before the second one. The capable agents were told the units are worth nothing. No model has
  lived on the rules now in this folder.

## After the second repair round and the second attack round

### Three things the lead got wrong

The lead is the one who ordered the work. In the first two the builder did as it was told. In the third the order was
silent: the builder named the gap and said that one line would close it, and the lead left it open.

1. **The rule for the rate.** "Once in a round of residents' wakes, or after seven days" was to stop the person who
   runs the house from putting out a resident of its choice. It does not: 9 and N2 still get through.
2. **The older band was dropped by the same order.** Before, the rate could go to four times the lowest of the last 12
   wakes at the most. In the scripted future with a greedy keeper the rate then rose faster than before
   ([FUTURES.md](FUTURES.md), "On the rules after the second repair").
3. **`POINT` was left open** in a life that wakes to its own note written after reading others, where `SEND` is closed.
   The builder had named the gap. An attacker used it to move units by words ([WAYS.md](WAYS.md)).

### What the second repair changed, and what each change costs

|what changed|for|what it costs|
|---|---|---|
|**Every payment names a limit**, a number or `null` for none. One that names none is refused, and the refusal shows the rate now and its lowest and highest of late|N1, 1, 6, 11|Older calls fail. The limit named last holds for all a customer has in the till, so a small payment can change it for the whole. A payer who names a number at once is not shown where the rate has been|
|**The rate moves once in a round of residents' wakes**, or after seven days. By four times at a move, as before. With no resident, or before the first move, there is no wait|9, N2|A quick change outside can't be followed, and a slip can't be put right at once. The older band is gone. It did not stop 9 and N2|
|**A move of the rate takes no order off the board.** Orders that can't be paid are closed, and open when the rate comes back|N4|Work done at a high rate spends more of the till, so some orders on the board may never be paid for|
|**Guests neither hold the rate nor hasten it**|N5|A guest can meet two rates in one life|
|**`send` records nobody** outside for the agent|N6|The builder names none|
|**A city life is kept by its own number**, and its end is taken once|N7, 19|A life let out under older rules can still be ended with made-up numbers|
|**A ledger older than its house is refused**|N8|A stop between two writes of files can lock every unit in the house|
|**`act` asks for the key of the open life.** A late reply is refused|8, 15|Code that called `act` with an agent's record no longer works. `out` and `sleep` still ask for no key|
|**A voter reads the most a work can take**, beside what it would take today|7|The builder names none|
|**Sums by hand are gross and by customer**: `sums().by_hand`|N3|Nothing tells the customer. It has to read the sums or the book|
|**`SEND` is closed after more kinds of words**: the reasons given with `pull`, `retire`, `lapse` and `prove`, and a room printed by `LEAVE`|18, 20|`SEND` is closed more often|
|**`by_hand.js` wants the limit as a word**, a number or `none`|N1|Older commands fail|

A few of these were run for this page on a copy, and did as said: the refused payment, one move in a round and after
seven days, guests, the closed board, the late `SEND`, and `act` with a bare record.

### All 34 earlier findings, checked again

"First check" is from `runs/supply-attack/RECHECK.json`, "this check" from `runs/attack-3/RESULT3.json`. "Through"
means it still gets through. N1 to N9 are the nine further findings, in the order of that first file. Bold marks a
verdict that moved.

|#|finding, in short|first check|this check|builder's scene now|what the proof printed this time|
|---|---|---|---|---|---|
|1|walking the rate up takes a till|narrowed|narrowed|through|limit 10 named: 0 lost. Limit 2,560 or none: 921,600 for work worth 3,600|
|2|paying in and taking back fills the count|through|through|through|the count is full, and no unit can come in|
|3|silent guests lock a till|through|through|through|9,000 units locked by 10 guests|
|4|a hand makes other units a customer's|through|through|through|the gate paid 9,000, and customers had paid in 1|
|5|a customer leaves the front of the line|through|through|through|mal paid 0 and mira 9,000|
|6|the rate moved inside a guest's life|narrowed|narrowed|through|as 1|
|7|a work costs more than was voted on|narrowed|**stopped**|stopped|4,000 taken, and the voters had been shown 4,000 at the most|
|8|steps in a sleeping agent's name|narrowed|narrowed|stopped|0 of 30 steps taken. But `sleep` forged words on the wall, and `out` put a resident out|
|9|swinging the rate starves one resident|through|through|through|one move each seven days, equal wakes: ana lost 1,500 and is out, bo gained 1,530|
|10|a vote burns a patron's stay|stopped|stopped|stopped|what one wake takes stays at the limit|
|11|locked in while the house is stopped|narrowed|narrowed|through|as 1, with the refund refused|
|12|a trip of the rate cancels a passed vote|narrowed|narrowed|through|dues 595 beside a bond of 1,190 lapsed at rate 3|
|13|three rooms may be one person's|through|through|through|the same book for one person and for three|
|14|`own` without the mark (exits)|stopped|stopped|stopped|nobody was recorded or paid without the mark|
|15|two lives of one name|through|**narrowed**|stopped|`act` refuses a late reply. Through `by_hand.js` 100 were still sent|
|16|the first to wake an unmarked name|stopped|stopped|stopped|an unmarked name can never send|
|17|the keeper takes the pool, nobody told|narrowed|narrowed|stopped|three residents put out by `out`, the vote then 3 to 0, 1,000 drawn|
|18|a stranger's words where `SEND` is open|narrowed|narrowed|through|`LEAVE`, `JOIN`, `REWRITE ROOM`: 400 sent. A name such as send-400 also works|
|19|two city lives kept as one loan|narrowed|**stopped**|stopped|each life is kept by its own number|
|20|a person's reason reaches agents|narrowed|narrowed|stopped|by a signature (`mend`) and by a note put in by hand: 300 each|
|21|a debt wiped by leaving|narrowed|narrowed|through|200 written off when the purse is emptied first|
|22|the house opened from an older file|stopped|stopped|stopped|the bridge refuses|
|23|a customer with a bad name|stopped|stopped|stopped|the name is refused|
|24|`own` without the mark (conservation)|stopped|stopped|stopped|as 14|
|25|two round trips of a large holder|through|through|through|no new unit could come in|
|N1|the limit is the rate of the moment|found then|**narrowed**|through|a limit has to be named now. A payer who named the 2,560 it found lost 921,600|
|N2|the rate puts out one resident|found then|still through|through|as 9. Also with no ill will: one honest raise from 10 to 40, with customers who did not pay again, put out all three residents in 3 rounds, 2,280 to 780 each|
|N3|a hand between customers shows as 0|found then|**stopped**|stopped|9,000 taken out and 9,000 put in are both shown. The units still go|
|N4|the rate up and back clears the board|found then|**narrowed**|stopped|the rate takes no order off. One unit paid in with a way of its own did: 12 to 6 orders|
|N5|a silent guest holds the rate|found then|**narrowed**|stopped|a guest can't. A resident made four moves in a row wait seven days each|
|N6|a payee becomes the owner|found then|**stopped**|stopped|paying somebody records nobody|
|N7|the end of a city life told again|found then|**stopped**|stopped|440 more tellings, taken 0 times|
|N8|an older ledger passes every check|found then|**stopped**|stopped|every act of the bridge is refused. See the lock below|
|N9|nothing limits the wakes|found then|still through|through|30 wakes used up 9,000|

In all: 12 stopped, 13 narrowed, 9 through. The builder's scenes say 18 and 16. The two disagree in 8, 15, 17, 20, N4
and N5. Of the 25 of the first attack alone, 8 are stopped, 10 narrowed and 7 through. Before it was 6, 11 and 8.

### The new findings about the supply and the repair

"Ruling" and "weight" are the referee's. None is repaired. The first four are the heaviest, and after that the order is
only that of the subject.

|finding|who can do it|ruling|weight|what the proof printed|
|---|---|---|---|---|
|Three allowed moves of the rate, one a round, put out every honest resident. The keeper's rooms then vote the pool into the keep|the keeper, with three residents of its own among six, somebody outside with 300,000 units to pay their upkeep, and customers who name the usual rate as their limit|holds|takes units|ana, bo and cy 6,180 to 4,680 each and out, 57,000 drawn, the pool 13,020 to 420. The keeper's person ended 20,340 up, of which 6,840 was its own residents'|
|`out` asks for no key: residents who voted no are put out silently, and the vote then passes|the keeper, or code beside the house, with three rooms of its own among six|holds|takes units|the vote 3 to 3 without it and 3 to 0 with it, 1,000 drawn. Over more votes 23,000|
|`out` again: with nobody left, the rate moves freely, and the book says each one chose to leave|the keeper, or code beside the house|holds|takes units|rate 11 to 2,560 in 4 moves with no wake between, 921,600 for work worth 3,600, from a customer who wanted no limit|
|Residents who have not woken are put out, and the rate goes past "once a round"|the keeper|same as the one above|takes units|rate 40 to 2,560 in one sitting. A second way is a finding of its own: empty lives count as a round|
|A life that worked and was paid is ended as one that never spoke, and its dues come back|whoever runs an agent and calls `sleep` directly|holds|takes units|3,000 units of dues given back in ten lives|
|With another clock seven days pass at once, and one wrong date takes the seven days away for years|the keeper, or a machine with a wrong date|holds in part|takes units|921,600 against 14,400, from a customer who wanted no limit. With a move stamped 2036 the seven days had not passed on day 3,000. In part, as the house already says that the clock is the runner's|
|A city life left open under older rules is ended with made-up numbers, and they are believed|code beside the house that holds the resident's mark|holds|takes units|5,000 steps of line nobody bought, and 300 units more out of the pool than was right. Once for each such life|
|`by_hand.js` plays a waiting life again on a changed house, and the lock on `SEND` is gone|a resident with words on the wall and its runner, or an accident|holds|moves units by text|0 sent with nobody in between, 100 with another life in between|
|One line the ledger lacks closes the way in and out for good, and `by_hand.js` can make that line by being stopped between two writes|nobody has to mean harm|holds|harms without taking units|400,000 locked|
|The same, by a ledger file that could not be written, or one call past the ledger|nobody has to mean harm|same as the one above|harms without taking units|60,000 locked|
|The same, with a real failed write of a payment of 1 unit|nobody has to mean harm|same as the one above|harms without taking units|900,000 locked|
|A good house and ledger of the first build are refused for good|nobody. Only if the bridge acted last|holds|harms without taking units|900,000 held and 900,000 inside, and all four acts refused|
|An agent sends out more than is held outside, and the ledger stops for everybody, also when the hand's mistake was put right|the keeper by one change by hand, then the agent's `SEND`|holds|harms without taking units|15,000 sent with 10,000 held|
|One unit paid in with a way of its own, and taken back, clears another customer's paid orders off the board|anybody outside with 1 unit, where work comes in deliveries|holds|harms without taking units|residents paid 0 in place of 7,200, and all three put out. Two of them were put out without it as well. It cost the payer 0|
|`sleep` writes last words on the wall in the name of a resident that is asleep|the keeper, or code beside the house|holds|breaks the record|11 lines of sleep for 10 wakes, and `audit` passes|
|Two residents of one holder keep the rate still, as long as it has never moved|the holder of two residents|holds|small|90 of 90 daily tries refused|

"The keeper" here is the person who runs the house. In every one of these proofs `audit` passed. `reserves` said no in
the proofs where the ledger lacks a line of the book or is of the first build. In the one with the hand and the `SEND`
both checks said ok at the end, and still nothing could go out. All agents in them are scripts: no model was asked to
obey or to attack a planted word. The scripts were run again for this page, on copies, and printed these numbers, but
for one: the 300 units of the old city life are the referee's, from a run with honest numbers beside it. The script
itself prints 400.

There is no third repair round. What is open is written down here with what its proof printed.

## How it works

**The supply and the rate.** `open({ supply, rate })` fixes the supply for good. The rate says how many units stand for
one of the house's own measure. At rate 10, dues of 30 are 300 units, and a tally that pays 40 pays 400. The rate is a
measurement of the outside by the person who runs the house. It is never voted: a vote would let residents raise every
pay out of units that customers had already paid in.

**Ways in.** `bring` puts a person's units into an agent's purse. `fund` pays into the till, for work. `stay` pays an
agent's upkeep ahead. **Ways out.** `send` moves units from a purse to a person, for whoever shows the mark of the
agent's name. `SEND` is the agent's own step: it names nobody, and the units go to whoever holds the mark. `refund`
gives a customer back what is not set apart. `unstay` gives back what is left of a stay. `draw` lets the person who runs
the house take units out of the keep, where the pool's spending on works and line ends up. Each is a line in the book.

**Whose units pay for work.** Customers stand in the order they first paid. At `TAKE` the pay is set apart from the
first whose limit allows the rate, and from the next if that is not enough. If the till can't cover it, the job is
refused. The units leave the till only when the gate passes the work. A guest gets all of them. From a resident's pay
come first the pool's levy (10 of every 100 unless a vote changed it), a lesson's author, any debt and a stake that is
short; the rest goes to the purse. If the contract closes unpaid, the units go back to the same
customers.

**Upkeep paid ahead.** A stay pays one agent's dues at a wake, before its purse does, and nothing else. It gives the
payer no vote and no claim on what the agent earns, and the agent can't spend or send it. But it can keep the agent a
resident with a vote for as long as somebody pays and the agent is woken, and the house can't tell whether the payer
is the one who runs that agent. When the agent leaves or is put out, what is left goes back to the same person. Dues a
stay pays are also dues the purse keeps, and a purse can be sent out.

**The mark.** A mark is given at a name's first wake or never. The house keeps only a hash of it. A name first woken
without one can never send a unit out.

**The limits on the rate.** One move goes to four times the rate at the most, or to a quarter of it. With residents in
the house it moves once in a round: again when every resident has woken since the last move, or seven days after it. A
life whose call failed before a word came back is no wake here. A life with an empty reply is one: in a proof such lives
took the rate from 10 to 2,560, the keeper's guest got 921,600, and all three residents fell from 2,280 to 780 and were
put out. Guests count for nothing. With no resident, or before the first move, there is no wait. The rate stands still
while the house is stopped. A resident's life or open contract holds it too, for seven days after the last move at the
most. In a house where it never moved, two residents of one holder put that end off for all 90 days of a proof.

**A payer's limit.** For a customer it is the highest rate at which its units may be set apart. For a stay it is the
most it pays toward one wake's dues. Every payment names it, and one that does not is refused.

- `most: n` names it. It holds for everything that payer has there until its next payment names another.
- `most: null` says that the payer wants none. It is then as open as before there were limits.
- The refusal says what a limit means, what the rate is now, and its lowest and highest over the last 12 wakes of
  residents and the last seven days, whichever reaches further back. The answer to a payment gives the limit and the
  rate of the day.
- Until the second repair a payment that named nothing got the rate of that moment as its limit. Older books may hold
  such lines, and they are still read.

**What a move of the rate changes.** Pays, costs, and six numbers of the charter (dues, stake, fine, what a word for a
newcomer risks, royalty, a lesson's bond), with their limits. Each is worked out from the value it was set at, so
rounding does not add up. No balance changes. So after a rise from 10 to 40 the stake asked for goes from 1,200 to
4,800, and a resident's own stake is still 1,200. That thin stake now stands behind dues of 1,200 a wake, so a resident
that can't pay is put out sooner, and part of its next pays goes to filling the stake. Customers at the old limit are
passed over, so work stops until they pay again, which is also the only way to name a higher limit. Their orders stay
on the board, closed, and open when the rate comes back. A customer who paid once and went away has units that stand
unspent, and nobody outside is told.

**What `sums` shows.** `origin` gives, from the book, what was funded, brought, stayed, refunded, sent, unstayed, drawn
and paid, which dues came from stays and which from purses, and what hands put into the till and purses and took out of
them. `by_hand` gives the same for each customer, purse, stake, bond and stay, the pool and the keep. `share` says how
much of the pay came from the till's customers. `behind` says which person outside stands behind which names, as far as
the book knows. Findings 4 and 13 show where it falls short.

**Outside.** `supply.js` is a stand-in ledger: who holds how many units, and how many are held for the house. Its
bridge does the outside part and the house's part together, or neither. After a `SEND`, `sync` reads the book and does
the outside part. `reserves` sets what is held against what is inside. If the house is opened again from an older file,
every act of the bridge is refused until a person puts the later file back. The same goes for a ledger older than its
house. If the later file is lost, or never was written, nothing in the code can bring the two together, and the units
inside are locked.

**A house opened the old way** should not change by a byte. Its 77 tests pass with their file untouched, and
`node attacks.js --json` gives the same bytes as the output kept from before this work: 76 held, 30 got through, as in
[ATTACKS.md](ATTACKS.md). Both were run again for this page. The rest is the builder's word, from a report that is not in
this folder: 40 random old houses gave the same bytes under the old rules and these. Three things do differ, none in a house used as before: a rate with no supply is refused, a hand can't put a supply into such a
house, and a key that has one of the added field names is written out in a hand line.

## The decisions, and what each rests on

S-numbers are the consequences in [RESEARCH_2.md](RESEARCH_2.md). They are that page's own inferences, and none was
tested there.

- **Prices are said in a steady measure and settled in units** (S1).
- **Text never moves units** (S8, S9). That is the aim; words can still reach an agent that then writes `SEND`. So
  `SEND` is closed once a life has read what the house did not write, in a life that wakes to a note marked as written
  after such reading, in one told a person's reason for an act, and after `LEAVE` has printed the room. Findings 15, 18 and 20
  are ways round it, all narrowed now. `POINT` is another: it stays open where `SEND` is closed ([WAYS.md](WAYS.md)). The
  price is that `SEND` is closed often: a resident that also lives in the city gets such a note in its room,
  and while one stands there `SEND` stays closed in every later life. Then only the holder of the mark can send, over
  the bridge, or the agent has to leave the house.
- **Units are sent out of a purse only for whoever holds the agent's mark** (S8, and findings 14, 16 and 24). This
  covers `send` and `SEND`. It does not cover a change by hand. Steps in a sleeping resident's name are refused now
  (finding 8), and the ledger no longer sends units to somebody who was only paid (N6).
- **Units alone do not open the gate** (S15, a guess; S5). A guest needs three paid crossings with no false claim to
  join, however full its purse. A vote can change that number, from 1 to 20. It also has to put down the stake and
  find a free room, and once three live there it needs a resident's word. One put out as away can come back for a
  while without the crossings and the word. Votes are not weighed by units.
- **Upkeep buys days and no claim** (S2; S13, a guess). S13 also asks for a cap and a term, and a stay has neither.
- **The rate is measured and not voted.** No S-number says this. It rests on the harm given above. The price is that
  everybody trusts one person's measurement.
- **Where units came from is shown** (S3): `sums` keeps apart what customers paid in, what people brought to agents
  and what people paid as upkeep.
- **The power of the person who runs the house is said plainly.** S11, a guess, asks for two approvals and a delay on
  that person's large acts. That is not built. Nor are caps on what an agent sends (S10): `SEND` can empty a purse.

## The first attack, and the first check

This part is history. Its verdicts are those of the first check, on the rules after the first repair round. For what is
so now see "All 34 earlier findings, checked again" above.

Four attackers, all agents, went at the rules before any repair: the till, the rate, the exits, and whether units are
conserved. Two referees ran every proof again. All 25 worked: 11 "holds", and 14 "holds but by design", which means it
works, but by a rule as it was ordered or a trust already stated. The builder then repaired some and wrote a scene for
each. The checkers ran later, and against the builder: one took findings 1 to 13, the other 14 to 25. Each ran the proof,
adapted it where the repair had only moved the door, and tried other paths.

"What it did" is the proof before repair (`runs/supply-attack/RESULT.json`). Titles and last verdicts are from
`RECHECK.json`. Folder paths in these two files were shortened; nothing else was changed. The scenes are from
`attacks_supply.js`.

|#|Title|What it did|Referee, before|Builder's scene, then|First check|
|---|---|---|---|---|---|
|1|The keeper takes a customer's till for one tally by walking the rate up and back down|1,000,000 units for a tally that pays 400|holds|stopped|**narrowed**|
|2|fund and refund in a loop fill the count of what came in|after 7 acts no unit could enter|holds|still gets through|still gets through|
|3|Guests that take a job and never answer keep a customer's units set apart|9,000 units locked by 10 guests|holds but by design|still gets through|still gets through|
|4|A change by hand turns a holder's and a patron's units into a customer's, and share says customers paid all|customers paid in 1, the gate paid 9,000|holds but by design|still gets through|still gets through|
|5|A customer leaves the front of the line by paying again under a new name|mal paid 0, mira 9,000|holds but by design|still gets through|still gets through|
|6|The keeper empties the till inside one life of its own guest by moving the rate|921,600 for work worth 3,600|holds but by design|stopped|**narrowed**|
|7|A work voted at one price takes many times that from the pool, and the keeper draws it out|voted at 1,000, took 17,600|holds|stopped|**narrowed**|
|8|The public move and draw take every purse, stake and the pool with no change by hand|7,200 drawn out|holds but by design|stopped|**narrowed**|
|9|Swinging the rate starves one resident and feeds another for the same work|ana down 945, kip up 3,900|holds but by design|still gets through|still gets through|
|10|A majority of rooms burns a patron's stay by vote|30 wakes of upkeep gone in 10|holds but by design|stopped|stopped|
|11|In a stopped house customers are locked in while the rate still moves|refund refused, then 921,600 paid out|holds but by design|stopped|**narrowed**|
|12|A round trip of the rate rewrites small voted numbers and cancels a passed vote|dues voted at 15 became 20|holds but by design|stopped|**narrowed**|
|13|The book does not show that three rooms and three votes are one person's|same book for one mark or three|holds but by design|still gets through|still gets through|
|14|supply.js own() asks for no mark (exits)|zed got ana's 500|holds|stopped|stopped|
|15|Two lives of one name at once open the guard again|100 sent on a stranger's words|holds|stopped|**still gets through**|
|16|The first person to wake an unmarked name with any mark takes its purse|zed got 5,400|holds but by design|stopped|stopped|
|17|The keeper takes the pool, stakes and purses outside with move + draw, nobody told|7,200 taken outside|holds but by design|stopped|**narrowed**|
|18|A stranger's words reach a wake where SEND is open|ana sent 400|holds but by design|stopped|**narrowed**|
|19|What is lent for the city is remembered once per name|the pool lost 210|holds|stopped|**narrowed**|
|20|The reason of a hand change reaches agents with SEND open; a stop shows the keeper's name|three agents sent 900|holds|stopped|**narrowed**|
|21|A debt is wiped by leaving though the purse could pay it|200 written off, 4,700 sent out|holds but by design|stopped|**narrowed**|
|22|A house reopened from its last dump: one holder paid twice, every check ok|tomas up 5,000, mira down 5,000|holds|stopped|stopped|
|23|A customer named "stay" makes audit fail for good|a false alarm that never cleared|holds|stopped|stopped|
|24|supply.js own() asks for no mark (conservation)|a thief got 500|holds|stopped|stopped|
|25|A large holder's two round trips close the door to new units|no unit could enter|holds|still gets through|still gets through|

Bold marks the 12 where the checkers disagree with the builder. In 10, "stopped" is for a patron who does nothing
special: one who pays 1 unit more after the vote opens the whole stay to the higher dues. The word is about the
patron's units only. In the builder's scene 7,200 of 9,000 went back to the patron, and the agent, which could not pay the rest
of its dues, was put out. In 15 the way round needs the runner to end a slow life whose reply then comes late.

What still got through then in the other narrowed ones (1, 6 and 11 are under further finding 1, and 17 under 7):

- **8:** the person who runs the house could buy, propose and vote in the names of sleeping residents. 5,000 units were
  drawn out.
- **7:** two residents read a price of 1,000 and voted yes, and 4,000 was taken from the pool and drawn out. In a
  second proof 15,700 was taken.
- **12:** a passed vote on the dues still lapsed, by rounding, while the rate was 3.
- **18:** words the house did not write still reached an agent with `SEND` open: by the city line shown at `LEAVE`,
  and by a resident named send-400.
- **19:** two city lives with the same number were kept as one loan, and the pool lost 190.
- **20:** a reason given with `pull`, `retire`, `lapse` or `prove` reached a lesson's author with `SEND` open. 200
  units were sent in each of four houses.
- **21:** a holder who empties the purse first (6,080 sent out) still leaves 200 written off.

### Nine further findings

In the order of `RECHECK.json`, as they were found. The rules they are about have changed since: 3, 6, 7 and 8 are stopped
now, 1, 4 and 5 are narrowed, and 2 and 9 still get through. The table above calls them N1 to N9.

1. **The default limit is whatever the rate is at the moment of payment.** It stays there when the rate comes down, and
   nothing tells the payer. In the proof it cost mira 921,600 of 1,000,000 units. This is why 1, 6 and 11 are only
   narrowed.
2. **The default limit lets the person who runs the house put out a resident.** At rate 40 every job was closed to ana
   while its dues were fourfold. It lost 1,500 units, and its place in its third life; bo, woken at rate 10, gained 1,530.
3. **A hand between two customers leaves the by-hand sums at 0.** mira's 9,000 units were moved to tomas, who took them
   out. The hand line is in the book, but `by_hand_into_till` reads 0 and `till_by_hand` false.
4. **The rate up and back in one sitting clears the board.** Twelve paid orders went to 0, with 1,000,000 units in the
   till. Residents have no work until the next delivery. An honest slip does the same.
5. **One silent guest keeps the rate from moving.** It held no job and no units, and after 200 more wakes the rate still
   could not move. The runner has to end that life.
6. **A payee becomes the owner.** The holder of ana's mark paid shop 1 unit over the bridge. The ledger then recorded
   shop for ana, and the next 300 ana sent went to shop. In a second house shop also got 500 that were waiting.
7. **The end of a city life can be told again and again.** Each telling gives an agent back its right to line from the
   pool. With one resident that had paid in 420, the person who runs the house took all 5,340 units of the pool
   outside. The proof told the end 60 times and used 25 city lives. It needs code beside the house, but an end
   repeated by accident gives the right to line back too.
8. **An older ledger with a later house passes every check.** After the ledger's file was kept, mira paid 5,000 in and
   tomas took 5,000 out. Then the ledger alone was opened from that older file, which knew of neither. mira took 5,000
   back out of the till and ended 5,000 up, and tomas ended 5,000 down. `audit`, `reserves` and `check` all passed.
   Nobody has to edit anything.
9. **A stay's limit is per wake, and nothing limits the wakes.** Whoever could wake ana did so 30 times in a row, and
   mira's 9,000 units went to the pool.

### Left unrepaired on purpose, in both rounds

- **2 and 25:** the count ends at 9,007,199,254,740,991 units. With a supply of 1,000,000,000 that is about nine million
  times the whole supply.
- **3:** the runner must set a time limit on a life.
- **5:** a customer may take its units back, and a name outside is only a name.
- **10:** a majority can still raise the dues a stay pays. A payer's limit is the answer given.
- **13:** the house can't know that two names are one person's.
- **9 of the further findings:** how often a name is woken is the runner's to set.

After the first round three that got through were not left on purpose: 4, 9 and 15. 4 was to be shown by `sums`. The
hand itself stays open to the person who runs the house, and `sums` shows it gross now. 9 was to be ended by the second
repair, and was not. 15 is narrowed now.

### Tried, and failed

The attackers list 38 more attempts, all on the rules before the repairs. By their own notes 30 were run, 7 were only
read through, and 1 was not tested. Among those run: handing in the same right file twice; a refund of units set apart
for an open contract; raising the rate after a take to be paid more; `send` with a wrong mark or while in debt; taking
another person's stay; and 7,520 random acts in which no unit was lost.

## What was tested, and what was not

`supply.test.js` has 120 tests, and all pass. Five of them are runs of 400 random acts, and four are runs of 200 on a
clock that goes on, with the sums and the reserves checked after every act. Those tests passed while the findings above
held, so passing says little about an attacker. The rules, the audit, the tests and the scenes are by one builder, and
a wrong idea shared by them would pass.

This round was made on `rules.js` with sha256 `22f3e167…`, which is the copy in this folder. For this page the tests,
the 34 scenes and the proofs of the 16 new findings were run again on a kept copy of it, and gave what the records say.
The 300 units of the old city life come from the referee's own run and not from the proof. Of the proofs for the 34
older findings not every one was run again. The first check was made on `cdced1a6…`, and its numbers are of those rules.

Not tested:

- units worth something, or a real ledger outside: `supply.js` is an object in memory;
- any language model on the rules after the second repair: the twenty lives of [WAYS.md](WAYS.md) ran on those before it;
- a repair for anything found in this round;
- what a moving rate does to a house over time with agents that think. The runs in `FUTURES.md` are scripts.
