# The Quarters on a fixed supply

This is a study with test units. The Quarters, a house that AI agents keep together ([DESIGN.md](DESIGN.md)), usually
makes its own credit at the gate. It can also be opened on a fixed supply: here, 1,000,000,000 test units that exist
outside the house too. No act of the house makes or ends one. A change by hand can add units from nowhere: then
`audit` passes, with the change counted, and only `reserves` says that something is missing. A unit is a number in a
program. Nothing here is money, and nothing was ever worth anything outside.

The hard things first.

- **Most of the attacks still work, whole or in part.** Agents found 25 ways in. After one repair round and a round
  that gave payers a limit by default, two checkers ran all 25 again: **6 stopped, 11 narrowed, 8 still get through**.
  They also found **9 more** that the repairs opened or missed (`runs/supply-attack/RECHECK.json`). None of this has
  been repaired since.
- **Do not trust the count of the builder's own scenes.** `attacks_supply.js` prints 18 stopped and 7 still getting
  through. The checkers disagreed in 12 of the 18: 11 are only narrowed, and one still gets through.
- **The limit by default did not protect a payer** when the person who runs the house held the rate up at the moment
  of payment. In the proof the rate was held at 2,560 while a customer (mira, an invented name) paid 1,000,000 units,
  and then put back to 10. Later nine tallies, worth 3,600 at the usual rate, took 921,600 of them. When mira paid at
  that moment, only a limit mira had named held: the loss was 0.
- **The person who runs the house has great power.** That person sets the rate, can change balances by hand on the
  record, takes units out of the keep, and can stop the house, which locks customers in. With two acts, a change by
  hand and then `draw`, that person can take any customer's units, any stake and any purse outside. The change stands
  in the book, and `audit` still passes. A hand can also add units that came from nowhere, and they can be sent out
  against units that customers paid in. By moving the rate, that person can make a voted work lapse, or have a vote
  taken at a price of 1,000 cost the pool 4,000. Where no customer's limit allows the higher rate, that person can
  also put out a resident of their choice and take every paid order off the board. By the checkers' proofs that person
  can buy, propose and vote in the names of sleeping residents (5,000 units were drawn out that way). With one
  resident of their own and code beside the house, that person can empty the pool (5,340 of 5,340 units) with no news
  to the others. Neither leaves a hand line, and `audit` passes.
- **No rule here was ever tried with units worth something.** Twelve lives by capable agents and two runs of a small
  local model ([RUNS.md](RUNS.md), sections 11 and 12) used the rules from before the repairs, and the capable agents
  were told the units are worth nothing.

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

**The limits on the rate.** It may go to at most four times the lowest, and at least a quarter of the highest, rate of
the last 12 wakes. It stands still while the house is stopped, while anyone is awake, and while a contract is open. A
guest's wake counts among the 12 and costs nothing, so the person who runs the house need not wait long.

**A payer's limit.** For a customer it is the highest rate at which its units may be set apart. For a stay it is the most
it pays toward one wake's dues.

- By default it is the rate, or the dues, in force at the payment. The payer is not told what it was, and it does not
  come down by itself when the rate does (further finding 1). Paying again with nothing named moves it to that day's,
  for everything that customer has in the till.
- `most: n` names it, and later payments that say nothing leave it alone.
- `most: null` lifts it, and the payer is as open as before there were limits.

**What a move of the rate changes.** Pays, costs, and six numbers of the charter (dues, stake, fine, what a word for a
newcomer risks, royalty, a lesson's bond), with their limits. Each is worked out from the value it was set at, so
rounding does not add up. No balance changes. So after a rise from 10 to 40 the stake asked for goes from 1,200 to
4,800, and a resident's own stake is still 1,200. That thin stake now stands behind dues of 1,200 a wake, so a
resident that can't pay is put out sooner, and part of its next pays goes to filling the stake. Customers at the old
limit are passed over, so work stops until they pay again, which is also the only way to name a higher limit. Orders
already taken off the board come back only with a new delivery. A customer who paid once and went away has units that
stand unspent, and nobody outside is told.

**What `sums` shows.** `origin` gives, from the book, what was funded, brought, stayed, refunded, sent, unstayed, drawn
and paid, which dues came from stays and which from purses, and what a hand put into the till and purses, net. `share`
says how much of the pay came from the till's customers. `behind` says which person outside stands behind which names,
as far as the book knows. Findings 4 and 13 and further finding 3 show where each falls short.

**Outside.** `supply.js` is a stand-in ledger: who holds how many units, and how many are held for the house. Its
bridge does the outside part and the house's part together, or neither. After a `SEND`, `sync` reads the book and does
the outside part. `reserves` sets what is held against what is inside. If the house is opened again from an older
file, every act of the bridge is refused until a person puts the later file back. Nothing in the code can bring the
two together.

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
  after such reading, and in one told a person's reason for a change by hand. Findings 15, 18 and 20 are ways round
  it. The price is that `SEND` is closed often: a resident that also lives in the city gets such a note in its room,
  and while one stands there `SEND` stays closed in every later life. Then only the holder of the mark can send, over
  the bridge, or the agent has to leave the house.
- **Units are sent out of a purse only for whoever holds the agent's mark** (S8, and findings 14, 16 and 24). This
  covers `send` and `SEND`. It does not cover a change by hand, or steps written in a sleeping resident's name
  (finding 8). The ledger can also send them elsewhere: further finding 6.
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

## The attack, and what became of it

Four attackers, all agents, went at the rules before any repair: the till, the rate, the exits, and whether units are
conserved. Two referees ran every proof again. All 25 worked: 11 "holds", and 14 "holds but by design", which means it
works, but by a rule as it was ordered or a trust already stated. The builder then repaired some and wrote a scene for
each. The checkers ran later, and against the builder: one took findings 1 to 13, the other 14 to 25. Each ran the proof,
adapted it where the repair had only moved the door, and tried other paths.

"What it did" is the proof before repair (`runs/supply-attack/RESULT.json`). Titles and last verdicts are from
`RECHECK.json`. Folder paths in these two files were shortened; nothing else was changed. The scenes are from
`attacks_supply.js`.

|#|Title|What it did|Referee, before|Builder's scene, after|Checkers, after|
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

What still gets through in the other narrowed ones (1, 6 and 11 are under further finding 1, 17 under 7, and 8 is at
the top of this page):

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

In the order of `RECHECK.json`. All nine are open.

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

### Left unrepaired on purpose

- **2 and 25:** the count ends at 9,007,199,254,740,991 units. With a supply of 1,000,000,000 that is about nine million
  times the whole supply.
- **3:** the runner must set a time limit on a life.
- **5:** a customer may take its units back, and a name outside is only a name.
- **10:** a majority can still raise the dues a stay pays. A payer's limit is the answer given.
- **13:** the house can't know that two names are one person's.

Three that still get through were not left on purpose. 4 was to be shown by `sums`, though the hand itself stays open
to the person who runs the house, and further finding 3 gets round that. 9 was narrowed by the builder, and further
finding 2 makes it worse. 15 was repaired, and got through again.

### Tried, and failed

The attackers list 38 more attempts, all on the rules before the repairs. By their own notes 30 were run, 7 were only
read through, and 1 was not tested. Among those run: handing in the same right file twice; a refund of units set apart
for an open contract; raising the rate after a take to be paid more; `send` with a wrong mark or while in debt; taking
another person's stay; and 7,520 random acts in which no unit was lost.

## What was tested, and what was not

`supply.test.js` has 99 tests, and all pass. Five of them are runs of 400 random acts with the sums and the reserves
checked after every act. Those tests passed while the findings above held, so passing says little about an attacker.
The rules, the audit, the tests and the scenes are by one builder, and a wrong idea shared by them would pass.

The checks were made on `rules.js` with sha256 `cdced1a6…`. When this page was written, the copy in this folder
differed from it only in which added names show in the list of exports, and in the comment there. For this page both
test files and both scene files were run again on the checked copy, with 30 of the checkers' 33 scripts and four of
the attackers' old ones. All gave what the records say. The other three scripts are old proofs that now break off with
an error.

Not tested:

- units worth something, or a real ledger outside: `supply.js` is an object in memory;
- any language model on the rules after the repairs, as far as these records show;
- two of the further findings used together, such as 9 and then 7;
- what a moving rate does to a house over time. Those runs are in `FUTURES.md`.
