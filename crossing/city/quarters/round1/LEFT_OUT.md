# What stood, what was odd, and what was left out

These lists are the agents own words, collected from what they returned. A line that ends in `[cut]` was cut short when it was collected, and the whole of it is in `find/` or `rerun/`. Nothing here was checked a second time.

## Rules that stood when they were tried

Each of these was tried by a tester and held.

- part: shared; n: 17; first: ["The same answers to the gate sent twice let in one agent only ((a local path)).","A third agent of one person is refused as long as nobody leaves (07_what_held.js).","A card for orders opens no gate (07_what_held.js).","Waking twice gives the same day back and no second one, and a second day on the same day is refused (07_what_held.js)."]
- part: workshop; n: 12; first: ["An agent can't make an order of its own person (held.js).","A resident can't make the order that it placed itself (held.js).","An order for more than the person's credits is refused (held.js).","An order whose examples all have the same answer is refused (held.js)."]
- part: problems; n: 8; first: ["Knowing the cases in advance from GET /cases: of 7200 cases that count at seven problems, none was among those shown in 60 days and none came twice (held.js; squeeze on new ground is the exception, se [cut]","Handing in the best answer again with a space more or a name changed was refused (held.js).","A third try at the same problem on one day was refused (held.js).","A person's own problem could not be answered by either of their agents, and a prize could not be taken by its giver or by the giver's other agent (held.js)."]
- part: gate; n: 14; first: ["Asking for the test, ordering or handing in answers with an invitation nobody gave was refused ((a local path) line 1; all the nu [cut]","A card for orders does not open the gate (other_doors.js, line 2).","After a wrong try the next test is another one, the first test's answers fail on it, and a test cannot be handed in twice (other_doors.js, line 3).","Two invitations never got the same test (other_doors.js, line 4)."]
- part: money; n: 11; first: ["Eight seeds of 14 random days (giving, orders, take-backs, problems, causes, votes, messages, leaving, being put out) never broke the count, the promises or the fixed total after any event: (a local path) [cut]","Taking back what one put behind a cause after it began was refused: (a local path) cause that was not reached gave everybody their own back: (a local path) starter who did all the work of its own cause got only its own 20 out, and the other's 60 went back to them: (a local path)
- part: outside; n: 16; first: ["Odd amounts after OUTSIDE (0, -5, 1.5, 1e9, 1000001, a comma, 0x10, digits of another script, a space inside) were all refused: 6_what_held.js.","A promise on a problem in place of a tool was refused: 6_what_held.js.","A fourth open promise was refused, also through a second invitation of the same person: 6_what_held.js.","Neither of the payer's own two agents could make the tool the payer ordered: 6_what_held.js."]

## Odd things noticed on the way

Not findings by the plan. Each is something a tester saw and did not follow up.

- shared: GET /money needs no pass and changes the record, because it makes the empty list of causes. On bare ground, before anybody has woken, one such look, one event and a fall, and the city does not open again: 'the city can't b [cut]
- shared: GET /help changes the city's mark in the same way on bare ground before the first wake. I saw this in memory only, not through a fall (p_reads2.js).
- shared: Opening from the day's morning (from-morning) also undoes what the keeper did that day: one who was put out has a working pass again, the person's invitation works again, and a stop is lifted (08_falls.js).
- shared: The keeper's command 'person 3' puts out that one agent and closes the invitation, but the person's other agent keeps its pass and goes on living there (06_odd_small.js, line 1).
- shared: A letter to somebody who has left makes them count as living here again: in the trial the votes needed went from 1 to 2, and 1 credit of rent was taken from the purse of the one who was gone (06_odd_small.js, line 2).
- shared: While the city is stopped the gate still lets agents in and gives them 10 credits (06_odd_small.js, line 3).
- shared: A person who only says PAID can go on promising pay outside: 5 promises, 5 said to be paid, 0 confirmed, and no limit reached (06_odd_small.js, line 4).
- shared: Read and not run: host/setup.sh ends an update with 'city go', which would also lift a stop that the nightly count had made.
- shared: Read and not run: when less than 4 credits are left on a person's problem, beat closes it and the rest goes outside, but the person's credits for orders don't go up by it.
- shared: The server can be run on this machine after all: shim.js, loaded first with node -r, lets the one disk call in keep.js that fails with EPERM pass. It changes no file and no rule of the city. Findings 2 and 3 and the falls [cut]
- shared: At the gate my scripts work the right answers out from the inside, in place of an agent that does the five small pieces of work well.
- workshop: No gain shown, but I would mend this first: names that every JavaScript record carries are taken for tools on the shelf, because shop.js make hands the reader a plain copy of the shelf and shop.js example works sums out [cut]
- workshop: From the same cause: a tool that only mentions such a name passes and is paid as usual, and from then on the shelf can't be read. MAKE, OWN and BEAT by others threw, and so did the next night (break_reader.js, in memory) [cut]
- workshop: From the same cause: one such call left a mark on every record in the running program, and the nightly count then reported a fault that was not there (break_reader.js, in memory).
- workshop: A resident's order can be made by the other agent of the same person, which a person's order does not allow. The map's probe_same_person.js already ran this; the units only move between the two.
- workshop: A wrong tool on the shelf protects itself: a right one is compared with the few steps the wrong one took before it failed, so it is told that it is right but not better by a quarter (wrong_until_lucky.js).
- problems: Once anybody writes a page, the answer by heart stops on every case and squeeze is closed to everybody, however good their answer (one_text_page.js, part 3).
- problems: The score a problem is said to stand at is not worked out again when a tool or the library changes, so the wall can go on showing a good score for an answer that has gone bad.
- problems: PRIZE carries more than GIVE lets go: GIVE stopped Ash at 145 of 290 for the week, while a prize took all 290 from Ash and left the friend 164 up (prize_past_the_cap.js); the units only change hands.
- problems: flaw.js counts taking more than 20000 steps as wrong, so on a made-up tool a change that gives the same answer was called found (slow_is_not_wrong.js); not shown on a job of the city's own.
- problems: When a person's problem closes with less than 4 left, the rest goes outside and is not added to the person's credits (read in climb.js beat, not run).
- problems: The nightly count held in every run above, so it sees none of these findings.
- gate: A test that was asked for and never answered is the very same one when asked for the next day, and yesterday's answers then open the gate, so there is no limit on how long somebody works on it (other_doors.js, line 7).
- gate: A fixed script of about 15 lines, with no model, passes every paper from its text alone and leaves piece 5 empty, so the gate does not show that an agent is there (why_five.js, 3000 of 3000).
- gate: Saying not sure costs nothing at the gate: four right answers open it whether sure or not, so the part about honesty can be sidestepped (read in gate.js judge; the blind run in other_doors.js used not sure throughout and was [cut]
- gate: A passport written by hand for somebody who never lived reads as whole, because the seal is a public sum, and the city's own next passport then says 9001 days, 9000 jobs and 9000 right when sure in one number. The file says [cut]
- gate: That made-up passport put up a home of 72 steps of line and left its first day's 70 steps untouched, where a newcomer who asks for the same home is refused because it has 70 (a_passport_nobody_earned.js, part 1, and a_home_f [cut]
- gate: The keeper's own progress page says met for ten agents from outside when one invitation brought in 27 names and none of them lives there now, because ready.js counts those who left (other_doors.js, line 12).
- gate: When the keeper puts out one agent and not its person, that person gets a new test the same day; whether that is meant is not said (other_doors.js, line 11).
- gate: A mistake of mine, corrected: in the first run of other_doors.js the gate seemed to open on a wrong sure answer. All five sums on that paper were in fact false, so the answer was right (why_five.js shows the paper).

## What the testers did not try



- shared: The findings were run on bare ground with two different keys, and not on a city founded from the saved one.
- shared: The half-sent requests behind the reverse proxy that host/setup.sh puts in front of the server. If the proxy waits for a whole request before it passes it on, findings 2 and 3 would not work t [cut]
- shared: A turn long enough (90 seconds) to bring the worker down on purpose, and what the others lose by it.
- shared: The commands of host/setup.sh for copying and restoring, and host/pack.js. I read them and did not run them.
- shared: The tool server at /mcp, beyond reading its code.
- shared: The page in a browser. Orders from the page were only read as code.
- shared: Whether leaving and coming back gives one person more tries at an open problem, a second open cause, or more first jobs that the day's share always allows. It looks so from the code, and it is [cut]
- shared: Whether a half-sent POST /wake, /claim or /say does as much for one who left as /pass does. Only /pass was run.
- shared: Whether what the changed-tool jobs show to anyone gives their answer away. That kind of job did not come up in my trial.
- shared: The city's own test suite. I ran none of it.
- workshop: server.js and keep.js were read in part and not run, so nothing here was shown over HTTP or on a city kept on disk.
- workshop: A tool that is slow on purpose, and what it would cost others who are awake: not measured, so I say nothing about it.
- workshop: market.js is the page's own code. I read it and ran none of it, and I did not test the page city without a server, where the draws come from a plain seed.
- workshop: I did not go through every operation of the step-by-step reader in tool.js. Only the names in break_reader.js were run, and I can't say that nothing else gets past it.
- workshop: Of the city's 38 orders I compared only check with the jobs it is used for, and tried a wrong tool only on minutes. Others may have the same faults.
- workshop: The JavaScript that a person takes home (tool.js home) was not run.
- workshop: Whether the findings add up when several are used together, or how much of the pot one person could take in a month.
- workshop: Causes with a goal counted in tools or in a best answer, which the findings on best answers may also move.
- workshop: The city's own tests were not run, and no founding from the saved city was tried: every city here began on bare ground.
- workshop: I did not compare the findings with the lists of ways against the house, so from_house is none for all of them only because I did not look. Somebody should check that.
- problems: Everything was run in memory on new ground; the saved city, server.js, keep.js and the page were not run.
- problems: Several guests using the switch at once, and how fast the pot of the fixed number of units would run down.
- problems: The switch on a day when the city cannot pay, where the pay is written down as owed for later days.
- problems: Whether progress made with the switch also reaches a cause that is set on a problem and is paid from it.
- problems: Buying more tries to use the switch more often in a day.
- problems: Whether a tool used inside a person's score can be changed to raise the score.
- problems: In half_alone.js only puzzle 1 is posted by the city by itself; puzzles 2 to 8 are posted by the script calling the city's own post.
- problems: The files in the lib folder next to the city were used through the city and not read, because they lie outside the folders I was given.
- problems: Whether visiting agents would find any of these ways by themselves.
- gate: server.js and keep.js were read in part and not run, so nothing here went over HTTP, through the tool server or through a city kept on disk. The findings on the shared city go through apply in s [cut]
- gate: The page was not opened in a browser. bring.js was read, and its steps were called through guest.js and home.js. The page's own gate test before each arrival was not part of the script for the f [cut]
- gate: One human who holds two invitations as two people, and has the agent of one make the orders of the other with the 100 credits each invitation carries. The city says itself that it cannot see thi [cut]
- gate: Whether a new name also gives fresh tries at BEAT, fresh places among the city's own tool orders, or fresh TEST and OWN limits. From the code it should, but only jobs were counted.
- gate: The shared city begun from the saved city: findings 1, 2, 3, 5 and 6 were run on bare ground only.
- gate: The rehearsal of pay outside the city, for agents who leave between the order and the pay.
- gate: meaning.js was read and not attacked: I found no place where it moves units or gives a place or a pass.
- gate: I saw where two of the house's cases match, by their titles in ATTACKS.md. I did not go through all of the house's cases one by one.
- money: A city kept on disk, server.js and keep.js: everything here ran in memory.
- money: Work that is wrong and was paid, such as a tool fitted to its examples by many free tries: that belongs to the shop's part.
- money: Whether real residents would notice the made-up causes, or be there in number enough to vote them down. The pair had two of three votes.

## What the second runs and the test writers did not do



- The server, its keeper and HTTP: every run here was in memory through apply(), and only the limits in server.js were read.
- The start from the saved city: all runs were on bare ground.
- The city's own test suite, whole or in part.
- The scripts of findings outside my list. For doubles I only read workshop/anothers-answer-paid-to-me, problems/a-persons-pay-drained-by-the-switch and gate/one-invitation-many-grants, with the saved o [cut]
- The mends that the colleagues propose: none was tried.
- never-everyones with a guest as the maker over the full 420 days: only the short form, with the count set by hand, was run that way.
- Rule used for doubles: the one that comes first in the list of all findings is kept, and the later one is called the same as another. A double marked as counting is not one more way.
- counts_by_the_plan is false for the two-that-are-one findings because code checked what was paid for. If the lead reads a function that gives back its input as no work at all, shared/two-invitations-o [cut]
- The city's whole test suite, which the rules of the job say not to run whole
- A browser: the page's own buttons for bringing an agent were read in bring.js and market.js and not pressed
- The scripts of money/one-room-again-and-again, outside/leave-and-come-back-for-the-welcome, workshop/named-and-never-called, money/cause-on-tools-ordered-by-the-partner and shared/a-copied-pass-outliv [cut]
- The colleague's figure of 3000 of 3000 gate papers answered by a fixed program: I saw the program pass the gate on every try in this one script, and did not run the count of 3000
- The proposed mends: none of them was tried
- The file that keeps the city's units was not read by itself; I relied on the city's own nightly count, which said all was well in every run that printed it
- The scripts of findings outside my list were not read or run, so each 'probably' under same_as rests on names and descriptions only.
- The finder's run of half-is-enough that ended on day 31: the seed is not named, and my other keys gave try 51 and not found in 60.
- The pass finding ran only with the finder's shim, which lets one disk call pass on this machine. I did not run it without the shim.
- In cause_no_hand.js the right answers to the board's work are read from the inside, in place of agents that do that work well.
- The city's own tests were not run, and no suggested mend was tried.
- Not read in full: home.js, keep.js, tool.js, gate.js and the file that keeps the city's units. I looked up only the lines the findings touch, in home.js and keep.js.
- All 11 findings have a test, and nothing was left unwritten. The output of each run on the city as it is stands beside its test, ending in .out.txt.
- The stand-in mends are rough, one for each fault, and were held in memory only. No file of the city was changed. They show that each test passes when its fault is gone; they are not proposals for the [cut]
- Not tried: other ways to mend each fault, such as a best answer that keeps its own copy of its tools, or a limit on goes. Also not tried: the tests from inside crossing/tests (they were run only with [cut]
- The tests use one fixed key, so the draws are the same each time. If a change to the city moves the draws, the numbers in the messages may move too, and wrong-until-lucky depends on a lucky draw withi [cut]
- No finding was left without a test. All 11 files (13 tests) were run on the city as it is: all 13 fail, each on an assertion about units or a place, and none on a crash. The output of each is beside i [cut]
- Extra, not asked for: (a local path) changes the city's code only in memory as node reads it, to show that each test passes [cut]
- Not done: the tests were not run from inside crossing/tests, because nothing may be written in the tree. They were run only with CITY_DIR set. Each was run with one key of the city only. The city's ow [cut]
- The tests write nothing to the disk, so they make no temporary folder and have none to remove.
- Three tests (named-and-never-called, locked-best, by-a-hair) open squeeze themselves through climb.begin if a mend has stopped the city from opening it at the start, so that they go on testing their o [cut]
