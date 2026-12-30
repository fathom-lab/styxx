# Second runs, folder 3: 14 findings

Every reported command was run, each with two keys or seeds, and every script gave what its finder wrote, but for one number (day 31, under half-is-enough). "Counts" means all four conditions of CITY_ROUND.md. My own checks are the .js files in this folder.
One change to a command: 02b_a_stolen_pass.js writes a city to disk beside itself, so I ran copies of it and its three helpers in rerun/3/net.

| Part | Finding | Verdict | Counts | Same as |
| --- | --- | --- | --- | --- |
| shared | a-copied-pass-outlives-its-renewal | the same as another | no | shared/a-pass-after-leaving (same hole) |
| workshop | same-answer-paid-daily | it holds | yes | probably problems/switch-under-the-best (its script not read) |
| workshop | order-by-heart | it holds | yes | probably outside/held-back-examples-given-away (its script not read) |
| workshop | one-line-over-a-copy | it holds | yes | |
| workshop | named-and-never-called | it holds | yes | |
| problems | a-persons-pay-drained-by-the-switch | the same as another | yes | workshop/same-answer-paid-daily |
| problems | one-text-by-heart | it holds | yes | |
| problems | half-is-enough | it holds in part | no | |
| gate | one-invitation-every-room | it holds in part | no | second half of outside/leave-and-come-back-for-the-welcome |
| gate | past-the-last-room | it holds in part | no | |
| money | cause-on-tools-ordered-by-the-partner | it holds | yes | |
| money | outside-does-not-match | it holds in part | no | its gain: probably shared/two-invitations-order-nothing-from-each-other (its script not read) |
| outside | leave-and-come-back-for-the-welcome | it holds | yes | probably gate/one-invitation-many-grants (its script not read) |
| outside | off-and-on-again-gives-the-promise-to-the-last-to-rewrite | it holds | no: keeper's commands | probably shared/the-promise-goes-to-the-last-hand (its script not read) |

## What decided each

- a-copied-pass: old pass 401 after the renewal, the half-sent request 200 with a new pass, the owner's new pass 401, purse 0 of 10. My held_open.js: still works after 10 s and 25 s half-sent, refused (400) after 70 s. It needs a pass that is somebody else's, which no party is given. The 10 units went to the fund, not to the sender.
- same-answer-paid-daily: 12 payments, 540 units, purse up 324, against 1, 45 and 31; best answer back at 100.0. My guests_switch.js, one guest alone and nobody put in by hand: paid 6 times in 6 days, purse 10 to 157.
- order-by-heart: 3 goes, 2 turns, purse 10 to 190, 5000 written as owed. My heart_numbers.js, answers that are numbers: 5 goes, 180 paid, digits(77) gives 0 and should give 14. There the agent works out each named example itself.
- one-line-over-a-copy: Ash 29 and Birch 0 become Ash 7 and Birch 16 (other key: 29 and 0 become 3 and 8). Birch paid 4. The two runs do not have the same number of jobs (15 and 12), so compare the shares and not the sums.
- named-and-never-called: 2 of 5 go to Cedar. The finder leaves out the 4 that the shelf cost, so in that run the pair is 2 down. My named_big.js, a bigger step: Cedar gets 5 of 10, or 8 of 16 when the best had stood 8 days longer, so the pair is up by 1 or 4. My named_net.js, small steps: 3 for 4 paid, a loss.
- a-persons-pay-drained: 0 left of 100, closed, for an answer at 98; honestly 86 left. The guest has 45 against 10.
- one-text-by-heart: 24 cases, 1 different; better by 99.8, pays 50, 35 to the guest. Only on ground begun bare, with under 450 letters written.
- half-is-enough: found on try 8 with the first key, on try 51 with "another key", not in 60 tries with "second key". The finder's day 31 was with a seed that is not named, so I have not seen it. Puzzles 2 to 8 are set by the script reaching into the city. My half_plain.js uses only the puzzle that the city posts, in 24 cities: found by one half in 19, in 14 tries or fewer in 8, after day 14 in 11; 5 were still open past day 14.
- one-invitation-every-room: 60 of 60 rooms used, 0 living there, refused 60 days later.
- past-the-last-room: 6 tests out with one room left, 65 of 60 in.
- cause-on-tools: 420 to 462, fund 330 to 285. The finder's money was put in by hand, which no party can do. My cause_no_hand.js has three guests and no money by hand: the pair 249 to 259 (237 without the cause) and the fund 116 to 102 (118 without); other key, 284 to 313 (272) and 182 to 149 (184).
- outside-does-not-match: 240 in, 200 off the people's lines, 97 and 97 in the purses.
- leave-and-come-back: 59 times by day 21, 10 to 481, 1180 from outside, 60 rooms counted, 1 living there.
- off-and-on-again: 1000000 owed to person 3 and not to person 2; second run owed to the payer, "kept 1 of 1 promise".

## Limits

- Scripts of findings outside this list were not read, so every "probably" rests on names and descriptions.
- In cause_no_hand.js the right answers to the board's work are read from the inside, in place of agents that do that work well.
- The pass finding ran with the finder's shim, which lets one disk call pass on this machine. No city file was changed.
- The city's own tests were not run. No mend was tried.
