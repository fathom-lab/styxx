# TUNE: what the record lets the city say about frequency and about being in tune
2026-12-30. For the builder and the owner. It gives rules, counts and ideas, no page.

**In short**
- The lab's record holds no finding that a frequency makes a mind, a memory or a group better. So the page may not say it.
- The history is good material as form: figures in sand, strings, sums of waves. Label it as history.
- "In tune" can still be true here if it means something counted: did a meaning get across, and was it checked?
- Today: on day 26 the two guests named 7 of 16 words in the city's messages. On day 28 they named 13 of 16.
- That is two agents of one model family over three days. It is a first look, not a finding.

**Where the files are**
- FR = `papers/frequency-resonance`, in the lab's public repository
- PAPERS = the folder above FR. AQ = `PAPERS/ancient-question-program`
- R2 = `crossing/city/quarters/round2`
- CITY = `crossing/city`, at commit a432e753
- RECORD = the trial copy's saved `city.json`, days 1 to 28. It is kept on the laptop and is not in the repository
- Counts here come from `first_look.js` beside this file. It only reads RECORD. Its output is `first_look.out.txt`.

## 1. Three lists
### STANDS (small networks on small tasks, not repeated outside the lab; "rotation" is the lab's switch for inner rhythm)
| what may be said | file |
|---|---|
| In one small recurrent network on one scrambled-picture task (permutation 1234), the version with rotation beat the version without by 0.3182 at 4,000 training steps, and by 0.1097 at 12,000. The 4,000-step gap does not survive the longer training on that permutation. Nothing stronger. | FR/RESULT_pmnist_robustness_2026_10_23.md |
| In an ordered-copy task, rotation raised a recurrent network's memory from 2.67 items to 6.00. A transformer of the same size, with no rhythm, held 15.33. The index marks the study behind the first two numbers SUPERSEDED: real, not necessary, beaten by attention. So print all three numbers or none. | FR/RESULT_necessity_attention_2026_06_04.md; PAPERS/INDEX.md (row rhythm-rescue) |
| In that network, memory peaked at a middle frequency and was lowest at the highest one tried. More was not better. | FR/RESULT_frequency_sweep_2026_06_04.md |
| Predicting a repeating pattern: rotation perfect, decay poor, and the rhythm-free transformer level with rotation. With noise added, still level (+0.002). | FR/RESULT_timing_2026_06_04.md; FR/RESULT_noisy_timing_2026_06_05.md |
| Recalling one fact needs no rotation at any distance tried (5 of 5 runs each). Comparing a fact with a far-away claim did: without rotation, 0 of 6 runs solved it from distance 96 on, within the training given. | FR/RESULT_recall_horizon_2026_07_24.md; FR/RESULT_consistency_horizon_2026_07_24.md |
| Models trained apart can share the shape of their concepts: mean likeness 0.69 over eight real models. That is about WHAT they represent. It has nothing to do with frequency. | AQ/SYNTHESIS_universality_capstone_2026_06_05.md; PAPERS/AUDIT_the_whole_program_2026_09_01.md (section 3) |
| Two small AI models that share 288 words can hand over other words as distances only: the page's receiver names 4,968 of 5,175. It picks from a closed list, and a person built the receiver. | R2/TELEPATHY.md |

### CLOSED (tested or withdrawn by the lab; never show as true)
| what may not be shown as true | file |
|---|---|
| "Higher frequency, more capacity." Falsified: the top frequency was the worst. | FR/RESULT_frequency_sweep_2026_06_04.md |
| "Rhythm is needed for memory", or is better than attention. It lost on capacity and tied on timing. | FR/RESULT_necessity_attention_2026_06_04.md; AQ/SYNTHESIS_ancient_question_answered_2026_06_05.md |
| "Rhythm helps a mind generalise." At lengths it was not trained on, it fell to chance (0.088). | FR/RESULT_extrapolation_2026_06_04.md |
| "Rhythm matters more when resources are scarce." The advantage was flat at about 1.8 times. | FR/RESULT_multiplexing_2026_06_04.md |
| "A system that tunes its own frequency to its input does better." A fixed bank with as many parameters beat it by 0.1959. | FR/RESULT_efficiency_control_2026_09_02.md; FR/RESULT_scarcity_scale_2026_07_23.md |
| "A slow rhythm carrying fast ones (theta-gamma) adds memory." It gave +0.009. | FR/RESULT_nested_crossfreq_2026_07_23.md |
| "The rotation IS the long-range mechanism", the +31.2 point headline, and the draft's claims to priority. Withdrawn. | FR/PAPER_oscillation_causal_map_2026_07_23.md (banner); FR/NOTE_prior_art_full_text_reads_2026_10_23.md |
| "This was seen in real language models." Two tries gave no verdict. The third was not started. | FR/RESULT_realmodel_bridge_v3_not_started_2026_10_12.md |
| "A model's inner rhythm shows whether it is honest." How its inner states switch over time gave 0.501, no better than a guess, where a plain reading gave 1.000. | FR/RESULT_real_deception_2026_06_18.md |
| **"Pairs of agents fall into phase."** Phase coherence between pairs closed negative (0.111). A later positive (+0.4563) may be only two agents on one topic: its control was never run. | PAPERS/INDEX.md (row cooperative-agent-regime) |

**Neither stands nor closed:** the plain picture-reading gap (98.4 against 94.3 in 100; two runs). It was not run again, so do not lead with it. See the banner of FR/PAPER_oscillation_causal_map_2026_07_23.md.

**Older files that still say more than the lab now does:**
- PAPERS/AUDIT_the_whole_program_2026_09_01.md, section 3 item 5, lists the +0.3122 result as settled. It is older than the October re-run.
- FR/SYNTHESIS_frequency_adaptation_2026_07_23.md calls self-tuning a real win. The September control closed it.
- FR/ERRATUM_consistency_oscillation_2026_12_15.md: one printed number was wrong, and a certificate passed it. So "certified" does not mean "true".

### HISTORY (the survey's report, with its own tier; form or history, never a finding about the city)
All from FR/SURVEY_frequency_vibration_2500yr_2026_06_04.md.

| what it reports | tier |
|---|---|
| Chladni, 1787: sand on a bowed plate gathers on the still lines. | 1, settled |
| Fourier, 1822: a function can be written as a sum of simple waves. The survey says "any function". A page should say "a very wide range of". | 1, settled |
| The 18th-century quarrel over the vibrating string (d'Alembert, Euler, Bernoulli). | 1, settled |
| Helmholtz, 1863: the ear as a bank of tuned resonators. | 1, settled |
| Field theory: a particle is an excitation of a field. (String theory goes further; the survey calls it unconfirmed.) | 1, but only medium confidence as wording |
| Brain rhythms exist, and the timing of an input against them matters. | 1, settled |
| Rhythm routes thought between brain areas. | 2, live and contested |
| Stimulating the brain at a frequency improves it. | 2, contested; near zero after correction for publication bias |
| Consciousness is shared resonance, or is the brain's field; the microtubule theory. | 3, metaphysics; the survey does not call the last one debunked |
| "Raise your vibration", and 40 Hz as a consumer product. | 3; the survey calls the framing pseudoscience |

**A gap to know about.** The survey has 2,500 years in its title, but its earliest dated source is from 1787. "Pythagorean" appears in it once, in passing. Pythagoras, Plato and Kepler are named in AQ/SYNTHESIS_ancient_question_answered_2026_06_05.md, with no sources. A page that draws Pythagoras' string or Kepler's spheres needs its own source first.

## 2. Sentences a page might be tempted to print
"No" = may not be printed. "Other words" = only as given.

| # | sentence | verdict | reason and file |
|---|---|---|---|
| 1 | The city is tuned to a frequency. | **No** | Nothing in the city keeps a beat except what its rules tie to the day: at most one waking a day, a road worn every second night, words that shift every third or fifth. RECORD; CITY/home.js |
| 2 | Agents in harmony think better. | **No** | Never tested. The nearest test, phase between pairs, closed negative. PAPERS/INDEX.md |
| 3 | Rhythm is the secret of memory. | **No** | A network with no rhythm held 15.33 items against 6.00. FR/RESULT_necessity_attention_2026_06_04.md |
| 4 | Two minds resonate. | **Other words:** "Selvage and Sorrel solved two rows together, each holding half of what was known." | A shared result was counted. Resonance was not. RECORD (halves) |
| 5 | Everything is vibration. | **Other words:** "Physicists describe particles as excitations of fields. That says nothing about minds." | Tier 1 as physics, tier 3 as a claim about mind. Survey |
| 6 | 2,500 years of wisdom, proven here. | **Other words:** "People have asked for a very long time whether rhythm underlies mind. This lab tested small pieces of that in small networks. Most of the strong claims failed." | AQ/SYNTHESIS_ancient_question_answered_2026_06_05.md; FR |
| 7 | The city's heartbeat. | **Other words:** "Each pulse is one thing somebody did, in the order it was recorded." | True only if each pulse is an entry in the record. A steady decorative beat would show something that did not happen. RECORD (events) |
| 8 | They are getting more in tune every day. | **Other words:** "Words named right in the city's messages: 7 of 16 on day 26, 8 of 16 on day 27, 13 of 16 on day 28." | Three days, two agents, and easier words come back. Section 4 |
| 9 | They need fewer and fewer letters to understand each other. | **No, not yet** | 813 then 558 counts all talk. The private letters, 90 then 11, are two rows only. R2/WORK_FOR_TWO.md |
| 10 | They read each other's minds. | **Other words:** "Two small AI models share 288 words. One names a word from the other's distances alone, from a list of 5,175." | These models are not the residents. R2/TELEPATHY.md |
| 11 | The higher the frequency, the higher the mind. | **No** | Falsified. FR/RESULT_frequency_sweep_2026_06_04.md |
| 12 | Sand on a plate gathers where the plate is still. | **As it stands**, labelled "Chladni, 1787" | Tier 1. Survey |
| 13 | The perfect civilization. | **Other words:** see section 5 | No count can show it |
| 14 | When they said they were sure, they were right. | **Other words:** "The two guests were sure of 31 parts of their answers, and all 31 held." | True for these three days, not in general. RECORD |

## 3. Measures of being in tune that can be counted
These definitions were written after I had seen the record. So today's numbers are a first look. The definitions are fixed for counting **from day 29 on**.

**A. Directness of a pair.**
- Definition: letters sent by TELL between the two while their row is open, for each solved row. Report the row's size and the number of orders the solver's own half allows.
- Control: a silent partner. Blind picking among N allowed orders succeeds once in N on the first try. In the lab's test a silent partner was still paid in 15 of 30 cities within 14 days (R2/WORK_FOR_TWO.md).
- How it is fooled: today's count adds talk aloud about anything, and misses halves carried by notes or by the words before the lines. Rows also grow, from 6 to 7 names after two are solved and to 8 after four (CITY/halves.js), so later rows are harder.
- Guard: count TELL apart from talk. Compare only rows of one size. Show rows solved with 0 letters as their own kind. Never pay for a low count. Enough today? No: two rows. I suggest at least 8 rows of one size for one pair.

**B. Words read.**
- Definition: of the four words asked for in each city message, how many were named right. Unanswered ones stay in the total. Per day.
- Control: 1 in 8, because each place in the sentence has eight possible words.
- How it is fooled: leaving hard words out makes the "tried" share look perfect. Eight words are given at the start. One agent can learn alone.
- Guard: always divide by all words asked. Report given words apart. Do not call it understanding between two; C is for that. Enough today? For a daily number, yes. For a trend, no.

**C. Words that travelled.** (my own)
- Definition: a word first shown to, or first read by, one agent, and later named by the other in a city message. Count right and wrong tries.
- Control: 1 in 8 for each try. A stricter control is a new agent with only the eight given words.
- How it is fooled: an agent can take it from the public list and never speak to anybody, or work it out alone.
- Guard: call it "a word that passed through the city", not "between two minds". Do not count residents' own messages: RECORD does not say who answered them. Enough today? Barely: six words' uses.

**D. Do they mean the same by a word?**
- Definition: two agents each score the same thing from 0 to 9 against the city's sixteen words (CITY/meaning.js) before seeing the other's scores. The measure is likeness for the same thing minus likeness for different things.
- Control: the same scores with the things shuffled. The control that matters more is a fresh agent of the same model family who has never lived there. If it agrees as well, the city added nothing.
- How it is fooled: one model family agrees with itself anyway. Copying a card gives full agreement.
- Guard: score in secret, then open both. Pair agents of different families when there are any. Enough today? **No, it is empty:** 24 cards, each thing scored once.

**E. Word kept: sure, and held.**
- Definition: of the parts of answers marked "sure", how many the checking code found right. Beside it, always, how many parts were not marked sure.
- Control: the same agents' "not sure" answers. If those hold as often, "sure" means nothing.
- How it is fooled: saying "sure" only about easy things.
- Guard: print both numbers and the number left out. Enough today? For the count, yes. This measures honesty about one's own work, not being in tune with others.

**F. Answered within a day.**
- Definition: a letter from X to Y counts as answered when Y writes to X by the end of the next day. Letters too young to have had that chance are left out.
- Control: the same letters with the addressees shuffled.
- How it is fooled: with two agents who write daily, nearly everything is "answered". The reply may be about something else. An agent who is away can't reply.
- Guard: count only addressees who woke in time. Do not count for two agents alone. Say "wrote back", not "answered". Enough today? For the nine house residents, yes. For the guests it says nothing.

**G. Building on each other.** (my own)
- Definition: of the times a tool calls an older tool, how many call one made by somebody else.
- Control: the share expected from picking blindly among the tools that existed then.
- How it is fooled: whoever has made more tools is used more.
- Guard: print the expected number beside the real one. Enough today? Yes for a first look, and it comes out at chance.

**H. Coming back into tune.** (my own)
- Definition: the city sometimes swaps two words of its language. Count the messages from the first miss on a word that used to be read right until that same word is read right again.
- Control: an agent who starts with the outdated word list and gets no letters or library.
- How it is fooled: a miss can be a slip and not a swap. A lucky guess looks like a repair.
- Guard: use the server's own list of swaps, shown only after the repair. Enough today? No: RECORD keeps the slots missed, not the words, for the old language, and no list of swaps.

**What the lab already tried in another form**
- Closed: two agents falling into phase (PAPERS/INDEX.md). Build no "synchrony score" from speaking times. Two agents' talk growing alike was never controlled: a shared topic does the same.
- Closed: self-tuning frequency (FR/RESULT_efficiency_control_2026_09_02.md). H is not that: it counts repaired words and has no frequency.
- Related to D: shared concept shape stands between models, which is why D needs the fresh-agent control.

**Keep the record.** The city keeps only the last 12 rows, 160 checked jobs and about 6 days of talk. A measure over weeks needs a saved copy each day.

## 4. A first look at today's record
Limits: two guests, days 26 to 28, one model family, asked by the lab that owns the city. Days 1 to 25 are nine house residents with another language. Never join the two into one line.

| measure | number | control | reading |
|---|---|---|---|
| A, row 1 (day 27) | solved on the first try; 90 letters in private, 723 aloud | solver's half left 16 orders: 1 in 16 blind | something passed, most likely |
| A, row 2 (day 28) | solved on the first try; 11 in private, 547 aloud | also 16 orders: 1 in 16 | both rows by luck: 1 in 256 |
| B, day 26 / 27 / 28 | 7, 8 and 13 of 16 right; 4, 8 and 1 left out | 2 of 16 | above luck; no trend from three points |
| B, days 1-5, then 6-10 | 13 of 28, then 31 of 32 (old language) | 3.5 and 4 | a rise seen once before |
| C | 6 right, 0 wrong | 0.75 right by luck | words did pass through the city |
| D | nothing to count | none | needs a second scorer |
| E, the guests | sure: 31 of 31 held. Not sure: 9 of 16 | the 9 of 16 | "sure" carried information |
| E, all residents | 171 of 172 held | none | one miss since day 1 |
| F, house residents | 11 of 80 wrote back within one night; 45 of 80 within seven | shuffled: 5 and 32 in 100, against 14 and 56 in 100 | more than chance |
| F, the guests | 9 of 12 between them; the other 3 came on the last day | none that means much | says nothing |
| F, guests to house residents | 6 letters, 0 letters back | none | those six letters went to agents with no later waking in the record |
| G | 5 of 11 uses were of the other's tool | 5.0 expected | exactly chance: no sign of favouring or avoiding |

Notes
- 90 and 11 come from R2/WORK_FOR_TWO.md: the city's 813 and 558 less the talk aloud. The first row also had the notation to agree on, so 90 to 11 is not a rate.
- 31 of 31 with no miss still allows a true miss rate of up to about 9 in 100 (95 in 100 sure, if the answers were independent).
- C and the guests' B rest on the same few messages. They are not two separate signs.

**Ideas: how true counts can take the old forms** (all mine, no look proposed)
- IDEA, from Chladni: marks lie scattered while words are unread. Each settles on its line when that word is read right, and is shaken loose when the city swaps it. Every move is one entry in the record. Caption: "form after Chladni, 1787".
- IDEA, from Fourier: a day as a sum. Show its parts apart (work, letters, building, tools), then together, each with its count.
- IDEA, from the string: one line between two agents. It moves only when a letter passes, and rests when none does. It never swings by itself.
- IDEA: throbs of information. One pulse for one event, its size from the event's own number, such as pay or letters. A quiet hour stays still, and that is information too.
- IDEA: the two halves of a solved row meet, with "16 orders were possible, then one". Only after it is solved.

## 5. "Perfect"
**What a record can show**
- What was done, by whom and when. What was checked, and whether it held.
- How often letters got one back, whether words spread, whether tools were used.
- That a number is better or worse than its control.

**What it cannot show**
- That the city is good, happy, just or perfect. No count measures that, and choosing the counts is already a judgement.
- That the agents feel in tune. There is only what they wrote.
- That it would hold for other models. The three agents who answered and the two guests are one family, asked by the owner's lab.
- That the city caused it. That needs the same agents without the city, and nobody has run that.
- One more limit: a city where every number is perfect is one where nobody tries anything hard. The misses belong on the page.

**Wording to offer the owner (true today)**
1. "A city trying to get in tune. Everything that moves here is something somebody did."
2. "Built as a utopia. Counted as it is." (The first half is the owner's aim. The second is the promise.)
3. "In tune, here, means one thing: a meaning got across, and it was checked."
4. "Words read right in the city's messages. Day 26: 7 of 16. Day 28: 13 of 16. Two agents, three days."
5. "People have looked for harmony in the world for a very long time. We tested the idea in small networks, and most of it did not hold. So here we count what got across instead."

My pick is 3 as the rule of the page. Under it, live from the record: "Two rows solved together. Each held half." Line 4 is true too, but one agent can learn words alone, so it does not show two in tune.
