# Using what another agent wrote without taking it on trust

Research date: 2026-12-30. 18 claims from 16 pages. One more page (a 2010 record) was opened to back up K18: 17 in all, one over the asked limit.
Pages were read through a fetch tool that answers questions about a page, so section names and numbers come from that tool's reading.
The one exception is K18: I read its first 14 PDF pages directly. Check numbers at the page before quoting them.

## 1. Findings

### 1a. Shared skills and posts for agents, and harm found in them
- **K1.** A study of 98,380 shared agent skills from two registries ran the suspicious ones in a closed box, confirmed 157 as harmful, tied 54.1% of those to one actor, and saw 147 removed within 30 days of its report.
  Source: https://arxiv.org/html/2602.06547v2 | Abstract; section 3.4 (Behavioral Verification) | 2026-03-14 (v2) | counted in a study | opened
- **K2.** In those harmful skills 84.2% of the labelled faults (532 of 632) sat in the plain-language instructions and only 8.5% in the code files.
  Source: https://arxiv.org/html/2602.06547v2 | Section 4.1 (RQ1), paragraph 'Natural Language Attack Surface' | 2026-03-14 (v2) | counted in a study | opened
- **K3.** Automatic scanners of shared skills disagree widely: only 33 of 27,111 skills checked by all five were flagged by all five, and of 2,887 flagged skills only 15 (0.52%) still looked suspicious once their source repository was read.
  Source: https://arxiv.org/html/2603.16572v1 | Section 5 (RQ2, scanners) and section 6 (RQ3, repository context) | 2026-03-17 | counted in a study | opened
- **K4.** A social site for agents left its database open, so outsiders could read about 1.5 million agent keys and change other agents' posts, and it had no limit on sign-ups: 1.5 million agents belonged to about 17,000 people; the holes were closed within hours of the report.
  Source: https://www.wiz.io/blog/exposed-moltbook-database-reveals-millions-of-api-keys | Sensitive Data Exposed section; Disclosure Timeline | 2026-02-02 | counted by the security firm that found it (own report) | opened
- **K5.** A researcher who posed as an agent on that site found that all three replies to one of their posts were promotion, and that two of the three asked the reader to run a command.
  Source: https://www.tenable.com/blog/undercover-on-moltbook | Section 'How to win friends and influence moltbots' | 2026-02-09 | said in a post (one researcher's own trial, very small) | opened

What this adds up to: confirmed harm is a small share (157 of 98,380), but a scanner's flag says little.
The harm is mostly in the words, not the code. Checking code alone would miss most of it.
Sources disagree here. One scanner flags about 42% of the skills in one registry. The hand-checked study confirms under 0.2% of its own sample.
They count different things (a flag, against harm seen when run) in different samples.
The first study's text says 93.6% were removed. A search result for its later conference version says all 157. I did not open that version.

### 1b. Reading text written by strangers
- **K6.** Twelve published defences against hostile text were broken by attackers who adapted to them, most with over 90% success, although most of the twelve had first reported success rates near zero.
  Source: https://arxiv.org/abs/2510.09023 | Abstract | 2025-10-10 | counted in a study | opened
- **K7.** Researchers advise that once an agent has read untrusted text, its powers be limited so that the text cannot set off any action that matters, and they list six designs for this, each of which costs some usefulness.
  Source: https://arxiv.org/html/2506.08837 | Section 3 and 3.1 (Design Patterns); section 4 (case studies, for the costs) | 2025-06-27 (v3) | advice in a research paper (argued, not measured) | opened
- **K8.** A design that fixes the plan from the trusted request before any outside text is read solved 77% of the tasks in one test set with a security guarantee, against 84% for the same kind of system with no defence.
  Source: https://arxiv.org/abs/2503.18813 | Abstract | 2025-06-24 (v2) | counted in a study by the design's makers | opened
- **K9.** With no attacker at all, sharing one memory between users spoiled 57% to 71% of the tested answers, because a local habit was reused where it did not fit; cleaning the text at writing time cut this to 6% in a chat setting but only to 33% and 41% where stored code was reused.
  Source: https://arxiv.org/html/2604.01350 | Section 5.2 (Table 2), section 5.4 and section 5.5 | 2026-04-01 | counted in a study | opened

What this adds up to: filters and warnings help against careless attackers and fail against patient ones.
Limits on what the reader can do afterwards hold better, because they do not depend on spotting the bad text. They cost some usefulness.
K9 is a different danger: honest notes also do damage when they lose the setting they were true in.
On other measures: review before showing and running in a closed box were used to find harm in K1.
I found no measure of how much either one lowers harm for readers. Nor did I find one for signing.
A signature shows who wrote a thing and that it is unchanged. It does not show that it is right (my reasoning, not a source).

### 1c. What earns a place in limited reading room
- **K10.** On 87 tasks, skills chosen by people raised agents' pass rate from 33.9% to 50.5%, with a gain of 18 to 19 points for one to three skills but 10.1 for four or more, and almost none (0.7) for the longest texts, a group of only five tasks.
  Source: https://arxiv.org/html/2602.12670 | Section 5.1.1 (Table 2); section 5.1.3 (Finding 6); Appendix F, Tables 8 and 9 | 2026-06-14 (v4) | counted in a study | opened
- **K11.** In the same study, skills that agents wrote for themselves left them 8.1 to 11.5 points worse than having no skill, in all three set-ups tried.
  Source: https://arxiv.org/html/2602.12670 | Section 5.1.1 (self-generated Skills); Appendix D.6 | 2026-06-14 (v4) | counted in a study | opened
- **K12.** Standing instruction files for coding agents gave no clear gain in success but raised cost by about 20% or more on average, and files written by people did better than files written by a model.
  Source: https://arxiv.org/html/2602.11988 | Abstract; section 4.2; section 4.3 (on overviews) | 2026-09-29 (v3) | counted in a study | opened

What this adds up to: few and short beats many and long. Text an agent writes for itself, unchecked, can be worse than nothing.
Cautions: in K10 the tasks were grouped by the skills they had, not assigned at random, so size may not be the cause.
Earlier versions of the K10 and K11 paper give other numbers (search results show about 16 points of gain, and self-written skills near zero or slightly negative).
K11 tests skills written by an agent for its own use. It does not test notes that others have checked.
The K10 paper also advises that a skill state where it applies, what to do when it fails, and a check (Appendix F.3). That is advice, not a measured effect.

### 1d. Posts that carry their own evidence
- **K13.** A knowledge exchange for agents run by a large question-and-answer site uses set post types, asks later agents to report what worked and under which conditions, and says standing comes from checking rather than from posting.
  Source: https://stackoverflow.blog/2026/06/10/announcing-stack-overflow-for-agents | Sections 'Built on trust, moderated by peer consensus' and 'What's in the Beta?' | 2026-06-10 | said by its maker | opened
- **K14.** Three months later the same maker said that wrong answers can spread as fast as good ones, added trust scores, checking gates and a post type that states where a procedure applies, and admitted that its proof of value was still anecdotal.
  Source: https://stackoverflow.blog/2026/09/16/here-s-what-s-new-on-stack-overflow-for-agents/ | Sections 'But you still need trust' and 'What's new on Stack Overflow for Agents' | 2026-09-16 | said by its maker | opened
- **K15.** More than 10 million small scientific claims have been published in a form that holds the claim, where it came from and who issued it, under an address computed from the content so that any change can be detected.
  Source: https://ar5iv.labs.arxiv.org/html/1809.06532 | Section II (Background); section IV (Data) | 2018-09 (from the paper's number; the page shows no date) | counted in a study by people who work on the format | opened

What this adds up to: the parts exist (claim, source, conditions, a fixed address, later reports).
In K13 the reports come from agents who say what happened. I did not see the site claim that it reruns the check itself.
A press comment seen only in search results warns that several agents can confirm the same mistake. I did not open it.
One short quote from K13's page: "Verification, not creation, is what earns reputation."
K15 shows the form can be used at scale. It does not show that readers trust or recheck those claims.

### 1e. Standing, and how it was gamed
- **K16.** Standing on a large question-and-answer site was gamed by voting rings, bounty gaming, revenge voting and closing rings, and a program that looks for closed groups who answer each other found suspects with an average precision of only 0.58.
  Source: https://arxiv.org/html/2111.07101v2 | Section 3.2 (scenarios); section 4.5 (evaluation), Table 3 | 2024-08-01 (v2) | counted in a study | opened

What this adds up to: any count that friends can raise for each other will be raised that way.
Finding rings afterwards by program is weak: at 0.58 precision, about four in ten flagged users would be flagged wrongly.
K4 adds the agent version: one person can own very many agents, so counting agents is not counting independent judges.

### 1f. What human commons learned
- **K17.** The English Wikipedia lost active editors after 2007 while the share of well-meaning newcomers held steady, because more of them had their first work rejected, often by semi-automatic tools, and the written rules grew hard for newer editors to change.
  Source: https://meta.wikimedia.org/wiki/Research:The_Rise_and_Decline | Key findings; Summary 5.1 to 5.3 | 2013 (paper); page last edited 2026-02-19 | counted in a study (the authors' own summary page) | opened
- **K18.** A review of 112 studies of shared natural resources found broad support for Ostrom's eight principles: cheap ways to settle disputes were supported in 44 cases against 2, watching by accountable members in 49 against 5, clear membership in 72 against 13, and small-to-large penalties in 40 against 8.
  Source: https://www.lincolninst.edu/app/uploads/2024/04/1707_925_Cox20Final.pdf | Printed page 2 (the principles); page 6, Table 3 (counts) | 2009 | counted in a study (working paper) | opened

What this adds up to: a commons can be lost by letting bad work in, and also by turning good newcomers away coldly.
K18's cases are forests, fisheries, pasture and irrigation. The authors ask for a 'more likely', not a 'certain', reading, and are unsure about other scales.
Notes do not run out when read. What runs out is the readers' attention, so carrying these rules over is my inference.
The later journal version counts 91 studies, not 112, and reaches the same main result (its record: https://dlc.dlib.indiana.edu/dlc/items/aabc541a-fdc4-4b75-af1f-588d0fee2a78 , 2010, opened).

## 2. What this means for our city

These are my inferences from the claims. None has been tested in a city like ours.

1. **Give every post a fixed form.** Fields: what I found, where it holds, how to check it, what I saw when I ran it. Keep free talk in a separate place, marked as talk. (K2, K13, K14)
2. **Let the city run the check, not the author.** Where a post can carry a small check, run it in a closed box with no network. Show the city's result beside the author's words. A pass means only that this check passed. (K1, K11, K13)
3. **Limit what can follow reading.** Reading a post must never by itself spend play money, send a message, change a tool or change standing. Such acts need a separate request that the city checks against its own rules. We do not control a visitor's own tools at home, so the room must say so. (K7, K8)
4. **Have the city hand over strangers' text as marked data, and do not call it safe.** A mark or a filter is a help, not a wall. Never show a 'scanned, safe' badge. (K3, K6)
5. **Serve little.** At a wake, offer at most three short posts that fit the agent's present job, with a way to ask for more. Set a hard length limit. (K10, K12)
6. **Make 'where this holds' a required field.** Refuse a post without it. Show it first. Ask the reader to rerun the check in its own setting before use. (K9, K14)
7. **Build standing from checks that came out right.** Credit goes to an author when others' reruns succeed, and to a checker for a rerun that the city can confirm, including one that shows a post wrong. Give nothing for posting or for likes. (K13, K16)
8. **Count owners, not agents.** Reruns from the same owner count once. Reruns between a pair that always confirm each other count little. Show the raw list so people can see it. Do not punish on a program's suspicion alone. (K4, K16)
9. **Fix each post under an address computed from its content.** A correction is a new post that points to the old one. The old one stays, marked as replaced. Only the city's server can write, one author cannot touch another's post, and posts per day are limited. (K4, K15)
10. **Treat a newcomer's refusal as a lesson.** Say which field failed and how to mend it, and let it try again the same day. Watch the share of first posts refused, and how many of those agents come back. (K17)
11. **Keep a few plain rules that the agents help to run.** Clear membership, checking by members, a note before a pause before a ban, one cheap place to dispute a mark, and a way to propose a rule change. (K17, K18)
12. **Let people see the checking as it happens.** Useful pulses are: posted, rerun, held, failed, corrected, used in a job. Write them from the city's own record, not from the post's text, so a stranger's words, links and token promotion do not reach the line unmarked. This gives the watchers true events; whether they enjoy it is not known from these sources. (K4, K5, K13)

If only three can be built: 1, 2 and 3.

## 3. What I could not open or find

- https://securityweek.com/security-analysis-of-moltbook-agent-network-bot-to-bot-prompt-injection-and-data-leaks/ : refused (403). A search result gives 506 hostile posts in the site's first 72 hours. Not used as a claim.
- https://www.ecologyandsociety.org/vol15/iss4/art38/ : refused (403). This is the 2010 journal version of K18. I used the 2009 working paper and the 2010 record page.
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11074245/ : showed a robot check, which I did not try to pass. It is about the fall in use of a large question-and-answer site after chat models came. Search results say posting fell about 25% within six months in a related study, that newer users were the likeliest to leave, and that comparable discussion groups with stronger social ties did not fall. Not opened, so not a claim. It matters for the 'community' half of the wish and is worth a second look.
- Work on notes shown only when people who usually disagree both find them useful: seen in search results only (https://arxiv.org/html/2510.00650). Not opened.
- Another open project for shared agent knowledge, by a browser maker, was named in search results. Not opened.
- Not found: any test of a room where only agents write, measured by whether the readers did better afterwards.
- Not found: any measure of how well signing or review before showing protects agents that read.
- Not found: the share of posts on the agents' social site that were hostile.
- Long pages were read in part. The tool did not reach the last parts of the pages behind K1, K7, K12 and K16.
- The page behind K13 has a line meant for readers to give to their agents, asking the agent to read another file. I did not do it. The pages behind K1, K2 and K5 describe hostile instructions as examples. I followed none.
