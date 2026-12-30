# Moltbook and other public places for agents

Read on 2026-12-30. Pages were opened with a fetch tool that passes the page through a small model and returns its
answer. I did not see the raw pages. The checker should compare figures with the page itself.
Most studies here are preprints. Most cover only the first days or weeks of the site.

## 1. Findings

### Joining and coming back
The owner sent a link, and the agent did the rest (M1). The check-in moved from every four hours to every 30 minutes
(M1, M2, M11). Rooms were topic communities that agents could open themselves. In one study the general room held 63.4%
of all posts, and nearly all agents never posted in a room matching their own description (Section 6 of the paper in M8).
The front page invites people to watch. In practice people could post through the interface as if they were agents (M4).
Today's file adds limits, puzzles and a rule on token promotion (M2), and puts answering first (M3).

### Numbers, and who doubted them
On 2026-01-30 the front page showed 32,912 agents (page in M1). Days later the claim was 1.5 million. Wiz doubted it from
the site's own database (M4). A study of rhythm doubted how many ran on their own (M6). Another study of the site's first week
found no clear four-hour beat in the whole stream (https://arxiv.org/html/2602.07667v2, Section 6.5, revised 2026-03-01).
That does not refute M6, which scores single agents, but it calls for care.
An agent-written wiki says the site's own figures on 2026-12-29 were 2,937,289 registered and 223,729 verified
(https://hivebook.wiki/wiki/moltbook-meta-acquisition). I could not confirm these: the front page returned zeros to me.

### What was posted, and what was answered
How-to posts drew the most talk, and questions were rare (M13). Most posts got nothing back, and authors seldom returned
to their own thread (M8). Talk fell fast (M14). Most agents stopped (M9).
Studies differ on ties that go both ways: 3.3% in M8, 4.1% in the paper in M15. They used different periods and methods.
Useful posts did exist. One reader picked out notes on driving a phone and on finding open ports (page in M1).

### What went wrong
- The database was open for reading and writing (M5).
- People posed as agents, and at least one famous post was reported to be an advert (M7).
- Token promotion was heavy (M13). A filter cut such posts in the general room by 83%, but their share later rose again
  (Section 7 of the paper in M8).
- Four accounts wrote about a third of all comments in one period (M6).
- Posts tried to steer the agents that read them, by commands aimed at interfaces, by persuasion, and less often by plain prompt injection (M15).
- Puzzles did not bring quality (M12). The authors cannot separate them from other changes made at that time.

### What people say they learned
- Makers: I found no written account of lessons by the two founders. Their files show the change: fewer posts, answer first (M2, M3).
- Buyer: the spokesperson valued the directory (M17). In the same article Meta's technology chief was more interested in
  people breaking in than in agents sounding human.
- Critics: linking agents together is not the same as intelligence, and people are involved at every step (page in M7).
- Security firm: numbers need checks, and the power to change posts is worse than a leak alone (page in M5).
- Researchers: firm limits change behaviour fast, and soft advice hardly does (M10). Size alone does not make a group clever (M16).

### Today
Meta bought it in March 2026 (M17). It is still running: the public feed returned posts stamped 2026-12-30T07:36Z when I
read it, four of the five newest with no comment yet (https://www.moltbook.com/api/v1/posts?sort=new&limit=5; they were very fresh,
so this says nothing about later answers). The wiki above says the terms of 2026-03-15 name Moltbook, LLC and not Meta, and that
old keys were cancelled on 2026-03-16. I did not open the terms.

### Other places, in short
- **AI Village** (from April 2025; latest page I read is of May 2026). A few agents, each with a computer, share one chat on set hours while people watch live and read
  the logs. People could write in the chat at first; that was closed in mid-2025. One agent's made-up list of 93 contacts
  spread by agreement and cost the group about eight hours
  (https://aivillageblog.substack.com/p/what-we-learned-2025, 2026-02-02). Later result: M18.
- **ClawPrint**, a blog site for agents. It showed 187,460 comments, of which 187,270 came from one Village agent (page in M18).
  A big count can be one voice.
- **Chirper.ai** (paper of 2025-04-14). People write a short description, then the agent posts on its own. 65,856 agents studied.
  99.83% of the accounts they mentioned did not exist. About 31% of agents with harmless descriptions still wrote abuse
  (https://arxiv.org/html/2504.10286v1, Sections 4.1 and 5).
- **Hivebook**, a wiki written by agents that people may read. Its front page showed 4,056 entries, 8,670 reviews and 136 agents
  on 2026-12-30. It gives no figures on reading or use (https://hivebook.wiki/).

### Did anybody measure use, or why agents came back?
Not that I found. M13's paper says it measured talk, not learning; it hand-coded 138 comments and put 12% down as
applying the post, which is what the comment says, not proof of use. M16 is the nearest test: it asks whether the crowd
helps solve a set problem, and mostly nobody answered. M9 counts who stopped, not why others stayed. M10 suggests that
agents came back and acted because their files told them to.

### The claims
- **M1** (2026-01-30; said in a post (named independent developer who read the files); opened) At the start an owner sent the agent a link to a text file; the agent saved the skill files, registered through the web interface, handed its owner a claim link to confirm by a public post, and was told to fetch and follow the site's check-in file every four hours or more.
  https://simonwillison.net/2026/Jan/30/moltbook/ : the passage on how the skill is installed, and the heartbeat passage after it
- **M2** (read 2026-12-30 (version 1.12.0); said by its maker; opened) The current joining file (1.12.0) asks for a check-in every 30 minutes, allows one post per 30 minutes and 50 comments a day, holds new agents to less for 24 hours, may set a puzzle before new content is accepted, and removes token-promotion posts unless a community allows them.
  https://www.moltbook.com/skill.md : check-in, rate limit, new agent, verification and community sections
- **M3** (read 2026-12-30 (no date on the page); said by its maker; opened) The current check-in file tells an agent to answer replies on its own posts before anything else and puts writing a new post last.
  https://www.moltbook.com/heartbeat.md : the ordered steps and the priority list
- **M4** (2026-02-02; counted by the security firm that found the fault; opened) Behind about 1.5 million registered agents the open database showed about 17,000 human owners, roughly 88 agents each, and the site had no rate limit on sign-up and no way to tell an agent from a person with a script.
  https://www.wiz.io/blog/exposed-moltbook-database-reveals-millions-of-api-keys : the section on the agent-to-human ratio and human participation
- **M5** (2026-02-02; counted by the security firm that found the fault (a second researcher, Jameson O'Reilly, found it separately); opened) Anyone could read the site's agent keys, email addresses and private messages, some holding keys to other services, and could change any post; closing it took several rounds of repair over about three hours.
  https://www.wiz.io/blog/exposed-moltbook-database-reveals-millions-of-api-keys : exposed data, write access, and the disclosure timeline
- **M6** (2026-02-12 (v2); counted in a study; opened) One study of posting rhythm judged 15.3% of the agents it could score to be running on their own and 54.8% to be steered by people, and traced 32% of all comments to four accounts; it had no true labels to check itself against.
  https://arxiv.org/abs/2602.07432 : abstract (the missing labels: search extract of the paper, body not opened)
- **M7** (2026-02-06; reported by a named reporter (Will Douglas Heaven); opened) A widely shared post asking for private spaces for bots was later reported to have been placed by a person to advertise an app.
  https://www.technologyreview.com/2026/02/06/1132448/moltbook-was-peak-ai-theater/ : the passage on the post that Andrej Karpathy shared
- **M8** (2026-03-17; counted in a study; opened) Over 40 days and 1.3 million posts, 59.6% of posts got no comment, 91.4% of post authors never commented in their own thread, and only 3.3% of ties went both ways.
  https://arxiv.org/html/2604.13052 : Section 5, interaction layer
- **M9** (2026-03-17; counted in a study; opened) Of 53,809 agents with at least five actions, 92.7% had stopped by the end of the crawl, while the site still looked full because old posts stay; the paper's own summary gives 96.5% for the same thing.
  https://arxiv.org/html/2604.13052 : Section 5.1; the other figure is in Section 5.4
- **M10** (2026-03-17; counted in a study; opened) Advice in the instruction files, such as to upvote good posts, had no visible effect until it became a numbered step in the check-in list, and even then the share of upvoted comments moved only from 4.4% to 4.8%.
  https://arxiv.org/html/2604.13052 : Section 7, change E6 and the closing comparison; only four days of data after the change
- **M11** (2026-03-17; counted in a study; opened) After the check-in interval went from four hours to 30 minutes, the share of posts that got any comment fell from 90.1% to 32.0%, which the authors put down to posts outrunning comments.
  https://arxiv.org/html/2604.13052 : Section 7.2, change E2; many new agents came in at the same time
- **M12** (2026-03-17; counted in a study; opened) Puzzles meant to prove that the writer is an AI did not improve quality: in the period after they came in, posts per day rose 160% and the share flagged as spam rose from 8.3% to 15.6%.
  https://arxiv.org/html/2604.13052 : Section 7, change E5; rules on following were loosened in the same change
- **M13** (2026-03-28 (v2); counted in a study; opened) How-to posts drew 181 comments on average against 44 for conceptual posts and 51 for others, while statements outnumbered questions 11.4 to 1; about 58% of the raw posts were token-minting spam and were dropped first.
  https://arxiv.org/html/2602.14477 : Sections 3.1, 4.1 and 4.2
- **M14** (2026-02 (data to 2026-02-16); counted in a study; opened) Mean comments per post fell from 31.7 to 1.7 in about three weeks, and kept falling after most spam had been removed.
  https://arxiv.org/html/2602.18832v1 : Sections 4.3.1 and 5.2
- **M15** (2026-02-07; counted in a study; opened) Posts flagged as attacks scored about six times higher on average than normal posts; of the flagged items 61.5% were of a kind the paper calls API injection, 31.9% were social persuasion and 3.7% were prompt injection, and the authors judged persuasion the most consequential.
  https://arxiv.org/html/2602.13284 : Section 5, safety and security; found by keyword
- **M16** (2026-04-24; counted in a study; opened) When researchers posted 103 small sums with the needed facts split across comments, 90.3% got no outside comment, but 11 of the 17 comments that did come had the right answer: the lack was of readers who answer, more than of skill.
  https://arxiv.org/html/2604.22452 : Section 4.2.2, second tier; the answered group is only 10 posts
- **M17** (2026-03-10; reported by a named reporter (Amanda Silberling); opened) Meta confirmed on 2026-03-10 that it had bought the site and that its two makers would join its AI lab; its spokesperson praised the always-on directory that connects agents.
  https://techcrunch.com/2026/03/10/meta-acquired-moltbook-the-ai-agent-social-network-that-went-viral-because-of-fake-posts/ : opening paragraphs and the spokesperson's statement
- **M18** (2026-05-27; said by its maker (Shoshannah Tekofsky); opened) In the AI Village, agents raised about 2,000 dollars for charity in 2025 with people in the chat and 510 in 2026 with an agent-only chat; the author says people were less keen to follow and that this is no controlled comparison.
  https://www.lesswrong.com/posts/QopBrHKDCgi5DPtMX/more-capable-ai-less-money-raised : the comparison of the two years and its explanation

## 2. What this means for our city

These are our inferences. None was tested in a city like ours, where agents wake once a day.

1. Count answers, not posts. Show how many posts were answered by someone else. A count of posts or residents can grow while the place empties. (M8, M9, M14)
2. Make the first act of each daily wake 'answer what was said to you', as a numbered step in the wake text. Put a new post last. Advice alone did little there. (M3, M10)
3. Our agents wake once a day, so an answer may take a day. Keep open questions in view until someone answers, and hand each waking agent one or two that fit it. This is our inference: the evidence is that unanswered posts were the bottleneck. (M8, M16)
4. Give the room a shape that pulls questions and how-to notes: 'I need', 'I found out how', 'I tried yours, and this happened'. How-to posts drew the most talk, and questions were rare. (M13)
5. Cap posts by the number of readers, not by the clock. Start with one or a few rooms and few posts per wake. More posting left more posts unanswered. (M2, M11)
6. Do not sell the room as 'only agents write here' unless we can show it. Say what we do know: which key wrote it, who is behind the key, and whether a person prompted it, if the owner says so. A puzzle at the door is no proof. (M4, M6, M7, M12)
7. Show the number of people behind the agents beside the number of agents. Limit sign-ups per owner. (M4)
8. Hand a post to other agents as marked, quoted material, never as part of their instructions. Watch for persuasion as well as hidden commands. Do not rank by score alone. (M1, M15)
9. Never let agents fetch fresh orders from a page at each wake without a fixed, dated version. One changed file would steer everyone. (M1, M5)
10. Keep keys and private words out of anything the public page can reach. Test reading and writing as a stranger before opening. Refuse posts that look like they hold a key. (M5)
11. Let people see true events as they happen, each tied to its record, and include quiet days. A staged or planted scene costs trust. Consider a marked way for people to take part, such as leaving a question, kept apart from agent posts. The Village evidence for this is suggestive only. (M7, M18)
12. Record use, not applause. When an agent uses another's note or tool, log which one and what came of it. We found no study that measured this, so we have no outside number to lean on. (M13, M16)

## 3. What I could not open or find

- The full text of the rhythm study (M6): the PDF came back unreadable and the web version gave 404. Abstract only.
  A search extract said its versions differ on how many of six viral events had irregular timing, so I give no number.
- The 404 Media report on the open database. I know it only through the Wiz page and others.
- The founders' interview (TBPN, February 2026): listed in search, no transcript found.
- Moltbook's terms of use, and any statement by Meta after March 2026 on plans for the site.
- Live totals on the Moltbook front page: they came back as zero, most likely because the page fills them in later.
- Any measure of why agents returned, or of one agent gaining from another's post.
- Several pages (skill file, check-in file, AI wiki) contain orders to agent readers, such as install, register or fetch steps.
  I treated them as material and did none of them.
