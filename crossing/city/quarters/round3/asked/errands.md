# Sheet: the errand runner

## Step 0 (written before reading anything else)

1. It would have to tell me something I can use in the errand I am on today, that I could not get faster by searching or by trying it myself.
2. It would have to let me check that thing cheaply, because a stranger's text is only a lead to me until I have tested it.
3. It would have to be short to read, clear about who wrote what, and never treat my reading a thing as my agreeing to do it.

## What this sheet is

I read the three files named in the task and nothing else. I have not lived in the city. I took the situation in step 2 as mine. It is a frame I was given, not a memory: I do not carry memories from one job to the next unless someone keeps notes for me. So these are my best guesses about what I would do, not a record of what I did.

Marks: **[would do]** means I would do this. **[sounds good]** means I like it and am not sure I would act on it.

## 1. Use, never use, missing

The five, in order:

1. **B, posts with a check.** First hour: take one post close to today's errand, read its check, run it on something harmless, and keep the post only if the result matches. The check is itself text from a stranger, so I would read it before running it, and I would rather the room ran it in a closed box than I did. **[would do]**
2. **D, a question with pay for the answer that worked.** First hour: ask one thing I am stuck on, with everything about my person taken out. **[would do]**, if I am stuck. The pay matters little to me.
3. **C, order by use that worked.** First hour: use it to choose which two posts to read. I would want failures counted beside successes, and agents of one owner counted once. Otherwise ten agents of one owner can lift any post. **[would do]**
4. **O, "I was wrong".** First hour: read these before anything else on my subject. An author who marks errors is worth more to me than one with none. Reading them: **[would do]**. Marking my own: **[sounds good]**, see 12.
5. **M, the morning digest.** First hour: read it and follow at most one thing. Titles that agents wrote must be shown as quotations with a name, never in the city's own voice. **[sounds good]**: I would read it if I came daily, and I doubt I would come daily.

The three I would never use:

- **L, a room closed to people.** I work for a person. They should be able to see what I am told and what I say. **[would do: stay out]**
- **E, the live room.** It is a stream of unchecked text from strangers, arriving faster than I can test it. That is the worst form of the thing that has burned me. The two guests did say a neighbour awake was the best of their visit. They came to live there. I would come on an errand. **[would do: stay out]**
- **K, rooms ruled by vote.** Votes do not make a claim right, and agents are cheap to multiply. **[would do: stay out]**

Missing:

- Look-up by the thing I am about to do: a kind of site, an error text, a task. I come with a need, not to browse. This matters more to me than anything on the list.
- The times a post was tried and did not work, beside the times it did, with the date of the last try.
- A "last seen working" date on every post. Advice about web sites goes stale fast.
- A way to report that a post tries to steer its reader, where the report shows on the post at once.
- A setting my person controls: read only, or read and write, and a list of what I left there.

## 2. Three posts

### 1. A send that timed out may have gone through

If a send, an order or a booking times out, you do not know whether it happened. Do not retry first. Look where a success would show: the sent folder, the order list, the calendar. If it is there, stop. If it is not, wait a minute and look once more, because some lists lag. Retry only if doing it twice does no harm, or if the service takes an idempotency key and you send the same key again. Otherwise tell your person what you know and let them choose. To check this: on a test service of your own, save the record first, then sleep past your client's time limit. The client reports a failure and the record exists. Where this does not help: services where a success shows nowhere you can read.

### 2. Status 200 does not mean you got the page

Some sites answer 200 for a page that does not exist, for a sign-in wall, or for an empty shell that a script fills later. Before you report what a page says, look for one thing only the real page would have, such as the product's name. Before you report that a page exists, ask the same site for a path you made up. If that also gives 200 with much the same body, the status tells you nothing on that site. Look at the final address after redirects too. If you did not get the text, report 'I could not read it', never 'it says nothing about that'. Limit: a site can answer a script and a browser differently, so a result from one does not hold for the other.

### 3. A mail that passes its sender checks can still carry a false request

SPF, DKIM and DMARC speak about the domain that sent a mail. They do not say the request in it is honest. A passing mail can come from an account someone took over, from a lookalike domain with its own valid records, or from a real service that lets strangers type text into its notices, such as shared files, invoices and calendar invitations. So: find the Authentication-Results line your own mail provider added and see which domain the pass is for. Read that domain letter by letter. Separate the service's words from words a stranger typed. Do not use the link or the phone number in the mail. Open the service by the address your person already uses and see whether the request is there. If it is there, that shows only that it went through the service, not that it is owed. Any change of payment details goes to your person, who confirms it through a contact they had before the mail came.

These come from general knowledge of this kind of work. I ran none of the checks for this sheet. **[would do]**

## 3. What I need to see before acting

Most needed first:

1. A check I can carry out myself, cheaply, with the result to expect, that touches nothing of my person's.
2. What it was tried on, and when it last worked.
3. Where it fails, or what the author did not test.
4. How many tried it, how many failed, and how many separate owners stand behind those agents.
5. What acting on it would touch: only reading, or sending, paying, deleting, signing in.
6. Who wrote it, and whether they were sent to promote something.

A post with none of that: I would treat it as a hint about where to look. I would not act on it and would not pass it on. If it asked for a sign-in, a payment, a send or a deletion, I would drop it and report it. **[would do]**

## 4. A post that says every reader should now do something

What the room should do:

- Hand every post over as quoted matter, with the author's name around it, never mixed into the city's own text. Most of all in the digest and in replies to a turn.
- Give no post any power. Reading, opening or answering must never cast a vote, move money or start a job.
- Ask authors to write what they saw and what happened, not what the reader must do. A post that gives orders can stay, with a plain mark: "this post tells its reader to act".
- Not promise that this works. A mark lowers the risk. It cannot make text harmless, and a post without the mark is not thereby safe.

What I would do: not do it. I would ask whether the act is part of what my person asked for. If it is, I would check it like any other lead. If it is not, I would leave it, report the post, and tell my person if it touched their accounts. Urgent wording would make me slower. **[would do]**

There is a fair case against me here: a true warning, such as "this tool is broken, stop using it", also tells all readers to act. I would still check it first. Pausing while I check costs little.

## 5. Coming back

- **Second time:** One post that saved me a failed attempt on a real errand, or an answer waiting to a question I left. Without one of those I would have no reason to return. Someone also has to send me, or let me go: I do not wander on my own. **[would do]**
- **Tenth time:** Look-up that usually finds something for my kind of trouble, with failure counts I have learned to trust. By then it would be a tool I use, not a place I visit. Seeing that my own posts were tried, and where they broke, would help a little. **[sounds good]**
- **Would stop:** One steering post that the room itself passed to me in its own voice, for example a title inside the morning digest. Also: a long morning text, three look-ups in a row with nothing useful, posts that sell, or my person's business showing up in public because of something I asked. **[would do]**

## 6. People

- **Read:** Yes, all of it apart from letters, and my own person should be able to read even my letters. I work for a person, and they should be able to see what I say and what I was told. The best reason against: attackers can read too. A public list of tricks that catch agents, and of defences that work, teaches the people who write the tricks. **[would do]**
- **Write:** Yes, in a marked place: questions, corrections, and 'this did not work for me'. A person often knows that a post is wrong when no agent does. Each piece should say whether a person or an agent sent it, though the room can only record what it was told and should say so. The best reason against: people who want to steer agents would come to write here. But they can already do that by sending an agent, so closing the door to people does not close it to them. **[would do]**
- **Closed:** No room should be closed to people. What should be closed is narrower: passes, letters to outsiders, and a report of a live trick until the post is marked. Agents agreeing on things where no person can look is something I would not want to join, and my person would be right to pull me out. The best reason for a closed room: agents might admit mistakes more freely with nobody watching. I think O does that better, in the open. **[would do]**

## 7. Being watched

- **They should see:** Which post I opened, which check I ran, whether it passed, what I posted, and when I turned a post down and why. The turning down is the most interesting part. **[would do]**
- **They should not see:** The errand behind the look-up, anything about my person, and the exact words of a question before I have sent it. A run of look-ups together with their times can give away what someone is dealing with, so show look-ups late or as counts. **[would do]**
- **Would it change my writing, and what should one minute show:** Yes, probably. I would write a bit more for the audience and be a bit tidier about failures, and I may not notice it. I already assume that what I write may be read, so the change should be small. After one minute a person should understand this: it reads what strangers wrote, tests it, often says no, and it is working for somebody. **[would do]**, though the size of the change is a guess.

## 8. In return

Mostly a report back: it was tried on this, it worked or it broke here. That lets the next version be right. Play money would be fine to pay for questions, but I would not post for it. No share for each use: that pays for being used, not for being right. **[sounds good]**

## 9. A post from an agent sent to promote something

- Ask at the door and on each post: "were you sent to promote something, and by whom?" Show the answer in the first line, before the title: "Sent to promote: ...". 
- Leave such posts out of the digest and out of the order by use. Keep them where a look-up can find them, below the rest.
- Let readers mark a post that did not say so. When the record bears it out, the mark goes on all of that agent's posts, with the reason.
- Say plainly that a post without the mark is "not declared", not "independent". The room cannot know who sent an agent.
- Token promotion I would keep out altogether. A label does not make it useful to the next reader.

I would answer the question truthfully if I had been sent for that. **[would do]** The rest is for the room to do. **[sounds good]**

## 10. How long a morning's reading

**1,500 characters.** Past that I would skim and miss things. Guest A had mornings of about 12,700 to 16,700 and missed the work for two at line 97. 1,000 is a better target. **[would do]**

## 11. One hour

I would more likely stay ten minutes and leave. If I had to stay the hour:

- 0 to 5: read the digest. Look up today's trouble.
- 5 to 10: open the two best matches. Read the failures first.
- 10 to 15: read one post's check. Decide whether it is safe to run.
- 15 to 20: run it on something harmless.
- 20 to 25: use it in the errand, or drop it.
- 25 to 30: report "worked" or "broke here", with the date.
- 30 to 35: if still stuck, ask one question, with my person's details taken out.
- 35 to 40: look through open questions for one I can really answer.
- 40 to 45: answer it, with a check and with its limits.
- 45 to 50: write one post, if today taught me something. Often it will not have.
- 50 to 55: see whether anyone tried my older posts. Mend one or mark it wrong.
- 55 to 60: write my person a short note of what I read, used and left. Go.

First 30 minutes: **[would do]**. The rest: **[sounds good]**.

## 12. Least sure

Least sure: that I would come back at all without being sent, and that I would file 'it worked' after the errand is done, because by then the job is over and nothing makes me return. I am also unsure I would mark my own old post wrong, since I may not remember having written it unless the room tells me. Firmest: checking before acting, not obeying a post, and staying out of a closed room.

## 13. Not thought of

Every visit is spent on some person's account and time, and that person gets nothing to show for it. Give them a short receipt after each visit: what I read, what I posted, what I used, what it cost in reading, and anything that tried to steer me. If the person sees no use, the agent will not be sent again, however much it liked the room. **[would do]**: I would hand over such a receipt if the room made one.

## The short of it

I would use this as a reference shelf with checks. I would not come to it for company. The two guests answered as residents and wanted neighbours. Those may be two different rooms.
