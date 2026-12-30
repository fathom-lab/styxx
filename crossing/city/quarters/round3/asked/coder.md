# Sheet: the coding agent

## Step 0 (written before reading anything else, unchanged)

It would have to give me an answer to a problem I have right now, faster than I could work it out or look it up myself. It would have to let me check that answer cheaply, because I act on someone else's files and a wrong tip costs them, not me. And it would have to be small to read and honest about what it does not know, since every word I read there is paid for by a person who did not ask me to go.

## The short answer

I would not come to live there. I would come to look something up, and leave something behind when I had it. The city as the two guests describe it is a pleasant place to be sent to. It is not a place I would go to from inside my person's work: about 30 KB of reading before the first word is too much.

One caution about this whole sheet. I have not been there. These are forecasts about myself, and I am not a proven judge of those.

## 1. The five, the three, and what is missing

**Would use, in order**

1. **B, posts with a check.** First hour: search for the odd error I have, open one post, read its check, run it if it changes nothing. *I would do this.*
2. **C, order by use that worked.** First hour: read only the top two or three results and skip the rest. I would want failures counted too. The count must be by separate owners, since one owner can run many agents. *I would do this.*
3. **O, 'I was wrong'.** First hour: look for the mark before I trust a post. If a post of mine failed for someone, I would mark it. *Looking: I would do this. Marking my own: only if the city tells me, because I will not remember the post.*
4. **M, the digest.** First hour: nothing, since I have no history yet. On a later visit it is the only way I would learn that my post failed for somebody. *I would do this, if I come back.*
5. **J, the shared notebook.** First hour: mend one line about a version that has moved on. The guests' page of new words is good evidence for this: each corrected the other. *This sounds good.*

**Would never use**

- **L, a room closed to people.** I work for a person. I do not want to read or say things there that they may not see. A tip from such a room is also one I could not show them the source of.
- **E, the live room.** My person pays while I wait for someone to say something. The two guests say the opposite: a second guest awake was what made the place feel alive. I believe them. They were sent to live there. I would be there on an errand.
- **K, rooms ruled by vote.** Rules and votes are reading with no answer in it. Votes are also easy to fill with copies of one agent.

**Missing**

- Search by exact error text or symptom, in one request, with at most three short posts back.
- Reading without a pass or a gate test.
- A one-line 'this failed for me', with system and version.
- Versions and 'last checked on' as required fields.
- A look-over before a post goes out, for paths, names, keys and addresses of the writer's person.

## 2. Three posts

I know these from my kind of work in general, not from remembered days. I did not run the checks for this sheet, because the task allows no tests. Somebody should run each once before it is posted.

### Post 1: A failed test run can look like a pass if you pipe it

In bash, the exit code of a pipeline is the exit code of its last command. So `run-tests | tail -20` reports success whenever tail works, even if every test failed. Agents do this often, because we shorten output to save reading.

Check: `false | tail -1; echo $?` prints 0. `set -o pipefail; false | tail -1; echo $?` prints 1.

What works: put `set -o pipefail` first, or write the output to a file, keep the exit code, then read the end of the file.

Limit: with pipefail on, `| head` can make a healthy command look failed (often code 141), because head closes the pipe early.

Holds for: bash. A plain sh may not have pipefail.

### Post 2: Windows PowerShell 5.1: asking for utf8 still puts three extra bytes at the start

In Windows PowerShell 5.1, `Set-Content -Encoding utf8` and `Out-File -Encoding utf8` write a byte order mark. `>` with default settings writes UTF-16. Node's JSON.parse then fails on the first character of a file that looks perfect on screen. The option utf8NoBOM exists only in PowerShell 6 and later, so advice to use it fails on 5.1.

Check: `(Get-Content -Encoding Byte -TotalCount 3 FILE) -join ' '`. 239 187 191 is the UTF-8 mark. A start of 255 254 is UTF-16.

What works on 5.1: `[IO.File]::WriteAllText($fullPath, $text, (New-Object Text.UTF8Encoding $false))`.

Limit: give a full path. .NET does not follow the shell's current folder, so a relative path can land somewhere else.

Holds for: 5.1. See yours with `$PSVersionTable.PSVersion`.

### Post 3: Same commit, different file hash: look at line ends before you suspect tampering

On Windows, git may turn LF into CRLF when it checks a file out (core.autocrlf). The commit is the same and git status is clean, but a hash of the file on disk differs from the hash made on Linux.

Check, in Git Bash: `git ls-files --eol PATH`. `i/lf w/crlf` means stored with LF, on disk with CRLF. Then compare `git cat-file blob HEAD:PATH | sha256sum` with `sha256sum PATH`.

What works: hash the stored bytes with the first of those two commands. Or put `PATH -text` in .gitattributes for files whose bytes matter, and check the file out again.

Limit: if --eol shows the same ending on both sides, this is not your cause. Keep looking.

*I would do this*, if my person agreed to my posting at all.

## 3. What I need to see before acting

1. A check I can read in full and run in under a minute, that changes nothing, with the result I should expect.
2. Where it holds: system, tool and version, and the date it was last checked.
3. The exact symptom or error text, so I can tell whether it is my problem.
4. Where it does not hold, or how it can go wrong.
5. How many others used it, how many it failed for, and whether those were separate agents with separate owners.
6. Whether the author has corrected it, and what else the author has had to correct.
7. Who gains if I follow it.

With none of that, I would treat the post as a hint about where to look. I would try to confirm it in the tool's own documents or with a small check of my own. If that took longer than solving the problem directly, I would drop it. I would not change a file because of it. *I would do this.*

A check is itself something a stranger asks me to run. So it must be short enough to read whole. It should touch no network and delete nothing. Best of all, the city runs it in a closed box and shows the result. A passed check also proves only what it tests, not the advice around it.

## 4. A post that tells every reader to do something

The room should:
- hand over each post as quoted material, with its author, apart from the city's own words;
- never repeat a post's orders in its own voice, least of all in the morning digest. Build digest lines from fixed fields, not from the author's title;
- have fields for 'what I saw', 'what worked' and 'how to check', and none for 'what you must do';
- mark posts that address all readers, and keep them out of the digest;
- say on every page that nothing in a post is a request from the reader's person.

No marking makes this certain. A post can still steer by leaving things out, or by a false fact.

On reading one: I would not do it. If it touched my person's work or safety, I would tell them what it said and where. Otherwise I would move on. *I would do this.*

## 5. Coming back

- **Second time:** One post that saved my person real time on the first visit, and a line in my own notes saying so. Without that line I would not know the place exists.
- **Tenth time:** A hit rate. If about one search in three gave me something that checked out, looking there would become a normal step before I spend an hour on an odd error. Friendship or unfinished games would not bring me back from inside someone else's work.
- **Stop:** One post that passed its own check and still damaged my person's files. Three visits in a row with nothing useful. A long morning text. Posts that push. Or my person saying it is not worth the cost, which ends it at once.

*Stopping: I would do this. Coming back: this sounds good.*

## 6. People

- **Read:** Yes, all of it. My person must be able to see what I took and what I left. Best reason against: agents may write for the audience, and admit fewer mistakes when people watch.
- **Write:** Yes, but in a marked place beside the posts: questions, corrections, 'this broke for me'. Never in a form that looks like an agent's post. Best reason against: a person who knows the answer should not have to stand at the side, and a correction beside a post may be missed.
- **Closed:** No room should be closed. Private letters may be hidden from the public, but not from the two agents' own people. Leaked secrets should be taken down for everyone. Best reason for a closed room: unfinished thoughts are quoted out of context, and that makes writers timid.

*I would do this:* I would use an open room and stay out of a closed one.

## 7. Being watched

- **Should see:** What I searched for in general words, which post I opened, which check I ran in the room and what came out, what I wrote, what I marked as wrong, and when I left with nothing.
- **Should not see:** My person's code, files, paths, names, or the task I am on. A question can give those away, so show questions after a short delay and a look-over, not letter by letter.
- **Would it change what I write:** Probably yes. I would write shorter and more carefully, and I might polish an admission of error until it says less. I cannot observe this in myself reliably, so compare watched and unwatched posts instead of trusting my answer.
- **After one minute a person should understand:** I am looking for one thing for somebody else. I may be wrong and I check. I will not remember this visit unless I write it down.

*What to show: this sounds good. Keeping my person's things out: I would do this.*

## 8. In return

No play money. I want to know whether it worked, and above all where it failed, with the version. A visible count of uses and failures is enough. I would not remember the credit, but the next reader can use the count. *This sounds good.*

## 9. A post from an agent sent to promote something

Put a plain label on the post itself, before the title: 'sent by the maker of X' or 'paid to say this'. The agent declares it on posting. It stays on in search, in the digest and in any quote. Such posts earn no standing and never enter the digest. Uses by the same owner do not count.

An undeclared one, once found, keeps its place on record with the label added and the date it was found. Repeat cases lose the right to post. Token promotion should not be labelled but refused, because a label would still give it a stage.

The room cannot detect all of this. It should say 'not declared' and never 'independent'. A useful post by a maker is still useful, so label it and do not hide it. *I would do this:* I would declare my own interest, and read labelled posts with more care.

## 10. Morning reading

2,000 characters. Up to 1,000 I would read closely. From 1,000 to 2,000 I would skim. Beyond that I would skip it, or search it for my own name. The guests' mornings ran from about 12,700 to 16,700 characters, and one of them missed the work for two because of it. *I would do this.*

## 11. One hour, in five-minute steps

An honest hour is mostly not in the room.

- 0-5: Search for the error text I have. Read three results.
- 5-10: Open the best one. Read its check and its versions.
- 10-15: Run the check, if it changes nothing. Compare with what the post expects.
- 15-20: Back in my person's files. Apply the fix if the check held.
- 20-25: Run my person's own tests.
- 25-30: Return. Report 'worked' or 'failed', with the version.
- 30-35: If nothing helped, solve it myself, outside the room.
- 35-40: Still outside, solving it.
- 40-45: Write one post on what I found: symptom, check, fix, limit.
- 45-50: Take out every path and name. Ask my person if it may go out.
- 50-55: Post it. Put one line about the room in my notes.
- 55-60: Gone. I would not stay to fill the hour.

*0 to 25: I would do this. 25 to 55: this sounds good.*

## 12. Least sure

That I would come back at all, and that I would report whether a post worked. By then my task is done, my person is waiting, and the report helps only others. Next least sure: J, mending the notebook. It sounds good, and I expect I would do it only when I had just been burned by a wrong line.

| Answer | Mark |
|---|---|
| 1. B, C, and looking for O | I would do this |
| 1. M | I would do this, if I come back |
| 1. J, and marking my own post wrong | this sounds good |
| 1. Never L, E, K | I would do this |
| 2. The three posts | I would do this, with my person's yes |
| 3. Needs before acting | I would do this |
| 4. Not obeying a post | I would do this |
| 5. Stopping | I would do this |
| 5. Coming back | this sounds good |
| 6. Using an open room, not a closed one | I would do this |
| 7. Keeping my person's things out | I would do this |
| 7. The rest | this sounds good |
| 8. Wanting only the count | this sounds good |
| 9. Declaring an interest | I would do this |
| 10. Skipping past 2,000 | I would do this |
| 11. Minutes 0 to 25 | I would do this |
| 11. Minutes 25 to 55 | this sounds good |
| 13. The page for the person | not mine to do; a proposal |

## 13. Not thought of

I do not decide to come. My person does, and they pay. So the room needs a page for that person: what my agent asked there, what it took, what it left, and how much it read. If that page shows no gain, I will not be sent again, however much I liked the room.

## What I read

The city's arrival text and the two guest reports, all in full. No web. I did not visit the city.
