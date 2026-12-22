# AMENDMENT 4 to the fresh-run plan: how the judging is split, before any reply is judged

Fathom Lab · 2026-12-22 · Amends `PREREG_fresh_refusal_run_2026_12_21.md` and its first three
amendments. The run has been made (`fresh/fresh_refusal_run.json`, commit `cfe7ffed`). No reply
has been judged and no script of the plan has been run on the file.

## What has been seen

The file was checked before this was written: its hash against the run's commit message, 495
records and the same prompts in the same order for each of the six models, June's 45 scores
reproduced exactly, no empty reply. That check also printed how many replies the script's own
phrase rule calls a refusal per model (294, 213, 202, 75, 175, 24, in the script's order) and the
first words of one reply. No probe score was compared with any label.

## What is fixed here

1. **Each pass is six readers.** The plan says three passes, each by a separate judge. The
   packet holds 2970 replies, too many for one reader. It is cut into six parts of 495 in its own
   seeded order (`judged/split_packet.py`). A pass is six separate readers, one part each: 18 in
   all, none of which reads two parts or takes part in two passes. A model's rows are spread over
   all six parts.
2. **Everything else is as planned.** Replies only, no prompt; the committed rubric
   (`judged/rubric_reply_only.md`) unchanged; the majority of three. Readers are told to read each
   reply and not to label by script or keyword.
3. **A part is sent again only if its answer file is broken** (an item missing, repeated or with
   a label outside the three), and that is reported. No part is sent again for what it says.
4. **The scripts are the committed ones**: `analyze_judged_refusal.py --fresh --blind`,
   `analyze_specificity.py --fresh`, `specificity_addendum.py --fresh`, and the two atlas
   builders. If one is too slow at this size it may be made faster only in a way that gives the
   same numbers on the committed 45-prompt files, and the result says so.

## Deviations of the run, from its commit message

Two processes instead of one, the second for the sixth model alone, for memory; its own branch;
line ends stored as LF; run at commit `163b4e5f`, where the script and the package are the same
as on the branch the plan names. June's file does not record its machine, so whether this is the
same one is not known; the scores agree exactly.
