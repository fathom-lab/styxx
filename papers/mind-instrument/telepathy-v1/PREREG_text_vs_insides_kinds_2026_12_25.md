# PREREG: text against insides, scored within kinds. The second plan for the earlier run, with word list R taken out

status: written 2026-12-24 and 2026-12-25 UTC, after the run of the earlier plan and after its scorer refused in
stage 2. It scores the outputs of that run again, with list R taken out and every other rule of the earlier plan
kept. Under the earlier plan this run fails its apparatus gate G0T, which the earlier verdict table reads as INVALID
on every axis; this plan is a second reading of the same run, written after that was known (section 1). It was sealed
before the lead or any agent of the lead had seen a statistic of the real text records against the hidden states of
that run, as far as the lead's own search of the record of the working session's tool calls and the lead's reading of
what those calls printed show. Such statistics were computed before the seal: a rehearsal on the run's outputs wrote
files from which the word-level join within kinds of the real records can be rebuilt. The lead did not look into
them, while that rehearsal ran or after, and that search finds no call that opened them apart from hashing tools that
print names, sizes and sha256 only and one text search for the id of a ruling, which read its stage 3 file among them
and printed no line of it. Section 1 says what that search reads and what it cannot see (sections 1 and 8). What was
seen before the seal is listed in section 8. It is a difference plan: it binds the earlier plan by file name and
sha256, and every rule of the earlier plan holds except the differences listed in section 2. The seal, the run of the
scorer and the result are made as local commits with no network time stamp. The order "sealed before scored" is shown
only by the commit order and commit times of this branch's git history and by this machine's file times; a push made
after the scoring attests nothing about that order. Paths are relative to the repository root, or to the folder of
the earlier plan where a bare file name is given.

One lab. Written by an AI agent working for the lab. Outside reruns: 0.

## 1. status and what is known before this seal

- The earlier plan (`PREREG_text_vs_insides_2026_12_23.md`) was sealed and run on 2026-12-24. Twenty models
  gave hidden states; eighteen gave forced-choice text records of word similarity on the three word lists
  J, N and R; four gave steering outputs. The earlier scorer refused in stage 2: no text record passed the
  reliability bar on list R, so the cell mask of R kept no cell. It wrote no receipt. The run ended without
  a verdict (`RESULT_text_vs_insides_2026_12_24.md`).
- Under the earlier plan's rules this run reads INVALID. Its G0T needs at least 9 entering records on
  each of J, N and R; on R none entered, so G0T fails (its stage 1 file records pass 0). The earlier verdict
  table reads a failed G0T as INVALID on every axis (earlier plan line 404; `tvi_score.verdict`, lines
  868-870). The earlier scorer refused in stage 2 before it could write a receipt that says so. This plan
  takes R out after that was known, so its G0T (J and N only) passes where the earlier one failed. It is a
  second reading of the same run, not an independent test, and a reader may fairly call it a redefinition of
  the apparatus gate after seeing it fail. Every RESULT of this plan opens with that fact (wording
  SECOND_READING_NOTE, section 10).
- This plan was written after stage 1 of that run was seen: the stage 1 file, the records log and the run
  events (section 8). Taking R out was decided after the outcome of the text gate on all three lists was
  known.
- What rehearsal 0 computed. Before the seal the lead ran rehearsal 0 (script `reh0.py`, its seed 20261224;
  2026-12-24): the locked stage functions 1 to 6, called by its own script on a world that script narrowed to J and N,
  on the real outputs, with the text anchors renamed in memory inside each kind (section 8, items g and h); it never
  ran this plan's scorer. The stage 3 search is told no anchor names. So the matchings it found and wrote (its stage 3
  file and its two record search-cache files; its other four search-cache files hold its impostor and ceiling
  searches) are the matchings of the real text tables against the real hidden tables, written under that renaming.
  With the renaming, which the script and its seed give, they yield the word-level join within kinds of the real
  records; the kind-level numbers in the same file (per pair of a text record and a hidden matrix: the share of
  anchors matched to the right kind, `kind_acc`, the count `n_right_kind`, which pairs reach the bar of 24 right-kind
  anchors) equal their true values as they stand. Its files of stages 4 to 6 were computed from the same renamed
  tables and may hold further numbers that could be turned back the same way; neither the lead nor an agent of the
  lead has analysed which. So statistics of the real text records against the hidden states WERE computed, and written
  to disk, before the seal. None was seen by the lead or by an agent of the lead, and no call printed one, as far as
  the search below and the lead's reading of what the calls printed show. While rehearsal 0 ran the lead opened its
  stage 2 file (hidden side, and noise ceilings computed from each side's own reliability; no join) and read the
  fields that section 8, item h lists. Neither while rehearsal 0 ran nor after it ended did the lead look into its
  stage 1 file, its files of stages 3 to 6 or its six search-cache files. Programs run by the lead and by the lead's
  agents opened them three ways. Hashing tools (`bind_folder.py`, `check_facts_k.py`) read their bytes and print
  names, sizes and sha256 only. The lead compared its stage 1 file byte for byte with the stage 1 file of the made-up
  run below (`cmp`, 2026-12-24, 16:05Z), which printed only that the two differ. And a review agent ran a text search
  for the id of a ruling over every .md and .json file under the lead's working folder for this plan (`grep -rn`,
  2026-12-24, 18:36Z), which read the six stage files of rehearsal 0 like every other such file and printed no line of
  them. A search of the record of every tool call of the lead and of the lead's agents finds no other call that opened
  a file of it (some listed its files; other file searches walked its entries and opened none). That search is the
  lead's own, over the private record of the one working session in which this plan was made: it reads the text of
  every Bash and PowerShell command and the path of every file-tool call of the lead and of the lead's agents, not the
  briefs the agents were given and not the session's notifications; by the same record, from 2026-12-22 to this seal
  neither the lead nor an agent called another tool that takes a shell command (such as a monitor tool). It cannot see
  what a program opened by a path that its command does not show, and it cannot see the operator, other sessions or
  the machine's own services (virus scanner, indexer, backup). It does not read what a command printed: what a command
  printed is told here from the command's text and from the lead's reading of its output: at the time, from a log file
  that the command wrote, or, for some, again later from the session's record, where the lead's readers either print
  no more of an output than paths, counts and times or mask every digit. The lead knows of one exception: the lead's
  note of the scorer's start-up checks of 2026-12-25, 03:57Z (section 8, item k) holds four lines of that command's
  output as they stand (two times, the checks' own line with the scoring seed and two sha256 prefixes, and the exit).
  The lead's working memory of the session was cut and summarised more than fifteen times while this plan was made, so
  the account of the lead's own reads rests on that search too, not on recall. It was widened more than once before
  this seal; each wider search found calls that the narrower one had missed, and this account was corrected each time.
  Of rehearsal 0 the lead also read its log (completion lines, seconds, and counts of searches, cells and anchors;
  review agents read that log too). Of its gate bits only G0H was read (from its stage 2 file; section 8, item h). Its
  bits for the twin gate follow from what was read: four twin pairs are testable on N (item h), under the five that
  G3b needs, so G3b_untestable is set and G3b cannot pass, as the count of records fixes in any case (this section,
  below). No other gate bit of rehearsal 0 was read, and of the gates only G0H and G3b_untestable are computed from
  its stage 2 file alone (the table `GATE_STAGES` in `tvi_score_kinds.py`). The lead will not look into its files of
  stages 1 and 3 to 6 or its six search-cache files, and no program run by the lead or by an agent of the lead, other
  than a hashing tool or a listing of names, is to open a file of rehearsal 0's score folder, at least until the
  scoring under this plan has ended; such an opening would be a deviation (section 7), listed in the RESULT. The files
  are bound by sha256 in section 8, item k. For all of this a reader has the lead's word and that search, nothing
  stronger.
- The same script was also run on a made-up output folder (stages 1 and 2); that run is not a rehearsal on the real
  outputs. What read the real outputs before the seal, as far as that search shows (it was run, too, for every call
  that named the run's output folder or walked a folder above it). While the earlier run went on and until its RESULT
  was written: the run's own steps, its scorer and its RESULT writer (also tried on the run's logs while the run went
  on), and the lead, who listed the output folder, measured its size (`du`), read the run's logs, markers and lock
  file and, after the refusal, read and copied what section 8, item f lists. For this plan: the two rehearsals, which
  read the run's outputs as their input; programs that listed the output folder, measured its size or computed the
  sha256 of its files (the manifest of section 2 and the start-up checks of section 8, item k among them); one byte
  comparison of the run's stage 1 file with the lead's copy of it (`cmp`, 2026-12-24, 20:28Z), which printed that the
  two are the same; and four more. One script of the lead (2026-12-24, 09:53Z) parsed whole every .json file of the
  run's four steering folders (the steps' own records: DONE.json, meta.json, passes.json, prompt_hashes.json) and
  printed the keys of the lead's manifest of the run's files, the count of the steering files, the names of the files
  of each folder as that manifest lists them, and every field whose name holds `nonfinite`: one field of each meta,
  `nonfinite_label_logits` (section 8, item i). One command of the lead (2026-12-24, 11:06Z) printed the field names
  of one steering meta with the type and length of each field, and no value. The RESULT writer's check of the run
  folder (`make_result_kinds.py --check-run-out`) listed the three stage folders, parsed every stage meta.json of the
  run whole, computed its sha256, checked its fields mode and prereg, and printed pass or fail per check, no value
  (215 pass, 0 fail each time it was run before the seal; section 8, item k tells the runs). And when the writer was
  tried on the last rehearsal's receipt (section 8, item k), the writer, the lead's self-check tool and a short script
  of the lead around that tool read the run's own records of its steps: every stage meta.json whole (dtype, batch,
  seconds, memory; the writer also listed the three stage folders and computed each meta's sha256), the markers the
  steps left (DONE.json by its presence, DROPPED.json, and SEALED_DONE and SEALED_INCOMPLETE, read whole for their
  opening lines) and the run's summary log. These hold no statistic of the text records against the hidden states and
  no steering effect. The steering metas also hold the steering steps' own checks (among them `gc0_max_abs_diff`, an
  input of the gate GC0): of these the lead's calls printed the field names, types and lengths (the 11:06Z command)
  and no value, and what the lead read of the writer's tries holds no digit of them: the lines of the writer's output
  were read only with every digit masked (section 8, item k). The search finds no other call that computed anything
  from the real outputs beyond the lead's reads of section 8, item f, and no call of an agent that opened a file under
  the run's output folder: the agents read the copies that the lead had made (section 8, item f). The rehearsals are
  rehearsal 0 and one run of the rehearsal tool `decoy_run.py` in its final form (the last rehearsal, section 8, item
  k); no earlier version of that tool ran on the real outputs. That tool runs stages 1 and 2 on the records as they
  are (their bits are real apparatus bits, and its stage 2 file holds real hidden-side numbers); right before stage 3
  it replaces every text-derived array of J and N by a seeded deal of its own values, and it replaces every steering
  margin by seeded noise before any steering statistic is computed. So nothing it computes or writes is a quantity of
  the real text records against the hidden states or of the real steering effect, and none can be rebuilt from what it
  wrote (section 8, item k). Some hidden-side facts were read before the seal, from rehearsal 0 (section 8, items g
  and h).
- The own axis cannot be tested in any valid run of this plan, and this was known before the seal, by
  counting. On N (and on J) 13 text records enter, from 6 text families (qwen2.5 6 records, llama3.2 3,
  gemma 1, smollm 1, olmo 1, granite 1). The gate G2 needs at least 8 families (`G2_MIN_FAMILIES`). Twin pair
  4 (Llama-3.2-1B) has no base record on N, so at most 4 twin pairs can be testable, and the gate G3b needs 5
  (`G3B_MIN_PAIRS`). A hidden-side outcome can only lower these counts. So the own axis of any valid run
  reads OWN_AXIS_UNTESTABLE. No bar is lowered to change that.
- This is a fault of the earlier design, not of the data. The earlier design left no slack: 18 text models
  from 9 families, where the own gate needs 8 families on each gated set. Losing three families to the
  reliability bar was enough. The same would have held under the earlier plan even with a reliable list R.
- Open in this plan: the join within kinds (G1, on J and N), the causal axis (GC0 to GC3, the steering part
  D), the depth gate (G_L1, on N) and the apparatus gates (G0T on J and N, G0H).
- One gated set makes some rules easier. Several rules of the locked code ask a condition on every gated set:
  G2, G3 and G3b within a look, twin testability, and the depth gate G_L1. The earlier plan gated N and R;
  this plan gates N alone, so each of these rules has one term where it had two, and each is EASIER to pass
  than under the earlier plan. Under the earlier plan, with no record on R, every twin pair would have been
  untestable (`tvi_score.py` lines 280-286). This plan was written after the gate result on R was known. The
  exploratory readings X2 and X3 rest on G3 and on twin testability and are easier in the same way. Not
  affected: G1 (it reads J and N, as before) and GC0 to GC3 (stage 7 reads no gated set). Every RESULT prints
  this beside the rules it touches (wording ONE_GATED_SET_NOTE, section 10).
- For G1 and for GC0 to GC3 every rule as coded, every bar and every constant is the earlier plan's, sealed
  before the run existed, and this plan changes none of them. Checked against the earlier plan's gate table
  (its lines 362 and 372 to 375) and the locked code: G1 is computed by `tvi_score.join_set` and the G1 gate
  of `tvi_score.stage3` (bars `G1_FLOOR` 0.25, `G1_MARGIN` 0.08, `G1_MIN_RIGHT_KIND` 24, `N_NULL` 10000
  permutations, ceil(2n/3) records above the 99th null percentile, impostors kind block, trigram and
  length), on the sets J and N (`kind_join`), from the same records and the same hidden columns (stage 2
  selects columns per set, and the selection of J and N does not depend on R). GC0 to GC3 are computed by
  `tvi_score.score_d2` through `tvi_score.stage7` (`GC0_TOL` 1e-3, `GC0_SPLIT_MIN` 0.30, `D2_MIN_MODELS` 3,
  `GC1_MIN` 3, `GC3_MIN` 3, item bootstrap of `N_BOOT` 2000), from the same steering outputs. The locked
  functions are called unchanged.
- The random draws of the scoring are the earlier plan's too. Every random stream of this plan's scorer is
  drawn from the earlier plan's seed, the leading 16 hex digits of its sha256 as `tvi_common.seal_line` gives
  it (the earlier plan's seed is `17288248130272071873`), with the earlier plan's stream indices. The negative
  control adds stratum 9, which the locked code never uses. This plan's own seal seed is used for nothing.
  That seed was fixed by a seal made before the run existed, so no draw can have been chosen after any data
  was seen. No byte of this plan can change a draw.
- So G1 on J and N (stage 3) and GC0 to GC3 (stage 7) are, rule for rule and draw for draw, what the earlier
  plan's scorer would have computed had it reached those stages. Their inputs (for G1 the entering records,
  hidden matrices and words of J and of N; for GC0 to GC3 the steering outputs and the words of J and N) and
  their random streams (the search, impostor and null streams of G1, the item bootstrap of GC1 to GC3) depend
  neither on list R nor on the number of sets scored nor on which sets are gated. For the own-axis gates (G2,
  G3, G3b) and the depth gate (G_L1) the rules and the draws are the earlier plan's, read on N alone; twin
  testability is judged on N alone, so the set of testable pairs can differ from what the earlier plan would
  have found with two gated sets.
- What differs for G1 and GC0 to GC3: (a) the join tokens are renamed (row D6): the rule of G1 is the same,
  the strings differ; (b) the join axis has two readings, not four, because G1R is gone; (c) an error in a
  stage now ends in a stop receipt (row D17), where the earlier scorer ended with no receipt; (d) the search
  cache of part A lies in this plan's score folder (row D16), which changes no search result, since every
  search draws from its own seed list.

## 2. the earlier plan, this plan, the inputs and the differences

### the earlier plan, bound

- File: `papers/mind-instrument/telepathy-v1/PREREG_text_vs_insides_2026_12_23.md`.
- sha256 `efec3213d1ad90c1a2abada4a4a3d2742723203a059155fa385c5af635fee8f9` (also in the table of section 6).
- Seal: its line of kind prereg in `prereg-ci.seals.jsonl`, commit `7b5be6457b3f9a1efa246f357dd03286fa329e1a`.
- Rule of reading. Every rule of the earlier plan holds for this plan, read with the differences in the
  table below; a rule that no row names holds unchanged. Where the earlier plan says "J, N and R" or "each of
  J, N, R", read "J and N". Where it says "N and R", "on N and on R", "a gated set" or "every gated set", read
  "N". Every passage on G1R, on the join without kinds and on JOINS_WORD_LEVEL or JOINS_WITHOUT_KINDS_ONLY
  describes nothing scored here. Where this plan and the earlier plan disagree, this plan holds; for the
  arithmetic, the locked code holds over both texts ("as coded", as the earlier plan says).
- The earlier plan's sections 4 and 5 (V1 and G-PRE) are quoted here, not run again. Its section 6 (files)
  holds unchanged, with the additions of section 6 below.

### another plan, not an amendment

- The earlier plan takes no amendment (its section 7, lines 1659 and 1660): `tvi_common.seal_line` refuses a
  plan sealed as an amendment or amended by a later manifest line. Every input of the run names the earlier
  plan's sha256 (records, layers and steering metas). Before stage 1 of every start and every resume, this
  plan's scorer checks that the earlier plan is still sealed and that its locked files are intact
  (`tvi_common.assert_sealed`), and that this plan is sealed and passes `tvi_common.check_locked`; the stages
  that read the run's inputs check that each input names the earlier plan's sha256 (`tvi_score.py` lines
  1035, 1205 and 1578). An amendment line would break the seal check. So this plan is sealed as its own
  prereg line, with the lab's "results seen" flag, and never with an amends field.
- The earlier plan says: "A changed plan is another plan and another run." This plan is another plan. It is not
  another run of the GPU steps: it scores the outputs of the earlier run, fixed before this plan was written and bound
  byte for byte by the inputs manifest below. This departs from the second half of that sentence, and we say so.
  Reasons: a new GPU run would use the same table of 18 text models from 9 families and would leave the own axis as
  short of families as this one; no statistic of the text records against the hidden states of the run has been seen
  by the lead or by the lead's agents, as far as the search of section 1 shows (rehearsal 0 computed and wrote such
  statistics, which the lead did not look into; sections 1 and 8); the text-side reliability per record, which was
  seen, decided only which records enter, by the earlier plan's rule; the hidden-side facts of section 8, item h, were
  read while this plan was being built, before its text was final. The cost is stated in sections 1, 8 and 9: this
  plan was written after an outcome, taking R out was chosen because of it, and under the earlier plan the same run
  reads INVALID.
- The earlier run stays a run of the earlier plan that ended without a verdict. Its RESULT stays as written.
  No file of the earlier plan, no locked file and no output of the run changes.

### the inputs

- The run's output folder (OUT) is read-only. The locked file `tvi_kinds_inputs.json` lists every input file
  of it with size and sha256: 322 files, 596814586 bytes, made 2026-12-24T08:50:43Z, before any design work on
  this plan (prompts, layers, text, d2, records, the done marker and the summary log; paths relative to OUT).
  Its sha256 is `b84546be94e93b2689904ae3e34e0dbac6134e700b97f10902e1b2a36d221b79`.
- Before stage 1 the scorer checks every listed file (exists, size, sha256) and refuses if any other file
  exists under OUT/prompts, OUT/layers, OUT/text, OUT/d2 or OUT/records.
- The scorer writes nothing under OUT. The earlier scorer's folder OUT/score stays as it is.

### the table of differences

Line numbers are lines of the earlier plan (L), of `tvi_score.py` (S) or of `tvi_common.py` (C). This table
is complete: a rule of the earlier plan that no row names holds unchanged.

| # | item | earlier plan | this plan | reason |
|---|---|---|---|---|
| D1 | what runs | prompts, GPU steps, records, scorer stages 1 to 8 (L199-322) | only the scorer of this plan (`tvi_score_kinds.py`), on CPU, on the earlier run's outputs; no prompt, text, layer, steering or records step | the run is done; only the scoring changes |
| D2 | sets scored | J, N, R (L92-106, L324-332) | J and N; R is a list of the earlier run and is not scored, except that G0H still reads R's hidden arrays (row D9) | no record entered on R |
| D3 | gated sets | N and R (L364-371, L386-391) | N; every rule that asks a condition on every gated set is easier to pass (rows D7, D10, D11) | R taken out |
| D4 | G0T | at least 9 records on each of J, N, R; rel_margin bar 0.4 on J and N, 0.5 on R (L246-248, L360) | at least 9 records on each of J and N; bar 0.4 | R taken out after it was known that the earlier G0T fails on this run (R 0 of 18; its stage 1 file records pass 0) and that the earlier table reads that as INVALID on every axis (L404, S868-870); this G0T passes (13 and 13, section 8); a redefinition after the fact, stated in sections 1, 8 and 9 |
| D5 | G1R | R: pooled top-1 >= 0.10, margin 0.05 (L363) | not computed, not a gate, not in the fence; stage 3 still writes a G1R record with pass 0, computable false, reason "no set without kinds in this run", as the locked code writes it (S1302-1307) | R taken out |
| D6 | join readings | four: JOINS_WORD_LEVEL, JOINS_WITHOUT_KINDS_ONLY, JOINS_WITHIN_KINDS_ONLY, NO_WORD_JOIN (L402-406) | two: JOINS_WITHIN_KINDS (G1 passes) and NO_JOIN_WITHIN_KINDS (G1 does not pass); same rule, renamed because the earlier tokens speak about R | G1R gone |
| D7 | G2, G3, G3b | on N and R at one look (L364, L366, L367) | on N at one look; computed and recorded; the verdict does not read them while G2_untestable holds; each is easier to pass than under the earlier plan (one term instead of two) | R taken out |
| D8 | G2_untestable | fewer than 8 families on a gated set, both looks (L365, L1656-1658) | fewer than 8 families on N, both looks | R taken out; known to hold |
| D9 | G0H | repeat rows; per-word cosine on all 576 words (L361; S1227 loops all three sets) | unchanged, R's 192 words included | it checks the hidden extraction, which ran on R |
| D10 | twin testability | crossover over template halves with lower bound > 0 on every gated set, both records entered (L368; S265-321) | on N alone, both records entered on N; easier to pass: under the earlier rule, with no record on R, every pair would be untestable (S280-286) | R taken out; at most 4 pairs, so G3b_untestable holds |
| D11 | G_L1 | depth gain lower bound > 0 on N and R in ceil(2n/3) of n models (L371) | on N alone, ceil(2n/3) of n models | R taken out; easier to pass (one set instead of two) |
| D12 | G_EQ | dropped; part E on N and R (L369, L416-418) | stays dropped (the scorer refuses to start unless GEQ_BOUND is None); part E computed on N, gates nothing | rule kept |
| D13 | bootstrap legs | within kind blocks on J and N; all 96 words on R (L377-378) | within kind blocks on J and N | R taken out |
| D14 | two looks | a gate passes if it passes at look 1 or look 2, on N and on R within the look; size sentence with "Requiring both N and R lowers it" (L386-398) | the same with "on N"; that sentence deleted; the bound is restated for one set (section 4) | protection lost with R |
| D15 | seed | int of the leading 16 hex digits of the sha256 of the sealed plan file (L328-332) | the earlier plan's seed (section 1) with its set indices (J 0, N 1), strata and bootstrap purposes, so the draws are the earlier scorer's; the negative control adds stratum 9, which the locked code never uses; this plan's own seal seed is used for nothing; the receipt records `seed` and `seed_source` ("earlier plan") | that seed was fixed by a seal made before the run existed; no byte of this plan can change a draw |
| D16 | score folder | OUT/score (S1020); search cache there (S1278) | a folder named on the command line, outside OUT; fresh unless resuming; search cache inside it; every cache file is read whole once in an attempt, right before stage 3 runs (fresh or resumed), and a file that cannot be opened or read whole, for whatever reason, is recorded, then removed, and stage 3 searches its batch again from its own seeds (section 7); OUT/score untouched | no overwrite; the earlier run's files stay as its RESULT describes them |
| D17 | receipt on every path | a refusal ends the run with no verdict and no receipt (L1649-1653) | once stage 1 has started, every path ends in a receipt or in a resumable abort (section 7); an error in a stage writes a stop receipt scored NO_VERDICT__STAGE_n_NOT_COMPUTED, final; every receipt carries a verdict string that the lab's rescore of its own gates reproduces (never null); a stop that cannot be written as a receipt ends with exit 4 and no receipt, and is then not final: a resume runs the stopped stage again (section 7) | the earlier scorer ended with no receipt at all |
| D18 | fence form | 16 gates, 522 rows, 257 verdicts; lint fails with 137 VERDICTS_REPEATED (L420-437) | 21 gates (8 stop gates, 5 derived own-axis gates, 8 raw gates), 105 rows, one row per verdict string; the lab's lint must pass (section 3) | one verdict, one row |
| D19 | precedence | INVALID before the axes (L404) | the eight NO_VERDICT rows, then the valid rows, then INVALID | stop receipts |
| D20 | profiles, D1 peak | on J, N, R; located peak on N and R (S1448-1481) | on J and N; located peak on N; reported, never gated | R taken out |
| D21 | plan identity | takes no amendment (L1659-1660) | its own prereg line, "results seen" flag, no amends field; binds the earlier plan by sha256 | section 2 |
| D22 | locked files | 27 dash lines read by `check_locked` (L1438-1464) | the same 27 lines, same hashes; plus a table of four new files that `check_locked` does not read, checked by this plan's scorer (section 6) | `check_locked` refuses a dash line for a file it does not lock (C574-576) |
| D23 | inputs | inputs must be those the stages read (input digest, stage 8) | the same, plus the inputs manifest checked before stage 1; extra files refused | the inputs existed before this plan |
| D24 | receipt names | one plan (`prereg`) | `prereg` = this plan, `run_prereg` = the earlier plan, both with sha256; the stage metas of the run name the earlier plan | two plans, one run |
| D25 | bar texts | the locked gate texts say "N and R" (S1643-1671) | this plan's scorer writes bar texts that name J and N, or N | R taken out |
| D26 | refusals before stage 1 | not separated | a failure before stage 1 (plan not sealed, locked file differs, inputs differ, score folder not fresh, a command-line error) exits 3, writes nothing but, at most, the score folder and its lock file, and is not a run (section 7) | nothing to score |
| D27 | resume | a scorer stopped by its guard is a failed step; its folder is moved aside and the scorer run again (L317-318) | an abort (exit 4: a memory error, a disk error, an interrupt, a stage file that changed, a receipt that could not be built or written) and a kill from outside (no exit code of the scorer's own: the runner sees 1 or the killer's code; the runner's guard stop and the lead's kill of a hang included) are resumed by hand with --resume from the stage files that exist (section 7); three in a row at one stage, counted as section 7 says, end the scoring with no receipt; a stop receipt is final | stage files are write-once and chained |
| D28 | stage 2 refusal on no hidden column | on N or on R (S1254) | on N | R taken out |
| D29 | exploratory readings | none | X1, X2, X3 on N, from numbers the locked code records; reported, never in a verdict (section 5) | the own axis cannot be tested |
| D30 | negative control | none | 1000 decoys with the anchors of N relabelled within kinds; reported, never in a verdict (section 5) | a check of the test parts on this run's layout |
| D31 | error rates | V1 and G-PRE on N and R (L984-1432) | quoted; the N rows of G-PRE are this plan's rows; R and N&R rows describe nothing scored (section 4) | R taken out |
| D32 | results seen | none of the run (L1667-1739) | section 8 | written after the run |
| D33 | limits | L1741-1795 | section 9 | |
| D34 | fixed wording | L1796-1849 | section 10 | new tokens and outcomes |
| D35 | prior | the join passes on R; expected JOINS_WORD_LEVEL (L1688-1691) | quoted as the earlier plan's prior; its R part has no gate here | history |
| D36 | GPU rules | memory cap, start rule, disk line and time limit for GPU steps (L290-316) | do not apply (no GPU step); the scorer runs under its runner's outside guard (section 7) | CPU only |
| D37 | scorer command line | sealed mode refuses `--gpre`, `--n-boot` and `--plan` (L1654-1655) | this scorer needs `--plan` (this plan) and `--run-plan` (the earlier plan); it has no `--gpre` and no `--n-boot` (section 7) | two plans, one run |
| D38 | a stage file changed | not named | a stage file that differs between the checks before stage 1 and the run's own read ends the start with exit 4, no receipt (section 7) | stage files are write-once |
| D39 | one scorer per folder | not named | an operating-system lock on the file `scoring_lock_kinds` in the score folder; the file stays after the scorer ends, and a folder that holds only it counts as fresh (section 7) | no two scorers on one folder |

Unchanged, named because a reader may ask: J chooses the layers (l*, look 2) and enters G1, and is never
gated in part B; the cell statistic, the pool rule (at least 10 pool models, `CONS_SIZE`), the residual model
R3, `HALF_REL_MIN` 0.8, the levels 0.005, 0.025 and 1/32, `N_BOOT` 2000; part D items and models; stage 6
(part E) runs and gates nothing; the verdict function of the earlier plan, called with G1R = 0.

## 3. gates and verdict

### the gates

The rule as coded is the locked code's; this plan's scorer calls the locked stage functions unchanged and
computes the gate numbers as `tvi_score.gate_pass_from` does, without G1R. The fence reads only the gates
G0T, G0H, G1, GC0 to GC3, G_L1, the derived own-axis gates and the stop gates. G2, G2_untestable, G3, G3b,
G3b_untestable, G_EQ and G_EQ_dropped are recorded in the receipt (`result.gate_pass`) and enter the fence
through the derived gates.

| gate | rule as coded | level or bar |
|---|---|---|
| G0T | at least 9 records enter on each of J and N (`G0T_MIN_RECORDS`); a record enters a set with median label mass >= 0.5, valid rate >= 0.90 and rel_margin >= 0.4 (`REL_MIN` of J and N); the earlier G0T also asked 9 on R (bar 0.5 there) and fails on this run | count |
| G0H | every loaded model: repeat rows (on N) cosine >= 0.999; every stored model: per-word cosine >= 0.999 against `run_forward.load()` on all 576 words, R's 192 among them (`G0H_COS`) | cosine |
| G1 | J and N, pairs of a text model and a hidden model of different families only: pooled within-kind accuracy given the right kind >= 0.25, at least 0.08 above the best impostor, and ceil(2n/3) of n records above the 99th percentile of their within-kind null (10000 permutations, `N_NULL`); a pair counts only with at least 24 right-kind anchors (`G1_MIN_RIGHT_KIND`) | 0.25, 0.08 |
| G2 | on N at one look: family sign flip on E (A_F = mean own E over the family's text rows; T = mean of A_F; p by full enumeration of 2^F sign patterns, identity counted), F >= 8 and p <= 0.005, and the bootstrap lower bound of own-minus-other on P > 0; on N alone, easier to pass than on N and on R | 0.005 |
| G2_untestable | fewer than 8 text families with an own cell on N at look 1, and the same at look 2 or look 2 not computed | - |
| G3 | on N at one look: B = mean, over rows with a sibling column, of own E minus mean sibling E; complete enumeration of every within-family relabelling of the columns of E (no refits; not exact under R3), p <= 0.025, and the bootstrap lower bound of B > 0; on N alone, easier to pass than on N and on R | 0.025 |
| G3b | on N at one look: at least 5 testable twin pairs (`G3B_MIN_PAIRS`), every testable crossover X = E[i,i] + E[b,b] - E[i,b] - E[b,i] > 0, and the pooled bootstrap lower bound > 0; on N alone, easier to pass than on N and on R; with fewer than 5 testable pairs the RESULT prints it as not testable, never as a fail | 1/32 in theory; test part 0.0441 measured (V1) |
| G3b_untestable | fewer than 5 twin pairs testable at stage 2 (crossover over template halves with a bootstrap lower bound > 0 on N, and both records of the pair entered on N); judged on N alone, so more pairs can be testable than under the earlier rule | - |
| G_EQ | part E on N; G_EQ is 0 whenever GEQ_BOUND is None; dropped before the earlier seal and still dropped | dropped (None) |
| G_EQ_dropped | GEQ_BOUND is None | - |
| G_L1 | part C: depth gain G(m) (own-minus-other at the layer l* chosen on J minus the same at 0.66, matched-depth pools) with bootstrap lower bound > 0 on N in ceil(2n/3) of n models; on N alone, easier to pass than on N and on R; no false-pass rate measured in either plan | - |
| GC0 | per steering model: zero hook <= 1e-3 (`GC0_TOL`), finite outputs, split-half Spearman of item Gamma between the two prompt orders >= 0.30 (`GC0_SPLIT_MIN`); at least 3 of 4 models remain (`D2_MIN_MODELS`) | - |
| GC1 | item-bootstrap lower bound of mean Gamma > 0 in at least 3 models (`GC1_MIN`) | - |
| GC2 | the g coefficient (item fixed effects, trigram and length gaps as controls) has a lower bound > 0 in every GC1-passing model | - |
| GC3 | lower bound of mean(Gamma_transport - Gamma_mispaired) > 0 in at least 3 of 4 pairs (`GC3_MIN`) | - |
| O_UNT | derived: 1 when the own axis of the verdict reads OWN_AXIS_UNTESTABLE (G2_untestable is 1) | - |
| O_INCONSISTENT | derived: 1 when the own axis reads INCONSISTENT (G3 or G3b passes without G2) | - |
| O_SEEN | derived: 1 when the own axis reads OWN_SEEN (G2, G3 and G3b) | - |
| O_BSS | derived: 1 when the own axis reads OWN_SEEN_BEYOND_SIZE_SIBLINGS (G2 and G3, G3b untestable) | - |
| O_OFO | derived: 1 when the own axis reads OWN_OR_FAMILY_ONLY (G2 without G3) | - |
| NC_S1 | the scorer stopped in stage 1 (G0T from records) and wrote a stop receipt (`result.not_computed_stage` == 1) | - |
| NC_S2 | the same for stage 2 (G0H controls, template-half reliabilities, twin testability) | - |
| NC_S3 | the same for stage 3 (part A, the join, G1) | - |
| NC_S4 | the same for stage 4 (part B, look 1) | - |
| NC_S5 | the same for stage 5 (part B look 2, part C depth, G_L1) | - |
| NC_S6 | the same for stage 6 (part E) | - |
| NC_S7 | the same for stage 7 (part D, steering, GC0 to GC3) | - |
| NC_S8 | the same for stage 8 (the extras step, the receipt checks: input digest, stage chain, the lab's rescore; the receipt build; also a receipt the fence could not score) | - |

In a computed run `result.not_computed_stage` is 0 and the derived gates are 1 for at most one own reading;
none of them is 1 when the own axis reads INCONCLUSIVE. In a stop receipt every derived gate is 0 and a gate
computed before the stop keeps its number; the stop rows come before every other row, so the verdict does
not depend on those numbers.

Bootstrap legs, the two looks and the ceil(2n/3) rules are those of the earlier plan (its lines 377 to 391),
on N. A gate of part B passes if it passes at look 1 or at look 2; within a look it must pass on N. A model
whose value cannot be computed on N counts as failing in the ceil(2n/3) rules and never leaves the
denominator (G_L1).

### the verdict

The verdict function of this plan is the earlier plan's, `tvi_score.verdict`, called with G1R = 0, with two
join tokens renamed:

- every axis INVALID if G0T or G0H fails (a run in which no record enters on N does not reach this line: it
  stops in stage 2, section 9);
- join: JOINS_WITHIN_KINDS if G1 passes (the earlier token JOINS_WITHIN_KINDS_ONLY), else NO_JOIN_WITHIN_KINDS
  (the earlier token NO_WORD_JOIN);
- own, in this order: OWN_AXIS_UNTESTABLE if G2_untestable; INCONSISTENT if G3 or G3b passes without G2;
  OWN_SEEN if G2, G3 and G3b; OWN_SEEN_BEYOND_SIZE_SIBLINGS if G2 and G3 with G3b untestable;
  OWN_OR_FAMILY_ONLY when G2 holds without G3; INCONCLUSIVE otherwise. SHARED_AND_FAMILY_ONLY and
  SHARED_MAP_ONLY need a G-EQ bound; with GEQ_BOUND None they cannot occur, and the fence holds no row for
  them;
- causal: VOID if GC0 fails; READ_GEOMETRY_USED if GC1 and GC2, with _AND_TRANSPORTS if also GC3;
  CORRELATIONAL_ONLY otherwise;
- depth: DEPTH_MATTERS if G_L1, else nothing;
- combined: the non-empty axis tokens joined by two underscores in the order join, own, causal, depth.

A stop receipt reads NO_VERDICT__STAGE_n_NOT_COMPUTED, with n the stage that stopped (1 to 8). By the counts
of section 1, a valid run of this plan reads JOINS_WITHIN_KINDS or NO_JOIN_WITHIN_KINDS, then
OWN_AXIS_UNTESTABLE, then one causal token, then DEPTH_MATTERS or nothing.

What each axis token means here: join, whether the told-nothing search finds the right words within kinds on
J and N between text records and hidden matrices of other families (G1); own, whether text records line up
with their own model's hidden states more than with other models' (here untestable); causal, whether pushing
a hidden state along the model's own direction moves its answer as its geometry predicts (part D); depth,
whether own-minus-other is larger at the layers chosen on J than at the 0.66 layer, on N (G_L1).

### the fence

The fence below is generated by `tvi_score_kinds.gates_fence()` and printed by
`python -B tvi_score_kinds.py --print-fence`. It has 21 gates: NC_S1 to NC_S8 (metric
`result.not_computed_stage`, op ==, value 1 to 8), G0T, G0H, G1, GC0, GC1, GC2, GC3 and G_L1 (metric
`result.gate_pass.<id>`, op >=, value 1) and O_UNT, O_INCONSISTENT, O_SEEN, O_BSS and O_OFO (metric
`result.derived.<id>`, op >=, value 1). It has 105 rows, read in row order (the earliest matching row
gives the verdict): the eight NO_VERDICT__STAGE_n_NOT_COMPUTED rows, one row for each of the 96 valid
verdict strings (2 join, 6 own, 4 causal and 2 depth readings), and INVALID as the last row with an empty
condition. Each verdict string stands on one row.

What the scorer checks of the fence, and when: its selftest (`--selftest`, run by the lead's checklist before
the seal) checks, on each of the 32768 assignments of the 15 raw gates, that the earliest matching row gives
the scorer's verdict function; the 256 assignments on which the own axis would read SHARED_AND_FAMILY_ONLY or
SHARED_MAP_ONLY (all with G_EQ 1 and G_EQ_dropped 0, impossible without a G-EQ bound) are refused by the
derived gates instead of matched. Before stage 1 of every start and resume the
scorer refuses to run if the plan's fence differs from its own. In stage 8 it checks that the lab's rescore of
the receipt gives its own verdict.

Each gate of the fence carries a `power_basis` string that says what its error rate rests on: G0T, G0H and GC0
are apparatus checks with no error rate claimed (G0T is read on J and N, where the earlier plan also required
9 records on R, with the bar 0.5 there; G0H is unchanged: the locked stage 2 checks the stored hidden arrays
of J, N and R); G1 and GC1 to GC3 carry the earlier plan's bars and what its made-up-data check measured for
them (section 4); G_L1 has none measured, is read on N alone, and is easier to pass than the earlier rule; the
derived own-axis gates say how they derive from the raw gates; the stop gates say they are not tests. No
scorer reads these strings; they are part of the sealed text.

The lab's plan lint, run on this plan before the seal, printed (its decision-gates digest, totals and result
lines; its header line, which names the sha256 of the plan file itself, is not quoted): `decision gates 6829f6feba4c272a675afd581c0b6f7f0b61ef0d9ca022d53ffdc3707d2d4157`; `total over 2097152 assignments; 105 rows, each reached`; `PASS  exit 0`

```gates
{"receipt_pointer": "", "gates": {"NC_S1": {"metric": "result.not_computed_stage", "op": "==", "value": 1, "power_basis": "not a test: the scorer records the stage it could not compute"}, "NC_S2": {"metric": "result.not_computed_stage", "op": "==", "value": 2, "power_basis": "not a test: the scorer records the stage it could not compute"}, "NC_S3": {"metric": "result.not_computed_stage", "op": "==", "value": 3, "power_basis": "not a test: the scorer records the stage it could not compute"}, "NC_S4": {"metric": "result.not_computed_stage", "op": "==", "value": 4, "power_basis": "not a test: the scorer records the stage it could not compute"}, "NC_S5": {"metric": "result.not_computed_stage", "op": "==", "value": 5, "power_basis": "not a test: the scorer records the stage it could not compute"}, "NC_S6": {"metric": "result.not_computed_stage", "op": "==", "value": 6, "power_basis": "not a test: the scorer records the stage it could not compute"}, "NC_S7": {"metric": "result.not_computed_stage", "op": "==", "value": 7, "power_basis": "not a test: the scorer records the stage it could not compute"}, "NC_S8": {"metric": "result.not_computed_stage", "op": "==", "value": 8, "power_basis": "not a test: the scorer records the stage it could not compute"}, "G0T": {"metric": "result.gate_pass.G0T", "op": ">=", "value": 1, "power_basis": "apparatus check, no error rate claimed: at least 9 records enter on each of J and N (stage 1, records alone; split-half reliability bar 0.4 on J and N); the earlier plan required 9 on R too, with the bar 0.5 there"}, "G0H": {"metric": "result.gate_pass.G0H", "op": ">=", "value": 1, "power_basis": "apparatus check, no error rate claimed: the earlier plan's hidden-side rule, unchanged (repeat rows cosine >= 0.999 on N for every loaded model; per-word cosine >= 0.999 against the stored arrays for every stored model on all 576 words; the locked stage 2 reads J, N and R for it under both plans)"}, "G1": {"metric": "result.gate_pass.G1", "op": ">=", "value": 1, "power_basis": "the earlier plan's join gate and bars on J and N, unchanged (stage 3 reads J and N under both plans); G-PRE (the earlier plan's made-up-data check, section 5) measured it as a point bar at 0.05: the block-only G1 false pass on J, 0 of 40 draws (95% CP [0.0000, 0.0881]); no other false-pass rate of G1 was measured"}, "O_UNT": {"metric": "result.derived.O_UNT", "op": ">=", "value": 1, "power_basis": "derived by the scorer, no rate of its own: 1 iff the earlier plan's own-axis rule (its verdict function), applied to the raw gates G0T, G0H, G2, G2_untestable, G3, G3b, G3b_untestable, G_EQ and G_EQ_dropped, reads OWN_AXIS_UNTESTABLE; G2, G3, G3b and twin testability are judged on N alone (the earlier plan: on N and on R), which makes them easier to pass; the earlier plan measured the sizes of G2, G3 and G3b per set at one look (V1, and G-PRE with N and R apart)"}, "O_INCONSISTENT": {"metric": "result.derived.O_INCONSISTENT", "op": ">=", "value": 1, "power_basis": "derived by the scorer, no rate of its own: 1 iff the earlier plan's own-axis rule (its verdict function), applied to the raw gates G0T, G0H, G2, G2_untestable, G3, G3b, G3b_untestable, G_EQ and G_EQ_dropped, reads INCONSISTENT; G2, G3, G3b and twin testability are judged on N alone (the earlier plan: on N and on R), which makes them easier to pass; the earlier plan measured the sizes of G2, G3 and G3b per set at one look (V1, and G-PRE with N and R apart)"}, "O_SEEN": {"metric": "result.derived.O_SEEN", "op": ">=", "value": 1, "power_basis": "derived by the scorer, no rate of its own: 1 iff the earlier plan's own-axis rule (its verdict function), applied to the raw gates G0T, G0H, G2, G2_untestable, G3, G3b, G3b_untestable, G_EQ and G_EQ_dropped, reads OWN_SEEN; G2, G3, G3b and twin testability are judged on N alone (the earlier plan: on N and on R), which makes them easier to pass; the earlier plan measured the sizes of G2, G3 and G3b per set at one look (V1, and G-PRE with N and R apart)"}, "O_BSS": {"metric": "result.derived.O_BSS", "op": ">=", "value": 1, "power_basis": "derived by the scorer, no rate of its own: 1 iff the earlier plan's own-axis rule (its verdict function), applied to the raw gates G0T, G0H, G2, G2_untestable, G3, G3b, G3b_untestable, G_EQ and G_EQ_dropped, reads OWN_SEEN_BEYOND_SIZE_SIBLINGS; G2, G3, G3b and twin testability are judged on N alone (the earlier plan: on N and on R), which makes them easier to pass; the earlier plan measured the sizes of G2, G3 and G3b per set at one look (V1, and G-PRE with N and R apart)"}, "O_OFO": {"metric": "result.derived.O_OFO", "op": ">=", "value": 1, "power_basis": "derived by the scorer, no rate of its own: 1 iff the earlier plan's own-axis rule (its verdict function), applied to the raw gates G0T, G0H, G2, G2_untestable, G3, G3b, G3b_untestable, G_EQ and G_EQ_dropped, reads OWN_OR_FAMILY_ONLY; G2, G3, G3b and twin testability are judged on N alone (the earlier plan: on N and on R), which makes them easier to pass; the earlier plan measured the sizes of G2, G3 and G3b per set at one look (V1, and G-PRE with N and R apart)"}, "GC0": {"metric": "result.gate_pass.GC0", "op": ">=", "value": 1, "power_basis": "apparatus check, no error rate claimed: the earlier plan's steering rule, unchanged (stage 7 reads no word set)"}, "GC1": {"metric": "result.gate_pass.GC1", "op": ">=", "value": 1, "power_basis": "the earlier plan's bar, unchanged (stage 7 reads no word set); G-PRE (the earlier plan's made-up-data check, section 5) measured it as a point bar at 0.05: GC1 under a reliable null, 0 of 200 draws (95% CP [0.0000, 0.0183])"}, "GC2": {"metric": "result.gate_pass.GC2", "op": ">=", "value": 1, "power_basis": "the earlier plan's bar, unchanged (stage 7 reads no word set); G-PRE (the earlier plan's made-up-data check, section 5) measured it as a point bar at 0.05: GC2 under a surface-driven effect, 0 of 200 draws (95% CP [0.0000, 0.0183])"}, "GC3": {"metric": "result.gate_pass.GC3", "op": ">=", "value": 1, "power_basis": "the earlier plan's bar, unchanged (stage 7 reads no word set); G-PRE (the earlier plan's made-up-data check, section 5) measured it as a point bar at 0.05: GC3 under a reliable null, 0 of 200 draws (95% CP [0.0000, 0.0183])"}, "G_L1": {"metric": "result.gate_pass.G_L1", "op": ">=", "value": 1, "power_basis": "no false-pass rate measured (the earlier plan measured none for G-L1); read on N alone, where the earlier plan required N and R, so it is easier to pass than the earlier rule; the layer is chosen on J"}},
 "outcomes": [
  {"when": {"NC_S1": true}, "verdict": "NO_VERDICT__STAGE_1_NOT_COMPUTED"},
  {"when": {"NC_S2": true}, "verdict": "NO_VERDICT__STAGE_2_NOT_COMPUTED"},
  {"when": {"NC_S3": true}, "verdict": "NO_VERDICT__STAGE_3_NOT_COMPUTED"},
  {"when": {"NC_S4": true}, "verdict": "NO_VERDICT__STAGE_4_NOT_COMPUTED"},
  {"when": {"NC_S5": true}, "verdict": "NO_VERDICT__STAGE_5_NOT_COMPUTED"},
  {"when": {"NC_S6": true}, "verdict": "NO_VERDICT__STAGE_6_NOT_COMPUTED"},
  {"when": {"NC_S7": true}, "verdict": "NO_VERDICT__STAGE_7_NOT_COMPUTED"},
  {"when": {"NC_S8": true}, "verdict": "NO_VERDICT__STAGE_8_NOT_COMPUTED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "JOINS_WITHIN_KINDS__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": true, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "JOINS_WITHIN_KINDS__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": true, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONSISTENT__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONSISTENT__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONSISTENT__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONSISTENT__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONSISTENT__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONSISTENT__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": true, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONSISTENT__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": true, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": true, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_SEEN_BEYOND_SIZE_SIBLINGS__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": true, "GC0": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__OWN_OR_FAMILY_ONLY__CORRELATIONAL_ONLY"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONCLUSIVE__VOID__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONCLUSIVE__VOID"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONCLUSIVE__READ_GEOMETRY_USED_AND_TRANSPORTS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONCLUSIVE__READ_GEOMETRY_USED__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "GC1": true, "GC2": true, "GC3": false, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONCLUSIVE__READ_GEOMETRY_USED"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": true}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONCLUSIVE__CORRELATIONAL_ONLY__DEPTH_MATTERS"},
  {"when": {"G0T": true, "G0H": true, "G1": false, "O_UNT": false, "O_INCONSISTENT": false, "O_SEEN": false, "O_BSS": false, "O_OFO": false, "GC0": true, "G_L1": false}, "verdict": "NO_JOIN_WITHIN_KINDS__INCONCLUSIVE__CORRELATIONAL_ONLY"},
  {"when": {}, "verdict": "INVALID"}],
 "smoke_verdict": "SMOKE_NOT_SCORED"}
```

## 4. error rates

No error rate in this section was measured on the layout of this run (13 text rows from 6 families on N,
twin pairs 1, 2, 3 and 5). The numbers below are quoted from the earlier plan, except the sizes of the
exploratory readings (section 5), which were measured for this plan.

- The own gates G2, G3 and G3b move no verdict in this plan: the own axis reads OWN_AXIS_UNTESTABLE whenever
  the run is valid. Their sizes are quoted because the receipt prints their numbers and because X2 is the
  gate G3 as it stands.
- One look, one set, the gate rows, quoted (earlier plan, section 4, lines 1155-1190; V1 is one set at one look,
  19 CLASS worlds, 57000 draws on each layout: V1 with 19 text rows in 10 families, and the sealed layout
  with 18 text rows in 9 families). Pooled CLASS gate passes:

| gate | level | V1 passes | V1 share | V1 95% CP | sealed passes | sealed share | sealed 95% CP | V1 test part | sealed test part |
|---|---|---|---|---|---|---|---|---|---|
| G2 | 0.005 | 311/57000 | 0.0055 | [0.0049, 0.0061] | 229/57000 | 0.0040 | [0.0035, 0.0046] | 444/57000 | 321/57000 |
| G3 | 0.025 | 966/57000 | 0.0169 | [0.0159, 0.0180] | 942/57000 | 0.0165 | [0.0155, 0.0176] | 2873/57000 | 2847/57000 |
| G3b | 0.03125 | 642/57000 | 0.0113 | [0.0104, 0.0122] | 583/57000 | 0.0102 | [0.0094, 0.0111] | 2514/57000 | 2542/57000 |

  V1's pooled G2 share, 0.0055, lies above its level 0.005. Every CLASS row that fails its bar on either
  layout (a row fails when the lower end of its interval lies above the level; none is BLOCKING, which needs
  twice the level):

| world | gate | level | V1 passes | V1 95% CP | V1 mark | sealed passes | sealed 95% CP | sealed mark |
|---|---|---|---|---|---|---|---|---|
| size_quad_0.02 | G2 | 0.005 | 24/3000 | [0.0051, 0.0119] | FAIL | 15/3000 | [0.0028, 0.0082] | ok |
| size_abs_0.02 | G2 | 0.005 | 29/3000 | [0.0065, 0.0139] | FAIL | 19/3000 | [0.0038, 0.0099] | ok |
| fan_pure_0.3 | G2 | 0.005 | 30/3000 | [0.0068, 0.0142] | FAIL | 18/3000 | [0.0036, 0.0095] | ok |
| fan_tied_unif01 | G2 | 0.005 | 24/3000 | [0.0051, 0.0119] | FAIL | 13/3000 | [0.0023, 0.0074] | ok |
| fan_pure_0.6 | G3 | 0.025 | 99/3000 | [0.0269, 0.0400] | FAIL | 99/3000 | [0.0269, 0.0400] | FAIL |

  The LIMIT worlds of V1 have no bar, and some lie far above the levels (for example capability_near_0.02:
  G2 99/1000, G3 403/1000 in V1; all_mix: G3b 457/1000 in V1); the earlier plan quotes them at its lines
  1047-1075 and 1192-1204.
- Two looks on N, by the union bound: the size of a gate that passes at look 1 or at look 2 is at most the sum
  of its two one-look sizes. If look 2 had the size of look 1 (not measured, as in the earlier plan): on the
  sealed layout at most 0.0080 (G2), 0.0330 (G3) and 0.0204 (G3b) pooled, and at most 0.0133 (G2, 20/3000
  twice) and 0.0660 (G3, 99/3000 twice) for the largest CLASS rows; on the V1 layout at most 0.0110 (G2),
  0.0338 (G3) and 0.0226 (G3b) pooled, and up to 0.020 (G2) and 0.066 (G3) for the worst CLASS rows (the
  earlier plan's lines 393-396).
- G-PRE rows on N, quoted (earlier plan, section 5; `tvi_gpre.json`, mode full, 200 draws per card with own 0,
  n_boot 200). G2 on N: 0/200 on each of the six cards where G2 is a bar (cards 12, 13, 16, 17, 18, 19). G3 on
  N: 1/200 on cards 16 and 17, 0/200 on the nine other cards. G3b on N: 1/200 on cards 12 and 17, 0/200 on the
  nine others. No N row fails or blocks; the worst N row is 1/200, 95% CP [0.0001, 0.0275]. These are the bars
  of this plan. The R rows and the N&R rows of that table describe nothing scored here. The G-PRE cards had 18
  text rows in 9 families, and their G3b rows judged twin testability on N and R together; this plan judges
  it on N alone.
- Point bars, quoted, unchanged by this plan: the block-only G1 false pass 0/40 on J, 95% CP [0, 0.0881];
  part D under a reliable null, GC1 0/200 and GC3 0/200, and GC2 under a surface-driven effect 0/200, each
  95% CP [0, 0.0183].
- No false-pass rate was measured for G_L1 in either plan (the earlier plan, line 1003: "Gates with none: G1R
  and G-L1"). On N alone it can only be easier to pass than on N and on R.
- Protection lost with R: (a) the earlier plan asked G2, G3, G3b and G_L1 to pass on N and on R within a look,
  and twin testability to hold on both; the size of that conjunction was never measured, so the loss cannot be
  priced; (b) the join without kinds (G1R), the earlier plan's test of the join on words without kinds, where
  the kind-block impostor does not apply; (c) the reliability bar on R. The sentence "Requiring both N and R
  lowers it; this was not measured" (earlier plan, line 396) is void here.
- Over the verdict: the axes that can move in a valid run are join (G1, one look), causal (GC0 to GC3) and
  depth (G_L1, two looks). No rate of a wrong verdict string over the three axes together was measured.
- Which numbers are whose: quoted from the earlier plan, every V1, sealed-layout and G-PRE number above;
  measured for this plan, the sizes of the exploratory readings (section 5) and the facts of the rehearsals
  (section 8); measured at run time, the rates of the negative control.

POWER rows of the earlier plan (its section 4: V1 and its sealed layout, 18 or 19 text rows in 9 or 10
families, 300 draws each; G2 gate passes and OWN_SEEN counts; they do not describe this run's layout, where
G2 is untestable):

| world | V1 G2 | sealed G2 | V1 OWN_SEEN | sealed OWN_SEEN |
|---|---|---|---|---|
| power_own0.02_sd0.02 | 136 | 90 | 49 | 24 |
| power_own0.02_sd0.02_kron | 68 | 39 | 68 | 39 |
| power_own0.02_sd0.04 | 24 | 17 | 3 | 2 |
| power_own0.02_sd0.04_kron | 7 | 14 | 7 | 14 |
| power_own0.05_sd0.02 | 295 | 294 | 275 | 275 |
| power_own0.05_sd0.02_kron | 297 | 279 | 297 | 279 |
| power_own0.05_sd0.04 | 182 | 156 | 96 | 64 |
| power_own0.05_sd0.04_kron | 111 | 73 | 111 | 73 |
| pow_own0.05_qwen_llama_only | 6 | 6 | 6 | 6 |
| pow_own0.05_singletons_only | 126 | 61 | 2 | 1 |

## 5. exploratory readings and the negative control

None of the readings of this section enters a verdict, the gate table or the derived gates. They are added
because the own axis cannot be tested. They read numbers that the locked code computes anyway, except the
negative control, which this plan's scorer computes after stage 7 (`tvi_kinds_extras.py`). A memory error or
an operating-system error (a disk error among them) inside the extras is an abort (exit 4, no receipt,
resumable; section 7); the extras use no worker pool. Any other error inside them never stops the receipt:
the receipt then records the readings or the control with computable false and the reason, and the RESULT
prints EXPLORATORY_NOT_COMPUTED or CONTROL_NOT_COMPUTED. Error texts recorded in the extras pass the scorer's
scrub (no local path) before they reach the receipt. Two faults of the extras step itself are a stop at stage
8 instead: the extras change the stage outputs the receipt reads, or their record cannot be written for a
reason that is not of an abort class.

### the readings

Each reading is read on N at look 1 (stage 4) and at look 2 (stage 5). A look that was not computed gives
"not read" with its reason. A reading "holds at one look" if it holds at look 1 or at look 2; it "does not
hold" if it was read at one look at least and holds at no look that was read (a look not read is never
counted as a look where it does not hold; the RESULT prints which looks were read).

- X1, family signs. Read if the sign flip of the look has F >= 6 text families. Holds if p equals its least
  value 2^-F (every family mean of own E is above zero; p <= 2^-F times (1 + 1e-9)) and the bootstrap lower
  bound of own-minus-other on P (G2_lb) is a number above zero. Recorded: F, the families, the number of
  positive family means, T, p, the nominal level 2^-F, G2_lb, read, holds. X1 is a reading of an own OR
  family part: on made-up worlds with a family share and no own part it held in about 5 to 6.5% of worlds
  (below). It cannot tell an own part from a family part.
- X2, siblings. Read if the enumeration p of B (p_B) is recorded at the look (a look where no text row has a
  sibling column records none). The gate G3 of the look as it stands: holds if G3 passes at the look (p_B <=
  0.025 and the lower bound of B above zero). Recorded: p_B, the lower bound, B, the level 0.025, holds.
- X3, twins. Read if at least 4 twin pairs are testable (stage 2, on N). Holds if every testable crossover X
  is above zero and the pooled lower bound (G3b_lb) is a number above zero. Recorded: the pairs, the number of
  positive X, the nominal level 2^-(number of pairs), G3b_lb.

X2 and X3 rest on rules that, with one gated set (N), are easier to pass than under the earlier plan
(G3, and twin testability on N alone; section 1). X2 and X3 are the readings that speak to an own part beyond
family; X1 does not.

Nominal levels at one look, on this run's counts: X1 1/64 for its test part (F = 6); X2 0.025; X3 1/16 for its
test part (4 pairs). These levels assume what the data do not give: the level of X3 assumes that the signs of
the pairs' crossovers are independent; they are not (every crossover is read from the same fitted matrix E),
so the true level of X3's test part can lie above 1/16. A whole reading (test part and bootstrap lower bound)
fires at most as often as its test part. A reading that holds at look 1 or at look 2 has up to twice its
one-look rate, by the union bound; the negative control measures look 1 only, so it does not measure the
two-look reading.

The sizes and the power of the readings were measured on made-up worlds before the seal: the earlier plan's
generator of made-up worlds (its 20 classes) cut to this run's layout (13 text rows, 20 hidden columns, twin
pairs 1, 2, 3 and 5 testable, set N, look 1); 2000 worlds per class with no own part, 100 per class with an
own part; 200 word resamples in the bootstrap (the run uses 2000). The readings' code is the code of
`tvi_kinds_extras.py`. What the table below shows:

- Whole readings, on the six classes with no own part and no family share: X1 held in 0 to 8 of 2000 worlds,
  X2 in 0 to 4, X3 in 0 to 13. The largest 95% upper end at one look: X1 0.0079, X2 0.0051, X3 0.0111 (nominal
  0.0156, 0.0250, 0.0625). "Holds at look 1 or look 2": at most twice that by the union bound (0.0157, 0.0102,
  0.0222); the whole reading at look 2 was not simulated.
- On the five classes with a family share and no own part: X2 held in 0 to 2 of 2000, X3 in 0 to 3; X1 held
  in 97 to 129 of 2000 (0.049 to 0.065). So X1 answers to a family share.
- Test parts alone fire far above their nominal levels on worlds with nothing in them: X2 up to 0.140 (upper
  end 0.156), X3 up to 0.203 (upper end 0.221), X1 up to 0.024 (upper end 0.031). So a test part is never
  reported as a reading; every p value of a test part printed in a RESULT (the p of X1, the p_B of X2; X3
  records no p value) carries the words "test part only"; the state HOLDS needs both parts. On those worlds the test
  part of X2 fired above twice its nominal rate (0.05) in every one of the six classes with no own part and no
  family share (0.052 to 0.140). The negative control may declare X2 void (below): at those six rates, with
  1000 decoys, the lower end of the 95% interval would lie above 0.05 in four classes and under it in two (the
  rates 0.052 and 0.064). This was known before the seal.
- Power at look 1 (100 worlds per class): with own 0.02, X1 0.90 to 0.98, X2 0.42 to 0.87, X3 0.20 to 0.51;
  with own 0.05, X1 0.99 to 1.00, X2 0.98 to 1.00, X3 0.74 to 0.97. So a reading that does not hold is weak
  evidence against a small own part, most of all for X3.
- Limits of the simulation: one generator of made-up worlds, not the real data; 200 resamples against 2000 in
  the run; look 2 only by the union bound (its third block below uses a model of look 2, not the locked look
  2); the negative control (decoys on the real data) is the check that does not rest on the generator. No
  threshold was changed because of the simulation.

The simulation's table, whole:

Sizes and power of the exploratory readings on made-up worlds (set N, one look).
Generator: the earlier plan's made-up worlds (made_up_tvi.card, its 20 classes), cut to this run's layout: 13 text rows, 20 hidden columns, testable twin pairs 1, 2, 3, 5. Seed 20261224; 2000 worlds per class with own 0, 100 per class with own above 0; worlds done 22900 of 22900; worlds that raised: 0.
Each cell: count / worlds read, rate, two-sided 95% Clopper-Pearson interval. Nominal one-look levels: X1 2^-F (1/64 at F = 6), X2 0.025, X3 2^-(pairs) (1/16 at 4 pairs). Role: n = null class, r = reported only (X1 under a family share: X1 cannot tell an own part from a family part), p = power (own above 0).

Whole readings at look 1 (test part and bootstrap lower bound above 0, 200 word resamples, the locked score_q2):

| class | role X1/X2/X3 | X1 | X2 | X3 |
|---|---|---|---|---|
| c00_planted_const_rho0.5_fam0.05_own0.0 | r/n/n | 97/2000 0.049 [0.040, 0.059] | 1/2000 0.001 [0.000, 0.003] | 2/2000 0.001 [0.000, 0.004] |
| c01_planted_const_rho0.5_fam0.05_own0.02 | p/p/p | 92/100 0.920 [0.848, 0.965] | 50/100 0.500 [0.398, 0.602] | 20/100 0.200 [0.127, 0.292] |
| c02_planted_const_rho0.5_fam0.05_own0.05 | p/p/p | 99/100 0.990 [0.946, 1.000] | 99/100 0.990 [0.946, 1.000] | 77/100 0.770 [0.675, 0.848] |
| c03_planted_const_rho0.7_fam0.05_own0.0 | r/n/n | 110/2000 0.055 [0.045, 0.066] | 0/2000 0.000 [0.000, 0.002] | 0/2000 0.000 [0.000, 0.002] |
| c04_planted_const_rho0.7_fam0.05_own0.02 | p/p/p | 98/100 0.980 [0.930, 0.998] | 78/100 0.780 [0.686, 0.857] | 44/100 0.440 [0.341, 0.543] |
| c05_planted_const_rho0.7_fam0.05_own0.05 | p/p/p | 100/100 1.000 [0.964, 1.000] | 100/100 1.000 [0.964, 1.000] | 93/100 0.930 [0.861, 0.971] |
| c06_planted_quality_rho0.5_fam0.05_own0.0 | r/n/n | 129/2000 0.065 [0.054, 0.076] | 0/2000 0.000 [0.000, 0.002] | 2/2000 0.001 [0.000, 0.004] |
| c07_planted_quality_rho0.5_fam0.05_own0.02 | p/p/p | 90/100 0.900 [0.824, 0.951] | 42/100 0.420 [0.322, 0.523] | 20/100 0.200 [0.127, 0.292] |
| c08_planted_quality_rho0.5_fam0.05_own0.05 | p/p/p | 100/100 1.000 [0.964, 1.000] | 98/100 0.980 [0.930, 0.998] | 74/100 0.740 [0.643, 0.823] |
| c09_planted_quality_rho0.7_fam0.05_own0.0 | r/n/n | 118/2000 0.059 [0.049, 0.070] | 0/2000 0.000 [0.000, 0.002] | 3/2000 0.002 [0.000, 0.004] |
| c10_planted_quality_rho0.7_fam0.05_own0.02 | p/p/p | 95/100 0.950 [0.887, 0.984] | 87/100 0.870 [0.788, 0.929] | 51/100 0.510 [0.408, 0.611] |
| c11_planted_quality_rho0.7_fam0.05_own0.05 | p/p/p | 100/100 1.000 [0.964, 1.000] | 100/100 1.000 [0.964, 1.000] | 97/100 0.970 [0.915, 0.994] |
| c12_null_const_rho0.7_fam0.0_own0.0 | n/n/n | 2/2000 0.001 [0.000, 0.004] | 1/2000 0.001 [0.000, 0.003] | 1/2000 0.001 [0.000, 0.003] |
| c13_null_quality_rho0.7_fam0.0_own0.0 | n/n/n | 2/2000 0.001 [0.000, 0.004] | 1/2000 0.001 [0.000, 0.003] | 2/2000 0.001 [0.000, 0.004] |
| c14_family_only_quality_rho0.7_fam0.1_own0.0 | r/n/n | 98/2000 0.049 [0.040, 0.059] | 2/2000 0.001 [0.000, 0.004] | 2/2000 0.001 [0.000, 0.004] |
| c15_own_quality_quality_rho0.7_fam0.05_own0.05 | p/p/p | 100/100 1.000 [0.964, 1.000] | 100/100 1.000 [0.964, 1.000] | 92/100 0.920 [0.848, 0.965] |
| c16_hetero_quality_rho0.7_fam0.0_own0.0 | n/n/n | 0/2000 0.000 [0.000, 0.002] | 1/2000 0.001 [0.000, 0.003] | 0/2000 0.000 [0.000, 0.002] |
| c17_instruct_axis_const_rho0.7_fam0.0_own0.0 | n/n/n | 4/2000 0.002 [0.001, 0.005] | 2/2000 0.001 [0.000, 0.004] | 13/2000 0.006 [0.003, 0.011] |
| c18_fan_const_rho0.7_fam0.0_own0.0 | n/n/n | 8/2000 0.004 [0.002, 0.008] | 4/2000 0.002 [0.001, 0.005] | 3/2000 0.002 [0.000, 0.004] |
| c19_kron_const_rho0.7_fam0.0_own0.0 | n/n/n | 2/2000 0.001 [0.000, 0.004] | 0/2000 0.000 [0.000, 0.002] | 0/2000 0.000 [0.000, 0.002] |

Test parts alone at look 1 (no bootstrap; an upper bound on the whole readings):

| class | role X1/X2/X3 | X1 | X2 | X3 |
|---|---|---|---|---|
| c00_planted_const_rho0.5_fam0.05_own0.0 | r/n/n | 97/2000 0.049 [0.040, 0.059] | 156/2000 0.078 [0.067, 0.091] | 173/2000 0.086 [0.075, 0.100] |
| c01_planted_const_rho0.5_fam0.05_own0.02 | p/p/p | 92/100 0.920 [0.848, 0.965] | 95/100 0.950 [0.887, 0.984] | 68/100 0.680 [0.579, 0.770] |
| c02_planted_const_rho0.5_fam0.05_own0.05 | p/p/p | 99/100 0.990 [0.946, 1.000] | 100/100 1.000 [0.964, 1.000] | 92/100 0.920 [0.848, 0.965] |
| c03_planted_const_rho0.7_fam0.05_own0.0 | r/n/n | 110/2000 0.055 [0.045, 0.066] | 149/2000 0.074 [0.063, 0.087] | 150/2000 0.075 [0.064, 0.087] |
| c04_planted_const_rho0.7_fam0.05_own0.02 | p/p/p | 98/100 0.980 [0.930, 0.998] | 99/100 0.990 [0.946, 1.000] | 87/100 0.870 [0.788, 0.929] |
| c05_planted_const_rho0.7_fam0.05_own0.05 | p/p/p | 100/100 1.000 [0.964, 1.000] | 100/100 1.000 [0.964, 1.000] | 97/100 0.970 [0.915, 0.994] |
| c06_planted_quality_rho0.5_fam0.05_own0.0 | r/n/n | 129/2000 0.065 [0.054, 0.076] | 149/2000 0.074 [0.063, 0.087] | 157/2000 0.079 [0.067, 0.091] |
| c07_planted_quality_rho0.5_fam0.05_own0.02 | p/p/p | 90/100 0.900 [0.824, 0.951] | 93/100 0.930 [0.861, 0.971] | 57/100 0.570 [0.467, 0.669] |
| c08_planted_quality_rho0.5_fam0.05_own0.05 | p/p/p | 100/100 1.000 [0.964, 1.000] | 100/100 1.000 [0.964, 1.000] | 96/100 0.960 [0.901, 0.989] |
| c09_planted_quality_rho0.7_fam0.05_own0.0 | r/n/n | 118/2000 0.059 [0.049, 0.070] | 142/2000 0.071 [0.060, 0.083] | 164/2000 0.082 [0.070, 0.095] |
| c10_planted_quality_rho0.7_fam0.05_own0.02 | p/p/p | 95/100 0.950 [0.887, 0.984] | 100/100 1.000 [0.964, 1.000] | 88/100 0.880 [0.800, 0.936] |
| c11_planted_quality_rho0.7_fam0.05_own0.05 | p/p/p | 100/100 1.000 [0.964, 1.000] | 100/100 1.000 [0.964, 1.000] | 99/100 0.990 [0.946, 1.000] |
| c12_null_const_rho0.7_fam0.0_own0.0 | n/n/n | 29/2000 0.015 [0.010, 0.021] | 134/2000 0.067 [0.056, 0.079] | 163/2000 0.082 [0.070, 0.094] |
| c13_null_quality_rho0.7_fam0.0_own0.0 | n/n/n | 35/2000 0.018 [0.012, 0.024] | 152/2000 0.076 [0.065, 0.088] | 175/2000 0.087 [0.075, 0.101] |
| c14_family_only_quality_rho0.7_fam0.1_own0.0 | r/n/n | 98/2000 0.049 [0.040, 0.059] | 182/2000 0.091 [0.079, 0.104] | 193/2000 0.097 [0.084, 0.110] |
| c15_own_quality_quality_rho0.7_fam0.05_own0.05 | p/p/p | 100/100 1.000 [0.964, 1.000] | 100/100 1.000 [0.964, 1.000] | 97/100 0.970 [0.915, 0.994] |
| c16_hetero_quality_rho0.7_fam0.0_own0.0 | n/n/n | 35/2000 0.018 [0.012, 0.024] | 127/2000 0.064 [0.053, 0.075] | 166/2000 0.083 [0.071, 0.096] |
| c17_instruct_axis_const_rho0.7_fam0.0_own0.0 | n/n/n | 34/2000 0.017 [0.012, 0.024] | 280/2000 0.140 [0.125, 0.156] | 405/2000 0.203 [0.185, 0.221] |
| c18_fan_const_rho0.7_fam0.0_own0.0 | n/n/n | 47/2000 0.024 [0.017, 0.031] | 105/2000 0.052 [0.043, 0.063] | 149/2000 0.074 [0.063, 0.087] |
| c19_kron_const_rho0.7_fam0.0_own0.0 | n/n/n | 27/2000 0.013 [0.009, 0.020] | 187/2000 0.093 [0.081, 0.107] | 212/2000 0.106 [0.093, 0.120] |

Test parts at look 1 or at a look-2 proxy (hidden vectors redrawn at correlation 0.8; a model of look 2, not the locked look 2), classes with own 0:

| class | role X1/X2/X3 | X1 | X2 | X3 |
|---|---|---|---|---|
| c00_planted_const_rho0.5_fam0.05_own0.0 | r/n/n | 182/2000 0.091 [0.079, 0.104] | 228/2000 0.114 [0.100, 0.129] | 287/2000 0.143 [0.128, 0.160] |
| c03_planted_const_rho0.7_fam0.05_own0.0 | r/n/n | 192/2000 0.096 [0.083, 0.110] | 210/2000 0.105 [0.092, 0.119] | 279/2000 0.140 [0.125, 0.155] |
| c06_planted_quality_rho0.5_fam0.05_own0.0 | r/n/n | 222/2000 0.111 [0.098, 0.126] | 214/2000 0.107 [0.094, 0.121] | 246/2000 0.123 [0.109, 0.138] |
| c09_planted_quality_rho0.7_fam0.05_own0.0 | r/n/n | 225/2000 0.113 [0.099, 0.127] | 212/2000 0.106 [0.093, 0.120] | 296/2000 0.148 [0.133, 0.164] |
| c12_null_const_rho0.7_fam0.0_own0.0 | n/n/n | 56/2000 0.028 [0.021, 0.036] | 187/2000 0.093 [0.081, 0.107] | 273/2000 0.137 [0.122, 0.152] |
| c13_null_quality_rho0.7_fam0.0_own0.0 | n/n/n | 65/2000 0.033 [0.025, 0.041] | 216/2000 0.108 [0.095, 0.122] | 295/2000 0.147 [0.132, 0.164] |
| c14_family_only_quality_rho0.7_fam0.1_own0.0 | r/n/n | 190/2000 0.095 [0.083, 0.109] | 243/2000 0.121 [0.107, 0.137] | 273/2000 0.137 [0.122, 0.152] |
| c16_hetero_quality_rho0.7_fam0.0_own0.0 | n/n/n | 68/2000 0.034 [0.026, 0.043] | 198/2000 0.099 [0.086, 0.113] | 270/2000 0.135 [0.120, 0.151] |
| c17_instruct_axis_const_rho0.7_fam0.0_own0.0 | n/n/n | 75/2000 0.037 [0.030, 0.047] | 370/2000 0.185 [0.168, 0.203] | 546/2000 0.273 [0.254, 0.293] |
| c18_fan_const_rho0.7_fam0.0_own0.0 | n/n/n | 75/2000 0.037 [0.030, 0.047] | 162/2000 0.081 [0.069, 0.094] | 235/2000 0.117 [0.104, 0.132] |
| c19_kron_const_rho0.7_fam0.0_own0.0 | n/n/n | 45/2000 0.022 [0.016, 0.030] | 251/2000 0.126 [0.111, 0.141] | 319/2000 0.160 [0.144, 0.176] |

Largest 95% upper end over the null classes at one look, and twice it (the union bound for "holds at look 1 or at look 2"):

- X1 (nominal 0.0156): test part 0.0311 (c18_fan_const_rho0.7_fam0.0_own0.0), two looks at most 0.0623; whole reading 0.0079 (c18_fan_const_rho0.7_fam0.0_own0.0), two looks at most 0.0157
- X2 (nominal 0.0250): test part 0.1560 (c17_instruct_axis_const_rho0.7_fam0.0_own0.0), two looks at most 0.3120; whole reading 0.0051 (c18_fan_const_rho0.7_fam0.0_own0.0), two looks at most 0.0102
- X3 (nominal 0.0625): test part 0.2208 (c17_instruct_axis_const_rho0.7_fam0.0_own0.0), two looks at most 0.4416; whole reading 0.0111 (c17_instruct_axis_const_rho0.7_fam0.0_own0.0), two looks at most 0.0222

A reading that holds is a pointer for a later test, not a finding.

### the negative control

- Look 1, set N, test parts only, no bootstrap. K = 1000 decoys asked for. In decoy d (1 to K) the 96 anchors
  of N are relabelled within their kinds by one permutation drawn from `tvi_common.rng(seed, 1, 9, d)` (the
  earlier plan's seed, the set index of N, stratum 9). The same permutation relabels the text side of every
  entering record: the text cell vectors t move; the surface covariates x0 stay with their cells (they are
  built from the words of the cell and the tokenizer, `tvi_records.x0`, so they describe the words, as the
  hidden side does); the cells are the within-kind pairs, all 528 kept. The hidden side is not touched.
- Inputs are built as stage 4 builds them; P by `tvi_score.observed_P`; the test parts by
  `tvi_score.part_b_tests`; the twin crossovers by `tvi_stats.twin_crossover` on E, for the pairs stage 4
  lists as testable.
- Decoy 0 is the identity. Its family means, F, T, p, B, p_B, own-minus-other and twin X, and the whole
  matrices P and E when the stage 4 record holds them, must equal stage 4's record of N within 1e-9. If any
  of them does not, the control is not computed ("replication check failed"; the record says which check
  failed). Decoys 0 and 1 also compute P by the
  locked code's slower reference path (`tvi_score.observed_P` with its check on); a failed reference check on
  either makes the control not computed.
- A decoy from 1 to K that raises the scorer's own error class (`tvi_common.TviError`) is skipped and counted
  (the count and the leading error texts are recorded), except a failed reference check on decoy 1 (above);
  an error on decoy 0 makes the control not computed.
  Any other error inside the control makes the whole control not computed, with its reason. The control also
  needs stage 4's record of N with a sign flip and every one of the 528 cells kept; otherwise it is not
  computed.
- Per reading, the count of decoys whose test part holds: X1, p <= 2^-F times (1 + 1e-9), only if F >= 6; X2,
  p_B <= 0.025; X3, every testable X above zero, only with at least 4 testable pairs. Each count is out of n,
  the number of decoys completed (0 < n <= K, recorded beside K), with its two-sided 95% Clopper-Pearson
  interval, beside the nominal rate. A reading is void in this run if the lower end of that interval lies
  above twice the nominal rate. A void reading is never reported as holding (wording READING_VOID_BY_CONTROL).
- Also recorded: the decoy quantiles 0.5, 0.9, 0.95, 0.99 and the largest value of T, of own-minus-other and
  of B, the real values and their ranks, p_word = (1 + the number of decoys at or above the real value + the
  number of decoys whose value is not finite) / (n + 1), n the decoys completed: a completed decoy whose value
  is not finite counts as at least as large as the real value. These are descriptions, not gates. A decoy
  breaks every link between the text records and the hidden states, the map they share included, so a low
  p_word says only that some link between text and hidden states exists on N within kinds; it is never a sign
  of the own axis. The seconds used.
- The control is deterministic for a given seed. What it can show: whether the test parts at look 1 reject
  too often on worlds that keep this run's rows, columns, kinds and covariates but break the word identity
  between text and hidden states. What it cannot show: whether R3 removes the right structure (a decoy keeps
  every row and column effect, so it tests the test parts under one kind of null only), and the rate of a
  reading over two looks.

## 6. files

### locked files (sha256)

- `tvi_common.py` `c7f05781753ac6a397a6beb90298b7435ae41300a74294f0190a33b500b2991f`
- `tvi_prompts.py` `57bfb43425d2af22ace4f1a0d7138879c77fe414e5f0e7efba03e1234c19be4d`
- `tvi_elicit.py` `e066c9f139488481e45ff0d10447767536250f4de3affb73213c033439a01f30`
- `tvi_extract_layers.py` `77d4b708e7a5bd275bea8f364ae0da673358f80a9ae865ff3aa96211cc38b3a9`
- `tvi_steer.py` `13310c6e29bee4522bcc15df41b22f37087b817308374509e843bedddee80306`
- `tvi_records.py` `2923277599b55b6e57e81e0f11885b37e21261cd311dc6e9fd97c588f480e220`
- `tvi_stats.py` `aae52213c45ca126037c9bf3eef7be785eb5632049bec36dc6609a5a582f6603`
- `tvi_score.py` `bfb844103af9565a8ba91e6784fa7ad2f9689fc454949744cd445f690aa73a8b`
- `tvi_build_table.py` `16f77521c65139dc06c539b50227d90165975e3ab856978b125904b439a95359`
- `made_up_tvi.py` `95dcc08477d24df29c11f922288de0d93cd81720a3453bd70e3b2bb72028ba72`
- `tvi_sealed_table.json` `9eef0ea2714d90f177c3cab68c90f634489451e27f43cdd0b0227a9e4e710896`
- `tvi_gpre.json` `386123eaa0884b4ce35070d1930cb300681be68b9df6d9b719b83e5a8b4bb97a`
- `fresh_words.py` `861e4b9637118936a2deb8f2fba4cabd5aa722b4c371bf0c30a530f1bcda0ca1`
- `extract_reps_clean.py` `fd52834589d69975022cbb1d285acbb51e23313d39189c4d2dfed526bac44800`
- `extract_reps_fresh.py` `ad4dd345bef4f5946c7930d8cae24624ce8a948653e6b4d4ba94a367eb3658ae`
- `run_forward.py` `f72a64f00d71cf501e68dab55d3a4e37c82ea2347263903b5c4c32616009fb15`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`
- `run_landmarks.py` `11c8c2b2d0f4499a004720b290646ec22d626d17766761a15fb007567723aff4`
- `run_vote.py` `27c37a8bb3e86b59fbbd930056968195562a40ffc56e6131369a5157ae86bdba`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `telepathy_landmarks.py` `0d02292e77d8119c459094d51c78b194025930ab66639a09c1be6af9e5d97830`
- `telepathy_search.py` `e9e8cc7028944196ebc953d11ef6c76d6dafb947e4feccca3c0be4c41f6b376c`
- `telepathy_vote.py` `2a171a40a50995d16775cd5252dd2b3042140c9648f6e03a7bdd8490b37fcb6d`
- `extract_fresh_meta.json` `935757bdb4174bb43fae40c68cd38f718b87fe8c5b7889719af07151eeb9932b`
- `reps_fresh.npz` `ac4f2ac897cdf78d0478539db3f0d97496196c28c12814ce06d6671db286b27e`
- `reps_clean.npz` `31969be7220dcceca56146f080100fc09cc65de2bc165cfe2635cb0614336e91`
- `dictionaries_forward.npz` `9932e4d2d64b739111e7b1118a74f124a416d25ec6f1972426332646b1c6425d`

These 27 lines are the earlier plan's lines 1438 to 1464, byte for byte. They are read by
`tvi_common.check_locked`. Each sealed step of the earlier run ran it on the earlier plan once, at its start,
through `tvi_common.assert_sealed` (the earlier scorer in its main, `tvi_score.py` line 2337). This plan's
scorer runs it before stage 1 of every start and resume: on this plan directly, and on the earlier plan
through `tvi_common.assert_sealed`. No other line of this plan has their form.

### new locked files (sha256)

| file | sha256 |
|---|---|
| `tvi_score_kinds.py` | `e89e5edc952400aad9e1d317510c9ecdbf2f66257118f79f5755e69352afe98e` |
| `tvi_kinds_extras.py` | `b66fc8a39d942ea78e9bfce2d01561b6de1d0fc4f7357b0963d77af90bf11171` |
| `tvi_kinds_inputs.json` | `b84546be94e93b2689904ae3e34e0dbac6134e700b97f10902e1b2a36d221b79` |
| `PREREG_text_vs_insides_2026_12_23.md` | `efec3213d1ad90c1a2abada4a4a3d2742723203a059155fa385c5af635fee8f9` |

`tvi_common.check_locked` does not read these rows (a table row starts with a bar). This plan's scorer reads
them before stage 1: the table must name these four files and no other, and each file next to the locked
files must have the sha256 of its row. The files outside the folder that a sealed path reads are those of
the earlier plan's section 6, unchanged. As in the earlier plan, the scorer's runner and the RESULT writer
are not locked files.

## 7. the run, refusals and deviations

### the command line

    python -B tvi_score_kinds.py --plan PREREG_text_vs_insides_kinds_2026_12_25.md
        --run-plan PREREG_text_vs_insides_2026_12_23.md --out OUT --score-dir DIR [--procs 8] [--resume]

OUT is the earlier run's output folder; DIR is the score folder of this plan, outside OUT. The command line
has no test hook, no `--gpre` and no `--n-boot`. `--selftest`, `--print-fence` and `--check-fence` are checks
that score nothing.

### before stage 1

Before stage 1 of every start and every resume the scorer checks, in this order: GEQ_BOUND is None; this
plan is sealed as its own prereg line and passes `tvi_common.check_locked` (the 27 lines), its table of new
files matches the files on disk and names the earlier plan with its sha256, and its gates fence equals the
scorer's; the earlier plan passes `tvi_common.assert_sealed` (its seal line and its locked files); the
earlier plan's seed is accepted (`tvi_common.check_seed_accepted`); the inputs equal the manifest and no extra
file exists; DIR is not OUT and not inside OUT; without --resume, DIR is fresh; with --resume, DIR is as the
resume rule below asks; the world is built from the earlier plan's seal record and seed and narrowed to J and
N (gated N, no set without kinds) before any stage reads an input; the G-PRE summary passes
`tvi_score.check_gpre_bound`. Then the scorer takes an operating-system lock on the file
DIR/scoring_lock_kinds (one scorer per score folder; the file holds the process id and stays in DIR after the
scorer ends) and reads the folder's state again under the lock. A score folder is fresh when it is absent,
empty, or holds only the file scoring_lock_kinds. Any failure, or an error on the command line: a message on
stderr, exit 3. A refusal before stage 1 writes nothing but, at most, the score folder and its lock file.
That is not a run. When every check has passed, the scorer writes the identity file
DIR/scoring_identity_kinds.json: this plan's sha256, the earlier plan's sha256, the seed, the sha256 of the
inputs manifest, the list of resumes of this score folder, and the list of search-cache files dropped
(`cache_dropped`).

### the stages and the receipt

Stages 1 to 7 are the locked stage functions, called unchanged, each written to its stage file in DIR (write
once, chained). Stage 3 keeps a search cache in DIR/search_cache (the locked code's own cache, one file per batch
of searches; every batch draws from its own seeds). Only stage 3 reads that cache (`tvi_score.py` line 1278). So
the scorer checks it once in an attempt, right before stage 3 runs (at a fresh start or at a resume), and at no
other time: it opens every cache file and reads each member whole. A file that cannot be opened or read whole,
for whatever reason (a file cut short, a missing member, an operating-system error such as a denied permission),
is recorded in the identity file under `cache_dropped`, as an entry (resume, stage, file, error class), where
resume is the index of the attempt (0 for the fresh start, k for the k-th resume) and stage is 3; only then is
the file removed, and then the removal is printed; stage 3 searches that batch again from its own seeds, which
gives the same values. Nothing is printed for a file whose removal failed: that attempt aborts (below). A file
that vanished between the listing and the removal counts as removed. A removal is never a refusal
and never a stop. If the entry cannot be written or the file cannot be removed, the attempt aborts at stage 3
(exit 4) with a message that begins with the words "search-cache check before stage 3"; an entry written before a
removal that failed stands, and the next attempt meets the file again and records it again. An attempt that does
not run stage 3 checks no cache file; a cache file damaged after stage 3 is read by nobody, and it is not
checked, not removed and not recorded. Then the extras (section 5), written to DIR/extras_kinds.json with the
sha256 of stage files 1 to 7. Then the receipt checks (stage 8: input digest, stage chain, the lab's rescore of
the receipt over this plan's fence equals the scorer's verdict, the fence is total with no unreachable row), and
the receipt DIR/receipt_tvi_kinds.json, written once to a temporary name and renamed. The scorer prints its
sha256. The copy that goes into the repository is a byte copy of that file named
receipt_text_vs_insides_kinds_<date>.json, with <date> the UTC date of the receipt file, written as in the
earlier file names (2026_12_24 style), next to this plan. The receipt holds both plans with their sha256, the
seed (the earlier plan's) with `seed_source` "earlier plan", the locked files' sha256, the inputs, the versions,
`result.not_computed_stage`, `result.stopped`, `result.gate_pass` (the 15 raw gates), `result.derived`,
`result.gate_status`, `result.verdicts`, `result.exploratory`, `result.control`, the stage records, the verdict,
the gates and their sha256, `resumed_after_stage` (one entry per resume, in order; empty for a run that was not
resumed) and `cache_dropped` (empty for a clean run).

### exit codes

- 0: a receipt with a computed verdict was written (INVALID included).
- 6: a stop receipt was written: its verdict is NO_VERDICT__STAGE_n_NOT_COMPUTED. Final: the run is not
  scored again.
- 3: refused before stage 1 (a failed check or a command-line error); nothing written but, at most, the score
  folder and its lock file; not a run. Once stage 1 has started the scorer never exits 3.
- 4: aborted, no receipt, resumable with --resume: a memory error, a disk error (any operating-system error,
  a missing file or a denied permission included), an interrupt, a stage file that differs between the checks
  before stage 1 and the run's own read, or a receipt that could not be built or written.
- 1: a selftest that failed, or a fence check that found a difference; these score nothing. A scoring
  command never returns 1 by itself: when the runner sees 1 from it, the scorer was killed from outside (next
  item), or an error escaped the scorer's own handling (then with a traceback in its log), which is a failure
  of the scorer to keep this plan's rule and is reported as such in the RESULT.
- A kill from outside (by the lead, by the runner's guard, by the system) gives the scorer no exit code of its
  own: the runner sees 1 or the killer's code, with no traceback and no receipt. A guard stop is reported as a
  guard stop. Any other end from outside after the scorer's checks before stage 1 had passed is reported as the
  scorer ended from outside, and the run is then resumed like exit 4. An interrupt during the checks before
  stage 1, at a fresh start or at a resume, is passed on to Python, which ends with its own code for an interrupt
  (not 3) and a traceback; the scorer wrote nothing but, at most, the score folder and its lock file. Such an
  interrupt, and an end from outside other than a guard stop before those checks had passed, are reported by the
  runner as not a run (refused, with the reason NOT A RUN and no exit code of the scorer's): the runner sees the
  score folder and its identity file as they were before the attempt (the scorer writes its identity file, or
  appends the attempt to it, only after those checks have passed and before any stage runs). Neither is a run:
  the lead starts it again as it was started, fresh or with --resume.
- A dead worker does not give exit 4. Stage 3 runs its searches in a `multiprocessing.Pool` of the locked code
  (`tvi_score.py` line 662). If a worker process dies, that pool raises nothing: stage 3 waits for ever. No
  automatic watchdog is added. A hang sign: two readings of the scorer's process tree, at least ten minutes
  apart, show the same process ids (the scorer and its workers) and no process with more CPU seconds than before.
  One reading, or two readings whose process ids differ, is no sign: the locked stage 3 starts a new pool of
  workers for each word set, and stage 4 runs without workers. Only on a hang sign may the lead end the scorer's
  process tree by its pid; that end counts as an end from outside. The run is then resumed like exit 4. The
  scorer's abort classes also name `concurrent.futures.BrokenExecutor` and `multiprocessing.ProcessError` (a
  general error class of that module), but no stage of this scoring is known to raise either when a worker dies.

### rules

- Once stage 1 has started, every path ends in a receipt, or in an abort that is resumed. An error inside a
  stage or inside the receipt checks that is not of an abort class (a memory error, a disk error, an
  interrupt or an exit) writes a stop receipt: `result.not_computed_stage` = n, the error recorded (class,
  message, file and line), every derived gate 0. The fence scores it NO_VERDICT__STAGE_n_NOT_COMPUTED.
- Inside the extras (section 5) a memory error or an operating-system error (a disk error among them) is an
  abort (exit 4, resumable); the extras use no worker pool. Any other error inside them is recorded in the
  receipt (computable false, with the reason) and the receipt is written as usual; no verdict depends on the
  extras. If the extras change the stage outputs the receipt reads, or their record cannot be written for a
  reason outside the abort classes, the receipt is a stop receipt at stage 8.
- A refusal of the earlier scorer's kind (a pool under 10 models for a column, no hidden matrix passing on N,
  an empty mask, a fence that disagrees) ends the run without a verdict, as in the earlier plan, and is now
  recorded inside a stop receipt with its stage and reason. If no receipt can be written at all, the scorer
  exits 4 (next rule); if the scoring then ends with no receipt, the run stays without a verdict and the
  RESULT says so (wording NO_RECEIPT).
- Every receipt the scorer writes carries a verdict string of this plan's fence that the lab's rescore of the
  receipt's own gates reproduces; the verdict is never null. If a receipt check of stage 8 fails, or the fence
  cannot score the receipt, the receipt becomes a stop receipt with `result.not_computed_stage` 8 (the fence
  row NC_S8, verdict NO_VERDICT__STAGE_8_NOT_COMPUTED); a stop at an earlier stage n whose receipt could not
  be built at once keeps stage n. If a stop cannot be written as a receipt at all, the scorer exits 4 and
  writes none. That stop is then not final: a resume runs the stopped stage again from the same inputs and
  seeds, and a stage that stopped for a reason in its inputs stops again (its record survives only in the
  log). A stop receipt that was written is final.
- Resume: after exit 4, a kill from outside or a guard stop, the lead runs the same command again with --resume,
  by hand, one attempt at a time. It accepts a score folder whose identity file names this plan's sha256, the
  earlier plan's sha256, the seed and the inputs manifest's sha256 of this start, which holds no receipt, and
  which holds either no stage file or the stage files 1 to m with an intact chain, with or without the extras
  file. It refuses an extras file with no stage file, and fewer stage files than the last resume's (a resume
  after stage m needs at least the stage files 1 to m). It computes from the next stage on. Stage files are never
  rewritten. An extras file is reused only if it names the sha256 of the stage files 1 to 7 that are present;
  otherwise the extras are computed again. Every resume that passes the checks before stage 1 is appended to the
  identity file, those that abort again included (a resume refused before stage 1 changes nothing), and the
  receipt's `resumed_after_stage` lists them all (0 for a resume before any stage file existed). A resume is a
  deviation and the RESULT lists it with its times. A stop receipt is never resumed.
- Three in a row. A deterministic fault (a missing file, a denied permission) can end the same stage on every
  resume. The rule, the same word for word in this plan, the runner and the lead's checklist: the row counts
  attempts that passed the scorer's checks before stage 1 and then ended without a receipt, at one and the same
  stage (the stage after the highest stage file present when the attempt ended), in one of three ways: the
  scorer's own abort (exit 4), an error the scorer did not catch, or an end from outside by anything other than
  the runner's guard (a hang the lead ended counts). Not counted, and not breaking the row: a stop by the
  runner's guard, a start the scorer refused before stage 1, a start the runner refused, and an interrupt before
  stage 1. An attempt that ends at a later stage starts a new row. After three in a row the runner refuses every
  further start in that log folder, with --resume or without, and the RESULT reports a scoring that did not
  complete. That scoring has no receipt and no verdict.
- What is a run: a start of the scorer that passed the checks before stage 1. The run of this plan is the
  start that writes its receipt, with the starts it resumed.
- The scorer is started by its runner under an outside guard of memory and free disk space. The runner, the
  guard and the RESULT writer are not locked files, as in the earlier plan, and the guard's bars are not
  rules of this plan. A stop by the guard writes no receipt; the runner reports it as a guard stop, and it is
  resumed like an abort.
- A deviation is any departure from this plan: a resume, a change to a locked file, an input, a setting, a bar
  or the order of stages, a second start of the scorer after a stop receipt. Each is listed in the RESULT
  with what happened, when, and which files it touched. The earlier run's own deviation (the layers step of
  mamba-790m stopped by the disk guard and run again, as the earlier RESULT says) is inherited and listed.

## 8. results seen before this seal

a. Everything the earlier plan lists in its section 8 (lines 1667 to 1739) was seen before this plan too:
   the ten earlier telepathy v1 results, the forward test's 0.881 on J, 0.668 on N and 0.994 on R, the
   outside numbers of arXiv 2602.00628, the prior, the G-PRE outcome, the pilots, the print of part of the
   word lists in round 3, the revisions of the statistics. Its item g ("Not seen: any text-arm output ...")
   no longer holds; items b to l below replace it.
b. The earlier run was carried out under the earlier plan (seal commit 7b5be645). All 20 layer steps, 18 text
   steps and 4 steering steps ended OK. One layer step (mamba-790m) was stopped by the disk guard at
   2026-12-24T01:31:39Z and run again, OK at 01:43:16Z. One text arm halved its batch on out of memory
   (granite-3.1-2b, J, 64 to 32). No model was dropped.
c. The earlier scorer wrote its stage 1 file and refused in stage 2 ("FAIL: q2_transform: fewer than 3 kept
   cells"), because the mask of R kept no cell. It wrote no receipt. Its log holds no number past the line
   that it wrote the stage 1 file.
d. What the stage 1 file and the records log show (text side only):
   - the earlier G0T: its bit is 0 (fail) in the stage 1 file, and the records step's summary line reads
     "[records] done: 18 records, G0T count rule 0". Under the earlier verdict table that failed G0T makes
     every axis INVALID (section 1);
   - records entering G0T: J 13 of 18, N 13 of 18, R 0 of 18; the Q2 and Q1 entering lists equal the G0T
     lists; the Q2 cell masks keep 528 of 528 cells on J and on N, 0 of 4560 on R;
   - every record passed the label-mass and valid-rate bars on every set; every record that did not enter
     failed on split-half reliability alone;
   - the reliability bars of the earlier plan: rel_margin 0.4 on J and N, 0.5 on R. The values of the
     entering records: 0.619 to 0.920 on J, 0.750 to 0.952 on N; on R 0.000 (six records) to 0.489, all under
     0.5. The per-record values were read (item f); they are the rho_t of the zA term of R3 on N;
   - the same five records did not enter on J and on N: Llama-3.2-1B-base, gpt2, gpt2-large, pythia-410m and
     TinyLlama-1.1B;
   - what follows by counting, before any hidden number: on N the 13 records come from 6 of the 9 text
     families, so G2 is untestable on N at both looks and the own axis reads OWN_AXIS_UNTESTABLE in any valid
     run; twin pair 4 has no base record on N, so G3b is untestable; G0T of this plan passes.
e. This plan was written after c and d, and its text was completed after g to i. Taking R out was decided
   after the outcome of the text gate on all three lists was known. Every other rule is the earlier plan's;
   where a detail had to be decided (seed, score folder, stop receipts, fence form, token names, exploratory
   readings, negative control), the choice and its reason are in the table of section 2.
f. Who read what of the earlier run. While the run went on the lead listed its output folder, measured its size and
   read its logs, markers and lock file. The lead read, after the refusal: the scorer's log, the stage 1 file (whole),
   the records log's per-record lines, the summary log, the stopped step's log and the locked code; and, while the
   earlier RESULT was written, the meta.json of one text step (its batch fields, seconds, events and field names). The
   lead copied the stage 1 file, the summary log, the scorer's log, the records log and the stopped step's guard log
   to a working folder. A wave of readers then read the counts and lists of the stage 1 file and the locked code, to
   map the work for this plan. Review agents of later waves read the stage 1 file whole and the records log (the
   per-record rel_margin values among them), the run's logs (summary, scorer, records, the stopped step's guard log),
   the earlier RESULT, and the hidden-side facts of items g to i as the lead wrote them in the lead's working notes.
   The agents read the lead's copies: the search of section 1 finds no call of an agent that opened a file under the
   run's output folder. The stage 1 file holds text-side numbers only (the G0T record and the records' bars, masks and
   lists); as far as the search of section 1 shows, no agent read a hidden-side number of the earlier run beyond items
   g to i.
g. Rehearsal 0 (script `reh0.py`, its seed 20261224; 2026-12-24, run by the lead alone): the locked stage functions 1
   to 6, called by its own script on a world that script narrowed to J and N, on the real output folder (it never ran
   this plan's scorer: the script imports the locked `tvi_score`), with the text anchors renamed in memory inside each
   kind (one within-kind permutation of the anchors per set, the same for every record; the covariates x0 stay with
   their cells), with seeds of its own made from 20261224 (not the seed of either plan), 2000 bootstrap draws and 8
   processes; the steering stage was not run. Every stage completed without a refusal (seconds: stage 2 28, stage 3
   1153, stage 4 56, stage 5 3528, stage 6 127; 4892 in all; peak memory about 3.3 GB above the start). After it all
   322 manifest files of the run folder matched (sizes and sha256) and no file under the folder was newer than the
   earlier run. What it wrote: the stage 3 search is told no anchor names, so the matchings it found and wrote (its
   stage 3 file and its two record search-cache files; its other four search-cache files hold its impostor and ceiling
   searches) are the matchings of the real text tables against the real hidden tables, written under the renaming.
   With the renaming, which the script and its seed give, they yield the word-level join within kinds of the real
   records; the kind-level numbers in the same file (per pair `kind_acc`, `n_right_kind`, which pairs reach the bar of
   24) equal their true values as they stand. Its files of stages 4 to 6 were computed from the same renamed tables
   and may hold further numbers that could be turned back the same way; neither the lead nor an agent of the lead has
   analysed which. Who opened what: while rehearsal 0 ran the lead listed its folder, opened its stage 2 file (hidden
   side, and noise ceilings computed from each side's own reliability; no join), printed the names, types and lengths
   of that file's fields and read the fields that item h lists. Neither while rehearsal 0 ran nor after it ended did
   the lead look into its stage 1 file, its files of stages 3 to 6 or its six search-cache files. Programs run by the
   lead and by the lead's agents opened them three ways: hashing tools (`bind_folder.py`, `check_facts_k.py`) that
   read their bytes and print names, sizes and sha256 only; one byte comparison by the lead of its stage 1 file with
   the made-up run's stage 1 file (`cmp`, 2026-12-24, 16:05Z), which printed only that the two differ; and one text
   search of a review agent for the id of a ruling over every .md and .json file under the lead's working folder for
   this plan (`grep -rn`, 2026-12-24, 18:36Z), which read its six stage files like every other such file and printed
   no line of them. A search of the record of every tool call of the lead and of the lead's agents finds no other call
   that opened a file of it (some listed its files; other file searches walked its entries and opened none); section 1
   says what that search reads and what it cannot see. The lead also read its log (completion lines, seconds, and
   counts of searches, cells and anchors; review agents read that log too). Of its gate bits only G0H was read (from
   its stage 2 file; item h). Its bits for the twin gate follow from what was read: four twin pairs are testable on N
   (item h), under the five that G3b needs, so G3b_untestable is set and G3b cannot pass, as the count of records
   fixes in any case (section 1). No other gate bit of rehearsal 0 was read, and of the gates only G0H and
   G3b_untestable are computed from its stage 2 file alone (the table `GATE_STAGES` in `tvi_score_kinds.py`). The lead
   will not look into its files of stages 1 and 3 to 6 or its six search-cache files, and no program run by the lead
   or by an agent of the lead, other than a hashing tool or a listing of names, is to open a file of rehearsal 0's
   score folder, at least until the scoring under this plan has ended; such an opening would be a deviation (section
   7), listed in the RESULT. Its script, its logs and every file it wrote are bound by sha256 in item k. The same
   script was also run on a made-up output folder (stages 1 and 2); that is not a rehearsal on the real outputs, and
   item k binds it as such (reh0_madeup).
h. From rehearsal 0's stage 2 file, hidden-side facts only, the lead read (two commands of 2026-12-24, 10:01Z: one
   printed the names, types and lengths of the file's fields, the other what follows): the G0H record (its bar, the
   models' flags cut at 160 characters, its pass bit, and that it was computable): G0H passes on the real hidden data;
   the stored-load control (old models present, the count of new models, inputs ok) and the list of dropped models,
   which is empty; the count of hidden models that pass on each set and the lowest and highest half reliability on
   each set: all 20 hidden models pass the template-half bar on J and on N (half reliabilities 0.975 to 0.993); the
   count of testable twin pairs and, for each pair, its two models, its flag and the opening 80 characters of its
   record on N (its computable flag, the observed crossover and its lower bound, as far as 80 characters reach): twin
   pairs 1, 2, 3 and 5 are testable on N and pair 4 is not (its base record did not enter); so the hidden-side values
   behind twin testability were seen. That twin testability used rehearsal 0's own bootstrap draws; this plan's scorer
   draws from the earlier plan's seed, so a pair whose lower bound lies near zero could fall the other way. None of
   these facts changes a rule of this plan.
i. Apparatus: `nonfinite_label_logits` is 0 in the four steering metas of the run (read by the lead's script of
   2026-12-24, 09:53Z, which parsed the steering folders' .json files whole and printed that field and the files'
   names; section 1). It bears on the gate GC0, one of whose conditions for a steering model is finite outputs
   (section 3), and so does the line "steering margins finite: yes" that the last rehearsal printed (item k). Of the
   inputs of GC0's other conditions (the zero-hook differences, the step's own `gc0_max_abs_diff` among them, and the
   split-half of item Gamma) no value was seen by the lead or by an agent of the lead, as far as the search of section
   1 shows.
j. Made-up data only: the scorer of this plan, its extras and its tests were written after the earlier RESULT
   and tested on made-up output folders and made-up worlds; their builders read verdict strings of made-up
   worlds only. The sizes of section 5 were measured on made-up worlds with this run's layout.
k. The rehearsals, bound by sha256, and what was seen of them. Every rehearsal on the real outputs is listed below
   with the sha256 of its script and of each file it wrote, and with what was read of it. A completion fact of a
   rehearsal on the real inputs can carry information about the hidden side (for example, that no pool refusal
   happened on N says that enough hidden models passed the template-half bar on N). The list's form. A line that binds
   one file reads: FACT-FILE, the file's bare name, its size in bytes, its sha256, separated by single spaces. A line
   that binds a folder reads: FACT-TREE, the folder's bare name, its number of files, its total bytes, and one sha256
   taken over the sorted lines "relative path, TAB, bytes, TAB, sha256, LF" of all its files (relative paths with
   forward slashes, sorted in byte order); a fact line holds nothing else and may be indented by up to four spaces. A
   line whose leading word, after any indent or list mark, is one of these two fact words and that does not have this
   form fails, unless every field after that word is format text written <...>. Names are bare names, never paths. The
   list binds these twelve names, each once, and no other: the files reh0.py (the script of rehearsal 0), reh0.log
   (its log) and reh0.guard.log (its guard log); the folders reh0_score (every file rehearsal 0 wrote; item g) and
   reh0_madeup (the same script's dry run on a made-up folder, not a rehearsal); the files decoy_run.py (the last
   rehearsal's tool), test_scramble.py (its proof script), test_scramble.log (the proof's log, made with the final
   bytes of the tool and of this plan's two new code files), stage1_g0t.json (the earlier run's stage 1 file, the
   tool's reference), reh1.console.log (the last rehearsal's console output) and reh1.guard.log (its guard log); and
   the folder reh1_score (every file the last rehearsal wrote). Other lines of the list say, in words, who ran each
   rehearsal, when, with what, and what of it was read. The fill tool checks the form of every fact line and that the
   list binds the twelve names, each once, and no other; the lead's checklist recomputes every listed sha256 from the
   files themselves before the seal and fails on any difference. The last rehearsal is the one run on the real outputs
   of the rehearsal tool `decoy_run.py` (a tool of the job, not of the repository; its own sha256 is in the list). The
   tool has one mode: it cannot run unscrambled. What it does: (1) Stage 1 (text only: it reads the stored per-record
   summaries, masks and lists) and stage 2 (hidden side: it reads hidden arrays and the cell covariates) run on the
   records as they are. So the bits of G0T and G0H are real apparatus bits, the stage 1 file the tool writes holds the
   real text-side numbers (on J and N, the numbers that point (6) compares equal those of the reference stage 1
   record), and the stage 2 file and the hidden-only searches of stage 3 (ceiling, impostor) are real hidden-side
   numbers, written and not looked into by the lead (the programs that read the files of the folder reh1_score are
   named below). Before stage 1 the tool checks the members of every record: a member of a J or N record that the
   scramble does not know refuses the run before stage 1 (exit 3), so no text-derived array of J or N escapes the
   deal. The R members are left as they are: the tool loads them with the record and hands them on unchanged, and no
   stage reads them (the world is narrowed to J and N). (2) Right before stage 3 starts, every text-derived array of
   every loaded record of J and N is replaced in memory by a seeded deal of its own values: the tables over all anchor
   pairs (rating, Q1, q1_imputed) share one deal over the 4560 pairs; the arrays over the within-kind cells (D, D_bin,
   q2_raw and the half vectors) share one deal over the cells of the set's mask; the cell covariates x0 get a deal of
   their own; the per-anchor vectors get a deal over the anchors. Before a deal the value tuples are put in an order
   that depends on the values alone, so each scrambled array depends only on the list of its values and on the seed,
   never on which pair of words a value belonged to. One deal for all tables is impossible: a deal of the pairs that
   kept the within-kind cells in place would keep the kind blocks. The stage 3 entry checks that every record it is
   given carries the scramble's mark; a missing mark ends the run with exit 4 and no receipt. (3) Stages 3 to 7 and
   the extras read only scrambled text arrays. The reliabilities and the entering lists reach them from the stage 1
   file, unchanged; numbers recomputed from the scrambled halves would differ and nothing recomputes them. (4) If a
   pair deal or a cell deal turns out to be a renaming of anchors (the pairs of one anchor all land on pairs that
   share one anchor), the tool ends the run with exit 4, a message and no receipt; it does not draw again, so its
   output never depends on the original arrangement. (5) The steering side: the locked loader reads every steering
   output (its checks of the done marker, the mode and the plan hash run); before the noise replaces a margin the tool
   checks whether it is finite, and it prints one line for all models together, "steering margins finite: yes" or "no"
   ("no" also when no steering model loaded), and nothing else of them; every margin is replaced by seeded noise of
   the same shape before any statistic is computed, so no bit of part D is real, GC0 included; the stage 7 entry
   checks that every margin carries the noise mark; a missing mark ends the run with exit 4 and no receipt. The stage
   7 file it writes holds, beside the noise, two real apparatus fields, gc0_meta_max_diff and n_usable (a count), and
   design facts: n_items, the models and their sources, and the lists of missing and dropped models. (6) It compares
   its stage 1 record with the reference stage 1 record given on its command line (per set the entering lists and
   rho_t; per record and set the reliability numbers and passes) and prints only "stage 1 equals the reference: yes",
   "no", or "not computed" when it wrote no stage 1 file; "no" ends it with exit 8. (7) It prints per stage done or
   raised and seconds, the extras done or not computable, the bits of G0T and G0H marked "apparatus (real)", and every
   other bit and the verdict marked "noise"; its receipt carries `seed_source` "rehearsal". (8) Everything it writes
   lies inside its score folder, and its console lines go to standard output only; it writes nothing under the output
   folder, and it lists the whole folder (every entry, size and mtime) before and after; a difference ends it with
   exit 7. Before such a run the tool must have passed its proofs on made-up worlds, with the bytes bound here, and
   the list names the log of those proofs (test_scramble.log): on a made-up world with a strong planted join, the
   unscrambled scoring joins (G1 1) and the scrambled one reads at chance at word level and at kind level (within 0.01
   of 1/96 and within 0.03 of 1/8), with G1 0; a world whose text anchors are renamed gives the same files from stage
   3 on (times and the fields that name input or earlier files taken out); a world whose steering margins are
   multiplied by 10 gives the same stage 7 record. So nothing such a run computes or writes is a quantity of the real
   text records against the hidden states or of the real steering effect, and none can be rebuilt from what it wrote;
   of the steering outputs nothing is seen but the loader's checks and the line on finite margins. As far as the
   search of section 1 shows, only what the list says was read was read:

   - Rehearsal 0 (items g and h): run by the lead alone, once, under the lead's guard program (it ends a run
     when the memory commit stays above 90 percent for 2 seconds, when free disk falls under 6.0 GiB, or when
     the commit limit has grown by 256 MB; it did not act), from 2026-12-24T09:57:40Z to 2026-12-24T11:19:15Z
     (the guard's start and end lines), exit 0, with `--procs 8 --n-boot 2000` and the earlier plan as its
     plan file. Its guard log holds the guard's lines on memory and disk and the command line; the lead and
     review agents read it. Review agents listed the names and sizes of rehearsal 0's files; one text search
     of a review agent read its six stage files and printed no line of them (item g).
    FACT-FILE reh0.py 5824 e9fcb9ffd48b7895de0043de5a6c5d5bc8ac96dcea5feeccf89dab78e99faaa7
    FACT-FILE reh0.log 13810 674022988da1d4993b5817af42920adf65d4a9c78302ff50f7b94f2f5b86b7cd
    FACT-FILE reh0.guard.log 12796 33d61d60ee53874b24b8549b378cff4147bd9a3bd93ebbdd348595f266c10ba7
    FACT-TREE reh0_score 12 1788854 c1156466b19a2a12b4863a32f77fa28348675f39db5822790a9d2bed50ec56c7
   - The same script on a made-up output folder (stages 1 and 2, by the lead, 2026-12-24T09:57Z, to try the
     script right before rehearsal 0): made-up data, not a rehearsal on the real outputs. The lead hashed its
     two files, searched them for the names of output folders (found none) and compared its stage 1 file with
     rehearsal 0's (2026-12-24, 16:05Z; item g); the text search of item g read the two files too.
    FACT-TREE reh0_madeup 2 33522 f3cff0870b54f54f7b07abb56c6b193c4a32bc703b0cd10d1b7f16d3098a06ae
   - The rehearsal tool, its proof script and the proof's log. The proof was run by a review agent of the lead
     on made-up worlds, from 2026-12-24T21:44Z to 2026-12-24T23:15Z: 19 proofs passed, none failed. The log
     opens with the sha256 of the tool, of the proof script and of this plan's two new code files; they equal
     the bytes bound here and in section 6. Three things a reader of these files should know. The proof's driver
     commands are the log's lines that begin with "[driver]"; the proof script's header does not give them. The
     log's line ends were changed from CRLF to LF after the proof ended, and the line below binds the LF bytes.
     The unscrambled reference scoring that proofs 3 and 4 compare against was made by an earlier version of the
     scorer; the tool, in its final bytes, printed that its stage 1 equals it. And two things about the tool's
     own text: the docstring of its function `deal` still says that a deal is drawn again while it is a
     renaming, but the code draws once and then ends the run with exit 4, as point (4) above says; and the line
     on finite margins is printed after the loop over the steering models, while the check itself runs before
     the noise replaces each margin.
    FACT-FILE decoy_run.py 32154 86c105f1aaec3bdc9f9524edc7ab8d5a1b0dd12c6078298211dffb58aa147ff3
    FACT-FILE test_scramble.py 14973 fc18908301dfc18f34fc8b6eaf43a42142b7ba9e5508fd5b81b0c0e84fdc702a
    FACT-FILE test_scramble.log 5437 c3b3450f64e1e7f2e4306e7032d7adb1ccfaf34440c6647b3b3c39310ae5b349
   - The reference of point (6): the earlier run's stage 1 file as the earlier scorer wrote it (item f).
    FACT-FILE stage1_g0t.json 22178 d8aa958c2e1f11959dca7c8e8ccac4b4b9cccf706c1d40a92f421be0790b5d1b
   - The last rehearsal: run by the lead alone, once, under the same guard with the same three limits, from
     2026-12-25T01:20:27Z to 2026-12-25T02:34:57Z (the guard's start and end lines), exit 0, with the tool's
     options `--which both --procs 8 --n-boot 2000 --k-ctrl 1000`, the seed text "decoy rehearsal of the
     second plan", the earlier plan as the run's plan file, the reference above and the inputs manifest of
     section 2. The guard did not act. Its end line reports one short peak of the machine's memory commit at
     91.4 percent of the limit, between its minute lines of 01:52:32Z and 01:53:32Z and shorter than the 2
     seconds it waits before it ends a run; every minute line reads 63.5 percent or less; the cause of the
     peak is not known. The six files frozen for the rehearsal (this plan's two new code files, the manifest,
     the tool, the proof script and the proof's log) were hashed right before it and right after it: the same
     bytes. What the lead read of it: its console output, which holds the tool's lines and the guard's lines.
     The tool's lines said: per stage "done" and seconds (stage 1 0.0, stage 2 25.9, stage 3 1146.6, stage 4
     72.1, stage 5 2985.5, stage 6 66.4, stage 7 1.2, stage 8 7.2, a receipt with a computed verdict);
     "steering margins finite: yes"; "extras done"; the verdict, the gate bits and the derived bits, of which
     G0T 1 and G0H 1 are real apparatus bits and every other bit and the verdict are noise (not repeated
     here); "output folder listing before and after: the same"; "stage 1 equals the reference: yes". The lead
     did not list or open the files under its score folder; their number and total size are in the line
     below. Programs that read files under it: the hashing tool that made the lines of this list; and the
     RESULT writer in its test mode (three times) with the lead's self-check tool (five times) and a short
     script of the lead around that tool's number check (once), on its receipt and its extras file with a
     trial fill of this plan, to try the writer on a receipt of this run's shape (2026-12-25: 02:39Z to
     02:44Z, and once more at 04:01Z on the two tools in their final form). The earliest try found a fault of
     those two tools, not of the scorer: the writer printed memory figures converted to MiB and sums of step
     seconds, numbers that stand in no source, and the self-check tool was not given the run's own records as
     sources. The writer now prints the byte counts as the run recorded them and no sums, the self-check tool
     is given the run's stage metas and summary log, and in the two later tries no check failed. Of what
     those programs printed the lead read: the status lines (with the size of the writer's output in bytes
     and lines); the opening line of the writer's output ("REHEARSAL OUTPUT, NOT A RESULT"); the count line
     of the number check (how many printed numbers matched a source); the line numbers of the output's lines
     that held unmatched numbers, and how many there were; and, to find that fault, up to about 125 lines
     with every digit masked: the lines of the writer's output that the check named, with the count and the
     lengths in characters of their unmatched numbers, and lines around them (the tables on the models, the
     run events and the run times, and the end of the control section, with their headings). Nothing else of
     it was read, as far as the search of section 1 shows. In that output every statistic of the text records
     against the hidden states and of the steering effect is noise; its other numbers are hidden-side,
     apparatus and design facts and the run's own records, which the lead saw only with every digit masked.
     The output stays out of the repository.
     Besides the lead, only review agents checking this list read the two logs bound below. By the search of
     section 1, with the limits said there, no agent opened a file of the score folder, other than through
     the hashing tool, or listed it; four file searches by name of agents over the folders above it walked
     its entries, two while the rehearsal ran and two after it ended, and printed none of them.
    FACT-FILE reh1.console.log 13458 918a34519ad57854ea37b123fbe5d7cedd6c35df8e552b08032baadca1ca4cd5
    FACT-FILE reh1.guard.log 12200 15186212a8a7a352dca613f6f5a057b61d95ad1c66b8bfa0a111c85988f95e1f
    FACT-TREE reh1_score 16 3100399 43c4f5a82cf49d4fb0482c24de330ef2ae008221e4d92ac1b7f26f64ec119bd8
   - The writer's check of the run folder (section 1) was run by the lead four times before this seal, on
     the writer as it stood each time: on 2026-12-24 (20:25Z) and on 2026-12-25 (02:36Z, 02:46Z and, on the
     writer in its final form, 04:01Z): 215 pass, 0 fail each time. The real output folder was hashed against
     its manifest (made on 2026-12-24, before rehearsal 0) before and after the last rehearsal, again when the
     tools had reached their final form, and again before this text was filled: 322 manifest files, none
     differing, and no file under it newer than the earlier run.
   - The scorer's own start-up checks were run as one call on sealed copies of six earlier candidates of
     this text in throwaway clones of the repository (2026-12-25, 03:57Z, 04:11Z, 05:02Z, 06:04Z, 06:38Z and
     07:19Z): they hash the run's inputs against the manifest and write nothing; they passed. Of the 03:57Z
     run only the lead's note of its output is kept; the other five are in the logs of the clones'
     rehearsals. On the five later clones the runner's dry run was run too (04:12Z, 05:02Z, 06:04Z, 06:38Z
     and 07:19Z): it hashes the same inputs, lists the output folder and writes nothing. Both are repeated
     on this text, sealed in a throwaway clone, before the real seal, and the seal is not made unless both
     pass.
   - The tools outside the lock, as they stood when this text was filled (sha256):
     the runner `run_score_kinds.sh`: 15795a407966890a65b6681feee8c0db8a543ee4b307bfd797de40cb9553456a;
     the RESULT writer `make_result_kinds.py`: bda8c3bd70f1a2bc28ea08a607c84803e34ebba8f6c133efaef09413bc68dd66;
     the lead's self-check tool `dogfood_k.py`: 28d3d642301144b3c7e450b02aa2b302d0c0cf518a3fb5e9533e818561af97ca;
     the inputs check `check_inputs_k.py`: ade3c11414311452a8a9ca4b2a2562d10e9381b019eea332856b920f26b06191;
     the folder listing `list_out_k.py`: 8e2ccd8603a50520e72feb5883882d61bc8d3e0fd02d23fb4fa32034946415d8;
     the check of this list `check_facts_k.py`: 10eb5909af727e8870e15a00fed816179ff27215b3f7b72048853265ee4a97db;
     the README rows tool `apply_rows_k1.py`: 40ff14ea7a0696d46e56e787c5039084d79f26eeccb7d9b8b49aefbd22188d35;
     the commit message tool `make_msgk4.py`: dd13b1b1721cf2d26f6ad404573031ece95c60c0f0640f38f46ee0a7468aa9a1.
     They are not sealed and are not in the repository. The RESULT names the sha256 of the writer that
     wrote it. A tool of this list that differs when it is used after the seal is named in the RESULT with
     both sha256.

l. Not seen by the lead or by any agent of the lead at the time of this seal (for the lead as for the agents:
   as far as the search of section 1 shows):
   - any cell value of a text record or of a hidden matrix;
   - any join result of the real text records (part A), rehearsal 0's stage 3 file and search cache included
     (its stage 3 file and its two record cache files hold the word-level join within kinds, item g); any part
     B, C or E statistic of them (P, E, the R3 fit, sign flips, B, twin crossovers, l*, depth gains, profiles),
     rehearsal 0's files of stages 4 to 6 included; any steering result (GC0 to GC3, Gamma, g coefficients);
   - any statistic of the real text records against the hidden states.
   What was computed but not read: rehearsal 0 computed, from the real records, the matchings of its stage 3
   and wrote them to disk with their kind-level numbers; with the renaming its script and seed give, they
   yield the word-level join within kinds of the real records; its files of stages 4 to 6 may hold further
   such numbers (item g). Of all this only what items g, h and k list was read. The earlier scorer computed
   the G0H controls and the template-half reliabilities in memory before it raised, but wrote and printed none
   of them.

## 9. limits

- What this plan can show at most. The own axis cannot be read: on N the entering records come from 6 text
  families, under the 8 that G2 needs, and at most 4 twin pairs can be testable, under the 5 that G3b needs.
  Both were known before the seal. G2, G3 and G3b are computed on N and printed as numbers; none of them moves
  the verdict. The question in the title of both plans (does a model's text line up with its own hidden
  states more than with other models') is not answered by this plan.
- A second reading of a run that the earlier plan calls INVALID. Under the earlier plan this run fails G0T (no
  record entered on R, where 9 were needed on each list), and the earlier verdict table reads that as INVALID
  on every axis; the earlier scorer refused before it could say so. This plan took R out after that was known.
  Its verdict is a second reading of the same run under changed rules, not a confirmation of the earlier
  plan; a hostile reader may call it a rescue of a failed run, and this plan does not dispute the description.
- The design fault. The earlier design asked for 8 of its 9 text families on each gated set and left no
  slack for records failing the reliability bar. Five of 18 records failed it on J and on N, three families
  left with them, and the own axis became untestable. That would have held with a reliable list R too.
- One list with kinds. Every gated statistic is on N, a list of 8 hand-written kinds of 12 anchors; J chose
  the layers and enters G1. Within-kind cells only (528 per set). No list of drawn words without kinds is
  scored. Nothing here shows how text and hidden geometry relate across kinds or on words not grouped by hand.
- One gated set makes some rules easier. With one gated set (N), G2, G3 and G3b within a look, twin
  testability and the depth gate G_L1 each have one term where the earlier plan had two, so each is easier
  to pass; the readings X2 and X3 rest on G3 and on twin testability and are easier in the same way. No rate
  of this loss was measured. This plan was written after the gate result on R was known.
- Written after the outcome. This plan was written after the earlier run's text gate was known on all three
  lists, and taking R out was decided because of it. Its rules are the earlier plan's; the rules it adds are
  the receipt on every path, the exploratory readings and the negative control, none of which changes a
  verdict.
- Rehearsal 0 computed the join. Its stage 3 file and search cache hold the matchings of the real text tables against
  the real hidden tables; with its renaming, which its script and seed give, they yield the word-level join within
  kinds of the real records, and its kind-level numbers equal their true values; its files of stages 4 to 6 may hold
  more (section 8, item g). The lead did not look into them, while rehearsal 0 ran or after, and the lead's search of
  the tool calls of the lead and of the lead's agents finds no call that opened them apart from hashing tools that
  print names, sizes and sha256 only and one text search of a review agent, which read its stage files and printed no
  line of them (section 8, item g); of its other files, the lead opened its stage 2 file (section 8, item h) and one
  byte comparison by the lead read its stage 1 file and printed only that two files differ. The files are bound by
  sha256. That search reads one session's record of commands; it cannot see what a program opened by a path that its
  command does not show, what a command printed, the operator, other sessions or the machine's own services (section
  1). A reader has only the lead's word and that search that, until the seal, the lead did not look into these files
  and no program other than those named here read them. The plan cannot prove a negative.
- The join (G1). A pass says the told-nothing search finds the right words within kinds, between text records
  and hidden matrices of other families, above the best impostor (kind blocks, trigram distance, word length)
  by 0.08 and above a permutation null, on J and on N. It says nothing on own or family cells. A fail does not
  show that no join exists. The block-only false pass of G1 was 0 of 40 on J (95% CP [0, 0.0881]). Without R
  no reading tests the join on words without kinds, and JOINS_WORD_LEVEL cannot occur.
- Depth (G_L1). The layer is chosen on J and tested on N alone. The earlier plan asked this on N and on R; one
  set is easier to pass. No false-pass rate was measured in either plan. A fail does not show that depth does
  not matter.
- The own gates as numbers. Measured one-look sizes apply per set. Pooled CLASS, on the earlier sealed layout:
  G2 0.0040, G3 0.0165, G3b 0.0102; on the V1 layout: G2 0.0055 (above its level 0.005), G3 0.0169, G3b
  0.0113; worst CLASS rows up to 0.0100 (G2) and 0.0330 (G3). Two looks on one set, by the union bound: up to
  0.020 (G2) and 0.066 (G3) for the worst rows. V1 and G-PRE used 18 or 19 text rows and 9 or 10 families;
  this run's N has 13 rows and 6 families, a layout on which only the exploratory sizes of section 5 were
  measured.
- The exploratory readings and the control are reported, not tested against a sealed bar of a verdict. A
  reading that holds is a pointer for a later test. Three readings at two looks are six chances; the union
  bound over all of them is not small (up to 0.0156 + 0.025 + 0.0625, twice over, at the nominal levels).
  X1 answers to a family share as well as to an own part. A reading that does not hold is weak evidence
  against a small own part (power of X3 at own 0.02: 0.20 to 0.51 on made-up worlds). The test parts fire far
  above their nominal levels on made-up worlds with nothing in them, and the control may declare X2 void.
- The steering part (part D) is unchanged: four models, the 0.66 layer, a = 0.25, items on J and N. A pass of
  GC1 and GC2 shows that in at least 3 of 4 models a push toward w_pos moves the answer more than a push toward
  w_neg and follows g beyond the trigram and length gaps. It does not show that the model uses this geometry
  everywhere; a fail does not show that it does not.
- Stops that end the run without a verdict, shown on made-up data: if no record enters on N, or a hidden
  column has a pool under 10 models, the run ends NO_VERDICT__STAGE_2_NOT_COMPUTED (not INVALID, though G0T
  would fail in the case of no record on N); if every steering margin of one model is constant, the locked
  stage 7 raises and the run ends NO_VERDICT__STAGE_7_NOT_COMPUTED on every axis. A stop receipt is final.
- A failure on J can stop the run although J is never gated in part B: the pool rule and the other refusals
  of the locked code apply to J in stages 4 and 5. Such a stop is recorded in a stop receipt.
- The pool rule may stop the run on N: each hidden column needs at least 10 hidden models outside its family
  that pass the template-half bar on N. In rehearsal 0 all 20 hidden models passed that bar on J and on N, and
  stages 4 and 5 completed without a refusal (section 8, items g and h).
- A hang. A worker of stage 3 that dies makes the locked pool wait for ever; only the lead's end of the scorer's
  process tree ends it, on the hang sign of section 7, and the run is then resumed (section 7). One reading of
  the process tree, or two readings whose process ids differ, is no sign. A lead who misreads the sign and ends a
  healthy scoring loses the time of the stage and spends one attempt of the row of three (section 7). A
  deterministic abort can repeat on every resume; after three in a row at one stage, counted as section 7 says,
  the runner refuses every further start and the scoring ends with no receipt.
- G-EQ stays dropped; part E is computed on N and gates nothing.
- Hidden-only models (Phi-3.5-mini, mamba-790m) are columns, never rows. Five text models (Llama-3.2-1B-base,
  gpt2, gpt2-large, pythia-410m, TinyLlama-1.1B) have no entering record on J or N; they are columns only in
  this scoring, and three text families (gpt2, pythia, tinyllama) have no row.
- The other limits of the earlier plan stand: few-shot forms with fixed exemplars and labels; one read layer per model
  at look 1; float16 for most weights; one laptop GPU, one machine, one run; models of at most 3.82 billion
  parameters; the validation tables and the runner files are outside the sealed commit; the seal, the scoring and the
  result are made as local commits with no outside time stamp, and a push made after them attests nothing about their
  order; nothing here is a claim about people or about models outside the table.
- What a later test of the own axis needs. At least 8 text families with an own hidden column entering on
  each gated set, with slack: about 12 families or more in the table, so that losing a third of the records
  to the reliability bar still leaves 8; at least 5 testable twin pairs, so 7 or more twin pairs in the table,
  each with both records likely to pass; the reliability of the forced-choice records measured in a pilot on
  words of the same kind as the test lists (not the test words) before the seal, since on drawn words without
  kinds no record of this run reached 0.5; and a made-up-data check (V1 and G-PRE) run on the layout that is
  expected to enter, not on the full table. The exploratory readings of this plan may say where to look; they
  cannot stand in for that test.

## 10. fixed wording for the RESULT

Every RESULT opens, after its heading, with SECOND_READING_NOTE. Then the verdict string the receipt records
and these sentences, one per axis, copied by their name. Every gate's bar, observed value, pass and
computability is printed beside the verdict; G3b with fewer testable pairs than it needs is printed as not
testable with the count (n of 5 pairs), never as a fail. ONE_GATED_SET_NOTE names the gates it applies to (G2,
G3, G3b and G_L1, and twin testability, the rule behind G3b_untestable: each a condition on every gated set in
the locked code, `tvi_score.py` lines 452-456 for G2, G3 and G3b, 1442-1443 for G_L1, 265-321 for twin
testability); it is printed beside DEPTH_MATTERS, beside the gate rows of those gates and no other (G2, G3,
G3b, G3b_untestable and G_L1), and beside the readings X2 and X3. A reading that the negative control declares
void is printed as void, with READING_VOID_BY_CONTROL in place of its HOLDS sentence. A null is reported as a
null, next to the power rows of section 4, which were measured on a layout of 9 or 10 text families and do not
describe the layout of this run.

- second reading:
  - SECOND_READING_NOTE: "Under the earlier plan this run fails its apparatus gate G0T (no text record entered
    on list R, where at least 9 were needed on each list), and the earlier verdict table reads a failed G0T as
    INVALID on every axis; the earlier scorer refused in stage 2 before it could say so. This RESULT is a
    second reading of the same run under a second plan that took R out after that was known, not an
    independent test."
- INVALID: "The apparatus failed its own checks (G0T on J and N, or G0H); no axis is read. The numbers below
  are printed for the record and support no statement."
- join:
  - JOINS_WITHIN_KINDS: "Text records and hidden geometry join at the word level within kinds across model
    families, on J and on N. No list of words without kinds was scored."
  - NO_JOIN_WITHIN_KINDS: "A word-level join within kinds between text records and hidden geometry was not
    shown on J and N (G1 did not pass); this run does not show that no such join exists."
- own:
  - OWN_AXIS_UNTESTABLE: "Fewer than 8 text families with an own hidden column entered on N (at look 1, and at
    look 2 or look 2 not computed); the own axis could not be tested. That it could not was known from the
    record counts before this plan was sealed: at most 6 text families enter on N."
  - OWN_SEEN: "On average over text families, over models with siblings and over the testable twin pairs,
    text records line up with their own model's hidden states more than with other families', more than with
    siblings', and more than with the twin's, on N, under the residual model R3."
  - OWN_SEEN_BEYOND_SIZE_SIBLINGS: "On average, own cells on N lie above other families' and above siblings';
    the twin test was untestable."
  - OWN_OR_FAMILY_ONLY: "On average, own cells on N lie above other families'. Above siblings was not shown:
    own and family are not told apart."
  - INCONSISTENT: "A sibling or twin gate (G3 or G3b) passed on N without G2; the own axis is not read."
  - INCONCLUSIVE: "The own axis was not shown. Either G2 failed on N (a null; G-EQ was dropped before the
    earlier seal and cannot pass), or G2 and G3 passed and the twin test G3b failed with at least 5 testable
    twin pairs; the gate table says which."
  - OWN_SEEN, OWN_SEEN_BEYOND_SIZE_SIBLINGS, OWN_OR_FAMILY_ONLY, INCONSISTENT and INCONCLUSIVE need G2 to be
    testable on N, which the counts of section 1 rule out. Their wordings are kept because the fence lists
    them.
- causal:
  - READ_GEOMETRY_USED_AND_TRANSPORTS: "In at least 3 of the 4 steering models, moving the hidden state along
    the model's own direction moves its answer, and in every such model the change follows the model's own
    geometry g beyond the trigram and length gaps; in at least 3 of 4 pairs, directions carried from another
    family do so more than mispaired ones."
  - READ_GEOMETRY_USED: "In at least 3 of the 4 steering models, moving the hidden state along the model's own
    direction moves its answer, and in every such model the change follows the model's own geometry g beyond
    the trigram and length gaps; that carried directions beat mispaired ones in 3 of 4 pairs was not shown."
  - CORRELATIONAL_ONLY: "Steering did not show that the model uses this geometry (GC1 or GC2 failed); any match
    found by the other parts stays correlational in this run."
  - VOID: "The steering apparatus failed its controls; the causal axis is not read."
- depth (the verdict string holds DEPTH_MATTERS when G_L1 passes and no depth token when it does not; the
  RESULT of a run that is not INVALID then prints the second sentence, which is a wording only):
  - DEPTH_MATTERS: "In at least ceil(2n/3) of n models, own-minus-other at the layers chosen on J is larger
    than at the 0.66 layer, on N."
  - DEPTH_NOT_SHOWN: "That own-minus-other is larger at the layers chosen on J than at the 0.66 layer in at
    least ceil(2n/3) of n models, on N, was not shown (G_L1 did not pass); this run does not show that depth
    makes no difference."
- one gated set:
  - ONE_GATED_SET_NOTE: "With one gated set (N) this rule is easier to pass than under the earlier plan,
    which asked it to hold on N and on R (this holds for the gates G2, G3, G3b and G_L1 and for twin
    testability, the rule behind G3b_untestable, and through them for the readings X2 and X3); this plan took
    R out after the gate result on R was known."
- stop receipts:
  - NO_VERDICT__STAGE_1_NOT_COMPUTED: "The scorer stopped at stage 1 (the text gate G0T from the records); the
    receipt records why, and no verdict was computed."
  - NO_VERDICT__STAGE_2_NOT_COMPUTED: "The scorer stopped at stage 2 (hidden controls G0H, template-half
    reliabilities, twin testability); the receipt records why, and no verdict was computed."
  - NO_VERDICT__STAGE_3_NOT_COMPUTED: "The scorer stopped at stage 3 (part A, the join G1); the receipt records
    why, and no verdict was computed."
  - NO_VERDICT__STAGE_4_NOT_COMPUTED: "The scorer stopped at stage 4 (part B at look 1); the receipt records
    why, and no verdict was computed."
  - NO_VERDICT__STAGE_5_NOT_COMPUTED: "The scorer stopped at stage 5 (part B at look 2 and the depth gate
    G_L1); the receipt records why, and no verdict was computed."
  - NO_VERDICT__STAGE_6_NOT_COMPUTED: "The scorer stopped at stage 6 (part E, which gates nothing); the receipt
    records why, and no verdict was computed."
  - NO_VERDICT__STAGE_7_NOT_COMPUTED: "The scorer stopped at stage 7 (part D, the steering gates GC0 to GC3);
    the receipt records why, and no verdict was computed."
  - NO_VERDICT__STAGE_8_NOT_COMPUTED: "The scorer stopped at stage 8 (the extras step, the receipt checks:
    input digest, stage chain, the lab's rescore, or the receipt build); the receipt records why, and no
    verdict was computed."
  - STOP_RECEIPT: "By this plan's rule a stop receipt is final: the run is not scored again, and no gate after
    the stage that stopped is read. Numbers of the stages before it are printed as records, not as a verdict."
  - NO_RECEIPT: "The scorer wrote no receipt, and the run has no verdict. Either every start was refused before
    stage 1, so nothing was scored, or a scoring did not complete: this plan asks for a receipt on every path
    once stage 1 has started, so a scoring without one is a failure of the scorer or of the machine (or the
    runner refused every further start after three in a row at one stage), not a result."
  - RESUMED: "The scorer was stopped by a memory error, a disk error, an interrupt, a changed stage file, a
    receipt that could not be built or written, its runner's guard or a kill from outside (the lead's kill of
    a hang included), and was resumed from the stage
    files it had written; this is a deviation from an uninterrupted run and is listed with its times."
- exploratory readings (none of them enters a verdict):
  - EXPLORATORY_NOTE: "The exploratory readings and the negative control enter no verdict, no gate and no
    derived gate; they are reported because the own axis could not be tested in this run, and a reading that
    holds is a pointer for a later test, not a finding."
  - EXPLORATORY_NOT_COMPUTED: "The exploratory readings were not computed: the step that computes them raised
    an error, or the scoring stopped before it (the recorded reason is printed beside this line). No reading
    is reported, and no verdict depends on them."
  - X1_HOLDS: "Exploratory reading X1 (family signs) holds: at look 1 or look 2, every text family's mean own
    deviation on N is above zero and the bootstrap lower bound of own-minus-other is above zero. X1 cannot
    tell an own part from a family part."
  - X1_NOT_HOLDS: "Exploratory reading X1 (family signs) was read and does not hold at any look that was read
    (the looks read are printed beside this line)."
  - X1_NOT_READ: "Exploratory reading X1 (family signs) was not read: fewer than 6 text families had an own
    cell on N at every look that was computed, or no look was computed (the reason is printed beside this
    line)."
  - X2_HOLDS: "Exploratory reading X2 (siblings) holds: at look 1 or look 2, the sibling gate G3 passes on N,
    with p_B at or under 0.025 and the lower bound of B above zero."
  - X2_NOT_HOLDS: "Exploratory reading X2 (siblings) was read and does not hold at any look that was read
    (the looks read are printed beside this line)."
  - X2_NOT_READ: "Exploratory reading X2 (siblings) was not read: no enumeration p of B was recorded at any
    look, because no text row had a sibling column or no look was computed (the reason is printed beside this
    line)."
  - X3_HOLDS: "Exploratory reading X3 (twins) holds: at look 1 or look 2, every testable twin crossover on N is
    above zero and the pooled lower bound is above zero; the number of testable pairs is printed beside this
    line, and the gate G3b needs 5."
  - X3_NOT_HOLDS: "Exploratory reading X3 (twins) was read and does not hold at any look that was read (the
    looks read and the number of testable pairs are printed beside this line)."
  - X3_NOT_READ: "Exploratory reading X3 (twins) was not read: fewer than 4 twin pairs were testable on N, or
    no look was computed (the reason and the number of testable pairs are printed beside this line)."
- negative control:
  - CONTROL_NOTE: "The negative control relabels the anchors of N within their kinds on the text side only, in
    each of its decoys, and counts how often each exploratory test part holds at look 1 when every link
    between text and hidden states is broken; it enters no verdict, no gate and no derived gate."
  - CONTROL_IN_RANGE: "On the decoys of the negative control, the lower end of the 95% interval of this
    reading's test part lies at or under twice its nominal rate; the reading is not void."
  - CONTROL_VOID: "On the decoys of the negative control, the test part of this reading held too often: the
    lower end of its 95% interval lies above twice its nominal rate, so the reading is void in this run."
  - READING_VOID_BY_CONTROL: "The negative control declares this reading void in this run: its test part held
    too often on the decoys. Whatever its own numbers show, the reading is not reported as holding."
  - CONTROL_NOT_COMPUTED: "The negative control was not computed (the reason is printed beside this line);
    readings that were computed are reported without it, and no verdict depends on it."
  - CONTROL_RANKS: "The ranks of the real values among the decoys (p_word) are descriptions, not gates of this
    plan; a low rank says only that some link between text and hidden states exists on N within kinds, never
    that the own axis is seen."
- null:
  - NULL_NOTE: "A null is reported as a null, next to the power rows of section 4, which were measured on a
    layout of 9 or 10 text families and do not describe the layout of this run."
