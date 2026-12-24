# RESULT: text against insides. No verdict was computed

Plan `PREREG_text_vs_insides_2026_12_23.md` (sha256 `efec3213d1ad90c1a2abada4a4a3d2742723203a059155fa385c5af635fee8f9`). The scorer's output folder holds no receipt.
Seal, read from prereg-ci.seals.jsonl above the plan (its line(s) of kind prereg for the plan's sha256): commit `7b5be6457b3f9a1efa246f357dd03286fa329e1a`, blob sha256 `efec3213d1ad90c1a2abada4a4a3d2742723203a059155fa385c5af635fee8f9`.
The run's output folder stays outside the repository.
Written by make_result.py from the plan, the seals manifest, the stage metas and the runner's logs. Outside the section "Deviations from the plan" no number in this file was typed by hand; where that section holds the lead's notes, they are copied without change. One lab; written by an AI agent working for the lab.

## verdict: none

No verdict was computed, and outside the lead's notes under "Deviations from the plan" no gate of this run is read. The plan's rule (section 7):

> A refusal of the scorer ends the run without a verdict and is reported as that (D11). Refusals include a pool under 10 models for any column (`pool_keys`), and a sealed table or locked file that differs from the plan. They also include a G-PRE summary that fails `check_gpre_bound`, and inputs on disk that are not the inputs the stages read. A plan fence that disagrees with `verdict()` or does not cover every assignment is refused, and so is an existing output (no overwrite).

Why, as the logs record it:

- score.log: FAIL: q2_transform: fewer than 3 kept cells
- summary.log: tag=FAILED exit=1 utc=2026-12-24T06:00:53Z

Stage files on disk: stage1_g0t.json. No gate table: the scorer wrote no receipt.

Without a receipt the model tables below come from the stage folders alone (no stage summary of the scorer is read).

## models

From the receipt's stage summaries (when a receipt exists) and the stage metas under the run's output root. Columns that a meta does not record read '-'.

### hidden side (layers stage, part B columns)

| model | layers step | dtype | seconds | GPU cap MiB | free before load MiB | stage 2 | columns entered (sets) |
|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | done | float16 | 166 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Llama-3.2-1B-base | done | float16 | 175 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Llama-3.2-3B | done | float16 | 284 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Llama-3.2-3B-base | done | float16 | 288 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| OLMo-2-1B | done | float16 | 155 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Phi-3.5-mini | done | float16 | 279 | 7802 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Qwen2.5-0.5B | done | float16 | 207 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Qwen2.5-0.5B-base | done | float16 | 197 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Qwen2.5-1.5B | done | float16 | 249 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Qwen2.5-1.5B-base | done | float16 | 252 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Qwen2.5-3B | done | float16 | 343 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| Qwen2.5-3B-base | done | float16 | 341 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| SmolLM2-1.7B | done | float16 | 169 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| TinyLlama-1.1B | done | float16 | 210 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| gemma-2-2b | done | float16 | 326 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| gpt2 | done | float16 | 76 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| gpt2-large | done | float16 | 167 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| granite-3.1-2b | done | float16 | 381 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| mamba-790m | done | float16 | 392 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |
| pythia-410m | done | float16 | 121 | 6812 | 7068 | layers DONE (no receipt: no stage 2 summary is read) | - |

### text side (text arm and records)

| model | text step | dtype | batch at start -> at end of last table | halvings | uncached | seconds | GPU cap MiB | record enters (G0T per set) |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | done | float16 | 64 -> 64 | 0 | no | 105 | 6812 | - |
| Llama-3.2-1B-base | done | float16 | 64 -> 64 | 0 | no | 106 | 6812 | - |
| Llama-3.2-3B | done | float16 | 16 -> 16 | 0 | no | 318 | 6812 | - |
| Llama-3.2-3B-base | done | float16 | 16 -> 16 | 0 | no | 318 | 6812 | - |
| OLMo-2-1B | done | float16 | 64 -> 64 | 0 | no | 124 | 6812 | - |
| Qwen2.5-0.5B | done | float16 | 64 -> 64 | 0 | no | 67 | 6812 | - |
| Qwen2.5-0.5B-base | done | float16 | 64 -> 64 | 0 | no | 70 | 6812 | - |
| Qwen2.5-1.5B | done | float16 | 64 -> 64 | 0 | no | 138 | 6812 | - |
| Qwen2.5-1.5B-base | done | float16 | 64 -> 64 | 0 | no | 135 | 6812 | - |
| Qwen2.5-3B | done | float16 | 32 -> 32 | 0 | sealed table: uncached | 1496 | 6812 | - |
| Qwen2.5-3B-base | done | float16 | 32 -> 32 | 0 | no | 266 | 6812 | - |
| SmolLM2-1.7B | done | float16 | 64 -> 64 | 0 | no | 169 | 6812 | - |
| TinyLlama-1.1B | done | float16 | 64 -> 64 | 0 | no | 119 | 6812 | - |
| gemma-2-2b | done | float16 | 64 -> 64 | 0 | sealed table: uncached | 1262 | 6812 | - |
| gpt2 | done | float32 | 64 -> 64 | 0 | no | 55 | 6812 | - |
| gpt2-large | done | float32 | 32 -> 32 | 0 | no | 251 | 6812 | - |
| granite-3.1-2b | done | float16 | 64 -> 64 | 1 | sealed table: uncached | 1754 | 6812 | - |
| pythia-410m | done | float32 | 64 -> 64 | 0 | no | 122 | 6812 | - |

Batch halvings on out of memory over all text arms (sum of the metas' oom_halvings): 1.
Hidden-only models (no text arm in the sealed table): Phi-3.5-mini, mamba-790m.

### steering (part D)

| model | steering step | dtype | batch | seconds | GPU cap MiB | per-model gates | split-half |
|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | done | float16 | 32 | 728 | 6812 | - | - |
| Qwen2.5-1.5B | done | float16 | 32 | 898 | 6812 | - | - |
| SmolLM2-1.7B | done | float16 | 32 | 1016 | 6812 | - | - |
| granite-3.1-2b | done | float16 | 32 | 2182 | 6812 | - | - |

## run events

SEALED_DONE: ok=35 failed=0 waited=0 partial=0 blocked=0 dropped=0 skipped=9 utc=2026-12-24T05:59:20Z. SEALED_INCOMPLETE: absent.
Runner passes (START lines): 2; END lines: 1.
- END line: mark=SEALED_DONE ok=35 failed=0 waited=0 partial=0 blocked=0 dropped=0 skipped=9 utc=2026-12-24T05:59:20Z

Lines of the summary log other than OK, START, END and SKIP done-marker:

| tag | step | key | exit | seconds | utc | recorded reason |
|---|---|---|---|---|---|---|
| STOPPED | layers | mamba-790m | 3 | - | 2026-12-24T01:31:39Z | last log line: guard end 2026-12-24T01:31:39Z: exit 3 after 309 s; commit peak up 5403 MB on the start (peak 68.6% of the limit); limit now 50532 MB (+0 MB); C: 6.76 GiB free now, lowest seen 6.52; stopped: C: has 6.52 GiB free, under 7.0 |
| FAILED | score | - | 1 | 9 | 2026-12-24T06:00:53Z | last log line: guard end 2026-12-24T06:00:53Z: exit 1 after 6 s; commit peak up 444 MB on the start (peak 51.9% of the limit); limit now 50532 MB (+0 MB); C: 10.71 GiB free now, lowest seen 10.71 |

Steps run again after a FAILED, STOPPED, PARTIAL or STALE line (the plan counts a step run again after a failure as a deviation):

- layers mamba-790m: STOPPED at 2026-12-24T01:31:39Z; OK at 2026-12-24T01:43:16Z

Events recorded in the stage metas and the records stage:

| stage | model | event |
|---|---|---|
| text | gemma-2-2b | event forced_uncached; rule table: uncached text arm; reason_used sealed table: uncached |
| text | granite-3.1-2b | event oom_halving; tag text J; from_batch 64; to_batch 32 |

## run times

Runner: earliest START 2026-12-24T01:10:26Z, last END 2026-12-24T05:59:20Z.
Seconds of the OK steps by stage: prompts 1, layers 4881, text 6963, steer 4846, records 13.
- scorer line: tag=START utc=2026-12-24T06:00:44Z procs=8
- scorer line: tag=FAILED exit=1 seconds=9 utc=2026-12-24T06:00:53Z

Every OK step of the summary log (gpu used at the gate, from the gate line):

| step | key | seconds | utc | gpu used MiB | gpu total MiB |
|---|---|---|---|---|---|
| prompts | - | 1 | 2026-12-24T01:10:27Z | - | - |
| layers | gpt2 | 80 | 2026-12-24T01:11:49Z | 535 | 8188 |
| text | gpt2 | 60 | 2026-12-24T01:12:49Z | 535 | 8188 |
| layers | pythia-410m | 127 | 2026-12-24T01:14:56Z | 535 | 8188 |
| text | pythia-410m | 127 | 2026-12-24T01:17:03Z | 535 | 8188 |
| layers | Qwen2.5-0.5B | 212 | 2026-12-24T01:20:36Z | 535 | 8188 |
| text | Qwen2.5-0.5B | 72 | 2026-12-24T01:21:48Z | 535 | 8188 |
| layers | Qwen2.5-0.5B-base | 203 | 2026-12-24T01:25:11Z | 535 | 8188 |
| text | Qwen2.5-0.5B-base | 75 | 2026-12-24T01:26:26Z | 535 | 8188 |
| layers | mamba-790m | 398 | 2026-12-24T01:43:16Z | 535 | 8188 |
| layers | gpt2-large | 172 | 2026-12-24T01:46:09Z | 535 | 8188 |
| text | gpt2-large | 256 | 2026-12-24T01:50:25Z | 534 | 8188 |
| layers | TinyLlama-1.1B | 215 | 2026-12-24T01:54:00Z | 534 | 8188 |
| text | TinyLlama-1.1B | 123 | 2026-12-24T01:56:04Z | 534 | 8188 |
| layers | Llama-3.2-1B | 171 | 2026-12-24T01:58:56Z | 534 | 8188 |
| text | Llama-3.2-1B | 110 | 2026-12-24T02:00:46Z | 534 | 8188 |
| layers | Llama-3.2-1B-base | 180 | 2026-12-24T02:03:47Z | 534 | 8188 |
| text | Llama-3.2-1B-base | 111 | 2026-12-24T02:05:38Z | 534 | 8188 |
| layers | OLMo-2-1B | 159 | 2026-12-24T02:08:18Z | 534 | 8188 |
| text | OLMo-2-1B | 129 | 2026-12-24T02:10:27Z | 534 | 8188 |
| layers | Qwen2.5-1.5B | 254 | 2026-12-24T02:14:42Z | 534 | 8188 |
| text | Qwen2.5-1.5B | 142 | 2026-12-24T02:17:05Z | 534 | 8188 |
| layers | Qwen2.5-1.5B-base | 256 | 2026-12-24T02:21:22Z | 534 | 8188 |
| text | Qwen2.5-1.5B-base | 140 | 2026-12-24T02:23:43Z | 534 | 8188 |
| layers | SmolLM2-1.7B | 174 | 2026-12-24T02:26:37Z | 534 | 8188 |
| text | SmolLM2-1.7B | 174 | 2026-12-24T02:29:31Z | 534 | 8188 |
| layers | granite-3.1-2b | 387 | 2026-12-24T02:35:58Z | 534 | 8188 |
| text | granite-3.1-2b | 1759 | 2026-12-24T03:05:17Z | 534 | 8188 |
| layers | gemma-2-2b | 331 | 2026-12-24T03:10:49Z | 534 | 8188 |
| text | gemma-2-2b | 1268 | 2026-12-24T03:31:57Z | 534 | 8188 |
| layers | Qwen2.5-3B | 349 | 2026-12-24T03:37:46Z | 534 | 8188 |
| text | Qwen2.5-3B | 1501 | 2026-12-24T04:02:47Z | 534 | 8188 |
| layers | Qwen2.5-3B-base | 346 | 2026-12-24T04:08:34Z | 534 | 8188 |
| text | Qwen2.5-3B-base | 270 | 2026-12-24T04:13:05Z | 534 | 8188 |
| layers | Llama-3.2-3B | 289 | 2026-12-24T04:17:55Z | 534 | 8188 |
| text | Llama-3.2-3B | 323 | 2026-12-24T04:23:18Z | 534 | 8188 |
| layers | Llama-3.2-3B-base | 293 | 2026-12-24T04:28:12Z | 534 | 8188 |
| text | Llama-3.2-3B-base | 323 | 2026-12-24T04:33:35Z | 534 | 8188 |
| layers | Phi-3.5-mini | 285 | 2026-12-24T04:38:20Z | 534 | 8188 |
| steer | Llama-3.2-1B | 734 | 2026-12-24T04:50:34Z | 462 | 8188 |
| steer | Qwen2.5-1.5B | 904 | 2026-12-24T05:05:38Z | 463 | 8188 |
| steer | SmolLM2-1.7B | 1021 | 2026-12-24T05:22:40Z | 471 | 8188 |
| steer | granite-3.1-2b | 2187 | 2026-12-24T05:59:07Z | 463 | 8188 |
| records | - | 13 | 2026-12-24T05:59:20Z | - | - |

## Deviations from the plan

As given by the lead, copied without change:

```text
1. One GPU step was run again (a deviation by the plan's section 7). Pass 1 of the sealed run (START line
   2026-12-24T01:10:26Z) was ended by the runner's disk guard at 2026-12-24T01:31:39Z, during the layers step
   of mamba-790m: free space on the system drive fell from 8.73 GiB (the guard's reading at 01:31:31Z) to
   6.52 GiB, under the guard's line of 7.0 GiB. The step had written no output folder (the lead listed the
   layers folder after the stop), so nothing was moved aside and no output was touched. Free space rose again
   within five minutes without any action of the lead (6.76 GiB in the guard's end line, 8.56 GiB in the
   START line of pass 2). Pass 2 (START line 2026-12-24T01:36:37Z, the same command; both START lines record
   the same sha256 of the runner and of the gate file) ran that step again from its start, and it ended OK
   at 2026-12-24T01:43:16Z. Every other GPU step ran once. The SEALED_DONE line counts pass 2 alone: 35
   steps OK and 9 skipped because pass 1 had finished them; the stopped step of pass 1 and the scorer's
   refusal are in the table of run events.
   Likely cause, not established: the operating system's scheduled maintenance started in the same seconds
   (its drive optimisation task among others), and the optimiser's own event-log entry for the system drive
   is stamped 2026-12-24T01:31:41Z. This comes from the scheduler's last-run times and the event log, not
   from a trace of the process that took the space.
2. For the record, not a deviation: the scorer's refusal, as the lead reads it in the locked code (read
   after the refusal). The scorer wrote its stage 1 file (the text gate G0T, from the records alone) and
   refused in stage 2 with the line "FAIL: q2_transform: fewer than 3 kept cells". Stage 2 builds, for each
   gated set (N and R), the vector of every hidden model that passes the template-half bar (0.8) on that
   set, on the cells that the records' mask of that set keeps. On R that mask keeps no cell, because no text
   record entered on R, and the function that makes the vector refuses under 3 kept cells. So the refusal
   follows from the text gate's count on R, not from a fault in the run's inputs. The plan's table reads a
   failed G0T as INVALID on every axis whatever the other gates say. That reading needs a receipt, and this
   run has none, so INVALID is not the verdict of this run: the scorer writes a receipt only after all of
   its stages, and by the plan's section 7 a refusal of the scorer ends the run without a verdict. The
   scorer was not run again and its output folder was not moved. That the scorer cannot carry a gated set
   with no entering record through to a receipt is a fault of the scorer that the reviews before the seal
   did not find. The records step's own summary line (2026-12-24T05:59:20Z, before the scorer started)
   already read "G0T count rule 0".
3. For the record, not a deviation: the scorer's stage 1 file, as the lead copied its numbers (the file
   stays outside the repository with the rest of the run's output; its sha256 is in the files table).
   Records entering G0T: J 13 of 18, N 13 of 18, R 0 of 18; the bar asks for at least 9 on each set. Every
   record passed the label-mass and valid-rate bars on every set, and every record that did not enter failed
   on the split-half reliability alone. Reliability of the entering records: 0.619 to 0.920 on J and 0.750
   to 0.952 on N (bar 0.4). On R the reliabilities were 0.000 (six records; the code gives 0 when the half
   correlation is 0 or below) to 0.489, under the bar of 0.5 in every record. On J and on N the same five
   records did not enter: Llama-3.2-1B-base, gpt2, gpt2-large, pythia-410m and TinyLlama-1.1B. These counts
   are copied only to explain the refusal. They are not read as an outcome of the gate G0T: this run has no
   verdict and no gate table.
4. For the record, not a deviation: what the lead read after the refusal. The scorer's log, its stage 1
   file, the last lines of the records step's log (per-record G0T lines), the summary log, the stopped
   step's log, and the locked code. The lead computed and read no statistic of a later stage (hidden
   controls, join, own, depth, steering scores).
5. For the record, not a deviation: the lead freed disk space outside the run's output folder and outside
   the repository work tree, beginning after pass 2 had started (file compression of older work folders from
   2026-12-24T01:42:58Z, and on the operator's word the removal of two finished working copies and of one
   cached model that no file of this run names). No input or output of the run, no locked file and no file
   of the plan was touched.
6. For the record, not a deviation: the script that wrote this RESULT is outside the repository and is not
   pinned by the plan. It was changed after the seal and before the scorer ran, while the GPU run was in
   progress (two review rounds, and one change by the lead on how a stopped step's logged reason is shown).
   After the scorer's refusal two checkers read a draft of this RESULT and the lead changed the script once
   more, in wording only: the sentence on numbers typed by hand now excepts these notes; the sentence on
   gates under "verdict: none" now excepts these notes; the stage 2 cell of the hidden table no longer says
   that the scorer did not run; the header of the batch column says what the meta records; the empty last
   cell of the text table reads "-". No table, number or file that the script reads changed, and its made-up
   test cases gave the same exit codes and the same refusal messages before and after.
7. For the record: the numbers in these notes were typed by the lead from the runner's summary log, the
   guard's lines in the stopped step's log, the records step's log, the scorer's stage 1 file and the locked
   code (the bars 0.4, 0.5 and 0.8). The last time in item 1 comes from the operating system's event log,
   and the time in item 5 from the lead's own log of the compression.
8. For the record: the limits below are copied from the plan and say what a pass or a fail of a gate would
   mean. The scorer wrote no gate after G0T in this run (it refused in stage 2), so none of those sentences
   describes an outcome of this run. The fixed wording of the plan's section 10 opens from the verdict
   string of a receipt; with no receipt none of its sentences is printed.
```

## limits (section 9 of the plan, copied)

- A pass of G2 says own cells lie above what the off-family cells predict under R3, on average over text
  families (each family weighs equally). It cannot tell own from family, nor from a trait a model shares with
  itself more than with other models that R3 does not span; the LIMIT rows measure that (capability_near_0.02
  reaches OWN_SEEN in 20 of 1000 draws in V1 and 12 of 1000 on the sealed layout). In the same LIMIT world
  G2 alone passed 99 of 1000 draws in V1 and 91 of 1000 on the sealed layout, and G3 403 and 419 of 1000, and
  the reading OWN_OR_FAMILY_ONLY came out in 33 and 31 of 1000 draws: that reading can be reached without any
  own effect.
- In theory G3 is valid if sibling columns are exchangeable given the rows, and fixed sibling-correlated
  deviations break it. On fitted E of R3 this does not hold exactly: on pure noise the G3 test part passed
  0.0353 of draws against its level 0.025 (V1). In one CLASS world (fan_pure_0.6) the full G3 gate passed 99
  of 3000 draws on both layouts, 95% CP [0.0269, 0.0400], whose lower end is above its level 0.025 (a FAIL
  row, not blocking).
- G3b is the only gate that separates a model from its twin. In theory its size under fixed deviations of
  random sign is 1/32; on fitted E of R3 its test part passed 0.0441 of pooled CLASS draws. With the bootstrap
  leg the full gates measured 0.0169 (G3) and 0.0113 (G3b) on pooled CLASS draws (V1).
- The join (G1, G1R). A pass says the told-nothing search finds the right words between text records and the
  hidden matrices of models of other families better than the best impostor by a fixed margin, and above a
  permutation null. The impostors are kind blocks, trigram distance and word length for G1; for G1R only
  trigram distance and word length (R has no kinds). It says nothing about own or family cells, which part A
  does not gate. A fail does not show that no join exists: the search, the impostor margins and the floors are fixed
  choices. No false-pass rate was measured for G1R.
- G-EQ was dropped before the seal: no candidate bound reached the pass rate of the rule of section 5 at own 0
  on every planted own-0 card (the lowest card pass rate was 0.010 or less for every candidate). G_EQ is 0 in
  every run, so part E is computed and recorded but gates nothing, and no reading of this run bounds the own
  share.
- The causal axis (part D). Four models, one layer (0.66) and one step (a = 0.25) are gated. The items were
  chosen so that the own directions carry a component along u_b - u_c. A pass of GC1 and GC2 shows that, in at
  least 3 of 4 models, a push toward w_pos moves the answer more than a push toward w_neg, and that in every
  such model the change follows g beyond the trigram and length gaps. The random directions are not gated. A
  pass does not show that the model uses that geometry everywhere, and a fail does not show that it does not.
- Depth (G-L1). The layer is chosen on J and tested on N and R. A pass says own-minus-other at the layers chosen
  on J is larger than at the 0.66 layer in ceil(2n/3) of n models; a fail does not show that depth does not
  matter. No false-pass rate was measured.
- The word bootstrap carries word-sampling noise only. Gate sizes are measured on made-up worlds, not exact.
- A fail is not evidence of absence: power is low for an own effect of 0.02 (section 4), and an own effect in
  the two large families alone barely moves G2. With 9 text families the power for small own effects is lower
  than V1 showed with 10: an own effect of 0.02 at noise 0.02 passes G2 in 90 of 300 draws on the sealed layout
  (136 in V1) and reaches OWN_SEEN in 24 of 300 (49 in V1); at noise 0.04, G2 17 (24) and OWN_SEEN 2 (3).
- Hidden-only models (Phi-3.5-mini, mamba-790m) are columns, never rows; Phi-3.5-mini's own cell is not tested.
- The text record comes from few-shot prompt forms with fixed exemplars and label tokens; another wording could
  give another record.
- Part B reads one layer per model at look 1 (0.66 of the depth) and one chosen layer per cell at look 2.
- Most weights run in float16; three text arms run in float32.
- One laptop GPU of 8187.5 MiB (as the pilot metas record it), one machine, one run; models of at most 3.82
  billion parameters (n_params of Phi-3.5-mini).
- The validation tables (V1_final.txt, V1_sealed_layout.txt), the runner files and the lead's rulings are not
  in the sealed commit; the plan prints the sha256 of both tables. A reader outside the lab cannot rerun V1 or
  the runner's rules from the commit alone.
- Local only: the seal, the run and the result are local commits; no push, no pull request, no network time
  stamp. Until the branch is pushed, the order "sealed before run" is shown only by this machine's git history
  and file times; nothing outside the machine attests it.
- Nothing here is a claim about people, or about models outside the table.

## files and hashes

| what | file | sha256 |
|---|---|---|
| plan | PREREG_text_vs_insides_2026_12_23.md | efec3213d1ad90c1a2abada4a4a3d2742723203a059155fa385c5af635fee8f9 |
| stage file on disk (no receipt) | stage1_g0t.json | d8aa958c2e1f11959dca7c8e8ccac4b4b9cccf706c1d40a92f421be0790b5d1b |

