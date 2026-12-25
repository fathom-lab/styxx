# RESULT: text against insides, the second plan (lists J and N)

A second reading of the run (the plan's wording SECOND_READING_NOTE): "Under the earlier plan this run fails its apparatus gate G0T (no text record entered on list R, where at least 9 were needed on each list), and the earlier verdict table reads a failed G0T as INVALID on every axis; the earlier scorer refused in stage 2 before it could say so. This RESULT is a second reading of the same run under a second plan that took R out after that was known, not an independent test."

Verdict `NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID`.

Scored against `PREREG_text_vs_insides_kinds_2026_12_25.md` (sha256 `861c0f2b8eba7efa77ed151390d55c4e6a8b018baed629bf5da10510f57e3a9a`), on the outputs of the run made under the earlier plan `PREREG_text_vs_insides_2026_12_23.md` (sha256 `efec3213d1ad90c1a2abada4a4a3d2742723203a059155fa385c5af635fee8f9`). Receipt `receipt_tvi_kinds.json` (sha256 `541f82f0eb7b4d37af9f7d43f80ddcbabb6a912bfd98a95ae416a2eb729c759e`), scorer finished 2026-12-25T09:41:34Z.
The scoring was an unbroken run (never resumed) (from the receipt's resumed_after_stage).
Every random draw of the scoring came from the earlier plan's seed 17288248130272071873 (the leading 16 hex digits of the earlier plan's sha256, read from its seal record); the receipt names that seed with the source "earlier plan", and this plan's own sha256 seeds nothing.

Seal of this plan `PREREG_text_vs_insides_kinds_2026_12_25.md` (sha256 `861c0f2b8eba7efa77ed151390d55c4e6a8b018baed629bf5da10510f57e3a9a`), read from prereg-ci.seals.jsonl above it (line(s) of kind prereg for its sha256, no amendment): commit `6aced984b3db608acacc8eec2e00621e0555a444`, line id 16, flag results seen.
Seal of the earlier plan `PREREG_text_vs_insides_2026_12_23.md` (sha256 `efec3213d1ad90c1a2abada4a4a3d2742723203a059155fa385c5af635fee8f9`), read from prereg-ci.seals.jsonl above it (line(s) of kind prereg for its sha256, no amendment): commit `7b5be6457b3f9a1efa246f357dd03286fa329e1a`, line id 15, flag results seen.
The run's output folder and the second scorer's folder stay outside the repository.

Written by make_result_kinds.py from this plan, the earlier plan, the seals manifest, the receipt, the stage metas of the run and the logs of the run and of the second scoring. Outside the section "Deviations from the plan" no number in this file was typed by hand; where that section holds the lead's notes, they are copied without change. One lab; written by an AI agent working for the lab.

## verdict: `NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID`

Computed by the scorer from the gate values below, read again here from the plan's fence at those values and from the plan's rule at the raw gate values. The sentences are the plan's fixed wording for each axis, copied at run time.

- join (NO_JOIN_WITHIN_KINDS): "A word-level join within kinds between text records and hidden geometry was not shown on J and N (G1 did not pass); this run does not show that no such join exists."
- own (OWN_AXIS_UNTESTABLE): "Fewer than 8 text families with an own hidden column entered on N (at look 1, and at look 2 or look 2 not computed); the own axis could not be tested. That it could not was known from the record counts before this plan was sealed: at most 6 text families enter on N."
- causal (VOID): "The steering apparatus failed its controls; the causal axis is not read."
- depth (G_L1 did not pass, so the verdict holds no depth token; the plan's wording DEPTH_NOT_SHOWN): "That own-minus-other is larger at the layers chosen on J than at the 0.66 layer in at least ceil(2n/3) of n models, on N, was not shown (G_L1 did not pass); this run does not show that depth makes no difference."

## gate table

Every raw gate of the plan (G1R is not a gate of this plan). State, value, n, computability and reason are read from the receipt; the rule and the level or bar are the plan's own (its gate table), copied. For the three flag rows (G2_untestable, G3b_untestable, G_EQ_dropped) the state says whether the flag is set. A gate the scorer could not compute passes 0 and reads untestable; G_EQ reads dropped when the bound was dropped before the seal.

| gate | state | value | n | computable | reason | rule (plan) | level or bar (plan) |
|---|---|---|---|---|---|---|---|
| G0T | pass | J 13; N 13 | 18 text models | true | - | at least 9 records enter on each of J and N (`G0T_MIN_RECORDS`); a record enters a set with median label mass >= 0.5, valid rate >= 0.90 and rel_margin >= 0.4 (`REL_MIN` of J and N); the earlier G0T also asked 9 on R (bar 0.5 there) and fails on this run | count |
| G0H | pass | 20 of 20 true | 20 loaded | true | - | every loaded model: repeat rows (on N) cosine >= 0.999; every stored model: per-word cosine >= 0.999 against `run_forward.load()` on all 576 words, R's 192 among them (`G0H_COS`) | cosine |
| G1 | fail | J (mean 0.1134; best_impostor 0.2083; n_above_null 3; need 9; n_records 13); N (mean 0.194; best_impostor 0.102; n_above_null 4; need 9; n_records 13) | J 13 records, N 13 records | true | - | J and N, pairs of a text model and a hidden model of different families only: pooled within-kind accuracy given the right kind >= 0.25, at least 0.08 above the best impostor, and ceil(2n/3) of n records above the 99th percentile of their within-kind null (10000 permutations, `N_NULL`); a pair counts only with at least 24 right-kind anchors (`G1_MIN_RIGHT_KIND`) | 0.25, 0.08 |
| G2 (one gated set: see the note below the table) | untestable | look1 false; look2 false; untestable_sets_look1 [N]; untestable_sets_look2 [N] | Q2 rows: N 13 | false | fewer than 8 text families with an own cell | on N at one look: family sign flip on E (A_F = mean own E over the family's text rows; T = mean of A_F; p by full enumeration of 2^F sign patterns, identity counted), F >= 8 and p <= 0.005, and the bootstrap lower bound of own-minus-other on P > 0; on N alone, easier to pass than on N and on R | 0.005 |
| G2_untestable | set | look1 [N]; look2 [N]; look2_computable true | Q2 rows: N 13 | true | - | fewer than 8 text families with an own cell on N at look 1, and the same at look 2 or look 2 not computed | - |
| G3 (one gated set: see the note below the table) | pass | 1 of 2 true (false: look2) | Q2 rows: N 13 | true | - | on N at one look: B = mean, over rows with a sibling column, of own E minus mean sibling E; complete enumeration of every within-family relabelling of the columns of E (no refits; not exact under R3), p <= 0.025, and the bootstrap lower bound of B > 0; on N alone, easier to pass than on N and on R | 0.025 |
| G3b (one gated set: see the note below the table) | not testable (4 of 5 pairs) | look1 false; look2 false; n_testable 4 | 4 testable twin pairs | true | - | on N at one look: at least 5 testable twin pairs (`G3B_MIN_PAIRS`), every testable crossover X = E[i,i] + E[b,b] - E[i,b] - E[b,i] > 0, and the pooled bootstrap lower bound > 0; on N alone, easier to pass than on N and on R; with fewer than 5 testable pairs the RESULT prints it as not testable, never as a fail | 1/32 in theory; test part 0.0441 measured (V1) |
| G3b_untestable (one gated set: see the note below the table) | set | 4 | 4 testable twin pairs | true | - | fewer than 5 twin pairs testable at stage 2 (crossover over template halves with a bootstrap lower bound > 0 on N, and both records of the pair entered on N); judged on N alone, so more pairs can be testable than under the earlier rule | - |
| G_EQ | dropped | bound null; n_pass null; n 13 | 13 models | false | G-EQ dropped before the seal | part E on N; G_EQ is 0 whenever GEQ_BOUND is None; dropped before the earlier seal and still dropped | dropped (None) |
| G_EQ_dropped | set | null | - | true | - | GEQ_BOUND is None | - |
| G_L1 (one gated set: see the note below the table) | fail | n 13; n_computable 13; n_pass 1; need 9 | 13 models | true | - | part C: depth gain G(m) (own-minus-other at the layer l* chosen on J minus the same at 0.66, matched-depth pools) with bootstrap lower bound > 0 on N in ceil(2n/3) of n models; on N alone, easier to pass than on N and on R; no false-pass rate measured in either plan | - |
| GC0 | fail | remaining 0; gc1_models 0; gc3_pairs_passing 0 | 0 remain; missing 0 | true | - | per steering model: zero hook <= 1e-3 (`GC0_TOL`), finite outputs, split-half Spearman of item Gamma between the two prompt orders >= 0.30 (`GC0_SPLIT_MIN`); at least 3 of 4 models remain (`D2_MIN_MODELS`) | - |
| GC1 | fail | remaining 0; gc1_models 0; gc3_pairs_passing 0 | 0 remain; missing 0 | true | - | item-bootstrap lower bound of mean Gamma > 0 in at least 3 models (`GC1_MIN`) | - |
| GC2 | fail | remaining 0; gc1_models 0; gc3_pairs_passing 0 | 0 remain; missing 0 | true | - | the g coefficient (item fixed effects, trigram and length gaps as controls) has a lower bound > 0 in every GC1-passing model | - |
| GC3 | fail | remaining 0; gc1_models 0; gc3_pairs_passing 0 | 0 remain; missing 0 | true | - | lower bound of mean(Gamma_transport - Gamma_mispaired) > 0 in at least 3 of 4 pairs (`GC3_MIN`) | - |

The rows G2, G3, G3b, G3b_untestable, G_L1, one gated set (the plan's wording ONE_GATED_SET_NOTE): "With one gated set (N) this rule is easier to pass than under the earlier plan, which asked it to hold on N and on R (this holds for the gates G2, G3, G3b and G_L1 and for twin testability, the rule behind G3b_untestable, and through them for the readings X2 and X3); this plan took R out after the gate result on R was known."

For the GC rows the value gives the number of models in each recorded list; the steering table below names them.

Derived own-axis gates (the fence reads these): O_UNT 1, O_INCONSISTENT 0, O_SEEN 0, O_BSS 0, O_OFO 0.

The plan's fence, read on the receipt (each gate's metric, comparison and the value the receipt holds; fired as the receipt's rescored gates record it and as this script reads it):

| fence gate | metric | comparison | value in the receipt | fired | rule (plan) |
|---|---|---|---|---|---|
| NC_S1 | result.not_computed_stage | == 1 | 0 | no | the scorer stopped in stage 1 (G0T from records) and wrote a stop receipt (`result.not_computed_stage` == 1) |
| NC_S2 | result.not_computed_stage | == 2 | 0 | no | the same for stage 2 (G0H controls, template-half reliabilities, twin testability) |
| NC_S3 | result.not_computed_stage | == 3 | 0 | no | the same for stage 3 (part A, the join, G1) |
| NC_S4 | result.not_computed_stage | == 4 | 0 | no | the same for stage 4 (part B, look 1) |
| NC_S5 | result.not_computed_stage | == 5 | 0 | no | the same for stage 5 (part B look 2, part C depth, G_L1) |
| NC_S6 | result.not_computed_stage | == 6 | 0 | no | the same for stage 6 (part E) |
| NC_S7 | result.not_computed_stage | == 7 | 0 | no | the same for stage 7 (part D, steering, GC0 to GC3) |
| NC_S8 | result.not_computed_stage | == 8 | 0 | no | the same for stage 8 (the extras step, the receipt checks: input digest, stage chain, the lab's rescore; the receipt build; also a receipt the fence could not score) |
| G0T | result.gate_pass.G0T | >= 1 | 1 | yes | at least 9 records enter on each of J and N (`G0T_MIN_RECORDS`); a record enters a set with median label mass >= 0.5, valid rate >= 0.90 and rel_margin >= 0.4 (`REL_MIN` of J and N); the earlier G0T also asked 9 on R (bar 0.5 there) and fails on this run |
| G0H | result.gate_pass.G0H | >= 1 | 1 | yes | every loaded model: repeat rows (on N) cosine >= 0.999; every stored model: per-word cosine >= 0.999 against `run_forward.load()` on all 576 words, R's 192 among them (`G0H_COS`) |
| G1 | result.gate_pass.G1 | >= 1 | 0 | no | J and N, pairs of a text model and a hidden model of different families only: pooled within-kind accuracy given the right kind >= 0.25, at least 0.08 above the best impostor, and ceil(2n/3) of n records above the 99th percentile of their within-kind null (10000 permutations, `N_NULL`); a pair counts only with at least 24 right-kind anchors (`G1_MIN_RIGHT_KIND`) |
| O_UNT | result.derived.O_UNT | >= 1 | 1 | yes | derived: 1 when the own axis of the verdict reads OWN_AXIS_UNTESTABLE (G2_untestable is 1) |
| O_INCONSISTENT | result.derived.O_INCONSISTENT | >= 1 | 0 | no | derived: 1 when the own axis reads INCONSISTENT (G3 or G3b passes without G2) |
| O_SEEN | result.derived.O_SEEN | >= 1 | 0 | no | derived: 1 when the own axis reads OWN_SEEN (G2, G3 and G3b) |
| O_BSS | result.derived.O_BSS | >= 1 | 0 | no | derived: 1 when the own axis reads OWN_SEEN_BEYOND_SIZE_SIBLINGS (G2 and G3, G3b untestable) |
| O_OFO | result.derived.O_OFO | >= 1 | 0 | no | derived: 1 when the own axis reads OWN_OR_FAMILY_ONLY (G2 without G3) |
| GC0 | result.gate_pass.GC0 | >= 1 | 0 | no | per steering model: zero hook <= 1e-3 (`GC0_TOL`), finite outputs, split-half Spearman of item Gamma between the two prompt orders >= 0.30 (`GC0_SPLIT_MIN`); at least 3 of 4 models remain (`D2_MIN_MODELS`) |
| GC1 | result.gate_pass.GC1 | >= 1 | 0 | no | item-bootstrap lower bound of mean Gamma > 0 in at least 3 models (`GC1_MIN`) |
| GC2 | result.gate_pass.GC2 | >= 1 | 0 | no | the g coefficient (item fixed effects, trigram and length gaps as controls) has a lower bound > 0 in every GC1-passing model |
| GC3 | result.gate_pass.GC3 | >= 1 | 0 | no | lower bound of mean(Gamma_transport - Gamma_mispaired) > 0 in at least 3 of 4 pairs (`GC3_MIN`) |
| G_L1 | result.gate_pass.G_L1 | >= 1 | 0 | no | part C: depth gain G(m) (own-minus-other at the layer l* chosen on J minus the same at 0.66, matched-depth pools) with bootstrap lower bound > 0 on N in ceil(2n/3) of n models; on N alone, easier to pass than on N and on R; no false-pass rate measured in either plan |

The earliest matching row of the fence (105 rows, read in row order) gives the verdict `NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID`.

## exploratory readings (no verdict)

"The exploratory readings and the negative control enter no verdict, no gate and no derived gate; they are reported because the own axis could not be tested in this run, and a reading that holds is a pointer for a later test, not a finding."

### X1 family signs

State over the two looks: NOT_HOLDS; the plan's wording (X1_NOT_HOLDS): "Exploratory reading X1 (family signs) was read and does not hold at any look that was read (the looks read are printed beside this line)." Looks: look 1 read; look 2 read.

| look | read | holds | reason | recorded numbers |
|---|---|---|---|---|
| 1 | yes | no | p above 2^-F | F 6; families [qwen2.5, llama3.2, gemma, smollm, olmo, granite]; family_means [0.0116, 0.03489, -0.03504, 0.05273, 0.004159, -0.05162]; n_positive 4; T 0.002786; p 0.4062 (test part only); nominal 0.01562; G2_lb -0.01661; test_part_holds false |
| 2 | yes | no | p above 2^-F | F 6; families [qwen2.5, llama3.2, gemma, smollm, olmo, granite]; family_means [0.02501, -0.01026, 0.1122, 0.09094, 0.03632, -0.0113]; n_positive 4; T 0.04049; p 0.0625 (test part only); nominal 0.01562; G2_lb 0.007432; test_part_holds false |

Also recorded: read_at_one_look true.

### X2 siblings

State over the two looks: VOID (declared void by the negative control); the plan's wording (READING_VOID_BY_CONTROL): "The negative control declares this reading void in this run: its test part held too often on the decoys. Whatever its own numbers show, the reading is not reported as holding." Looks: look 1 read; look 2 read.

Reading X2, one gated set (the plan's wording ONE_GATED_SET_NOTE): "With one gated set (N) this rule is easier to pass than under the earlier plan, which asked it to hold on N and on R (this holds for the gates G2, G3, G3b and G_L1 and for twin testability, the rule behind G3b_untestable, and through them for the readings X2 and X3); this plan took R out after the gate result on R was known."

| look | read | holds | reason | recorded numbers |
|---|---|---|---|---|
| 1 | yes | yes | - | level 0.025; p_B 0.0001157 (test part only); G3_lb 0.004659; B 0.04923; nominal 0.025; n_perm 34560; test_part_holds true; recorded_G3_agrees true |
| 2 | yes | no | p_B above the level | level 0.025; p_B 0.1452 (test part only); G3_lb -0.02441; B 0.03607; nominal 0.025; n_perm 34560; test_part_holds false; recorded_G3_agrees true |

Also recorded: read_at_one_look true.

### X3 twins

State over the two looks: NOT_HOLDS; the plan's wording (X3_NOT_HOLDS): "Exploratory reading X3 (twins) was read and does not hold at any look that was read (the looks read and the number of testable pairs are printed beside this line)." Looks: look 1 read; look 2 read. Testable twin pairs as read: look 1 4, look 2 4.

Reading X3, one gated set (the plan's wording ONE_GATED_SET_NOTE): "With one gated set (N) this rule is easier to pass than under the earlier plan, which asked it to hold on N and on R (this holds for the gates G2, G3, G3b and G_L1 and for twin testability, the rule behind G3b_untestable, and through them for the readings X2 and X3); this plan took R out after the gate result on R was known."

| look | read | holds | reason | recorded numbers |
|---|---|---|---|---|
| 1 | yes | no | G3b_lb is not above 0 | pairs [1, 2, 3, 5]; X (1 0.04073; 2 0.01689; 3 0.02072; 5 0.05219); X_lb (1 -0.0004846; 2 -0.02093; 3 -0.02325; 5 -0.03656); n_positive 4; nominal 0.0625; G3b_lb -0.003355; G3b_set false; test_part_holds true |
| 2 | yes | no | a testable crossover is not above 0 | pairs [1, 2, 3, 5]; X (1 0.04585; 2 0.0108; 3 0.0652; 5 -0.1389); X_lb (1 -0.03075; 2 -0.03579; 3 -0.02042; 5 -0.3966); n_positive 3; nominal 0.0625; G3b_lb -0.0846; G3b_set false; test_part_holds false |

Also recorded: read_at_one_look true.

## negative control (no verdict)

"The negative control relabels the anchors of N within their kinds on the text side only, in each of its decoys, and counts how often each exploratory test part holds at look 1 when every link between text and hidden states is broken; it enters no verdict, no gate and no derived gate."

Decoys asked for (K): 1000; decoys completed (n): 1000; the rates below are counts over n. Seconds 153.

| reading | state | decoys where the test part holds | 95% interval (Clopper-Pearson) | nominal rate | twice nominal | reason |
|---|---|---|---|---|---|---|
| X1 | IN_RANGE | 17 of 1000 | [0.009934, 0.02708] | 0.01562 | 0.03125 | - |
| X2 | VOID | 105 of 1000 | [0.08668, 0.1257] | 0.025 | 0.05 | - |
| X3 | IN_RANGE | 141 of 1000 | [0.12, 0.1641] | 0.0625 | 0.125 | - |

- X1 (CONTROL_IN_RANGE): "On the decoys of the negative control, the lower end of the 95% interval of this reading's test part lies at or under twice its nominal rate; the reading is not void."
- X2 (CONTROL_VOID): "On the decoys of the negative control, the test part of this reading held too often: the lower end of its 95% interval lies above twice its nominal rate, so the reading is void in this run."
- X3 (CONTROL_IN_RANGE): "On the decoys of the negative control, the lower end of the 95% interval of this reading's test part lies at or under twice its nominal rate; the reading is not void."

The ranks of the real values among the decoys, as recorded, follow the plan's wording (CONTROL_RANKS): "The ranks of the real values among the decoys (p_word) are descriptions, not gates of this plan; a low rank says only that some link between text and hidden states exists on N within kinds, never that the own axis is seen."

- ranks: T (real 0.002786; n_decoys_ge 417; n_nonfinite 0; n 1000; p_word 0.4176); own_minus_other (real 0.04398; n_decoys_ge 7; n_nonfinite 0; n 1000; p_word 0.007992); B (real 0.04923; n_decoys_ge 0; n_nonfinite 0; n 1000; p_word 0.000999)

Also recorded in the control record:

- set: N
- look: 1
- note: negative control on decoys (anchors of N relabelled within kinds on the text side); reported only, no gate, no verdict
- stratum: 9
- stream: C.rng(seed, 1, 9, d), d = 1..K
- n_rows: 13
- n_columns: 20
- n_cells: 528
- replication: ok true; checks 10 of 10 true; largest_matrix_difference (P 0; E 0); tolerance 1e-09
- decoy_errors: none
- n_decoy_errors: 0
- perm_sha256: 4f880260123f135c25acf579cdf82a2a2963c51bbc4300b44a174bf92790fb1f
- real: F 6; families_with_own_cell 6; T 0.002786; p 0.4062 (test part only); B 0.04923; p_B 0.0001157 (test part only); own_minus_other 0.04398; twin_pairs [1, 2, 3, 5]; twin_X [0.04073, 0.01689, 0.02072, 0.05219]
- quantiles: T (n 1000; q0.5 -0.0003423; q0.9 0.01789; q0.95 0.02231; q0.99 0.03375; max 0.04669); own_minus_other (n 1000; q0.5 -0.0004928; q0.9 0.02179; q0.95 0.02696; q0.99 0.04183; max 0.05504); B (n 1000; q0.5 -0.0005482; q0.9 0.01548; q0.95 0.01977; q0.99 0.0282; max 0.03763)
- ranks_note: the ranks of the real values among the decoys (p_word) say only that some link between text and hidden states exists on N within kinds (a decoy breaks every link, the shared map too); they are not a sign of the own axis
- test_parts_real: 2 of 3 true (false: X1)
- seconds_per_decoy: 0.1526

## models

From the receipt's stage summaries (when they exist) and the stage metas under the run's output root. Every meta names the earlier plan, under which the run was made. Columns that a meta does not record read '-'.

### hidden side (layers stage, part B columns)

| model | layers step | dtype | seconds | GPU cap bytes | free before load bytes | stage 2 | columns entered (sets) |
|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | done | float16 | 207 | 7142899712 | 7411335168 | loaded | J, N |
| Qwen2.5-0.5B-base | done | float16 | 197 | 7142899712 | 7411335168 | loaded | J, N |
| Qwen2.5-1.5B | done | float16 | 249 | 7142899712 | 7411335168 | loaded | J, N |
| Qwen2.5-1.5B-base | done | float16 | 252 | 7142899712 | 7411335168 | loaded | J, N |
| Qwen2.5-3B | done | float16 | 343 | 7142899712 | 7411335168 | loaded | J, N |
| Qwen2.5-3B-base | done | float16 | 341 | 7142899712 | 7411335168 | loaded | J, N |
| Llama-3.2-1B | done | float16 | 166 | 7142899712 | 7411335168 | loaded | J, N |
| Llama-3.2-1B-base | done | float16 | 175 | 7142899712 | 7411335168 | loaded | J, N |
| Llama-3.2-3B | done | float16 | 284 | 7142899712 | 7411335168 | loaded | J, N |
| Llama-3.2-3B-base | done | float16 | 288 | 7142899712 | 7411335168 | loaded | J, N |
| Phi-3.5-mini | done | float16 | 279 | 8180989952 | 7411335168 | loaded | J, N |
| gemma-2-2b | done | float16 | 326 | 7142899712 | 7411335168 | loaded | J, N |
| gpt2 | done | float16 | 76 | 7142899712 | 7411335168 | loaded | J, N |
| gpt2-large | done | float16 | 167 | 7142899712 | 7411335168 | loaded | J, N |
| pythia-410m | done | float16 | 121 | 7142899712 | 7411335168 | loaded | J, N |
| SmolLM2-1.7B | done | float16 | 169 | 7142899712 | 7411335168 | loaded | J, N |
| TinyLlama-1.1B | done | float16 | 210 | 7142899712 | 7411335168 | loaded | J, N |
| OLMo-2-1B | done | float16 | 155 | 7142899712 | 7411335168 | loaded | J, N |
| granite-3.1-2b | done | float16 | 381 | 7142899712 | 7411335168 | loaded | J, N |
| mamba-790m | done | float16 | 392 | 7142899712 | 7411335168 | loaded | J, N |

### text side (text arm and records)

| model | text step | dtype | batch at start -> at end of last table | halvings | uncached | seconds | GPU cap bytes | record enters (G0T per set) |
|---|---|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | done | float16 | 64 -> 64 | 0 | no | 67 | 7142899712 | J yes; N yes |
| Qwen2.5-0.5B-base | done | float16 | 64 -> 64 | 0 | no | 70 | 7142899712 | J yes; N yes |
| Qwen2.5-1.5B | done | float16 | 64 -> 64 | 0 | no | 138 | 7142899712 | J yes; N yes |
| Qwen2.5-1.5B-base | done | float16 | 64 -> 64 | 0 | no | 135 | 7142899712 | J yes; N yes |
| Qwen2.5-3B | done | float16 | 32 -> 32 | 0 | sealed table: uncached | 1496 | 7142899712 | J yes; N yes |
| Qwen2.5-3B-base | done | float16 | 32 -> 32 | 0 | no | 266 | 7142899712 | J yes; N yes |
| Llama-3.2-1B | done | float16 | 64 -> 64 | 0 | no | 105 | 7142899712 | J yes; N yes |
| Llama-3.2-1B-base | done | float16 | 64 -> 64 | 0 | no | 106 | 7142899712 | J no (rel_margin); N no (rel_margin) |
| Llama-3.2-3B | done | float16 | 16 -> 16 | 0 | no | 318 | 7142899712 | J yes; N yes |
| Llama-3.2-3B-base | done | float16 | 16 -> 16 | 0 | no | 318 | 7142899712 | J yes; N yes |
| gemma-2-2b | done | float16 | 64 -> 64 | 0 | sealed table: uncached | 1262 | 7142899712 | J yes; N yes |
| gpt2 | done | float32 | 64 -> 64 | 0 | no | 55 | 7142899712 | J no (rel_margin); N no (rel_margin) |
| gpt2-large | done | float32 | 32 -> 32 | 0 | no | 251 | 7142899712 | J no (rel_margin); N no (rel_margin) |
| pythia-410m | done | float32 | 64 -> 64 | 0 | no | 122 | 7142899712 | J no (rel_margin); N no (rel_margin) |
| SmolLM2-1.7B | done | float16 | 64 -> 64 | 0 | no | 169 | 7142899712 | J yes; N yes |
| TinyLlama-1.1B | done | float16 | 64 -> 64 | 0 | no | 119 | 7142899712 | J no (rel_margin); N no (rel_margin) |
| OLMo-2-1B | done | float16 | 64 -> 64 | 0 | no | 124 | 7142899712 | J yes; N yes |
| granite-3.1-2b | done | float16 | 64 -> 64 | 1 | sealed table: uncached | 1754 | 7142899712 | J yes; N yes |

Text arms whose meta records a batch halving on out of memory (oom_halvings above zero): granite-3.1-2b.
Hidden-only models (no text arm in the sealed table): Phi-3.5-mini, mamba-790m.
Set J: 13 records enter (G0T); not gated (the selection set); cells kept 528 of 528.
Set N: 13 records enter (G0T); 13 in Q2 (gated set); cells kept 528 of 528.

### steering (part D)

| model | steering step | dtype | batch | seconds | GPU cap bytes | per-model gates | split-half |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B | done | float16 | 32 | 898 | 7142899712 | GC0=false GC1=true GC2=true GC3=true | -0.7396 |
| Llama-3.2-1B | done | float16 | 32 | 728 | 7142899712 | GC0=false GC1=false GC2=false GC3=false | -0.4948 |
| SmolLM2-1.7B | done | float16 | 32 | 1016 | 7142899712 | GC0=false GC1=true GC2=true GC3=true | -0.6155 |
| granite-3.1-2b | done | float16 | 32 | 2182 | 7142899712 | GC0=false GC1=true GC2=true GC3=false | -0.3828 |

## run events (the run of the earlier plan)

SEALED_DONE: ok=35 failed=0 waited=0 partial=0 blocked=0 dropped=0 skipped=9 utc=2026-12-24T05:59:20Z. SEALED_INCOMPLETE: absent.
Runner passes (START lines): 2; END lines: 1.
- END line: mark=SEALED_DONE ok=35 failed=0 waited=0 partial=0 blocked=0 dropped=0 skipped=9 utc=2026-12-24T05:59:20Z

Lines of the run's summary log other than OK, START, END, SKIP done-marker and the earlier plan's scorer:

| tag | step | key | exit | seconds | utc | recorded reason |
|---|---|---|---|---|---|---|
| STOPPED | layers | mamba-790m | 3 | - | 2026-12-24T01:31:39Z | last log line: guard end 2026-12-24T01:31:39Z: exit 3 after 309 s; commit peak up 5403 MB on the start (peak 68.6% of the limit); limit now 50532 MB (+0 MB); C: 6.76 GiB free now, lowest seen 6.52; stopped: C: has 6.52 GiB free, under 7.0 |

Lines of the earlier plan's scorer (step score) in the run's summary log. They belong to the earlier plan's scoring of this run; they are not this plan's scoring and are not counted as its events:

| tag | exit | seconds | utc |
|---|---|---|---|
| START | - | - | 2026-12-24T06:00:44Z |
| FAILED | 1 | 9 | 2026-12-24T06:00:53Z |

Steps of the run made again after a FAILED, STOPPED, PARTIAL or STALE line (the earlier plan counts a step run again after a failure as a deviation; this plan inherits them):

- layers mamba-790m: STOPPED at 2026-12-24T01:31:39Z; OK at 2026-12-24T01:43:16Z

Events recorded in the stage metas and the records stage:

| stage | model | event |
|---|---|---|
| text | gemma-2-2b | event forced_uncached; rule table: uncached text arm; reason_used sealed table: uncached |
| text | granite-3.1-2b | event oom_halving; tag text J; from_batch 64; to_batch 32 |

## this plan's scoring (its own logs)

Read from the summary log and the console log of the second scoring, which lie outside the run's output root; every line of them names the step score_kinds (the writer refuses logs that hold another step's lines), so no line of the earlier plan's scorer is read here.

START lines: 1; lines in all: 2.

The column scorer exit is the scorer's own exit code as the runner recorded it (scorer_exit; none when the scorer gave none of its own or did not run); the column at stage is the stage the attempt ended in as the runner recorded it (at_stage: one past the highest stage file present). The runner's own exit code is not printed. A line without a field reads '-'.

| tag | step | scorer exit | at stage | seconds | utc | recorded reason | out check |
|---|---|---|---|---|---|---|---|
| START | score_kinds | - | - | - | 2026-12-25T08:40:06Z | resume=0 non_default=none; listing OK entries=461 files=412 folders=49 other=0 bytes=597064567 hashed=596814586 manifest_files=322 manifest_missing=0 listing_sha256=4a60b8f6b5325d987e69c6981e57dc4ccf0b582959d4199f41e40fcd2ce1d218 newest_mtime_utc=2026-12-24T06:00:53Z seconds=0.72 | - |
| OK | score_kinds | 0 | 8 | 3685 | 2026-12-25T09:41:34Z | verdict NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID not_computed_stage 0 seed_source earlier plan resumed_after_stage [] cache_dropped 0; [kinds] receipt receipt_tvi_kinds.json sha256 541f82f0eb7b4d37af9f7d43f80ddcbabb6a912bfd98a95ae416a2eb729c759e; verdict NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID; exit 0; 3678 s; inputs OK files=322 bytes=596814586 hashed_bytes=596814586 missing=0 size=0 sha256=0 not_a_file=0 extra=0 manifest_sha256=b84546be94e93b2689904ae3e34e0dbac6134e700b97f10902e1b2a36d221b79 seconds=0.79; listing SAME before=4a60b8f6b5325d98 after=4a60b8f6b5325d98 entries=461/461 added=0 removed=0 changed=0 manifest_differs=0; guard end 2026-12-25T09:41:30Z: exit 0 after 3681 s; commit peak up 2446 MB on the start (peak 53.3% of the limit); limit now 50532 MB (+0 MB); C: 22.08 GiB free now, lowest seen 21.66 | SAME |

Console log: 1 attempt block(s); lines of the last block that report a stage, a stop, a refusal or the receipt (each cut at 300 characters):

- [score] wrote stage1_g0t.json
- [score] wrote stage2_hidden.json
- [score] wrote stage3_join.json
- [score] wrote stage4_own_066.json
- [score] wrote stage5_depth.json
- [score] wrote stage6_equiv.json
- [score] wrote stage7_causal.json
- [kinds] receipt receipt_tvi_kinds.json sha256 541f82f0eb7b4d37af9f7d43f80ddcbabb6a912bfd98a95ae416a2eb729c759e; verdict NO_JOIN_WITHIN_KINDS__OWN_AXIS_UNTESTABLE__VOID; exit 0; 3678 s

From the receipt: an unbroken run (never resumed). Scorer seconds 3676; receipt file time (UTC) 2026-12-25T09:41:30Z.
Stage seconds (receipt): stage1 0, stage2 23, partA 1010, partB 48, partC 2380, partE 55, partD 1.

## run times (the run of the earlier plan)

Runner: earliest START 2026-12-24T01:10:26Z, last END 2026-12-24T05:59:20Z.

Every OK step of the run's summary log (gpu used at the gate, from the gate line):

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
Notes of the lead, typed on 2026-12-25 after the scoring. They change no number, no gate and no
verdict of this file. Parts B and C are not deviations of the scoring; they stand here because
this section is the one place of this file that holds text typed by the lead.

A. Deviations

1. Inherited from the run (the earlier plan counts it; section 7 of this plan says it is inherited
   and listed). The layers step of mamba-790m was stopped by the runner's disk guard at
   2026-12-24T01:31:39Z. A second pass of the runner (START 2026-12-24T01:36:37Z) ran the step
   again, and it ended OK at 2026-12-24T01:43:16Z. By the account of the earlier RESULT
   (RESULT_text_vs_insides_2026_12_24.md, its section on deviations) the stopped step had written
   no output folder, so no output file was touched and nothing was moved aside. The section "run
   events" above holds the STOPPED line and the OK time.
2. The second scoring itself: one attempt (START 2026-12-25T08:40:06Z, end 2026-12-25T09:41:34Z,
   both in its summary log), never resumed, no search-cache file dropped, and the run's output
   folder was the same before and after it (out_check=SAME in the summary log). The lead knows of
   no deviation of the second scoring. The eight tools outside the lock that section 8 of the
   plan lists have, as they stand, the sha256 listed there, so none differs from what it was
   when the plan's text was filled, before the seal.
3. A departure from section 10 of the plan, under its sentence on nulls (wording NULL_NOTE):
   "A null is reported as a null, next to the power rows of section 4, which were
   measured on a layout of 9 or 10 text families and do not describe the layout of this run."
   The lead reads that sentence as covering the two readings this file reports as not shown, the
   join (G1) and depth (G_L1), and counts it as a deviation that, outside this note, the file
   prints neither that wording nor those rows. What a reader needs to weigh it: the program that
   wrote this file copies the wording and the rows only when the own axis reads INCONCLUSIVE
   after a failed G2 (the plan's wording INCONCLUSIVE calls a failed G2 a null); here the own
   axis reads OWN_AXIS_UNTESTABLE. The rows stand in section 4 of the plan. They count passes of
   G2 and OWN_SEEN verdicts, and the plan says there that they do not describe this run's
   layout, where G2 is untestable. Section 4 holds no power row for G1 or for G_L1, so the two
   readings have no power figure beside them. The rule that left the wording and the rows out
   was in the program before the seal, and so before this scoring ran: section 8 of the plan
   lists the program's sha256 among the tools outside the lock, as they stood when the plan's
   text was filled, and the table of files below gives the same sha256 for the program that
   wrote this file. The plan does not lock that program (section 7).

B. Corrections and reading aids, from checkers who read this file before it was committed

4. The section "this plan's scoring" says of the summary log and the console log that "every
   line of them names the step score_kinds". That holds for the summary log (2 lines). Of the
   console log (101 lines) it holds only for the head line of its one attempt block; the other
   lines name no step. The program refuses a summary log that holds a line of another step and
   a console log that holds an attempt head line of another step.
5. Gate table, row G3 (pass, 1 of 2 looks). This pass moves no verdict. Section 4 of the plan
   says: "The own gates G2, G3 and G3b move no verdict in this plan: the own axis reads
   OWN_AXIS_UNTESTABLE whenever the run is valid." Section 3 reads the own axis in a fixed
   order. The test at the head of that order gives OWN_AXIS_UNTESTABLE whenever G2_untestable is
   set, so the test for INCONSISTENT, which comes after it, is not reached; that is why
   O_INCONSISTENT is 0 although G3 passed without G2. The reading X2 is the gate G3 as it stands
   (sections 4 and 5 of the plan), and the negative control declares X2 void in this run: its
   test part (p_B at or under 0.025) held on 105 of 1000 decoys, and the lower end of the 95%
   interval of that rate, 0.08668, lies above twice the nominal rate, 0.05. In the table of X2
   the cell "holds" at look 1 reads yes; that is the gate as recorded. The state of X2 over the
   two looks is VOID, and by the plan a void reading is never reported as holding.
6. Steering table. No model passed GC0: the split-half value is negative in all four (-0.7396,
   -0.4948, -0.6155, -0.3828), where GC0 needs at least 0.30. The scorer counts GC1, GC2 and GC3
   only among the models that pass GC0, and 0 remain. So the gate rows GC1 to GC3 read fail, the
   per-model entries that read true are counted by no gate, and the causal axis is not read.
7. Negative control, X3. IN_RANGE follows the plan's rule: a reading is void only if the lower
   end of the interval lies above twice the nominal rate; here the lower end is 0.12 and twice
   the nominal rate is 0.125. The counted rate itself, 141 of 1000, lies above twice the nominal
   rate. X3 does not hold at either look.
8. Negative control, ranks. The three p_word values are 0.4176 for T, 0.007992 for
   own_minus_other and 0.000999 for B (for B no decoy reached the real value; with 1000 decoys
   p_word cannot be under 1/1001). The plan named
   the three ranks before the seal as descriptions, not gates (section 5); it sets no level for
   them and no correction for reading three of them, so none is called low or high here, and
   none enters a verdict. The plan's fixed wording CONTROL_RANKS (section 10), printed above,
   says: "a low rank says only that some link between text and hidden states exists on N within
   kinds, never that the own axis is seen."

C. This file

9. This file was written by the same program from the same receipt, logs and plans: once
   without these notes (the earlier writing, sha256
   d65ccd54898614b3a05d2584e451833f9dc4e0be827dd704e33b5748a84b19b1, not committed), after that
   in trial writings with drafts of these notes, and at the end with this wording as the one
   added input. The earlier writing and this file differ only in this section. The numbers of
   the earlier writing were read against the receipt, the stage files, the plans and the logs
   by twelve AI reader agents of the lab, briefed apart: three copies, each read in four parts
   by its own reader, one copy with 16 planted faults. All 16 were reported, and no reader
   reported a difference in the two unchanged copies. The planted faults were single changed
   tokens of five kinds; faults of other kinds (a right number in the wrong place, a missing
   row) were not planted, so the check does not measure them. One value, the sha256 of the
   program that wrote this file, was closed to those readers and was compared by the lead.
   Four drafts of this section were read in rounds of a like design: three copies of the
   section, each read whole by its own reader agent, one copy with planted faults (5, 6, 6 and
   6). Of those 23 planted faults 22 were reported. The one not reported, in the last of the
   rounds, was "rehearsal 0" printed as "rehearsal 2" in note 10; the lead's list of planted
   faults files it under the kind count. No reader reported a difference in an unchanged copy.
   Readers marked two items as having no source among the files given to them: the date on
   which these notes were typed, and the number of faults planted in the round then running.
   Reviewers read the drafts against the plan and the sources, and their remarks led to this
   wording. After the last round the lead changed sentences in notes 2, 8, 9, 10 and 11, and
   AI reader agents compared the changed sentences with their sources, in more than one pass.
   One pass found a sentence of this note at odds with the lead's record (a description of the
   fault that was not reported); it was reworded. The commit was made only after a pass in
   which the agents reported no difference between a changed sentence and its sources. Their
   smaller remarks, and the records of all these checks, are kept by the lead and are not in
   the repository.
10. The searches that sections 1 and 8 of the plan describe, for a program that opened a file of
    rehearsal 0's score folder, were run again at 2026-12-25T09:43Z, after the scoring had ended.
    Over the calls recorded since 05:10 UTC of that day they class none of the 58 calls that
    named the folder (48 by agents, 10 by the lead) as opening a file of it. They had been run
    before the seal as well, at 08:10Z (the seal commit was made at 08:15:40Z). Between those two
    runs the record holds no tool call of any agent. In that time the lead made 2 calls that
    named the folder (08:19:56Z and 08:42:03Z); the searches class neither as opening a file,
    and in both the folder's name stands inside a note that the command wrote. The searches
    list 3 more entries of the lead as folder walks, all before the seal commit (08:11Z to
    08:12Z): 2 are searches for .jsonl files in the session's own record of tool calls, and 1
    is a quoted string inside a command of the lead that looked for that string in the record.
    The time before 08:10Z is the subject of the plan's own account (section 1). The blind
    spots of these searches are the ones the plan states.
11. The lead's self-check tool (outside the repository; section 8 of the plan lists its sha256)
    was run on this file before the commit. One of its lines fails, and that line is not about
    this file: the step list's line gives the tool the plan to check and, as sources, the run's
    own records and the file of these notes, so the tool looks for the numbers printed in the
    plan in those files, and many are not there. The lead's step list says that on any failing
    line the lead stops, reports and does not commit, and its commit gate needs the tool to end
    with exit code 0. The lead set that gate aside for this one line and told the lab's
    operator so before the commit; the decision was the lead's. The lead did not change the
    tool. An AI reviewer agent read the tool's code and confirmed the cause. A script of the
    lead read the tool's output line by line against the lead's list of expected lines, and
    the commit was made only because every other line read as that list expects and a run of
    the tool on the plan alone, without sources, had no failing line. No other line fails; the
    lines on this file, on the receipt, on the README row and on the commit message pass or
    read not applicable. Three limits of those lines: the claims check found no claim to check
    in this file, the README row or the message, and the README row prints no number to look
    up; the file of these notes is itself one of the sources of this file's grounding line, so
    that line does not test the numbers of this section; and the diff check on the commit
    message found no claim to check in it. The lead counts this as a departure from the lead's
    own step list, not from the plan.
```

## limits (copied from the plan)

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

## files and hashes

| what | file | sha256 |
|---|---|---|
| this plan | PREREG_text_vs_insides_kinds_2026_12_25.md | 861c0f2b8eba7efa77ed151390d55c4e6a8b018baed629bf5da10510f57e3a9a |
| the earlier plan (the run's plan) | PREREG_text_vs_insides_2026_12_23.md | efec3213d1ad90c1a2abada4a4a3d2742723203a059155fa385c5af635fee8f9 |
| receipt | receipt_tvi_kinds.json | 541f82f0eb7b4d37af9f7d43f80ddcbabb6a912bfd98a95ae416a2eb729c759e |
| plan named by the receipt | PREREG_text_vs_insides_kinds_2026_12_25.md | 861c0f2b8eba7efa77ed151390d55c4e6a8b018baed629bf5da10510f57e3a9a |
| run plan named by the receipt | PREREG_text_vs_insides_2026_12_23.md | efec3213d1ad90c1a2abada4a4a3d2742723203a059155fa385c5af635fee8f9 |
| gates fence (rescore) | - | 6829f6feba4c272a675afd581c0b6f7f0b61ef0d9ca022d53ffdc3707d2d4157 |
| inputs manifest | tvi_kinds_inputs.json | b84546be94e93b2689904ae3e34e0dbac6134e700b97f10902e1b2a36d221b79 |
| extras | extras_kinds.json | c06ff5fee864abcbd38ad579f7a54fcb15d87893f87986801d9e4983a1c8916c |
| G-PRE summary read by the scorer | tvi_gpre.json | 386123eaa0884b4ce35070d1930cb300681be68b9df6d9b719b83e5a8b4bb97a |
| records DONE.json | records/DONE.json | d74fd339c38d4c5a9b613780a6319fcab6aea83743a534d8e6679a40a8276f33 |
| stage file 1 | stage1_g0t.json | 60f4f5b8aaee26e5072dd7a0a783a3a592aad5d96735d1ce2cd1c247025b50c2 |
| stage file 2 | stage2_hidden.json | e9de7268389d64057dd880b35936b052a28ab4f2db1918844707c37fd6b6d2eb |
| stage file 3 | stage3_join.json | f7b5985c85c721eb02df5250dafc491a265103ed582738aabc5a6c28d6160c0d |
| stage file 4 | stage4_own_066.json | bb776a3c488759a13b8c0bc30c348765819e4fdeb5e80725bfcd8dd2dcd578d0 |
| stage file 5 | stage5_depth.json | 782a91d99093043aa90f3f4013df78684ed652b55d3c3543d07ade1d5089515d |
| stage file 6 | stage6_equiv.json | ae55c69ca93af69508781e56864894ffcec512adcbc15823e0e695165a4a48fc |
| stage file 7 | stage7_causal.json | bb489bbd747d16d69f1ab3f6f865c3654dcd178cc054b110301c6de4456fe31d |
| locked file (26 named) | tvi_score.py | bfb844103af9565a8ba91e6784fa7ad2f9689fc454949744cd445f690aa73a8b |
| locked file (26 named) | tvi_common.py | c7f05781753ac6a397a6beb90298b7435ae41300a74294f0190a33b500b2991f |
| locked file (26 named) | tvi_sealed_table.json | 9eef0ea2714d90f177c3cab68c90f634489451e27f43cdd0b0227a9e4e710896 |
| file of this plan | tvi_score_kinds.py | e89e5edc952400aad9e1d317510c9ecdbf2f66257118f79f5755e69352afe98e |
| file of this plan | tvi_kinds_extras.py | b66fc8a39d942ea78e9bfce2d01561b6de1d0fc4f7357b0963d77af90bf11171 |
| file of this plan | tvi_kinds_inputs.json | b84546be94e93b2689904ae3e34e0dbac6134e700b97f10902e1b2a36d221b79 |
| the tool that wrote this file (not in the repository) | make_result_kinds.py | bda8c3bd70f1a2bc28ea08a607c84803e34ebba8f6c133efaef09413bc68dd66 |

The receipt's inputs also hold the sha256 of each model's DONE.json in the stages text, layers and d2, not copied here (counts: text 18, layers 20, d2 4), with the prompt hashes of 18 text arms.
Seed in the receipt: 17288248130272071873 (source earlier plan). Versions: python 3.12.10; numpy 2.4.4; platform Windows-11-10.0.26300-SP0; scipy 1.17.1; torch 2.5.1+cu121; cuda_available true; device_name cpu; transformers 4.57.3.

