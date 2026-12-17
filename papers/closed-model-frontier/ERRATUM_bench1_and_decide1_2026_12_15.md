# ERRATUM: BENCH-1 names evidence that is not published, and DECIDE-1 breaks its own interval rule and miscounts

Fathom Lab, 2026-12-15. This corrects `RESULT_bench1_INVALID_2026_09_17.md` and
`RESULT_decide1_decidable_fraction_2026_09_17.md` in this folder. Each gets one dated line under its title and is
otherwise unchanged. No claim was judged again.

## BENCH-1: the audit is not in the file the result names

The result says that the sample seed (20260918), the 50 audited items and the 30 disagreements "are in
`bench1_scores.json`". **They are not.** That file has eight keys: `prereg`, `population_prs`, `reached_prs`,
`excluded_by_reason`, `items`, `per_kind`, `truth_distribution` and `notes`. At `c81a5f65` no file in the repository lists
the 50 items or the 30 disagreements.

The plan promised that "every disagreement between the oracle and the audit is published". So the result's section on
deviations, which says "None from the protocol", is wrong too. A reader cannot check from this repository that 30 of the
50 items disagreed with the oracle, or that none of the 17 audited file-count items did.

BENCH-1 stays void.

## DECIDE-1: "All five gates pass" is withdrawn

Gate G-D1-2 of the plan says: "Every proportion is published with a 95% Wilson interval. A point estimate appearing
anywhere without its interval is a violation." The result gives several without one, beginning with its title. **By the
plan's own words G-D1-2 was violated**, and the line "The intervals are wide and are printed everywhere" is wrong. The
other four gates were not examined again for this note.

| number in the result | counts | 95% interval |
|---|---|---|
| 71.2% decidable, weighted to the corpus (71% in the title) | four strata of 25 | [60.6%, 80.3%] |
| 74.0% decidable, pooled, with the two contestable calls counted as not decidable | 74 of 100 | [64.6%, 81.6%] |
| 44.0% of `only_touches`, the same way | 11 of 25 | [26.7%, 62.9%] |
| 94% of `only_touches` claims without a verdict | 281 of 299 | [90.7%, 96.2%] |
| precision 0.18 | 2 of 11 | [0.05, 0.48] |

All but the first are Wilson intervals. The plan does not say how to build one for a weighted figure. The first was
computed for this note from the four Wilson intervals of the strata (the MOVER method), with the corpus weights 116, 151,
38 and 299. The last two rows are complete counts, not random samples, so their intervals say little.

## DECIDE-1: the instrument gave 18 verdicts, not 17

The result says that the instrument returns a verdict on 17 of 299 `only_touches` claims. **It returned 18 (6.0%).**
`bench1_scores.json` has 279 abstentions and 2 claims with no reading, which leaves 18, and
`RESULT_path1_only_touches_repair_2026_09_17.md` says that coverage went from 18 to 16. The 17 is another number: the
claims that the oracle of BENCH-2 was willing to judge.

The same mix-up touches "Of the 11 accusations it does make, 9 are false". Those 11 are the accusations among the 17
judged claims. Over all 299 the instrument made 12. The twelfth, on `telerik/kendo-themes#5600`, was judged false in the
PATH-1 result, so 10 of 12 were false and the precision was 0.17 [0.05, 0.45].

One more reading to avoid: the title says the instrument "abstains on 94% of them". The 94% is a share of all 299
`only_touches` claims, not of the claims found decidable.

None of this changes what DECIDE-1 concludes: most claims in the sample were decidable, and the instrument was silent on
most `only_touches` claims.

## where the numbers are repeated

`README.md` gave the 17 of 299, the bare 71%, and the 11 accusations as if they were all of them. It is corrected with this
erratum. A search found the same numbers in these files, which are left as they are: `styxx/declare.py` (its opening
comment), `bench_reproduce.py` (the same), `BENCH_DATASHEET.md`, the first line of `bench1_dataset.jsonl` and of
`bench2_dataset.jsonl`, `RESULT_bench2_INVALID_2026_09_17.md`, `PREREG_path1_only_touches_repair_2026_09_17.md`,
`RESULT_path1_only_touches_repair_2026_09_17.md`, `PREREG_scope1_the_empty_scope_2026_09_18.md`,
`PREREG_declare1_the_toll_2026_09_18.md`, `scripts/zenodo_deposit_software_v7_49_0.py`, older entries of `CHANGELOG.md`, and
the 7.48.0 release texts in `release/`.

## how it was found

In a check of 28 studies whose plan and result share one commit
(`papers/NOTE_plan_and_result_in_one_commit_2026_12_15.md`). Nobody outside the lab has repeated this check.
