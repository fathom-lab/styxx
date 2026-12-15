# NOTE: 28 studies whose plan and result entered this repository in one commit

Fathom Lab, 2026-12-15. This states a limit of the public record. No verdict changes here. One lab, one machine, and
nobody outside the lab has checked any of it.

## what is the case

In 28 studies the plan (`PREREG_*.md`) and its result (`RESULT_*.md`) first appear in the **same commit**. For these, the
history of this repository cannot show that the plan came before the result. Most of the plans say "frozen before" the
data or the run. That may be true, and a reader cannot check it from here.

This does not say that any plan was written after its result. The lab looked for signs of that and found none. But the
evidence is its own, and an outsider would have to take its word for it.

## how the 28 were found

A script paired each of the 180 `RESULT_*.md` files under `papers/` at commit `c81a5f65` with a plan: the one plan file
that the result names, or else the one plan in its folder with the same name apart from the date. It paired 134.

| first appearance in the history of `main`, commits of merged branches included | pairs |
|---|---|
| plan in an earlier commit | 98 |
| plan and result in the same commit | 28 |
| two commits in the same second; author dates or a branch show the plan first | 6 |
| result first | 2 |

The last two are wrong pairings, not reversals. One result only cites another study's plan. The other says in its own text
that it was not preregistered and that the plan came after it. The 46 unpaired results were not looked at.

## what the lab holds

| mark | evidence that the plan came first | studies |
|---|---|---|
| A | the plan was committed to the lab's private repository before the run, and its sha256 equals that of the published plan | 2 |
| B | the working session's log shows the plan written before the run or the result | 2 |
| C | file dates on the lab's PC: the plan file was created before the result file and has not changed since | 13 |
| C* | the same, but git rewrote the files a few days later, so only the creation dates are left | 4 |
| D | a receipt holds the sha256 of the plan (for `scope1`, of the plan before its Amendment A); this does not date the plan | 2 |
| E | nothing | 5 |

All of these dates were set by the lab's own machine and could be altered. None is an outside witness.

| study | commit | mark |
|---|---|---|
| `real-convergence/artifact_2026_11_10/corrected_geometry_five_models_2026_11_10` | `4bbe4b3e` | A |
| `real-convergence/artifact_2026_11_10/start_token_artifact_2026_11_10` | `4bbe4b3e` | A |
| `closed-model-frontier/oath_v10_token_column_2026_08_23` | `75e0d8c8` | B |
| `closed-model-frontier/mirror_sum_2026_08_31` | `569731ad` | B |
| `anchored-validity/realjudge_anchor_threshold_2026_07_23` | `44922045` | C |
| `frequency-resonance/entrain_harm_2026_07_23` | `71b2812a` | C |
| `frequency-resonance/entrain_rich_2026_07_23` | `71b2812a` | C |
| `frequency-resonance/entrainment_2026_07_23` | `71b2812a` | C |
| `frequency-resonance/nested_crossfreq_2026_07_23` | `71b2812a` | C |
| `frequency-resonance/pmnist_ablation_2026_07_23` | `71b2812a` | C |
| `frequency-resonance/scarcity_scale_2026_07_23` | `71b2812a` | C |
| `frequency-resonance/smnist_ablation_2026_07_23` | `71b2812a` | C |
| `frequency-resonance/consistency_oscillation_2026_07_23` | `e3ffb254` | C |
| `frequency-resonance/consistency_horizon_2026_07_24` | `457aabe1` | C |
| `frequency-resonance/recall_horizon_2026_07_24` | `aa9eb5ec` | C |
| `frequency-resonance/relational_load_2026_07_24` | `420c04ab` | C |
| `frequency-resonance/realmodel_bridge_2026_07_24` | `79144db7` | C |
| `pre-output-action-gate/gpt_behavioral_2026_06_02` | `f85116e2` | C* |
| `real-convergence/real_convergence_2026_06_03` | `a59db86e` | C* |
| `real-convergence/scale_law_2026_06_03` | `02b7393c` | C* |
| `frequency-resonance/frequency_sweep_2026_06_04` | `ed442de4` | C* |
| `closed-model-frontier/bench2_pr_claim_benchmark_2026_09_17` | `23e29943` | D |
| `closed-model-frontier/scope1_the_empty_scope_2026_09_18` | `1f3312d4` | D |
| `ai-human-alignment/ai_human_2026_06_03` | `492a849d` | E |
| `ai-human-alignment/ai_brain_2026_06_03` | `0e8bb95c` | E |
| `closed-model-frontier/path1_only_touches_repair_2026_09_17` | `9e2b5ab9` | E |
| `closed-model-frontier/bench1_pr_claim_benchmark_2026_09_17` | `23e29943` | E |
| `closed-model-frontier/decide1_decidable_fraction_2026_09_17` | `23e29943` | E |

In 21 of the 28 studies some data had been seen before the plan was fixed. That ranges from a short trial run to a full
sweep whose numbers set the plan's bars (`oath_v10`). The texts disclose it, `entrainment` and `entrain_rich` only in
part. In 6 studies no sign of it was found, and 1 is unclear.

## three sentences about order that say too much

- `closed-model-frontier/PREREG_oath_v10_token_column_2026_08_23.md` says that `styxx/certify.py` "is untouched at the
  time of this commit". The commit that carries the plan, `75e0d8c8`, also changes `styxx/certify.py`. Its message says
  that the whole cycle was recovered from an interrupted session and landed as one commit.
- `anchored-validity/PREREG_realjudge_anchor_threshold_2026_07_23.md` says that the paraphrase prompts "are committed
  before collection". In this repository they first appear together with the collected data. The lab's file dates do put
  the prompts before the collection.
- `frequency-resonance/PREREG_realmodel_bridge_2026_07_24.md` says "Frozen: 2026-07-24, before any pretrained weights are
  downloaded". On the lab's PC the plan file was created on 2026-07-28, the day of its commit. Copying a file also resets
  that date, so an earlier copy cannot be ruled out. The weights of one of its two models (mamba-130m) arrived about a
  minute after the file was created. Those of the other (pythia-160m) had been there since 2026-05-28.

## five results that should say something more plainly

- `pre-output-action-gate/RESULT_gpt_behavioral_2026_06_02.md`: under the plan's rule (best signal at or above 0.70) the
  outcome was FLAGGABLE, at 1.000. The result rejects that signal as circular and reports FAILED. It argues the rejection
  and says that "an exciting gate said 1.000". It does not say that the registered outcome was FLAGGABLE.
- `ai-human-alignment/RESULT_ai_human_2026_06_03.md` calls its second hypothesis "NOT clean" and "mostly a QUALITY
  artifact". Its receipt, `ai_human_result.json`, records the registered gate for that hypothesis as passed, and the
  receipt of the added control, `ai_human_reliability_result.json`, says "SURVIVES". The result is more cautious than both
  receipts and mentions neither verdict.
- `real-convergence/RESULT_real_convergence_2026_06_03.md` says that the first run's positive control failed and that this
  "licensed re-measuring". The plan's structure check passed in that run (`structure_ok` is true in
  `real_convergence_result.json`). The headline of that file was already withdrawn on 2026-11-10.
- `frequency-resonance/RESULT_consistency_horizon_2026_07_24.md` reports CONFIRM under its second plan,
  `PREREG_consistency_horizon_v2_2026_07_24.md`. That plan predicts a monotone decline. Its rule for CONFIRM does not mention
  monotonicity, and its rule for PARTIAL covers a curve whose "monotonicity or the mechanism check is not clean". The solve
  rate rises twice as the distance grows (0.833 to 1.0, and 0.333 to 0.5). The code accepts a rise of up to 0.17, and
  neither the plan nor the result mentions that tolerance. The result does call the curve "genuinely noisy".
- `frequency-resonance/RESULT_entrain_harm_2026_07_23.md` counts three trial runs that promised more than the full run
  gave. One of the three, ENTRAIN, went the other way: -0.037 in the trial run and +0.040 in the full run. So the count is
  two. The count of three or its list is repeated in `PREREG_pmnist_ablation_2026_07_23.md`,
  `PREREG_scarcity_scale_2026_07_23.md`, `PREREG_smnist_ablation_2026_07_23.md`,
  `SYNTHESIS_frequency_adaptation_2026_07_23.md` and `PAPER_oscillation_causal_map_2026_07_23.md`.

Wrong numbers and withdrawn sentences found in the same check are in
`frequency-resonance/ERRATUM_consistency_oscillation_2026_12_15.md` and
`closed-model-frontier/ERRATUM_bench1_and_decide1_2026_12_15.md`.

## how it was checked

AI agents read each of the 28 pairs, and other agents then tried to prove those readings wrong. The points named above
were checked against the files again, and so was this text. Not checked: any outside timestamp, and GitHub's own record of
the pushes to the private repository.
