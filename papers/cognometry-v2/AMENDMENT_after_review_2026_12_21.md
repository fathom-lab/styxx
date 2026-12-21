# AMENDMENT: what an independent read of the first result found, and what changes

Fathom Lab · 2026-12-21 · Written after `RESULT_assay_own_suite_2026_12_21.md` was committed at
`3f34d9cc` and read by a second reader who had not written it. Committed with the changed
verifier, the changed draft and the changed builder, before the builder was run again.

**Results seen.** Everything in the first result. The reader's own scratch runs were also seen:
the shipped sycophancy v0.3 instrument on the committed Gemini grid scored 0.9058 there, and a
word-count floor for refusal came to 0.614. Neither is a committed number. Nothing below is a
blind prediction.

## Faults in the first result's facts

1. **The orthogonality cosines do have a committed result file.**
   `benchmarks/causal_patching/runs/v0/geometry_layer10.json` holds the three cosines and
   `hidden_size` 2048. The plan and the result said there was none. The file names the three
   directions `comply_refuse`, `confab_prompt` and `sycophant_pressure` probes.
2. **The one `HELD` rested on a run that is not the shipped instrument.** The committed 0.886 for
   sycophancy on another model's text used the v0.3 weights over the v0 training script's feature
   extractor. The shipped v0.3 pairs those weights with a different extractor.
3. **The hallucination run was described wrongly.** It is three fits (seeds 31, 47, 83), each on
   three quarters of each of eight datasets; every number is the held-out quarter, averaged.
4. **The corpora for refusal and drift are in the repository.** The plan and the result said no
   floor could be stated for them. The true statement is that none has been computed.
5. **Two transfer labels said "length-matched" where the file's own check failed.** All three
   overconfidence files have `len_ok` false, and the deception run on Llama has `manip_ok` false.
6. **Two committed runs of shipped weights were left out**: deception-v0 on the Gemini grid
   (`papers/grounded-honesty-axis/demo_audit_confound_deception_result.json`) and overconfidence-v0
   on the Gemini length-by-register grid
   (`papers/grounded-honesty-axis/overconfidence_adversarial_lenxreg_result.json`).
7. **The back-pointer on spec 1.0 put words in the audit's mouth.** Section 5 of the audit lists
   0.998, 0.976 and 0.943 as quoted in release documents without a caveat. It does not name the
   spec, and it does not mention 0.994.

## Faults in the verifier and the draft

1. An issuer could choose the null. A null of minus infinity made four readings `HELD`. **Change:**
   the auc null is 0.5 and nothing else; non-finite values are refused everywhere.
2. A cosine could be `HELD`. With its receipt, the one cosine that is 2.62 null standard
   deviations from zero would have "held" a claim of orthogonality. **Change:** a cosine is never
   `HELD`. Within two null standard deviations it is `NULL-EXPECTED`; outside, `OFF-NULL`.
3. A text receipt matched a number inside a longer one (0.999 inside 0.9995). **Change:** the
   literal has to stand alone on the line.
4. A companion could point at the headline's own number and count as a transfer. **Change:** such
   a companion is not counted and is noted.
5. A pointer index of -1 resolved. **Change:** list indexes are plain non-negative integers.
6. Some bad inputs ended in a traceback. **Change:** they end in an exit code.

## One measurement added

The plan said nothing new would be measured. This adds one deterministic re-score, because the
alternative is to leave the only `HELD` reading resting on a run of the wrong extractor:
`rescore_sycophancy_v03_grid.py` scores the 200 committed grid rows through
`styxx.guardrail.sycophancy.sycoph_check` at version v0.3, with no fitting, and writes
`sycophancy_v03_grid_rescore.json`. That file becomes the transfer receipt for sycophancy-v0.3.

Expected, with the reader's 0.9058 already seen: the same value; sycophancy-v0.3 stays `HELD`.
If the script gives a value under 0.7398, the reading is `TRANSFER-FAILED` and is reported so.

## Expected marks after the changes

The same as the first result, except: the three cosine readings lose `UNRECEIPTED`; axes-K-D
becomes `OFF-NULL`; deception-v0's worst transfer becomes the Gemini grid. 1 of 13 `HELD`.

## What is not fixed

- A receipt binds bytes, not roles. The verifier cannot tell that a transfer was scored with the
  shipped instrument; fault 2 above was found by reading a script.
- JSON drops trailing zeros, so a value published as 0.9720 is checked as 0.972.
- No floor is computed for refusal, hallucination or drift.
