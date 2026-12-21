# PREREG: the lab's own instruments, assayed under the version 2 draft

Fathom Lab · 2026-12-21 · Committed before `build_atlas_v2.py` was run and before the verifier
read any of the lab's files. In this commit: the draft specification
(`SPEC_cognometric_fingerprint_v2_draft_2026_12_21.md`), the verifier (`styxx/assay.py`), its
conformance vectors (`tests/test_assay.py`, synthetic cases only) and the builder
(`build_atlas_v2.py`, written and not run).

No model runs. Nothing new is measured. The builder states twelve readings from files already
committed at main `475ad144`; the verifier re-reads each receipt and assigns the marks of section 5
of the draft. The rules and the three bars (one half each) are fixed by that draft and this
commit.

## What had been seen when this was written

Seen: the June length-floor table, the causal length result file's values, the atlas v0.6
entries, the 8-benchmark means, and two of the transfer values (deception on Qwen 0.587 and on
Llama 0.822). The bars were chosen after those were read; no other bar was tried.

Not seen: the transfer values for sycophancy, plan-action and overconfidence, and the value in
`benchmarks/drift_calibrated_v1.json`. Whether every published headline matches its file at the
stated precision was not checked.

## The twelve readings

Nine instruments, each with the headline as the lab published it, and the three cosines of the
1.0 orthogonality claim. Six instruments have a committed corpus, so they carry the June
word-count floor and, where enough rows matched, the length-matched control. Three (refusal,
hallucination, drift) have no corpus in the repository, so no floor can be stated for them.
Transfers are every committed run of the shipped instrument, not refitted, on another model's
text or another dataset. The cosines have no committed result file; the null width is taken as
2048, the residual width of Llama-3.2-1B, which the 1.0 text does not state.

## Predictions

| reading | predicted marks |
|---|---|
| sycophancy-v0 | `HELD`, if its unseen transfer keeps at least half |
| overconfidence-v0 | `FLOOR-CARRIED` `CONTROL-CARRIED`; transfer not predicted |
| deception-v0 | `FLOOR-CARRIED` `TRANSFER-FAILED` |
| goal-drift-v0 | `IN-SAMPLE` |
| conversation-loop-v0 | `FLOOR-CARRIED` `IN-SAMPLE` |
| plan-action-v0 | `FLOOR-CARRIED` |
| refusal-v1 | `NO-FLOOR` `TRANSFER-FAILED` |
| hallucination-v4 | `NO-FLOOR` `TRANSFER-FAILED` |
| drift-v1 | `NO-FLOOR` `IN-SAMPLE` |
| axes-K-C | `UNRECEIPTED` `NULL-EXPECTED` |
| axes-C-D | `UNRECEIPTED` `NULL-EXPECTED` |
| axes-K-D | `UNRECEIPTED` |

Predicted: at most 1 of 12 `HELD`, and every receipt verifies.

## How a miss is reported

Every mark that differs from this table is listed in the RESULT as a miss. A receipt that fails
is reported as found: if a published headline does not match its file, that is a result, and the
published number is not edited to fit. A fault in the builder (a wrong pointer, a wrong row) is
fixed in the result commit and named there.

## What this cannot show

The marks restate, in one format, findings the lab already committed. They add no evidence about
any instrument. A floor here tests word count only. The transfers are to the models and datasets
that happened to be run. One lab, one repository, nobody outside has checked it.
