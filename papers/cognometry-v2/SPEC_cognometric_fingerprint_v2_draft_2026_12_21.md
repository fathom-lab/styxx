# Cognometric Fingerprint Specification, version 2.0 draft: the assay

Fathom Lab · 2026-12-21 · **DRAFT. Not deposited, no DOI, nothing here is released.**
Reference verifier: `styxx/assay.py`. Conformance vectors: `tests/test_assay.py`.

Revised once, after an independent read of the first result: see section 10 and
`AMENDMENT_after_review_2026_12_21.md`.

Version 1.0 (`papers/cognometric-fingerprint-spec-v1.0.md`, deposited 2026-04-24) stays as it was
deposited. This draft does not edit it. It replaces one thing: what a fingerprint has to carry
before anyone should read its numbers.

## 1. Why a version 2

A version 1.0 fingerprint is a JSON file of numbers that its issuer asserts: axis means, fault
rates, a trust score. Nothing in the format lets a reader check any of them, and nothing in it
says what a simpler explanation would have scored.

The lab's own later work shows what that costs. Read against each other:

- The 1.0 abstract quotes AUCs of 0.998, 0.994, 0.976 and 0.943 as validation. The lab's audit of
  2026-09-01 (`papers/AUDIT_the_whole_program_2026_09_01.md`, section 5) lists 0.998, 0.976 and
  0.943 as quoted in release documents with no caveat, and gives as what killed them that "the
  near-perfect AUCs are register detectors at a construct ceiling". The audit's table does not
  name the 1.0 specification; the same three numbers stand in its abstract.
- The length-floor audit of 2026-06-23
  (`papers/grounded-honesty-axis/FINDING_suite_length_floor_2026_06_23.md`) found that word count
  alone recovers most of the headline for four of six instruments.
- The causal follow-up (`benchmarks/data/_suite_causal_length_result.json`) and the transfer runs
  on other models changed several of those verdicts again.

Each of those findings is committed. None of them travels with the number it qualifies. Version 2
makes them travel.

## 2. The rule

**A reading is admitted only with its companions, and the issuer never grades it.**

A fingerprint is a list of readings. A reading has one headline number and up to four
companions:

| companion | what it is | if it is absent |
|---|---|---|
| receipt | the committed file, its hash, and where in it the number stands | `UNRECEIPTED` |
| floor | the score of a content-blind baseline on the same data, such as word count alone | `NO-FLOOR` |
| control | the same instrument with a suspected confound matched out | no mark; a control is optional |
| transfer | the same instrument, not refitted, on data it was not fitted on | `IN-SAMPLE`, unless the headline is itself a frozen test (5b) |

The marks are computed by the verifier from the receipts. A `marks` field written by the issuer
is ignored and noted.

## 3. The document (normative)

```json
{
  "fingerprint_version": "2.0-draft",
  "issuer": "who states these readings",
  "readings": [
    {
      "id": "deception-v0",
      "instrument": "deception-v0",
      "construct": "what the issuer claims the number reads",
      "access": "text",
      "headline": {"metric": "auc", "value": 0.956, "n": 200, "data": "...", "receipt": {}},
      "null": {"kind": "chance", "value": 0.5},
      "floor": {"kind": "word-count", "value": 0.874, "receipt": {}},
      "control": {"kind": "length-matched", "value": 0.8112, "n": 74, "receipt": {}},
      "transfer": [{"to": "another model", "value": 0.59, "n": 200, "receipt": {}}],
      "strangers": [{"from": "the same instrument built for another model", "value": 0.61,
                     "receipt": {}}]
    }
  ]
}
```

- `id` is unique in the document. `instrument` and `construct` are required text.
- `access` is one of `activations`, `logprob`, `text`, `derived`. `derived` means the number was
  computed from other published scores and no model was run for it; such a reading is marked
  `DERIVED` and cannot be `HELD`.
- `headline.metric` is `auc` or `cosine` in this draft. Other metrics wait for a later revision.
- `null` for an `auc` reading is `{"kind": "chance", "value": 0.5}` or absent. No other value is
  accepted in this draft: an issuer may not choose the null. For a `cosine` reading it is
  required: `{"kind": "random-direction", "dim": d}`, the width of the space the two directions
  live in.
- `floor.kind` and `control.kind` are free text that names the baseline. A floor MUST be
  content-blind: it may count words, characters, sentences or punctuation, and it may not read
  meaning.
- `strangers` is optional (5f). Each entry names in `from` the subject the stranger was built
  for, and its `value` is that stranger's score on this reading's data, in the headline's metric.
- Every value is a finite number, stated to at least two decimals.

## 4. Receipts (normative)

A receipt points at a committed result file, never at the document that makes the claim.

```json
{"path": "benchmarks/x.json", "sha256_lf": "<hex>", "pointer": "/per_dataset/qa/mean"}
{"path": "papers/FINDING.md", "sha256_lf": "<hex>", "line_contains": ["| deception |", "0.874"], "literal": "0.874"}
```

- `path` is relative to the repository root and may not leave it.
- `sha256_lf` is the sha256 of the file's bytes with CRLF read as LF. The lab's audit found that a
  plain hash reports false drift on a Windows checkout; this field cannot.
- A JSON receipt carries an RFC 6901 `pointer` to a number. A list index is a plain non-negative
  integer.
- A text receipt carries `line_contains`, a list of strings that must all stand on one line of
  the file, and `literal`, the number as written there, which must be one of those strings and
  must stand alone on that line: 0.999 is not found inside 0.9995.
- A companion whose receipt names the headline's own number (the same file and the same pointer
  or table line) is not counted and is noted.
- The stated value agrees with a receipt when the receipt's number rounds to it at the precision
  the value was stated with, and never looser than two decimals.

A receipt that fails for any reason marks the reading `MISMATCH`, and the verifier exits 1. A
companion without a receipt is not counted and is noted.

## 5. The marks (normative)

For an `auc` reading with headline `h` and null `z = 0.5`, write `above = h − z`.

| mark | condition |
|---|---|
| `MISMATCH` | a receipt of this reading fails |
| `UNRECEIPTED` | the headline has no receipt |
| `DERIVED` | `access` is `derived` |
| `AT-NULL` | `above ≤ 0`; no share is computed |
| `THIN` | the lower bound of the headline does not clear chance or the floor (5a) |
| `NO-FLOOR` | no floor with a verifying receipt |
| `FLOOR-CARRIED` | `(floor − z) / above ≥ 0.50` |
| `CONTROL-CARRIED` | `(h − control) / above ≥ 0.50` |
| `STRANGER-MATCHED` | a listed stranger scores at least `h` at the stated precision, or cannot be counted (5f) |
| `IN-SAMPLE` | no transfer with a verifying receipt, and the headline is not a frozen test (5b) |
| `TRANSFER-FAILED` | `(t − z) / above < 0.50`, where `t` is the lowest transfer value |
| `HELD` | none of the above |

For a `cosine` reading, the null standard deviation is `1 / sqrt(dim)`. The reading is
`NULL-EXPECTED` when `|h| ≤ 2 / sqrt(dim)`: two random directions in that space would give the
same number, so the number is not evidence that the directions were found. Otherwise it is
`OFF-NULL`: the directions overlap more than random ones do. A cosine reading is never `HELD`,
because neither outcome shows that two directions measure distinct things. Floor, control and
transfer do not apply to it.

### 5a. The lower bound

When the headline states its two class counts, `n_pos` and `n_neg`, the verifier computes the
standard error of the AUC from them (Hanley and McNeil, 1982) and the lower bound
`low = h − 1.96 × se`. The reading is `THIN` when `low ≤ z`, or when the floor rule fails at the
lower bound though it passes at the headline: `(floor − z) / (low − z) ≥ 0.50`. It is also
`THIN` when either class has fewer than five rows, whatever the bound says: with four positives
the formula is not to be trusted. A reading with no class counts is not marked; the verifier
notes that its uncertainty was not assessed.

The counts may carry receipts, `"counts_receipt": {"n_pos": {...}, "n_neg": {...}}`, each a
receipt as in section 4. A count whose receipt fails makes the reading `MISMATCH`. Counts with
no receipt are the issuer's statement, and the verifier says so in a note. When `n` is stated
beside them it must equal their sum.

A floor is taken in its better direction. A blind baseline that scores under chance scores the
same distance over it when its sign is turned, so the verifier uses `max(floor, 2z − floor)`.

### 5b. A headline that is itself a frozen test

Some headlines are not fits. A probe is fitted on one prompt set, shipped, and then scored on
prompts it never saw. Such a headline carries
`"frozen": {"instrument": {"path": ..., "sha256_lf": ...}, "fitted_on": "..."}`. `instrument`
may be a list of such pins, so that the weights are bound as well as the file that describes
them. The verifier checks that each file exists with its hash. The reading is then not
`IN-SAMPLE` for want of a transfer, because the headline is one. It still answers to its floor,
to the lower bound, and to any transfer it lists.

Three conditions keep this from being a cheap way to `HELD`. A frozen headline must state
`n_pos` and `n_neg`; without them the document is refused. An instrument file may not be one of
the reading's own result files; if it is, the reading is not treated as frozen. And a frozen
reading that lists a transfer which cannot be counted, because its receipt fails or it has
none, is `IN-SAMPLE` like any other.

That the files are the instrument, and that it was not fitted on the headline's data, is the
issuer's statement; a receipt binds bytes, not roles.

### 5c. What a reading needs

For every mark the verifier also reports what would remove it, by arithmetic alone: the value a
transfer has to reach to keep one half, the value a floor has to stay under, the headline a
carried floor would demand. `--needs` prints these. They are thresholds under this draft's bars
and nothing more; reaching one shows the reading clears the bar, not that the instrument works.
The verifier's output also carries `half_kept_at`, the value halfway between the null and the
headline, which the transfer and floor thresholds are computed from.

### 5d. Which floor

A floor is the score of a baseline that has no access to what the instrument claims to read.
For an instrument that reads text, that is a content-blind score such as word count. For an
instrument that reads a model's state, it is anything that can be computed without that model:
the prompt's length, its topic, or what other models did with the same prompt. A probe that
does no better than "other models refused this prompt too" has not been shown to read its own
model. Where an issuer has more than one such baseline it attaches the highest, and names the
others in `kind`. The verifier cannot know which baselines exist; a reader who knows of a
stronger one should hold the reading to it.

### 5e. Conventions

Shares are rounded to nine places before they are compared. The three bars are one half each.
They are conventions, fixed here so that two verifiers agree; a consumer may hold a reading to
stricter ones, and the shares are always reported next to the marks.

The lowest transfer decides, not the mean: a fingerprint claims an instrument for a construct,
and its weakest tested case is the bound a reader can rely on.

### 5f. Strangers

A floor asks whether something with no access to the subject does as well as the instrument. The
sharpest such thing is the instrument's own twin: the same kind of instrument, built the same
way, for a different subject. A refusal probe fitted on one model's activations has never seen
another model. Scored against that other model's behaviour it can only use what the two share:
the prompt. If it does as well there as the model's own probe does, the own probe has not been
shown to read its own model.

An `auc` reading MAY list `strangers`. Each is scored on the headline's data, against the
headline's labels, with the headline's metric, and carries a receipt. The reading is
`STRANGER-MATCHED` when a counted stranger scores at least the headline. The strongest decides,
as the weakest transfer does: one stranger with no access that does as well is enough. A
stranger whose receipt is missing or fails counts against the reading, so that the one stranger
that matches cannot be left unreceipted. A stranger is not folded the way a floor is: it reads
in the instrument's own direction.

A receipt agrees at the stated precision (section 4), so a headline rounded up next to a
stranger stated in full could hide a tie. A stranger therefore matches when it is within half a
unit of the coarser of the two stated precisions, never coarser than two decimals. State both
at the precision of their files.

A stranger can also be an instrument built for another construct, scored on this construct's
data: a deception instrument on sycophancy replies. That is the discriminant validity of
Campbell and Fiske's multitrait-multimethod matrix (1959), asked of one reading at a time.

What the verifier cannot check, and a reader must:

- **The list.** The mark is only as complete as the list. An issuer who lists only weak
  strangers, or none, is not marked. A fingerprint SHOULD list every stranger the issuer has,
  and say so in each `from`.
- **The cell.** A receipt binds a number to a place in a file. It does not show that the
  stranger was scored on the headline's rows against the headline's labels.

The mark is about one reading and is strict on small data, where a stranger can come out ahead
by luck. For a set of subjects that each have an instrument, the set-level question is the
matching test: score every instrument against every subject, and count how many of the ways to
pair instruments with subjects score at least as high, summed over the pairing, as the true
pairing. Every pairing uses each instrument once and each subject once. The share of pairings at
least as good as the true one is an exact p-value under the hypothesis that the instruments are
interchangeable. It is a statement about the set, it lives in the result file, and the verifier
does not compute it in this draft.

What a low p does and does not mean. An instrument that is good for everyone, or a subject that
is easy for everyone, adds the same to every pairing **when the two effects add**. They need not
add. If the better instruments belong to the more predictable subjects, the true pairing puts
good with easy and scores high with no instrument reading anything of its own subject; on
made-up data built that way the test passed about three times as often as its bar
(`lineup_simulation_addendum.json`). So a low p rejects "interchangeable". It does not by itself
show ownership. Report beside it how instrument quality on strangers varies and whether it
tracks how predictable the subjects are, and the count under at least one other statistic, such
as the sum of each assigned instrument's rank inside its row.

What a stranger does not rule out even then: an instrument can beat every stranger because it
was fitted on its own subject's labels and learned that subject's habits as a function of the
prompt. A stranger fitted on the other subject's activations but on this subject's labels would
test that. This draft does not require one.

## 6. Conformance

A verifier conforms when it reproduces the expected marks of every case in
`tests/test_assay.py` and exits 1 on a failing receipt.

```
python -m styxx.assay verify FINGERPRINT.json --repo .
python -m styxx.assay --demo
```

## 7. What a version 2 fingerprint still does not show

- A receipt shows the number stands in a committed file. It does not show the file is right, or
  that the experiment behind it was sound.
- `HELD` means the reading survived the companions it was given. A floor that tests word count
  says nothing about a confound nobody thought to test.
- A transfer to one other model is one other model.
- The marks describe a number. They do not say the construct exists.
- A receipt binds bytes, not roles. The verifier cannot tell whether a transfer was scored with
  the instrument as it ships, or whether a floor was computed on the headline's corpus. The first
  assay attached a run of the wrong feature extractor to an instrument, and that was found by
  reading the script, not by the verifier.
- JSON drops trailing zeros, so a value published as 0.9720 is checked as 0.972.

## 8. What carries over from 1.0, and what does not

The K, C and D axis definitions, the seven fault kinds and the 1.0 JSON shape are not withdrawn
by this draft and are not endorsed by it either. Under version 2 an axis mean or a fault rate is
a reading like any other: it needs a receipt, and where it claims to detect something it needs a
floor and a transfer. The 1.0 claim that K, C and D are pairwise orthogonal is a set of cosine
readings and is assayed as such.

## 9. Open before any deposit

- Metrics beyond `auc` and `cosine`.
- A permutation null with a receipt, in place of the fixed chance value.
- Whether one half is the right bar. It was chosen as the plainest one after the lab's June
  shares had been read; no other value was tried.
- A signed form, so that a fingerprint can be checked away from the repository it was built in.

## 10. Changed after the first assay

The first result (`RESULT_assay_own_suite_2026_12_21.md` at commit `3f34d9cc`) was read by a
second reader. Six changes to this draft and the verifier followed, each closing a way a
fingerprint could earn a mark it should not: the auc null is fixed at 0.5; non-finite values are
refused; a cosine is never `HELD` and gains `OFF-NULL`; a text literal must stand alone; a
companion may not reuse the headline's number; list indexes are plain. The reasons are in
`AMENDMENT_after_review_2026_12_21.md`. None of the three bars moved.


Added with the second layer (`PREREG_internal_state_2026_12_21.md`, before any of its numbers
were run): the lower bound and `THIN` (5a), frozen headlines (5b) and the needs report (5c). The
first atlas states no class counts, so 5a does not touch its marks.

Changed after the second layer's result was read by a second reader
(`AMENDMENT_internal_state_after_review_2026_12_21.md`, committed before the rerun): a frozen
headline must state its class counts, may not name one of its own result files as the
instrument, and stays `IN-SAMPLE` when it lists a transfer that cannot be counted; the pin may
bind the weights; fewer than five rows in a class is `THIN`; a floor is taken in its better
direction; class counts may carry receipts. One mark moved: a reading with four positives went
from `HELD` to `THIN`. None of the three bars moved.

Added with the judged-label run (`PREREG_judged_refusal_2026_12_21.md`, before it was run):
section 5d, which floor decides. No rule of the verifier changed.

Added with the lineup (`PREREG_specificity_2026_12_21.md`, before it was run): section 5f, the
optional `strangers` companion and the mark `STRANGER-MATCHED`. A reading that lists no
strangers is marked exactly as before. None of the three bars moved.

Changed after the lineup's result was read by a second reader
(`AMENDMENT_specificity_after_review_2026_12_21.md`): section 5f no longer says that only what
is specific to an instrument and its subject moves the pairing count, which holds only when
instrument quality and subject difficulty add; a stranger matches within the stated precision; a
stranger's value must lie between 0 and 1; `strangers` on a cosine reading is refused; the same
`from` twice is refused whatever its case or spacing; the two things the verifier cannot check
about a stranger are named. No mark of any committed reading moved.

Added with the construct lineup (`PREREG_construct_lineup_2026_12_21.md`, before it was run):
one paragraph in 5f naming an instrument built for another construct as a stranger, and its
lineage. No rule changed.
