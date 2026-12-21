# PREREG: does telepathy v0 hold when the bare-word template is dropped?

status: frozen 2026-12-21, in the same commit as `PREREG_telepathy_v1_2026_12_21.md` and before that study
ran. **Not yet run, and not runnable where it was written**: the build machine has no torch, no transformers
and none of the ten models. `extract_reps_clean.py` has never been executed against a model; only its two
array functions were run, on made-up arrays. This document locks the plan and the code so that a machine
with the models can run them once.

One lab. Written by an AI agent working for the lab. Outside reruns: 0.

## why

`papers/real-convergence/ERRATUM_real_convergence_2026_11_10.md` found that the lab's June pipeline averaged
8 templates per word and that the first is the bare word. The tokenizers of Qwen2.5, Phi-3.5, GPT-2 and
Pythia add no start token, so a one-token word sits alone at position 0, where Qwen2.5 and Phi-3.5 carry a
very large activation. `CENSUS_start_token_exposure_2026_11_10.md` (row 5) lists `run_telepathy_v0.py` as
exposed: it unit-normalises each template's state and then averages all 8, so the position-0 direction
enters every one-token word at weight 1/8, in 7 of the 10 models. The census measured no number. Telepathy
v0's result (`FINDING_telepathy_v0_2026_06_10.md`, 0.1441 against a bar of 0.1042) has not been re-run.

Which words are one token is nearly the same list for tokenizers of one type. A feature that marks those
words in several models at once is a feature the two sides of the channel share for a reason that has
nothing to do with what the words mean. It could raise the June number. This study measures whether the
June gate still passes without it.

## the extraction (`extract_reps_clean.py`)

The June loop (`run_telepathy_v0.normeq_reps`: the last token's state at layer max(1, int(0.66 L)), each
template's state unit-normalised) over the same 192 words and the same ten repositories, keeping each
template's state apart. Two arrays per model: the mean over all 8 templates (June's convention, for the
control only) and the mean over templates 1 to 7 (written to `reps_clean.npz`). float16 on a GPU as in June,
float32 without one. The revision the hub serves at run time is recorded per model; June recorded none.

Controls, all recorded in `extract_meta.json`:

- **the June arrays reproduce.** For each model, every row of the 8-template mean has cosine at least 0.99
  with the stored row of `telepathy_reps.npz`. A model that fails has drifted (another revision, another
  numeric path) and its clean array cannot be compared with June's.
- **no input of the clean set is one token alone.** Templates 1 to 7 hold at least two words; the count
  of one-token inputs among them must be 0 unless the tokenizer puts a start token on every input.
- **all ten models.** A run on fewer is a check of the code, not this study.

`control_ok` is 1 only if all three hold for all ten models. Recorded beside them, gating nothing: for each
model whether its tokenizer put a start token on every input (which settles gemma-2-2b, that the erratum
could not check), how many of the 192 bare-word inputs were one token, and the median norm of the
bare-template state over the median norm of the other seven.

## the scoring

`run.py`, the same file and the same definitions as the sealed study beside this one, pointed at
`reps_clean.npz`:

```
python papers/mind-instrument/telepathy-v1/extract_reps_clean.py --out DIR
python papers/mind-instrument/telepathy-v1/run.py --reps DIR/reps_clean.npz --extract-meta DIR/extract_meta.json \
    --prereg papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_clean_reps_2026_12_21.md \
    --out papers/mind-instrument/telepathy-v1/receipt_clean_reps.json
```

`T1` is June's own gate: mean cross-family top-1 at or above 0.1042, and above the broken channel. June
compared its mean with the 95th percentile of 100 single-pair null values; here the null is 1000 draws of
the 80-pair mean and the bar is p < 0.01, as in the sealed study. `K1` is that study's reading of the word
inside its kind.

## the decision

```gates
{"gates": {"G_extract": {"metric": "result.extraction.control_ok", "op": ">=", "value": 1,
                         "power_basis": "the clean arrays answer a question about June's result only if the same code path reproduces June's stored arrays on all ten models",
                         "metric_means": "1 if all ten models were extracted, every row of every 8-template mean has cosine >= 0.99 with the stored June row, and no clean input is one token alone; else 0"},
           "G_pipe": {"metric": "result.pipe.ok", "op": ">=", "value": 1,
                      "power_basis": "June's VOID-PIPELINE control (bar 0.99), on all ten models",
                      "metric_means": "1 if every model decodes itself at >= 0.99 with the true dictionary and the dictionary finder recovers >= 0.99 of each model's anchors from its own copy in a hidden order, else 0"},
           "G_T1_bar": {"metric": "result.T1.top1", "op": ">=", "value": 0.1042,
                        "power_basis": "June's frozen bar, ten times the chance of 1/96",
                        "metric_means": "mean over the 80 cross-family ordered pairs of top-1 under v0's label-free dictionary, on the clean arrays"},
           "G_T1_null": {"metric": "result.T1.p_broken", "op": "<", "value": 0.01,
                         "power_basis": "1000 draws of the broken channel; the smallest reachable p is 1/1001",
                         "metric_means": "p of the observed mean top-1 against the broken-channel means"},
           "G_K1_bar": {"metric": "result.K1.within_kind", "op": ">=", "value": 0.1667,
                        "power_basis": "twice the chance of 1/12, the bar of the sealed study beside this one",
                        "metric_means": "mean over the 80 cross-family ordered pairs of within_kind under v0's dictionary, on the clean arrays"},
           "G_K1_null": {"metric": "result.K1.p_broken", "op": "<", "value": 0.01,
                         "power_basis": "1000 draws of the broken channel",
                         "metric_means": "p of the observed mean within_kind against the broken-channel means"}},
 "outcomes": [{"when": {"G_extract": false}, "verdict": "INVALID__extraction_control"},
              {"when": {"G_pipe": false}, "verdict": "INVALID__pipeline"},
              {"when": {"G_T1_bar": true, "G_T1_null": true, "G_K1_bar": true, "G_K1_null": true},
               "verdict": "V0_GATE_HOLDS__word_crosses"},
              {"when": {"G_T1_bar": true, "G_T1_null": true},
               "verdict": "V0_GATE_HOLDS__word_not_shown"},
              {"when": {"G_K1_bar": true, "G_K1_null": true},
               "verdict": "V0_GATE_FAILS__word_crosses"},
              {"when": {}, "verdict": "V0_GATE_FAILS__word_not_shown"}],
 "smoke_verdict": "INVALID__smoke"}
```

Rows are read in order and the earliest whose `when` holds is the verdict.

## what each row would and would not license

- **V0_GATE_HOLDS**: June's gate passes on arrays with no bare-word template. The exposure the census
  listed did not make the June result. It would not license the June number itself (0.1441): the clean
  number replaces it wherever the result is quoted.
- **V0_GATE_FAILS**: on clean arrays the label-free channel does not reach ten times chance. June's
  TRANSMISSION-DEMONSTRATED would be withdrawn as a statement about the models and kept as a statement
  about arrays that carry the position-0 state. `FINDING_telepathy_v0`, `FINDING_gavagai_scale`,
  `FINDING_matcher_v1` and `PRODUCT_meaning_layer` read those arrays and would each need a dated note.
- **word_crosses / word_not_shown**: as in the sealed study beside this one, on the clean arrays.
- **INVALID rows**: no number of the run is read as a finding. The receipt and `extract_meta.json` are
  committed all the same, so that what drifted is on the record.

Reported in full and gating nothing: everything the sealed study reports, on the clean arrays, and the
difference of each headline reading from its value on the June arrays.

## the author's prior, written before either run

The gate holds. The pairs that the erratum's artifact cannot touch are the ones June already scored highest
(Llama with gemma, `gavagai_v0_result.json`), and unit-normalising each template bounds what one template
can add. The author expects the clean number to sit within 0.03 of 0.1441 and would not be surprised by a
move in either direction.

## rules for the run

- One run of the two commands above, unmodified, on all ten models. The receipt is committed whatever it
  says, with `extract_meta.json` and `reps_clean.npz` beside it (about 14 MB, as the June arrays).
- A model that cannot be loaded, or a control that fails, is not patched around: the run is INVALID and an
  amendment names the remedy (for a drifted model, the June revision if it can be established).
- Any change to a locked file, to the words, the templates, the layer rule or a bar is an amendment, sealed
  with `prereg-ci seal --amends` and a `seen` level. This plan was sealed with no result of either study
  seen; whoever runs it will have seen the sealed study's receipt, and the RESULT says so.

## locked files (sha256)

- `extract_reps_clean.py` `fd52834589d69975022cbb1d285acbb51e23313d39189c4d2dfed526bac44800`
- `telepathy_lib.py` `d914d0a63d7d29f105ae8e9ab2dcc52fe850ee137d368c53c5a0e0b2b4859e33`
- `run.py` `2e7bbcf0d93e8a4176403794d9fbe365b82c487cb98034724d92aa6ea068066c`
