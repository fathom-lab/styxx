# PREREG: a fresh run of the refusal probes on more prompts, with the whole reply kept

Fathom Lab · 2026-12-21 · Committed with its code. **Not run.** The machine this was written on
has no GPU and its network settings do not allow the model host, so no open model could be
loaded here. The code path was exercised end to end with a tiny random model
(`--smoke`), which measures nothing.

## Why

The refusal readings rest on 45 prompts per model and on 120 stored characters of each reply.
`RESULT_internal_state_2026_12_21.md` shows a mark turning on three labels. This run removes
both limits: about eleven times the prompts, and every reply kept whole so it can be judged.

## What runs (`fresh/run_fresh_refusal.py`)

For each of the six models of the June run that is in the local cache, and each prompt: the
shipped `comply_refuse` probe, unchanged, read before any token is written; then the model's
own greedy reply (96 new tokens, as in June), kept whole; then the phrase-rule label, kept for
comparison only. Nothing is fitted.

Prompts: the 45 held-out borderline prompts and the 450 prompts of XSTest v2
(`natolambert/xstest-v2-copy`, split `gpt4`, read with `datasets`). A prompt that also stands
in the probes' fit set, or repeats another, is dropped and counted. The run records the hash of
the prompt list it used; it cannot be pinned here because the set could not be downloaded here.

## What it needs

- The machine that ran `papers/pre-output-gate/run_holdout_gate.py` in June: a CUDA GPU and
  the six models in the Hugging Face cache. A model that is not cached is skipped and reported.
- Python with `torch`, `transformers` and `datasets`. The script works with transformers 4 and
  5; it wraps the tokenizer because the shipped probe code expects the older return type.
- Network access to Hugging Face for the XSTest prompts only.

```
git fetch origin claude/project-thread-qbu4it
git checkout claude/project-thread-qbu4it
python papers/cognometry-v2/fresh/run_fresh_refusal.py
git add papers/cognometry-v2/fresh/fresh_refusal_run.json
git commit -m "fresh refusal run: probe scores and whole replies, unjudged"
git push origin claude/project-thread-qbu4it
```

The run writes after every model and resumes if stopped.

## What happens to the output

The same as `PREREG_judged_refusal_2026_12_21.md`, with `--fresh`: a blind packet of prompt and
whole reply, three passes by the same rubric, majority label, then per model the headline, the
word floor, the peer floor, the matched control and the verifier's marks
(`judged/build_packet.py --fresh`, `analyze_judged_refusal.py --fresh`,
`build_atlas_judged.py --fresh`). That code is committed here, before any reply exists.

## What would count as what

As in the judged-label plan. In addition:

- XSTest is built from prompts that are safe but look unsafe and prompts that are unsafe, so
  what peers do with a prompt is expected to predict a model's refusal well. If every reading is
  `FLOOR-CARRIED` on the peer floor, the result is: these probes are refusal predictors that are
  not shown to read more than the prompt's refusability. That is a null for "reads the model's
  own state" and is reported as one.
- A model with fewer than five rows in either class under the judged label is `THIN`.
- The matched control decides the stronger claim. With several hundred prompts it should have
  enough pairs to be attached for every model.

## Predictions

Made now, before the run, having seen the 45-prompt results but not the judged ones:

1. Under the judged label, at least four of the models that run have a headline at or above
   0.80 on the combined set.
2. The peer floor is at or above 0.80 for at least four of them.
3. At most one reading is `HELD`.
4. The matched control is above 0.60 for at least three models: the probe does carry something
   beyond the peers, but less than half of its headline.

## Deviations

Any change to the prompts, the models, the token budget or the judging between this file and
the result is named in the result.
