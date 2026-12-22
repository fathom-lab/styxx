# AMENDMENT 2 to the fresh-run plan: the lineup at scale

Fathom Lab · 2026-12-21 · Amends `PREREG_fresh_refusal_run_2026_12_21.md` and its first
amendment. The run has still not been made, and no reply from it exists. Committed before the
lineup is run on the 45-prompt files (`PREREG_specificity_2026_12_21.md`), so nothing below was
chosen with the lineup's numbers in view. The direction of the raw 45-prompt table was already
known; that plan says so.

The run script does not change. It already stores every model's probe score for every prompt,
which is all the lineup needs.

## What is added

1. **The lineup is the fresh run's own-model test.**
   `python papers/cognometry-v2/analyze_specificity.py --fresh` scores every model's probe
   against every model's refusals on the fresh prompts, under the prompt-blind judged label, and
   runs the exact pairing test of `PREREG_specificity_2026_12_21.md`. Only models whose run
   finished (`status: ok`) take part, on the prompts all of them answered.
2. **Crowd levels inside each prompt source.** A refuse/comply pair is scored in the crowd table
   only when its two prompts come from the same source and sit in the same crowd level. On the
   fresh run the crowd is the other open models; no closed model answered these prompts.
3. **The rule.** "The lineup picks the owners" when the crowd lineup's p is at or under 0.05,
   with at least four models in it. This is one test, alongside the first amendment's test of
   the matched control, and each is reported whatever the other shows.
4. **The marks.** `build_atlas_specificity.py --fresh` attaches each reading's strangers and
   the verifier marks them under spec section 5f.

## What the fresh run still cannot show

A probe that beats every stranger may have learned its own model's habits from its fitting
labels. The control for that is a probe fitted on another model's activations against this
model's labels. It needs a fitting set per model and is not part of this run.
