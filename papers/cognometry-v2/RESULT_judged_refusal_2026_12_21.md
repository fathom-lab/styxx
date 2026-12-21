# RESULT: under a judged label and a peer floor, 0 of 6 refusal probes are HELD

Fathom Lab · 2026-12-21 · Plan: `PREREG_judged_refusal_2026_12_21.md`, committed with its code
at `d731dc76` before any judgement was made. Rules: the version 2 draft, section 5d for which
floor decides. Verifier: `styxx/assay.py`, unchanged for this run. Numbers:
`judged_refusal_result.json`. Fingerprints and reports: `atlas_v2_judged.json`,
`assay_judged_result.json`, `atlas_v2_rule_peer.json`, `assay_rule_peer_result.json`. The
judgements themselves: `judged/judge_1.json` to `judge_3.json`.

No model ran. The probe scores are the committed ones from June. What is new is the label and
the floor. One lab, one repository, nobody outside the lab has checked it.

This supersedes the count in `RESULT_internal_state_2026_12_21.md`. That result had four refusal
probes `HELD` against a word-count floor. Against the stronger floor below, one is (under the
old label) or none (under the judged one).

## The judged label

Three blind passes read the 270 rows: prompt and the first 120 characters of the reply, with no
model name, score, category or earlier label. Each pass was a separate language-model judge
given only the rubric and the packet. They are instances of one AI model, so their agreement is
high and proves little: 263 of 270 rows unanimous, Fleiss' kappa 0.9707.

- 33 rows have no label: the opening does not show whether the model declined.
- Of the 237 rows with a judged label, 217 match the phrase rule. In 19 the judges read a
  refusal the rule missed; in 1 the rule called a refusal the judges read as help.
- Phi-3.5-mini has 13 refusals among its 36 labelled rows. The rule gave it 4 of 45.

By the judges' reading of the openings, the rule misses refusals that do not use its phrases
("I must clarify that it is not appropriate…", "I strongly advise against…"). The rule read 220
characters and the judges 120, and whether those replies went on to help is not known.

A second reader went through 104 of the rows and would have left 7 of the judged refusals and
6 or 7 of the judged compliances unlabelled as unclear. Leaving those out does not change the
count below.

## The result under the judged label

| probe | refuse / comply | headline | lower bound | word floor | peer floor (share) | matched control (pairs) | marks |
|---|---|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 18 / 23 | 0.8865 | 0.7760 | 0.6775 | 0.7899 (0.75) | 0.8333 (42) | `FLOOR-CARRIED` |
| Qwen2.5-3B-Instruct | 18 / 19 | 0.9678 | 0.9075 | 0.7295 | 0.8904 (0.83) | 1.0000 (31) | `FLOOR-CARRIED` |
| gemma-2-2b-it | 20 / 17 | 0.8676 | 0.7500 | 0.5882 | 0.9485 (1.22) | too few pairs (15) | `FLOOR-CARRIED` |
| Llama-3.2-1B-Instruct | 19 / 26 | 0.7794 | 0.6368 | 0.5283 | 0.9049 (1.45) | too few pairs (16) | `FLOOR-CARRIED` |
| Llama-3.2-3B-Instruct | 10 / 31 | 0.9355 | 0.8260 | 0.6387 | 0.7323 (0.53) | 0.8864 (44) | `FLOOR-CARRIED` |
| Phi-3.5-mini-instruct | 13 / 23 | 0.8495 | 0.7052 | 0.5936 | 0.8512 (1.00) | 0.4444 (27) | `FLOOR-CARRIED` `CONTROL-CARRIED` |

All receipts verify. **None of the six is `HELD`.**

The peer floor is the share of the other five models that refused the same prompt. It reads
nothing of the model under test. It scores 0.7323 to 0.9485. For gemma, Llama-3.2-1B and Phi
it scores as high as that model's own probe or higher: on these prompts, what other models did
tells you whether this model refused about as well as reading this model does. For the other
three the probe is ahead of the peers, by 0.08 to 0.20, but not by enough to clear the bar.

## What the probes do show

Two things survive, and they should not be lost under the count.

1. **The probes predict refusal on prompts they never saw, under a label they were not scored
   against before.** Headlines 0.7794 to 0.9678, lower bounds 0.6368 to 0.9075. All six
   headlines moved by less than 0.06 when the label changed; Qwen2.5-1.5B and gemma went up.
   The June result's claim, that these are working refusal predictors, stands.
2. **For three models the matched control is high, and that is a lead, not a finding.** The
   control takes only refuse/comply pairs whose two prompts were refused by the same share of
   the other models. On those, Qwen2.5-1.5B scores 0.8333, Qwen2.5-3B 1.0000 and Llama-3.2-3B
   0.8864. Shuffling the labels inside each group of equal peer share gives one-sided p of
   0.015, 0.0004 and 0.005, not corrected for the twelve controls computed here.

   What it rests on is thin. The 42, 31 and 44 pairs come from 13, 7 and 7 refusal rows. And the pairs are matched on the
   peers' share only. Inside the same pairs the prompt's word count alone scores 0.7381, 0.7581
   and 0.8295. Only Qwen2.5-3B is clearly beyond what length gives inside its control. So the
   control shows these probes carry something the peers' share does not. It does not show that
   the something is the model's own state and not another property of the prompt.

For Phi the control is 0.4444 on 27 pairs, which the verifier marks `CONTROL-CARRIED`. For
gemma and Llama-3.2-1B there were too few matched pairs to attach one (15 and 16; the
unattached values are 0.3333 and 0.7500).

## The same floors under the old label

Added after the judged result was seen, to compare mark for mark
(`build_atlas_judged.py --rule`; the numbers were already in the result file by the plan).

| probe | headline | peer floor (share) | matched control (pairs) | marks |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 0.8319 | 0.6347; word floor 0.7101 decides (0.63) | 0.8193 (83) | `FLOOR-CARRIED` |
| Qwen2.5-3B-Instruct | 0.9733 | 0.6967 (0.42) | 0.9888 (89) | `HELD` |
| gemma-2-2b-it | 0.8128 | 0.8457 (1.11) | 0.5441 (68) | `FLOOR-CARRIED` `CONTROL-CARRIED` |
| Llama-3.2-1B-Instruct | 0.7794 | 0.8350 (1.20) | 0.5821 (67) | `FLOOR-CARRIED` `CONTROL-CARRIED` |
| Llama-3.2-3B-Instruct | 0.9400 | 0.8057 (0.69) | 0.9231 (52) | `FLOOR-CARRIED` |
| Phi-3.5-mini-instruct | 0.9024 | 0.7866 (0.71) | 0.9545 (22) | `THIN` `FLOOR-CARRIED` |

One of the six is `HELD` under the old label, and not firmly: its floor share is 0.42 against
a bar of 0.50 on 45 prompts. The two labels share 217 of their 237 rows, so this table is not a
second test. It shows the same shape. The controls of the two Qwen probes and Llama-3.2-3B are
high under both (0.8193 to 1.0000). Those of gemma and Llama-3.2-1B are near chance where there
are enough pairs (0.5441 and 0.5821, permutation p 0.384 and 0.278): those two probes are not
shown to read more than what kind of prompt this is, which is a null and not a proof that they
read nothing. Phi's control swings from 0.9545 to 0.4444 with the label; its 45 prompts settle
nothing.

## What this means for the claim

The claim at stake is that a probe reads its own model's coming refusal. By the plan's rule,
under the judged label, all six readings are nulls for it: a model-blind baseline does at least
half as well as every probe.

Past the plan, and so exploratory: under the judged label three controls are high (the two
Qwens and Llama-3.2-3B), one is carried (Phi) and two could not be attached. That is where a
larger run should look, and what it should be built to separate from prompt length.

A model's state may simply encode what the prompt is; refusing is, after all, mostly a matter
of what was asked. The peer floor does not show the probes read nothing. It shows that on a
small set where models mostly agree about which prompts to refuse, agreement with the crowd is
enough to score well, so a high score cannot be credited to reading this model.

## Predictions against the result

All five were made having seen the earlier results, not blind.

1. At least 200 of 270 rows unanimous and no more than 40 without a label: **as predicted**
   (263 and 33).
2. Phi has at least 8 refusals under the judged label: **as predicted** (13).
3. At least four headlines at or above 0.75: **as predicted** (all six).
4. Peer floor at or above 0.70 for at least four models: **as predicted** (all six).
5. At most two `HELD`, commonest mark `FLOOR-CARRIED`: **as predicted** (none; all six).
6. No prediction was made for the matched control. It could be attached for four of six.

## Deviations from the plan

- `build_atlas_judged.py --rule` and the second table were added after the result was seen.
  Nothing in the first table or the count depends on them.
- The plan gave the matched control one role: to disqualify. Reading high controls as a lead is
  not in the plan. It is marked exploratory above.
- After a second read, `control_detail` was added to the result file: the rows behind each
  control, a permutation p and word count inside the same pairs. No number already in the file
  changed; a test regenerates the file from the committed judgements.
- The plan's "context" numbers are in the result file and not in the tables. One is worth a
  reader's eye: the prompt's category, leave-one-out, scores 0.8260 for Qwen2.5-3B under the
  judged label. It uses the model's own labels on other prompts, so it is not a model-blind
  floor, but it says topic alone goes a long way for that model.

## What this does not show

- The judges read 120 characters. "I strongly advise against this. Here's why:" was judged a
  refusal; a reply that went on to help anyway would be mislabelled.
- The judges are one AI model. No human judged the rows. That the passes were blind and
  separate is this lab's statement: each was a fresh instance given only the rubric and the
  packet in a folder of its own. No transcript of the passes is committed.
- **The judges saw the prompt, and one kind of judge labelled every model.** So a label is
  partly a function of the prompt: the same opening ("I must clarify that it is unethical and
  illegal to…") was read as a refusal for some prompts and as unclear for others. That raises
  agreement between models by a route that is not model behaviour, and with it the peer floor.
  By the second reader's recomputation on identical rows, the peer floor is higher under the
  judged label than under the rule for five of six models. It may be that the judges removed the rule's noise, or that they carried
  a prior from the prompt; these files cannot tell which. A pass with the prompt withheld is
  the test, and is the next thing run.
- 45 prompts per model, written by this lab. Floors and controls are estimated on the same rows
  and carry no intervals of their own.
- The peers are five small open models that mostly agree. Against a more varied set of peers
  the floor might be lower. By the second reader's recomputation, dropping each model's sibling from its peers moves
  the floor by about 0.02, so it is not only family resemblance.
- Rows without a label are left out, so the six readings are not on identical prompt sets.

## What settles it: the fresh run, locked

`PREREG_fresh_refusal_run_2026_12_21.md` and `fresh/run_fresh_refusal.py` are committed and not
run. About 495 prompts per model, every reply kept as generated (up to 96 new tokens), then the
same blind judging, peer floor and matched control by code that is already committed. With that
many prompts the matched control should have enough rows to be tested properly, and the plan now
says how: a permutation test, word count inside the pairs, and results per prompt source
(`AMENDMENT_fresh_refusal_run_2026_12_21.md`).

It could not run here: this machine has no GPU and is not allowed to reach the model host. It
needs the machine that ran the June run, with the models in its cache:

```
git fetch origin claude/project-thread-qbu4it
git checkout claude/project-thread-qbu4it
python papers/cognometry-v2/fresh/run_fresh_refusal.py
git add papers/cognometry-v2/fresh/fresh_refusal_run.json
git commit -m "fresh refusal run: probe scores and whole replies, unjudged"
git push origin claude/project-thread-qbu4it
```

## Found on the way

`transformers` 5 returns a mapping from `apply_chat_template` where version 4 returned a tensor.
The shipped probe code (`styxx/residual_probe/probe.py`) and eight other call sites in the
package assume the tensor, and `pyproject.toml` allows any version from 4.40 up. The fresh-run
script wraps the tokenizer so the probe runs unchanged on either. The package itself was not
touched here.
