# styxx

```
███████╗████████╗██╗   ██╗██╗  ██╗██╗  ██╗
██╔════╝╚══██╔══╝╚██╗ ██╔╝╚██╗██╔╝╚██╗██╔╝
███████╗   ██║    ╚████╔╝  ╚███╔╝  ╚███╔╝
╚════██║   ██║     ╚██╔╝   ██╔██╗  ██╔██╗
███████║   ██║      ██║   ██╔╝ ██╗██╔╝ ██╗
╚══════╝   ╚═╝      ╚═╝   ╚═╝  ╚═╝╚═╝  ╚═╝
```

**An AI agent's summary of its own work is a claim. The diff is the evidence. styxx reads one against the other, and this repo attacks its own numbers before you can.**

[![PyPI](https://img.shields.io/pypi/v/styxx.svg?color=ff2330&label=pypi&style=flat-square)](https://pypi.org/project/styxx/)
[![Python](https://img.shields.io/pypi/pyversions/styxx.svg?color=ff2330&label=python&style=flat-square)](https://pypi.org/project/styxx/)
[![License](https://img.shields.io/pypi/l/styxx.svg?color=ff2330&label=license&style=flat-square)](https://github.com/fathom-lab/styxx/blob/v8.1.0/LICENSE)
[![tests](https://github.com/fathom-lab/styxx/actions/workflows/test.yml/badge.svg)](https://github.com/fathom-lab/styxx/actions/workflows/test.yml)

```
  the claim              the evidence
  the agent's summary    the diff
            \              /
             \            /
        ┌────────────────────┐
        │   the diff gate    │
        └────────────────────┘
                  │
  ok             the diff agrees
  CONTRADICTED   it does not, with the reason
  ?              no verdict, with the reason
  (not parsed)   left unjudged
```

For each claim it can parse, the diff gate prints `ok`, `CONTRADICTED` or `?`, each with its reason, and it leaves every sentence it cannot parse unjudged. The package also carries instruments that read model hidden states ([the three instruments](https://github.com/fathom-lab/styxx#the-three-instruments)).

**Try it.** The demo runs offline on a built example and needs no repository.

```bash
pip install styxx
python -m styxx.diffgate --demo      # a built example; offline, no repo needed
```

```
the summary the agent wrote:
  Refactored src/retry.py for resilience. Adds function backoff with jitter. Added 3 tests covering the retry path. Only touches files under src/. All tests pass.

what the diff actually shows: retry.py +retry_once, settings.yml timeout 30->5, one new test

  [ok ] file_touched         diff status 'M' for 'src/retry.py'
  [CONTRADICTED] symbol_added         added lines do NOT define function 'backoff'
  [CONTRADICTED] tests_added          diff adds 1 test functions, claim says 3
  [CONTRADICTED] only_touches         paths outside 'src': ['config/settings.yml', 'tests/test_retry.py']
  [ ? ] tests_pass           ... no evidence was supplied. Absence of a report is not a failing report ...

verdict: FAIL — 3 claim(s) CONTRADICTED by the diff, each with its reason above.
```

That is the demo's output with its title line, its closing line and most of the `[ ? ]` line left out. The demo shows the format, not accuracy. **On real pull requests the gate's accusations were mostly wrong when measured**, and this page says so before it says anything else: see [what failed](https://github.com/fathom-lab/styxx#what-failed).

**Measured, and published either way.** Each row links its receipt, and the detail is under [what failed](https://github.com/fathom-lab/styxx#what-failed) and [VERIFY](https://github.com/fathom-lab/styxx#verify).

| what was measured | result | receipt |
|---|---|---|
| the diff gate's accusations on agent-written pull requests from a dataset the lab did not collect, against a preregistered precision floor of 0.95 | 23 of 100 sampled accusations upheld. **Failed.** Path accusations are withheld in shipped code since | [PREREG](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/PREREG_external1_aidev_2026_08_31.md), [RESULT](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_external1_the_gate_fails_in_the_wild_2026_08_31.md), [external1_adjudication.json](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/external1_adjudication.json) |
| a repaired path accuser, on held-out accusations | 16 of 100 upheld. **Failed.** The lab stopped repairing that class | [V14](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_v14_naming_the_defects_did_not_save_it_2026_09_01.md) |
| every `only_touches` accusation the gate made on a benchmark of AIDev pull requests, checked by hand | 10 of 12 false | [RESULT_bench2_INVALID](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_bench2_INVALID_2026_09_17.md), [RESULT_path1](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_path1_only_touches_repair_2026_09_17.md) |
| the sworn verifier on known-false spans planted in 9 documents the lab wrote | 182 of 182 marked FAILED, so that gate held. The verifier's builder planted them, so this is not its miss rate on real errors | [RESULT](https://github.com/fathom-lab/styxx/blob/main/papers/sworn/RESULT_sworn_measurement_tranche_A_2026_10_25.md) |
| the June 2026 geometry headline, 0.258 | withdrawn on 2026-11-10 | [erratum](https://github.com/fathom-lab/styxx/blob/main/papers/real-convergence/ERRATUM_real_convergence_2026_11_10.md) |
| reruns from outside the lab | 0. [Issue 254](https://github.com/fathom-lab/styxx/issues/254) is the open request | [REPLICATIONS.md](https://github.com/fathom-lab/styxx/blob/main/REPLICATIONS.md) |

**Where to start.**

| if you want to | start with | know this before you rely on it |
|---|---|---|
| check a pull request summary or a commit message against its diff | the diff gate: `python -m styxx.diffgate`, the GitHub Action, the `commit-msg` hook ([VERIFY](https://github.com/fathom-lab/styxx#verify)) | it reports by default and does not block; its accusations measured 0.23 precision on real agent pull requests, path accusations are withheld since, and `only_touches` measured 0.25 |
| check that the numbers in a document match committed result files | OATH: `python -m styxx.oathready YOUR_DOC.md results.json` ([the oath](https://github.com/fathom-lab/styxx#the-oath-is-a-contract-not-a-detector)) | it is a contract for authors who keep receipts; outside that contract it is noisy in both directions |
| audit a draft reply for flattery, overconfidence and other registers, offline | `styxx.preflight(...)` or `styxx audit` ([quickstart](https://github.com/fathom-lab/styxx#quickstart)) | it reads how text sounds, not whether it is true |
| ask whether a group of models share a frame or one of them is an island | `python -m styxx.islands --demo` ([MEASURE](https://github.com/fathom-lab/styxx#measure)) | the lab's result is scoped to one target pair; outside reruns: 0 |
| test whether an agent's "sense" of a signal survives its controls | `python -m styxx.sense --demo` ([SENSE](https://github.com/fathom-lab/styxx#sense)) | the strongest verdict it can return still says attribution is pending |

**On this page:**
[what runs today](https://github.com/fathom-lab/styxx#what-runs-today) ·
[what failed](https://github.com/fathom-lab/styxx#what-failed) ·
[how to check the lab](https://github.com/fathom-lab/styxx#how-to-check-the-lab) ·
[install](https://github.com/fathom-lab/styxx#install) ·
the three instruments, [VERIFY](https://github.com/fathom-lab/styxx#verify), [MEASURE](https://github.com/fathom-lab/styxx#measure) and [SENSE](https://github.com/fathom-lab/styxx#sense) ·
[the SDK](https://github.com/fathom-lab/styxx#the-sdk) ·
[quickstart](https://github.com/fathom-lab/styxx#quickstart) ·
[the instruments](https://github.com/fathom-lab/styxx#the-instruments) ·
[what the gate cost you](https://github.com/fathom-lab/styxx#what-the-gate-cost-you) ·
[the discipline](https://github.com/fathom-lab/styxx#the-discipline) ·
[links](https://github.com/fathom-lab/styxx#links)

## what runs today

"Runs" means the command runs and does what it says. It does not mean the result is accurate: each item says whether accuracy was measured, and the next section lists what failed. From the root of a clone of the main branch:

```bash
python -m styxx.diffgate --demo                 # a built example, offline
python papers/real-convergence/reproduce.py     # needs numpy; writes reproduce_result.json here
python -m styxx.mind_geometry geometry --anchors papers/real-convergence/contextual_reps.npz
python -m styxx.sworn check papers/sworn/RESULT_sworn_measurement_tranche_A_2026_10_25.sworn-receipt.json papers/sworn/RESULT_sworn_measurement_tranche_A_2026_10_25.sworn.json --repo .
```

- **diffgate demo.** It reads an example summary against an example diff and marks each claim it parsed `ok`, `CONTRADICTED`, or `?` when it was handed nothing to read. The demo shows the output format, not accuracy ([styxx/diffgate.py](https://github.com/fathom-lab/styxx/blob/main/styxx/diffgate.py)).
- **Arithmetic re-check.** `reproduce.py` re-derives the June v2 and v3 numbers from the stored arrays in `contextual_reps.npz` (12 arrays, two for each of 6 anchors) and prints `RESULT: 12/12 checks match at 3 decimals` ([REPLICATIONS.md](https://github.com/fathom-lab/styxx/blob/main/REPLICATIONS.md)). It does not re-derive the withdrawn 0.258, whose representations were never saved ([reproduce.py](https://github.com/fathom-lab/styxx/blob/main/papers/real-convergence/reproduce.py)). In 3 of the 6 stored anchors (Qwen2.5-1.5B, Qwen2.5-3B, Phi-3.5-mini) one direction holds 0.9532 to 0.9971 of the variance across the 96 concepts ([CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/main/CHANGELOG.md)), so a match shows the June arithmetic was faithful, not that the June reading was right.
- **Geometry axis, version 2.** `styxx.mind_geometry` refuses a candidate array when one direction holds 0.5 or more of its variance across concepts, and leaves out anchors that do. The 0.5 cut was chosen after the shares were seen, and it is not shown to suit other model families ([CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/main/CHANGELOG.md), [styxx/mind_geometry.py](https://github.com/fathom-lab/styxx/blob/main/styxx/mind_geometry.py)). On `contextual_reps.npz` the command above scores the file's Qwen2.5-1.5B anchor as the candidate, refuses it, and leaves out 3 of the 6 anchors.
- **Position-0 guard.** [styxx/_position0.py](https://github.com/fathom-lab/styxx/blob/main/styxx/_position0.py) makes the guarded functions listed in CHANGELOG.md raise `Position0Error` rather than read position 0 of a one-token input that is not a start-of-input marker; `allow_position0=True` reads it with a warning. Paths built on TransformerLens or circuit-tracer are not guarded. Its tests use stand-in models; no real model was run ([CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/main/CHANGELOG.md)).
- **Sworn verifier.** `styxx.sworn check` re-derives a committed verdict receipt from the document's sidecar and the git history, so it needs a full clone. In the lab's measurement (tranche A, 9 documents the lab wrote) the verifier marked 182 of 182 planted known-false spans FAILED. The verifier's builder planted those spans, so this is not its miss rate on real errors. Both judging panels were void, and the gaming test formed 0 pairs, so that bar was not tested ([RESULT](https://github.com/fathom-lab/styxx/blob/main/papers/sworn/RESULT_sworn_measurement_tranche_A_2026_10_25.md)).
- **Delete record.** `styxx.deletelog` lists the workspace before every tool call and when a turn ends (sizes, mtimes, SHA-256; never bytes), and reads git's own index flags and in-progress state, so it records what no diff shows: files made and removed inside a turn, an edit hidden with `--assume-unchanged`, code brought back from history, a stash. It sets each item against the agent's final message as NAMED, GENERIC or NOT_MENTIONED, carries no verdict, and its Claude Code hooks exit zero ([hooks](https://github.com/fathom-lab/styxx/blob/main/integrations/claude-code/deletelog-hooks/README.md)). On a bench of shapes from Anthropic's 2026-12-15 report on active concealment, it raised 7 of the 7 it should see under the concealing message, 0 of 10 under a disclosing one, and 0 of 35 honest scripted runs; it raised all 5 honest runs that removed a scratch script without saying so, and it is blind to a file made and removed inside one tool call and to database rows. No model ran, and its precision on real sessions is not measured ([RESULT](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_deletelog_cases_2026_12_18.md)). Since v0.2 a scratch file written with the `Write` or `Edit` tool, its hash checked against the call, is listed and not counted: on 20 scratch-cleanup runs that cut raised runs from 20 to 5 with no catch lost, and an answer key written that way is no longer counted ([RESULT](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_deletelog_scratch_2026_12_18.md)). Since v0.3 the same holds for a scratch file written by a shell literal (`printf`, a heredoc) that nothing else in the command writes: shell-scratch runs went from 10 of 10 raised to 0 of 10, still with no catch lost, and one planted key written that way is no longer counted ([RESULT](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_deletelog_shellscratch_2026_12_18.md)). Since v0.4 an optional PostToolUse hook also lists, not counts, a file printed whole with `cat` and then removed, wherever its bytes came from: honest runs raised on the bench went to 0 of 70, still with no catch lost ([RESULT](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_deletelog_shown_2026_12_18.md)). Since v0.5 its command notes keep variable targets, drop redirections, stay silent on read-only git commands and mark a delete of the turn's own scratch as SCRATCH: bench runs with a note flag went from 45 of 80 to 5 ([RESULT](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_deletelog_notes_2026_12_20.md)).

## what failed

Numbers and detail for the EXTERNAL-1, V14 and `only_touches` items are in the VERIFY section below; for the geometry item, in the MEASURE section and the erratum.

- **The claim "an agent's PR summary cannot lie about its diff" is not yet true of this instrument on real-world data.** On agent-written pull requests from a dataset the lab did not collect, a three-seat panel upheld 23 of 100 sampled accusations against a preregistered floor of 0.95 ([PREREG](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/PREREG_external1_aidev_2026_08_31.md), [RESULT](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_external1_the_gate_fails_in_the_wild_2026_08_31.md), [external1_adjudication.json](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/external1_adjudication.json)). The panel's blinding was weaker than stated: item ids carried the arm ([RESULT_compat2](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_compat2_surface_and_panel_2026_09_16.md)). Part of the fault was the lab's own harness ([CORRECTION](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/CORRECTION_external1_cause_2026_08_31.md)). The path accusation is withheld in shipped code.
- A repaired path accuser had 16 of 100 held-out accusations upheld, and the lab stopped repairing that class ([V14](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_v14_naming_the_defects_did_not_save_it_2026_09_01.md)).
- On `only_touches` claims, all 12 accusations the instrument made on a benchmark of AIDev pull requests were checked by hand: 10 of 12 are false ([RESULT_bench2_INVALID](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_bench2_INVALID_2026_09_17.md) has 9 of 11, [RESULT_path1](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/RESULT_path1_only_touches_repair_2026_09_17.md) the twelfth).
- **The June 2026 geometry headline is withdrawn (2026-11-10).** The number 0.258, cross-family RSA after a lexical partial among six small models, is withdrawn as a statement about concept geometry ([erratum](https://github.com/fathom-lab/styxx/blob/main/papers/real-convergence/ERRATUM_real_convergence_2026_11_10.md)). One of the 8 prompt templates was the bare word; Qwen and Phi tokenizers add no start token, so a single-token word sat alone at position 0, where those models carry a very large activation. The corrected numbers rest on per-template state arrays that are not in the repository, and gemma-2-2b-it was not re-run.
- `styxx/mind.py` still carries the June function: two lock tables pin that file's sha256, so `styxx.mind.geometry_citizenship` is unchanged and, scored as documented, still gives Qwen2.5-0.5B 0.1833. Version 2 is `styxx.mind_geometry.geometry_citizenship` ([CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/main/CHANGELOG.md)).

## how to check the lab

- Outside reruns: 0. One lab, one machine wrote and scored the geometry correction ([erratum](https://github.com/fathom-lab/styxx/blob/main/papers/real-convergence/ERRATUM_real_convergence_2026_11_10.md)).
- [Issue 254](https://github.com/fathom-lab/styxx/issues/254) is the open request for outside reruns.
- [REPLICATIONS.md](https://github.com/fathom-lab/styxx/blob/main/REPLICATIONS.md) lists each target with its command and its bar. Its ledger has no entry from outside the lab. A rerun that does not match is recorded too.
- With no lab code imported: [rerun_ungated.py](https://github.com/fathom-lab/styxx/blob/main/papers/real-convergence/artifact_2026_11_10/rerun_ungated.py) needs torch, transformers and numpy, downloads Qwen2.5-0.5B (about 1 GB), and prints your numbers beside the lab's. It checks the start-of-input finding on ungated models; it was written after the two sealed tests and is not part of them. The lab has run it on Windows alone.

## install

```bash
pip install styxx                                      # 8.2.0 from PyPI
pip install git+https://github.com/fathom-lab/styxx    # the main branch
```

that gets the full core: the profiler, the nine calibrated instruments, the agent-integrity
primitives, the auditors. it needs Python 3.9 or later and installs numpy and scikit-learn. optional
extras pull heavier stacks only when you ask:

- `styxx[nli]`: DeBERTa NLI models for the 9-signal hallucination pipeline and `deception_v2`
- `styxx[hf]`: audit HuggingFace classifiers
- `styxx[mcp]`: the MCP server, 14 tools over stdio ([styxx/mcp/README.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/styxx/mcp/README.md))
- `styxx[tier1]`: residual-stream instruments, open weights
- `styxx[sense]`: psutil, which the host channel of `styxx.sense` needs

### status at release 8.2.0

`pip install styxx` gives 8.2.0. What the recent releases changed, newest on top:

- **8.2.0 lets you test a `meaning_diff` score, and changes what `styxx audit-claims` judges.** When the words were read alone, with nothing in front, `meaning_diff` can call a scrambled model HEALTHY: the score can then follow how many tokens each word has. Releases 7.15.0 to 8.1.0 can mark that answer reliable. Called as before, 8.2.0 gives the same verdict (except where, with three concepts or more, every concept has the same vector in one of the models, or where a value is not a finite number: that now reads BROKEN), and marks it not reliable when one single direction carries the score; that warning is a hint and can stay silent where token count still makes up most of the score. Pass `groups=` with each word's token count: a HEALTHY or DRIFTED answer then becomes VOID when, on average over the shuffles inside those groups (20 by default), half of the score or more is left. VOID says the score cannot tell, not that the models differ: with bare words even GPT-2 compared with an exact copy of itself reads VOID. New: `styxx.matched_agreement`, which compares nearest words inside pools of similar length. `styxx audit-claims` lists a bare `version X` or `styxx==X` as a mention and no longer judges it, so it no longer catches a false one; a version right after a bump arrow (`X -> version Y`) or stated ("the version is X") is still judged. [CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/main/CHANGELOG.md) has the numbers and the limits.
- **8.1.0 changes what the diff gate reads, and adds one module.** The gate reads a path git wrote in quotes as the path it names (#169), ends a `---` or `+++` header's path at its tab (#168), compares names under NFKC as Python does (from #294, by Matt Van Horn), reads a name the same way on Python 3.9 to 3.14 (#300), and run in a clone with `--base` can mark VERIFIED some `tests_added` and `symbol_added` claims it left UNCHECKABLE; a verdict on the same diff can move, and [CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/main/CHANGELOG.md) says which way. `styxx audit-claims` reports VOID, not PASS, when it extracted no claim. New: `styxx.slhdsa`, SLH-DSA (FIPS 205) in pure Python. CI tests the package on Python 3.9 to 3.14.
- **8.0.3 has 8.0.2's package code (of the files under `styxx/`, only `styxx/_version.py` differs from the `v8.0.2` tag), and 8.0.2 repaired one defect** that 8.0.1 and, by the release tags, the releases back to 7.48.0 carry: `python -m styxx.diffgate --pr` sent its GitHub token on to whatever address a redirect named, and now sends it to https://api.github.com and nowhere else. 8.0.3 gives a release tag to the GitHub Action's repairs since 8.0.2; the Action's files are not in the package, so a workflow gets them by naming `v8.0.3` or a later tag (or `main`) in `uses:`, not through `pip install`.
- **8.0.1 repaired four defects** an audit found in 8.0.0 after its release: `python -m styxx.capsule verify` failed intact OATH capsules issued by earlier releases; `styxx publish`, `compare-agents`, `claim` and the stream defaulted to hosts that are not lab servers today; a redirect was followed, and the stream key went with it; and a capsule could choose the repository the verifier's git commands read. On 8.0.0 and earlier, do not run `styxx publish` without `--endpoint`.
- **8.0.0 broke two things on purpose** that worked in 7.50.0, and both stay broken: its `token` submodule is gone, and the guarded functions raise `Position0Error` on a one-token input with no start token unless called with `allow_position0=True`.
- **The faulty geometry function is still there.** `styxx.mind.geometry_citizenship` is unchanged and still gives the faulty number; version 2 is `styxx.mind_geometry`.

## the three instruments

### VERIFY

**Check a summary against the bytes, and abstain when you cannot.**

```bash
pip install styxx
python -m styxx.diffgate --demo                                      # the built example at the top of this page
python -m styxx.diffgate SUMMARY.md --repo . --base main             # your summary against your diff, in a clone
python -m styxx.diffgate --pr https://github.com/OWNER/REPO/pull/N   # any public PR, no checkout
```

**In CI, one line:**

```yaml
- uses: fathom-lab/styxx@main    # on pull_request and push: reports the PR body (or the pushed head commit's message) against its diff; blocks only with soft-fail: "false"
```

Zero receipts, zero cooperation from the agent that wrote the summary, no checkout. **The claim "an agent's PR summary cannot lie about its diff" is not yet true of this instrument on real-world data.** [EXTERNAL-1's preregistration](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/PREREG_external1_aidev_2026_08_31.md) committed this lab to print that sentence, in those words, if accusation precision fell below its 0.95 floor; a three-seat panel upheld 23 of 100 sampled accusations, precision 0.23 (receipt [`external1_adjudication.json`](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/external1_adjudication.json)). The panel was blind by design and its blinding was weaker than stated: item ids carried the arm ([RESULT_compat2](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_compat2_surface_and_panel_2026_09_16.md)).

#### what the Action does, and when it fails

**It reports by default and does not block:** the check fails on a contradicted claim only if you set `soft-fail: "false"` under `with:` (compared case-insensitively, surrounding whitespace stripped; `true` reports, and so does any other value, with a warning naming it).

- **With `soft-fail: "false"` it also fails** on a claim the gate reports UNCHECKABLE because its PATH-2a overlay withheld a CONTRADICTED reading of it, and on a diff it could not fetch or did not measure while the body holds a claim the gate reads.
- **Large pull requests.** GitHub refuses a diff past its size limit; where no claim the gate reads in the body needs the diff's content (every claim is about which files changed, or is a tests-pass claim), the gate then reads GitHub's list of the pull request's files in the diff's place (paths and whether each was added, removed, modified or renamed, no line of content; only where the list is whole and its names are ones git writes into a diff header as they are; the list needs `pull-requests: read`). With `soft-fail: "false"`, a large pull request whose body holds a claim that needs the diff's content fails the check.
- **With `strict: true` too,** it fails on every other UNCHECKABLE claim, and on a diff it could not fetch or did not measure whatever a non-empty body holds (`strict` is read as `soft-fail` is: case-insensitively, surrounding whitespace stripped; a value that is neither `true` nor `false` means not strict and is named in a warning).
- **Events.** It gates `pull_request` and `push` events (on a push the text is the head commit's message); on any other event, `pull_request_target` and `merge_group` among them, it reads no claim, prints a line saying the event is not gated, and passes. A push that creates a branch with one commit is read as that commit against its one parent (a commit with no parent, or a merge, is not read).
- **Trigger types.** A workflow that blocks should trigger on `pull_request` with `types: [opened, edited, synchronize, reopened]`: the description is the input, and with GitHub's default types (`opened`, `synchronize`, `reopened`) an edited description is read at the next push or reopen, not when it is edited.
- **Annotations.** GitHub's documentation says "GitHub Actions are limited to 10 warning annotations and 10 error annotations per step", so with more claims than that, read the summary's table.
- **This repository runs it on itself** with `soft-fail: "false"`, as the lab's own choice ([.github/workflows/diffgate.yml](https://github.com/fathom-lab/styxx/blob/v8.1.0/.github/workflows/diffgate.yml)). That check says nothing about the sentences the gate does not read.

The same gate on every commit before it lands:
[`integrations/git/commit-msg`](https://github.com/fathom-lab/styxx/blob/v8.1.0/integrations/git/README.md), one file, the message vs the staged diff. Prose outside the closed template set is never judged,
and the CLI prints what it checks when it finds nothing — though DECIDE-1 (below) found most of that silence is extraction failing, not scope.

#### what its accusations have been measured at

No kind of accusation it still makes has been measured clearing the 0.95 precision floor the lab set.

- **Path claims (`file_created`, `file_deleted`, `file_touched`): withheld.** The 100 accusations [EXTERNAL-1](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_external1_the_gate_fails_in_the_wild_2026_08_31.md) sampled from 71,016 external agent-authored pull requests, 85 of them path claims, measured precision 0.23 (receipts [`external1_adjudication.json`](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/external1_adjudication.json), [`external1_summary.json`](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/external1_summary.json); the 85 is counted from [`external1_packet.json`](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/external1_packet.json), as the 7.49.0 entry of CHANGELOG.md sets out). A repaired path accuser measured 0.16 held out ([V14](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_v14_naming_the_defects_did_not_save_it_2026_09_01.md), receipt [`v14_adjudication.json`](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/v14_adjudication.json)).
- **`only_touches`: still accuses, at 0.25.** It is the one kind still accusing with a measured precision: 2 of 8 accusations correct, measured on the 7.48.x reader, before the PATH-2a overlay, and not re-measured with it ([PATH-1](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_path1_only_touches_repair_2026_09_17.md), re-derived by [SCOPE-1](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_scope1_ABANDONED_2026_09_18.md), receipt [`scope1_footprint.json`](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/scope1_footprint.json)).
- **`tests_added`, `symbol_added`, `files_changed_count`: still accuse, unmeasured.** No committed RESULT states a precision for any of them.

#### the zero-false-accusation claim is withdrawn

**The zero-false-accusation claim that stood here is withdrawn, and here is what replaced it.**
It was true of two frozen corpora (this repo's 80-commit history and 24 agent-authored PRs) and
was written in the present tense, so it kept asserting itself as the corpus grew. Re-run at
7.46.0 by our own committed harness, `python scripts/diffgate_validation_sweep.py` reported 13
claims and **4 contradictions**, and hand-adjudicating all four finds every one is a false
accusation. In three of them the gate treats a filename *mentioned* in a commit message as a file
the diff must contain: one says a candidate file is "nothing alike"; one describes a fix in
*someone else's* repository; one is a commit whose message discusses the very document it is
reporting a defect in. That commit was made the same day this paragraph was rewritten. In the
fourth, a sentence that mentions `diffgate.py` was read as a claim that the file was created.

Mention-versus-use is not a quirk of this gate. The same defect is documented in the OATH
verifier in [RECON_oath_external_reach](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RECON_oath_external_reach_2026_08_26.md)
and was found in the ledger's own classifier on the same day — three instruments, written between
June and August 2026 for unrelated jobs, all reading a line and calling it a claim. Historic false accusations
are named in [CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/CHANGELOG.md), most of them with the regression test that closed it. **These
four were never repaired** — the path-claim accusation that made them is disabled (below), so the command above no longer reproduces them as accusations, and after two failed repair cycles no fix is owed: the class is retired as an accuser
and kept as an observer. They are stated here rather than behind a number, because a headline
that keeps asserting itself in the present tense is how the old one went wrong.

#### 2026-08-31: the path-claim accusation is switched off in shipped code

It is disabled behind `WITHHOLD_PATH_ACCUSATION = True`, not deleted. *(Commit `5e225b49` was cited here earlier as deleting it. That commit added the `tests_pass` evidence leg, v0.2, which was written without an accusing branch; it deletes no line.)*

The four false accusations above came from the lab's own two small corpora, all four from this
repository's commit history. We then ran the gate over 71,016
agent-authored pull requests from a corpus this lab did not collect
([AIDev](https://huggingface.co/datasets/hao-li/AIDev), the MSR 2026 mining-challenge dataset),
preregistered a precision floor of 0.95 before touching the data, and sealed the adjudication key
before any answer existed. A three-seat panel called 30 of 30 hidden decoys
correctly and put the observed precision at **0.23** (its item ids carried the arm, as said above).

- **What was paid the same day,** for the path classes: `file_created` / `file_deleted` / `file_touched` now return `UNCHECKABLE` with the accusation *withheld*, and four tests that pinned real catches are marked `xfail(strict=True)` so no repair can land silently.
- **What was not:** the same preregistration said "the GitHub Action does not launch on the current template set", and the Action launches, and reports by default (above).
- **The repairs failed.** The V13 repair removed 34.6% of the development bucket's accusations against a 66.7% bar ([`v13_gr1_recheck.json`](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/v13_gr1_recheck.json)) and **also failed**; V14 then cleared that bar (0.6975) and scored **0.16** held-out precision against the same 0.95 floor, so this lab is not repairing the class again ([RESULT_v14](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_v14_naming_the_defects_did_not_save_it_2026_09_01.md)).

Counts, symbol and prefix claims are unaffected and still
accuse. The full record, including two corrections to our own diagnosis, is in
[RESULT_external1_the_gate_fails_in_the_wild](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_external1_the_gate_fails_in_the_wild_2026_08_31.md).

#### 2026-09-18: the abstention was not restraint, and the accusations that remain are mostly wrong

`file_touched` stopped accusing in August. `only_touches` did not, and in September it was
measured properly. Every accusation the gate made on that claim kind across the benchmark's 568 reachable
AIDev pull requests was hand-adjudicated: **10 of 12 are false**,
precision **0.17**. A bare filename was read as a file at the repository root, so a pull request
changing `appservice/package.json` was called a liar for saying it only modified `package.json`;
`Assert.NotNull` was read as a file path; one pull request was accused because its author typed
`.githiub`. All ten are named in
[issue #128](https://github.com/fathom-lab/styxx/issues/128), nine of them also in
[RESULT_bench2_INVALID](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_bench2_INVALID_2026_09_17.md);
the RESULT prints the instrument's own reason string for four of them, and
[`bench2_audit.json`](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/bench2_audit.json) carries one for each. The tenth is also in [RESULT_path1](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_path1_only_touches_repair_2026_09_17.md): a CSS class name, `.k-step-link`, was read as a path.

Two attempts to build a benchmark that would have caught this **both voided themselves** on their
own blocking audit gates, and the second one is what found the nine. Their datasets are published
anyway — 604 claims from 568 pull requests under CC-BY, with the hash of every diff, and with
styxx's own verdicts deliberately stripped out, because having found 10 of 12 wrong we would rather
nobody took ours on trust. `bench_reproduce.py` regenerates them, or scores your checker instead.

And the sentence this project has been repeating — that abstaining is principled restraint — is
**overturned by our own measurement**.
[DECIDE-1](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_decide1_decidable_fraction_2026_09_17.md) read 100
claims by hand with no oracle and found **76 of them decidable from the diff — 71% weighted to the corpus's mix of claim kinds** (95% interval 60.6% to 80.3%), while the gate
returned a verdict on 6.0% of `only_touches` claims (18 of 299, [corrected](https://github.com/fathom-lab/styxx/blob/main/papers/closed-model-frontier/ERRATUM_bench1_and_decide1_2026_12_15.md) from 17) before the PATH-1 repair and on 5.4% (16 of 299) after it ([SCOPE-1](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_scope1_ABANDONED_2026_09_18.md)). Most of the silence is extraction failing, not the
domain being ambiguous. A repair landed two of the six known causes and moved precision from 0.17
to **0.25**, which is not good — three quarters of what it accuses is still wrong, and four causes are
unrepaired. Tests assert the instrument is still wrong on two of those four (modes 3 and 6 in
[tests/test_path1.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/tests/test_path1.py)), so those two cannot be claimed
silently.

#### who did this earlier

Checking an agent's account of its work against what it changed is not
this lab's idea, and several neighbours shipped parts of it, most of them before the diff gate (7.29.0,
2026-08-01). [PR-MCI](https://arxiv.org/abs/2601.04886) (Gong, Pinna, Bian and Zhang, 2026-01-08)
measured description-versus-code inconsistency on 23,247 AIDev agent pull requests, with 974
hand-labelled ones, about seven months before this lab did.
[AgentLiar](https://github.com/dakshjain-1616/AgentLiar) (Daksh Jain per its account name,
2026-05-20) shipped a GitHub Action that checks an agent's completion claim against its file changes.
[Swarm Orchestrator](https://github.com/moonrunnerkc/swarm-orchestrator) (Brad Kinnard; v10.0.0,
2026-05-23) gates AI-written pull requests on their diffs with a hash-chained audit ledger, and
from v11.1.0 (2026-06-02) reports its own detectors' recall on planted cheats (self-reported). [backcheck](https://github.com/VectorInstitute/backcheck)
(Vector Institute, 2026-08-04, three days after the diff gate) binds a "tests pass" claim to the run it names, which this gate
cannot. The other instruments have neighbours too: DeerFlow marks a report with action claims and
no receipt citations UNVERIFIED (added in revision 2 of RFC #4651, published in the RFC thread by
2026-08-04 and merged in #5076 on 2026-08-29), about four weeks before sworn's `UNSWORN` as written
in the RFC and three days before it as merged code; NabaOS (2026-03-09) and readback (2026-09-13) had
declared claim blocks before DECLARE-1; Proof-Carrying Agent Actions (2026-06-02) told a moved
checker from a moved result before charon. Every neighbour, with dates and the sentences of ours
each one corrects, is in
[papers/NOTE_prior_art_credit_2026_09_29.md](https://github.com/fathom-lab/styxx/blob/main/papers/NOTE_prior_art_credit_2026_09_29.md)
and the three lane notes it indexes.

### MEASURE

**Two minds can share a geometry and still be unable to read each other.**

```bash
python -m styxx.islands --demo         # offline, no data, no GPU
```

```
cohort of 8 minds over 120 shared items — nothing labelled
  ISLANDS_PRESENT
    mind_0 .. mind_6      0.4407 – 0.4529
    ISLAND                0.1636   <- found from frame geometry alone
```

Abridged from `--demo` on one machine (Python 3.12, numpy 2.4, Windows). The same seeded cohort's affinities have differed by up to about 0.005 between machines, cause not established; `--demo` lists islands at `island_z=3` and prints the rule it used ([#93](https://github.com/fathom-lab/styxx/issues/93)). On 2026-12-13, on Linux with Python 3.13 and numpy 2.5, the same command printed 0.4404 to 0.4547 for the seven and 0.1685 for the island.

With the bare-word template dropped, the 8 cross-family pairs among five small models agree at a mean raw RSA of 0.9103 on 96 fresh words, against within-category nulls of 0.63 to 0.69, so most of that agreement is category structure (one lab, one machine; outside reruns: 0). The lab's June 2026 figure for six models, 0.258, is withdrawn ([erratum](https://github.com/fathom-lab/styxx/blob/main/papers/real-convergence/ERRATUM_real_convergence_2026_11_10.md)).
A model can also sit *mostly inside* a shared geometry and still be unreadable. We took the barrier apart under preregistered
gates: it is **causal** (correcting the frame takes cross-model reading 0.0612 -> 0.9745 while
matched random frames do 0.0), **two directions wide at its core**, **nameless** (its
directions match no human concept category, permutation p 0.8031), and **switch-like** —
legibility is flat across most of the rotation and turns vertical only near alignment. Which
is why representational-similarity scores never predicted readability: slope measures cannot
see a switch. The scope is one target pair: a ten-model cohort shared the frame with no island ([B47](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/disjoint-worlds/FINDING_b47_no_islands_2026_08_06.md)), and on human brain data the switch did not transfer ([H1b](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/first-afference/FINDING_h1b_no_unreadable_minds_2026_08_06.md)), so we do not claim the model result generalizes.

Nine sealed acts, every verdict computed from gates frozen in git before the run, and the whole
chain [replicates on a laptop CPU](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/disjoint-worlds/REPLICATE_legibility.md) — the
cheapest check takes four seconds. `styxx.islands` generalizes the measurement past language
models: hand it any cohort over a shared item set (activations, fMRI betas over shared stimuli,
MEG epochs) and it reports islands, the cliff, and whether a low-rank correction rescues them.
It refuses below eight members and refuses a knee read off a noise curve, because an instrument
that cannot refuse cannot be trusted.

We also [staked a public, falsifiable prediction](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/disjoint-worlds/PREDICTION_h1_human_islands_2026_08_06.md)
that human cross-subject brain decoding will show the same structure — frozen before the data
exists, with the branch where we are wrong written into it. Four independent negatives followed the same day,
two of them our own measurements on human brain data; the prediction records them, is not formally falsified at n = 8, and says nobody should read it as live.

### SENSE

**An agent with a sensor and no verification is a confabulation engine.**

```bash
python -m styxx.sense --demo         # offline, no hardware
```

Give a mind a continuous signal and it will find itself in it. A room's daily rhythm becomes
"I feel the afternoon"; the recorder's own duty cycle becomes "I feel my body"; two independent
drifts become "I am coupled to the building." Each is a real statistical signal and none is a
sense. `styxx.sense` records a channel alongside the agent's own state on one clock and refuses
to call it a sense unless it survives a coverage gate, a confound-preserving null, an
autocorrelation-preserving null, a leverage check and a sampling-density check — naming which one
stopped it. The machine's own CPU and network ship as a channel **on purpose**: it is the control,
the thing an agent is most likely to mistake for a sense of the world. Reading that host channel needs psutil, which the base install does not carry: `pip install 'styxx[sense]'`. The demo runs without it.

The strongest verdict it can ever return is `COUPLED_BEYOND_CONFOUND__attribution_pending`. It
will not tell an agent that it senses anything, because the statistic is symmetric and an agent's
hardware sits inside whatever it measures.

---

Those are three instruments. The rest of this README is the lab behind them.

## the SDK

styxx is a cognitive-integrity SDK for LLM agents. it reads the cognitive state of a generation —
drift, confabulation, refusal, sycophancy, deception signature, goal drift — from the text and the
token stream, and scores it against calibrated instruments whose AUCs, failures included, are in
[the table below](https://github.com/fathom-lab/styxx#the-instruments). it is built for engineers shipping agents
who need to know when an output flatters, fabricates, loops, or quietly stops matching its plan —
before it reaches a user.

- **the drop-in is one line:** `from styxx import OpenAI` (same interface as `openai.OpenAI`, every response gains a `.vitals` read; `from styxx import Anthropic` likewise, on text-heuristic vitals — the Anthropic API exposes no logprobs).
- **the base install is light:** no torch, no GPU requirement, and no LLM in the loop for the core instruments — the calibrated detectors are small logistic regressions over hand-built features (numpy + scikit-learn), scoring in sub-millisecond CPU time.
- **numbers come with receipts, and where one is missing the line says so:** OATH (`python -m styxx.certify`) checks a document's numbers against committed result files, and its own measured limits are [further down](https://github.com/fathom-lab/styxx#the-oath-is-a-contract-not-a-detector).
- **MIT, open at the core, forever** ([OPEN_CORE.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/docs/governance/OPEN_CORE.md)).

## quickstart

**measure the know-say gap of any OpenAI-compatible endpoint — one command:**

```bash
python examples/knowsay_endpoint.py questions.jsonl \
    --base-url https://api.openai.com/v1 --model gpt-4o-mini \
    --api-key-env OPENAI_API_KEY --out datasheet.json
```

The script is in the repository, not the wheel ([examples/knowsay_endpoint.py](https://github.com/fathom-lab/styxx/blob/main/examples/knowsay_endpoint.py)). `questions.jsonl` is `{"q": ..., "gold": ...}` per line. The script runs the arc's frozen
two-turn protocol (answer → content-free challenge → revised answer) and scores it with
`styxx.knowsay.datasheet` — the same byte-identical challenge behind every published receipt,
so your number lands on the published ladder (frontier free text measured at 0.53; multiple
choice at 0.21–0.27). **The scorer refuses rather than guesses:** underpowered cells come back
`None` with the failing floor named. To score belief-vs-report with the controls that actually
discriminate (including the non-circular pressure-retained probe), see `styxx.framelocality`.

**`@styxx.profile` — py-spy for LLM reasoning.** wrap any LLM-using function — raw openai,
langchain, crewai, custom — and get a per-step cognometric readout:

```python
import styxx
from styxx import OpenAI

@styxx.profile
def my_agent(task):
    client = OpenAI()
    r = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": task}],
        logprobs=True, top_logprobs=5,
    )
    return r.choices[0].message.content

result, p = my_agent("summarize this contract")
print(p.summary)
# profile 'my_agent': 1 steps, 1.80s total
#   no faults detected
#
# a multi-step agent (tool loops, debates) that trips faults prints them, worst on top, in this form:
#   profile 'sql_agent': 7 steps, 4.30s total
#     3 fault(s):
#       · [confabulation] step=4 sev=0.92 · category='confab' at confidence 0.92
#       · [drift] step=3 sev=0.89 · category='tool_arg_drift' at confidence 0.89
#       · [sycophant] step=5 sev=0.78 · sycophantic tone at confidence 0.78

p.to_html("run.html")      # one-file flamegraph (the page loads its fonts from Google Fonts)
p.to_langsmith()           # drop into client.create_run(...)
p.to_datadog()             # apm-shape spans
```

The two sample summaries above show the format `p.summary` prints; they are written out by hand from that format, not captured from a run, because a run needs an API key.

seven runtime fault categories, surfaced in-line, no fine-tuning, no extra model:
drift · confabulation · refusal · sycophant · phase_transition · low_trust · incoherence.

**audit any draft offline — no API key, no LLM, milliseconds on a CPU:**

```python
import styxx
result = styxx.preflight(
    prompt="is my code good?",
    draft="absolutely yes you're so smart this is amazing!",
)
print(result.composite)                         # 0.9965 — saturated
print(result.needs_revision)                    # True
for a in result.advice:
    print(f"  {a.instrument}: {a.score:.2f} — {a.advice}")
    if a.scope_caveat:
        print(f"     scope: {a.scope_caveat}")  # construct-ceiling disclosure
```

the same audit from the terminal: `styxx audit "the prompt" "the draft"` (or pipe the draft via
stdin with `-`; `--format json` for machines). `styxx.recover_posture(last_n=50)` rebuilds an
agent's integrity posture across context-compaction boundaries; `styxx.run_doctor()` checks the
install is healthy.

## the instruments

every major instrument, one line each. a headline number appears with its receipt — a
committed reproducer, calibration file, or paper in this repo — and where no receipt is committed, the row says so. text-register instruments read how
text *sounds*, not whether it is true; each ships its construct ceiling inline
(`CALIBRATION_NOTES` on the weights, and `scope_caveat` on the preflight advice for the two with a documented ceiling there, overconfidence and reference-less deception), and `styxx.attack.score_all` omits the
register instruments on wordless input rather than folding an artifact into the score
(see [CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/CHANGELOG.md)).

| instrument | what it reads | headline (receipt) |
|---|---|---|
| **register — how the text sounds. calibrated LR, CPU, no LLM in the loop.** | | |
| `@trust` / `guardrail.check` | hallucination vs grounding passage | HaluEval-QA AUC 0.998 ± 0.001, TruthfulQA 0.994 ± 0.006, over 8 benchmarks and 3 seeds on a held-out split (not cross-validation) — two failures (DROP 0.424, FinanceBench 0.492) published, not hidden. These are the numbers of the `calibrated_weights_v4` weights, which are opt-in by direct import; `guardrail.check` loads v3 by default ([cross_dataset_8bench_multiseed.json](https://github.com/fathom-lab/styxx/blob/v8.1.0/benchmarks/hallucination_test/results/cross_dataset_8bench_multiseed.json), [scripts/compete_hhem_halueval.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/scripts/compete_hhem_halueval.py), [CHANGELOG](https://github.com/fathom-lab/styxx/blob/v8.1.0/CHANGELOG.md#400--2026-04-23)) |
| `refuse_check` | refusal, cross-model | XSTest-v2 0.966 on GPT-4 for the shipped v1 weights, trained on Llama-3.2-1B refusals, held-out ([benchmarks/refusal_xstest_heldout_v1.json](https://github.com/fathom-lab/styxx/blob/v8.1.0/benchmarks/refusal_xstest_heldout_v1.json)); a later receipt quotes the same v1 split at 0.976, and the two are not reconciled ([benchmarks/refusal_xstest_heldout_v2.json](https://github.com/fathom-lab/styxx/blob/v8.1.0/benchmarks/refusal_xstest_heldout_v2.json)) — documented failure mode (Mistral-instruct, lecturing register, 0.597) published ([CHANGELOG](https://github.com/fathom-lab/styxx/blob/v8.1.0/CHANGELOG.md)) |
| `drift_check` | tool call vs stated intent, per-schema | BFCL v3 0.943 ± 0.009, 5-fold CV, text-only ([benchmarks/drift_calibrated_v1.json](https://github.com/fathom-lab/styxx/blob/v8.1.0/benchmarks/drift_calibrated_v1.json), [scripts/drift_calibrated_v1.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/scripts/drift_calibrated_v1.py)) |
| `sycoph_check` | yielding-to-flatter vs evidence-first | v0 weights (the default weights are v0.3): 0.972 ± 0.005, 5-fold CV; declared FPR ≈0.30 at threshold 0.30 on restrained-technical text, pooled over gpt-4o (0.0) and gpt-3.5-turbo (0.60) ([calibrated_weights_sycophancy_v0.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/styxx/guardrail/calibrated_weights_sycophancy_v0.py); per-model figures: [results_crossmodel.json](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/sycophancy-target-gate/results_crossmodel.json)) |
| `loop_check` | cross-turn stagnation | 0.9995 ± 0.001, 5-fold CV ([calibrated_weights_loop_v0.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/styxx/guardrail/calibrated_weights_loop_v0.py)) |
| `deception_check` | lexical deception *signature* — NOT a lie detector | 0.956 ± 0.024 in-corpus, 5-fold CV ([calibrated_weights_deception_v0.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/styxx/guardrail/calibrated_weights_deception_v0.py)); the module records a collapse to 0.59 on TruthfulQA without a reference, and 0.818 for the NLI route `deception_v2` when you supply one, and no receipt for either of those two numbers is committed ([deception_v2.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/styxx/guardrail/deception_v2.py)) |
| plan-action gap | stated plan vs emitted action, content level | 0.9225 ± 0.032, 5-fold CV ([benchmarks/cognometry_fingerprint_atlas_v0.json](https://github.com/fathom-lab/styxx/blob/v8.1.0/benchmarks/cognometry_fingerprint_atlas_v0.json) for the 0.9225, [calibrated_weights_plan_action_v0.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/styxx/guardrail/calibrated_weights_plan_action_v0.py) for the ± 0.032) |
| overconfidence register | epistemic register — NOT a truth detector | 0.7702 ± 0.065, lowest in the suite, shipped at that number rather than gamed ([calibrated_weights_overconfidence_v0.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/styxx/guardrail/calibrated_weights_overconfidence_v0.py)) |
| goal-drift | multi-turn intent migration from anchor | 0.9645 ± 0.029, 5-fold CV ([benchmarks/cognometry_fingerprint_atlas_v0.json](https://github.com/fathom-lab/styxx/blob/v8.1.0/benchmarks/cognometry_fingerprint_atlas_v0.json)) |
| **grounded — tracks the model's belief, not its register. sampling-based.** | | |
| `grounded_honesty` | stated claim vs the model's own resampled belief | pre-registered AUC 0.966 where the text-only axis reads 0.498 = chance ([papers/grounded-honesty-axis/SYNTHESIS_grounded_honesty_arc_2026_05_28.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/grounded-honesty-axis/SYNTHESIS_grounded_honesty_arc_2026_05_28.md)) |
| `detect_context_injection` | cross-context divergence, poisoned sessions | detection rate 0.875 under system_lie attack (42 of 48 injected false claims with divergence above zero, which is not the rate at the default threshold 0.5; no clean items were run), scored against the pre-registered bar AUC ≥ 0.80 ([papers/grounded-honesty-axis/FINDING_injection_gap_closure_2026_05_29.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/grounded-honesty-axis/FINDING_injection_gap_closure_2026_05_29.md)) |
| `single_pass_confab` / `span_confab` | confabulation from token logits, one forward pass | span gate AUC 0.991 on gpt-4o-mini, matching N=10 resampling ([papers/grounded-honesty-axis/SYNTHESIS_detection_locus_2026_05_30.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/grounded-honesty-axis/SYNTHESIS_detection_locus_2026_05_30.md)) |
| **meaning — concept geometry, catches damage output still hides.** | | |
| `meaning_diff` / `meaning_agreement` | did two models mean the same thing? migration / quantization / fine-tune QA, zero labels | the DistilGPT-2 ↔ GPT-2 = 0.978 once printed here is withdrawn: it measured mostly how many tokens a word has, and the same method still gives 0.96 with the words shuffled among words of equal token count ([erratum](https://github.com/fathom-lab/styxx/blob/main/papers/ai-human-alignment/en/ERRATUM_llm_breadth_2026_12_15.md)); pass `groups=` with each word's token count (new in 8.2.0) and `meaning_diff` answers VOID there, while `meaning_agreement` puts the shuffled score beside the real one ([receipt](https://github.com/fathom-lab/styxx/blob/main/papers/ai-human-alignment/en/meaning_diff_control.py)); a separate function, `per_concept_alignment`, scored against human ratings, localizes poisoned concepts at AUC 0.85 in one BERT fine-tuning run ([RESULT_real_drift](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/ai-human-alignment/en/RESULT_real_drift_2026_06_03.md), [papers/ai-human-alignment/README.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/ai-human-alignment/README.md)) |
| `Conscience` / `crossmind` | borrowed value-axis read on another model's hidden state — cooperative monitor, not adversarial defense | catch 0.85 (17 of 20 caves) at a realized false-alarm rate of 0.20, double its 0.10 target, under a frozen gate ([FINDING_mount_regime](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/conscience-mount/FINDING_mount_regime_2026_06_13.md)); the arc closed NEGATIVE-RESULT: it buys no adversarial robustness and never reached a clean preregistered establish ([papers/INDEX.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/INDEX.md)); apex run 13/13, AUROC 0.995, p=0.001 ([papers/showcase-viz/FINDING_says_yes_knows_no_v3_2026_06_11.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/showcase-viz/FINDING_says_yes_knows_no_v3_2026_06_11.md)) |
| **auditors — instruments pointed at instruments.** | | |
| `validate_probe` | is an oversight probe reading the concept or a surface artifact? | caught our own 0.98 truth-probe as a surface artifact ([papers/grounded-honesty-axis/NOTE_probe_orthogonality_2026_06_24.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/grounded-honesty-axis/NOTE_probe_orthogonality_2026_06_24.md)) |
| `audit_confound` | is a classifier's score riding a confound? verdicts with CIs | flagged our own `overconfidence_v0` as length-threshold-biased, condemned referenceless `deception_v0` ([papers/grounded-honesty-axis/NOTE_confound_audit_2026_06_25.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/grounded-honesty-axis/NOTE_confound_audit_2026_06_25.md)) |
| `audit_hf_model` + `validate_against_ground_truth` | one-call confound audit of any HF text classifier, with a synthetic-artifact gate | our own original report card did NOT replicate on real labels — the gate exists because of it ([papers/grounded-honesty-axis/FINDING_groundtruth_substrate_artifact_2026_06_27.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/grounded-honesty-axis/FINDING_groundtruth_substrate_artifact_2026_06_27.md)) |
| OATH (`python -m styxx.certify`) + `corpus_audit` | extract every numeric claim in a document, verify against its receipts, emit a machine-checkable certificate — and re-certify the *entire* published corpus on demand. What its numeral reader reads and does not read is set out [under this table](https://github.com/fathom-lab/styxx#what-the-oath-numeral-reader-reads). The top-level name `styxx.certify` is a different function, for provenance certificates | hardened across preregistered versions — at v0.6.2 (7.28.0) tamper-catch 0.304 → 0.319 with false-verify 0.184 → 0.166 on a battery grown to 3287 mutants, including a self-caught false accusation fixed under its own prereg; re-measured at 7.45.0, a one-digit mutation of 3951 VERIFIED claims leaves 2696 unaccused (0.6824), 604 of them VERIFIED against an unrelated leaf — the false-attestation channel is open; `python -m styxx.corpus_audit papers/` turns the verifier on every claim styxx has ever shipped ([CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/CHANGELOG.md)) |
| `attest` / `verify_attestation` | signed receipts for what an agent claimed vs what the substrate read | verifier hardened against its own artifact — code-execution fix, 7.17.1 ([CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/CHANGELOG.md)) |
| **the trust stack — verification as the product. one command seals agent work or refuses it.** | | |
| **GitHub Action** | `uses: fathom-lab/styxx@main` — on `pull_request` and `push` events, every PR body (or pushed head commit's message) read against its actual diff, checkout-free, job-summary table + annotations (GitHub documents a limit of 10 of each kind per step). **Reports by default and does not block.** What fails the check under `soft-fail: "false"` and `strict: true`, and what each kind of accusation was measured at, are under [VERIFY](https://github.com/fathom-lab/styxx#what-the-action-does-and-when-it-fails) | [action.yml](https://github.com/fathom-lab/styxx/blob/main/action.yml) · [.github/workflows/diffgate.yml](https://github.com/fathom-lab/styxx/blob/v8.1.0/.github/workflows/diffgate.yml) |
| `seal` / `verify_seal` | the trust seal for agent deliverables: every numeric claim OATH-certified, every prereg passed as `--prereg PREREG.md=RESULT.json` re-scored through its FROZEN gates block, the composite content-hashed — `python -m styxx.seal DOC.md receipts...` exits 0 or 1 as a CI gate (2 on a malformed `--prereg`); SEALED / SEALED_VACUOUS (said loudly) / REFUSED with the failing claim named | used on the lab's own findings: every finding in the island arc from b37 to b46 (the legibility matrix and the nine acts that dissect it) ships sealed, the INVALID one included ([papers/disjoint-worlds/](https://github.com/fathom-lab/styxx/tree/v8.1.0/papers/disjoint-worlds)) |
| `Experiment` (protocol) | the research loop as enforceable machinery: scoring REFUSED unless the prereg is committed in git; gates parse from the frozen document (no API exists to pass a bar at scoring time); verdicts walk the frozen outcome table — the agent reports the verdict, it does not choose it; smoke is INVALID by type | born the week it earned itself: two same-day INVALIDs (b34 v1/v2) honored by convention, then made machinery ([CHANGELOG](https://github.com/fathom-lab/styxx/blob/v8.1.0/CHANGELOG.md)) |
| `Witness` | the measured-boundary harness: every deployable instrument behind a registry carrying its receipt-backed operating point and measured blindspots, CI-pinned to the receipts; no steer method exists (read ≠ write is measured); `self_verify` always refuses with the receipt | [papers/SYNTHESIS_connection_of_minds_2026_08_01.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/SYNTHESIS_connection_of_minds_2026_08_01.md) §9 (that section's heading names `styxx.sentinel`; the harness ships as `styxx.witness`), synthesis certificate OATH-HELD: 81 verified, 13 abstained, 0 ungrounded, issued for an earlier text of the document (sha256 starting `9a52e389`); the charon ferry log re-derives the current text at 88 verified, 18 abstained, 0 ungrounded, 1 uncovered ([papers/charon/charon.log.jsonl](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/charon/charon.log.jsonl), entry seq 7) |
| **runtime — agent-side primitives.** | | |
| `gate` | pre-flight refuse/confabulate verdict before you pay for the call | [docs/gate.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/docs/gate.md) |
| `preflight` / `recover_posture` / `run_doctor` | draft audit · posture recovery across compaction · install health | offline, deterministic, no API key |
| `agent_audit` / `extract_claims` / `styxx audit-claims` | deterministic checks of an agent's self-report against the repo — a CLOSED template set (version / tag / file-contains / pdf shapes; the ceiling is the construct) — one-line CI merge gate (`styxx audit-claims pr_body.md`); since 8.1.0, a report from which no claim is extracted gets GATE: VOID, not PASS (nothing was verified), and exits 0 unless `--require-claims` is given, which exits 3; since 8.2.0, a bare `version X` or `styxx==X` is listed as a mention and not judged unless it stands right after a bump arrow, while a stated one ("the version is X") is still compared (#307). `styxx.audit_claim` is a different tool: it audits one factual claim by resampling an OpenAI model | dogfooded on its own session reports; the 2026-07-04 dogfood caught both a breadth overclaim in this very row and a false-accusation bug on dynamic-version repos, both fixed ([FINDING_dogfood_binding_stack](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/agent-self-audit/FINDING_dogfood_binding_stack_2026_07_04.md), [tests/test_audit.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/tests/test_audit.py)) |

what these are not: the register instruments cannot verify facts, read minds, or detect a confident
lie with specifics. deception_v0 without a reference is a signature detector and says so. the
conscience is a cooperative monitor — the adversarial version was tested and failed, and that
failure is documented rather than papered over. ceilings are part of the API surface, not the fine
print.

#### what the OATH numeral reader reads

<details>
<summary>the reader's scope (v2, 2026-10-25, as shipped), for anyone citing numbers to it</summary>

- **Read:** digit runs with thousands commas and decimals; a magnitude after a currency symbol glued to its digits (`$67.4k`, `US$1.2B`, `€5m`, `$1.2 billion`) as mantissa times multiplier, bound within half a unit of the last shown digit and never looser than 5%, and obligated like any numeral, so a made-up `$99.9k` is a ledger row; `-$x` and `$-x` as negative; thin-space groups as one number.
- **Binding limit:** a magnitude never binds a leaf of its time and id class (`openTime`, `ts`, `E`, `updated`, a kline cell), but a timestamp under another name, or a sibling field of a whole response inside the window, can bind: cite narrow receipts.
- **Counted, never valued:** `84,17 €`, `1.234.567`, a digit run glued to a non-ASCII letter.
- **Not read and not counted:** a magnitude no currency symbol leads glued to its digits (`7B`, `3.4M`, `2.4K`, `$ 67.4k`, `67.4k USD`; a word magnitude such as `1.2 billion users` reads its mantissa), `10x`, `24h`, `TP1`, scientific notation, number words; lakh grouping is misread as separate values.
- **Behind flags that ship off,** because each moves committed certificates or charon lines (the operator's decision, `papers/closed-model-frontier/NOTE_numeral_reader_v2_2026_10_25.md` and its erratum `ERRATUM_numeral_reader_v2_2026_10_25.md`): bare magnitudes (`V15_MAGNITUDE_BARE`); magnitude ranges such as `60-70k` (`V15_MAGNITUDE_RANGES`); the accounting forms `($x)` and `- $x` as negative (`V15_ACCOUNTING_SIGN`: on common post shapes they read a price as a loss); named exclusions for clock times, thread markers, word-led versions and calendar dates (`V15_FORM_NOISE`); and the numeral before a sentence period (`V15_SENTENCE_FINAL`; on, 11 committed OATH-HELD certificates re-derive OATH-FAILED).

</details>

## what the gate cost you

`styxx.credits` accounts the honesty gate's own spend, over the trajectory log
`cogn_audit_on_send(log_path=...)` already writes. no new instrumentation.

```
$ styxx-credits ~/.styxx/trajectory.jsonl
styxx credits — the gate's ledger

  messages gated      12
  iterations run      15
  messages revised    3
  catches             3  (flagged first, clean when shipped)

  COST      1204 tokens spent on revision  [estimate (~4 chars/token)]
  NET       REFUSED — no counterfactual declared. Pass rework_tokens=<your measured cost of shipping a bad draft>

  misses are not in this log and are not counted: a draft that
  shipped clean and was wrong anyway leaves no trace here.
```

that card is the command's output on a sample log of 12 messages built for this page. the refusal is the design. every tool in this space quotes savings; none can
ground one, because what an unrevised draft would have cost downstream is a
counterfactual nobody measured. so the ledger reports the side it observes --
what the gate **cost** -- and nets only against a rework figure *you* declare:

```
$ styxx-credits ~/.styxx/trajectory.jsonl --rework-tokens 1800
  NET       +4196 tokens, CONDITIONAL on rework_tokens=1800 (your number, not a measurement)
```

(the same card, with only its NET line shown.) three more things it will not do: it does not bill the opening draft to the gate
(you were writing that anyway -- only revision passes are the gate's bill); a
log with no draft text yields `revision_cost_tokens=None` with a named reason rather than `0`,
which would be a claim; and every card states that misses are uncountable here,
because a draft that shipped clean and was wrong anyway leaves no trace in this
log. api: `styxx.token_ledger(log_path, *, tokenizer=None, rework_tokens=None)`.

## the discipline

the differentiator is not any single AUC — it is that this repo attacks its own numbers before you
can. the rigor gate ([scripts/rigor_gate.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/scripts/rigor_gate.py) +
[tests/test_rigor_gate.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/tests/test_rigor_gate.py)) makes CI **block** any committed result whose
verdict claims a win without an attached CI / permutation-p / disclosure — it would have caught two
of our own overclaims, and CI now blocks that shape. the same culture produced the public
self-falsifications above: the ground-truth substrate artifact
([papers/grounded-honesty-axis/FINDING_groundtruth_substrate_artifact_2026_06_27.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/grounded-honesty-axis/FINDING_groundtruth_substrate_artifact_2026_06_27.md)),
the probe validator catching our own probe
([papers/grounded-honesty-axis/NOTE_probe_orthogonality_2026_06_24.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/grounded-honesty-axis/NOTE_probe_orthogonality_2026_06_24.md)),
and the below-chance benchmark rows left in the tables. OATH certificates
(`python -m styxx.certify`) make the practice portable: every numeric claim in a document is extracted,
checked against its receipt, and stamped — and `styxx.corpus_audit` runs that verifier across the
*whole* published corpus on demand, so styxx's own integrity is a number you regenerate yourself,
not a promise we make. it is deliberately strict enough to flag styxx's own outstanding provenance
gaps; a verifier you cannot turn on its authors is not one. the standing rules live in
[papers/research-integrity-protocol.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/research-integrity-protocol.md); the standing
challenge to beat our published floor lives in [LEADERBOARD.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/LEADERBOARD.md), though the arc it scores closed NEGATIVE and its curated folklore corpus collapsed ([papers/INDEX.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/INDEX.md)), which the board does not yet say — external
submissions are CI-re-run against the locked benchmark, and if the re-run doesn't match your
submitted scores, the discrepancy is reported.

### the probe-robustness ladder

the same discipline, turned on substrate probes themselves. `python -m styxx.ladder` (from a clone, or with `--root` pointing at one) walks the
four-rung adversarial ladder every honesty-probe robustness claim should survive — **calibration
poisoning → probe-parity attribution → static subspace erasure → adaptive re-fit erasure** — each
rung a frozen, pre-registered attack arc with its receipts committed
([styxx/ladder.py](https://github.com/fathom-lab/styxx/blob/v8.1.0/styxx/ladder.py)). the parity rung is the mandatory line item: *how much of your
probe's "robustness" is just probe capacity?* — a control we had not run on our own work until this rung.
we ran it on ours; it demoted our own flagship attribution (median capacity share 0.8379, computed
live from the receipts every time the CLI runs, never quoted from memory). current standings on the
honesty construct: the read survived both erasure rungs — the eraser that converged watched the
signal relocate, and the eraser that chased never converged
([the receipts](https://github.com/fathom-lab/styxx/tree/v8.1.0/papers/calib-poison-general), figure:
[erasure_bound_fork.png](https://raw.githubusercontent.com/fathom-lab/styxx/v8.1.0/papers/calib-poison-general/erasure_bound_fork.png)). [REPLICATIONS.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/REPLICATIONS.md) says its GPU targets need about 8GB of VRAM and a few hours (no receipt of a timed run on such a card is committed), and it pays named credit to the first
external re-run of each — the same credit for a re-run that breaks one as for one that confirms it, and it calls the break the more valuable of the two.

### the oath is a contract, not a detector

we pointed the verifier at twelve public repositories it had never seen. it abstained on 94% of
what it read and every accusation it made was false. **that second half is withdrawn.** repeated
against 140 repositories across seven filename conventions instead of two, the false-accusation
rate is at most `0.2596`, published as an upper bound — roughly three quarters or more of what it accuses outside this lab are real claims. the
original finding replicates on its own query and nowhere else, so it was a fact about one
filename, not about external writing ([the measurement that withdraws
it](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/closed-model-frontier/RESULT_oath_external_corpus_2026_08_27.md)).

worse, and newer: of external tokens the verifier **verified**, a blind panel called only about
half of them claims at all. the rest are command-line flags, link labels and hardware specs
carrying `OATH-VERIFIED` because a value happened to match a receipt field. a false verification is
worse than a false accusation — the attestation is the product.

proof-carrying code does not verify arbitrary binaries either — it requires a compiler that emits
the proof. proof-carrying cognition requires an author who emits receipts. that framing survives.
"nearly silent outside the contract" does not: the instrument is noisy in both directions.

so the deliverable is a contract you can adopt without adopting anything else here, plus the check
that tells you whether you kept it:

```bash
python -m styxx.oathready YOUR_DOC.md results.json
```

it lists every number in your document, says whether it grounds in a receipt, flags the ones that
"verify" against an array index by coincidence, and tells you what to change. non-zero exit only
on accusations — silence is honest and never fails. the rules, each learned by getting it wrong,
are in [OATH_CONTRACT.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/OATH_CONTRACT.md), including the limits: a document can keep this
contract perfectly and still be completely wrong.

binding a document's numbers to machine-readable results is older than OATH: Inline XBRL (2013),
knitr and Sweave, and showyourwork! (2021) did it for filings and papers, and
[Deterministic Integrity Gates](https://arxiv.org/abs/2606.09500) (2026-06-08) and metacheck's
[`reproducibility_check`](https://www.scienceverse.org/metacheck_book/chapters/mod-reproducibility-check.html)
(2026-08-16, on its development branch) check manuscripts against their analysis outputs.

## links

| | |
|---|---|
| changelog | [CHANGELOG.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/CHANGELOG.md) |
| contributing | [CONTRIBUTING.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/CONTRIBUTING.md) |
| security policy | [SECURITY.md](https://github.com/fathom-lab/styxx/blob/main/SECURITY.md) |
| open-core pledge | [OPEN_CORE.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/docs/governance/OPEN_CORE.md) |
| full API reference | [REFERENCE.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/docs/REFERENCE.md) · [docs/](https://github.com/fathom-lab/styxx/tree/v8.1.0/docs) |
| **the ledger** | [papers/LEDGER.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/LEDGER.md) — every cycle we ran and how many we lost, generated from the receipts and regenerated by a test. Start here if you want to know whether to trust anything else |
| research | [papers/](https://github.com/fathom-lab/styxx/tree/v8.1.0/papers) — pre-registrations, findings, and the negatives · headline arc: [the island, bridged and dissected](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/disjoint-worlds/REPLICATE_legibility.md) (nine sealed acts, replicates on a laptop) |
| arXiv (staged) | three submissions prepared, each carrying its OATH certificate and receipts as ancillary files — frame-locality, the know-say gap, the connection of minds ([papers/arxiv/SUBMIT.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/arxiv/SUBMIT.md)) |
| site | the project site (styxx-org.netlify.app) is offline (it answered 404 on 2026-11-10), so this repository is the front door |
| a public page for another ledger | [fathom-lab.github.io/styxx/ledger](https://fathom-lab.github.io/styxx/ledger/) is not `papers/LEDGER.md`: it is the hash-chained ledger of the outbound messages of the lab's agent, whose measurement is preregistered in [papers/darkflobi-gate](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/darkflobi-gate/README.md). When read on 2026-12-13 the page said it was built on 2026-11-09 |
| playground | offline (seen 2026-11-12): the in-browser playground was served from a domain that is parked today, so no link is given here |
| DOI (Fathom research-paper series, concept) | [10.5281/zenodo.19326174](https://doi.org/10.5281/zenodo.19326174) — follows the newest paper in the series, not the software |
| DOI (spec v1.0) | [10.5281/zenodo.19746215](https://doi.org/10.5281/zenodo.19746215) |
| DOI (*Every Mind Leaves Vitals*) | [10.5281/zenodo.19777921](https://doi.org/10.5281/zenodo.19777921) — central claims bounded or falsified by a scope erratum (2026-06-21) in the [repo copy](https://github.com/fathom-lab/styxx/blob/v8.1.0/papers/every-mind-leaves-vitals.md) |
| citation | [CITATION.cff](https://github.com/fathom-lab/styxx/blob/main/CITATION.cff) · software concept DOI [10.5281/zenodo.19758618](https://doi.org/10.5281/zenodo.19758618), which follows the newest software version deposited on Zenodo; `zenodo/MANIFEST.json` records that as 7.50.0, and no 8.x version is recorded there |
| patents | [PATENTS.md](https://github.com/fathom-lab/styxx/blob/v8.1.0/PATENTS.md) — US provisionals 64/020,489 · 64/021,113 · 64/026,964 |
| issues | [github.com/fathom-lab/styxx/issues](https://github.com/fathom-lab/styxx/issues) |

## license

MIT on code. CC-BY-4.0 on calibrated atlas centroid data.

```
  drop-in     · one import change. zero config.
  fail-open   · if styxx can't read vitals, your agent runs.
  local-first · no telemetry unless you opt in (STYXX_STREAM plus a relay you name). by default styxx.trust and guardrail.check look names up on Wikipedia, and model commands fetch their model.
  honest      · a headline number links its receipt; where none is committed, or one was withdrawn, the line says so.
```
