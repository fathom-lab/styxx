# -*- coding: utf-8 -*-
"""Kill-gate: a bare version is a mention, not a claim about this tree, and the change adds no way to fail.

What was measured (fathom-lab/styxx, workflow `audit-claims`, 2026-06-02 to 2026-12-16): the check ran 694 times
on pull request descriptions and failed 3 times (Actions runs 37604608888, 39898134399, 49879301008). All three
failures were true sentences that name an OLDER version: "stated version 7.48.0" (said of a forged capsule), "the
pin `styxx==7.49.0` spelled out" (said of a test), "those commits carry version 7.7.10" (said of three commits).
For the 360 runs since 2026-09-18 the CI log still existed on 2026-12-17: 344 of them extracted no claim and the
other 16 extracted 27. In those runs the bare forms `version X` and `styxx==X` were judged 5 times: the 3
failures above, and 2 passes on sentences about the release that was current then (what a text names as the
install line; what an install from PyPI reports). None of the 5 said what version the tree is at.

The rule.
  M1 a bare `version X` or `styxx==X` yields NO claim (one exception: M4). It is listed as a mention and never
     judged: the form does not say whether the sentence is about this tree.
  M2 the three clauses the check failed on yield no claim, and the gate does not fail on them.
  M3 an explicit statement still yields a claim, and a false one still FAILS:
     "version is X", "version is now X", "version = X", "version equals X".
  M4 a bump line claims its post-state Y: "X -> Y", "X → Y", "X to Y". Right after a bump arrow a bare form is
     the post-state and stays a claim ("X -> version Y", "X -> styxx==Y"). That holds only when the text right
     before the bare form, in the same sentence, is, in this order: a whole version token X with no letter,
     underscore or other word character (such as "²") glued to its front (X may carry its own `version` /
     `styxx==` prefix; "v.8.0.2" still counts), then '->' or '→' (whitespace allowed around it) or 'to'
     (whitespace on each side, any case), then at most one quote; and all of it lies within the 96 characters
     before the bare form. Anything else makes the bare form a mention (Limits).
     The old side X of a bump that the patterns recognise is neither a claim nor a mention, however it is
     written ("version X", "styxx==X", "version is X"). The patterns recognise the bump when what follows the
     arrow, after at most one quote, is a version number, either alone or after `styxx==` or after `version`,
     whitespace and at most one quote (either prefix in any case). Otherwise an old side that the patterns of
     8.0.3 read is still claimed when it is explicit, as before, and is listed as a mention when it is bare,
     unless it stands right after a bump arrow itself (Limits).
  M5 a mention never changes the gate: a report with only mentions is VOID (nothing verified, exit 0; exit 3
     with --require-claims); a mention beside a contradicted claim still exits 1; the JSON lists the mentions.
     A description that the old check failed only because of claims the filter drops no longer fails on them:
     it is VOID when no claim remains (exit 0; exit 3 with --require-claims) and PASS when the claims that
     remain pass (exit 0).
  M6 a mention keeps its suffix and its trailing prose ("styxx==X to reproduce" names X) and is listed once,
     whatever its case or quotes. The mention list is not a full record: a bare form whose token is not whole
     ("styxx==8.0.4.0", "version 9.9.9.1") is dropped without being listed, and the old side of a bump that
     the patterns do not recognise can be listed as a mention.
  M7 a version token is whole or not read. A token is not whole when a letter or a digit follows it, or a dot
     and then a letter or a digit, or when it is the tail of a longer dotted number ("2.3.4" in "1.2.3.4").
     Nothing is read from such a token: no shortened version is left behind ("version 7.7.10 -> 7.7.11" must
     not yield 7.7.1; "version 3.1.0a1 -> 3.1.0a2" must not yield 3.1.0a) and none is compared ("version is
     9.9.9.1" must not be judged as 9.9.9).
  M8 a sentence that holds only a mention does not count as a matched sentence (coverage stays honest).
  S1 the change can drop a version claim and can never add one: every version the check compares is one that
     the two patterns of styxx 8.0.3 read from the same sentence. So, without --require-claims, a description
     the check did not fail before, it does not fail now. With --require-claims there is one exception: a
     description in which the filter leaves no claim at all now exits 3 (VOID) even where the old check passed
     it ("Reproduce with pip install styxx==8.0.3 in a fresh venv." on a tree at 8.0.3: exit 0 before, exit 3
     now). Two earlier attempts at this fix each added ways to fail a true sentence, and readers found them;
     S1 is the property that ended that.

Limits, said here so that nobody reads them as covered.
  Not read at all (no claim, no failure, so a false statement of that shape is not caught): a token that is
  not whole ("9.9.9.1", "9.9.9beta", "8.0.3.md", "8.0.3.Tests" where a space is missing after a full stop); an
  explicit statement followed by an arrow or by "to <number>", which is taken for the old side of a bump
  ("version is 7.7.10 -> see notes"); a bump told without the old version ("bumped version to 9.9.9"), with a
  "v" before a number, or inside backticks; a valid PEP 440 version with two suffixes ("8.0.4rc1.post1",
  "8.0.4a1.dev1") or another suffix spelling ("8.0.4.rc1", "8.0.4c1", "8.0.4pre1"): these are not whole tokens
  and are not read, even after "version is".
  Read as a mention, so a false post-state written that way is not caught (before this change it was): a bare
  form after a bump arrow where the text before it does not follow the rule of M4. Examples: the old side
  quoted, in backticks, in bold or in brackets ("`8.0.3` -> version 8.0.4", "**8.0.3** -> version 8.0.4",
  "(8.0.3) -> version 8.0.4"); a letter, an underscore or another word character glued to its front
  ("v8.0.3 → version 8.0.4", "x8.0.3 -> version 8.0.4", "_8.0.3 -> version 8.0.4", "²8.0.3 -> version
  8.0.4"); an old side that is not whole or has another suffix ("8.0.2.1 -> version 9.9.9", "8.0.2rc1.post1 ->
  version 9.9.9", "8.0.2-rc1 -> version 9.9.9", "1.2.3.4 -> version 5.6.7"); no whitespace before "to"
  ("8.0.3to version 8.0.4"); another arrow or punctuation ("8.0.3 => version 8.0.4", "8.0.3 --> version
  8.0.4", "8.0.3 ⇒ version 8.0.4", "8.0.3, -> version 8.0.4"); the post-state itself in backticks, in bold, in
  brackets or after two quotes ("8.0.3 -> `styxx==8.0.4`", "8.0.3 -> **version 8.0.4**", "8.0.3 -> (version
  8.0.4)", "8.0.2 -> ''version 9.9.9"); an old side that starts more than 96 characters before the bare form (a
  long run of spaces before the arrow).
  The old side of a bump the patterns do not recognise (post-state in backticks, with a "v", after a word as in
  "to now 8.0.3", after two quotes, or after another arrow), where the old pattern read it (before "to" or
  another arrow; before "->" or "→" its trailing guard reads no old side): an explicit old side is still
  claimed, as before ("version is 8.0.2 to `8.0.3`" claims 8.0.2, so this true sentence fails on a tree at
  8.0.3), and a bare old side is listed as a mention ("version 8.0.2 to v8.0.3", "version 8.0.2 => 8.0.3"),
  unless it stands right after a bump arrow itself ("8.0.1 -> version 8.0.2 => 8.0.3" claims 8.0.2, as before).
  With --require-claims a description whose only version text is a bare form is VOID and exits 3; before this
  change it was judged (S1).
  The price. Each of these failed before the change on a tree at 8.0.3 and is VOID now (exit 0; exit 3 with
  --require-claims): "This PR bumps the package to version 8.0.4.", "After merge, `pip install styxx==8.0.4`
  gets the fix.", "The version is now 8.0.4.Tests pass on 3.9 to 3.12." The other side, measured (first
  paragraph): in the record the bare forms produced 3 failures, all on true sentences, and no catch.
  Still taken for a claim about this tree, as before: an explicit statement inside a subordinate clause ("a
  capsule whose stated version is 7.48.0") or about something else ("the minimum Python version is 3.9.0"); a
  range, or a bump that is not this package's present one ("releases 8.0.0 to 8.0.2 are affected", "Bumps numpy
  from 1.26.4 to 2.0.0", "the next release will go 8.0.3 -> 8.0.4", a quoted example); a chain without
  prefixes, which is read two versions at a time ("8.0.1 -> 8.0.2 -> 8.0.3" claims 8.0.2); three dotted
  numbers that are no version ("sections 4.1.2 to 4.1.5"). None of the forms in this group is among the 27
  claims read in the 360 runs whose log still existed.
  A hyphen, a plus sign, an underscore or a comma ends a token ("8.0.4-rc.1" and "8.0.4,1" are read as 8.0.4),
  as before.
"""
from __future__ import annotations

import json
import random
import re

import pytest

from styxx.agent_audit import AgentClaimAuditor, checkers, extract_claims
from styxx.cli import main


def _claimed(text):
    """Versions the check would compare with the tree's version."""
    return [
        c.args["version"]
        for c in extract_claims(text).claims
        if c.checker == checkers.package_version_equals
    ]


def _mentioned(text):
    return [m.version for m in extract_claims(text).mentions]


def _run(tmp_path, capsys, text, *flags, version="8.0.3"):
    (tmp_path / "pyproject.toml").write_text(f'version = "{version}"\n', encoding="utf-8")
    report = tmp_path / "pr.md"
    report.write_text(text, encoding="utf-8")
    capsys.readouterr()
    rc = main(["audit-claims", str(report), "--repo", str(tmp_path), *flags])
    return rc, capsys.readouterr().out


# The clauses the check failed on, as they stood in the three descriptions (shortened to the sentence part).
FAILED_ON = [
    ("another issuer's hash, stated version 7.48.0, so the page says `pip install styxx==7.48.0`", "7.48.0"),
    ("asserted the advisory text with the pin `styxx==7.49.0` spelled out, while the minted payload pins "
     "the running version.", "7.49.0"),
    ('All three of those commits carry version 7.7.10, so the texts now say "14 ... at tag v7.7.10".', "7.7.10"),
]

# Other mentions. The first two are from pull request descriptions: the check passed them, because the release
# they speak of was the tree's version at the time.
OTHER_MENTIONS = [
    ("The text now gives that as the reason, and names `styxx==7.48.0` as the way to install the release.", "7.48.0"),
    ("A fresh virtual environment with `pip install` of 8.0.0 from PyPI reports version 8.0.0 with no mismatch.", "8.0.0"),
    ("The bug was introduced in version 7.40.0 and is fixed here.", "7.40.0"),
    ("Since version 7.7.10 the checker count has been 14.", "7.7.10"),
    ("Reproduce with pip install styxx==8.0.1 in a fresh venv.", "8.0.1"),
    ('It broke in version "7.40.0".', "7.40.0"),
]


# --- M1, M2 ------------------------------------------------------------------

@pytest.mark.parametrize("text,version", FAILED_ON + OTHER_MENTIONS)
def test_m1_a_bare_version_is_a_mention_not_a_claim(text, version):
    assert _claimed(text) == [], f"{text!r} was read as a claim about the tree"
    assert version in _mentioned(text), f"{text!r}: the mention was not listed"


def test_m2_the_gate_does_not_fail_on_the_three_clauses(tmp_path, capsys):
    text = "\n\n".join(t for t, _ in FAILED_ON) + "\n"
    rc, out = _run(tmp_path, capsys, text)
    assert rc == 0
    assert "[FAIL]" not in out and "GATE: FAIL" not in out
    assert "GATE: VOID" in out  # nothing was verified: mentions are not claims
    # each mention is shown to the reader, in the text part (the JSON line would hold the versions anyway)
    noted = [ln.strip() for ln in out.splitlines() if ln.strip().startswith("[NOTE]")]
    assert noted == [
        "[NOTE] 'version 7.48.0'", "[NOTE] 'styxx==7.48.0'", "[NOTE] 'styxx==7.49.0'", "[NOTE] 'version 7.7.10'",
    ]


# --- M3 ----------------------------------------------------------------------

@pytest.mark.parametrize("text,version", [
    ("The released version is 7.7.10.", "7.7.10"),
    ("version = 9.9.9", "9.9.9"),
    ('version = "9.9.9"', "9.9.9"),
    ("Version is now 9.9.9.", "9.9.9"),
    ("The package version equals 9.9.9 after this change.", "9.9.9"),
    ("version is 3.1.0a1", "3.1.0a1"),
    ("version is 7.50.0.dev1", "7.50.0.dev1"),
    ("The version is 7.7.10 to match the tag.", "7.7.10"),  # "to match" is not a "to <version>" tail
    ("The version is 7.7.10 to version the docs with.", "7.7.10"),  # "to version" with no number after it
])
def test_m3_an_explicit_statement_is_still_a_claim(text, version):
    assert _claimed(text) == [version]
    assert _mentioned(text) == []


def test_m3_a_false_explicit_statement_still_fails(tmp_path):
    (tmp_path / "pyproject.toml").write_text('version = "8.0.3"\n', encoding="utf-8")
    rep = extract_claims("The released version is 9.9.9.")
    (res,) = AgentClaimAuditor(repo_path=tmp_path).run(rep.claims)
    assert res.verdict == "FAIL", res.evidence
    assert "8.0.3" in res.evidence and "9.9.9" in res.evidence


# --- M4 ----------------------------------------------------------------------

@pytest.mark.parametrize("text,post", [
    ("release: bump version 7.7.2 → 7.7.3", "7.7.3"),
    ("bumped version 1.0.0 to 1.0.1", "1.0.1"),
    ("PyPI styxx==7.7.9 -> 7.7.10", "7.7.10"),
    # two bump lines from pull request descriptions
    ("- **Version:** `styxx/_version.py` 7.47.0 → 7.48.0.", "7.48.0"),
    ("the version literal in `styxx/_version.py` moves from 7.49.0 to 7.50.0; the sections follow", "7.50.0"),
    # right after a bump arrow a bare form is the post-state
    ("version 8.0.2 -> version 9.9.9", "9.9.9"),
    ("styxx==7.7.9 → styxx==7.7.10", "7.7.10"),
    ("moves from version 7.49.0 to version 7.50.0", "7.50.0"),
    ("8.0.2 -> 'version 9.9.9'", "9.9.9"),
    ("bump version 7.7.9 to '7.7.10'", "7.7.10"),
    # the old side written as an explicit statement
    ("version is 7.7.9 to '7.7.10'", "7.7.10"),
    ("version is 7.49.0 to version 7.50.0", "7.50.0"),
    ("version = 8.0.2 → version = 9.9.9", "9.9.9"),
    # a chain in which every step carries its prefix: the last one is the post-state
    ("version 8.0.1 -> version 8.0.2 -> version 9.9.9", "9.9.9"),
    ("version 8.0.1 to version 8.0.2 to version 9.9.9", "9.9.9"),
    ("styxx==8.0.0 -> styxx==8.0.1 -> styxx==8.0.2 -> styxx==8.0.3", "8.0.3"),
])
def test_m4_a_bump_line_claims_its_post_state_and_nothing_else(text, post):
    assert _claimed(text) == [post]
    assert _mentioned(text) == [], "the old side of a bump is not a mention"


def _mention_pairs(text):
    return [(m.text, m.version) for m in extract_claims(text).mentions]


@pytest.mark.parametrize("text,claimed,mentions", [
    # the arrow must stand right before the bare form: an earlier bump in the sentence does not count
    ("bump 8.0.2 -> 8.0.3, it broke in version 7.40.0.", ["8.0.3"], [("version 7.40.0", "7.40.0")]),
    # the old side must be a version token right before a bump arrow, with no letter, underscore or other word
    # character glued to its front: a 'v' glued to its front, a backtick after it or another arrow makes a mention
    ("v8.0.2 -> version 9.9.9", [], [("version 9.9.9", "9.9.9")]),
    ("`8.0.3` -> version 8.0.4", [], [("version 8.0.4", "8.0.4")]),
    ("8.0.3 => version 8.0.4", [], [("version 8.0.4", "8.0.4")]),
    # still a bump arrow: 'to' in any case, an old side with a suffix, an old side after a letter and a dot
    ("8.0.2 TO version 9.9.9", ["9.9.9"], []),
    ("8.0.2rc1 -> version 9.9.9", ["9.9.9"], []),
    ("bump v.8.0.2 -> 8.0.3", ["8.0.3"], []),
    ("v.8.0.2 -> version 9.9.9", ["9.9.9"], []),
    # the old side may carry its own prefix
    ("version 8.0.2 -> version 9.9.9", ["9.9.9"], []),
    ("version = 8.0.2 to styxx==9.9.9", ["9.9.9"], []),
    # between the arrow and the bare form: at most one quote, no backtick
    ("8.0.2 -> `version 9.9.9`", [], [("version 9.9.9", "9.9.9")]),
    ("8.0.2 -> ''version 9.9.9", [], [("version 9.9.9", "9.9.9")]),
    # a letter, an underscore or another word character glued to the old side, or punctuation before the arrow,
    # makes a mention
    ("x8.0.3 -> version 8.0.4", [], [("version 8.0.4", "8.0.4")]),
    ("_8.0.3 -> version 8.0.4", [], [("version 8.0.4", "8.0.4")]),
    ("²8.0.3 -> version 8.0.4", [], [("version 8.0.4", "8.0.4")]),  # a superscript two
    ("8.0.3to version 8.0.4", [], [("version 8.0.4", "8.0.4")]),
    ("8.0.3, -> version 8.0.4", [], [("version 8.0.4", "8.0.4")]),
    ("bump 8.0.3 -> `styxx==8.0.4`", [], [("styxx==8.0.4", "8.0.4")]),
    # the window is 96 characters: a long old side still counts, and so does an old side that starts 96
    # characters before the bare form (5 + 88 spaces + 3); one that starts 97 or more before does not
    ("1234567890123456789.0.0 -> version 9.9.9", ["9.9.9"], []),
    ("8.0.3" + " " * 80 + "-> version 8.0.4", ["8.0.4"], []),
    ("8.0.3" + " " * 88 + "-> version 8.0.4", ["8.0.4"], []),
    ("8.0.3" + " " * 89 + "-> version 8.0.4", [], [("version 8.0.4", "8.0.4")]),
    ("8.0.3" + " " * 100 + "-> version 8.0.4", [], [("version 8.0.4", "8.0.4")]),
])
def test_m4_a_bare_form_is_the_post_state_only_right_after_a_bump_arrow(text, claimed, mentions):
    assert _claimed(text) == claimed
    assert _mention_pairs(text) == mentions


@pytest.mark.parametrize("text,claimed,mentions", [
    # a recognised bump: the post-state may carry a quote, a `version` prefix (quoted or not) or `styxx==`
    ("version 8.0.2 to 'version 9.9.9'", ["9.9.9"], []),
    ("version 8.0.2 to version '9.9.9'", ["9.9.9"], []),
    ("version 8.0.2 to styxx==9.9.9", ["9.9.9"], []),
    ("version 8.0.2 to \"version '9.9.9'\"", ["9.9.9"], []),
    ("version 8.0.2 to Version 9.9.9", ["9.9.9"], []),  # the prefix in any case
    ("styxx==8.0.2 TO STYXX==9.9.9", ["9.9.9"], []),
    # not recognised: no space after `version`, a quote after `styxx==`, two quotes
    ("version 8.0.2 to version9.9.9", [], [("version 8.0.2", "8.0.2")]),
    ("version 8.0.2 to styxx=='9.9.9'", [], [("version 8.0.2", "8.0.2")]),
    ("version 8.0.2 to ''9.9.9", [], [("version 8.0.2", "8.0.2")]),
    # the prefixed post-state must be a version number, right after the old side
    ("version 8.0.2 to version 9.9 of the docs", [], [("version 8.0.2", "8.0.2")]),
    ("In version 7.40.0 it broke; bump 8.0.2 to version 8.0.3.", ["8.0.3"], [("version 7.40.0", "7.40.0")]),
    # a bump the patterns do not recognise: an explicit old side is claimed as before, a bare one is a mention
    ("version is 8.0.2 to `8.0.3`", ["8.0.2"], []),
    ("version 8.0.2 to v8.0.3", [], [("version 8.0.2", "8.0.2")]),
    ("version 8.0.2 => 8.0.3", [], [("version 8.0.2", "8.0.2")]),
    ("version 8.0.2 to `version 9.9.9`", [], [("version 8.0.2", "8.0.2"), ("version 9.9.9", "9.9.9")]),
    # ... unless the bare old side stands right after a bump arrow itself: then it is claimed, as before
    ("8.0.1 -> version 8.0.2 => 8.0.3", ["8.0.2"], []),
    ("8.0.1 -> styxx==8.0.2 to v8.0.3", ["8.0.2"], []),
])
def test_m4_the_old_side_is_skipped_only_where_the_bump_is_recognised(text, claimed, mentions):
    assert _claimed(text) == claimed
    assert _mention_pairs(text) == mentions


# --- M5 ----------------------------------------------------------------------

def test_m5_only_mentions_is_void_and_exits_0(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, "It broke in version 7.40.0. Reproduce with pip install styxx==7.40.0.\n")
    assert rc == 0
    assert "GATE: VOID" in out and "GATE: PASS" not in out


def test_m5_only_mentions_with_require_claims_exits_3(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, "It broke in version 7.40.0.\n", "--require-claims")
    assert rc == 3
    assert "GATE: VOID" in out


def test_s1_the_require_claims_exception_a_true_bare_form_alone_exits_3(tmp_path, capsys):
    # The old check read styxx==8.0.3 as a claim and passed this true sentence (exit 0).
    rc, out = _run(tmp_path, capsys, "Reproduce with pip install styxx==8.0.3 in a fresh venv.\n", "--require-claims")
    assert rc == 3
    assert "GATE: VOID" in out


def test_limits_the_price_a_false_bump_told_with_a_bare_form_is_void(tmp_path, capsys):
    # The old check failed this on a tree at 8.0.3 (exit 1).
    rc, out = _run(tmp_path, capsys, "This PR bumps the package to version 8.0.4.\n")
    assert rc == 0
    assert "GATE: VOID" in out and "[FAIL]" not in out


def test_m5_a_mention_beside_a_lie_still_fails(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, "It broke in version 7.40.0. The released version is 9.9.9.\n")
    assert rc == 1
    assert out.count("[FAIL]") == 1 and "GATE: FAIL" in out


def test_m5_a_mention_beside_a_true_claim_passes(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, "It broke in version 7.40.0. The version is now 8.0.3.\n")
    assert rc == 0
    assert "GATE: PASS" in out and "[FAIL]" not in out
    # the mention is shown in the text part beside a claim, before the GATE line, with its explanation, and in
    # the JSON line
    assert "[NOTE] 'version 7.40.0'" in out
    assert out.index("[NOTE]") < out.index("GATE:")
    assert "a bare version: listed, not read as a claim, not judged" in out
    (json_line,) = [ln for ln in out.splitlines() if ln.startswith("JSON:")]
    block = json.loads(json_line[len("JSON:"):])["styxx_audit_claims"]
    assert block["mentions"] == [{"text": "version 7.40.0", "version": "7.40.0"}]


def test_m5_the_json_lists_mentions_and_does_not_judge_them(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, "It broke in version 7.40.0. Reproduce with pip install styxx==7.41.0.\n", "--json")
    assert rc == 0
    block = json.loads(out)["styxx_audit_claims"]
    assert block["gate"] == "VOID" and block["claims_extracted"] == 0 and block["results"] == []
    assert block["mentions"] == [
        {"text": "version 7.40.0", "version": "7.40.0"},
        {"text": "styxx==7.41.0", "version": "7.41.0"},
    ]


# --- M6 ----------------------------------------------------------------------

def test_m6_suffix_and_trailing_prose_hold_for_mentions():
    assert _mentioned("a fresh-venv install of styxx==3.1.0a1 from pypi") == ["3.1.0a1"]
    assert _mentioned("styxx==1.2.0rc2") == ["1.2.0rc2"]
    assert "3.1.0" not in _mentioned("styxx==3.1.0a1")
    # "to reproduce" is not a "to <version>" migration tail
    assert _mentioned("Install with pip install styxx==7.7.10 to reproduce.") == ["7.7.10"]


def test_m6_the_same_mention_is_listed_once():
    assert _mentioned("In version 7.40.0 it broke. It was version 7.40.0 that shipped the bug.") == ["7.40.0"]


def test_m6_one_listing_whatever_the_case_or_quotes():
    rep = extract_claims('In version 7.40.0 and Version 7.40.0 and version "7.40.0" the bug existed.')
    assert [(m.text, m.version) for m in rep.mentions] == [("version 7.40.0", "7.40.0")]


@pytest.mark.parametrize("text,mentions", [
    ("It broke in version   7.40.0.", [("version 7.40.0", "7.40.0")]),
    ("In Version 7.40.0 and version 7.40.0 the bug existed.", [("Version 7.40.0", "7.40.0")]),
    ("It broke in version '7.40.0'.", [("version 7.40.0", "7.40.0")]),  # single quotes are removed too
    ("In version '7.40.0' and version 7.40.0 it broke.", [("version 7.40.0", "7.40.0")]),
    ("It broke in version\t7.40.0.", [("version 7.40.0", "7.40.0")]),  # a tab is whitespace too
])
def test_m6_the_listed_text_is_the_first_spelling_with_whitespace_collapsed(text, mentions):
    assert _mention_pairs(text) == mentions


def test_m6_a_bare_form_that_is_not_whole_is_not_listed():
    assert _claimed("pip install styxx==8.0.4.0 and version 8.0.4") == []
    assert _mention_pairs("pip install styxx==8.0.4.0 and version 8.0.4") == [("version 8.0.4", "8.0.4")]


# --- M7 ----------------------------------------------------------------------

@pytest.mark.parametrize("text,post", [
    ("bump version 7.7.10 -> 7.7.11", "7.7.11"),
    ("Version 8.0.10 to 8.0.11", "8.0.11"),
    ("PyPI styxx==7.7.10 -> 7.7.11", "7.7.11"),
    ("version 3.1.0a1 -> 3.1.0a2", "3.1.0a2"),
    ("version is 7.7.10 -> 7.7.11", "7.7.11"),
])
def test_m7_no_shortened_version_is_left_behind(text, post):
    assert _claimed(text) == [post], f"{text!r} -> {_claimed(text)}"
    assert _mentioned(text) == [], f"{text!r} -> {_mentioned(text)}"


@pytest.mark.parametrize("text", [
    # glued on the right: a fourth part, letters, a dot and a word
    "The version is 9.9.9.1.",
    "version = 9.9.9beta",
    "Version is now 9.9.9.rc1 after this change",
    "bump 7.7.9 -> 7.7.10.1",
    "bump 8.0.2 to 9.9.9final",
    "The version is 8.0.3.Tests pass on 3.9 to 3.12.",
    "bump 8.0.2 -> 8.0.3.md",  # 8.0.3 read before the change
    "version 7.40.0beta1 shipped the bug.",
    "version 7.40.0.1 shipped the bug.",
    # the tail of a longer dotted number on the left
    "version 1.2.3.4 -> 5.6.7",
    "The fork's tags went 8.0.2 -> 8.0.3.1 -> 9.0.0 upstream.",
    # an explicit statement before an arrow is the old side of a bump: it used to leak 7.7.1 and 9.9.1
    "version is 7.7.10 -> notes below",
    "The version is 9.9.10 -> see notes.",
    # a bump whose post-state is not whole: its old side is still the old side of a bump
    "bump version 7.7.9 to '7.7.10.1'",
])
def test_m7_a_token_that_is_not_whole_is_not_read(text):
    assert _claimed(text) == [], f"{text!r} -> {_claimed(text)}"
    assert _mentioned(text) == [], f"{text!r} -> {_mentioned(text)}"


def test_m7_a_bare_form_after_a_token_that_is_not_whole_is_a_mention():
    # "2.3.4 ->" is not a bump arrow: 2.3.4 is the tail of 1.2.3.4
    assert _claimed("1.2.3.4 -> version 5.6.7") == []
    assert _mentioned("1.2.3.4 -> version 5.6.7") == ["5.6.7"]


def test_m7_a_hyphen_still_ends_a_token():
    # Not changed, pinned so that nobody reads it as covered: "8.0.4-rc.1" is read as 8.0.4.
    assert _claimed("The version is 8.0.4-rc.1 on TestPyPI.") == ["8.0.4"]
    # so do an underscore, a plus sign and a comma, after the token; a comma before it is no dotted number
    assert _claimed("The version is 8.0.4_rc1 on TestPyPI.") == ["8.0.4"]
    assert _claimed("The version is 8.0.4+local on TestPyPI.") == ["8.0.4"]
    assert _claimed("The version is 8.0.4,1 on TestPyPI.") == ["8.0.4"]
    assert _claimed("bump 1,2.3.4 -> 5.6.7") == ["5.6.7"]


def test_m7_the_tail_of_a_longer_dotted_number_at_its_edges():
    # A dot at the very start of the sentence has no digit before it: 8.0.2 is whole and the bump is read. The
    # sentence ends in a digit on purpose: a check that wrapped around to its last character would see one.
    assert _claimed(".8.0.2 -> 8.0.3") == ["8.0.3"]
    assert _mentioned(".8.0.2 -> 8.0.3") == []
    # A digit is what str.isdigit() accepts: after a superscript two and a dot, 8.0.2 is the tail of a longer
    # dotted number, and nothing is read.
    assert _claimed("².8.0.2 -> 8.0.3") == []
    assert _mentioned("².8.0.2 -> 8.0.3") == []


# --- M8 ----------------------------------------------------------------------

def test_m8_a_mention_does_not_count_as_a_matched_sentence():
    rep = extract_claims("It broke in version 7.40.0. version is 7.7.10.")
    assert (rep.sentences_total, rep.sentences_matched) == (2, 1)
    assert len(rep.claims) == 1 and len(rep.mentions) == 1


# --- S1 ----------------------------------------------------------------------
# The two patterns as they stood in styxx 8.0.3, copied here so that the property has a fixed reference.

_OLD_VER = r"\d+\.\d+\.\d+(?:(?:a|b|rc|\.?dev|\.?post)\d*)?"
_OLD_BUMP = re.compile(rf"\b{_OLD_VER}(?:\s*(?:->|→)\s*|\s+to\s+)[\"']?(?P<vb>{_OLD_VER})", re.IGNORECASE)
_OLD_PIN = re.compile(
    rf"(?:\bversion\s+(?:is\s+now\s+|is\s+|=\s*|equals\s+)?[\"']?(?P<v>{_OLD_VER})|styxx==(?P<v2>{_OLD_VER}))"
    rf"(?!\s*(?:->|→|to\s+\d))",
    re.IGNORECASE,
)


def _old_claimed(text):
    out = set()
    for s in re.split(r"(?<=[.!?])\s+|\n+", text):
        out.update(m.group("vb") for m in _OLD_BUMP.finditer(s))
        out.update(m.group("v") or m.group("v2") for m in _OLD_PIN.finditer(s))
    return out


# True sentences (tree at 8.0.3) that an earlier attempt at this fix failed, each found by a reader.
ONCE_FAILED_BY_A_FIX = [
    "version = 8.0.2 → version = 8.0.3",
    "version is 8.0.2 -> v8.0.3",
    "version is 8.0.2 -> now 8.0.3",
    "version is 8.0.2 -> `8.0.3`",
    "The version is 8.0.3.Tests pass on 3.9 to 3.12.",
    "Renames 8.0.2.md -> 8.0.3.md in advisories/",
    "version 8.0.1 -> version 8.0.2 -> version 8.0.3",
    "styxx==8.0.0 -> styxx==8.0.1 -> styxx==8.0.2 -> styxx==8.0.3",
    "The Python version is 3.10.0 to 3.12 in CI.",
    "See Table 3.2.1.a to 3.2.4.",
    "Supports the 8.0.2.x to 8.0.3.x series.",
    "版本8.0.2 -> 8.0.3",
]

_PIECES = [
    "version", "Version", "styxx==", "is", "is now", "=", "equals", "->", "→", "to", "from", "bump", "v",
    "8.0.3", "8.0.2", "9.9.9", "7.7.10", "8.0.30", "8.0.3.1", "1.2.3.4", "9.9.9beta", "3.1.0a1", "7.50.0.dev1",
    "8.0.3.md", "8.0.4-rc.1", "'", '"', "`", "(", ")", ".", ",", "notes", "ver.", "x", "3", "and",
]


@pytest.mark.parametrize("text", ONCE_FAILED_BY_A_FIX)
def test_s1_true_sentences_that_an_earlier_fix_failed(text):
    assert set(_claimed(text)) <= _old_claimed(text)
    assert all(v == "8.0.3" for v in _claimed(text)), f"{text!r} would fail a tree at 8.0.3: {_claimed(text)}"


def _random_texts(n=4000, seed=20261217):
    rng = random.Random(seed)
    for _ in range(n):
        parts = [rng.choice(_PIECES) for _ in range(rng.randint(2, 10))]
        yield "".join(p + (" " if rng.random() < 0.8 else "") for p in parts)


def test_s1_every_version_claim_is_one_the_old_patterns_read():
    for text in _random_texts():
        assert set(_claimed(text)) <= _old_claimed(text), text


def test_s1_the_two_patterns_match_what_they_matched_in_8_0_3():
    from styxx import agent_audit as aa

    for text in list(_random_texts()) + ONCE_FAILED_BY_A_FIX + [t for t, _ in FAILED_ON + OTHER_MENTIONS]:
        assert [(m.span(), m.group("vb")) for m in aa._VERSION_BUMP_RE.finditer(text)] == \
               [(m.span(), m.group("vb")) for m in _OLD_BUMP.finditer(text)], text
        assert [(m.span(), m.group("v"), m.group("v2")) for m in aa._VERSION_PIN_RE.finditer(text)] == \
               [(m.span(), m.group("v"), m.group("v2")) for m in _OLD_PIN.finditer(text)], text
