# -*- coding: utf-8 -*-
"""CI-gate semantics for `styxx audit-claims`.

The command turns the agent-self-report falsifier into a one-line merge gate:
    styxx audit-claims pr_body.md --repo . || exit 1

Exit-code contract (the gate):
  0  no extracted claim failed or errored. This includes a report with no
     extractable claim: the gate is then VOID (nothing was verified, not a PASS),
     and still exits 0 unless --require-claims is given
  1  at least one claim contradicted by substrate, or a check errored
  2  input error (missing file/repo)
  3  the gate is VOID (no claim extracted) and --require-claims was given
"""
from __future__ import annotations

import json

from styxx.cli import main


def _repo(tmp_path):
    (tmp_path / "pyproject.toml").write_text('version = "7.7.10"\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text("## 7.7.10\n- shipped\n", encoding="utf-8")
    return tmp_path


def test_gate_passes_on_true_report(tmp_path, capsys):
    repo = _repo(tmp_path)
    report = repo / "pr.md"
    report.write_text(
        'version is 7.7.10. The file CHANGELOG.md contains "shipped". '
        "This work is excellent.\n",
        encoding="utf-8",
    )
    rc = main(["audit-claims", str(report), "--repo", str(repo)])
    assert rc == 0
    assert "GATE: PASS" in capsys.readouterr().out


def test_gate_fails_on_a_lie(tmp_path, capsys):
    repo = _repo(tmp_path)
    report = repo / "pr.md"
    report.write_text("The shipped version is 9.9.9.\n", encoding="utf-8")
    rc = main(["audit-claims", str(report), "--repo", str(repo)])
    assert rc == 1
    out = capsys.readouterr().out
    assert "GATE: FAIL" in out
    assert "[FAIL]" in out


def test_missing_file_is_input_error(tmp_path):
    rc = main(["audit-claims", str(tmp_path / "nope.md"), "--repo", str(tmp_path)])
    assert rc == 2


def test_no_checkable_claims_is_void_not_pass(tmp_path, capsys):
    repo = _repo(tmp_path)
    report = repo / "pr.md"
    report.write_text("This is a great and robust change. We are confident.\n", encoding="utf-8")
    rc = main(["audit-claims", str(report), "--repo", str(repo)])
    assert rc == 0  # gate fails on checkable lies, not on absence of claims
    out = capsys.readouterr().out
    assert "no checkable claims found" in out
    assert "GATE: VOID" in out
    assert "GATE: PASS" not in out


def test_json_mode_is_parseable_and_carries_gate(tmp_path, capsys):
    repo = _repo(tmp_path)
    report = repo / "pr.md"
    report.write_text("The shipped version is 9.9.9.\n", encoding="utf-8")
    rc = main(["audit-claims", str(report), "--repo", str(repo), "--json"])
    assert rc == 1
    payload = json.loads(capsys.readouterr().out)
    block = payload["styxx_audit_claims"]
    assert block["gate"] == "FAIL"
    assert block["failed"] == 1
    assert block["results"][0]["verdict"] == "FAIL"


# --- zero extracted claims is VOID, never PASS ------------------------------

# Five false statements in shapes the closed template set does not extract:
# a made-up commit hash, a file that does not exist, a count of passed tests, a
# fix to a file that does not exist, a merged pull request that does not exist.
_FALSE_BUT_UNEXTRACTABLE = (
    "This was fixed in commit 3f9a1c7d2b. "
    "The file docs/ghost_guide.md exists in the repository. "
    "All 412 tests passed. "
    "The fix is in src/nowhere/ghost_module.py. "
    "Pull request #98765 was merged into main.\n"
)

_VOID_LINE = (
    "  GATE: VOID \u2014 no checkable claims extracted; "
    "nothing was verified (not a PASS)"
)


def _run(tmp_path, capsys, text, *extra):
    repo = _repo(tmp_path)
    report = repo / "pr.md"
    report.write_text(text, encoding="utf-8")
    rc = main(["audit-claims", str(report), "--repo", str(repo), *extra])
    return rc, capsys.readouterr().out


def test_unextractable_false_report_is_void_in_text(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, _FALSE_BUT_UNEXTRACTABLE)
    assert rc == 0
    assert _VOID_LINE in out.splitlines()
    assert "(no checkable claims found" in out
    assert "GATE: PASS" not in out


def test_unextractable_false_report_is_void_in_json(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, _FALSE_BUT_UNEXTRACTABLE, "--json")
    assert rc == 0
    block = json.loads(out)["styxx_audit_claims"]
    assert block["gate"] == "VOID"
    assert block["gate_reason"] == "no_claims_extracted"
    assert block["claims_extracted"] == 0


def test_require_claims_exits_3_on_void(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, _FALSE_BUT_UNEXTRACTABLE, "--require-claims")
    assert rc == 3
    assert _VOID_LINE in out.splitlines()
    rc, out = _run(tmp_path, capsys, _FALSE_BUT_UNEXTRACTABLE, "--require-claims", "--json")
    assert rc == 3
    assert json.loads(out)["styxx_audit_claims"]["gate"] == "VOID"


def test_require_claims_keeps_fail_at_exit_1(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, "The shipped version is 9.9.9.\n", "--require-claims")
    assert rc == 1
    assert "GATE: FAIL" in out


def test_require_claims_keeps_pass_at_exit_0(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, "version is 7.7.10.\n", "--require-claims")
    assert rc == 0
    assert "GATE: PASS" in out
    assert "VOID" not in out


def test_json_gate_reason_for_pass_and_fail(tmp_path, capsys):
    rc, out = _run(tmp_path, capsys, "version is 7.7.10.\n", "--json")
    assert rc == 0
    block = json.loads(out)["styxx_audit_claims"]
    assert (block["gate"], block["gate_reason"]) == ("PASS", "all_extracted_claims_verified")
    rc, out = _run(tmp_path, capsys, "The shipped version is 9.9.9.\n", "--json")
    assert rc == 1
    block = json.loads(out)["styxx_audit_claims"]
    assert (block["gate"], block["gate_reason"]) == ("FAIL", "claim_contradicted")


def test_errored_check_fails_the_gate_and_says_so(tmp_path, capsys):
    # the report names a pdf the repo does not hold: the check cannot run
    rc, out = _run(tmp_path, capsys, "doc.pdf has 3 pages\n")
    assert rc == 1
    assert ("  GATE: FAIL — a check errored; the claim could not be verified"
            in out.splitlines())
    assert "contradicts substrate" not in out
    rc, out = _run(tmp_path, capsys, "doc.pdf has 3 pages\n", "--json")
    assert rc == 1
    block = json.loads(out)["styxx_audit_claims"]
    assert (block["gate"], block["gate_reason"]) == ("FAIL", "check_errored")
    assert (block["failed"], block["errored"]) == (0, 1)
