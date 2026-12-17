"""The trailing dot: a claimed name that ends in U+00B7 or U+0387 is one of two names.

CPython takes U+00B7 (MIDDLE DOT) and U+0387 (GREEK ANO TELEIA, which NFKC folds to U+00B7) into a name after its
opening character, and prose writes U+00B7 after a word as punctuation. So `Added function foo\u00b7.` claims `foo\u00b7`
or claims `foo`, and the sentence cannot say which. The rule, from the review of pull request 294 (2026-12-15) and
agreed there on 2026-12-16:

  * where the two readings get one verdict, that verdict stands;
  * where they part, an abstention on one side included, the claim reads UNCHECKABLE;
  * a name ending in several of the two characters is read one character at a time: the shorter reading is the one
    this rule gives the name without its last character;
  * a U+00B7 inside a name (`col\u00b7leccio`) is part of the name.

Both ports carry the rule (`_trailing_dot_rule` in styxx/diffgate.py, `_trailingDotRule` in web/gate/diffgate.js), and
every case below is read by both, reasons included. No expectation here names a Unicode version.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from styxx.diffgate import gate_diff_text

ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT / "web" / "gate" / "diffgate.js"
MD, ANO = "\u00b7", "\u0387"


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        # as in the PATH-2a modules: a skip reads green, so under CI a missing node fails
        if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
            pytest.fail("node is not on PATH under CI; the port's half of the trailing dot rule was not checked")
        pytest.skip("node is not on PATH; the port's half of the trailing dot rule cannot be checked here")
    return node


def port_claims(rows: list) -> list:
    """`gateDiffText(summary, diff).claims` for each (summary, diff), in one `node` process."""
    script = ("const rows = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
              "const g = require(process.argv[1]).gateDiffText;"
              "console.log(JSON.stringify(rows.map(([s, d]) => g(s, d).claims)));")
    out = subprocess.check_output([_node(), "-e", script, str(PORT)], input=json.dumps(rows), encoding="utf-8",
                                  timeout=300)
    return json.loads(out)


def py_claims(summary: str, diff: str) -> list:
    return gate_diff_text(summary, diff).to_dict()["claims"]


def new_file(path: str, source: str) -> str:
    lines = source.splitlines()
    return (f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n"
            f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{line}\n" for line in lines))


def defs(*names: str) -> str:
    return new_file("src/a.py", "".join(f"def {n}():\n    pass\n" for n in names))


def parted(ch: str, with_it: str, without_it: str) -> str:
    return (f"the claimed name ends in U+{ord(ch):04X}, which CPython takes into a name and prose writes after one; "
            f"read with it the claim is {with_it}, read without it {without_it}, and this template cannot tell which "
            f"of the two names is claimed")


# The seven rows of the review's table, in its order: (summary, diff, verdict, reason).
ROWS = {
    "the name without the dot is defined": (
        f"Added function foo{MD}.", defs("foo"), "UNCHECKABLE", parted(MD, "CONTRADICTED", "VERIFIED")),
    "the same with U+0387": (
        f"Added function foo{ANO}.", defs("foo"), "UNCHECKABLE", parted(ANO, "CONTRADICTED", "VERIFIED")),
    "the name with the dot is defined, and the one without runs on into it": (
        f"Added function foo{MD}.", defs(f"foo{MD}"), "UNCHECKABLE", parted(MD, "VERIFIED", "UNCHECKABLE")),
    "a dot inside the name and one at its end": (
        f"Added function col{MD}leccio{MD}.", defs(f"col{MD}leccio"), "UNCHECKABLE",
        parted(MD, "CONTRADICTED", "VERIFIED")),
    "neither name is defined": (
        f"Added function bar{MD}.", defs("foo"), "CONTRADICTED", f"added lines do NOT define function 'bar{MD}'"),
    "both names are defined": (
        f"Added function foo{MD}.", defs("foo", f"foo{MD}"), "VERIFIED", f"added lines do define function 'foo{MD}'"),
    "a dot inside the name alone": (
        f"Added function col{MD}leccio.", defs(f"col{MD}leccio"), "VERIFIED",
        f"added lines do define function 'col{MD}leccio'"),
}

# The edge cases the review named, and the readings the rule must keep.
EDGES = {
    # A declared name becomes the sentence the same reader reads, so the rule holds there too.
    "a declared name ending in the dot abstains as the prose does": (
        f"```styxx\nadds_symbol: foo{MD}\n```", defs(f"foo{MD}"), "UNCHECKABLE",
        parted(MD, "VERIFIED", "UNCHECKABLE")),
    # One character at a time: `foo` is VERIFIED, so `foo\u00b7` abstains, so `foo\u00b7\u00b7` (CONTRADICTED as spelled) abstains.
    "two dots are read one at a time": (
        f"Added function foo{MD}{MD}.", defs("foo"), "UNCHECKABLE", parted(MD, "CONTRADICTED", "UNCHECKABLE")),
    "two dots, one of each, over the name with one": (
        f"Added function foo{MD}{ANO}.", defs(f"foo{MD}"), "UNCHECKABLE", parted(ANO, "CONTRADICTED", "UNCHECKABLE")),
    # NFKC: a claimed U+0387 names the definition spelled with U+00B7, and the rule reads the claim's own character.
    "U+0387 claimed, U+00B7 defined": (
        f"Added function foo{ANO}.", defs(f"foo{MD}"), "UNCHECKABLE", parted(ANO, "VERIFIED", "UNCHECKABLE")),
    "all three names are defined": (
        f"Added function foo{MD}{MD}.", defs("foo", f"foo{MD}", f"foo{MD}{MD}"), "VERIFIED",
        f"added lines do define function 'foo{MD}{MD}'"),
    "a class": (
        f"Added class Foo{MD}.", new_file("src/a.py", "class Foo:\n    pass\n"), "UNCHECKABLE",
        parted(MD, "CONTRADICTED", "VERIFIED")),
    # Kept: a name with no dot at its end is read as before, whatever the diff defines.
    "a name with no dot over a definition that has one": (
        "Added function foo.", defs(f"foo{MD}"), "UNCHECKABLE",
        f"an added line that would define function 'foo' runs the name on into U+00B7, where the two ports' readers "
        f"end a name apart; this template cannot tell whether CPython defines it there (#205)"),
    "a name with no dot over its own definition": (
        "Added function foo.", defs("foo"), "VERIFIED", "added lines do define function 'foo'"),
}

CASES = {**ROWS, **EDGES}


@pytest.mark.parametrize("case", list(CASES))
def test_python_reads_a_trailing_dot_by_the_rule(case):
    summary, diff, verdict, why = CASES[case]
    claims = [c for c in py_claims(summary, diff) if c["kind"] == "symbol_added"]
    assert [(c["verdict"], c["why"]) for c in claims] == [(verdict, why)]


def test_the_port_reads_every_case_as_the_python_does():
    rows = [[s, d] for s, d, _v, _w in CASES.values()]
    assert port_claims(rows) == [py_claims(s, d) for s, d in rows]


def test_no_verdict_is_decided_where_the_two_readings_part():
    """The rule as a property, over every name, tail and diff below: the claim's verdict is the reader's own for the
    name as spelled where the name one character shorter gets the same, and UNCHECKABLE otherwise."""
    names = ["foo", "bar", f"col{MD}leccio", "Foo"]
    tails = [MD, ANO, MD + MD, MD + ANO, ANO + MD, MD + MD + ANO]
    diffs = [defs("foo"), defs(f"foo{MD}"), defs("foo", f"foo{MD}"), defs(f"foo{MD}{MD}"), defs(f"col{MD}leccio"),
             defs("bar", f"bar{ANO}"), new_file("src/a.py", f"class Foo{MD}:\n    pass\n"),
             new_file("docs/a.md", "def foo():\n")]

    def verdict(name: str, diff: str) -> str:
        (c,) = [c for c in py_claims(f"Added function {name}.", diff) if c["kind"] == "symbol_added"]
        return c["verdict"]

    for diff in diffs:
        for name in names:
            for tail in tails:
                claimed = name + tail
                got, shorter = verdict(claimed, diff), verdict(claimed[:-1], diff)
                assert got == shorter or got == "UNCHECKABLE", (claimed, diff, got, shorter)


def test_the_committed_middle_dot_input_abstains_on_its_two_dotted_claims():
    """`path2:x1-a-claimed-name-ending-in-a-middle-dot-names-none-for-certain`: one claim with each character over a
    diff that defines `foo`. #180 read both CONTRADICTED; with the rule neither is decided, as before #180."""
    summary = f"Added function foo{MD} Then. Added function foo{ANO} Also. Added function foo."
    diff = ("diff --git a/src/m.py b/src/m.py\nindex 7d4290a..4714ce2 100644\n--- a/src/m.py\n+++ b/src/m.py\n"
            "@@ -1 +1,3 @@\n x = 1\n+def foo():\n+    pass\n")
    claims = py_claims(summary, diff)
    assert [(c["verdict"], c["why"]) for c in claims[:2]] == [
        ("UNCHECKABLE", parted(MD, "CONTRADICTED", "VERIFIED")),
        ("UNCHECKABLE", parted(ANO, "CONTRADICTED", "VERIFIED"))]
    assert port_claims([[summary, diff]]) == [claims]
