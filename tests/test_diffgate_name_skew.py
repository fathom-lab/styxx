"""The name table: where a name's extent depends on the Unicode version, neither reader decides.

`styxx/diffgate.py` reads a name with `str.isidentifier()`, `web/gate/diffgate.js` with `\\p{XID_Start}` and
`\\p{XID_Continue}`. Those tables follow the runtime's Unicode version (13.0 on CPython 3.9, 16.0 on CPython 3.14 and
Node 24.13.0, 17.0 on Node 22.23.5), so one claim over one diff read differently by interpreter. Both ports now carry
one list, `_NAME_SKEW_RANGES`: every code point that may continue a name at the ceiling (Unicode 17.0) and not at the
floor (13.0). Each reads a name with its runtime's table plus the list, and abstains on a symbol or tests claim where
the claimed name, or the name of an added `def` or `class` line, holds a listed code point.

What is held here, on whichever interpreter and `node` run it (CI runs six interpreters):

  * the two ports and the bookmarklet's source carry one string, and it is the pinned one;
  * this runtime's table, less the list, is the floor exactly, in Python and in `node`. A runtime that knows an
    identifier character in neither set fails here, with what to run (web/gate/differential/name_skew.py);
  * the five inputs that read differently by interpreter before the list (pull request 294, 2026-12-15), and a sixth
    the list also moved, get the pinned reading, the same in both ports, reasons included;
  * the rule itself, case by case, and the readings it must not move.

The expectations name no Unicode version of the running interpreter: every assertion below is the same on all of them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from styxx import diffgate as D
from styxx.declare import canonical_sentence
from styxx.diffgate import gate_diff_text

ROOT = Path(__file__).resolve().parents[1]
PORT = ROOT / "web" / "gate" / "diffgate.js"
BOOKMARKLET_SRC = ROOT / "web" / "gate" / "bookmarklet_src.js"
FIXTURE = ROOT / "tests" / "fixtures" / "path2a_repros.json"

_spec = importlib.util.spec_from_file_location("_name_skew", ROOT / "web" / "gate" / "differential" / "name_skew.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

LISTED = S.parse(D._NAME_SKEW_RANGES)
MOVE = ("run `python web/gate/differential/name_skew.py --check`, then follow that file's first lines to move the "
        "list in both ports in one commit")


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        # as in the PATH-2a modules: a skip reads green, so under CI a missing node fails
        if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
            pytest.fail("node is not on PATH under CI; the port's half of the name table was not checked")
        pytest.skip("node is not on PATH; the port's half of the name table cannot be checked here")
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


def change(path: str, removed: list, added: list) -> str:
    return (f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
            f"@@ -1,{len(removed) + 1} +1,{len(added) + 1} @@\n x = 1\n"
            + "".join(f"-{x}\n" for x in removed) + "".join(f"+{x}\n" for x in added))


FOO = new_file("src/a.py", "def foo():\n    pass\n")
CLAIMED = "the claimed name holds {}, which may continue a name only since a Unicode version after 13.0"
DEFINED = "an added `def` or `class` line holds {} in its name, which may continue a name only since a Unicode version"


# ---- the list ---------------------------------------------------------------------------------------------------

def test_both_ports_and_the_bookmarklet_source_carry_one_list():
    py = S.python_list()
    assert py == D._NAME_SKEW_RANGES, "name_skew.py reads another string than the module holds"
    assert S.port_list(PORT) == py, f"web/gate/diffgate.js carries another list than styxx/diffgate.py; {MOVE}"
    assert S.port_list(BOOKMARKLET_SRC) == py, "bookmarklet_src.js is not built from this diffgate.js"
    assert hashlib.sha256(py.encode("ascii")).hexdigest() == S.LIST_SHA, f"the list moved without its pin; {MOVE}"


def test_the_list_is_sorted_ranges_that_neither_touch_nor_overlap():
    """One spelling of one set: the string is what `name_skew.py --list` prints, so a hand edit shows."""
    pairs = []
    for r in D._NAME_SKEW_RANGES.split():
        a, _, b = r.partition("-")
        assert a == a.upper() and b == b.upper() and len(a) >= 4 and (not b or len(b) >= 4), r
        pairs.append((int(a, 16), int(b or a, 16)))
    assert all(a <= b for a, b in pairs)
    assert all(pairs[i][1] + 1 < pairs[i + 1][0] for i in range(len(pairs) - 1))
    assert (len(pairs), len(LISTED)) == (116, 14806)
    assert S.text(S.ranges(LISTED)) == D._NAME_SKEW_RANGES
    assert not any(cp < 0x80 for cp in LISTED), "no ASCII character is in question"


def test_the_pattern_and_the_set_hold_the_list_and_nothing_else():
    """The Python reads the list two ways, a pattern over a name and a set per character: both are the list."""
    assert D._NAME_SKEW_SET == {chr(cp) for cp in LISTED}
    hit = {cp for cp in range(sys.maxunicode + 1) if D._NAME_SKEW.match(chr(cp))}
    assert hit == set(LISTED)


def test_this_interpreters_name_table_is_the_floor_and_the_list():
    """Unicode takes no code point out of XID_Continue, so on every runtime from the floor to the ceiling the table
    less the list is the floor's table. A newer runtime than the ceiling fails here until the list is moved."""
    table = S.python_table()
    rest, ok = S.beyond(table, LISTED)
    assert ok, (f"{table['runtime']} (Unicode {table['unicode']}) knows {len(rest)} code points that may continue a "
                f"name outside the list, and the floor has {S.FLOOR_COUNT}: an identifier character is in neither "
                f"set, or the floor moved; {MOVE}")
    # a listed code point this interpreter lets start a name is one the list lets start a name on every runtime
    assert all(cp in LISTED or cp in rest for cp in range(0x110000) if chr(cp).isidentifier())


def test_nodes_name_table_is_the_floor_and_the_list():
    _node()
    table = S.node_table()
    rest, ok = S.beyond(table, LISTED)
    assert ok, (f"{table['runtime']} (Unicode {table['unicode']}) knows {len(rest)} code points that may continue a "
                f"name outside the list, and the floor has {S.FLOOR_COUNT}; {MOVE}")


def test_the_script_that_moves_the_list_checks_clean():
    assert S.check() == 0


# ---- a name's extent is one extent on every runtime ---------------------------------------------------------------

@pytest.mark.parametrize("text,start,extent", [
    ("foo\u30fbbar baz", 0, "foo\u30fbbar"),            # U+30FB continues a name since 15.1
    ("fo\U000105c0 x", 0, "fo\U000105c0"),              # U+105C0 is a letter since 16.0
    ("fo\U00011db0o.", 0, "fo\U00011db0o"),             # U+11DB0 is a letter since 17.0
    ("\u1c89foo(", 0, "\u1c89foo"),                     # a listed letter starts a name
    ("\u30fbx", 0, "\u30fbx"),                          # and so does a listed code point that only continues one
    ("a\u200c\u200db ", 0, "a\u200c\u200db"),
    ("caf\u00e9 x", 0, "caf\u00e9"),                    # the floor's table reads as it did
    ("col\u00b7leccio)", 0, "col\u00b7leccio"),
    ("1abc", 0, ""),
    ("x 1abc", 2, ""),
    ("", 0, ""),
])
def test_a_name_is_read_to_one_extent_on_every_runtime(text, start, extent):
    assert D._identifier_at(text, start) == extent


def test_a_listed_name_is_bound_as_spelled_and_named_by_code_point():
    assert D._bound_name("\ufb01nd") == "find"
    assert D._bound_name("foo\uff65") == "foo\uff65"     # NFKC maps U+FF65 to U+30FB; no runtime is asked to
    assert D._name_skew("foo\U000105c0\u30fb") == "U+105C0"
    assert D._name_skew("caf\u00e9") is None


# ---- the inputs that read differently by interpreter ---------------------------------------------------------------

U = "UNCHECKABLE"
# id in tests/fixtures/path2a_repros.json -> per claim: kind, verdict, the start of the reason
SPLIT = {
    "path2:x1-the-name-table-is-unicode-15-for-both-ports-a-katakana-middle-dot": [
        ("symbol_added", U, CLAIMED.format("U+30FB")),
        ("tests_added", U, DEFINED.format("U+30FB")),
        ("tests_added", U, DEFINED.format("U+30FB"))],
    "path2:x1-the-name-table-is-unicode-15-for-both-ports-a-zero-width-joiner": [
        ("symbol_added", U, CLAIMED.format("U+200D")),
        ("symbol_added", U, DEFINED.format("U+200D"))],
    "path2:x1-the-name-table-is-unicode-15-for-both-ports-a-letter-unicode-16-added": [
        ("symbol_added", U, CLAIMED.format("U+1C89")),
        ("tests_added", U, DEFINED.format("U+1C89"))],
    "path2:y3-a-claimed-name-running-into-a-unicode-16-letter": [
        ("symbol_added", U, CLAIMED.format("U+105C0")),
        ("symbol_added", U, "VERIFIED withheld by PATH-2a (#101): ")],
    "path2:y3-a-symbol-definition-running-into-a-skew-letter-defines-nothing-for-the-prefix": [
        ("symbol_added", U, DEFINED.format("U+200C")),
        ("symbol_added", U, CLAIMED.format("U+200C"))],
    # not one of the five: CPython reads `def test_a<U+200C>b():` as a test from 3.13 on and as an error before
    "path2:y3-a-test-name-holding-a-zero-width-non-joiner": [
        ("tests_added", U, DEFINED.format("U+200C")),
        ("tests_added", U, DEFINED.format("U+200C"))],
}


def _split_rows() -> list:
    cases = {c["id"]: c for c in json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]}
    assert set(SPLIT) <= set(cases), sorted(set(SPLIT) - set(cases))
    return [(i, cases[i]["summary"], cases[i]["diff"]) for i in SPLIT]


@pytest.mark.parametrize("cid,summary,diff", _split_rows(), ids=[i.split(":", 1)[1] for i in SPLIT])
def test_python_reads_each_split_input_one_way(cid, summary, diff):
    got = py_claims(summary, diff)
    assert [(c["kind"], c["verdict"]) for c in got] == [(k, v) for k, v, _w in SPLIT[cid]], got
    for c, (_k, _v, why) in zip(got, SPLIT[cid]):
        assert c["why"].startswith(why), c["why"]
    for strict in (False, True):                           # nothing is decided, so nothing fails in either mode
        assert gate_diff_text(summary, diff, strict=strict).verdict == ("FAIL" if strict else "PASS")


def test_the_port_reads_each_split_input_as_the_python_does():
    rows = _split_rows()
    ported = port_claims([[s, d] for _i, s, d in rows])
    for (cid, s, d), claims in zip(rows, ported):
        assert claims == py_claims(s, d), cid


# ---- the rule -------------------------------------------------------------------------------------------------------

# one code point from each Unicode version after the floor: 14.0, 15.0, 15.1 (two), 16.0 (two), 17.0; and the
# half-width form NFKC maps to U+30FB
ONE_PER_VERSION = ["\u2c2f", "\u0cf3", "\u30fb", "\u200c", "\U000105c0", "\u1c89", "\U00011db0", "\uff65"]

RULE = {
    # a listed code point inside, at the end of, right after and at the start of a claimed name
    "claimed-inside": ("Added function foo\u30fbbar.", FOO, [(U, CLAIMED.format("U+30FB"))]),
    "claimed-at-the-end": ("Added function foo\u30fb.", FOO, [(U, CLAIMED.format("U+30FB"))]),
    "claimed-running-on": ("Added function foo\U000105c0.", FOO, [(U, CLAIMED.format("U+105C0"))]),
    "claimed-at-the-start": ("Added function \u1c89foo.", FOO, [(U, CLAIMED.format("U+1C89"))]),
    "claimed-class": ("Added class Foo\U00011db0.", new_file("src/a.py", "class Foo:\n    pass\n"),
                      [(U, CLAIMED.format("U+11DB0"))]),
    # a declared claim is a valid sentence on every runtime, and reads as the prose does
    "declared": ("```styxx\nadds_symbol: foo\u30fbbar\n```", FOO, [(U, CLAIMED.format("U+30FB"))]),
    # an added definition whose name holds one: no symbol and no tests claim is decided, whatever it names
    "added-def": ("Added function clean. Added 1 test. Added 3 tests.",
                  new_file("src/a.py", "def clean():\n    pass\ndef foo\u30fbbar():\n    pass\n")
                  + new_file("tests/test_a.py", "def test_a():\n    pass\n"),
                  [(U, DEFINED.format("U+30FB")), (U, DEFINED.format("U+30FB")), (U, DEFINED.format("U+30FB"))]),
    "added-class": ("Added class Clean.", new_file("src/a.py", "class Clean:\n    pass\nclass Foo\u200d:\n    pass\n"),
                    [(U, DEFINED.format("U+200D"))]),
    "added-async-def": ("Added function clean.",
                        new_file("src/a.py", "def clean():\n    pass\nasync def go\U000105c0():\n    pass\n"),
                        [(U, DEFINED.format("U+105C0"))]),
    # a removed definition whose name holds one may be any name: the overlay's coarse reading, as before #180
    "removed-def": ("Added function foo.", change("src/a.py", ["def foo\u30fb():", "    pass"], ["def foo():", "    pass"]),
                    [(U, "VERIFIED withheld by PATH-2a (#101): ")]),
    "removed-test": ("Added 1 test.",
                     change("tests/test_a.py", ["def test_a\u30fb():", "    pass"], ["def test_a():", "    pass"]),
                     [(U, "VERIFIED withheld by PATH-2a (#101): ")]),
}

# What the list must not move: a listed code point anywhere but a claimed or an added definition's name, and names of
# the floor's table.
KEPT = {
    "clean": ("Added function clean. Added 1 test.",
              new_file("src/a.py", "def clean():\n    pass\n") + new_file("tests/test_a.py", "def test_a():\n    pass\n"),
              ["VERIFIED", "VERIFIED"]),
    "in-a-string": ("Added function clean. Added 1 test.",
                    new_file("src/a.py", "def clean():\n    return '\u30fb'\n")
                    + new_file("tests/test_a.py", "def test_a():\n    pass\n"), ["VERIFIED", "VERIFIED"]),
    "in-a-comment": ("Added function clean.", new_file("src/a.py", "def clean():  # \U000105c0\n    pass\n"),
                     ["VERIFIED"]),
    "in-a-parameter": ("Added function clean.", new_file("src/a.py", "def clean(a\u30fb=1):\n    pass\n"),
                       ["VERIFIED"]),
    "accent": ("Added function caf\u00e9.", new_file("src/a.py", "def caf\u00e9():\n    pass\n"), ["VERIFIED"]),
    "nfkc": ("Added function find.", new_file("src/a.py", "def \ufb01nd():\n    pass\n"), ["VERIFIED"]),
    "middle-dot-inside": ("Added function col\u00b7leccio.", new_file("src/a.py", "def col\u00b7leccio():\n    pass\n"),
                          ["VERIFIED"]),
    "absent": ("Added function bar.", FOO, ["CONTRADICTED"]),
    "not-a-name": ("```styxx\nadds_symbol: 1abc\n```", FOO, [U]),
}


@pytest.mark.parametrize("case", list(RULE))
def test_no_claim_is_decided_on_a_name_holding_a_listed_code_point(case):
    summary, diff, expect = RULE[case]
    got = py_claims(summary, diff)
    assert [c["verdict"] for c in got] == [v for v, _w in expect], got
    for c, (_v, why) in zip(got, expect):
        assert c["why"].startswith(why), c["why"]


@pytest.mark.parametrize("case", list(KEPT))
def test_the_list_moves_no_reading_outside_those_names(case):
    summary, diff, verdicts = KEPT[case]
    assert [c["verdict"] for c in py_claims(summary, diff)] == verdicts


def test_the_port_reads_every_rule_case_as_the_python_does():
    rows = [[s, d] for s, d, _e in list(RULE.values()) + list(KEPT.values())]
    for (s, d), claims in zip(rows, port_claims(rows)):
        assert claims == py_claims(s, d), (s, claims)


@pytest.mark.parametrize("ch", ONE_PER_VERSION, ids=lambda c: f"U+{ord(c):04X}")
def test_one_code_point_from_each_unicode_version_reads_alike(ch):
    """Whether this interpreter knows the code point or not, the name is read whole and nothing is decided on it."""
    name = f"fo{ch}o"
    cp = f"U+{ord(ch):04X}"
    claimed = py_claims(f"Added function {name}.", FOO)
    assert [(c["verdict"], c["detail"]["name"]) for c in claimed] == [(U, name)]
    assert claimed[0]["why"].startswith(CLAIMED.format(cp))
    defined = py_claims("Added function foo. Added 1 test.", new_file("tests/test_a.py", f"def test_{name}():\n    pass\n")
                        + FOO)
    assert [c["verdict"] for c in defined] == [U, U]
    assert all(c["why"].startswith(DEFINED.format(cp)) for c in defined)
    assert canonical_sentence("adds_symbol", name) == (f"Adds function {name}.", None)


def test_every_range_of_the_list_reads_alike_in_both_ports_at_its_two_ends():
    """The first and the last code point of each of the 116 ranges, in a claimed name and in an added definition's."""
    ends = sorted({cp for a, b in S.ranges(LISTED) for cp in (a, b)})
    rows = []
    for cp in ends:
        name = f"fo{chr(cp)}o"
        rows.append([f"Added function {name}.", FOO])
        rows.append(["Added function foo. Added 1 test.", new_file("src/b.py", f"def {name}():\n    pass\n") + FOO])
    ported = port_claims(rows)
    for k, (row, claims) in enumerate(zip(rows, ported)):
        cp = f"U+{ends[k // 2]:04X}"
        got = py_claims(*row)
        assert got == claims, cp
        assert [c["verdict"] for c in got] == [U] * len(got), cp
        assert all(c["why"].startswith((DEFINED if k % 2 else CLAIMED).format(cp)) for c in got), cp


def test_a_declared_name_is_valid_or_malformed_alike_on_every_runtime():
    assert canonical_sentence("adds_symbol", "foo\u30fbbar") == ("Adds function foo\u30fbbar.", None)
    assert canonical_sentence("adds_symbol", "\U00011db0") == ("Adds function \U00011db0.", None)
    assert canonical_sentence("adds_symbol", "caf\u00e9") == ("Adds function caf\u00e9.", None)
    for bad in ("1abc", "foo bar", "", "foo-bar"):
        assert canonical_sentence("adds_symbol", bad)[0] is None, bad
