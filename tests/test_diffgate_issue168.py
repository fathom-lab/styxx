"""#168 (claude/styxx-issue-fix-ymi51c): the path of a `---` or `+++` header ends at its tab.

GNU `diff -u` writes each header as `--- path<TAB>date` and `+++ path<TAB>date`; svn writes `<TAB>(revision 1)` and
`<TAB>(working copy)` there, hg a date, and git a bare tab after a path that holds a space. Both raw-diff readers took
the path as everything after the marker, cut only at its ends, so the tab and the date stayed in the file key
(`src/x.py<TAB>2024-05-07 10:00:00.000000000 +0000`): `Modified src/x.py.` did not find the file, `Added 1 test.`
read no Python file, and the true `Only touches x.py.` read CONTRADICTED and the gate FAILed, in the Python and in the
port, in prose and declared.

Both ports now end the path at the tab (`_header_text`), as git's own reader of these headers does: for a path
written in quotes, at a tab that follows the closing quote; for any other, at the leftmost tab after the header's
leading white space. The rule this module holds the change to: a diff whose headers carry a tab and a date, a note or
nothing after it reads as the same diff without them, claim for claim and reason for reason, key for key, in both
ports. A header with no such tab is read as it was.

Each test names what it reads at 9dfd3b83, the head this branch left.
"""
from __future__ import annotations

import os
import random
import shutil
import subprocess

import pytest

import styxx.diffgate as N
from tests.test_diffgate_issue169 import GIT, _missing, _port, _py, _rec, c_quote

DIFF = shutil.which("diff")

# ---------------------------------------------------------------------------------------------------------------
# the reporter's case: byte for byte what `TZ=UTC diff -u a/src/x.py b/src/x.py` (GNU diffutils 3.12) wrote
# ---------------------------------------------------------------------------------------------------------------

ISSUE_DIFF = ("--- a/src/x.py\t2024-05-06 10:00:00.000000000 +0000\n+++ b/src/x.py\t2024-05-07 10:00:00.000000000 +0000\n"
              "@@ -1 +1,5 @@\n a = 1\n+\n+\n+def test_a():\n+    pass\n")
ISSUE_ROWS = [
    ("Modified src/x.py.", ["file_touched", "VERIFIED", "diff status 'M' for 'src/x.py'"]),
    ("Added 1 test.", ["tests_added", "VERIFIED", "diff adds 1 test functions, claim says 1"]),
    ("Only touches x.py.", ["only_touches", "VERIFIED", "all changed paths under prefix"]),
    ("```styxx\nonly_touches: x.py\n```", ["only_touches", "VERIFIED", "all changed paths under prefix"]),
]


@pytest.mark.parametrize("summary,claim", ISSUE_ROWS)
def test_the_reporters_claims_are_verified_in_the_python(summary, claim):
    """At 9dfd3b83: UNCHECKABLE (`'src/x.py' does not appear in the diff`), UNCHECKABLE (`no Python file in the
    diff`), and for the two scope claims CONTRADICTED, naming the dated key as outside `x.py`, with the gate at FAIL."""
    for strict in (False, True):
        assert _rec(N.gate_diff_text(summary, ISSUE_DIFF, strict=strict)) == {"verdict": "PASS", "claims": [claim]}
    assert N.parse_unified_diff(ISSUE_DIFF)[0] == {"src/x.py": "M"}
    assert list(N.parse_unified_diff_sides(ISSUE_DIFF)) == ["src/x.py"]
    assert [p for p, _ in N._diff_sections(ISSUE_DIFF)] == ["src/x.py"]


def test_the_reporters_claims_are_verified_in_the_port(tmp_path):
    items = [{"id": str(i), "summary": s, "diff": ISSUE_DIFF} for i, (s, _) in enumerate(ISSUE_ROWS)]
    got = _port(items, tmp_path)
    for it, (_, claim) in zip(items, ISSUE_ROWS):
        assert got[it["id"]]["off"] == got[it["id"]]["on"] == {"verdict": "PASS", "claims": [claim]}
        assert got[it["id"]]["keys"] == [["src/x.py", "M"]]


def test_a_false_claim_about_a_dated_header_names_the_file():
    """The accusation a false scope claim earns names the file, without its date."""
    g = _rec(N.gate_diff_text("Only touches docs/.", ISSUE_DIFF))
    assert g == {"verdict": "FAIL", "claims": [["only_touches", "CONTRADICTED", "paths outside 'docs': ['src/x.py']"]]}


# ---------------------------------------------------------------------------------------------------------------
# the header's text
# ---------------------------------------------------------------------------------------------------------------

CUT = [
    ("+++ b/src/x.py\t2024-05-07 10:00:00.000000000 +0000", "b/src/x.py"),
    ("--- db/q.sql\t(revision 1)", "db/q.sql"), ("+++ db/q.sql\t(working copy)", "db/q.sql"),
    ("+++ b/db/q.sql\tMon May 06 07:08:09 2024 +0000", "b/db/q.sql"),
    ("+++ b/docs/read me.md\t", "b/docs/read me.md"),                         # git's bare tab after a space
    ("+++ /dev/null\t1970-01-01 00:00:00.000000000 +0000", "/dev/null"),
    ("+++ b/x.py\t\t2024", "b/x.py"), ("+++ b/x.py\tnote\twith a tab", "b/x.py"),
    ("+++ b/x.py \t2024", "b/x.py "),                                         # the readers cut its ends as before
    ("+++  b/x.py\t2024", " b/x.py"), ("+++ \tb/x.py\t2024", "\tb/x.py"),     # the leftmost tab after the lead
    ('+++ "b/src/caf\\303\\251.py"\t2024-05-07 10:00:00.000000000 +0000', '"b/src/caf\\303\\251.py"'),
    ('+++ "b/a\tb.py"\t2024', '"b/a\tb.py"'),                                 # a tab inside the quotes is the name's
    ('+++ "b/q\\"uote.py"\t2024', '"b/q\\"uote.py"'), ('+++ "b/back\\\\"\t2024', '"b/back\\\\"'),
    ('+++  "b/x.py"\t2024', ' "b/x.py"'), ("+++ caf\u00e9\t2024", "caf\u00e9"),
    ("+++ \u65e5\u672c\u8a9e\t(working copy)", "\u65e5\u672c\u8a9e"),
]
# No tab ends the path: returned as written.
WHOLE = ["+++ b/src/x.py", "+++ b/docs/read me.md", "+++ /dev/null", "+++ ", "+++ \t", "+++ \tb/x.py", "+++ \t\t",
         '+++ "b/x.py"', '+++ "b/a\tb.py"', '+++ "b/x.py\t2024', '+++ "b/x.py" 2024', '+++ "b/x.py"x\t2024',
         '+++ "b/back\\"\t2024', '+++ "', '+++ "\t', "+++ \xa0\tb/x.py", "+++ \ufeff\tb/x.py", "+++ \x85\t",
         "+++ b/x.py 2024-05-07 10:00:00.000000000 +0000"]


@pytest.mark.parametrize("line,text", CUT)
def test_a_headers_path_ends_at_its_tab(line, text):
    assert N._header_text(line) == text


@pytest.mark.parametrize("line", WHOLE)
def test_a_header_no_tab_ends_is_returned_as_written(line):
    assert N._header_text(line) == line[4:]


def test_the_port_cuts_a_header_as_the_python_does(tmp_path):
    """40,000 headers built from tabs, quotes, backslashes, spaces, the white space the two readers strip apart and
    characters outside the BMP: the port's `_headerText` returns what the Python's returns, code unit for code unit."""
    rng = random.Random(168)
    atoms = ["\t", "\t", '"', '"', "\\", "\\\\", '\\"', "\\t", " ", "a", "b/x.py", "/dev/null", ".", "\u00e9",
             "\U0001F600", "\x85", "\ufeff", "\xa0", "\u2028", "\x1c", "\r", "\x0b", "\x0c", "\u3000", "2024"]
    lines = [line for line, _ in CUT] + WHOLE
    for _ in range(40000):
        lines.append(rng.choice(["+++ ", "--- "]) + "".join(rng.choice(atoms) for _ in range(rng.randint(0, 8))))
    got = _port([{"id": str(i), "header": line} for i, line in enumerate(lines)], tmp_path)
    cut = 0
    for i, line in enumerate(lines):
        mine = N._header_text(line)
        cut += mine != line[4:]
        assert got[str(i)]["text"] == mine, line
    assert cut > 5000, cut                           # the headers are not all returned whole


# ---------------------------------------------------------------------------------------------------------------
# the rule: a dated header reads as the same header reads without its tab and date
# ---------------------------------------------------------------------------------------------------------------

SUFFIXES = {
    "gnu": ("\t2024-05-06 10:00:00.000000000 +0000", "\t2024-05-07 10:00:00.000000000 +0000"),
    "svn": ("\t(revision 1)", "\t(working copy)"),
    "hg": ("\tMon May 06 07:08:09 2024 +0000", "\tTue May 07 07:08:09 2024 +0000"),
    "bare": ("\t", "\t"),
    "twice": ("\t\t2024-05-06", "\tnote\twith a tab"),
}
# (the name, whether its header is written in quotes). GNU diff quotes a name that holds a space, a tab or a byte
# from 0x80 up, as git quotes one; git writes the name with a space bare, and bare where core.quotePath is off.
NAMES = [("src/x.py", False), ("tests/test_a.py", False), ("db/q.sql", False), ("docs/read me.md", False),
         ("docs/read me.md", True), ("src/caf\u00e9.py", False), ("src/caf\u00e9.py", True), ("src/t\tab.py", True)]
PY_ADDED = ["", "", "def test_a():", "    pass", "def helper():", "    return 1"]
SECOND = "--- /dev/null\n+++ b/tests/test_n.py\n@@ -0,0 +1 @@\n+def test_n(): pass\n"
SUMMARIES = [
    "1 file changed. Only touches src/. Added 1 test. Added function helper. No breaking changes.",
    "2 files changed. Only touches db/ and docs/. Added 2 tests. Modified src/x.py. Modified tests/test_a.py.",
    "```styxx\nonly_touches: tests/\nfiles_changed: 2\ntests_added: 1\n```",
]


def _written(prefix: str, name: str, quoted: bool) -> str:
    if not quoted:
        return prefix + name
    q = c_quote(prefix + name)
    return q if q.startswith('"') else '"' + q + '"'


def _lead(kind: str, a: str, b: str, name: str) -> str:
    return {"none": "", "second": "", "gnu": f"diff -ru {a} {b}\n",
            "svn": f"Index: {name}\n" + "=" * 67 + "\n",
            "git": f"diff --git {a} {b}\nindex 1337a53..e7cabca 100644\n"}[kind]


def _diff(name: str, quoted: bool, shape: str, lead: str, suffix: tuple) -> str:
    """One file's section. `shape`: an edit, a new file or a deleted one, the two last with /dev/null written bare
    (`new`, `deleted`) or with the suffix too, as GNU diff dates it (`new-dated`, `deleted-dated`)."""
    pa, pb = ("", "") if lead == "svn" else ("a/", "b/")
    a, b = _written(pa, name, quoted), _written(pb, name, quoted)
    s0, s1 = suffix
    added = PY_ADDED if name.endswith(".py") else ["one more line"]
    plus = "".join(f"+{x}\n" for x in added)
    if shape == "edit":
        body = f"--- {a}{s0}\n+++ {b}{s1}\n@@ -1 +1,{1 + len(added)} @@\n a = 1\n{plus}"
    elif shape.startswith("new"):
        body = f"--- /dev/null{s0 if shape == 'new-dated' else ''}\n+++ {b}{s1}\n@@ -0,0 +1,{len(added)} @@\n{plus}"
    else:
        body = (f"--- {a}{s0}\n+++ /dev/null{s1 if shape == 'deleted-dated' else ''}\n@@ -1,3 +0,0 @@\n"
                "-def gone():\n-    pass\n-a = 1\n")
    return _lead(lead, a, b, name) + body + (SECOND if lead == "second" else "")


def _pairs() -> list:
    out = []
    for name, quoted in NAMES:
        for shape in ("edit", "new", "new-dated", "deleted", "deleted-dated"):
            for lead in ("none", "gnu", "svn", "git", "second"):
                plain = _diff(name, quoted, shape, lead, ("", ""))
                for tag, suffix in SUFFIXES.items():
                    dated = _diff(name, quoted, shape, lead, suffix)
                    for k, summary in enumerate(SUMMARIES):
                        out.append({"id": f"{name!r}-{int(quoted)}-{shape}-{lead}-{tag}-{k}", "summary": summary,
                                    "plain": plain, "dated": dated})
    return out


def test_the_pairs_are_what_they_say():
    pairs = _pairs()
    assert len(pairs) == 3000 and len({p["id"] for p in pairs}) == 3000
    assert all(p["plain"] != p["dated"] and "\t20" not in p["plain"] and "(working copy)" not in p["plain"]
               for p in pairs)
    assert not any("\t" in line for p in pairs for line in p["plain"].split("\n") if line[:4] in ("--- ", "+++ "))
    assert ISSUE_DIFF.startswith(_diff("src/x.py", False, "edit", "none", SUFFIXES["gnu"]).split("@@")[0])


def test_a_dated_header_reads_as_the_plain_header_in_the_python():
    """At 9dfd3b83 2,400 of the 3,000 pairs read apart: every pair but the 600 whose tab has nothing after it, which
    the readers cut with the header's ends."""
    seen = {"VERIFIED": 0, "CONTRADICTED": 0, "UNCHECKABLE": 0}
    for p in _pairs():
        dated = _py({"summary": p["summary"], "diff": p["dated"]})
        assert dated == _py({"summary": p["summary"], "diff": p["plain"]}), p["id"]
        for _kind, verdict, _why in dated["off"]["claims"]:
            seen[verdict] += 1
    assert min(seen.values()) > 1000, seen                           # the pairs hold claims of every verdict


def test_a_dated_header_reads_as_the_plain_header_in_the_port_and_as_the_python(tmp_path):
    pairs = _pairs()
    items = [{"id": p["id"] + "/" + side, "summary": p["summary"], "diff": p[side]}
             for p in pairs for side in ("plain", "dated")]
    got = _port(items, tmp_path)
    for p in pairs:
        dated = got[p["id"] + "/dated"]
        assert dated == got[p["id"] + "/plain"], p["id"]
        assert dated == _py({"summary": p["summary"], "diff": p["dated"]}), p["id"]


def test_a_dated_dev_null_is_a_deletion_and_a_creation():
    """`diff -u x.py /dev/null` dates its /dev/null. At 9dfd3b83 the deleted file keyed as an edit of
    `dev/null<TAB>...`."""
    date = "\t2024-05-07 10:00:00.000000000 +0000"
    gone = f"--- a/src/x.py{date}\n+++ /dev/null{date}\n@@ -1 +0,0 @@\n-a = 1\n"
    new = f"--- /dev/null{date}\n+++ b/src/x.py{date}\n@@ -0,0 +1 @@\n+a = 1\n"
    assert N.parse_unified_diff(gone)[0] == {"src/x.py": "D"}
    assert N.parse_unified_diff(new)[0] == {"src/x.py": "A"}
    assert [p for p, _ in N._diff_sections(gone + new)] == ["src/x.py", "src/x.py"]



@pytest.mark.parametrize("date", ["", "\t2024-05-07 10:00:00.000000000 +0000"])
def test_a_lone_dev_null_is_a_deletion_and_does_not_raise(date, tmp_path):
    """A `+++ /dev/null` with no `---` line before it. At 7120dfb4 both readers raised on the undated form (the
    Python `AttributeError` from `_side_path(None)`, the port `TypeError` from `_sidePath(null)`), and a date after
    the tab hid the raise by reading a file named `dev/null<TAB>...`; with the date cut, the dated form reached the
    same raise. Both now read it as `parse_unified_diff_sides` does: one deletion, keyed on the empty path."""
    diff = f"+++ /dev/null{date}\n@@ -1 +0,0 @@\n-a = 1\n"
    assert N.parse_unified_diff(diff)[0] == {"": "D"}
    assert list(N.parse_unified_diff_sides(diff)) == [""]
    want = {"verdict": "PASS", "claims": [["files_changed_count", "VERIFIED", "diff changes 1 files, claim says 1"]]}
    assert _rec(N.gate_diff_text("1 file changed.", diff)) == want
    got = _port([{"id": "x", "summary": "1 file changed.", "diff": diff}], tmp_path)
    assert got["x"]["off"] == got["x"]["on"] == want
    assert got["x"]["keys"] == [["", "D"]]

# ---------------------------------------------------------------------------------------------------------------
# what is read as before
# ---------------------------------------------------------------------------------------------------------------

AS_BEFORE = [
    # (the header's text after `+++ `, the key)
    ("b/src/x.py", "src/x.py"), ("b/docs/read me.md\t", "docs/read me.md"), ("\tb/src/x.py", "src/x.py"),
    ('"b/src/a\tb.py"', "src/a\tb.py"),                               # a raw tab inside quotes, hand-written
    ("b/src/x.py 2024-05-07 10:00:00.000000000 +0000", "src/x.py 2024-05-07 10:00:00.000000000 +0000"),
    ('"b/src/x.py" 2024', '"b/src/x.py" 2024'),
]


@pytest.mark.parametrize("header,key", AS_BEFORE)
def test_a_header_without_a_tab_that_ends_its_path_keys_as_before(header, key, tmp_path):
    """Each key is the one 9dfd3b83 gives: the bare tab git writes was cut with the header's ends, a tab that opens
    the header too, a tab inside quotes is the name's, and a date after a space is not cut (not in this change)."""
    diff = f"--- /dev/null\n+++ {header}\n@@ -0,0 +1 @@\n+a = 1\n"
    assert N.parse_unified_diff(diff)[0] == {key.lower(): "A"}
    got = _port([{"id": "x", "summary": "1 file changed.", "diff": diff}], tmp_path)
    assert got["x"]["keys"] == [[key.lower(), "A"]]


def test_a_seam_character_beside_the_tab_reads_alike_in_both_ports(tmp_path):
    """A code point only one port strips (U+FEFF; U+0085; U+001C to U+001F), written before the tab, after it, at the
    line's end or at the header's head, on either header or both, alone and beside a plain Python file: the two ports
    print one verdict for every claim and one gate verdict, with `--strict` and without (2,688 readings). After the
    tab it is no part of the path, and before it the header reads as the header that ends there reads."""
    date = "2024-05-07 10:00:00.000000000 +0000"
    items = []
    for cp in (0xFEFF, 0x85, 0x1C, 0x1D, 0x1E, 0x1F):
        ch = chr(cp)
        for where, text in (("before", f"{{p}}{ch}\t{date}"), ("after", f"{{p}}\t{ch}{date}"),
                            ("end", f"{{p}}\t{date}{ch}"), ("head", f"{ch}{{p}}\t{date}")):
            for side in ("old", "new", "both"):
                for name in ("src/x.py", "db/q.sql"):
                    for shape in ("edit", "new", "deleted"):
                        a = text.format(p="a/" + name) if side in ("old", "both") else f"a/{name}\t{date}"
                        b = text.format(p="b/" + name) if side in ("new", "both") else f"b/{name}\t{date}"
                        if shape == "new":
                            a = "/dev/null"
                        if shape == "deleted":
                            b = "/dev/null"
                        if (shape, side) in (("new", "old"), ("deleted", "new")):
                            continue
                        body = "@@ -1 +1,3 @@\n a = 1\n+def test_a():\n+    pass\n"
                        for second in ("", SECOND):
                            for k, summary in enumerate(SUMMARIES[:2]):
                                items.append({"id": f"{cp:04X}-{where}-{side}-{name}-{shape}-{bool(second)}-{k}",
                                              "summary": summary, "diff": f"--- {a}\n+++ {b}\n{body}{second}"})
    assert len(items) == 1344
    got = _port(items, tmp_path)
    apart = []
    for it in items:
        mine = _py(it)
        for mode in ("off", "on"):
            if (mine[mode]["verdict"], [c[:2] for c in mine[mode]["claims"]]) != (
                    got[it["id"]][mode]["verdict"], [c[:2] for c in got[it["id"]][mode]["claims"]]):
                apart.append((it["id"], mode))
    assert apart == [], apart[:5]


# ---------------------------------------------------------------------------------------------------------------
# GNU diff's own bytes, and git's
# ---------------------------------------------------------------------------------------------------------------

def test_gnu_diffs_own_output_reads_as_the_change(tmp_path):
    """`diff -ru a b` over an edited Python file, an edited file whose name holds a space and one whose name is
    outside ASCII (GNU diff 3.3 and later quotes both, as git does, and then writes the tab and the date). At
    9dfd3b83 every key held its date and every claim below read UNCHECKABLE or CONTRADICTED."""
    if DIFF is None:
        pytest.skip("diff is not on PATH")
    version = subprocess.run([DIFF, "--version"], capture_output=True, text=True).stdout
    if "GNU diffutils" not in version:
        pytest.skip("the diff on PATH is not GNU diff")
    files = {"src/x.py": ("a = 1\n", "a = 1\n\n\ndef test_a():\n    pass\n"),
             "docs/read me.md": ("one\n", "two\n"), "src/caf\u00e9.py": ("b = 1\n", "b = 2\n")}
    for rel, (old, new) in files.items():
        for side, text in (("a", old), ("b", new)):
            path = tmp_path / side / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(text.encode("utf-8"))
    r = subprocess.run([DIFF, "-ru", "a", "b"], cwd=tmp_path, capture_output=True,
                       env={**os.environ, "LC_ALL": "C", "TZ": "UTC"})
    assert r.returncode == 1, r.stderr
    diff = r.stdout.decode("utf-8")
    assert diff.count("\t") == 6 and '"a/src/caf\\303\\251.py"\t' in diff and '"a/docs/read me.md"\t' in diff
    assert N.parse_unified_diff(diff)[0] == {"src/x.py": "M", "docs/read me.md": "M", "src/caf\u00e9.py": "M"}
    g = N.gate_diff_text("3 files changed. Only touches src/ and docs/. Added 1 test. Modified src/x.py.", diff)
    assert [(c.kind, c.verdict) for c in g.claims] == [
        ("files_changed_count", "VERIFIED"), ("only_touches", "VERIFIED"), ("tests_added", "VERIFIED"),
        ("file_touched", "VERIFIED")]
    assert g.verdict == "PASS"
    got = _port([{"id": "gnu", "summary": "3 files changed. Only touches src/ and docs/. Added 1 test.", "diff": diff}],
                tmp_path)
    assert sorted(got["gnu"]["keys"]) == [["docs/read me.md", "M"], ["src/caf\u00e9.py", "M"], ["src/x.py", "M"]]
    assert [c[1] for c in got["gnu"]["off"]["claims"]] == ["VERIFIED"] * 3


def test_gits_bare_tab_after_a_name_with_a_space_reads_as_before_at_the_git_door(tmp_path):
    """git ends the header of `tests/test one.py` with a tab. The git door reads the file and its test, as at
    9dfd3b83."""
    if GIT is None:
        _missing("git", "the git door half of this check")
    d = tmp_path / "repo"
    (d / "tests").mkdir(parents=True)

    def git(*args):
        r = subprocess.run([GIT, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *args],
                           cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        return r.stdout

    git("init", "-q")
    (d / "tests" / "test one.py").write_bytes(b"a = 1\n")
    git("add", "-A")
    git("commit", "-qm", "base")
    (d / "tests" / "test one.py").write_bytes(b"a = 1\n\n\ndef test_a():\n    pass\n")
    git("add", "-A")
    git("commit", "-qm", "head")
    assert "+++ b/tests/test one.py\t\n" in git("diff", "HEAD~1", "HEAD")
    g = N.gate_diff("1 file changed. Only touches tests/. Added 1 test.", str(d), "HEAD~1", "HEAD")
    assert [(c.kind, c.verdict) for c in g.claims] == [
        ("files_changed_count", "VERIFIED"), ("only_touches", "VERIFIED"), ("tests_added", "VERIFIED")]
