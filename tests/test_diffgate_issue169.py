"""#169 (claude/styxx-issue-fix-ymi51c): a path git wrote in quotes is read as the path it names.

Git writes a path in C-style quotes where it holds a double quote, a backslash, a control character or, with
`core.quotePath` as git ships it, any byte from 0x80 up: `diff --git "a/src/caf\\303\\251.py" "b/src/caf\\303\\251.py"`,
`--- "a/src/caf\\303\\251.py"`, `+++ "b/src/caf\\303\\251.py"`, and `M<TAB>"src/caf\\303\\251.py"` in
`git diff --name-status`. Both doors kept the quotes and the escapes in the file key (`"b/src/caf/303/251.py"` at the
raw door, `"src/caf/303/251.py"` at the git door), so the true claim "Only touches src/." read CONTRADICTED and the gate
FAILed, in the Python and in the port, in prose and declared.

Both ports now read such a path as the path it names (`_unquoted` / `_side_path`, by the rule of git's own
`unquote_c_style`), wherever a path is taken from a header: the `diff --git` line, `---` and `+++`, `rename from` and
`rename to`, the rows of `git diff --name-status`, the `+++` sections the `def` counts read, #205's header seam, and
the PATH-2a overlay's model of main's registrations. The rule this module holds the change to: for a name git quotes
only because `core.quotePath` is on, the quoted header reads as the same header reads where git did not quote it
(`core.quotePath=false`), claim for claim and reason for reason. That is held on nine such names; it is not a rule
for every name. A bare header cannot carry a name that ends in white space (a reader cuts it), and the overlay
abstains on a bare header holding a character the two readers split or strip apart, where the quoted header, which
holds only its escapes, is decided (`test_a_quoted_header_carries_what_a_bare_header_cannot`). A text that is not git's
quoting of a name in UTF-8 is left as it is written, and reads as it read before.

Each test names what it reads at ef432f35, the head this branch left.
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
from pathlib import Path

import pytest

import styxx.diffgate as N
from tests import _p2a_ref as R

NODE = shutil.which("node")
GIT = shutil.which("git")


def _missing(tool: str, half: str):
    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        pytest.fail(f"{tool} is not on PATH under CI; {half} did not run")
    pytest.skip(f"{tool} is not on PATH; {half} cannot run here")


RUNNER = r"""
"use strict";
const fs = require("fs");
const vm = require("vm");
const [port, inp, out] = process.argv.slice(2);
const P = vm.runInContext(fs.readFileSync(port, "utf8") + "\n;({gateDiffText, parseUnifiedDiff, _unquoted, _headerText})", vm.createContext({}), { filename: port });
const rec = g => ({ verdict: g.verdict, claims: g.claims.map(c => [c.kind, c.verdict, c.why]) });
const res = JSON.parse(fs.readFileSync(inp, "utf8")).map(it => {
  const o = { id: it.id };
  try {
    if (it.written !== undefined) { o.path = P._unquoted(it.written); return o; }
    if (it.header !== undefined) { o.text = P._headerText(it.header); return o; }   // #168's module reads this
    o.off = rec(P.gateDiffText(it.summary, it.diff));
    o.on = rec(P.gateDiffText(it.summary, it.diff, { strict: true }));
    o.keys = [...P.parseUnifiedDiff(it.diff).status.entries()];
  } catch (e) {
    o.error = String((e && e.message) || e);
  }
  return o;
});
fs.writeFileSync(out, JSON.stringify(res));
"""


def _port(items, tmp_path, tag: str = "run") -> dict:
    if NODE is None:
        _missing("node", "the port half of this check")
    runner = tmp_path / "runner_169.js"
    runner.write_text(RUNNER, encoding="utf-8")
    src, out = tmp_path / f"{tag}_in.json", tmp_path / f"{tag}_out.json"
    src.write_text(json.dumps(items, ensure_ascii=True), encoding="utf-8")
    r = subprocess.run([NODE, str(runner), str(R.PORT), str(src), str(out)], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    got = {x.pop("id"): x for x in json.loads(out.read_text(encoding="utf-8"))}
    assert not [x for x in got.values() if "error" in x], [x for x in got.values() if "error" in x][:3]
    return got


def _rec(g) -> dict:
    return {"verdict": g.verdict, "claims": [[c.kind, c.verdict, c.why] for c in g.claims]}


def _py(case) -> dict:
    status = N.parse_unified_diff(case["diff"])[0]
    return {"off": _rec(N.gate_diff_text(case["summary"], case["diff"])),
            "on": _rec(N.gate_diff_text(case["summary"], case["diff"], strict=True)),
            "keys": [list(kv) for kv in status.items()]}


# ---------------------------------------------------------------------------------------------------------------
# git's quoting, written here from quote.c so that a test needs no git: quote_c_style with core.quotePath on (every
# byte from 0x80 up is escaped) and off (those bytes are written raw). test_this_modules_quoting_is_gits holds it to
# the git on PATH.
# ---------------------------------------------------------------------------------------------------------------

_NAMED = {7: "a", 8: "b", 9: "t", 10: "n", 11: "v", 12: "f", 13: "r", 34: '"', 92: "\\"}


def c_quote(path: str, quote_path: bool = True) -> str:
    """`path` as git writes it: in quotes where a byte of it must be escaped, else as it is."""
    out, quoted = [], False
    for ch in path:
        raw = ch.encode("utf-8")
        if len(raw) > 1:
            if quote_path:
                out.append("".join("\\%03o" % b for b in raw))
                quoted = True
            else:
                out.append(ch)
        elif raw[0] in _NAMED:
            out.append("\\" + _NAMED[raw[0]])
            quoted = True
        elif raw[0] < 0x20 or raw[0] == 0x7F:
            out.append("\\%03o" % raw[0])
            quoted = True
        else:
            out.append(ch)
    return '"' + "".join(out) + '"' if quoted else path


def _side(prefix: str, path: str, quote_path: bool) -> str:
    return c_quote(prefix + path, quote_path)


def _line(prefix: str, path: str, quote_path: bool) -> str:
    """The text of a `---` or `+++` header: git ends it with a tab where the name holds a space, quoted or not."""
    return _side(prefix, path, quote_path) + ("\t" if " " in path else "")


def _edit(path: str, quote_path: bool = True, added: str = "a = 2") -> str:
    a, b = _side("a/", path, quote_path), _side("b/", path, quote_path)
    return (f"diff --git {a} {b}\nindex 1337a53..e7cabca 100644\n"
            f"--- {_line('a/', path, quote_path)}\n+++ {_line('b/', path, quote_path)}\n"
            f"@@ -1 +1 @@\n-a = 1\n+{added}\n")


def _created(path: str, quote_path: bool = True, added: str = "a = 1") -> str:
    a, b = _side("a/", path, quote_path), _side("b/", path, quote_path)
    return (f"diff --git {a} {b}\nnew file mode 100644\nindex 0000000..1337a53\n--- /dev/null\n"
            f"+++ {_line('b/', path, quote_path)}\n@@ -0,0 +1 @@\n+{added}\n")


def _deleted(path: str, quote_path: bool = True) -> str:
    a, b = _side("a/", path, quote_path), _side("b/", path, quote_path)
    return (f"diff --git {a} {b}\ndeleted file mode 100644\nindex 1337a53..0000000\n"
            f"--- {_line('a/', path, quote_path)}\n+++ /dev/null\n@@ -1 +0,0 @@\n-a = 1\n")


def _renamed(old: str, new: str, quote_path: bool = True, edit: bool = False) -> str:
    a, b = _side("a/", old, quote_path), _side("b/", new, quote_path)
    head = (f"diff --git {a} {b}\nsimilarity index {80 if edit else 100}%\n"
            f"rename from {c_quote(old, quote_path)}\nrename to {c_quote(new, quote_path)}\n")
    if not edit:
        return head
    return head + (f"index 1337a53..e7cabca 100644\n--- {_line('a/', old, quote_path)}\n"
                   f"+++ {_line('b/', new, quote_path)}\n@@ -1 +1 @@\n-a = 1\n+a = 2\n")


def _binary(path: str, quote_path: bool = True) -> str:
    a, b = _side("a/", path, quote_path), _side("b/", path, quote_path)
    return f"diff --git {a} {b}\nindex 1337a53..e7cabca 100644\nBinary files {a} and {b} differ\n"


# Names git quotes only because core.quotePath is on: each has an unquoted writing to be held to.
HIGH = ["src/caf\u00e9.py", "src/\u65e5\u672c\u8a9e.py", "docs/na\u00efve file.md", "src/emoji\U0001F600.py",
        "tests/test_caf\u00e9.py", "src/\u00e9/deep/x.py", "\u00fcber/x.py", "src/x.py\u00e9", "src/\u00f1"]
# Names git quotes whatever core.quotePath says: there is no unquoted writing, so the keys are held to the name.
ALWAYS = ["src/a\tb.py", 'src/q"uote.py', "src/back\\slash.py", "src/bell\a.py", "src/del\x7f.py", "src/esc\x1b.txt",
          "src/new\nline.py", "src/cr\rx.py", 'src/mix \u00e9"\\\t.py', "src/ff\fx.py", "src/vt\vx.py",
          "src/bs\bx.py"]
SUMMARIES = ["Only touches src/.", "Only touches docs/.", "```styxx\nonly_touches: src/\n```", "Changed 1 file.",
             "Changed 2 files.", "Added 1 test.", "Added 0 tests.", "Only touches tests/. Added 1 test.",
             "Modified src/x.py.", "Added the function `test_one`."]


# ---------------------------------------------------------------------------------------------------------------
# the unquoting itself
# ---------------------------------------------------------------------------------------------------------------

UNQUOTED = [
    ('"a/src/caf\\303\\251.py"', "a/src/caf\u00e9.py"),
    ('"src/\\346\\227\\245\\346\\234\\254\\350\\252\\236.py"', "src/\u65e5\u672c\u8a9e.py"),
    ('"emoji\\360\\237\\230\\200.py"', "emoji\U0001F600.py"),
    ('"a\\tb.py"', "a\tb.py"), ('"q\\"uote.py"', 'q"uote.py'), ('"back\\\\slash.py"', "back\\slash.py"),
    ('"bell\\a.py"', "bell\a.py"), ('"\\b\\f\\n\\r\\v"', "\b\f\n\r\v"), ('"del\\177.py"', "del\x7f.py"),
    ('"esc\\033.txt"', "esc\x1b.txt"), ('"mix \\303\\251\\"\\\\\\t.py"', 'mix \u00e9"\\\t.py'),
    ('"plain"', "plain"), ('"sp ace.py"', "sp ace.py"), ('"\\101"', "A"), ('"caf\u00e9 \\303\\251"', "caf\u00e9 \u00e9"),
    ('"bom\\357\\273\\277x"', "bom\ufeffx"), ('"\\364\\217\\277\\277"', "\U0010FFFF"), ('"\\000"', "\x00"),
    ('"\\302\\200"', "\x80"), ('"\\340\\240\\200"', "\u0800"), ('"\\355\\237\\277"', "\ud7ff"),
    ('"\\356\\200\\200"', "\ue000"), ('"\\360\\220\\200\\200"', "\U00010000"),
]
# Quoted, but the bytes its escapes spell are not well-formed UTF-8 (a Latin-1 name, a cut sequence, a surrogate, an
# overlong form, a code point past U+10FFFF, a sequence a raw character parts): left as written, as ef432f35 read
# it. No character stands in for a byte, so two such names keep two keys.
NOT_UTF8 = ['"caf\\351.py"', '"bad\\377\\376.py"', '"trunc\\342\\202.py"', '"sur\\355\\240\\200.py"',
            '"over\\300\\257.py"', '"over\\340\\237\\277"', '"split\\303a\\251"', '"split\\303\\101\\251"',
            '"\\364\\220\\200\\200"', '"\\365\\200\\200\\200"', '"\\200"', '"ok\\303\\251 then \\303"']
# Not git's quoting: left as written.
AS_WRITTEN = ['', '"', '""', 'plain', 'src/x.py', '"open', 'close"', '"a"b"', '"abc\\"', '"\\x41"', '"\\8"', '"\\12"',
              '"\\400"', '"\\4"', '"\\1"', '"\\18a"', '"a\\', '"\\"', ' "a"', '"a" ', '"a"\t', "'a'", '"\\e"', '"\\0"',
              '"\\ a"', '"\\\u0661\u0662\u0663"', '"\\1\u0662\u0663"'] + NOT_UTF8


@pytest.mark.parametrize("written,path", UNQUOTED)
def test_a_quoted_path_is_the_path_it_names(written, path):
    assert N._unquoted(written) == path


@pytest.mark.parametrize("written", AS_WRITTEN)
def test_a_text_that_is_not_gits_quoting_is_left_as_written(written):
    assert N._unquoted(written) == written
    assert N._side_path(written, "a/") == (written[2:] if written.startswith("a/") else written)


def test_every_name_this_module_quotes_unquotes_to_itself():
    for name in HIGH + ALWAYS:
        for quote_path in (True, False):
            assert N._unquoted(c_quote(name, quote_path)) == name, (name, quote_path)
    for name in HIGH:
        assert c_quote(name, False) == name and c_quote(name).startswith('"'), name
    for name in ALWAYS:
        assert c_quote(name, False).startswith('"'), name


def test_the_port_unquotes_as_the_python_does(tmp_path):
    """60,000 texts built from quotes, backslashes, named and octal escapes (whole and cut short), UTF-8 lead and
    continuation bytes in every order, and raw characters outside ASCII: the port's `_unquoted` returns what the
    Python's returns, code unit for code unit. The port reads the escaped bytes with its own `_utf8`; this is what
    holds it to `bytes.decode("utf-8")`, the text where that decodes and no path where it raises."""
    rng = random.Random(169)
    atoms = ['"', "\\", "\\\\", '\\"', "\\n", "\\t", "\\a", "\\b", "\\v", "\\f", "\\r", "\\x", "\\8", "\\0", "\\00",
             "a", "/", ".", " ", "0", "7", "3", "\u00e9", "\u65e5", "\U0001F600", "\x85", "\t"]
    heads = [0xC2, 0xC3, 0xE0, 0xE2, 0xED, 0xEF, 0xF0, 0xF4, 0xF5, 0xC0, 0xC1, 0xFF, 0x80, 0xBF, 0xA0, 0x9F, 0x90,
             0x8F, 0xBB, 0x7F, 0x41, 0x00, 0x22, 0x5C]
    shapes = ['"%s"', '"%s"', '"%s"', '"%s', '%s"', "%s", '"%s" ', ' "%s"']
    items = [{"id": f"t{i}", "written": w} for i, (w, _) in enumerate(UNQUOTED)]
    items += [{"id": f"w{i}", "written": w} for i, w in enumerate(AS_WRITTEN)]
    for i in range(60000):
        parts = []
        for _ in range(rng.randint(0, 9)):
            r = rng.random()
            if r < 0.55:
                parts.append("\\%03o" % (rng.choice(heads) if rng.random() < 0.7 else rng.randint(0, 255)))
            elif r < 0.6:
                parts.append("\\%o" % rng.randint(0, 0o777))
            else:
                parts.append(rng.choice(atoms))
        items.append({"id": f"f{i}", "written": rng.choice(shapes) % "".join(parts)})
    # every run of three bytes from `heads`, where the ill-formed runs of UTF-8 begin and end, and every run of two
    # bytes from 0x80 up: each is held to bytes.decode too
    runs = [bytes([a, b, c]) for a in heads for b in heads for c in heads]
    runs += [bytes([a, b]) for a in range(0x80, 0x100) for b in range(0x80, 0x100)]
    for run in runs:
        written = '"' + "".join("\\%03o" % b for b in run) + '"'
        try:
            want = run.decode("utf-8")
        except UnicodeDecodeError:
            want = written
        assert N._unquoted(written) == want, written
        items.append({"id": "b" + run.hex(), "written": written})
    got = _port(items, tmp_path)
    moved = 0
    for it in items:
        mine = N._unquoted(it["written"])
        moved += mine != it["written"]
        assert got[it["id"]]["path"] == mine, it["written"]
    assert moved > 4000, moved                       # the texts are not all left as written


# ---------------------------------------------------------------------------------------------------------------
# the reporter's case
# ---------------------------------------------------------------------------------------------------------------

ISSUE_DIFF = ('diff --git "a/src/caf\\303\\251.py" "b/src/caf\\303\\251.py"\nindex 1337a53..e7cabca 100644\n'
              '--- "a/src/caf\\303\\251.py"\n+++ "b/src/caf\\303\\251.py"\n@@ -1 +1 @@\n-a = 1\n+a = 2\n')
ISSUE_SUMMARIES = ["Only touches src/.", "```styxx\nonly_touches: src/\n```"]


def test_the_issues_diff_is_this_modules_quoting():
    assert _edit("src/caf\u00e9.py") == ISSUE_DIFF


@pytest.mark.parametrize("summary", ISSUE_SUMMARIES)
def test_the_reporters_claim_is_verified_at_the_raw_door(summary):
    """At ef432f35: CONTRADICTED, `paths outside 'src': ['"b/src/caf/303/251.py"']`, and the gate FAILs."""
    for strict in (False, True):
        g = N.gate_diff_text(summary, ISSUE_DIFF, strict=strict)
        assert [(c.kind, c.verdict, c.why) for c in g.claims] == [
            ("only_touches", "VERIFIED", "all changed paths under prefix")]
        assert g.verdict == "PASS"
    assert N.parse_unified_diff(ISSUE_DIFF)[0] == {"src/caf\u00e9.py": "M"}
    assert list(N.parse_unified_diff_sides(ISSUE_DIFF)) == ["src/caf\u00e9.py"]
    assert [p for p, _ in N._diff_sections(ISSUE_DIFF)] == ["src/caf\u00e9.py"]


def test_the_reporters_claim_is_verified_in_the_port(tmp_path):
    items = [{"id": str(i), "summary": s, "diff": ISSUE_DIFF} for i, s in enumerate(ISSUE_SUMMARIES)]
    got = _port(items, tmp_path)
    for it in items:
        assert got[it["id"]]["off"] == got[it["id"]]["on"] == {
            "verdict": "PASS", "claims": [["only_touches", "VERIFIED", "all changed paths under prefix"]]}
        assert got[it["id"]]["keys"] == [["src/caf\u00e9.py", "M"]]


def test_a_false_claim_about_a_quoted_path_names_the_path():
    """The accusation a false scope claim earns names the file, not its quoted text; it is the unquoted header's."""
    g = N.gate_diff_text("Only touches docs/.", ISSUE_DIFF)
    h = N.gate_diff_text("Only touches docs/.", _edit("src/caf\u00e9.py", quote_path=False))
    assert _rec(g) == _rec(h)
    assert '"b/' not in json.dumps(_rec(g)) and "303" not in json.dumps(_rec(g))


def test_a_header_only_section_keys_as_the_file(tmp_path):
    """The issue's binary: at ef432f35 `src/caf\\303\\251.png` keyed as `src/caf/303/251.png` in both ports."""
    diff = _binary("src/caf\u00e9.png")
    assert N.parse_unified_diff(diff)[0] == {"src/caf\u00e9.png": "M"}
    got = _port([{"id": "bin", "summary": "Only touches src/.", "diff": diff}], tmp_path)
    assert got["bin"]["keys"] == [["src/caf\u00e9.png", "M"]]
    assert _py({"summary": "Only touches src/.", "diff": diff}) == got["bin"]
    assert got["bin"]["off"]["claims"] == [["only_touches", "VERIFIED", "all changed paths under prefix"]]


# ---------------------------------------------------------------------------------------------------------------
# the rule: a quoted header reads as the same header reads where git did not quote it
# ---------------------------------------------------------------------------------------------------------------

def _pairs():
    out = []
    for name in HIGH:
        other = "lib/" + name.split("/")[-1]
        shapes = {"edit": _edit, "created": _created, "deleted": _deleted, "binary": _binary,
                  "test": lambda p, q=True: _created(p, q, added="def test_one(): pass"),
                  "rename": lambda p, q=True: _renamed(p, other, q),
                  "rename-edit": lambda p, q=True: _renamed(other, p, q, edit=True),
                  "two": lambda p, q=True: _edit(p, q) + _edit("src/plain.py", q)}
        for shape, build in shapes.items():
            for k, summary in enumerate(SUMMARIES):
                out.append({"id": f"{name}|{shape}|{k}", "summary": summary, "diff": build(name),
                            "plain": build(name, False)})
    return out


def test_a_quoted_header_reads_as_the_unquoted_header_in_the_python():
    """720 pairs (9 names, 8 shapes of change, 10 summaries): the records are equal, both strict settings, and so
    are the keys. No reason names the overlay's `unreproduced`: its model of main's registrations reads the quoted
    path as main does. At ef432f35, 700 of the 720 read apart."""
    pairs = _pairs()
    assert len(pairs) == 720
    for case in pairs:
        quoted, plain = _py(case), _py({"summary": case["summary"], "diff": case["plain"]})
        assert quoted == plain, case["id"]
        assert "does not reproduce" not in json.dumps(quoted), case["id"]
        assert case["diff"] != case["plain"], case["id"]


def test_a_quoted_header_reads_as_the_unquoted_header_in_the_port_and_as_the_python(tmp_path):
    """The same 720 pairs in the port: quoted equals unquoted, and the port's record equals the Python's."""
    pairs = _pairs()
    items = [{"id": c["id"], "summary": c["summary"], "diff": c["diff"]} for c in pairs]
    items += [{"id": c["id"] + "|plain", "summary": c["summary"], "diff": c["plain"]} for c in pairs]
    got = _port(items, tmp_path)
    for case in pairs:
        assert got[case["id"]] == got[case["id"] + "|plain"], case["id"]
        assert got[case["id"]] == _py(case), case["id"]


def test_a_name_git_always_quotes_keys_as_the_name(tmp_path):
    """A tab, a double quote, a backslash or a control character: git quotes the name whatever core.quotePath says,
    so there is no unquoted header to hold it to. The key is `_norm` of the name in both ports, at every shape of
    change, and both ports give one record."""
    items = []
    for name in ALWAYS:
        for shape, build in (("edit", _edit), ("created", _created), ("deleted", _deleted), ("binary", _binary)):
            diff = build(name)
            status = {"created": "A", "deleted": "D"}.get(shape, "M")
            assert N.parse_unified_diff(diff)[0] == {N._norm(name): status}, (name, shape)
            for k, summary in enumerate(SUMMARIES[:5]):
                items.append({"id": f"{name}|{shape}|{k}", "summary": summary, "diff": diff})
    got = _port(items, tmp_path)
    for it in items:
        assert got[it["id"]] == _py(it), it["id"]
        assert "does not reproduce" not in json.dumps(got[it["id"]]), it["id"]


def test_only_one_side_quoted(tmp_path):
    """git quotes each side of a header by itself: a rename from a plain name to one outside ASCII."""
    diff = _renamed("src/plain.py", "src/caf\u00e9.py", edit=True)
    assert diff.startswith('diff --git a/src/plain.py "b/src/caf\\303\\251.py"\n')
    assert N.parse_unified_diff(diff)[0] == {"src/caf\u00e9.py": "M"}
    assert N.parse_unified_diff_renames(diff) == ["src/plain.py"]
    back = _renamed("src/caf\u00e9.py", "lib/plain.py")
    assert N.parse_unified_diff(back)[0] == {"lib/plain.py": "M"}
    assert N.parse_unified_diff_renames(back) == ["src/caf\u00e9.py"]
    # #174 reads the quoted old path: every key lies under lib/, the old path does not, and the claim abstains
    g = N.gate_diff_text("Only touches lib/.", back)
    assert [(c.kind, c.verdict) for c in g.claims] == [("only_touches", "UNCHECKABLE")] and "#174" in g.claims[0].why
    # ... and where the old path lies under the prefix too, the claim is verified (at ef432f35 the quoted old path
    # `"src/caf/303/251.py"` lay outside every prefix, as #174's docstring says)
    g = N.gate_diff_text("Only touches src/.", _renamed("src/caf\u00e9.py", "src/plain.py"))
    assert [(c.kind, c.verdict, c.why) for c in g.claims] == [
        ("only_touches", "VERIFIED", "all changed paths under prefix")]
    items = [{"id": "to", "summary": "Only touches src/.", "diff": diff},
             {"id": "back", "summary": "Only touches lib/.", "diff": back}]
    got = _port(items, tmp_path)
    for it in items:
        assert got[it["id"]] == _py(it), it["id"]


def test_a_test_in_a_quoted_python_file_is_counted():
    """#178 reads a `def` only in a section whose path ends in .py or .pyi. At ef432f35 the quoted path ended in
    `.py"`, so a true "Added 1 test." abstained as outside Python source."""
    diff = _created("tests/test_caf\u00e9.py", added="def test_one(): pass")
    g = N.gate_diff_text("Added 1 test.", diff)
    assert [(c.kind, c.verdict) for c in g.claims] == [("tests_added", "VERIFIED")]
    assert _rec(g) == _rec(N.gate_diff_text("Added 1 test.", _created("tests/test_caf\u00e9.py", False,
                                                                     added="def test_one(): pass")))


def test_two_names_that_are_not_utf8_keep_two_keys(tmp_path):
    """Two Latin-1 names, `caf\\350.py` and `caf\\351.py`, edited in one diff. Neither is UTF-8, so each header is left
    as written and the two keep the two keys ef432f35 gave them: the true "2 files changed." is VERIFIED and the
    false "1 file changed." CONTRADICTED, as at ef432f35, in both ports. (Read with U+FFFD for each byte, the two
    names would be one key, and the two verdicts would trade places.)"""
    def sec(q: str) -> str:
        return (f'diff --git "a/src/{q}.py" "b/src/{q}.py"\nindex 1337a53..e7cabca 100644\n--- "a/src/{q}.py"\n'
                f'+++ "b/src/{q}.py"\n@@ -1 +1 @@\n-a = 1\n+a = 2\n')

    diff = sec("caf\\350") + sec("caf\\351")
    assert N.parse_unified_diff(diff)[0] == {'"b/src/caf/350.py"': "M", '"b/src/caf/351.py"': "M"}
    want = {"2 files changed.": ("VERIFIED", "PASS"), "1 file changed.": ("CONTRADICTED", "FAIL")}
    items = [{"id": s, "summary": s, "diff": diff} for s in want]
    got = _port(items, tmp_path)
    for it in items:
        g = N.gate_diff_text(it["summary"], diff)
        assert ([c.verdict for c in g.claims][0], g.verdict) == want[it["id"]], it["id"]
        assert got[it["id"]] == _py(it), it["id"]
        assert got[it["id"]]["keys"] == [['"b/src/caf/350.py"', "M"], ['"b/src/caf/351.py"', "M"]]
    # the git door, on the rows git writes for the same two names
    assert N._unquoted('"src/caf\\350.py"') == '"src/caf\\350.py"'


def test_a_quoted_header_carries_what_a_bare_header_cannot(tmp_path):
    """Where the module's one-sentence rule stops. A name that ends in white space, or holds a character the two
    readers split a line on or strip apart, is not carried by a bare header: a reader cuts U+00A0 from its end, and
    the overlay abstains on a bare header that holds U+2028, U+2029, U+0085 or U+FEFF (#121). The quoted header
    holds only escapes, so both ports read the whole name from it and decide, alike. The reasons are not compared:
    one that quotes such a name writes it as each port's repr does, and Python's repr() escapes each of these code
    points where the port's writes it raw (a gap of the port's that is older than #169 and not this change's)."""
    items = []
    for name in ["src/x.py\u00a0", "src/x\u00a0y.py", "src/x\u2028y.py", "src/x\u2029.py", "src/x\ufeffy.py",
                 "src/x\u0085y.py", "src/x.py\u0085"]:
        diff, bare = _edit(name), _edit(name, False)
        assert N.parse_unified_diff(diff)[0] == {name: "M"}, ascii(name)
        g = N.gate_diff_text("Only touches src/.", diff)
        assert [(c.verdict, c.why) for c in g.claims] == [("VERIFIED", "all changed paths under prefix")], ascii(name)
        h = N.gate_diff_text("Only touches src/.", bare)
        if name.endswith("\u00a0"):
            assert list(N.parse_unified_diff(bare)[0]) == ["src/x.py"]         # the bare header lost the name's end
        elif "\u00a0" not in name:
            assert [c.verdict for c in h.claims] == ["UNCHECKABLE"] and "#121" in h.claims[0].why, ascii(name)
        for k, summary in enumerate(SUMMARIES):
            items.append({"id": f"{ascii(name)}|{k}", "summary": summary, "diff": diff})
    got = _port(items, tmp_path)
    for it in items:
        mine = _py(it)
        for mode in ("off", "on"):
            assert got[it["id"]][mode]["verdict"] == mine[mode]["verdict"], (it["id"], mode)
            assert [c[:2] for c in got[it["id"]][mode]["claims"]] == [c[:2] for c in mine[mode]["claims"]], it["id"]


def test_a_header_that_only_looks_quoted_is_read_as_written(tmp_path):
    """Headers that only look quoted are read as written, so their keys are the keys ef432f35 gave them (the `---`
    and `+++` text with its quotes, backslashes turned by `_norm`): an escape git does not write, a quote inside,
    nothing after the opening quote, text after the closing quote. The last two cases are quoted and do move: a
    `"/dev/null"` in quotes is not git's `/dev/null`, so the status letter is read on the header as it is written,
    and the path beside it is the one the quotes name (`dev/null` and `src/x.py` here; ef432f35 kept the quotes)."""
    def raw(old: str, new: str) -> str:
        return f"--- {old}\n+++ {new}\n@@ -1 +1 @@\n-a = 1\n+a = 2\n"

    cases = [('"a/src/x\\q.py"', '"b/src/x\\q.py"', {'"b/src/x/q.py"': "M"}),
             ('"a/src/x"y.py"', '"b/src/x"y.py"', {'"b/src/x"y.py"': "M"}),
             ('"a/src/x.py', '"b/src/x.py', {'"b/src/x.py': "M"}),
             ('"a/src/x.py"z', '"b/src/x.py"z', {'"b/src/x.py"z': "M"}),
             ('"a/src/x\\12.py"', '"b/src/x\\12.py"', {'"b/src/x/12.py"': "M"}),
             ('"a/src/x.py"', '"/dev/null"', {"dev/null": "M"}),
             ('"/dev/null"', '"b/src/x.py"', {"src/x.py": "M"})]
    items = []
    for i, (old, new, keys) in enumerate(cases):
        diff = raw(old, new)
        assert N.parse_unified_diff(diff)[0] == keys, (old, new)
        items.append({"id": str(i), "summary": "Only touches src/.", "diff": diff})
    got = _port(items, tmp_path)
    for it in items:
        assert got[it["id"]] == _py(it), it["id"]


def test_the_hand_written_quoted_space_reads_as_the_file():
    """The review note's example, which git does not write (it does not quote a space): at ef432f35 CONTRADICTED,
    `paths outside 'src': ['"b/src/sp ace.py"']`. It is valid quoting, and names src/sp ace.py."""
    diff = ('diff --git "a/src/sp ace.py" "b/src/sp ace.py"\n--- "a/src/sp ace.py"\n+++ "b/src/sp ace.py"\n'
            "@@ -1 +1 @@\n-a = 1\n+a = 2\n")
    g = N.gate_diff_text("Only touches src/.", diff)
    assert [(c.kind, c.verdict, c.why) for c in g.claims] == [
        ("only_touches", "VERIFIED", "all changed paths under prefix")]
    assert N.parse_unified_diff(diff)[0] == {"src/sp ace.py": "M"}


def test_a_seam_character_beside_a_quoted_header_reads_alike_in_both_ports(tmp_path):
    """#205's seam: a code point only one port's strip()/trim() removes, at an edge of a `---` or `+++` header. One
    port then reads the quoted text bare and unquotes it, and the other reads it with the code point and leaves it
    as written. Every claim this module's summaries make takes one verdict in both ports all the same, and so does
    the gate: alone, and beside a plain Python or Markdown section, where #205's header abstention stands down
    because another header names a Python file alike and the `def` counts rest on `_diff_sections` reading the
    quoted header on `_edge_cut` in both ports. The reasons are not compared: the overlay's quotes main's reading,
    which is each port's own on such a header, quoted or not."""
    items = []
    name = "tests/test_caf\u00e9.py"
    qa, qb = _side("a/", name, True), _side("b/", name, True)
    plain_py = _edit("src/plain.py", added="b = 2")
    plain_md = _edit("docs/r.md", added="b")
    for k, ch in enumerate(["\x85", "\ufeff", "\x1c", "\x1d", "\x1e", "\x1f", "\xa0", "\u2028", "\u180e"]):
        for where in ("lead", "trail"):
            for line in ("---", "+++", "both", "del", "new"):
                wa = (ch + qa if where == "lead" else qa + ch) if line in ("---", "both", "del") else qa
                wb = (ch + qb if where == "lead" else qb + ch) if line in ("+++", "both", "new") else qb
                if line == "del":
                    diff = f"--- {wa}\n+++ /dev/null\n@@ -1,2 +0,0 @@\n-a = 1\n-def test_one(): pass\n"
                elif line == "new":
                    diff = f"--- /dev/null\n+++ {wb}\n@@ -0,0 +1,2 @@\n+def test_one(): pass\n+class Foo: pass\n"
                else:
                    diff = f"--- {wa}\n+++ {wb}\n@@ -1 +1,2 @@\n a = 1\n+def test_one(): pass\n"
                for lay, whole in (("alone", diff), ("py", diff + plain_py), ("md", diff + plain_md),
                                   ("pyfirst", plain_py + diff)):
                    for j, summary in enumerate(SUMMARIES):
                        items.append({"id": f"{k}|{where}|{line}|{lay}|{j}", "summary": summary, "diff": whole})
    assert len(items) == 3600
    # the section the `def` counts read is one path in both ports, whatever stands at the header's edge
    for ch in ("\ufeff", "\x85", "\x1c"):
        for written in (qb + ch, ch + qb, ch + qb + ch):
            assert [p for p, _ in N._diff_sections(f"--- /dev/null\n+++ {written}\n@@ -0,0 +1 @@\n+a = 1\n")] == [name]
            assert [p for p, _ in N._diff_sections(
                f"--- {written.replace(qb, qa)}\n+++ /dev/null\n@@ -1 +0,0 @@\n-a = 1\n")] == [name]
    got = _port(items, tmp_path)
    for it in items:
        mine = _py(it)
        for mode in ("off", "on"):
            assert got[it["id"]][mode]["verdict"] == mine[mode]["verdict"], (it["id"], mode)
            assert [c[:2] for c in got[it["id"]][mode]["claims"]] == [c[:2] for c in mine[mode]["claims"]], it["id"]


# ---------------------------------------------------------------------------------------------------------------
# the git door, against a real repository
# ---------------------------------------------------------------------------------------------------------------

def _git(repo: Path, *args: str) -> str:
    r = subprocess.run([GIT, "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
                       cwd=repo, capture_output=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1000:]
    return r.stdout.decode("utf-8", "replace")


def _repo(tmp_path: Path, names) -> Path:
    if GIT is None:
        _missing("git", "the git door half of this check")
    repo = tmp_path / "q"
    repo.mkdir()
    _git(repo, "init", "-q")
    for name in names:
        p = repo / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("a = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    for name in names:
        (repo / name).write_text("a = 2\n", encoding="utf-8")
    _git(repo, "commit", "-qam", "change")
    return repo


def test_the_reporters_claim_is_verified_at_the_git_door(tmp_path):
    """The issue's reproduction. At ef432f35: CONTRADICTED, `paths outside 'src': ['"src/caf/303/251.py"']`."""
    repo = _repo(tmp_path, ["src/caf\u00e9.py"])
    assert _git(repo, "diff", "--name-status", "HEAD~1", "HEAD") == 'M\t"src/caf\\303\\251.py"\n'
    assert _git(repo, "diff", "HEAD~1", "HEAD").startswith('diff --git "a/src/caf\\303\\251.py" "b/src/caf\\303\\251.py"\n')
    for summary in ISSUE_SUMMARIES:
        for strict in (False, True):
            g = N.gate_diff(summary, repo, "HEAD~1", "HEAD", strict=strict)
            assert [(c.kind, c.verdict, c.why) for c in g.claims] == [
                ("only_touches", "VERIFIED", "all changed paths under prefix")]
            assert g.verdict == "PASS"
    # the raw door over the same diff text gives the same record
    text = _git(repo, "diff", "HEAD~1", "HEAD")
    assert _rec(N.gate_diff_text("Only touches src/.", text)) == _rec(N.gate_diff("Only touches src/.", repo,
                                                                                 "HEAD~1", "HEAD"))


def test_the_git_door_reads_alike_whatever_core_quotepath_says(tmp_path):
    """One repository read twice, with core.quotePath as git ships it and with it off: the records are equal."""
    repo = _repo(tmp_path, ["src/caf\u00e9.py", "src/\u65e5\u672c\u8a9e.py", "docs/na\u00efve file.md"])
    (repo / "lib\u00e9").mkdir()
    _git(repo, "mv", "src/caf\u00e9.py", "lib\u00e9/caf\u00e9.py")
    _git(repo, "commit", "-qm", "move")
    summaries = SUMMARIES + ["Only touches src/ and docs/.", "Changed 3 files.", "Only touches lib\u00e9/."]
    for base in ("HEAD~1", "HEAD~2"):
        quoted = [_rec(N.gate_diff(s, repo, base, "HEAD")) for s in summaries]
        assert '"' in _git(repo, "diff", "--name-status", base, "HEAD")
        _git(repo, "config", "core.quotePath", "false")
        assert '"' not in _git(repo, "diff", "--name-status", base, "HEAD")
        plain = [_rec(N.gate_diff(s, repo, base, "HEAD")) for s in summaries]
        _git(repo, "config", "--unset", "core.quotePath")
        assert quoted == plain, base
        assert "does not reproduce" not in json.dumps(quoted)


def test_this_modules_quoting_is_gits(tmp_path):
    """`c_quote` against the git on PATH, both settings of core.quotePath, at both places a door reads: the rows of
    --name-status and the headers of the diff. Names a Windows file system refuses are left out there."""
    names = list(HIGH)
    if os.name != "nt":
        names += ALWAYS
    repo = _repo(tmp_path, names)
    for quote_path in (True, False):
        setting = "core.quotePath=" + ("true" if quote_path else "false")
        rows = N._git_lines(_git(repo, "-c", setting, "diff", "--name-status", "HEAD~1", "HEAD"))
        assert sorted(rows) == sorted("M\t" + c_quote(n, quote_path) for n in names)
        assert sorted(N._unquoted(r.split("\t")[-1]) for r in rows) == sorted(names)
        text = _git(repo, "-c", setting, "diff", "HEAD~1", "HEAD")
        heads = [x for x in N._git_lines(text) if x.startswith(("diff --git ", "--- ", "+++ "))]
        want = []
        for n in sorted(names, key=lambda n: n.encode("utf-8")):
            a, b = c_quote("a/" + n, quote_path), c_quote("b/" + n, quote_path)
            want += [f"diff --git {a} {b}", "--- " + _line("a/", n, quote_path), "+++ " + _line("b/", n, quote_path)]
        assert heads == want
        assert N.parse_unified_diff(text)[0] == {N._norm(n): "M" for n in names}
