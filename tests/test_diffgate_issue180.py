"""#180: compare complete Python identifiers as the parser binds them."""
import ast
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from styxx.diffgate import gate_diff, gate_diff_text


PORT = Path(__file__).resolve().parents[1] / "web/gate/diffgate.js"
CASES = [
    ("src/a.py", "def \ufb01nd():", "find"),
    ("src/b.py", "def cafe\u0301():", "café"),
    ("tests/test_c.py", "def \uff54est_x():", "test_x"),
]


def new_file(path, source):
    lines = source.splitlines()
    return (f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n"
            f"@@ -0,0 +1,{len(lines)} @@\n" + "".join(f"+{line}\n" for line in lines))


def check(summary, diff, verdict, name=None, reason=None):
    claims = gate_diff_text(summary, diff).to_dict()["claims"]
    assert [c["verdict"] for c in claims] == [verdict], claims
    if name is not None:
        assert claims[0]["detail"]["name"] == name
        assert name in claims[0]["why"]
    if reason:
        assert reason in claims[0]["why"]
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is unavailable")
    script = """
        const [summary, diff] = JSON.parse(require('fs').readFileSync(0, 'utf8'));
        console.log(JSON.stringify(require(process.argv[1]).gateDiffText(summary, diff).claims));
    """
    result = subprocess.check_output([node, "-e", script, str(PORT)], input=json.dumps([summary, diff]),
                                     encoding="utf-8")
    assert json.loads(result) == claims


@pytest.mark.parametrize("path,header,expected", CASES)
def test_new_file(tmp_path, path, header, expected):
    source = header + "\n    pass\n"
    name = ast.parse(source).body[0].name
    assert name == expected
    if name.startswith("test_"):
        prose, declaration = "Added 1 test.", "tests_added: 1"
    else:
        prose, declaration = f"Added function {name}.", f"adds_symbol: {name}"

    def git(*args):
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                        "-c", "commit.gpgsign=false", *args], cwd=tmp_path, check=True)

    git("init", "-q")
    git("commit", "-qm", "base", "--allow-empty")
    target = tmp_path / path
    target.parent.mkdir()
    target.write_text(source, encoding="utf-8")
    git("add", path)
    git("commit", "-qm", "add definition")
    for summary in (prose, f"```styxx\n{declaration}\n```"):
        check(summary, new_file(path, source), "VERIFIED", None if name.startswith("test_") else name)
        assert [c.verdict for c in gate_diff(summary, tmp_path, "HEAD~1", "HEAD").claims] == ["VERIFIED"]


@pytest.mark.parametrize("header,kind,claim", [
    ("async def find():", "function", "\ufb01nd"),
    ("class Café:", "class", "Cafe\u0301"),
    ("def _π():", "function", "_π"),
    ("def \U0001d465():", "function", "x"),
    ("def Δelta():", "function", "Δelta"),
])
def test_claim_spelling(header, kind, claim):
    diff = new_file("src/a.py", header + "\n    pass\n")
    check(f"Added {kind} `{claim}`.", diff, "VERIFIED", claim)
    check(f"```styxx\nadds_symbol: {claim}\n```", diff, "VERIFIED", claim)


@pytest.mark.parametrize("header", ["def cafe\u0301():", "def cafe\u0338():", "ｄｅｆ cafe():"])
def test_different_identifier_or_keyword(header):
    check("Added function cafe.", new_file("a.py", header + "\n    pass\n"), "CONTRADICTED", "cafe")


@pytest.mark.parametrize("previous", ["-def ｔest_x():", "-def test_x():", " def ｔest_x():"])
def test_changed_test(previous):
    count = 2 if previous.startswith(" ") else 1
    diff = (f"--- a/test_c.py\n+++ b/test_c.py\n@@ -1 +1,{count} @@\n"
            f"{previous} pass\n+async def ｔest_x(): pass\n")
    check("Added 1 test.", diff, "UNCHECKABLE", reason="#101")
    check("Added function ｔest_x.", diff, "UNCHECKABLE", "ｔest_x", "#101")


@pytest.mark.parametrize("keyword", ["def", "class"])
def test_bare_keyword_before_indented_definition(keyword):
    diff = new_file("README.md", keyword) + new_file("a.py", "    def foo(self): pass\n")
    check("Added function foo.", diff, "VERIFIED", "foo")
    check("Added 1 test.", new_file("test_a.py", f"{keyword}\n    def test_x(self): pass\n"), "VERIFIED")


@pytest.mark.parametrize("prefix", ["class Café:", "def ﬁnd(): pass;"])
@pytest.mark.parametrize("marker", ["-", " "])
def test_inline_test_after_bound_name(prefix, marker):
    count = 2 if marker == " " else 1
    diff = (f"--- a/test_a.py\n+++ b/test_a.py\n@@ -1 +1,{count} @@\n"
            f"{marker}{prefix} def test_x(): pass\n+def test_x(): return 1\n")
    check("Added 1 test.", diff, "UNCHECKABLE", reason="#101")


@pytest.mark.parametrize("name", ["\u0301cafe", "a²"])
def test_invalid_identifier_in_declaration(name):
    check(f"```styxx\nadds_symbol: {name}\n```", new_file("a.py", "def a(): pass\n"),
          "UNCHECKABLE", reason="MALFORMED")


def test_placement_seam_and_duplicate():
    source = "async def ｔest_x(): pass\n"
    docs = new_file("a.py", "pass\n") + new_file("a.md", source)
    bom = new_file("a.py", "\ufeff" + source)
    for summary in ("Added 1 test.", "Added function test_x."):
        check(summary, docs, "UNCHECKABLE", reason="#178")
        check(summary, bom, "UNCHECKABLE", reason="#205")
    check("Added 2 tests.", new_file("a.py", source + "def test_x(): pass\n"), "UNCHECKABLE", reason="#179")
