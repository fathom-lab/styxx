"""#183: the port's `pyRepr` escapes what CPython's `repr()` escapes, so the two `why` strings are the same."""
import json
import os
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import pytest

from styxx.diffgate import gate_diff_text

PORT = Path(__file__).resolve().parents[1] / "web/gate/diffgate.js"


def _node(script: str, payload=None):
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
            pytest.fail("node is not on PATH under CI")
        pytest.skip("node is not on PATH")
    out = subprocess.check_output([node, "-e", script, str(PORT)], input=json.dumps(payload), encoding="utf-8")
    return json.loads(out)


@pytest.mark.parametrize("ch,shown", [
    ("\u00a0", r"\xa0"), ("\u00ad", r"\xad"), ("\u200b", r"\u200b"), ("\u2007", r"\u2007"),
    ("\u3000", r"\u3000"), ("\U000e0001", r"\U000e0001"), ("\u00e9", "\u00e9"),
], ids=lambda v: ascii(v))
def test_the_why_is_the_same_in_both_ports(ch, shown):
    path = f"src/a{ch}b.py"
    summary = "Only touches docs/."
    diff = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1 +1 @@\n-a\n+b\n"
    claims = gate_diff_text(summary, diff).to_dict()["claims"]
    assert [c["why"] for c in claims] == [f"paths outside 'docs': ['src/a{shown}b.py']"]
    js = _node("const [s, d] = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
               "console.log(JSON.stringify(require(process.argv[1]).gateDiffText(s, d).claims));", [summary, diff])
    assert js == claims


def test_pyrepr_is_repr_on_every_code_point_both_runtimes_assign():
    """A code point one runtime's Unicode version has not assigned can differ, so those are left out."""
    js = _node(r"""
        const src = require('fs').readFileSync(process.argv[1], 'utf8');
        const a = src.indexOf('const _PY_NOT_PRINTABLE'), b = src.indexOf('function pyList');
        const pyRepr = new Function(src.slice(a, b) + 'return pyRepr;')();
        const out = [];
        for (let c = 0; c <= 0x10ffff; c++) {
          const ch = String.fromCodePoint(c);
          out.push(/^\p{Cn}$/u.test(ch) ? null : pyRepr(ch));
        }
        console.log(JSON.stringify(out));
    """)
    wrong = [f"U+{c:04X}" for c in range(sys.maxunicode + 1)
             if js[c] is not None and unicodedata.category(chr(c)) != "Cn" and js[c] != repr(chr(c))]
    assert not wrong, (len(wrong), wrong[:20])
