"""The list of code points both ports carry as _NAME_SKEW_RANGES, and how to move it.

Each port reads a Python name with its runtime's identifier table: `str.isidentifier()` in
styxx/diffgate.py, `\\p{XID_Start}` and `\\p{XID_Continue}` in web/gate/diffgate.js. The tables
agree only where the runtimes carry one Unicode version, so both ports also carry one list: every
code point that may continue a name at the CEILING (the newest Unicode version a runtime of either
port carries) and not at the FLOOR (the oldest: CPython 3.9's Unicode 13.0 today). A name is read
with the runtime's table plus the list, and no claim is decided on a name that holds a listed code
point. Unicode never takes a code point out of XID_Continue, so with the list every runtime between
the floor and the ceiling reads a name to the same extent.

    python name_skew.py --check
        the two ports carry one string; this interpreter's table minus the list is the floor
        (FLOOR_COUNT code points, FLOOR_SHA); the same for `node` when it is on PATH

    python name_skew.py --dump table.json          this interpreter's table, as ranges
    python name_skew.py --dump-node table.json     the table of `node` on PATH, as ranges
    python name_skew.py --list floor.json ceiling.json
        the string for the two tables: paste it into _NAME_SKEW_RANGES in BOTH ports, in one commit

To move the ceiling (a runtime knows an identifier character in neither set, and
tests/test_diffgate_name_skew.py fails on it): --dump or --dump-node under the new runtime, --dump
under the oldest interpreter CI runs, then --list. To move the floor (the oldest supported Python
changes): the same, with the new oldest interpreter's table as the floor; then set FLOOR_UNICODE,
FLOOR_COUNT and FLOOR_SHA below from --dump's output under it. Either move changes both ports, so
the pins that name them move in the same commit (tests/_p2a_ref.py, py_side.py, the README).

Today: floor 13.0 (CPython 3.9.25), ceiling 17.0 (Node 22.23.5); 14,806 code points in 116 ranges.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
PY = REPO / "styxx" / "diffgate.py"
JS = HERE.parent / "diffgate.js"

FLOOR_UNICODE = "13.0.0"
FLOOR_COUNT = 134415                 # the code points that may continue a name at the floor
FLOOR_SHA = "36d18ced1295410230547a7aa8ff42aa58fe3ea589e7499a12b2727f8827cb34"   # sha256 of their ranges, as text()
LIST_SHA = "11832225a4e88b5a72c45f4118b22a328e474232fec3af8e117cad628be00df2"    # sha256 of _NAME_SKEW_RANGES

_NODE_DUMP = (
    'const c=/^\\p{XID_Continue}$/u,o=[];'
    'for(let p=0;p<0x110000;p++){if(p>=0xD800&&p<=0xDFFF)continue;'
    'if(c.test(String.fromCodePoint(p))){if(o.length&&o[o.length-1][1]===p-1)o[o.length-1][1]=p;else o.push([p,p]);}}'
    'console.log(JSON.stringify({runtime:"node "+process.version,unicode:process.versions.unicode,ranges:o}));')


def ranges(cps) -> list:
    out: list = []
    for cp in sorted(cps):
        if out and out[-1][1] == cp - 1:
            out[-1][1] = cp
        else:
            out.append([cp, cp])
    return out


def text(rs) -> str:
    """Ranges as the ports carry them: hex, inclusive, upper case, at least four digits, one space between."""
    return " ".join(f"{a:04X}" if a == b else f"{a:04X}-{b:04X}" for a, b in rs)


def parse(s: str) -> set:
    out: set = set()
    for r in s.split():
        a, _, b = r.partition("-")
        out.update(range(int(a, 16), int(b or a, 16) + 1))
    return out


def python_table() -> dict:
    cps = [cp for cp in range(0x110000) if ("_" + chr(cp)).isidentifier()]
    return {"runtime": "python " + sys.version.split()[0], "unicode": unicodedata.unidata_version, "ranges": ranges(cps)}


def node_table(node: str | None = None) -> dict:
    node = node or shutil.which("node")
    if not node:
        sys.exit("node is not on PATH")
    r = subprocess.run([node, "-e", _NODE_DUMP], capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        sys.exit(r.stderr)
    return json.loads(r.stdout)


def table_set(table: dict) -> set:
    return {cp for a, b in table["ranges"] for cp in range(a, b + 1)}


def python_list() -> str:
    m = re.search(r'^_NAME_SKEW_RANGES = \(\n((?:    "[^"\n]*"\n?)+)\)', PY.read_text(encoding="utf-8"), re.M)
    assert m, "styxx/diffgate.py no longer carries _NAME_SKEW_RANGES in the form this script reads"
    return "".join(re.findall(r'"([^"]*)"', m.group(1)))


def port_list(path: Path = JS) -> str:
    m = re.search(r'^const _NAME_SKEW_RANGES =\n((?:  "[^"\n]*"(?: \+)?\n?)+);', path.read_text(encoding="utf-8"), re.M)
    assert m, f"{path.name} no longer carries _NAME_SKEW_RANGES in the form this script reads"
    return "".join(re.findall(r'"([^"]*)"', m.group(1)))


def beyond(table: dict, listed: set) -> tuple:
    """(the code points of `table` outside the list, whether they are the floor exactly)."""
    rest = table_set(table) - listed
    return rest, (len(rest) == FLOOR_COUNT
                  and hashlib.sha256(text(ranges(rest)).encode("ascii")).hexdigest() == FLOOR_SHA)


def check() -> int:
    py, js = python_list(), port_list()
    bad = 0
    if py != js:
        print("the two ports carry different lists")
        bad = 1
    if hashlib.sha256(py.encode("ascii")).hexdigest() != LIST_SHA:
        print("styxx/diffgate.py's list is not the one this script pins (LIST_SHA)")
        bad = 1
    listed = parse(py)
    tables = [python_table()] + ([node_table()] if shutil.which("node") else [])
    for t in tables:
        rest, ok = beyond(t, listed)
        known = len(table_set(t) & listed)
        print(f"{t['runtime']} (Unicode {t['unicode']}): {len(rest)} code points may continue a name outside the "
              f"list, {known} of the {len(listed)} listed are known to it: {'the floor' if ok else 'NOT the floor'}")
        if not ok:
            extra = text(ranges(rest))
            print("  outside the list and the floor, or missing from the floor; ranges outside the list hash to "
                  + hashlib.sha256(extra.encode('ascii')).hexdigest())
            bad = 1
    return bad


def main(argv: list) -> int:
    if argv[:1] == ["--check"]:
        return check()
    if argv[:1] in (["--dump"], ["--dump-node"]) and len(argv) == 2:
        t = python_table() if argv[0] == "--dump" else node_table()
        Path(argv[1]).write_text(json.dumps(t), encoding="utf-8")
        cps = table_set(t)
        print(f"{t['runtime']} (Unicode {t['unicode']}): {len(cps)} code points may continue a name; "
              f"sha256 of their ranges {hashlib.sha256(text(t['ranges']).encode('ascii')).hexdigest()}")
        return 0
    if argv[:1] == ["--list"] and len(argv) == 3:
        floor, ceiling = (json.loads(Path(p).read_text(encoding="utf-8")) for p in argv[1:])
        lo, hi = table_set(floor), table_set(ceiling)
        if not lo <= hi:
            sys.exit("the floor's table is not inside the ceiling's: the arguments are floor, then ceiling")
        rs = ranges(hi - lo)
        s = text(rs)
        print(f"floor {floor['runtime']} (Unicode {floor['unicode']}), ceiling {ceiling['runtime']} "
              f"(Unicode {ceiling['unicode']}): {len(hi - lo)} code points in {len(rs)} ranges, "
              f"sha256 {hashlib.sha256(s.encode('ascii')).hexdigest()}")
        print(s)
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
