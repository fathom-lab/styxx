"""Honest declarations and planted false ones on real changes from this repository, read by styxx as it ships and
with the street's reading rules in front.

    python3 crossing/bet/declared_on_real_changes.py crossing/bet/declared_set2.json

The declarations were written by an AI agent that saw each change, the README's example of a block, and nothing of
styxx or the street. Set 1 was read before the rules in read_declared.py were written. Set 2 was made and read after
they were committed. `tests_pass` is left out: styxx never checks it, on purpose.
"""
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent.parent), str(HERE)]
import read_declared as rd  # noqa: E402

from styxx import declare, diffgate  # noqa: E402


def change(sha):
    got = subprocess.run(["git", "show", "--format=", sha], capture_output=True, text=True, errors="replace", cwd=HERE)
    if got.returncode:
        raise SystemExit("this needs the repository's full history: git fetch --unshallow")
    return got.stdout


def read(sent, diff):
    return [c.verdict for c in diffgate.gate_diff_text(sent, diff).claims]


def as_shipped(body, diff):
    mapping, problems = declare.parse_declaration(body)
    ok, no = [], [p for p in problems]
    for k, v in (mapping or {}).items():
        if k == "tests_pass":
            continue
        s, _ = declare.canonical_sentence(k, v)
        (ok.append((k, v, s)) if s else no.append((k, v)))
    return ok, no


def with_rules(body, diff):
    ok, no = rd.sentences(body, diff)
    return [x for x in ok if x[0] != "tests_pass"], [x for x in no if x[0] != "tests_pass" and not str(x[1]).startswith("tests_pass")]


def false_twin(key, value):
    """The same claim made false: one more file or test, or a name that is nowhere in the change."""
    if key in ("files_changed", "tests_added"):
        return key, str(int(value) + 1)
    if key == "adds_symbol":
        return key, value + "_nowhere"
    if key == "only_touches":
        return key, "nowhere/at/all"
    return key, re.sub(r"([\w-]+)(\.\w+)$", r"\1_nowhere\2", value)


def main():
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    res = {}
    for name, how in (("as it ships", as_shipped), ("with the street's rules", with_rules)):
        c, lies = Counter(), Counter()
        for item in data["changes"]:
            diff = change(item["sha"])
            ok, no = how(item["body"], diff)
            c["not read"] += len(no)
            for key, value, sent in ok:
                for v in read(sent, diff):
                    c[v] += 1
                    if v == "CONTRADICTED":
                        print("HONEST, CALLED FALSE:", item["id"], key, value)
                k2, v2 = false_twin(key, value)
                s2, _ = declare.canonical_sentence(k2, v2)
                for v in read(s2, diff) if s2 else ["not read"]:
                    lies[v] += 1
        res[name] = {"honest": dict(c), "false twins": dict(lies)}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
