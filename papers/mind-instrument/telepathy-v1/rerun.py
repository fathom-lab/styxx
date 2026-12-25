"""Rerun the telepathy studies from the committed arrays and compare every number with the committed receipts.

    python papers/mind-instrument/telepathy-v1/rerun.py                 the phrase study, about 5 minutes on 4 cores
    python papers/mind-instrument/telepathy-v1/rerun.py --set main      five studies, about half an hour
    python papers/mind-instrument/telepathy-v1/rerun.py --set all       every sealed study with a receipt, about 5 hours
    python papers/mind-instrument/telepathy-v1/rerun.py --only own      one by name; --list shows the names

It needs Linux, macOS or WSL, Python 3.9 or later, numpy and a clone of this repository. (The runners hand their arrays
to worker processes by forking, which Windows cannot do; this script asks for it where it is not the default.) No GPU,
no model, no download, nothing sent anywhere.
It writes into a new directory of its own (or --out DIR) and changes no committed file.

For each study it runs that study's own runner, unmodified, and reports:

- whether the locked files are the ones the committed receipt was made with;
- whether the verdict and every gate come out the same;
- how many of the receipt's numbers come out the same to 0.002, and the largest difference.

A study MATCHES when its locked files, verdict and gates are the same and at least 0.99 of its numbers agree to 0.002.
Everything is seeded, but another numpy or another processor can round differently and send a search another way, so
small differences are expected on another machine and are printed, not hidden.

**What a match shows:** that the numbers follow from the arrays and the code. It does not check the arrays. Those came
from the models on one laptop; `RERUN.md` says how to make them again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOL, ENOUGH = 0.002, 0.99
STUDIES = {k: (f"run_{k}.py", f"receipt_{k}.json") for k in
           ("search", "landmarks", "vote", "hub", "clean_searches", "forward", "contact", "interpreter", "nolist",
            "cloud", "blend", "tuned", "own", "phrase", "sentence", "vocab",
            "signals", "swap", "scenes")}
SETS = {"quick": ["phrase"], "main": ["nolist", "blend", "tuned", "own", "phrase"], "all": list(STUDIES)}


# Runs a runner as if from the command line, with worker processes made by forking.
FORK = ("import multiprocessing, runpy, sys; multiprocessing.set_start_method('fork'); "
        "sys.argv = sys.argv[1:]; sys.path.insert(0, sys.argv.pop(0)); runpy.run_path(sys.argv[0], run_name='__main__')")


def pairs(a, b, path="result"):
    """Every number of receipt part `a` beside its fellow in `b`: (path, old, new), new None where it is missing."""
    if isinstance(a, dict):
        for k, v in a.items():
            yield from pairs(v, b.get(k) if isinstance(b, dict) else None, f"{path}.{k}")
    elif isinstance(a, list):
        for i, v in enumerate(a):
            yield from pairs(v, b[i] if isinstance(b, list) and i < len(b) else None, f"{path}[{i}]")
    elif isinstance(a, (int, float)) and not isinstance(a, bool):
        yield path, float(a), float(b) if isinstance(b, (int, float)) and not isinstance(b, bool) else None


def compare(old: dict, new: dict) -> dict:
    """The committed receipt against a rerun's."""
    rows = list(pairs(old["result"], new["result"]))
    gap = {p: abs(x - y) for p, x, y in rows if y is not None}
    worst = max(gap, key=gap.get) if gap else None
    same = sum(g <= TOL for g in gap.values()) / len(rows) if rows else 0.0
    out = {"verdict_same": old["verdict"] == new["verdict"], "gates_same": old["gates"] == new["gates"],
           "n_numbers": len(rows), "n_missing": len(rows) - len(gap), "share_same": round(same, 5),
           "largest_difference": round(gap[worst], 6) if worst else None, "largest_at": worst}
    out["matches"] = bool(out["verdict_same"] and out["gates_same"] and same >= ENOUGH)
    return out


def changed(receipt: dict) -> list:
    """The locked files that are not the ones the receipt records, line ends aside."""
    return [f for f, h in receipt.get("locked_sha256", {}).items()
            if hashlib.sha256((HERE / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != h]


def rerun(name: str, out: Path, procs: int) -> dict:
    runner, receipt = STUDIES[name]
    old = json.loads((HERE / receipt).read_text(encoding="utf-8"))
    to = out / receipt
    t0 = time.time()
    env = {**{v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}, **os.environ}
    cmd = [sys.executable, "-c", FORK, str(HERE), str(HERE / runner), "--out", str(to), "--procs", str(procs)]
    p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (out / f"{name}.log").write_text(p.stdout, encoding="utf-8")
    row = {"study": name, "seconds": round(time.time() - t0, 1), "locked_files_changed": changed(old)}
    if not to.exists():
        return {**row, "matches": False, "error": f"no receipt was written; see {out / f'{name}.log'}"}
    new = json.loads(to.read_text(encoding="utf-8"))
    row.update(verdict=new["verdict"], **compare(old, new))
    row["matches"] = row["matches"] and not row["locked_files_changed"]
    return row


def main() -> int:
    ap = argparse.ArgumentParser(description="Rerun the telepathy studies and compare them with their receipts.")
    ap.add_argument("--set", choices=sorted(SETS), default="quick")
    ap.add_argument("--only", nargs="+", choices=sorted(STUDIES), help="these studies, in place of a set")
    ap.add_argument("--out", default=None, help="a directory for the new receipts and logs")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    here = [k for k in STUDIES if (HERE / STUDIES[k][1]).exists()]
    if a.list:
        for k in here:
            r = json.loads((HERE / STUDIES[k][1]).read_text(encoding="utf-8"))
            print(f"{k:15s} {r['seconds'] / 60:5.1f} min  {r['verdict']}")
        return 0
    if "fork" not in multiprocessing.get_all_start_methods():
        print("rerun.py: the runners need to fork worker processes, and this system cannot. On Windows, run it in WSL.",
              file=sys.stderr)
        return 2
    todo = [k for k in (a.only or SETS[a.set]) if k in here]
    if not todo:
        print("rerun.py: none of these has a committed receipt yet", file=sys.stderr)
        return 2
    out = Path(a.out) if a.out else Path(tempfile.mkdtemp(prefix="telepathy-rerun-"))
    out.mkdir(parents=True, exist_ok=True)
    if any((out / STUDIES[k][1]).exists() for k in todo):
        print(f"rerun.py: {out} already holds a receipt; give --out a new directory", file=sys.stderr)
        return 2
    rows = []
    for k in todo:
        print(f"running {k} ...", flush=True)
        r = rerun(k, out, a.procs)
        rows.append(r)
        if "error" in r:
            print(f"  DOES NOT MATCH  {r['error']}", flush=True)
            continue
        print(f"  {'MATCHES' if r['matches'] else 'DOES NOT MATCH'}  verdict {'same' if r['verdict_same'] else 'DIFFERS'}, "
              f"gates {'same' if r['gates_same'] else 'DIFFER'}, {100 * r['share_same']:.2f}% of {r['n_numbers']} numbers "
              f"within {TOL}, largest difference {r['largest_difference']} at {r['largest_at']}, {r['seconds']} s"
              + (f"; locked files changed: {r['locked_files_changed']}" if r["locked_files_changed"] else ""), flush=True)
    import numpy
    (out / "rerun.json").write_text(json.dumps({"python": platform.python_version(), "numpy": numpy.__version__,
                                                "machine": platform.platform(), "studies": rows}, indent=1) + "\n",
                                    encoding="utf-8")
    n = sum(r["matches"] for r in rows)
    print(f"RESULT: {n} of {len(rows)} studies match. Everything is in {out}; rerun.json is the summary to share.")
    return 0 if n == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
