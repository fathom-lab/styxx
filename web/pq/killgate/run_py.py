# Verdicts of styxx/slhdsa.py on every case. usage: PYTHONPATH=<worktree> py -3.12 run_py.py <cases.json> <out.json> <expected styxx dir>
import hashlib, json, os, sys, time

import styxx
import styxx.slhdsa as S

cases_path, out_path, want_dir = sys.argv[1], sys.argv[2], os.path.normcase(os.path.abspath(sys.argv[3]))
here = os.path.normcase(os.path.abspath(os.path.dirname(styxx.__file__)))
print("styxx from", styxx.__file__, flush=True)
if here != want_dir:
    raise SystemExit(f"styxx resolves to {here}, not {want_dir}")
doc = json.load(open(cases_path, encoding="utf-8"))
B = {k: bytes.fromhex(v) for k, v in doc["blobs"].items()}


def apply(c):
    f = {"msg": B[c["msg"]], "ctx": B[c["ctx"]], "sig": B[c["sig"]], "pk": B[c["pk"]]}
    op = c.get("op")
    if op:
        kind, field = op[0], op[1]
        src = f[field]
        if kind == "flip":
            x = bytearray(src)
            x[op[2]] ^= 1 << op[3]
            f[field] = bytes(x)
        elif kind == "trunc":
            f[field] = src[:-1]
        elif kind == "ext":
            f[field] = src + b"\x00"
        else:
            raise SystemExit("unknown op " + kind)
    return f


verdicts, raised = [], 0
t_all = time.time()
for c in doc["cases"]:
    f = apply(c)
    try:
        if c["mode"] == "pure":
            v = S.verify(f["msg"], f["sig"], f["pk"], f["ctx"], c["set"])
        else:
            v = S.verify_internal(f["msg"], f["sig"], f["pk"], c["set"])
        v = bool(v) if isinstance(v, bool) else f"non-bool {v!r}"
    except Exception as e:  # recorded, not hidden: compare.py reports every raise
        raised += 1
        v = f"raised: {type(e).__name__}: {e}"
    verdicts.append(v)
src = os.path.join(os.path.dirname(styxx.__file__), "slhdsa.py")
out = {"runner": "styxx/slhdsa.py", "python": sys.version.split()[0], "module": S.__file__,
       "module_sha256": hashlib.sha256(open(src, "rb").read().replace(b"\r\n", b"\n")).hexdigest(),   # LF, as git holds it
       "raised": raised,
       "seconds": round(time.time() - t_all, 1), "verdicts": verdicts}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(out, fh)
print(json.dumps({"runner": out["runner"], "cases": len(verdicts), "accepted": sum(v is True for v in verdicts),
                  "raised": raised, "seconds": out["seconds"]}), flush=True)
