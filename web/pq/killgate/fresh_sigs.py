# Fresh SLH-DSA signatures from styxx/slhdsa.py with THROWAWAY keys (secret keys never leave memory).
# usage: PYTHONPATH=<worktree> py -3.12 fresh_sigs.py <out.json> <expected styxx dir>
import json, os, random, sys, time
from datetime import datetime, timezone

import styxx
import styxx.slhdsa as S

out, want_dir = sys.argv[1], os.path.normcase(os.path.abspath(sys.argv[2]))
here = os.path.normcase(os.path.abspath(os.path.dirname(styxx.__file__)))
print("styxx from", styxx.__file__, flush=True)
if here != want_dir:
    raise SystemExit(f"styxx resolves to {here}, not {want_dir}")

rng = random.SystemRandom()
PLAN = [("SLH-DSA-SHA2-128f", 30, 4), ("SLH-DSA-SHA2-128s", 25, 4)]   # keys x signatures per key: 120 + 100
rows = []
t_start = time.time()
for ps, nkeys, per in PLAN:
    for k in range(nkeys):
        sk, pk = S.keygen(ps)
        for s in range(per):
            mlen = rng.choice([0, 1, rng.randint(2, 64), rng.randint(65, 2048)])
            clen = rng.choice([0, 255, rng.randint(1, 254), rng.randint(1, 254)])
            msg, ctx = os.urandom(mlen), os.urandom(clen)
            det = rng.random() < 0.25
            t0 = time.time()
            sig = S.sign(msg, sk, ctx, ps, deterministic=det)
            rows.append({"parameterSet": ps, "key": f"{ps[-4:]}-{k}", "deterministic": det, "pk": pk.hex(),
                         "message": msg.hex(), "context": ctx.hex(), "signature": sig.hex(),
                         "sign_seconds": round(time.time() - t0, 3)})
        del sk
        print(ps, "key", k, "done", round(time.time() - t_start, 1), "s", flush=True)

doc = {"what": "fresh SLH-DSA signatures made with styxx/slhdsa.py under throwaway keys; the secret keys were "
               "discarded in memory and never written",
       "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
       "python": sys.version.split()[0], "styxx_file": styxx.__file__, "signatures": rows}
data = json.dumps(doc, indent=0).encode("utf-8")
with open(out, "wb") as f:
    f.write(data)
with open(out, "rb") as f:
    assert f.read() == data, "write check failed"
print("wrote", len(rows), "signatures to", out, "in", round(time.time() - t_start, 1), "s", flush=True)
