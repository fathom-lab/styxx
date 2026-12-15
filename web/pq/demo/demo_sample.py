# One sample signature per parameter set for the demo page, under THROWAWAY keys (secret keys stay in memory).
# usage: PYTHONPATH=<worktree> py -3.12 demo_sample.py <out.json>
import json, sys, time
from datetime import datetime, timezone

import styxx
import styxx.slhdsa as S

print("styxx from", styxx.__file__, flush=True)
MSG = "this page checks its own signature. no network, no key, nothing but sha-256 and the bytes below."
CTX = "styxx/pq/demo"
out = {"what": "demo samples; throwaway keys, secret keys discarded", "created_utc":
       datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "message": MSG, "context": CTX, "sets": {}}
for ps in ("SLH-DSA-SHA2-128s", "SLH-DSA-SHA2-128f"):
    sk, pk = S.keygen(ps)
    t0 = time.time()
    sig = S.sign(MSG.encode(), sk, CTX.encode(), ps)
    del sk
    assert S.verify(MSG.encode(), sig, pk, CTX.encode(), ps)
    out["sets"][ps] = {"pk": pk.hex(), "sig": sig.hex(), "python_sign_seconds": round(time.time() - t0, 2)}
data = json.dumps(out, indent=1).encode()
open(sys.argv[1], "wb").write(data)
assert open(sys.argv[1], "rb").read() == data
print("wrote", sys.argv[1], {k: len(v["sig"]) // 2 for k, v in out["sets"].items()})
