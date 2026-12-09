# Fetch NIST ACVP-Server SLH-DSA sigVer and sigGen files (prompt + expectedResults) at a pinned
# commit, save the raw bytes untouched and print each file's size and sha256.
# usage: py -3.12 -I fetch_acvp.py <outdir>
import hashlib, sys, time, urllib.request
from pathlib import Path

COMMIT = "c719d09ba78c58c8a2083f0967c23fafb2e088bc"
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for kind in ("sigVer", "sigGen"):
    for fname in ("prompt", "expectedResults"):
        url = (f"https://raw.githubusercontent.com/usnistgov/ACVP-Server/{COMMIT}/gen-val/json-files/"
               f"SLH-DSA-{kind}-FIPS205/{fname}.json")
        t0 = time.time()
        buf = bytearray()
        with urllib.request.urlopen(url, timeout=30) as r:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                buf += chunk
        raw = bytes(buf)
        dest = out / f"{kind}_{fname}.json"
        dest.write_bytes(raw)
        if dest.read_bytes() != raw:
            raise SystemExit(f"write check failed for {dest}")
        print(f"{kind}/{fname}.json {len(raw)} bytes sha256={hashlib.sha256(raw).hexdigest()} "
              f"{time.time() - t0:.1f}s", flush=True)
print("done", flush=True)
