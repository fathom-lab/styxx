# -*- coding: utf-8 -*-
"""Write tests/fixtures/slhdsa_acvp_subset.json from a checkout of NIST's ACVP-Server.

    git clone --depth 1 --filter=blob:none --sparse https://github.com/usnistgov/ACVP-Server.git
    git -C ACVP-Server sparse-checkout set gen-val/json-files/SLH-DSA-keyGen-FIPS205 \
        gen-val/json-files/SLH-DSA-sigGen-FIPS205 gen-val/json-files/SLH-DSA-sigVer-FIPS205
    python scripts/slhdsa_acvp_subset.py ACVP-Server tests/fixtures/slhdsa_acvp_subset.json

The full files are about 70 MB; the suite runs a fixed subset of them, chosen by the rule written
into the fixture's `selection` (every pick is the smallest message of its kind, ties by tcId), so
the same checkout always yields the same bytes. `styxx.slhdsa` reproduced every SHA2-128s and
SHA2-128f vector of the full files (keyGen 20, sigVer 56, sigGen 56) when this script was written;
the subset is what runs on every commit.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

SETS = ("SLH-DSA-SHA2-128s", "SLH-DSA-SHA2-128f")
FILES = {kind: f"gen-val/json-files/SLH-DSA-{kind}-FIPS205/internalProjection.json"
         for kind in ("keyGen", "sigGen", "sigVer")}
SELECTION = (
    "keyGen: the three tests with the lowest tcId in each parameter set. "
    "sigVer: for each parameter set, from the external interface with preHash 'pure', one test per distinct "
    "reason, and from the internal interface, one test for each of the reasons 'valid signature and message - "
    "signature should verify successfully' and 'modified message'; each time the test with the smallest "
    "message (ties by tcId). "
    "sigGen: for SHA2-128f, one test per interface and per value of deterministic, the smallest message; "
    "for SHA2-128s, the smallest-message test of (external pure, deterministic) and of (internal, not "
    "deterministic). HashSLH-DSA (preHash) groups are not taken."
)
INTERNAL_REASONS = ("valid signature and message - signature should verify successfully", "modified message")


def _size(t: dict) -> int:
    return len(t.get("message", "")) // 2


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    root, out = Path(argv[0]), Path(argv[1])
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                            check=True).stdout.strip()
    data, sources = {}, {}
    for kind, rel in FILES.items():
        raw = (root / rel).read_bytes()
        sources[rel] = hashlib.sha256(raw).hexdigest()
        data[kind] = json.loads(raw)["testGroups"]

    picked = {"keyGen": [], "sigVer": [], "sigGen": []}
    for g in data["keyGen"]:
        if g["parameterSet"] in SETS:
            for t in sorted(g["tests"], key=lambda t: t["tcId"])[:3]:
                picked["keyGen"].append({"parameterSet": g["parameterSet"], **{k: t[k] for k in
                                         ("tcId", "skSeed", "skPrf", "pkSeed", "sk", "pk")}})
    for g in data["sigVer"]:
        if g["parameterSet"] not in SETS or g["preHash"] == "preHash":
            continue
        by_reason: dict = {}
        for t in sorted(g["tests"], key=lambda t: (_size(t), t["tcId"])):
            by_reason.setdefault(t["reason"], t)
        for reason, t in sorted(by_reason.items(), key=lambda kv: kv[1]["tcId"]):
            if g["signatureInterface"] == "internal" and reason not in INTERNAL_REASONS:
                continue
            picked["sigVer"].append({"parameterSet": g["parameterSet"], "signatureInterface": g["signatureInterface"],
                                     "tcId": t["tcId"], "pk": t["pk"], "message": t["message"],
                                     "context": t.get("context", ""), "signature": t["signature"],
                                     "testPassed": t["testPassed"], "reason": reason})
    for g in data["sigGen"]:
        ps, iface, det = g["parameterSet"], g["signatureInterface"], g["deterministic"]
        if ps not in SETS or g["preHash"] == "preHash":
            continue
        if ps == "SLH-DSA-SHA2-128f":
            n = 1
        elif (iface, det) in (("external", True), ("internal", False)):
            n = 1
        else:
            continue
        for t in sorted(g["tests"], key=lambda t: (_size(t), t["tcId"]))[:n]:
            row = {"parameterSet": ps, "signatureInterface": iface, "deterministic": det, "tcId": t["tcId"],
                   "sk": t["sk"], "message": t["message"], "context": t.get("context", ""),
                   "signature": t["signature"]}
            if not det:
                row["additionalRandomness"] = t["additionalRandomness"]
            picked["sigGen"].append(row)

    fixture = {
        "source": {"repository": "https://github.com/usnistgov/ACVP-Server", "commit": commit,
                   "files_sha256": sources},
        "standard": "FIPS 205 (SLH-DSA), August 2024",
        "selection": SELECTION,
        "tests": picked,
    }
    out.write_text(json.dumps(fixture, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out}: " + ", ".join(f"{k} {len(v)}" for k, v in picked.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
