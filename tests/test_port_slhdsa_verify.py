"""`web/pq/slhdsa_verify.js` is a verify-only port of `styxx/slhdsa.py` (FIPS 205, SLH-DSA-SHA2-128s and -128f)
to dependency-free JavaScript, small enough to inline into a page so that the page checks a signature offline.

A port is only as good as the differential that keeps running against it (`tests/test_port_is_current.py` says why).
The full kill gate (every SHA2-128 ACVP vector, 220 fresh signatures and their flips, `@noble/post-quantum` as a
third implementation) ran once and is recorded in `web/pq/killgate/`; it needs the ACVP files and the oracle, so it
does not run here. What runs here on every commit needs only node and the repo:

1. `node web/pq/test_slhdsa_verify.js`: the committed ACVP subset, one-bit flips, malformed and hostile input
   (false, never an exception), the same bytes in other containers and realms, SHA-256 against node:crypto, and the
   file loaded as a bare global the way a page's script tag runs it;
2. a live differential: signatures made here by `styxx.slhdsa` under throwaway seeds, their one-bit flips and a
   256-byte context that aliases an empty-context signature, verified by both; the verdicts must match case for case;
3. the README names the verifier's sha256, so a page that inlines it can say which bytes it inlined.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from styxx import slhdsa

ROOT = Path(__file__).resolve().parent.parent
PORT = ROOT / "web" / "pq" / "slhdsa_verify.js"
RUNNER = ROOT / "web" / "pq" / "test_slhdsa_verify.js"
README = ROOT / "web" / "pq" / "README.md"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


def _throwaway(tag: str, ps: str):
    """A throwaway key from a public seed: it signs test vectors here and nothing else."""
    s = [hashlib.sha256(f"styxx test throwaway, not a key / {tag} / {i}".encode()).digest()[:16] for i in range(3)]
    return slhdsa.keygen_internal(s[0], s[1], s[2], ps)


def _cases():
    out = []

    def add(ps, mode, m, sig, pk, ctx=b"", why=""):
        out.append({"set": ps, "mode": mode, "msg": m.hex(), "ctx": ctx.hex(), "sig": sig.hex(), "pk": pk.hex(), "why": why})

    def flip(b: bytes, i: int, bit: int) -> bytes:
        x = bytearray(b)
        x[i] ^= 1 << bit
        return bytes(x)

    plan = [("SLH-DSA-SHA2-128f", b"styxx", b"styxx/pq/0.1", True),
            ("SLH-DSA-SHA2-128f", bytes(range(256)) * 2, b"", False),
            ("SLH-DSA-SHA2-128f", b"", bytes(255), False),
            ("SLH-DSA-SHA2-128s", b"a capsule's exact bytes", b"ctx", True)]
    for k, (ps, m, ctx, det) in enumerate(plan):
        p = slhdsa.PARAMS[ps]
        sk, pk = _throwaway(str(k), ps)
        sig = slhdsa.sign(m, sk, ctx, ps, deterministic=det, addrnd=None if det else hashlib.sha256(m).digest()[:16])
        n, fors_end, xl = p.n, (1 + p.k * (1 + p.a)) * p.n, (p.len + p.hp) * p.n
        add(ps, "pure", m, sig, pk, ctx, "valid")
        add(ps, "internal", b"\x00" + bytes([len(ctx)]) + ctx + m, sig, pk, b"", "valid through the internal interface")
        parts = [("R", n // 2), ("FORS", n + (fors_end - n) // 2)] + [
            (f"HT{j}", fors_end + j * xl + (7 * j) % xl) for j in range(p.d)]
        for name, i in parts:
            add(ps, "pure", m, flip(sig, i, i % 8), pk, ctx, "flip " + name)
        if m:
            add(ps, "pure", flip(m, len(m) // 2, 1), sig, pk, ctx, "flip message")
        if ctx:
            add(ps, "pure", m, sig, pk, flip(ctx, len(ctx) - 1, 6), "flip context")
        add(ps, "pure", m, sig, flip(pk, 1, 0), ctx, "flip PK.seed")
        add(ps, "pure", m, sig, flip(pk, n + 1, 7), ctx, "flip PK.root")
        add(ps, "pure", m, sig[:-1], pk, ctx, "signature one byte short")
        if not ctx and len(m) >= 256:
            # without the 255-byte check, len(ctx) = 256 is stored as 0 and M' equals the signed M'
            add(ps, "pure", m[256:], sig, pk, m[:256], "256-byte context aliasing an empty-context signature")
    return out


@needs_node
def test_node_runner_passes():
    r = subprocess.run([NODE, str(RUNNER)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["ok"] and not got["failures"]
    assert got["counts"]["sigVer"] == 18 and got["counts"]["sigGen"] == 6, got["counts"]
    assert got["counts"]["flip"] >= 100 and got["counts"]["malformed"] >= 15 and got["counts"]["global"] == 3
    assert got["counts"]["hostile"] >= 13 and got["counts"]["realm"] == 5, got["counts"]


@needs_node
def test_js_agrees_with_python_case_for_case(tmp_path):
    cases = _cases()
    f = tmp_path / "cases.json"
    f.write_bytes(json.dumps({"cases": cases}).encode("utf-8"))
    r = subprocess.run([NODE, str(RUNNER), "--cases", str(f)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stderr
    js = json.loads(r.stdout)
    py = []
    for c in cases:
        m, sig, pk, ctx = (bytes.fromhex(c[k]) for k in ("msg", "sig", "pk", "ctx"))
        py.append(slhdsa.verify(m, sig, pk, ctx, c["set"]) if c["mode"] == "pure"
                  else slhdsa.verify_internal(m, sig, pk, c["set"]))
    assert len(js) == len(py) == len(cases)
    differ = [(c["set"], c["why"], j, p) for c, j, p in zip(cases, js, py) if j is not p]
    assert not differ, differ
    assert [c["why"] for c, v in zip(cases, py) if v] == [c["why"] for c in cases if c["why"].startswith("valid")]
    assert any(c["why"].startswith("256-byte context") for c in cases)


def test_readme_names_the_verifier_sha256():
    """LF-normalised, because a checkout on Windows carries CRLF and hashes differently."""
    sha = hashlib.sha256(PORT.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    found = set(re.findall(r"\b([0-9a-f]{64})\b", README.read_text(encoding="utf-8")))
    assert sha in found, f"web/pq/README.md does not name this checkout's slhdsa_verify.js ({sha})"


def test_port_has_no_imports():
    """It is inlined into pages: nothing outside the file may be needed."""
    body = PORT.read_text(encoding="utf-8")
    code = re.sub(r"/\*.*?\*/|//[^\n]*", "", body, flags=re.S)
    assert not re.search(r"\brequire\s*\(|^\s*import\b|\bimport\s*\(|\bfetch\s*\(", code, re.M)
