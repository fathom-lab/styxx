# -*- coding: utf-8 -*-
"""styxx.slhdsa against NIST's ACVP vectors for FIPS 205, and the edges of its interface."""
import json
from pathlib import Path

import pytest

from styxx import slhdsa

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "slhdsa_acvp_subset.json").read_text(encoding="utf-8"))
H = bytes.fromhex


def _ids(rows):
    return [f"{r['parameterSet']}-tc{r['tcId']}" for r in rows]


def test_fixture_names_its_source():
    src = FIXTURE["source"]
    assert src["repository"] == "https://github.com/usnistgov/ACVP-Server"
    assert len(src["commit"]) == 40
    assert len(src["files_sha256"]) == 3


@pytest.mark.parametrize("t", FIXTURE["tests"]["keyGen"], ids=_ids(FIXTURE["tests"]["keyGen"]))
def test_keygen_vectors(t):
    sk, pk = slhdsa.keygen_internal(H(t["skSeed"]), H(t["skPrf"]), H(t["pkSeed"]), t["parameterSet"])
    assert sk == H(t["sk"])
    assert pk == H(t["pk"])


@pytest.mark.parametrize("t", FIXTURE["tests"]["sigVer"], ids=_ids(FIXTURE["tests"]["sigVer"]))
def test_sigver_vectors(t):
    m, sig, pk, ps = H(t["message"]), H(t["signature"]), H(t["pk"]), t["parameterSet"]
    if t["signatureInterface"] == "internal":
        got = slhdsa.verify_internal(m, sig, pk, ps)
    else:
        got = slhdsa.verify(m, sig, pk, H(t["context"]), ps)
    assert got is t["testPassed"], t["reason"]


@pytest.mark.parametrize("t", FIXTURE["tests"]["sigGen"], ids=_ids(FIXTURE["tests"]["sigGen"]))
def test_siggen_vectors(t):
    m, sk, ps = H(t["message"]), H(t["sk"]), t["parameterSet"]
    addrnd = None if t["deterministic"] else H(t["additionalRandomness"])
    if t["signatureInterface"] == "internal":
        sig = slhdsa.sign_internal(m, sk, addrnd, ps)
    else:
        sig = slhdsa.sign(m, sk, H(t["context"]), ps, deterministic=t["deterministic"], addrnd=addrnd)
    assert sig == H(t["signature"])


def test_sizes_are_the_standards():
    s, f = slhdsa.PARAMS["SLH-DSA-SHA2-128s"], slhdsa.PARAMS["SLH-DSA-SHA2-128f"]
    assert (s.pk_bytes, s.sk_bytes, s.sig_bytes) == (32, 64, 7856)
    assert (f.pk_bytes, f.sk_bytes, f.sig_bytes) == (32, 64, 17088)
    assert s.len == f.len == 35


def test_round_trip_and_every_tamper_fails():
    ps = "SLH-DSA-SHA2-128f"
    sk, pk = slhdsa.keygen(ps)
    sig = slhdsa.sign(b"nothing crosses unseen", sk, ctx=b"styxx/test", params=ps)
    assert slhdsa.verify(b"nothing crosses unseen", sig, pk, ctx=b"styxx/test", params=ps)
    assert not slhdsa.verify(b"nothing crosses unseen.", sig, pk, ctx=b"styxx/test", params=ps)
    assert not slhdsa.verify(b"nothing crosses unseen", sig, pk, ctx=b"styxx/other", params=ps)
    flipped = bytearray(sig)
    flipped[len(sig) // 2] ^= 1
    assert not slhdsa.verify(b"nothing crosses unseen", bytes(flipped), pk, ctx=b"styxx/test", params=ps)
    other_sk, other_pk = slhdsa.keygen(ps)
    assert not slhdsa.verify(b"nothing crosses unseen", sig, other_pk, ctx=b"styxx/test", params=ps)


def test_hedged_signatures_differ_and_deterministic_ones_repeat():
    ps = "SLH-DSA-SHA2-128f"
    sk, pk = slhdsa.keygen_internal(bytes(16), bytes(range(16)), bytes(range(16, 32)), ps)
    a = slhdsa.sign(b"m", sk, params=ps)
    b = slhdsa.sign(b"m", sk, params=ps)
    assert a != b and slhdsa.verify(b"m", a, pk, params=ps) and slhdsa.verify(b"m", b, pk, params=ps)
    assert slhdsa.sign(b"m", sk, params=ps, deterministic=True) == slhdsa.sign(b"m", sk, params=ps, deterministic=True)


def test_wrong_lengths_are_false_not_errors():
    ps = "SLH-DSA-SHA2-128f"
    sk, pk = slhdsa.keygen(ps)
    sig = slhdsa.sign(b"m", sk, params=ps)
    assert slhdsa.verify(b"m", sig[:-1], pk, params=ps) is False
    assert slhdsa.verify(b"m", sig + b"\x00", pk, params=ps) is False
    assert slhdsa.verify(b"m", sig, pk[:-1], params=ps) is False
    assert slhdsa.verify(b"m", sig, pk, ctx=b"x" * 256, params=ps) is False


def test_refusals():
    with pytest.raises(ValueError):
        slhdsa.keygen("SLH-DSA-SHAKE-128s")
    sk, _ = slhdsa.keygen("SLH-DSA-SHA2-128f")
    with pytest.raises(ValueError):
        slhdsa.sign(b"m", sk, ctx=b"x" * 256, params="SLH-DSA-SHA2-128f")
    with pytest.raises(ValueError):
        slhdsa.sign(b"m", sk[:-1], params="SLH-DSA-SHA2-128f")
    with pytest.raises(ValueError):
        slhdsa.keygen_internal(bytes(15), bytes(16), bytes(16), "SLH-DSA-SHA2-128f")
