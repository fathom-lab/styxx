# -*- coding: utf-8 -*-
"""styxx.slhdsa — SLH-DSA (FIPS 205) in pure Python: the two SHA2 parameter sets of category 1.

WHAT IT IS. The stateless hash-based signature of FIPS 205 (August 2024), parameter sets
SLH-DSA-SHA2-128s and SLH-DSA-SHA2-128f, written from the standard's algorithms 1-24 with nothing
but ``hashlib`` and ``hmac``. Its only assumption is SHA-256: no curve and no lattice, so a
quantum computer that breaks ed25519 does not break it. It is stateless: nothing has to be
remembered between signatures, so two machines holding the same key cannot reuse a one-time key
by accident, which a WOTS or XMSS key with a leaf counter can.

HOW IT IS CHECKED. ``tests/test_slhdsa.py`` runs NIST's ACVP vectors for FIPS 205 (keyGen,
sigGen and sigVer, the internal and the external pure interfaces), committed as a subset in
``tests/fixtures/slhdsa_acvp_subset.json`` with the source commit and the source files' sha256
(``scripts/slhdsa_acvp_subset.py`` rebuilds it). A vector that this module does not reproduce
byte for byte fails the suite. When the module was written it reproduced every SHA2-128s and
SHA2-128f vector of the full ACVP files, not only the subset: keyGen 20, sigVer 56, sigGen 56.

WHAT IT IS NOT. It is not constant-time: Python leaks timing, so sign on a machine you control.
HashSLH-DSA (the pre-hash variant) and the SHAKE, 192 and 256 parameter sets are not here. It is
slow: signing with 128s takes seconds, verifying takes milliseconds.

    sk, pk = keygen("SLH-DSA-SHA2-128s")
    sig = sign(b"message", sk, ctx=b"styxx/pq/0.1")
    assert verify(b"message", sig, pk, ctx=b"styxx/pq/0.1")
"""
from __future__ import annotations

import hashlib
import hmac
import os
from typing import Dict, List, NamedTuple, Optional, Tuple


class Params(NamedTuple):
    name: str
    n: int      # security parameter, bytes
    h: int      # total tree height
    d: int      # hypertree layers
    hp: int     # h' = h / d, height of one XMSS tree
    a: int      # FORS tree height
    k: int      # FORS trees
    lg_w: int   # log2 of the Winternitz parameter
    m: int      # message digest bytes

    @property
    def w(self) -> int:
        return 1 << self.lg_w

    @property
    def len1(self) -> int:
        return (8 * self.n + self.lg_w - 1) // self.lg_w

    @property
    def len2(self) -> int:
        return ((self.len1 * (self.w - 1)).bit_length() - 1) // self.lg_w + 1

    @property
    def len(self) -> int:
        return self.len1 + self.len2

    @property
    def pk_bytes(self) -> int:
        return 2 * self.n

    @property
    def sk_bytes(self) -> int:
        return 4 * self.n

    @property
    def sig_bytes(self) -> int:
        return (1 + self.k * (1 + self.a) + self.h + self.d * self.len) * self.n


# FIPS 205 Table 2. Only parameter sets whose every function is SHA-256 (category 1) are listed.
PARAMS: Dict[str, Params] = {
    "SLH-DSA-SHA2-128s": Params("SLH-DSA-SHA2-128s", n=16, h=63, d=7, hp=9, a=12, k=14, lg_w=4, m=30),
    "SLH-DSA-SHA2-128f": Params("SLH-DSA-SHA2-128f", n=16, h=66, d=22, hp=3, a=6, k=33, lg_w=4, m=34),
}
DEFAULT = "SLH-DSA-SHA2-128s"

# Address types (FIPS 205 section 4.2).
WOTS_HASH, WOTS_PK, TREE, FORS_TREE, FORS_ROOTS, WOTS_PRF, FORS_PRF = range(7)

# The SHA2 functions read the address only in its compressed 22-byte form, ADRSc =
# ADRS[3] || ADRS[8:16] || ADRS[19] || ADRS[20:32] (section 11.2), so the address is kept in that
# form throughout: layer at 0, tree address at 1..8, type at 9, then three 4-byte words.


def _adrs() -> bytearray:
    return bytearray(22)


def _set_layer(a: bytearray, layer: int) -> None:
    a[0] = layer


def _set_tree(a: bytearray, t: int) -> None:
    a[1:9] = t.to_bytes(8, "big")


def _set_type(a: bytearray, y: int) -> None:          # setTypeAndClear
    a[9] = y
    a[10:22] = bytes(12)


def _set_kp(a: bytearray, i: int) -> None:            # setKeyPairAddress
    a[10:14] = i.to_bytes(4, "big")


def _set_chain(a: bytearray, i: int) -> None:         # setChainAddress / setTreeHeight
    a[14:18] = i.to_bytes(4, "big")


def _set_hash(a: bytearray, i: int) -> None:          # setHashAddress / setTreeIndex
    a[18:22] = i.to_bytes(4, "big")


def _get_kp(a: bytearray) -> int:
    return int.from_bytes(a[10:14], "big")


def _get_tidx(a: bytearray) -> int:
    return int.from_bytes(a[18:22], "big")


class _Keyed:
    """PK.seed and, for signing, SK.seed, with the SHA-256 state of PK.seed || 0^(64-n) computed once:
    every F, H, T_l and PRF of section 11.2.1 starts with that one 64-byte block."""

    __slots__ = ("p", "n", "pre", "sk_seed")

    def __init__(self, p: Params, pk_seed: bytes, sk_seed: Optional[bytes] = None):
        self.p = p
        self.n = p.n
        self.pre = hashlib.sha256(pk_seed + bytes(64 - p.n))
        self.sk_seed = sk_seed

    def th(self, a: bytearray, msg: bytes) -> bytes:   # F, H and T_l: Trunc_n(SHA-256(...))
        s = self.pre.copy()
        s.update(a)
        s.update(msg)
        return s.digest()[: self.n]

    def prf(self, a: bytearray) -> bytes:
        s = self.pre.copy()
        s.update(a)
        s.update(self.sk_seed)  # type: ignore[arg-type]
        return s.digest()[: self.n]


def _base_2b(x: bytes, b: int, out_len: int) -> List[int]:          # Algorithm 4
    out: List[int] = []
    total = bits = i = 0
    mask = (1 << b) - 1
    for _ in range(out_len):
        while bits < b:
            total = (total << 8) | x[i]
            i += 1
            bits += 8
        bits -= b
        out.append((total >> bits) & mask)
        total &= (1 << bits) - 1
    return out


def _chain(c: _Keyed, x: bytes, i: int, s: int, a: bytearray) -> bytes:   # Algorithm 5
    if s <= 0:
        return x
    pre, n = c.pre, c.n
    a[18] = a[19] = a[20] = 0
    for j in range(i, i + s):
        a[21] = j
        st = pre.copy()
        st.update(a)
        st.update(x)
        x = st.digest()[:n]
    return x


def _wots_digits(p: Params, m: bytes) -> List[int]:
    msg = _base_2b(m, p.lg_w, p.len1)
    csum = sum(p.w - 1 - v for v in msg)
    csum <<= (8 - (p.len2 * p.lg_w) % 8) % 8
    return msg + _base_2b(csum.to_bytes((p.len2 * p.lg_w + 7) // 8, "big"), p.lg_w, p.len2)


def _wots_pkgen(c: _Keyed, a: bytearray) -> bytes:                   # Algorithm 6
    p = c.p
    kp = _get_kp(a)
    sk_a = bytearray(a)
    _set_type(sk_a, WOTS_PRF)
    _set_kp(sk_a, kp)
    parts = []
    for i in range(p.len):
        _set_chain(sk_a, i)
        sk = c.prf(sk_a)
        _set_chain(a, i)
        parts.append(_chain(c, sk, 0, p.w - 1, a))
    pk_a = bytearray(a)
    _set_type(pk_a, WOTS_PK)
    _set_kp(pk_a, kp)
    return c.th(pk_a, b"".join(parts))


def _wots_sign(c: _Keyed, m: bytes, a: bytearray) -> bytes:           # Algorithm 7
    kp = _get_kp(a)
    sk_a = bytearray(a)
    _set_type(sk_a, WOTS_PRF)
    _set_kp(sk_a, kp)
    out = []
    for i, v in enumerate(_wots_digits(c.p, m)):
        _set_chain(sk_a, i)
        sk = c.prf(sk_a)
        _set_chain(a, i)
        out.append(_chain(c, sk, 0, v, a))
    return b"".join(out)


def _wots_pk_from_sig(c: _Keyed, sig: bytes, m: bytes, a: bytearray) -> bytes:   # Algorithm 8
    p, n = c.p, c.n
    parts = []
    for i, v in enumerate(_wots_digits(p, m)):
        _set_chain(a, i)
        parts.append(_chain(c, sig[i * n:(i + 1) * n], v, p.w - 1 - v, a))
    kp = _get_kp(a)
    pk_a = bytearray(a)
    _set_type(pk_a, WOTS_PK)
    _set_kp(pk_a, kp)
    return c.th(pk_a, b"".join(parts))


def _xmss_levels(c: _Keyed, a: bytearray) -> List[List[bytes]]:
    """Every node of one XMSS tree, from the leaves up: Algorithm 9 evaluated bottom-up, once."""
    p = c.p
    leaves = []
    for i in range(1 << p.hp):
        _set_type(a, WOTS_HASH)
        _set_kp(a, i)
        leaves.append(_wots_pkgen(c, a))
    levels = [leaves]
    for z in range(1, p.hp + 1):
        prev = levels[-1]
        _set_type(a, TREE)
        _set_chain(a, z)
        cur = []
        for i in range(len(prev) // 2):
            _set_hash(a, i)
            cur.append(c.th(a, prev[2 * i] + prev[2 * i + 1]))
        levels.append(cur)
    return levels


def _xmss_sign(c: _Keyed, m: bytes, idx: int, a: bytearray) -> Tuple[bytes, bytes]:   # Algorithm 10
    """The XMSS signature and the tree's root (the root Algorithm 12 recomputes with Algorithm 11)."""
    levels = _xmss_levels(c, a)
    auth = b"".join(levels[j][(idx >> j) ^ 1] for j in range(c.p.hp))
    _set_type(a, WOTS_HASH)
    _set_kp(a, idx)
    return _wots_sign(c, m, a) + auth, levels[c.p.hp][0]


def _xmss_pk_from_sig(c: _Keyed, idx: int, sig: bytes, m: bytes, a: bytearray) -> bytes:   # Algorithm 11
    p, n = c.p, c.n
    _set_type(a, WOTS_HASH)
    _set_kp(a, idx)
    node = _wots_pk_from_sig(c, sig[: p.len * n], m, a)
    auth = sig[p.len * n:]
    _set_type(a, TREE)
    _set_hash(a, idx)
    for k in range(p.hp):
        _set_chain(a, k + 1)
        ti = _get_tidx(a)
        au = auth[k * n:(k + 1) * n]
        if (idx >> k) & 1 == 0:
            _set_hash(a, ti // 2)
            node = c.th(a, node + au)
        else:
            _set_hash(a, (ti - 1) // 2)
            node = c.th(a, au + node)
    return node


def _ht_sign(c: _Keyed, m: bytes, idx_tree: int, idx_leaf: int) -> bytes:   # Algorithm 12
    p = c.p
    a = _adrs()
    _set_tree(a, idx_tree)
    sig, root = _xmss_sign(c, m, idx_leaf, a)
    out = [sig]
    for j in range(1, p.d):
        idx_leaf = idx_tree & ((1 << p.hp) - 1)
        idx_tree >>= p.hp
        _set_layer(a, j)
        _set_tree(a, idx_tree)
        sig, root = _xmss_sign(c, root, idx_leaf, a)
        out.append(sig)
    return b"".join(out)


def _ht_verify(c: _Keyed, m: bytes, sig_ht: bytes, idx_tree: int, idx_leaf: int, pk_root: bytes) -> bool:   # Algorithm 13
    p = c.p
    xl = (p.len + p.hp) * p.n
    a = _adrs()
    _set_tree(a, idx_tree)
    node = _xmss_pk_from_sig(c, idx_leaf, sig_ht[:xl], m, a)
    for j in range(1, p.d):
        idx_leaf = idx_tree & ((1 << p.hp) - 1)
        idx_tree >>= p.hp
        _set_layer(a, j)
        _set_tree(a, idx_tree)
        node = _xmss_pk_from_sig(c, idx_leaf, sig_ht[j * xl:(j + 1) * xl], node, a)
    return hmac.compare_digest(node, pk_root)


def _fors_sk(c: _Keyed, a: bytearray, idx: int) -> bytes:              # Algorithm 14
    sk_a = bytearray(a)
    _set_type(sk_a, FORS_PRF)
    _set_kp(sk_a, _get_kp(a))
    _set_hash(sk_a, idx)
    return c.prf(sk_a)


def _fors_roots_pk(c: _Keyed, roots: List[bytes], a: bytearray) -> bytes:
    r_a = bytearray(a)
    _set_type(r_a, FORS_ROOTS)
    _set_kp(r_a, _get_kp(a))
    return c.th(r_a, b"".join(roots))


def _fors_sign(c: _Keyed, md: bytes, a: bytearray) -> Tuple[bytes, bytes]:   # Algorithms 15-16
    """The FORS signature and the FORS public key (the key Algorithm 17 recomputes from it)."""
    p = c.p
    indices = _base_2b(md, p.a, p.k)
    out, roots = [], []
    for t in range(p.k):
        base = t << p.a
        leaves = []
        for i in range(1 << p.a):
            sk = _fors_sk(c, a, base + i)
            _set_chain(a, 0)
            _set_hash(a, base + i)
            leaves.append(c.th(a, sk))
        levels = [leaves]
        for z in range(1, p.a + 1):
            prev = levels[-1]
            _set_chain(a, z)
            cur = []
            for i in range(len(prev) // 2):
                _set_hash(a, (base >> z) + i)
                cur.append(c.th(a, prev[2 * i] + prev[2 * i + 1]))
            levels.append(cur)
        ix = indices[t]
        out.append(_fors_sk(c, a, base + ix))
        out.extend(levels[j][(ix >> j) ^ 1] for j in range(p.a))
        roots.append(levels[p.a][0])
    return b"".join(out), _fors_roots_pk(c, roots, a)


def _fors_pk_from_sig(c: _Keyed, sig: bytes, md: bytes, a: bytearray) -> bytes:   # Algorithm 17
    p, n = c.p, c.n
    indices = _base_2b(md, p.a, p.k)
    roots = []
    for t in range(p.k):
        off = t * (p.a + 1) * n
        ix = indices[t]
        _set_chain(a, 0)
        _set_hash(a, (t << p.a) + ix)
        node = c.th(a, sig[off:off + n])
        for j in range(p.a):
            au = sig[off + (j + 1) * n: off + (j + 2) * n]
            _set_chain(a, j + 1)
            ti = _get_tidx(a)
            if (ix >> j) & 1 == 0:
                _set_hash(a, ti // 2)
                node = c.th(a, node + au)
            else:
                _set_hash(a, (ti - 1) // 2)
                node = c.th(a, au + node)
        roots.append(node)
    return _fors_roots_pk(c, roots, a)


def _h_msg(p: Params, r: bytes, pk_seed: bytes, pk_root: bytes, m: bytes) -> bytes:
    """H_msg for SHA2 at category 1: MGF1-SHA-256(R || PK.seed || SHA-256(R || PK.seed || PK.root || M), m)."""
    seed = r + pk_seed + hashlib.sha256(r + pk_seed + pk_root + m).digest()
    out = b""
    ctr = 0
    while len(out) < p.m:
        out += hashlib.sha256(seed + ctr.to_bytes(4, "big")).digest()
        ctr += 1
    return out[: p.m]


def _split_digest(p: Params, digest: bytes) -> Tuple[bytes, int, int]:
    ka = (p.k * p.a + 7) // 8
    tb = (p.h - p.hp + 7) // 8
    lb = (p.hp + 7) // 8
    md = digest[:ka]
    idx_tree = int.from_bytes(digest[ka:ka + tb], "big") % (1 << (p.h - p.hp))
    idx_leaf = int.from_bytes(digest[ka + tb:ka + tb + lb], "big") % (1 << p.hp)
    return md, idx_tree, idx_leaf


def _params(params: str) -> Params:
    try:
        return PARAMS[params]
    except KeyError:
        raise ValueError(f"unsupported parameter set {params!r}; supported: {sorted(PARAMS)}") from None


def keygen_internal(sk_seed: bytes, sk_prf: bytes, pk_seed: bytes, params: str = DEFAULT) -> Tuple[bytes, bytes]:
    """Algorithm 18. Returns (sk, pk) with sk = SK.seed || SK.prf || PK.seed || PK.root and pk = PK.seed || PK.root."""
    p = _params(params)
    if not (len(sk_seed) == len(sk_prf) == len(pk_seed) == p.n):
        raise ValueError(f"each seed must be {p.n} bytes")
    c = _Keyed(p, pk_seed, sk_seed)
    a = _adrs()
    _set_layer(a, p.d - 1)
    pk_root = _xmss_levels(c, a)[p.hp][0]
    return sk_seed + sk_prf + pk_seed + pk_root, pk_seed + pk_root


def keygen(params: str = DEFAULT) -> Tuple[bytes, bytes]:
    """Algorithm 21: a fresh key from the operating system's randomness."""
    p = _params(params)
    return keygen_internal(os.urandom(p.n), os.urandom(p.n), os.urandom(p.n), params)


def sign_internal(m: bytes, sk: bytes, addrnd: Optional[bytes] = None, params: str = DEFAULT) -> bytes:
    """Algorithm 19. With addrnd None the signature is the deterministic variant (opt_rand = PK.seed)."""
    p = _params(params)
    if len(sk) != p.sk_bytes:
        raise ValueError(f"a {p.name} secret key is {p.sk_bytes} bytes")
    n = p.n
    sk_seed, sk_prf, pk_seed, pk_root = sk[:n], sk[n:2 * n], sk[2 * n:3 * n], sk[3 * n:]
    opt_rand = pk_seed if addrnd is None else addrnd
    if len(opt_rand) != n:
        raise ValueError(f"addrnd must be {n} bytes")
    r = hmac.new(sk_prf, opt_rand + m, hashlib.sha256).digest()[:n]
    md, idx_tree, idx_leaf = _split_digest(p, _h_msg(p, r, pk_seed, pk_root, m))
    c = _Keyed(p, pk_seed, sk_seed)
    a = _adrs()
    _set_tree(a, idx_tree)
    _set_type(a, FORS_TREE)
    _set_kp(a, idx_leaf)
    sig_fors, pk_fors = _fors_sign(c, md, a)
    return r + sig_fors + _ht_sign(c, pk_fors, idx_tree, idx_leaf)


def verify_internal(m: bytes, sig: bytes, pk: bytes, params: str = DEFAULT) -> bool:
    """Algorithm 20. False, never an exception, for a signature or key of the wrong length."""
    p = _params(params)
    if not isinstance(sig, (bytes, bytearray)) or len(sig) != p.sig_bytes:
        return False
    if not isinstance(pk, (bytes, bytearray)) or len(pk) != p.pk_bytes:
        return False
    n = p.n
    pk_seed, pk_root = bytes(pk[:n]), bytes(pk[n:])
    r = bytes(sig[:n])
    fors_len = p.k * (1 + p.a) * n
    sig_fors, sig_ht = bytes(sig[n:n + fors_len]), bytes(sig[n + fors_len:])
    md, idx_tree, idx_leaf = _split_digest(p, _h_msg(p, r, pk_seed, pk_root, m))
    c = _Keyed(p, pk_seed)
    a = _adrs()
    _set_tree(a, idx_tree)
    _set_type(a, FORS_TREE)
    _set_kp(a, idx_leaf)
    pk_fors = _fors_pk_from_sig(c, sig_fors, md, a)
    return _ht_verify(c, pk_fors, sig_ht, idx_tree, idx_leaf, pk_root)


def _pure(m: bytes, ctx: bytes) -> bytes:
    if len(ctx) > 255:
        raise ValueError("the context string is at most 255 bytes")
    return b"\x00" + bytes([len(ctx)]) + ctx + m


def sign(m: bytes, sk: bytes, ctx: bytes = b"", params: str = DEFAULT, deterministic: bool = False,
         addrnd: Optional[bytes] = None) -> bytes:
    """Algorithm 22, the pure external interface: M' = 0 || |ctx| || ctx || M. Hedged by default (fresh
    randomness in every signature); deterministic=True uses PK.seed, as FIPS 205 permits."""
    p = _params(params)
    if addrnd is None and not deterministic:
        addrnd = os.urandom(p.n)
    return sign_internal(_pure(m, ctx), sk, addrnd, params)


def verify(m: bytes, sig: bytes, pk: bytes, ctx: bytes = b"", params: str = DEFAULT) -> bool:
    """Algorithm 24, the pure external interface. False for a context longer than 255 bytes."""
    if len(ctx) > 255:
        return False
    return verify_internal(_pure(m, ctx), sig, pk, params)
