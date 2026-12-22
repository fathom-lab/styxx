"""First contact on made-up data only: what was tried before the plan was sealed.

    python papers/mind-instrument/telepathy-v1/made_up_contact.py > made_up_contact.txt

No model's arrays are read. Two made-up worlds:

- a June-like one, 16 kinds of 12 points with sub-kinds inside each kind (so a point has siblings), ten
  "models" as noisy rotations; each side holds 6 anchors of each anchor kind;
- a bank-like one (`run_landmarks.load_arena_a(smoke=True)`): uneven clusters with no sub-structure, five
  "models"; each side holds a random half of the anchors.

Part 1 is the handshake the plan uses: the told-nothing search between the two halves, June's decoder
through the pairing it finds, beside the sibling pairing (not label-free: the sender pairs each of its
anchors with the receiver's nearest free anchor in its own space).
Part 2 is a dropped arm: a soft coupling (entropic Gromov-Wasserstein, epsilon annealed) in place of the
hard pairing, started from the uniform coupling and from the search's pairing. Mixed: on the bank-like
world with no shared word it read higher than the hard pairing (0.250 against 0.142); on the June-like world
it failed from the uniform start and was level or lower from the search's start. One arm had to be the
plan's, and the plan keeps the unchanged handshake.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run as v1                    # noqa: E402
import run_landmarks as rl          # noqa: E402
import telepathy_landmarks as lm    # noqa: E402
import telepathy_lib as lib         # noqa: E402


def world(seed=7, sub=4, sub_sd=0.5, word_sd=0.35, noise=0.3, d=40):
    """192 points: 16 kinds of 12; inside a kind, `sub` sub-kinds whose members share a sub-centre."""
    r = np.random.default_rng(seed)
    cents = r.standard_normal((16, d))
    Z = []
    for k in range(16):
        subc = cents[k] + sub_sd * r.standard_normal((sub, d))
        for i in range(12):
            Z.append(subc[i % sub] + word_sd * r.standard_normal(d))
    Z = np.array(Z)
    reps = {}
    for name in v1.MINDS:
        Q, _ = np.linalg.qr(r.standard_normal((d, d)))
        reps[name] = (Z + noise * r.standard_normal(Z.shape)) @ Q
    return reps


def split_j(r, shared):
    sa, sb = [], []
    for k in range(8):
        p = r.permutation(12) + 12 * k
        sa += list(p[:6])
        sb += list(p[:shared]) + list(p[6:12 - shared])
    return np.array(sa), np.array(sb)


def _lse(M, axis):
    m = M.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(M - m).sum(axis=axis, keepdims=True))).squeeze(axis)


def gw(DA, DB, eps0=1.0, eps1=0.02, steps=40, init=None):
    """An entropic Gromov-Wasserstein coupling between two distance tables (square loss, log-domain
    Sinkhorn, epsilon annealed). Returns (coupling, its cost)."""
    A = (DA - DA.mean()) / (DA.std() + 1e-12)
    B = (DB - DB.mean()) / (DB.std() + 1e-12)
    n, m = A.shape[0], B.shape[0]
    p, q = np.full(n, 1 / n), np.full(m, 1 / m)
    cst = ((A ** 2) @ p)[:, None] + ((B ** 2) @ q)[None, :]
    G = np.outer(p, q) if init is None else init
    f, g = np.zeros(n), np.zeros(m)
    for eps in np.geomspace(eps0, eps1, steps):
        for _ in range(3):
            C = cst - 2.0 * A @ G @ B.T
            for _ in range(30):
                f = eps * (-np.log(n) - _lse((g[None, :] - C) / eps, 1))
                g = eps * (-np.log(m) - _lse((f[:, None] - C) / eps, 0))
            G = np.exp((f[:, None] + g[None, :] - C) / eps)
    return G, float(((cst - 2.0 * A @ G @ B.T) * G).sum())


def decode_soft(MA, MB, G):
    """Carry each message through the coupling to the receiver's anchors, then June's correlation."""
    T = MA @ (G / G.sum(0, keepdims=True))
    A = T - T.mean(1, keepdims=True)
    Bc = MB - MB.mean(1, keepdims=True)
    return (A @ Bc.T) / (np.sqrt((A * A).sum(1))[:, None] * np.sqrt((Bc * Bc).sum(1))[None, :] + 1e-12)


def one(RA, RB, A_idx, B_idx, probes, seed, kinds):
    DA, MA = rl.profiles_split(RA, A_idx, probes)
    DB, MB = rl.profiles_split(RB, B_idx, probes)
    n = len(A_idx)
    pi = lm.search(DA, DB, seed)["pi"]
    S = lib.decode_scores(MA, MB, pi)
    sib = lib.lsa(rl.profiles_split(RA, np.concatenate([A_idx, B_idx]), probes)[0][:n, n:])
    G, cost = gw(DA, DB)
    P = np.zeros((n, n))
    P[np.arange(n), pi] = 1.0 / n
    G2, cost2 = gw(DA, DB, eps0=0.2, init=0.5 * P + 0.5 / n ** 2)
    out = {"hard": rl.top_k(S)["top1"],
           "sibling": rl.top_k(lib.decode_scores(MA, MB, sib))["top1"],
           "soft_uniform_start": rl.top_k(decode_soft(MA, MB, G))["top1"],
           "soft_best_of_two_starts": rl.top_k(decode_soft(MA, MB, G if cost <= cost2 else G2))["top1"]}
    if kinds:
        out["kind"] = float((S.argmax(1) // 12 == np.arange(S.shape[0]) // 12).mean())
        out["same_kind"] = float((A_idx // 12 == B_idx[pi] // 12).mean())
    return out


def main() -> int:
    r = np.random.default_rng(1)
    reps = world()
    probes = np.arange(96, 192)
    pairs = [("Qwen2.5-1.5B", "Llama-3.2-1B"), ("gpt2", "Phi-3.5-mini"), ("gemma-2-2b", "pythia-410m"),
             ("Qwen2.5-3B", "gpt2-large")]
    print("June-like made-up world (16 kinds of 12 with sub-kinds), each side 6 anchors per kind, 4 pairs, "
          "96 candidates, chance 0.0104")
    for shared in (6, 3, 0):
        got = []
        for i, (a, b) in enumerate(pairs):
            sa, sb = split_j(r, shared)
            got.append(one(reps[a], reps[b], sa, sb, probes, [5, shared, i], True))
        m = {k: float(np.mean([g[k] for g in got])) for k in got[0]}
        print(f"  shared {shared} of 6 per kind: top-1 through the found pairing {m['hard']:.3f}  kind {m['kind']:.3f}  "
              f"anchors paired within their kind {m['same_kind']:.3f}  sibling pairing {m['sibling']:.3f}  |  "
              f"soft, uniform start {m['soft_uniform_start']:.3f}  soft, best of two starts "
              f"{m['soft_best_of_two_starts']:.3f}")
    repsA, anchors, probesA = rl.load_arena_a(smoke=True)
    names = list(repsA)
    half = len(anchors) // 2
    print(f"bank-like made-up world (uneven clusters, no sub-structure), each side a random {half} of "
          f"{len(anchors)} anchors, 3 pairs, {len(probesA)} candidates, chance {1 / len(probesA):.4f}")
    for shared in (half, half // 2, 0):
        got = []
        for i, (a, b) in enumerate([(names[0], names[1]), (names[2], names[3]), (names[4], names[1])]):
            p = r.permutation(len(anchors))
            A_idx = anchors[p[:half]]
            B_idx = np.concatenate([anchors[p[:shared]], anchors[p[half:2 * half - shared]]])
            got.append(one(repsA[a], repsA[b], A_idx, B_idx, probesA, [6, shared, i], False))
        m = {k: float(np.mean([g[k] for g in got])) for k in got[0]}
        print(f"  shared {shared} of {half}: top-1 through the found pairing {m['hard']:.3f}  sibling pairing "
              f"{m['sibling']:.3f}  |  soft, uniform start {m['soft_uniform_start']:.3f}  soft, best of two "
              f"starts {m['soft_best_of_two_starts']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
