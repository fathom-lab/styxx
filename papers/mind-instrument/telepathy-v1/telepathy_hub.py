"""A hub: one shared anchor geometry for a crowd of models, built and joined with no labels. numpy only.

The hub's anchor distances are the mean of its members' distances, each read in one common order through
that member's dictionary to the hub. A model joins by finding a dictionary between its own anchors and the
hub's with the told-nothing search (`telepathy_landmarks.search`): two distance matrices and nothing else.

Two models that have both joined need no dictionary of their own: the route a -> hub -> b is one.

`grow` builds a hub by letting models join one at a time (N - 1 searches). On made-up data that build was
unreliable: a joiner's errors blur the hub for the next, and the hub built from voted dictionaries was the
better one to join in 3 of 4 cases (made_up_hub.txt). The study builds its hubs from voted dictionaries
(`run_hub.py`) and keeps `grow` as the record of the arm that was dropped.
"""
from __future__ import annotations

import numpy as np

import telepathy_landmarks as lm


def scale(D: np.ndarray) -> np.ndarray:
    """A distance matrix divided by its mean off-diagonal entry, so models of different scale average."""
    D = np.asarray(D, dtype=np.float64)
    n = D.shape[0]
    return D / (D.sum() / (n * (n - 1)))


def join(D: np.ndarray, C: np.ndarray, seed) -> np.ndarray:
    """The dictionary (the model's anchor -> the hub's anchor) found by the told-nothing search, with both
    sides in hidden orders so nothing can come from position."""
    n = D.shape[0]
    rng = np.random.default_rng(seed)
    sa, sb = rng.permutation(n), rng.permutation(n)
    out = lm.search(D[sa][:, sa], C[sb][:, sb], [*np.atleast_1d(seed).tolist(), 1])
    found = np.empty(n, dtype=np.int64)
    found[sa] = sb[out["pi"]]
    return found


def consensus(Ds: dict, joins: dict, leave_out=None) -> np.ndarray:
    """The hub's anchor distances: the mean of its members' scaled distances, each read in the hub's order
    through that member's join dictionary."""
    acc, k = None, 0
    for name, pi in joins.items():
        if name == leave_out:
            continue
        back = np.argsort(pi)                               # hub anchor -> the member's anchor
        M = scale(Ds[name])[back][:, back]
        acc = M if acc is None else acc + M
        k += 1
    return acc / k


def grow(Ds: dict, order: list, seed, refine: bool = False, on_size=None) -> dict:
    """Found the hub with order[0], then let order[1:] join one at a time. Returns every member's join
    dictionary. `on_size(k, C, joins)` is called with the hub as it stands at each size k.
    With refine, every member then joins once more against the consensus of the others."""
    n = Ds[order[0]].shape[0]
    joins = {order[0]: np.arange(n)}
    if on_size is not None:
        on_size(1, consensus(Ds, joins), dict(joins))
    for i, name in enumerate(order[1:], start=1):
        joins[name] = join(Ds[name], consensus(Ds, joins), [*np.atleast_1d(seed).tolist(), i])
        if on_size is not None:
            on_size(i + 1, consensus(Ds, joins), dict(joins))
    if refine and len(order) > 2:
        for i, name in enumerate(order):
            joins[name] = join(Ds[name], consensus(Ds, joins, leave_out=name),
                               [*np.atleast_1d(seed).tolist(), 100 + i])
    return joins


def route(joins: dict, a: str, b: str) -> np.ndarray:
    """a's anchor -> b's anchor, through the hub."""
    return np.argsort(joins[b])[joins[a]]
