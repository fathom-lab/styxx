"""Made-up data behind the hub plan: the build that was dropped, the ceiling, and the build that is used.

    python papers/mind-instrument/telepathy-v1/made_up_hub.py     (about a quarter of an hour on four cores)

No model's arrays are read. Its output on the build machine is made_up_hub.txt. Not used by any runner.

Ten made-up "models" of unequal noise (the networks of made_up_vote.py). Four of them in turn are the
newcomer; the other nine are the crowd.
Part 1, dropped: the crowd builds its hub by joining one at a time; the newcomer tries to join at each size.
Part 2, the ceiling: the hub is the crowd's consensus under the true dictionaries.
Part 3, used: the hub is built from the crowd's voted dictionaries, each member joins once more against the
consensus of the others, and the newcomer joins by one search.
"""
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import telepathy_hub as th          # noqa: E402
import telepathy_vote as tv         # noqa: E402
from made_up_vote import DIM, NOISES10, model, one, points      # noqa: E402

NEWCOMERS = (0, 4, 9, 7)


def network(sizes):
    r = np.random.default_rng(3)
    cents = r.standard_normal((len(sizes), DIM))
    Z = points(cents, sizes, r)
    return {i: model(Z, nz, r) for i, nz in enumerate(NOISES10)}


def part1(arg):
    Ds, new, seed = arg
    ident = np.arange(len(Ds[new]))
    order = [int(x) for x in np.random.default_rng(seed).permutation([m for m in Ds if m != new])]
    curve = {}

    def on_size(k, C, joins):
        curve[k] = float((th.join(Ds[new], C, [seed, 900 + k]) == ident).mean())
    joins = th.grow({m: Ds[m] for m in order}, order, [seed], on_size=on_size)
    members = float(np.mean([(joins[b] == ident).mean() for b in order[1:]]))
    return new, curve, members


def part2(arg):
    Ds, new, seed = arg
    ident = np.arange(len(Ds[new]))
    others = [m for m in sorted(Ds) if m != new]
    out = {}
    for k in (1, 2, 3, 5, 9):
        C = sum(th.scale(Ds[s]) for s in others[:k]) / k
        out[k] = float((th.join(Ds[new], C, [seed, k]) == ident).mean())
    return new, out


def part3(arg):
    Ds, P, new, seed = arg
    n = len(Ds[new])
    ident = np.arange(n)
    others = [m for m in sorted(Ds) if m != new]
    Po = {k: v for k, v in P.items() if new not in k}
    V = tv.vote(Po, others, n, pairs=[(b, others[0]) for b in others[1:]])
    joins = {others[0]: ident.copy()}
    for b in others[1:]:
        joins[b] = V[(b, others[0])][0]
    before = float(np.mean([(joins[b] == ident).mean() for b in others[1:]]))
    D9 = {m: Ds[m] for m in others}
    again = {b: th.join(Ds[b], th.consensus(D9, joins, leave_out=b), [seed, i]) for i, b in enumerate(others)}
    after = float(np.mean([(again[b] == ident).mean() for b in others]))
    f = th.join(Ds[new], th.consensus(D9, again), [seed, 99])
    singles = [float((P[(new, s)] == ident).mean()) for s in others]
    return new, float((f == ident).mean()), float(np.mean(singles)), max(singles), before, after


if __name__ == "__main__":
    t0 = time.time()
    with Pool(4) as pool:
        for name, sizes in (("8 even groups", [12] * 8), ("8 uneven groups", [30, 20, 14, 10, 8, 6, 5, 3])):
            Ds = network(sizes)
            m = len(Ds)
            P = dict(pool.map(one, [(x, y, 1000 + x * m + y, Ds[x], Ds[y]) for x in Ds for y in Ds if x != y],
                              chunksize=1))
            ident = np.arange(sum(sizes))
            if name == "8 even groups":
                print("part 1, %s, dropped: the crowd joins one at a time" % name)
                for new, curve, members in pool.map(part1, [(Ds, new, 10 + new) for new in NEWCOMERS]):
                    pw = np.mean([(P[(new, s)] == ident).mean() for s in Ds if s != new])
                    print("  newcomer %d: pairwise mean %.3f | joins the hub of size k right on  %s | members "
                          "right on %.3f" % (new, pw, "  ".join("%d: %.2f" % kv for kv in sorted(curve.items())),
                                             members), flush=True)
            print("part 2, %s, the ceiling: the hub under the true dictionaries" % name)
            for new, out in pool.map(part2, [(Ds, new, 20 + new) for new in NEWCOMERS]):
                print("  newcomer %d: joins the hub of size k right on  %s"
                      % (new, "  ".join("%d: %.2f" % kv for kv in out.items())), flush=True)
            print("part 3, %s, used: the hub from the crowd's voted dictionaries" % name)
            for new, f, sm, sx, before, after in pool.map(part3, [(Ds, P, new, 30 + new) for new in NEWCOMERS]):
                print("  newcomer %d: pairwise mean %.3f, best %.3f | joins the hub right on %.3f | members "
                      "right on %.3f, after joining once more %.3f" % (new, sm, sx, f, before, after), flush=True)
    print("%.0f seconds" % (time.time() - t0))
