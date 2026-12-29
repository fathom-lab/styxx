"""TELEPATHY v1, nod: a message goes from every stranger to every other one, and each speaker finds out whether it was understood.

On the lab's laptop, which has the models and a GPU (**nothing is downloaded**, a file not in the cache is a failure):

    python papers/mind-instrument/telepathy-v1/run_nod.py --check          opens every model, writes nothing
    python papers/mind-instrument/telepathy-v1/run_nod.py --out DIR        the game; writes DIR/nod_told.npz and DIR/nod_meta.json

Anywhere, numpy only, once those two files are beside this one:

    python papers/mind-instrument/telepathy-v1/run_nod.py --score          the sealed table -> receipt_nod.json

NOT RUN BY ITS AUTHOR against any model: the machine this was written on has no torch and no access to the model hub. Opening a
model and reading a text are those of `run_telephone.py`, which ran on the laptop on 2026-12-28. The rest was run there on what the
older six had already read (`--older --out FILE`), with a stand-in for every sentence that nobody has read (`StandIn`), and with a
made-up model.

A message sets out from every seat and is handed on until every model has told it to every other one, and is back. Four ways, over the same
messages and the same roads: `asks`, one telling and no nod, as in `run_telephone.py`, and no further once it
is wrong; `twice`, both tellings and both nouns, and no nod;
`nod`, told again if there is no nod; and `round`, where what still gets no nod goes by way of somebody else (`telepathy_nod.py`). What a listener knows of a speaker comes from `nod_listeners.npz`: what the sealed runs of `run_sure.py`
and `run_room.py` had found, both ways for every pair, with the verbs as most of the twenty rounds of `run_room.py` left them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import own_pairs as op               # noqa: E402
import run_telephone as rp           # noqa: E402
import telepathy_nod as tn           # noqa: E402
import telepathy_room as tm          # noqa: E402
import telepathy_telephone as tl     # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_nod_2026_12_29.md"
SEED = 20270951                                         # the roads, what is said, and the voices
DEALS, EACH = 2, 16                                     # messages of each kind from each seat in each deal
KINDS = rp.KINDS
WAYS = ("asks", "twice", "nod", "round")
FILES = ("nod_told.npz", "nod_meta.json")
LISTENERS = HERE / "nod_listeners.npz"
LOCKED = ("run_nod.py", "telepathy_nod.py", *rp.LOCKED)
FAMILY = rp.rv.FAMILY
GONE = (-1, -1, -1)
_r = rp._r


def _locked():
    return {f: hashlib.sha256((HERE / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in LOCKED}


def roads(names, stored=False):
    """Every road: {deal, way, kind, events, voices, friends}. `voices[j, h]`: the voice of the speaker and of the listener for message j at step
    h; `friends[h]`: whom the speaker turns to, in turn, if it does not get through."""
    nouns, taken = rp.known()
    old = rp.rc.in_vocabulary(rp.sc.events(), 2)
    if not stored:                                      # nothing that was said in the telephone game
        taken = [*taken, *(tuple(e[:2]) for g in rp.games(names) for e in g["events"].tolist())]
    out = []
    for k in range(DEALS):
        for i, a in enumerate(names):
            r = np.random.default_rng([SEED, k, i])
            way = tn.circuit(names, FAMILY, a, r)
            friends = [[names[c] for c in r.permutation(len(names)) if FAMILY[names[c]] not in (FAMILY[x], FAMILY[y])]
                       for x, y in zip(way, way[1:])]
            if stored:
                kinds = {"known": old[r.permutation(len(old))[:2 * EACH]]}
            else:
                kinds = {"known": tl.messages(nouns, rp.N_VERBS, EACH, taken, r),
                         "any": tl.messages(np.arange(len(rp.vs.others())), rp.N_VERBS, EACH, taken, r)}
            out += [{"deal": k, "way": way, "friends": friends, "kind": x, "events": e, "voices": r.integers(2, size=(len(e), len(way) - 1, 2))}
                    for x, e in kinds.items()]
    return out


def prepare(sure, room, out, group):
    """What every listener knows of every speaker, by `run_telephone.py`, and the verbs as most of the rounds left them."""
    rp.games = lambda names, stored=False: [{"deal": k, "order": [x, y]} for k in range(DEALS) for x in names for y in names
                                            if FAMILY[x] != FAMILY[y]]
    rp.prepare(sure, room, out, group)
    box = dict(np.load(out))
    with np.load(room) as z:
        for k in (k for k in z.files if k.startswith("to|")):
            C = np.zeros((rp.N_VERBS, rp.N_VERBS))
            np.add.at(C, (np.tile(np.arange(rp.N_VERBS), len(z[k])), z[k].ravel()), 1)
            box[k[3:] + "|verbs"] = tm.onto(C).astype(np.uint8)
    np.savez_compressed(out, **box)
    return 0


class Table:
    """All who sit at it, what has been said there, and what each made of it."""

    def __init__(self, names, z, deals=range(DEALS)):
        self.said = {m: {} for m in names}
        self.memo, self.ears = {}, {}
        for k in deals:
            for a in names:
                for b in names:
                    if FAMILY[a] != FAMILY[b]:          # what b knows of a, as `run_telephone.listener` puts it together
                        self.ears[(k, a, b)] = self._ear(z, k, a, b)

    @staticmethod
    def _ear(z, k, a, b):
        w, vs, ro, tv, rw = rp._W, rp.vs, rp.ro, rp.tv, rp.rw
        rp.rt._deal(k)
        N, anchors, n = w["near"][a], vs.anchors(), rw.N_NOUNS
        at = np.empty(len(w["others"]), dtype=int)
        at[w["list"][a]] = np.arange(len(at))
        Q = {c: z[f"{k}|{a}|{b}|{c}"].astype(np.float32) for c in ("last", "verb", "voice", "first")}
        return tn.Ear(w["state"][a]["shared"][ro.lists(a, b)[0]], tv.products(N[anchors][:n, :n]),
                      tv.products(N[w["others"]][w["list"][a]][:, :n]), Q, rp.N_VERBS, z[f"{a}|{b}|label"].astype(int),
                      z[f"{a}|{b}|order"].astype(int), z[f"{k}|{a}|{b}|verbs"].astype(int), at, rp.rs.RANK)

    def hearing(self, k):
        def hear(b, a, tells, line):
            key = (k, a, b, tuple(tells), line)
            if key not in self.memo:
                self.memo[key] = self.listen(self.ears[(k, a, b)], a, tells, line)
            return self.memo[key]
        return hear

    def listen(self, ear, a, tells, line):
        lost = [(a, t) for t in tells if t not in self.said[a]]
        if lost:
            raise tn.Missing(lost)
        return ear.hear([self.said[a][t] for t in tells], tells[0][:2], line)


class StandIn(Table):
    """For the rehearsal. A sentence that nobody has read is heard as a stored one of the same speaker, verb and voice would be: the
    nouns that come out right there are right here, what is asked for is what the listener makes of that word, and the verb is
    the one that comes out there."""

    def __init__(self, names, z, test, state):
        super().__init__(names, z)
        for m in names:
            self.said[m] = {tuple(t): x for t, x in zip(test.tolist(), state[m]["new"])}
        self.of = {v: sorted({tuple(t[:3]) for t in test.tolist() if t[2] == v}) for v in range(rp.N_VERBS)}
        self.stood_in = 0

    def listen(self, ear, a, tells, line):
        if all(t in self.said[a] for t in tells):
            return super().listen(ear, a, tells, line)
        self.stood_in += 1
        m = tells[0][:3]
        e = self.of[m[2]][int(np.random.default_rng([SEED, *m]).integers(len(self.of[m[2]])))]
        got, asked = ear.hear([self.said[a][(*e, t[3])] for t in tells], e[:2], line)
        out = [int(ear.words[m[c]]) if c in asked else int(m[c]) if got[c] == e[c] else got[c] for c in (0, 1)]
        return (*out, got[2]), asked


def road(table, g, j, way):
    """One message all the way. Gives for every step what the next one has, whether there was a nod, the words, and the turns or how many
    times it was told."""
    start = m = tuple(g["events"][j].tolist())
    hear, out = table.hearing(g["deal"]), []
    for h, (a, b) in enumerate(zip(g["way"], g["way"][1:])):
        v, u = g["voices"][j, h].tolist()
        if way == "asks" and m != start:                # lost, and not handed on any further: it saves the laptop half of its reading
            out.append((GONE, False, 0, []))
            continue
        if way == "nod":
            got = tn.hand_over(hear, a, b, m, (v, u))
        elif way == "round":
            got = tn.go_round(hear, a, b, m, (v, u), g["friends"][h])
        else:
            r, n = tn.once(hear, a, b, m, v, way == "twice", tn.LINE if way == "asks" else np.inf)
            got = r, False, n, []
        out.append(got)
        m = got[0]
    return out


def play(names, table, say, G, threads=4):
    """Every message on its road, each way. Where somebody has to say a sentence first the message waits. `say(model, sentences, pass)`."""
    jobs = [(i, j, w) for w in WAYS for i, g in enumerate(G) for j in range(len(g["events"]))]
    done, waits = {}, {q: [] for q in jobs}
    if say:                                             # what everybody is going to say if all goes well
        first = {(*e, v) for g in G for e in map(tuple, g["events"].tolist()) for v in (0, 1)}
        waits[jobs[0]] = [(m, t) for m in names for t in first]

    def go(q):
        try:
            return q, road(table, G[q[0]], q[1], q[2]), None
        except tn.Missing as e:
            return q, None, e.args[0]
    turn = 0
    with ThreadPoolExecutor(threads) as pool:
        while waits:
            if turn == 0 and not say:
                now = list(waits)
                for q, x, lost in pool.map(go, now):
                    done[q] = x
                waits = {}
                break
            for m in names:
                want = sorted({t for lost in waits.values() for a, t in lost if a == m} - set(table.said[m]))
                if not want:
                    continue
                table.said[m].update(say(m, want, turn))
                now = [q for q, lost in waits.items() if all(t in table.said[a] for a, t in lost)]
                for q, x, lost in pool.map(go, now):
                    if lost is None:
                        done[q] = x
                        del waits[q]
                    else:
                        waits[q] = lost
            turn += 1
            print(f"pass {turn}: {len(done)} of {len(jobs)} messages home", flush=True)
    return done


def log_of(G, done):
    """The game as arrays, one row for each message of one way: what each step gave, the nods, the words, and every turn."""
    H, box = len(G[0]["way"]) - 1, {}
    for w in WAYS:
        rows = [done[(i, j, w)] for i, g in enumerate(G) for j in range(len(g["events"]))]
        box[f"{w}|got"] = np.array([[s[0] for s in x] for x in rows], dtype=np.int16)
        box[f"{w}|words"] = np.array([[s[2] for s in x] for x in rows], dtype=np.int16)
        if w in ("nod", "round"):
            box[f"{w}|nods"] = np.array([[s[1] for s in x] for x in rows], dtype=bool)
        if w == "round":
            box["round|told"] = np.array([[s[3] for s in x] for x in rows], dtype=np.int16)
        if w == "nod":
            T = np.full((len(rows), H, tn.TURNS, 2, 3), -1, dtype=np.int16)
            for i, x in enumerate(rows):
                for h, s in enumerate(x):
                    for t, pair in enumerate(s[3]):
                        T[i, h, t] = pair
            box["nod|turns"] = T
    return box


def tally(G, box):
    """Everything that is reported."""
    kind = np.concatenate([[g["kind"]] * len(g["events"]) for g in G])
    deal = np.concatenate([[g["deal"]] * len(g["events"]) for g in G])
    S = np.concatenate([g["events"] for g in G])
    out = {}
    for x in KINDS:
        k = kind == x
        if not k.any():
            continue
        out[x] = {"messages": int(k.sum())}
        for w in WAYS:
            got, start = box[f"{w}|got"][k].astype(int), S[k]
            right = (got == start[:, None]).all(2)
            meant = np.concatenate([start[:, None], got[:, :-1]], axis=1)
            there = got[:, :, 0] >= 0
            d = {"home": _r(right[:, -1].mean()), "home_n": int(right[:, -1].sum()),
                 "as_it_began": [_r(y) for y in right.mean(0)], "a_step": _r((got == meant).all(2)[there].mean()),
                 "words_a_step": _r(box[f"{w}|words"][k][there].mean()), "home_by_deal": [_r(right[deal[k] == e, -1].mean()) for e in range(DEALS)]}
            if w in ("nod", "round"):
                n, step = box[f"{w}|nods"][k], (got == meant).all(2)
                every = n.all(1)
                d.update(nods=_r(n.mean()), right_when_nodded=_r(step[n].mean()) if n.any() else 0.0,
                         right_when_not=_r(step[~n].mean()) if (~n).any() else 0.0,
                         nodded_all_the_way=_r(every.mean()), nodded_all_the_way_n=int(every.sum()),
                         home_if_nodded_all_the_way=_r(right[every, -1].mean()) if every.any() else 0.0,
                         home_if_not=_r(right[~every, -1].mean()) if (~every).any() else 0.0)
            if w == "nod":
                d["nods_at_once"] = _r((n & (box["nod|turns"][k][:, :, 1, 0, 0] < 0)).mean())
            if w == "round":
                told = box["round|told"][k]
                d.update(told_a_step=_r(told.mean()), went_round=_r((told > 1).mean()))
            out[x][w] = d
        out[x]["round_over_twice"] = _r(out[x]["round"]["home"] - out[x]["twice"]["home"])
    return out


def steps(G, box, w):
    """Every step of every message of one way: (road, message, step, what was meant, what was understood, row)."""
    n = 0
    for i, g in enumerate(G):
        for j in range(len(g["events"])):
            m = tuple(g["events"][j].tolist())
            for h in range(len(g["way"]) - 1):
                r = tuple(box[f"{w}|got"][n, h].tolist())
                if r == GONE:
                    break
                yield i, j, h, m, r, n
                m = r
            n += 1


def again(G, box, table, threads=4):
    """Every step played anew from the states as they were stored: the share that comes out the same, nod and all."""
    def one(q):
        w, (i, j, h, m, r, n) = q
        g, hear = G[i], table.hearing(G[i]["deal"])
        a, b, (v, u) = g["way"][h], g["way"][h + 1], g["voices"][j, h].tolist()
        try:
            if w in ("nod", "round"):
                x = tn.hand_over(hear, a, b, m, (v, u)) if w == "nod" else tn.go_round(hear, a, b, m, (v, u), g["friends"][h])
                return x[0] == r and x[1] == box[f"{w}|nods"][n, h]
            return tn.once(hear, a, b, m, v, w == "twice", tn.LINE if w == "asks" else np.inf)[0] == r
        except tn.Missing:
            return False
    with ThreadPoolExecutor(threads) as pool:
        return _r(np.mean(list(pool.map(one, [(w, q) for w in WAYS for q in steps(G, box, w)]))))


def another(G, box, table):
    """The first step once more: the speaker hears what the listener said back to another message of the road, and gets the right
    words when it asks. Gives how often it would nod, and out of how many."""
    ok, n = [], 0
    for g in G:
        many = len(g["events"])
        a, b = g["way"][:2]
        for j in range(many):
            o = (j + 1) % many
            t = (*box["nod|turns"][n + o, 0, 0, 0].tolist(), int(g["voices"][o, 0, 1]))
            m = tuple(g["events"][j].tolist())
            ok.append(table.ears[(g["deal"], b, a)].hear([table.said[b][t]], m[:2], np.inf)[0] == m)
        n += many
    return _r(np.mean(ok)), len(ok)


def save(out, names, G, box, table, say, listeners, t0):
    """One byte a value for every state, the game, and a record."""
    box = dict(box)
    for m in names:
        box[f"{m}|said"] = np.array(list(table.said[m]), dtype=np.int16)
        box[f"{m}|q"], box[f"{m}|lo"], box[f"{m}|step"] = op.pack(np.stack(list(table.said[m].values())))
    np.savez_compressed(out / FILES[0], **box)
    v = {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()}
    try:
        import torch
        import transformers
        v.update(torch=torch.__version__, transformers=transformers.__version__)
    except ImportError:
        pass
    meta = {"models": say.about, "sentences_read": {m: len(table.said[m]) for m in names}, "told_sha256": rp._sha(out / FILES[0]),
            "listeners_sha256": rp._sha(listeners), "locked_sha256": _locked(), "versions": v, "seconds": round(time.time() - t0, 1)}
    (out / FILES[1]).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"-> {out / FILES[0]}, {out / FILES[1]}. Commit both as they are.")


def score(z, about, a, t0, here=HERE, prereg=None):
    out = Path(a.out) if a.out else here / "receipt_nod.json"
    if out.exists():
        print(f"run_nod.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    meta = json.loads((here / FILES[1]).read_text(encoding="utf-8"))
    names = rp.world("fresh", about["seeds"])
    G, table = roads(names), Table(names, z)
    with np.load(here / FILES[0]) as f:
        box = {k: f[k] for k in f.files if k.split("|")[0] in WAYS}
        for m in names:
            table.said[m] = dict(zip(map(tuple, f[f"{m}|said"].tolist()), op.unpack(f[f"{m}|q"], f[f"{m}|lo"], f[f"{m}|step"])))
    same_files = int(meta["told_sha256"] == rp._sha(here / FILES[0]) and meta["listeners_sha256"] == rp._sha(a.listeners)
                     and meta["locked_sha256"] == _locked())
    ctrl = {"models": len(meta["models"]), "min_cos": min(x["min_cos"] for x in meta["models"].values()), "same_files": same_files,
            "played_again_the_same": again(G, box, table)}
    ctrl["ok"] = int(ctrl["models"] == len(names) and ctrl["min_cos"] >= rp.MIN_COS and same_files and ctrl["played_again_the_same"] >= 0.98)
    nod, n = another(G, box, table)
    res = {"control": ctrl, "steps": len(G[0]["way"]) - 1, **tally(G, box), "nods_to_another_message": nod, "nods_to_another_of": n}
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": False, "group": "fresh", "seed": SEED, "arrays_sha256": rp._W["stamp"],
           "told_sha256": meta["told_sha256"], "listeners_sha256": meta["listeners_sha256"], "locked_sha256": _locked(),
           "versions": {"python": platform.python_version(), "numpy": np.__version__}, "seconds": round(time.time() - t0, 1), "result": res}
    s = rescore((REPO / PREREG if prereg is None else prereg).read_text(encoding="utf-8"), rec)
    if s["code"] is not None:                           # the numbers are kept, so that a table that cannot read them can be seen
        out.with_name(out.stem + "_not_scored.json").write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(f"run_nod.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
        return 2
    rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(res, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec['verdict']}  gates {rec['gates']}  -> {out}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--older", action="store_true", help="the rehearsal, from stored states; gates nothing")
    ap.add_argument("--prepare", nargs=2, metavar=("SURE_JSON", "ROOM_SAID_NPZ"), help="write what the listeners know")
    ap.add_argument("--listeners", default=str(LISTENERS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    group = "set_aside" if a.older else "fresh"
    if a.prepare:
        return prepare(*a.prepare, a.listeners, group)
    if a.check:
        code = rp.check()
        print(f"nod_listeners.npz {'is' if LISTENERS.exists() else 'is NOT'} here. The time above is that of the telephone game. This one "
              f"reads about twice as many sentences.")
        return code if LISTENERS.exists() else 1
    t0 = time.time()
    z = {k: v for k, v in np.load(a.listeners).items()}
    about = json.loads(str(z.pop("about")))
    if about["group"] != group:
        print("run_nod.py: those are not the listeners of this run", file=sys.stderr)
        return 2
    if a.score:
        return score(z, about, a, t0)
    if not a.out or (Path(a.out) / FILES[0]).exists() or (a.older and Path(a.out).exists()):
        print("run_nod.py: give --out a place that does not hold a finished game", file=sys.stderr)
        return 2
    if a.older:
        names = rp.world(group, about["seeds"])
        G, table = roads(names, stored=True), StandIn(names, z, rp._W["test"], rp._W["state"])
        box = log_of(G, play(names, table, None, G))
        res = {"steps": len(G[0]["way"]) - 1, **tally(G, box), "hearings": len(table.memo), "of_them_stand_ins": table.stood_in}
        rec = {"note": "the older six models only, from states read for earlier studies, run before the seal; not a receipt. A sentence that "
                       "nobody has read is heard as a stored one of the same verb and voice would be",
               "smoke": True, "group": group, "seed": SEED, "arrays_sha256": rp._W["stamp"], "locked_sha256": _locked(),
               "seconds": round(time.time() - t0, 1), "result": res}
        Path(a.out).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8", newline="\n")
        print(json.dumps(res, indent=1), rec["seconds"])
        return 0
    if not (REPO / PREREG).exists():
        print("run_nod.py: there is no plan yet", file=sys.stderr)
        return 2
    names = rp.world(group, about["seeds"])
    G, table, say = roads(names), Table(names, z), rp.Laptop(a.out)
    save(Path(a.out), names, G, log_of(G, play(names, table, say, G)), table, say, a.listeners, t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
