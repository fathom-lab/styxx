"""TELEPATHY v1, telephone: six strangers in a circle, and whether what the first one meant comes home.

On the lab's laptop, which has the models and a GPU (**nothing is downloaded**, a file not in the cache is a failure):

    python papers/mind-instrument/telepathy-v1/run_telephone.py --check          opens every model, writes nothing
    python papers/mind-instrument/telepathy-v1/run_telephone.py --out DIR        the game; writes DIR/telephone_told.npz

Anywhere, numpy only, once telephone_told.npz and telephone_meta.json are beside this file:

    python papers/mind-instrument/telepathy-v1/run_telephone.py --score          the sealed table -> receipt_telephone.json

NOT RUN BY ITS AUTHOR against any model: the machine this was written on has no torch and no access to the model hub. Opening a
model and reading a text are `extract_sentences.py`'s, which ran on the laptop on 2026-12-25. The rest was run there on what the
older six had already read (`--older --out FILE`), where only a message that is still right can be told on, and with a made-up model.

At every hop every model tells what it understood, as a new sentence in the four wordings of the earlier studies, and its own states
for it are read at the layer of those studies. The next one gets the distances to the speaker's list, and `telepathy_telephone.py`
does the rest. What a listener knows of a speaker comes from `telephone_listeners.npz`: what the sealed runs of `run_sure.py` and
`run_room.py` had found. Two ways to play, over the same first sentences: `asks` with the line of doubt of `telepathy_what.py`, and
`careful` with twice that line. A state once read is kept in DIR/parts, so a game cut short goes on with the same --out.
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
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(REPO))

import extract_scenes as es          # noqa: E402
import extract_sentences as xs       # noqa: E402
import own_pairs as op               # noqa: E402
import run_once as ro                # noqa: E402
import run_room as rm                # noqa: E402
import run_scenes as rc              # noqa: E402
import run_sentence as rs            # noqa: E402
import run_sure as rn                # noqa: E402
import run_swap as rw                # noqa: E402
import run_trust as rt               # noqa: E402
import run_unexplained as ru         # noqa: E402
import run_vocab as rv               # noqa: E402
import scene_set as sc               # noqa: E402
import sentence_set as ss            # noqa: E402
import telepathy_telephone as tl     # noqa: E402
import telepathy_vocab as tv         # noqa: E402
import telepathy_what as tw          # noqa: E402
import vocab_set as vs               # noqa: E402

PREREG = "papers/mind-instrument/telepathy-v1/PREREG_telepathy_v1_telephone_2026_12_28.md"
SEED = 20270941                                         # who sits where, what is said, and the voices
DEALS, CIRCLES, EACH = 2, 2, 16                         # circles in each deal; messages of each kind from each seat
KINDS = ("known", "any")                                # nouns: of the 96 of the earlier messages; any of the 5,175 words
WAYS = {"asks": tw.LINE, "careful": 2 * tw.LINE}
MIN_COS, N_CONTROL = 0.999, 12
FILES = ("telephone_told.npz", "telephone_meta.json")
LISTENERS = HERE / "telephone_listeners.npz"
LOCKED = ("run_telephone.py", "telepathy_telephone.py", *rm.LOCKED)
N_VERBS = len(ss.VERBS)
_W = {}
_r = rv._r


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _locked():
    """The locked files by what they say: a checkout may have turned the ends of their lines."""
    return {f: hashlib.sha256((HERE / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in LOCKED}


def texts():
    """The 5,175 words, by the numbers used for them in every message."""
    w = vs.words()
    return [w[int(p)] for p in vs.others()]


def known():
    """The numbers of the 96 nouns of the earlier messages, and the pairs of them that have been in a sentence."""
    t = rc.in_vocabulary(ss.tellings(sc.events()), 2)
    s = rc.in_vocabulary(sc.scenes()[1], 3)
    return np.unique(t[:, :2]), [*map(tuple, t[:, :2]), *map(tuple, s[:, [0, 1]]), *map(tuple, s[:, [0, 2]]), *map(tuple, s[:, [1, 2]])]


def games(names, stored=False):
    """Every circle from every seat: {deal, order, start, kind, events}. `stored`: only events that have been read before."""
    nouns, taken = known()
    old = rc.in_vocabulary(sc.events(), 2)
    out = []
    for k in range(DEALS):
        for c, o in enumerate(tl.circles(sorted(names), rv.FAMILY, np.random.default_rng([SEED, 1, k]), CIRCLES)):
            for i in range(len(o)):
                r = np.random.default_rng([SEED, 2, k, c, i])
                order = o[i:] + o[:i]
                if stored:
                    kinds = {"known": old[r.permutation(len(old))[:2 * EACH]]}
                else:
                    kinds = {"known": tl.messages(nouns, N_VERBS, EACH, taken, r),
                             "any": tl.messages(np.arange(len(vs.others())), N_VERBS, EACH, taken, r)}
                out += [{"deal": k, "order": order, "kind": x, "events": e, "seed": [SEED, 3, k, c, i, KINDS.index(x)]}
                        for x, e in kinds.items()]
    return out


def prepare(sure, room, out, group):
    """What the listeners know, from the stored readings of the sealed runs (or of the practice runs), in one small file."""
    rec = json.loads(Path(sure).read_text(encoding="utf-8"))
    kept, names = Path(sure).with_name(Path(sure).stem + "_so_far"), sorted({x["a"] for x in rec["result"]["rows"]})
    world(group, rec["seeds"])
    with np.load(room) as z:
        verbs = {k: z[k][0] for k in z.files if k.startswith("to|")}    # as the first of the rounds left them
    pairs = sorted({(g["deal"], x, y) for g in games(names) for x, y in zip(g["order"], g["order"][1:] + g["order"][:1])})
    w, box, from_ = _W, {}, {}
    both = sorted({p[1:] for p in pairs})
    every = [(x, y) for x in w["names"] for y in w["names"] if x != y and rv.FAMILY[x] != rv.FAMILY[y]]
    with Pool(4) as pool:
        got = pool.map(rv._search, [(*p, s, every.index(p)) for p in both for s in range(3)], chunksize=1)
    ru._W["dict"] = {p: np.concatenate([got[3 * i + s] + rv.NB * s for s in range(3)]) for i, p in enumerate(both)}
    with Pool(4) as pool:
        mended = dict(zip(both, pool.map(ru.mended, both, chunksize=1)))
    for k, a, b in pairs:
        f = kept / f"{k}_{a}_{b}.npz"
        from_[f.name] = _sha(f)
        for c, x in rn._load(f)[2].items():
            box[f"{k}|{a}|{b}|{c}"] = x.astype(np.float16)
        box[f"{k}|{a}|{b}|verbs"] = verbs[f"to|{k}|{a}|{b}"].astype(np.uint8)
    for (a, b), (_, label, order) in mended.items():
        box[f"{a}|{b}|label"], box[f"{a}|{b}|order"] = label.astype(np.uint16), order.astype(np.uint16)
    np.savez_compressed(out, about=json.dumps({"group": group, "seeds": rec["seeds"], "sure_sha256": _sha(sure),
                                               "room_said_sha256": _sha(room), "lists_sha256": from_}), **box)
    print(f"{len(pairs)} listeners -> {out}")
    return 0


def world(group, seeds):
    names, near, others, state, ctrl, stamp = ru.load(group)
    rt.SEEDS = tuple(seeds)
    w = {"near": near, "others": others, "names": names, "group": {m: group for m in names},
         "list": {m: np.random.default_rng([seeds[0], 1, i]).permutation(len(others)) for i, m in enumerate(names)}}
    _W.update(w, state=state, shared=rs.tables()[0], test=rc.in_vocabulary(ss.tellings(sc.events()), 2), stamp=stamp, ctrl=ctrl)
    for module in (rv, rw, ru, ro, rt):
        module._W.update(_W)
    return names


def listener(z, k, a, b):
    w = _W
    rt._deal(k)
    N, anchors = w["near"][a], vs.anchors()
    at = np.empty(len(w["others"]), dtype=int)
    at[w["list"][a]] = np.arange(len(at))
    Q = {c: z[f"{k}|{a}|{b}|{c}"].astype(np.float32) for c in ("last", "verb", "voice", "first")}
    return tl.Listener(w["state"][a]["shared"][ro.lists(a, b)[0]], tv.products(N[anchors][:rw.N_NOUNS, :rw.N_NOUNS]),
                       tv.products(N[w["others"]][w["list"][a]][:, :rw.N_NOUNS]), Q, N_VERBS,
                       z[f"{a}|{b}|label"].astype(int), z[f"{a}|{b}|order"].astype(int), z[f"{k}|{a}|{b}|verbs"].astype(int), at, rs.RANK)


def stored_voice(m, tellings):
    """The states the older studies read for these tellings, and nothing for those that nobody has read."""
    at = {tuple(t): i for i, t in enumerate(_W["test"].tolist())}
    X = _W["state"][m]["new"]
    return {t: X[at[t]] for t in tellings if t in at}


class Laptop:
    """Reads sentences with the models themselves. Every state read is kept in DIR/parts."""

    def __init__(self, out, opener=xs.open_model, todo=None):
        self.parts, self.opener, self.words = Path(out) / "parts", opener, texts()
        self.parts.mkdir(parents=True, exist_ok=True)
        self.models = {m: (repo, rev, layer) for m, repo, rev, layer in (todo or es.models())}
        self.about, self.seconds = {}, 0.0

    def one(self, encode, read, t):
        a, b, v, voice = t
        return np.mean([es.last(encode, read, x) for x in ss.texts(self.words[a], ss.VERBS[v], self.words[b], voice)], 0)

    def __call__(self, m, tellings, hop):
        f = self.parts / f"{hop}_{m}.npz"
        got = {}
        if f.exists():
            with np.load(f) as z:
                got = {tuple(t): x for t, x in zip(z["said"].tolist(), z["states"])}
                self.about[m] = json.loads(str(z["about"]))
        todo = [t for t in tellings if t not in got]
        if todo:
            t0 = time.time()
            repo, rev, layer = self.models[m]
            encode, read, info, close = self.opener(repo, rev)
            try:
                if info["layer"] != layer:
                    raise ValueError(f"{m}: layer {info['layer']}, the earlier studies read {layer}")
                rows = np.arange(0, len(_W["test"]), len(_W["test"]) // N_CONTROL)[:N_CONTROL]
                old = _W["state"][m]["new"][rows]
                A = np.stack([self.one(encode, read, _W["test"][i].tolist()) for i in rows])
                cos = float((xs._unit(A) * xs._unit(old)).sum(1).min())
                got.update({t: self.one(encode, read, t) for t in todo})
            finally:
                close()
            low = min(cos, self.about.get(m, {}).get("min_cos", 1.0))
            self.about[m] = {**info, "min_cos": round(low, 6)}
            if not all(np.isfinite(x).all() for x in got.values()):
                raise ValueError(f"{m}: states are not finite")
            tmp = self.parts / "half_written.npz"
            np.savez(tmp, said=np.array(list(got)), states=np.stack(list(got.values())), about=json.dumps(self.about[m]))
            tmp.replace(f)
            self.seconds += time.time() - t0
            print(f"hop {hop + 1}, {m}: {len(todo)} sentences, lowest cosine {cos:.5f}, {time.time() - t0:.0f} s", flush=True)
        return {t: got[t] for t in tellings}


def play(names, say, z, stored=False, threads=4):
    """The game. Gives the games, and for each way of playing what was said, heard, heard at first and asked for at every hop.
    A message that `say` has no states for is lost: heard as -1 from there on."""
    G = games(names, stored)
    H = len(names)
    now = {w: [np.column_stack([g["events"], tl.voice(g["seed"], 0, len(g["events"]))]) for g in G] for w in WAYS}
    log = {w: {c: [[] for _ in G] for c in ("said", "end", "first", "asked")} for w in WAYS}
    made, spoken = {}, {m: {} for m in names}
    for hop in range(H):
        for m in names:                                     # every one says what it has to say, each sentence once
            want = sorted({tuple(t) for w in WAYS for g, x in zip(G, now[w]) if g["order"][hop] == m for t in x.tolist() if t[0] >= 0}
                          - set(spoken[m]))
            if want:
                spoken[m].update(say(m, want) if stored else say(m, want, hop))
        jobs = {}
        for i, g in enumerate(G):
            jobs.setdefault((g["deal"], g["order"][hop], g["order"][(hop + 1) % H]), []).append(i)
        for q in jobs:
            if q not in made:
                made[q] = listener(z, *q)

        def listen(q):
            a, L, rows, X, lines = q[1], made[q], [], [], []
            for w, line in WAYS.items():
                for i in jobs[q]:
                    for j, t in enumerate(now[w][i].tolist()):
                        if tuple(t) in spoken[a]:
                            rows.append((w, i, j))
                            X.append(spoken[a][tuple(t)])
                            lines.append(line)
            out = {(w, i): [np.full((len(now[w][i]), 4), -1), np.full((len(now[w][i]), 4), -1), np.zeros((len(now[w][i]), 2), bool)]
                   for w in WAYS for i in jobs[q]}
            if rows:
                got = L.hear(np.stack(X), np.array([now[w][i][j, :2] for w, i, j in rows]), lines)
                for n, (w, i, j) in enumerate(rows):
                    for c in range(3):
                        out[(w, i)][c][j] = got[c][n]
            return out
        with ThreadPoolExecutor(threads) as pool:
            heard = [x for d in pool.map(listen, jobs) for x in d.items()]
        for (w, i), (end, first, asked) in heard:
            for c, x in (("said", now[w][i]), ("end", end), ("first", first), ("asked", asked)):
                log[w][c][i].append(x)
            nxt = end.copy()                                # and says it in a voice of its own
            nxt[:, 3] = np.where(end[:, 0] >= 0, tl.voice(G[i]["seed"], hop + 1, len(nxt)), -1)
            now[w][i] = nxt
        for w in WAYS:
            ok = np.mean([(log[w]["end"][i][-1][:, :3] == g["events"]).all(1).mean() for i, g in enumerate(G)])
            print(f"after hop {hop + 1}, {w}: {ok:.3f} as they began", flush=True)
    return G, {w: {c: np.array([np.stack(x) for x in v]) for c, v in d.items()} for w, d in log.items()}, spoken


def tally(G, log):
    """Everything that is reported, from the games and the log of one way of playing."""
    def over(which):
        S = np.concatenate([G[i]["events"] for i in which])
        E, F, A = (np.concatenate([log[c][i] for i in which], axis=1) for c in ("end", "first", "asked"))
        ok, up_to, home = tl.fate(S, E)
        said = np.concatenate([log["said"][i] for i in which], axis=1)
        step = (E[:, :, :3] == said[:, :, :3]).all(2)       # understood as the speaker meant it, right or wrong by then
        there = E[:, :, 0] >= 0
        before = np.concatenate([np.ones((1, len(S)), bool), up_to[:-1]])
        some = [np.logical_or.accumulate([there[h] & (E[h][:, c] != S[:, c]) for h in range(len(E))], 0) for c in (0, 1, 2)]
        return {"messages": len(S), "home": _r(home.mean()), "home_n": int(home.sum()),
                "right_so_far": [_r(x.mean()) for x in up_to], "as_it_began": [_r(x.mean()) for x in ok],
                "home_and_right_all_the_way": int((home & up_to[-1]).sum()),
                "proof": _r((home & up_to[-1]).sum() / max(home.sum(), 1)),
                "a_step": [_r(step[h][there[h]].mean()) if there[h].any() else 0.0 for h in range(len(E))],
                "a_step_while_right": [_r(up_to[h][before[h]].mean()) if before[h].any() else 0.0 for h in range(len(E))],
                "at_first": _r((F[:, :, :3] == said[:, :, :3]).all(2)[there].mean()),
                "words_a_step": _r(A.sum(2)[there].mean()),
                "went_wrong_in": {c: int(x[-1].sum()) for c, x in zip(("who", "whom", "verb"), some)}}
    out = {x: over([i for i, g in enumerate(G) if g["kind"] == x]) for x in KINDS if any(g["kind"] == x for g in G)}
    out["later_steps"] = _r(np.mean(out["known"]["a_step_while_right"][1:]))
    out["wear"] = _r(out["known"]["a_step_while_right"][0] - out["later_steps"])
    out["by_circle"] = [{"deal": G[i]["deal"], "order": G[i]["order"], "kind": G[i]["kind"],
                         "home": int(tl.fate(G[i]["events"], log["end"][i])[2].sum()), "of": len(G[i]["events"])} for i in range(len(G))]
    return out


def again(G, log, spoken, z):
    """Every hearing worked out anew from the states as they were stored: the share that comes out the same."""
    same = n = 0
    H, made = len(G[0]["order"]), {}
    for i, g in enumerate(G):
        for h in range(H):
            q = (g["deal"], g["order"][h], g["order"][(h + 1) % H])
            if q not in made:
                made[q] = listener(z, *q)
            for w, line in WAYS.items():
                t = log[w]["said"][i][h]
                got = made[q].hear(np.stack([spoken[q[1]][tuple(x)] for x in t.tolist()]), t[:, :2], [line] * len(t))[0]
                same += int((got == log[w]["end"][i][h]).all(1).sum())
                n += len(t)
    return _r(same / n)


def words_alone(G, log, spoken, z):
    """The first step once more with the same line of doubt and the right words, and the sentence of another message."""
    ok, by = [], {}
    for i, g in enumerate(G):
        by.setdefault((g["deal"], *g["order"][:2]), []).append(i)
    for q, which in by.items():
        t = np.concatenate([log["careful"]["said"][i][0] for i in which])
        X = np.stack([spoken[q[1]][tuple(x)] for x in t.tolist()])
        p = np.roll(np.arange(len(t)), 1)
        end = listener(z, *q).hear(X[p], t[:, :2], [WAYS["careful"]] * len(t))[0]
        ok += (end[:, :3] == t[:, :3]).all(1).tolist()
    return _r(np.mean(ok))


def check() -> int:
    """Open every model once and read one sentence of nouns that are in no set."""
    import shutil
    import torch
    names, bad, total = [f[0] for f in xs.FRESH], 0, 0.0
    n = 4 * (2 * DEALS * CIRCLES * len(KINDS) * EACH * len(names) * 3 // 5 + N_CONTROL * len(names))
    for m, repo, rev, layer in (x for x in es.models() if x[0] in names):
        try:
            t0 = time.time()
            encode, read, info, close = xs.open_model(repo, rev)
            load = time.time() - t0
            a, v, b = ss.CHECK_EVENT
            try:
                for _ in (0, 1):
                    t0 = time.time()
                    h = [es.last(encode, read, x) for voice in (0, 1) for x in ss.texts(a, v, b, voice)]
                    each = (time.time() - t0) / len(h)
            finally:
                close()
            ok = bool(np.isfinite(np.stack(h)).all()) and info["layer"] == layer
            bad += not ok
            total += len(names) * load + n * each
            print(f"[{m}] {'ok' if ok else 'NOT OK'}  layer {info['layer']} (want {layer})  {1000 * each:.0f} ms a pass, "
                  f"{load:.0f} s to open", flush=True)
        except Exception as e:
            bad += 1
            print(f"[{m}] FAILED  {repo}@{rev[:8]}  {type(e).__name__}: {str(e).splitlines()[0][:300] if str(e) else ''}", flush=True)
    print(f"{len(names) - bad} of {len(names)} models open, telephone_listeners.npz {'is' if LISTENERS.exists() else 'is NOT'} here. "
          f"Projected: about {total / 60:.0f} minutes on the GPU, and about 15 on the CPU. GPU {torch.cuda.get_device_name(0)}. "
          f"Free disk {shutil.disk_usage('.').free / 2**30:.1f} GiB; the game writes about 0.2 GiB.")
    return 0 if not bad and LISTENERS.exists() else 1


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
        return check()
    t0 = time.time()
    z = {k: v for k, v in np.load(a.listeners).items()}
    about = json.loads(str(z.pop("about")))
    if about["group"] != group:
        print("run_telephone.py: those are not the listeners of this run", file=sys.stderr)
        return 2
    if a.score:
        return score(z, about, a, t0)
    if not a.out or (Path(a.out) / FILES[0]).exists() or (a.older and Path(a.out).exists()):
        print("run_telephone.py: give --out a place that does not hold a finished game", file=sys.stderr)
        return 2
    names = world(group, about["seeds"])
    if a.older:
        G, log, spoken = play(names, stored_voice, z, stored=True)
        res = {**{w: tally(G, x) for w, x in log.items()}, "words_with_another_sentence": words_alone(G, log, spoken, z)}
        rec = {"note": "the older six models only, from states read for earlier studies, run before the seal; not a receipt. A message "
                       "that has gone wrong has no stored states and is lost, so none can come home by luck",
               "smoke": True, "group": group, "seed": SEED, "arrays_sha256": _W["stamp"],
               "locked_sha256": _locked(), "seconds": round(time.time() - t0, 1), "result": res}
        Path(a.out).write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({w: {k: v for k, v in x.items() if k != "by_circle"} if w in WAYS else x for w, x in res.items()}, indent=1),
              rec["seconds"])
        return 0
    if not (REPO / PREREG).exists():
        print("run_telephone.py: there is no plan yet", file=sys.stderr)
        return 2
    say = Laptop(a.out)
    G, log, spoken = play(names, say, z)
    save(Path(a.out), names, G, log, spoken, say, a.listeners, t0)
    return 0


def save(out, names, G, log, spoken, say, listeners, t0):
    """One byte a value for every state, what was said and heard, and a record."""
    box = {f"{w}|{c}": v.astype(bool if c == "asked" else np.int16) for w, d in log.items() for c, v in d.items()}
    for m in names:
        box[f"{m}|said"] = np.array(list(spoken[m]), dtype=np.int16)
        box[f"{m}|q"], box[f"{m}|lo"], box[f"{m}|step"] = op.pack(np.stack(list(spoken[m].values())))
    np.savez_compressed(out / FILES[0], **box)
    v = {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()}
    try:
        import torch
        import transformers
        v.update(torch=torch.__version__, transformers=transformers.__version__)
    except ImportError:
        pass
    meta = {"models": say.about, "sentences_read": {m: len(spoken[m]) for m in names}, "told_sha256": _sha(out / FILES[0]),
            "listeners_sha256": _sha(listeners), "locked_sha256": _locked(), "versions": v,
            "seconds": round(time.time() - t0, 1), "gpu_seconds": round(say.seconds, 1)}
    (out / FILES[1]).write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(meta['models'])} models, {sum(meta['sentences_read'].values())} sentences, {meta['seconds']:.0f} s  -> {out}")


def score(z, about, a, t0, here=HERE, prereg=None):
    out = Path(a.out) if a.out else here / "receipt_telephone.json"
    if out.exists():
        print(f"run_telephone.py: {out} exists; a receipt is not rewritten. Pass --out.", file=sys.stderr)
        return 2
    meta = json.loads((here / FILES[1]).read_text(encoding="utf-8"))
    names = world("fresh", about["seeds"])
    G = games(names)
    with np.load(here / FILES[0]) as f:
        log = {w: {c: f[f"{w}|{c}"].astype(bool if c == "asked" else int) for c in ("said", "end", "first", "asked")} for w in WAYS}
        spoken = {m: dict(zip(map(tuple, f[f"{m}|said"].tolist()), op.unpack(f[f"{m}|q"], f[f"{m}|lo"], f[f"{m}|step"]))) for m in names}
    ctrl = {"models": len(meta["models"]), "min_cos": min(x["min_cos"] for x in meta["models"].values()),
            "same_files": int(meta["told_sha256"] == _sha(here / FILES[0]) and meta["listeners_sha256"] == _sha(a.listeners)
                              and meta["locked_sha256"] == _locked()),
            "began_as_dealt": int(all((log[w]["said"][i][0][:, :3] == g["events"]).all() for w in WAYS for i, g in enumerate(G))),
            "told_on_what_was_heard": int(all((log[w]["said"][:, 1:, :, :3] == log[w]["end"][:, :-1, :, :3]).all() for w in WAYS)),
            "heard_again_the_same": again(G, log, spoken, z)}
    ctrl["ok"] = int(ctrl["models"] == len(names) and ctrl["min_cos"] >= MIN_COS and ctrl["same_files"] and ctrl["began_as_dealt"]
                     and ctrl["told_on_what_was_heard"] and ctrl["heard_again_the_same"] >= 0.98)
    res = {"control": ctrl, **{w: tally(G, x) for w, x in log.items()}, "words_with_another_sentence": words_alone(G, log, spoken, z)}
    from styxx.prereg_ci import rescore
    rec = {"prereg": PREREG, "smoke": False, "group": "fresh", "seed": SEED, "arrays_sha256": _W["stamp"],
           "told_sha256": meta["told_sha256"], "listeners_sha256": meta["listeners_sha256"],
           "locked_sha256": _locked(), "versions": {"python": platform.python_version(), "numpy": np.__version__},
           "seconds": round(time.time() - t0, 1), "result": res}
    s = rescore((REPO / PREREG if prereg is None else prereg).read_text(encoding="utf-8"), rec)
    if s["code"] is not None:
        print(f"run_telephone.py: the plan's table does not score this run: {s['code']} {s['detail']}", file=sys.stderr)
        return 2
    rec.update(verdict=s["verdict"], gates=s["gates"], gates_sha256=s["gates_sha256"])
    out.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: {x: y for x, y in v.items() if x != "by_circle"} if k in WAYS else v for k, v in res.items()}, indent=1))
    print(f"{rec['seconds']} s  verdict: {rec['verdict']}  gates {rec['gates']}  -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
