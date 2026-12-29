"""papers/mind-instrument/telepathy-v1: the code the sealed study runs, held to what its PREREG says.

Reads committed files only. No model, tokenizer, scipy or torch is needed.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
MI = ROOT / "papers" / "mind-instrument"
TV1 = MI / "telepathy-v1"
PREREG = TV1 / "PREREG_telepathy_v1_2026_12_21.md"
PREREG_CLEAN = TV1 / "PREREG_telepathy_v1_clean_reps_2026_12_21.md"
PREREG_SEARCH = TV1 / "PREREG_telepathy_v1_search_2026_12_21.md"
PREREG_LANDMARKS = TV1 / "PREREG_telepathy_v1_landmarks_2026_12_21.md"
PREREG_VOTE = TV1 / "PREREG_telepathy_v1_vote_2026_12_21.md"
PREREG_HUB = TV1 / "PREREG_telepathy_v1_hub_2026_12_21.md"
PREREG_CLEAN_SEARCHES = TV1 / "PREREG_telepathy_v1_clean_searches_2026_12_21.md"
PREREG_FORWARD = TV1 / "PREREG_telepathy_v1_forward_2026_12_22.md"
PREREG_CONTACT = TV1 / "PREREG_telepathy_v1_contact_2026_12_22.md"
PREREG_INTERPRETER = TV1 / "PREREG_telepathy_v1_interpreter_2026_12_22.md"
PREREG_NOLIST = TV1 / "PREREG_telepathy_v1_nolist_2026_12_22.md"
PREREG_CLOUD = TV1 / "PREREG_telepathy_v1_cloud_2026_12_22.md"
PREREG_BLEND = TV1 / "PREREG_telepathy_v1_blend_2026_12_22.md"
PREREG_OWN = TV1 / "PREREG_telepathy_v1_own_2026_12_22.md"
PREREG_TUNED = TV1 / "PREREG_telepathy_v1_tuned_2026_12_22.md"
PREREG_PHRASE = TV1 / "PREREG_telepathy_v1_phrase_2026_12_25.md"
PREREG_SENTENCE = TV1 / "PREREG_telepathy_v1_sentence_2026_12_25.md"
PREREG_VOCAB = TV1 / "PREREG_telepathy_v1_vocab_2026_12_25.md"
PREREG_SIGNALS = TV1 / "PREREG_telepathy_v1_signals_2026_12_25.md"
PREREG_SWAP = TV1 / "PREREG_telepathy_v1_swap_2026_12_25.md"
PREREG_SCENES = TV1 / "PREREG_telepathy_v1_scenes_2026_12_25.md"
PREREG_UNEXPLAINED = TV1 / "PREREG_telepathy_v1_unexplained_2026_12_25.md"
PREREG_RETRY = TV1 / "PREREG_telepathy_v1_retry_2026_12_25.md"
PREREG_STRANGERS = TV1 / "PREREG_telepathy_v1_strangers_2026_12_26.md"
PREREG_ONCE = TV1 / "PREREG_telepathy_v1_once_2026_12_26.md"
PREREG_TRUST = TV1 / "PREREG_telepathy_v1_trust_2026_12_27.md"
PREREG_SURE = TV1 / "PREREG_telepathy_v1_sure_2026_12_28.md"
PREREG_ASK = TV1 / "PREREG_telepathy_v1_ask_2026_12_28.md"
PREREG_WHAT = TV1 / "PREREG_telepathy_v1_what_2026_12_28.md"
PREREG_ROOM = TV1 / "PREREG_telepathy_v1_room_2026_12_28.md"
PREREG_TELEPHONE = TV1 / "PREREG_telepathy_v1_telephone_2026_12_28.md"
PREREG_TELEPHONE_AMENDED = TV1 / "PREREG_telepathy_v1_telephone_amended_2026_12_28.md"
PREREG_NOD = TV1 / "PREREG_telepathy_v1_nod_2026_12_29.md"


def _load(name: str, path: Path):
    if str(TV1) not in sys.path:
        sys.path.insert(0, str(TV1))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lib = _load("telepathy_lib", TV1 / "telepathy_lib.py")
run = _load("telepathy_v1_run", TV1 / "run.py")
ext = _load("telepathy_v1_extract", TV1 / "extract_reps_clean.py")


def _assigned(tree: ast.Module, name: str):
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise AssertionError(f"{name} not found")


# ------------------------------------------------------------------ the assignment solver

def test_lsa_is_optimal_on_small_matrices():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 7))
        C = rng.standard_normal((n, n))
        col = lib.lsa(C)
        best = min(sum(C[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))
        assert sorted(col.tolist()) == list(range(n))
        assert abs(sum(C[i, col[i]] for i in range(n)) - best) < 1e-9


def test_lsa_matches_scipy_where_scipy_is_installed():
    lsa_scipy = pytest.importorskip("scipy.optimize").linear_sum_assignment
    rng = np.random.default_rng(1)
    for _ in range(20):
        C = rng.standard_normal((96, 96))
        assert np.array_equal(lib.lsa(C), lsa_scipy(C)[1])


def test_lsa_refuses_what_it_cannot_solve():
    with pytest.raises(ValueError):
        lib.lsa(np.zeros((3, 4)))
    with pytest.raises(ValueError):
        lib.lsa(np.array([[0.0, np.nan], [1.0, 2.0]]))


# ------------------------------------------------------------------ the readings

def test_read_scores_on_a_hand_made_matrix():
    n = 96
    S = np.zeros((n, n))
    S[np.arange(n), np.arange(n)] = 1.0          # every word decoded
    r = lib.read_scores(S)
    assert r == {"top1": 1.0, "top5": 1.0, "kind": 1.0, "within_kind": 1.0}
    # send every word to the first word of the NEXT category, but keep the right word best inside its own
    S = np.zeros((n, n))
    S[np.arange(n), np.arange(n)] = 1.0
    S[np.arange(n), ((np.arange(n) // 12 + 1) % 8) * 12] = 2.0
    r = lib.read_scores(S)
    assert r["top1"] == 0.0 and r["kind"] == 0.0 and r["within_kind"] == 1.0 and r["top5"] == 1.0
    # the right category, the wrong word in it
    S = np.zeros((n, n))
    S[np.arange(n), (np.arange(n) // 12) * 12 + (np.arange(n) + 1) % 12] = 1.0
    r = lib.read_scores(S)
    assert r["top1"] == 0.0 and r["kind"] == 1.0 and r["within_kind"] == 0.0


def test_kind_scramble_keeps_the_category_and_moves_every_word():
    rng = np.random.default_rng(2)
    for _ in range(50):
        tau = lib.kind_scramble(96, rng)
        assert sorted(tau.tolist()) == list(range(96))
        assert np.all(tau // 12 == np.arange(96) // 12)
        assert not np.any(tau == np.arange(96))
        d = lib.derangement(96, rng)
        assert sorted(d.tolist()) == list(range(96)) and not np.any(d == np.arange(96))


def test_null_p_counts_ties_against_the_result():
    assert lib.null_p(0.5, [0.1, 0.2, 0.3]) == pytest.approx(1 / 4)
    assert lib.null_p(0.2, [0.1, 0.2, 0.3]) == pytest.approx(3 / 4)
    assert lib.null_p(0.0, [0.1, 0.2, 0.3]) == 1.0


def test_the_finder_recovers_a_copy_in_a_hidden_order():
    rng = np.random.default_rng(3)
    X = np.repeat(rng.standard_normal((8, 30)), 12, 0) + 0.5 * rng.standard_normal((96, 30))
    X = X - X.mean(0)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    D = np.sqrt(np.maximum(0, ((X[:, None] - X[None]) ** 2).sum(-1)))
    perm = rng.permutation(96)
    pi = lib.translate_v0(D, D[perm][:, perm])
    assert np.array_equal(perm[pi], np.arange(96))
    # started at a given dictionary it only refines: the truth is a fixed point of an exact copy
    pi = lib.translate_v0(D, D[perm][:, perm], init=np.argsort(perm))
    assert np.array_equal(perm[pi], np.arange(96))


def test_network_consensus_on_made_up_models():
    """Exact copies in hidden orders: pairwise dictionaries are right and the consensus keeps them. With
    some pairwise dictionaries broken, the consensus restores them from the routes through other models."""
    rng = np.random.default_rng(5)
    X = np.repeat(rng.standard_normal((8, 30)), 12, 0) + 0.5 * rng.standard_normal((96, 30))
    X = X - X.mean(0)
    X = X / np.linalg.norm(X, axis=1, keepdims=True)
    D = np.sqrt(np.maximum(0, ((X[:, None] - X[None]) ** 2).sum(-1)))
    names = list("abcdef")
    order = {m: rng.permutation(96) for m in names}             # hidden position p holds true word order[m][p]
    inv = {m: np.argsort(order[m]) for m in names}
    truth = {(a, b): inv[b][order[a]] for a in names for b in names if a != b}
    pis = {k: lib.translate_v0(D[order[k[0]]][:, order[k[0]]], D[order[k[1]]][:, order[k[1]]]) for k in truth}
    assert all(np.array_equal(pis[k], truth[k]) for k in truth)
    net = lib.net_consensus(pis, names)
    assert all(np.array_equal(net[k], truth[k]) for k in truth)
    broken = dict(pis)
    for k in [("a", "b"), ("b", "a"), ("c", "d")]:
        broken[k] = lib.derangement(96, rng)[truth[k]]
    net = lib.net_consensus(broken, names)
    assert all(np.array_equal(net[k], truth[k]) for k in truth)


def test_sign_test():
    assert lib.sign_test_p(0, 0) == 1.0
    assert lib.sign_test_p(5, 5) == 1.0
    assert lib.sign_test_p(27, 13) < 0.05 < lib.sign_test_p(26, 14)
    assert lib.sign_test_p(10, 0) == pytest.approx(2 / 2 ** 10)


def test_search_recovers_a_noisy_copy_that_june_s_finder_does_not():
    """A made-up pair: one hidden clustered set, two noisy rotations, both in hidden orders."""
    tsearch = _load("telepathy_search", TV1 / "telepathy_search.py")
    r = np.random.default_rng(0)
    Z = np.repeat(r.standard_normal((8, 40)), 12, 0) + 0.6 * r.standard_normal((96, 40))
    D = []
    for _ in range(2):
        Q, _ = np.linalg.qr(r.standard_normal((40, 40)))
        X = (Z + 0.35 * r.standard_normal(Z.shape)) @ Q
        X = X - X.mean(0)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        D.append(np.sqrt(np.maximum(0, ((X[:, None] - X[None]) ** 2).sum(-1))))
    sa, sb = r.permutation(96), r.permutation(96)
    DA, DB = D[0][sa][:, sa], D[1][sb][:, sb]
    truth = np.argsort(sb)[sa]
    v0 = lib.translate_v0(DA, DB)
    out = tsearch.search(DA, DB, 0, v0=v0)
    A, B = tsearch.standardise(DA), tsearch.standardise(DB)
    assert sorted(out["pi"].tolist()) == list(range(96))
    assert (v0 == truth).mean() < 0.5 < (out["pi"] == truth).mean()
    assert out["agreement"] >= out["agreement_v0"]
    assert out["agreement"] == pytest.approx(tsearch.agreement(A, B, out["pi"]))
    groups = out["groups_a"]
    assert sorted(np.bincount(groups).tolist()) == [12] * 8


def test_told_nothing_search_on_uneven_made_up_groups():
    """Groups of uneven sizes, the search told nothing: it must beat June's finder and stay a permutation."""
    _load("telepathy_search", TV1 / "telepathy_search.py")
    lmk = _load("telepathy_landmarks", TV1 / "telepathy_landmarks.py")
    r = np.random.default_rng(0)
    sizes = [30, 20, 14, 10, 8, 6, 5, 3]
    cents = r.standard_normal((len(sizes), 40))
    Z = np.concatenate([cents[i] + 0.6 * r.standard_normal((s, 40)) for i, s in enumerate(sizes)])
    D = []
    for _ in range(2):
        Q, _ = np.linalg.qr(r.standard_normal((40, 40)))
        X = (Z + 0.35 * r.standard_normal(Z.shape)) @ Q
        X = X - X.mean(0)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        D.append(np.sqrt(np.maximum(0, ((X[:, None] - X[None]) ** 2).sum(-1))))
    sa, sb = r.permutation(96), r.permutation(96)
    DA, DB = D[0][sa][:, sa], D[1][sb][:, sb]
    truth = np.argsort(sb)[sa]
    v0 = lib.translate_v0(DA, DB)
    out = lmk.search(DA, DB, 0, v0=v0, ks=(6, 8))
    assert sorted(out["pi"].tolist()) == list(range(96))
    assert (out["pi"] == truth).mean() > max(0.5, (v0 == truth).mean())
    assert out["agreement"] >= out["agreement_june"]
    lab = lmk.kmeans_groups(DA, 8, np.random.default_rng(1))
    assert sorted(set(lab.tolist())) == list(range(8))
    M = lmk.group_tables(DA, lab, 8)
    assert M.shape == (8, 8) and np.allclose(M, M.T)


def _vote_network(m=6, n=24, seed=0):
    """True dictionaries between m made-up models, each in its own private order."""
    r = np.random.default_rng(seed)
    names = [f"m{i}" for i in range(m)]
    orders = {a: r.permutation(n) for a in names}               # orders[a][p]: the true word at position p
    inv = {a: np.argsort(o) for a, o in orders.items()}
    P = {(a, b): inv[b][orders[a]] for a in names for b in names if a != b}
    return names, orders, P


def test_vote_keeps_a_consistent_network_and_repairs_one_wrong_dictionary():
    tvote = _load("telepathy_vote", TV1 / "telepathy_vote.py")
    names, orders, P = _vote_network()
    n = 24
    V = tvote.vote(P, names, n)
    for k in P:
        assert np.array_equal(V[k][0], P[k]) and np.all(V[k][1] == 1.0) and V[k][2] == 2 + 2 * 4
    bad = dict(P)
    truth = P[("m0", "m1")]
    wrong = truth.copy()
    wrong[[0, 1, 2]] = truth[[1, 2, 0]]                         # three anchors paired wrongly, one pair only
    bad[("m0", "m1")] = wrong
    V = tvote.vote(bad, names, n)
    pi, share, _ = V[("m0", "m1")]
    assert np.array_equal(pi, truth)                            # the network outvotes the pair
    assert np.all(share[[0, 1, 2]] < 1.0) and np.all(share[3:] == 1.0)
    one = tvote.vote(bad, names, n, pairs=[("m2", "m3")], hops=lambda a, b: ["m4"])
    assert list(one) == [("m2", "m3")] and one[("m2", "m3")][2] == 4


def test_vote_private_orders_round_trip_and_readings():
    tvote = _load("telepathy_vote", TV1 / "telepathy_vote.py")
    r = np.random.default_rng(1)
    names = ["a", "b", "c"]
    n = 12
    P = {(x, y): r.permutation(n) for x in names for y in names if x != y}
    orders = {m: r.permutation(n) for m in names}
    H = tvote.hide(P, orders)
    for (x, y), pi in H.items():
        assert np.array_equal(tvote.unhide(pi, x, y, orders), P[(x, y)])
    assert tvote.auc([3, 4], [1, 2]) == 1.0 and tvote.auc([1, 2], [1, 2]) == 0.5
    assert tvote.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert tvote.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    msg, prof = r.standard_normal((5, n)), r.standard_normal((5, n))
    keep = np.zeros(n, dtype=bool)
    keep[:6] = True
    pi = r.permutation(n)
    want = lib.decode_scores(msg[:, :6], prof[:, pi[:6]], np.arange(6))
    assert np.allclose(tvote.decode_subset(msg, prof, pi, keep), want)


def test_hub_consensus_routes_and_a_join():
    _load("telepathy_search", TV1 / "telepathy_search.py")
    _load("telepathy_landmarks", TV1 / "telepathy_landmarks.py")
    hub = _load("telepathy_hub", TV1 / "telepathy_hub.py")
    r = np.random.default_rng(2)
    n = 96
    cents = r.standard_normal((8, 40))
    Z = np.repeat(cents, 12, 0) + 0.6 * r.standard_normal((n, 40))

    def dist(noise):
        Q, _ = np.linalg.qr(r.standard_normal((40, 40)))
        X = (Z + noise * r.standard_normal(Z.shape)) @ Q
        X = X - X.mean(0)
        X = X / np.linalg.norm(X, axis=1, keepdims=True)
        return np.sqrt(np.maximum(0, 2 - 2 * X @ X.T)) * (1 - np.eye(n))
    Ds = {"a": dist(0.2), "b": dist(0.2), "c": dist(0.2)}
    S = hub.scale(Ds["a"])
    assert S.sum() / (n * (n - 1)) == pytest.approx(1.0)
    ident = np.arange(n)
    orders = {m: r.permutation(n) for m in Ds}                  # a member's own order: position -> true word
    own = {m: D[o][:, o] for (m, D), o in zip(Ds.items(), orders.values())}
    joins = {m: orders[m] for m in Ds}                          # true dictionaries into the hub's (true) order
    C = hub.consensus(own, joins)
    assert np.allclose(C, sum(hub.scale(D) for D in Ds.values()) / 3)
    assert np.allclose(hub.consensus(own, joins, leave_out="c"), (hub.scale(Ds["a"]) + hub.scale(Ds["b"])) / 2)
    rt = hub.route(joins, "a", "b")                             # a's position -> b's position, same word
    assert np.array_equal(orders["b"][rt], orders["a"])
    f = hub.join(own["c"], hub.consensus(own, joins, leave_out="c"), [5])
    assert sorted(f.tolist()) == list(range(n))
    assert (f == orders["c"]).mean() > 0.8                      # a low-noise newcomer finds the hub
    assert (hub.join(Ds["a"], hub.scale(Ds["a"]), [6]) == ident).mean() >= 0.99


# ------------------------------------------------------------------ the ports are June's apparatus

def test_june_receipt_is_rederived_row_for_row():
    """G_recon of the PREREG: all 90 rows of telepathy_v0_result.json from the committed arrays."""
    z = np.load(MI / "telepathy_reps.npz")
    pre = {m: lib.profiles(z[m]) for m in run.MINDS}
    rec = run.reconcile(pre, run.v0_dictionaries(pre))
    assert rec["rows"] == 90 and rec["rows_equal"] == 90 and rec["ok"] == 1, rec["differing_rows"]


def test_copied_lists_match_their_sources():
    v0 = ast.parse((MI / "run_telepathy_v0.py").read_text(encoding="utf-8"))
    gav = ast.parse((MI / "run_gavagai_v0.py").read_text(encoding="utf-8"))
    probes = _assigned(v0, "_PROBES")
    minds = _assigned(v0, "MINDS")
    assert [w for ws in probes.values() for w in ws] == ext.PROBES
    assert list(probes) == run.PROBE_KINDS
    assert all(len(ws) == 12 for ws in probes.values())
    assert [tuple(m) for m in minds] == ext.MINDS
    assert [m[0] for m in minds] == run.MINDS
    assert _assigned(gav, "FAMILY") == run.FAMILY
    sys.path.insert(0, str(ROOT))
    from styxx import mind
    assert list(mind.TEMPLATES) == ext.TEMPLATES and ext.TEMPLATES[0] == "{w}"
    assert mind.BATTERY[:len(ext.BATTERY)] == ext.BATTERY
    cats = mind.BATTERY_CATEGORY
    assert len(mind.BATTERY) == 96 and all(len(set(cats[i:i + 12])) == 1 for i in range(0, 96, 12))
    assert ext.words() == list(mind.BATTERY) + ext.PROBES


# ------------------------------------------------------------------ the extractor's array functions

def test_combine_and_control_on_made_up_states():
    rng = np.random.default_rng(4)
    states = rng.standard_normal((192, 8, 16)).astype(np.float32)
    states /= np.linalg.norm(states, axis=2, keepdims=True)
    reps8, reps7 = ext.combine(states)
    assert np.allclose(reps8, states.mean(1)) and np.allclose(reps7, states[:, 1:].mean(1))
    assert ext.control(reps8, reps8.copy())["ok"] is True
    c = ext.control(reps8, rng.standard_normal(reps8.shape))
    assert c["ok"] is False and c["rows_below_bar"] > 0
    with pytest.raises(ValueError):
        ext.combine(states[:, :7])


# ------------------------------------------------------------------ the seal and the receipt

def _locked(prereg: Path) -> dict:
    out = {}
    for line in prereg.read_text(encoding="utf-8").splitlines():
        if line.startswith("- `") and line.rstrip().endswith("`") and line.count("`") == 4:
            _, name, _, sha, _ = line.split("`")
            out[name] = sha
    return out


@pytest.mark.parametrize("prereg,files", [(PREREG, ["telepathy_lib.py", "run.py"]),
                                          (PREREG_CLEAN, ["extract_reps_clean.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_SEARCH, ["telepathy_search.py", "run_search.py",
                                                           "telepathy_lib.py", "run.py"]),
                                          (PREREG_LANDMARKS, ["telepathy_landmarks.py", "run_landmarks.py",
                                                              "telepathy_search.py", "telepathy_lib.py",
                                                              "run.py"]),
                                          (PREREG_VOTE, ["telepathy_vote.py", "run_vote.py",
                                                         "telepathy_landmarks.py", "run_landmarks.py",
                                                         "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_HUB, ["telepathy_hub.py", "run_hub.py", "telepathy_vote.py",
                                                        "run_vote.py", "telepathy_landmarks.py", "run_landmarks.py",
                                                        "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_CLEAN_SEARCHES, ["run_clean_searches.py", "telepathy_vote.py",
                                                                   "run_vote.py", "telepathy_landmarks.py",
                                                                   "run_landmarks.py", "telepathy_search.py",
                                                                   "run_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_FORWARD, ["run_forward.py", "extract_reps_fresh.py",
                                                            "fresh_words.py", "extract_reps_clean.py",
                                                            "telepathy_vote.py", "run_vote.py",
                                                            "telepathy_landmarks.py", "run_landmarks.py",
                                                            "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_CONTACT, ["run_contact.py", "telepathy_landmarks.py",
                                                            "run_landmarks.py", "telepathy_search.py",
                                                            "telepathy_lib.py", "run.py"]),
                                          (PREREG_INTERPRETER, ["run_interpreter.py", "telepathy_landmarks.py",
                                                                "run_landmarks.py", "telepathy_search.py",
                                                                "telepathy_lib.py", "run.py"]),
                                          (PREREG_NOLIST, ["run_nolist.py", "run_interpreter.py", "run_forward.py",
                                                           "telepathy_landmarks.py", "run_landmarks.py",
                                                           "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_CLOUD, ["run_cloud.py", "telepathy_cloud.py", "run_nolist.py",
                                                          "run_forward.py", "telepathy_landmarks.py", "run_landmarks.py",
                                                          "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_BLEND, ["run_blend.py", "run_nolist.py", "run_interpreter.py",
                                                          "run_forward.py", "telepathy_landmarks.py", "run_landmarks.py",
                                                          "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_OWN, ["run_own.py", "own_pairs.py", "extract_pairs_own.py",
                                                        "extract_reps_clean.py", "fresh_words.py", "run_blend.py",
                                                        "run_nolist.py", "run_interpreter.py", "run_forward.py",
                                                        "telepathy_landmarks.py", "run_landmarks.py",
                                                        "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_TUNED, ["run_tuned.py", "telepathy_tuned.py", "run_blend.py",
                                                          "run_nolist.py", "run_interpreter.py", "run_forward.py",
                                                          "telepathy_landmarks.py", "run_landmarks.py",
                                                          "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_PHRASE, ["run_phrase.py", "telepathy_phrase.py", "run_own.py",
                                                           "own_pairs.py", "fresh_words.py", "run_blend.py",
                                                           "run_nolist.py", "run_interpreter.py", "run_forward.py",
                                                           "telepathy_landmarks.py", "run_landmarks.py",
                                                           "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_SENTENCE, ["run_sentence.py", "telepathy_sentence.py",
                                                             "telepathy_phrase.py", "sentence_set.py",
                                                             "extract_sentences.py", "extract_pairs_own.py",
                                                             "extract_reps_clean.py", "own_pairs.py", "fresh_words.py",
                                                             "run_blend.py", "run_nolist.py", "run_interpreter.py",
                                                             "run_forward.py", "telepathy_landmarks.py",
                                                             "run_landmarks.py", "telepathy_search.py",
                                                             "telepathy_lib.py", "run.py"]),
                                          (PREREG_VOCAB, ["run_vocab.py", "telepathy_vocab.py", "vocab_set.py",
                                                          "extract_vocab.py", "telepathy_phrase.py",
                                                          "run_sentence.py", "telepathy_sentence.py",
                                                          "sentence_set.py", "extract_sentences.py",
                                                          "extract_pairs_own.py", "extract_reps_clean.py",
                                                          "own_pairs.py", "fresh_words.py", "run_blend.py",
                                                          "run_nolist.py", "run_interpreter.py", "run_forward.py",
                                                          "telepathy_landmarks.py", "run_landmarks.py",
                                                          "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_SIGNALS, ["run_signals.py", "telepathy_signals.py", "run_sentence.py",
                                                            "telepathy_sentence.py", "telepathy_phrase.py",
                                                            "sentence_set.py", "extract_sentences.py",
                                                            "extract_pairs_own.py", "extract_reps_clean.py",
                                                            "own_pairs.py", "fresh_words.py", "run_blend.py",
                                                            "run_nolist.py", "run_interpreter.py", "run_forward.py",
                                                            "telepathy_landmarks.py", "run_landmarks.py",
                                                            "telepathy_search.py", "telepathy_lib.py", "run.py"]),
                                          (PREREG_SWAP, ["run_swap.py", "telepathy_swap.py", "run_vocab.py",
                                                         "telepathy_vocab.py", "vocab_set.py", "extract_vocab.py",
                                                         "telepathy_phrase.py", "run_sentence.py",
                                                         "telepathy_sentence.py", "sentence_set.py",
                                                         "extract_sentences.py", "extract_pairs_own.py",
                                                         "extract_reps_clean.py", "own_pairs.py", "fresh_words.py",
                                                         "run_blend.py", "run_nolist.py", "run_interpreter.py",
                                                         "run_forward.py", "telepathy_landmarks.py",
                                                         "run_landmarks.py", "telepathy_search.py", "telepathy_lib.py",
                                                         "run.py"]),
                                          (PREREG_SCENES, ["run_scenes.py", "telepathy_scene.py", "scene_set.py",
                                                           "extract_scenes.py", "run_swap.py", "telepathy_swap.py",
                                                           "run_vocab.py", "telepathy_vocab.py", "vocab_set.py",
                                                           "extract_vocab.py", "telepathy_phrase.py", "run_sentence.py",
                                                           "telepathy_sentence.py", "sentence_set.py",
                                                           "extract_sentences.py", "extract_pairs_own.py",
                                                           "extract_reps_clean.py", "own_pairs.py", "fresh_words.py",
                                                           "run_blend.py", "run_nolist.py", "run_interpreter.py",
                                                           "run_forward.py", "telepathy_landmarks.py",
                                                           "run_landmarks.py", "telepathy_search.py", "telepathy_lib.py",
                                                           "run.py"]),
                                          (PREREG_TRUST, ["run_trust.py", "telepathy_trust.py", "run_once.py",
                                                          "telepathy_once.py", "run_strangers.py",
                                                          "telepathy_strangers.py", "run_retry.py",
                                                          "telepathy_retry.py", "run_unexplained.py",
                                                          "telepathy_unexplained.py", "run_scenes.py",
                                                          "telepathy_scene.py", "scene_set.py", "extract_scenes.py",
                                                          "run_swap.py", "telepathy_swap.py", "run_vocab.py",
                                                          "telepathy_vocab.py", "vocab_set.py", "extract_vocab.py",
                                                          "telepathy_phrase.py", "run_sentence.py",
                                                          "telepathy_sentence.py", "sentence_set.py",
                                                          "extract_sentences.py", "extract_pairs_own.py",
                                                          "extract_reps_clean.py", "own_pairs.py", "fresh_words.py",
                                                          "run_blend.py", "run_nolist.py", "run_interpreter.py",
                                                          "run_forward.py", "telepathy_landmarks.py",
                                                          "run_landmarks.py", "telepathy_search.py",
                                                          "telepathy_lib.py", "run.py"]),
                                          (PREREG_ONCE, ["run_once.py", "telepathy_once.py", "run_strangers.py",
                                                         "telepathy_strangers.py", "run_retry.py",
                                                         "telepathy_retry.py", "run_unexplained.py",
                                                         "telepathy_unexplained.py", "run_scenes.py",
                                                         "telepathy_scene.py", "scene_set.py", "extract_scenes.py",
                                                         "run_swap.py", "telepathy_swap.py", "run_vocab.py",
                                                         "telepathy_vocab.py", "vocab_set.py", "extract_vocab.py",
                                                         "telepathy_phrase.py", "run_sentence.py",
                                                         "telepathy_sentence.py", "sentence_set.py",
                                                         "extract_sentences.py", "extract_pairs_own.py",
                                                         "extract_reps_clean.py", "own_pairs.py", "fresh_words.py",
                                                         "run_blend.py", "run_nolist.py", "run_interpreter.py",
                                                         "run_forward.py", "telepathy_landmarks.py",
                                                         "run_landmarks.py", "telepathy_search.py",
                                                         "telepathy_lib.py", "run.py"]),
                                          (PREREG_STRANGERS, ["run_strangers.py", "telepathy_strangers.py",
                                                              "run_retry.py", "telepathy_retry.py",
                                                              "run_unexplained.py", "telepathy_unexplained.py",
                                                              "run_scenes.py", "telepathy_scene.py", "scene_set.py",
                                                              "extract_scenes.py", "run_swap.py",
                                                              "telepathy_swap.py", "run_vocab.py",
                                                              "telepathy_vocab.py", "vocab_set.py",
                                                              "extract_vocab.py", "telepathy_phrase.py",
                                                              "run_sentence.py", "telepathy_sentence.py",
                                                              "sentence_set.py", "extract_sentences.py",
                                                              "extract_pairs_own.py", "extract_reps_clean.py",
                                                              "own_pairs.py", "fresh_words.py", "run_blend.py",
                                                              "run_nolist.py", "run_interpreter.py",
                                                              "run_forward.py", "telepathy_landmarks.py",
                                                              "run_landmarks.py", "telepathy_search.py",
                                                              "telepathy_lib.py", "run.py"]),
                                          (PREREG_RETRY, ["run_retry.py", "telepathy_retry.py", "run_unexplained.py",
                                                          "telepathy_unexplained.py", "run_scenes.py",
                                                          "telepathy_scene.py", "scene_set.py", "extract_scenes.py",
                                                          "run_swap.py", "telepathy_swap.py", "run_vocab.py",
                                                          "telepathy_vocab.py", "vocab_set.py", "extract_vocab.py",
                                                          "telepathy_phrase.py", "run_sentence.py",
                                                          "telepathy_sentence.py", "sentence_set.py",
                                                          "extract_sentences.py", "extract_pairs_own.py",
                                                          "extract_reps_clean.py", "own_pairs.py", "fresh_words.py",
                                                          "run_blend.py", "run_nolist.py", "run_interpreter.py",
                                                          "run_forward.py", "telepathy_landmarks.py",
                                                          "run_landmarks.py", "telepathy_search.py",
                                                          "telepathy_lib.py", "run.py"]),
                                          (PREREG_UNEXPLAINED, ["run_unexplained.py", "telepathy_unexplained.py",
                                                                "run_scenes.py", "telepathy_scene.py", "scene_set.py",
                                                                "extract_scenes.py", "run_swap.py", "telepathy_swap.py",
                                                                "run_vocab.py", "telepathy_vocab.py", "vocab_set.py",
                                                                "extract_vocab.py", "telepathy_phrase.py",
                                                                "run_sentence.py", "telepathy_sentence.py",
                                                                "sentence_set.py", "extract_sentences.py",
                                                                "extract_pairs_own.py", "extract_reps_clean.py",
                                                                "own_pairs.py", "fresh_words.py", "run_blend.py",
                                                                "run_nolist.py", "run_interpreter.py", "run_forward.py",
                                                                "telepathy_landmarks.py", "run_landmarks.py",
                                                                "telepathy_search.py", "telepathy_lib.py", "run.py"])])
def test_locked_files_are_the_sealed_bytes(prereg, files):
    locked = _locked(prereg)
    assert sorted(locked) == sorted(files)
    for name in files:
        data = (TV1 / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(data).hexdigest() == locked[name], name


def test_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt.json"
    if not receipt.exists():
        pytest.skip("the sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["result"]["recon"]["ok"] == 1 and rec["result"]["pipe"]["ok"] == 1
    assert rec["lib_sha256"] == _locked(PREREG)["telepathy_lib.py"]
    assert rec["runner_sha256"] == _locked(PREREG)["run.py"]
    assert rec["reps"]["sha256"] == hashlib.sha256((MI / "telepathy_reps.npz").read_bytes()).hexdigest()
    assert len(rec["result"]["pairs"]) == 90 and rec["result"]["I1"]["n_pairs"] == 80


def test_search_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_search.json"
    if not receipt.exists():
        pytest.skip("the search's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_SEARCH.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["result"]["recon"]["ok"] == 1 and rec["result"]["pipe"]["ok"] == 1
    assert rec["locked_sha256"] == _locked(PREREG_SEARCH)
    v0 = json.loads((TV1 / "receipt.json").read_text(encoding="utf-8"))
    assert rec["result"]["S"]["v0_top1"] == pytest.approx(v0["result"]["T1"]["top1"], abs=1e-4)
    assert len(rec["result"]["pairs"]) == 90 and rec["result"]["S"]["n_pairs"] == 80


def test_landmarks_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_landmarks.json"
    if not receipt.exists():
        pytest.skip("the told-nothing search's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_LANDMARKS.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["result"]["recon"]["ok"] == 1 and rec["result"]["pipe"]["ok"] == 1
    assert rec["locked_sha256"] == _locked(PREREG_LANDMARKS)
    assert rec["result"]["J"]["n_pairs"] == 80 and rec["result"]["A"]["n_pairs"] == 16
    assert rec["result"]["A"]["n_anchors"] == 392 and rec["result"]["A"]["n_probes"] == 70
    v0 = json.loads((TV1 / "receipt.json").read_text(encoding="utf-8"))
    assert rec["result"]["J"]["june_top1"] == pytest.approx(v0["result"]["T1"]["top1"], abs=1e-4)


def test_vote_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_vote.json"
    if not receipt.exists():
        pytest.skip("the network vote's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_VOTE.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["result"]["recon"]["ok"] == 1 and rec["result"]["recon"]["rows"] == 110
    assert rec["locked_sha256"] == _locked(PREREG_VOTE)
    assert rec["result"]["J"]["n_pairs"] == 80 and rec["result"]["A"]["n_pairs"] == 16
    lm = json.loads((TV1 / "receipt_landmarks.json").read_text(encoding="utf-8"))
    assert rec["result"]["J"]["search_top1"] == pytest.approx(lm["result"]["J"]["top1"], abs=1e-4)
    assert rec["result"]["A"]["search_top1"] == pytest.approx(lm["result"]["A"]["top1"], abs=1e-4)
    assert rec["result"]["J"]["impostor_pairs"] == 180



def test_hub_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_hub.json"
    if not receipt.exists():
        pytest.skip("the hub's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_HUB.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["result"]["recon"]["ok"] == 1 and rec["result"]["recon"]["rows"] == 110
    assert rec["locked_sha256"] == _locked(PREREG_HUB)
    assert rec["result"]["J"]["n_newcomers"] == 10 and rec["result"]["J"]["n_routes"] == 160
    assert rec["result"]["A"]["n_newcomers"] == 5 and rec["result"]["A"]["n_routes"] == 32
    lm = json.loads((TV1 / "receipt_landmarks.json").read_text(encoding="utf-8"))
    assert rec["result"]["J"]["pairwise_top1"] == pytest.approx(lm["result"]["J"]["top1"], abs=1e-4)
    assert rec["result"]["A"]["pairwise_top1"] == pytest.approx(lm["result"]["A"]["top1"], abs=1e-4)


def test_clean_reps_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_clean_reps.json"
    if not receipt.exists():
        pytest.skip("the clean re-extraction's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_CLEAN.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["result"]["recon"]["ok"] == 1 and rec["result"]["pipe"]["ok"] == 1
    assert rec["lib_sha256"] == _locked(PREREG_CLEAN)["telepathy_lib.py"]
    assert rec["runner_sha256"] == _locked(PREREG_CLEAN)["run.py"]
    assert rec["reps"]["sha256"] == hashlib.sha256((TV1 / "reps_clean.npz").read_bytes()).hexdigest()
    assert len(rec["result"]["pairs"]) == 90 and rec["result"]["I1"]["n_pairs"] == 80


def test_clean_reps_receipt_rows_are_rederived_from_the_committed_arrays():
    receipt, arrays = TV1 / "receipt_clean_reps.json", TV1 / "reps_clean.npz"
    if not (receipt.exists() and arrays.exists()):
        pytest.skip("the clean re-extraction's sealed run has not been committed yet")
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    z = np.load(arrays)
    pre = {m: lib.profiles(z[m]) for m in run.MINDS}
    v0 = run.v0_dictionaries(pre)
    ident = np.arange(lib.NB)
    want = {(r["a"], r["b"]): r for r in rec["result"]["pairs"]}
    assert sorted(want) == sorted(v0)
    for (x, y), pi in v0.items():
        got = lib.read_scores(lib.decode_scores(pre[x][1], pre[y][1], pi))
        orc = lib.read_scores(lib.decode_scores(pre[x][1], pre[y][1], ident))
        assert round(got["top1"], 4) == pytest.approx(want[(x, y)]["top1"], abs=1e-9), (x, y)
        assert round(float((pi == ident).mean()), 4) == pytest.approx(want[(x, y)]["dict_acc"], abs=1e-9), (x, y)
        assert round(orc["top1"], 4) == pytest.approx(want[(x, y)]["oracle_top1"], abs=1e-9), (x, y)


def test_clean_searches_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_clean_searches.json"
    if not receipt.exists():
        pytest.skip("the clean-array searches' sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_CLEAN_SEARCHES.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    res = rec["result"]
    assert rec["smoke"] is False and res["recon"]["rows"] == 90 and res["recon"]["rows_equal"] == 90
    assert rec["locked_sha256"] == _locked(PREREG_CLEAN_SEARCHES)
    assert rec["arrays_sha256"] == hashlib.sha256((TV1 / "reps_clean.npz").read_bytes()).hexdigest()
    clean = json.loads((TV1 / "receipt_clean_reps.json").read_text(encoding="utf-8"))
    assert rec["arrays_sha256"] == clean["reps"]["sha256"]
    assert res["told"]["n_pairs"] == 80 and res["nothing"]["n_pairs"] == 80
    assert res["told"]["june_finder_top1"] == pytest.approx(clean["result"]["T1"]["top1"], abs=1e-4)
    assert res["told"]["true_dictionary_top1"] == pytest.approx(clean["result"]["T1"]["oracle_top1"], abs=1e-4)
    assert res["nothing"]["june_finder_top1"] == pytest.approx(clean["result"]["T1"]["top1"], abs=1e-4)
    assert len(res["pairs"]) == 90 and len(res["told_pairs"]) == 90 and len(res["impostor_pairs"]) == 180
    assert res["vote"]["impostor_pairs"] == 180 and res["vote"]["real_pairs"] == 80


# ------------------------------------------------------------------ the forward test


def test_fresh_word_sets_are_new_disjoint_and_built_by_rule():
    fw = _load("fresh_words", TV1 / "fresh_words.py")
    sets = fw.word_sets()
    assert [len(sets[s]) for s in ("J", "N", "R")] == [192, 192, 192]
    assert all(len(set(v)) == 192 for v in sets.values())
    june, august = set(sets["J"]), set(fw.august_bank())
    assert len(fw.KINDS) == 16 and all(len(v) == 12 for v in fw.KINDS.values())
    words, a_kinds, p_kinds = fw.new_kinds()
    assert sorted(a_kinds + p_kinds) == sorted(fw.KINDS) and len(a_kinds) == len(p_kinds) == 8
    assert words[:12] == fw.KINDS[a_kinds[0]] and words[96:108] == fw.KINDS[p_kinds[0]]
    assert not set(words) & june and not set(words) & august
    drawn = fw.drawn()
    assert drawn == fw.derive_drawn()                           # the literal list is the rule's output
    pool = json.loads(fw.POOL.read_text(encoding="utf-8"))
    assert set(drawn) <= set(pool["eligible"]["words"])
    assert not set(drawn) & (june | august | set(words) | set(pool["battery"]["words"]))
    plan = PREREG_FORWARD.read_text(encoding="utf-8")
    for s in ("J", "N", "R"):                                   # the plan names the lists it was sealed on
        assert f"{s} `{fw.sha(sets[s])[:12]}" in plan


def _made_up_extract(fail=()):
    """A stand-in for the locked model loop: (words, 8 templates, d) unit states that depend on the word
    and the repository, the bare-word template unlike the other seven."""
    def fn(repo, words, trust_remote_code):
        assert trust_remote_code is False
        if repo in fail:
            raise OSError(f"{repo} is not a local folder and is not a valid model identifier\nmore")
        d = 24 + len(repo) % 5
        out = []
        for w in words:
            r = np.random.default_rng([int.from_bytes(hashlib.sha256((repo + w).encode()).digest()[:4], "big")])
            base = r.standard_normal(d)
            rows = np.stack([base + 0.05 * r.standard_normal(d) for _ in range(8)])
            rows[0] = r.standard_normal(d)
            out.append(rows / np.linalg.norm(rows, axis=1, keepdims=True))
        return np.stack(out).astype(np.float32), {"repo": repo, "revision": "x", "layer": 3, "n_layers": 5,
                                                  "one_token_inputs_templates_1_to_7": 0,
                                                  "start_token_on_every_input": False}
    return fn


def test_fresh_extraction_keeps_what_the_scoring_reads_and_records_a_model_that_fails():
    _load("fresh_words", TV1 / "fresh_words.py")
    _load("extract_reps_clean", TV1 / "extract_reps_clean.py")
    xf = _load("extract_reps_fresh", TV1 / "extract_reps_fresh.py")
    assert [n for n, _ in xf.OLD] == run.MINDS and len(xf.NEW) == 6
    assert len(set(xf.NEW_FAMILY.values())) == 6 and not set(xf.NEW_FAMILY.values()) & set(run.FAMILY.values())
    fake = _made_up_extract()
    june = xf.fw.word_sets()["J"]
    clean = {n: ext.combine(fake(repo, june, False)[0])[1] for n, repo in xf.OLD}
    bad_repo = xf.NEW[4][1]
    arrays, meta = xf.build(_made_up_extract(fail=(bad_repo,)), clean)
    assert meta["control_ok"] is True and meta["old_loaded"] == run.MINDS
    assert meta["new_loaded"] == [n for n, r, _ in xf.NEW if r != bad_repo]
    assert list(meta["failed"]) == [xf.NEW[4][0]] and meta["failed"][xf.NEW[4][0]].startswith("OSError: ")
    assert "\n" not in meta["failed"][xf.NEW[4][0]]
    for n in run.MINDS:
        assert arrays[f"P|J|{n}"].shape == (2, 96, 96) and f"J|{n}" not in arrays
        assert np.allclose(arrays[f"P|J|{n}"], np.stack(lib.profiles(clean[n].astype(np.float32))), atol=1e-5)
        assert meta["models"][n]["control_against_clean_array"]["min_cos"] == pytest.approx(1.0, abs=1e-6)
    for n in meta["new_loaded"]:
        assert arrays[f"J|{n}"].dtype == np.float16 and arrays[f"J|{n}"].shape[0] == 192
        assert meta["models"][n]["family"] == xf.NEW_FAMILY[n]
    assert all(arrays[f"{s}|{n}"].shape[0] == 192 for s in ("N", "R") for n in run.MINDS + meta["new_loaded"])
    assert not any(k.endswith(xf.NEW[4][0]) for k in arrays)
    # an old model whose June rows are not the clean run's fails the control
    wrong = dict(clean)
    wrong[run.MINDS[0]] = clean[run.MINDS[1]][:, :clean[run.MINDS[0]].shape[1]]
    if wrong[run.MINDS[0]].shape == clean[run.MINDS[0]].shape:
        _, meta2 = xf.build(fake, wrong, only=[run.MINDS[0]])
        assert meta2["control_ok"] is False


def test_forward_runner_cells_cache_and_hidden_search():
    for name in ("fresh_words", "extract_reps_clean", "extract_reps_fresh", "telepathy_search",
                 "telepathy_landmarks", "telepathy_vote"):
        _load(name, TV1 / f"{name}.py")
    rf = _load("run_forward", TV1 / "run_forward.py")
    assert rf.LINE == pytest.approx((0.768519 + 0.385417) / 2, abs=5e-4)      # set from the clean run
    clean = json.loads((TV1 / "receipt_clean_searches.json").read_text(encoding="utf-8"))["result"]["vote"]
    assert clean["real_share_min"] == 0.768519 and clean["impostor_share_max"] == 0.385417
    assert rf.FAMILY["mamba-790m"] == "mamba" and len(set(rf.FAMILY[m] for m in rf.NEW_ALL)) == 6
    rows = [{"xfam": True, "search_top1": 0.5, "oracle_top1": 1.0, "search_dict_acc": 1.0, "vote_top1": 0.75,
             "vote_dict_acc": 1.0, "mean_share": 0.9, "n_certified": 48, "n_certified_right": 48},
            {"xfam": True, "search_top1": 1.0, "oracle_top1": 1.0, "search_dict_acc": 0.5, "vote_top1": 1.0,
             "vote_dict_acc": 0.5, "mean_share": 0.5, "n_certified": 96, "n_certified_right": 72},
            {"xfam": False, "search_top1": 0.0, "oracle_top1": 0.0, "search_dict_acc": 0.0, "vote_top1": 0.0,
             "vote_dict_acc": 0.0, "mean_share": 0.0, "n_certified": 0, "n_certified_right": 0}]
    c = rf._cell(rows)
    assert c["n_pairs"] == 2 and c["top1"] == 0.75 and c["top1_over_true_dictionary"] == 0.75
    assert c["top1_gain_vote"] == 0.125 and c["cert_coverage"] == 0.75 and c["cert_precision"] == pytest.approx(120 / 144, abs=1e-6)
    assert rf._cell([rows[2]]) == {"n_pairs": 0}

    class OnePool:
        calls = 0

        def map(self, fn, jobs, chunksize=1):
            OnePool.calls += 1
            return [fn(j) for j in jobs]
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        jobs = [[1, 2], [3, 4]]
        first = rf._phase(OnePool(), d, "b", lambda j: np.array(j) * 2, jobs, "x")
        again = rf._phase(OnePool(), d, "b", lambda j: np.array(j) * 2, jobs, "x")
        other = rf._phase(OnePool(), d, "b", lambda j: np.array(j) * 3, [[1, 2], [5, 6]], "x")
        arrays = rf._phase(OnePool(), d, "b", lambda j: np.array(j) * 5, [[1, 2], [5, 6]], "y")
    assert OnePool.calls == 3                                   # only the second call was read back
    assert np.array_equal(arrays[0], [5, 10])                   # other arrays, so not read back
    assert np.array_equal(np.stack(first), np.stack(again)) and np.array_equal(other[1], [15, 18])
    # one hidden search between a model and a noisy copy of itself, on the made-up world
    reps, names = rf.smoke_world()
    assert len(names) == 8 and sum(m in rf.NEW_ALL for m in names) == 3
    a, b = names[0], names[2]
    pi = rf._hidden(lib.profiles(reps["J"][a])[0], lib.profiles(reps["J"][b])[0], [rf.SEED, 1, 0], True)
    assert sorted(pi) == list(range(96)) and (pi == np.arange(96)).mean() >= 0.5


def test_forward_runner_reads_an_extraction_and_refuses_a_short_or_altered_one(tmp_path, monkeypatch):
    for name in ("fresh_words", "extract_reps_clean", "telepathy_search", "telepathy_landmarks",
                 "telepathy_vote"):
        _load(name, TV1 / f"{name}.py")
    xf = _load("extract_reps_fresh", TV1 / "extract_reps_fresh.py")
    rf = _load("run_forward", TV1 / "run_forward.py")
    fake = _made_up_extract()
    june = xf.fw.word_sets()["J"]
    clean = {n: ext.combine(fake(repo, june, False)[0])[1].astype(np.float32) for n, repo in xf.OLD}
    np.savez(tmp_path / "clean.npz", **clean)

    def put(arrays, meta):
        np.savez(tmp_path / "fresh.npz", **arrays)
        (tmp_path / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    monkeypatch.setattr(rf, "FRESH", tmp_path / "fresh.npz")
    monkeypatch.setattr(rf, "FRESH_META", tmp_path / "meta.json")
    monkeypatch.setattr(rf, "CLEAN", tmp_path / "clean.npz")

    arrays, meta = xf.build(_made_up_extract(fail=(xf.NEW[4][1],)), clean)      # five of six new models load
    put(arrays, meta)
    reps, names, control = rf.load()
    assert control["inputs_ok"] == 1 and control["n_new_models"] == 5
    assert control["new_models_failed"] == [xf.NEW[4][0]]
    assert names == run.MINDS + [n for n, _, _ in xf.NEW if n != xf.NEW[4][0]]
    assert control["june_tables_largest_difference"] <= 1e-4
    assert all(reps[s][m].shape[0] == 192 for s in ("J", "N", "R") for m in names)
    assert np.array_equal(reps["J"][run.MINDS[0]], clean[run.MINDS[0]])      # the clean run's own arrays
    assert np.stack(lib.profiles(reps["N"][names[-1]])).shape == (2, 96, 96)

    arrays3, meta3 = xf.build(_made_up_extract(fail=tuple(r for _, r, _ in xf.NEW[:3])), clean)
    put(arrays3, meta3)                                                      # three new models: too few
    assert rf.load()[2]["inputs_ok"] == 0 and rf.load()[2]["n_new_models"] == 3

    altered = dict(arrays)
    altered[f"P|J|{run.MINDS[0]}"] = arrays[f"P|J|{run.MINDS[0]}"] + 0.05     # not the clean run's tables
    put(altered, meta)
    c = rf.load()[2]
    assert c["june_tables_match_the_clean_run"] == 0 and c["inputs_ok"] == 0

    put(arrays, dict(meta, words_sha256=dict(meta["words_sha256"], R="0" * 64)))   # other words
    assert rf.load()[2]["inputs_ok"] == 0
    put(arrays, dict(meta, partial=True))                                    # a partial extraction
    assert rf.load()[2]["inputs_ok"] == 0
    put({k: v for k, v in arrays.items() if not k.endswith(run.MINDS[3])}, meta)   # an old model missing
    assert rf.load()[2]["inputs_ok"] == 0
    # a refused extraction is scored INVALID by the sealed table, and nothing else is computed
    put(arrays3, meta3)
    monkeypatch.setattr(sys, "argv", ["run_forward.py", "--out", str(tmp_path / "receipt.json")])
    assert rf.main() == 0
    rec = json.loads((tmp_path / "receipt.json").read_text(encoding="utf-8"))
    assert rec["verdict"] == "INVALID__extraction_or_inputs" and rec["gates"]["G_ctrl"] is False
    assert rec["result"]["models"] == {"not_computed": 1, "top1_over_true_dictionary": 0.0}
    assert not (tmp_path / "receipt_dictionaries.npz").exists()


def test_forward_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_forward.json"
    if not receipt.exists():
        pytest.skip("the forward test waits on an extraction on a machine with the models")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_FORWARD.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(PREREG_FORWARD)
    assert rec["line"] == 0.577
    control = rec["result"]["control"]
    assert control["fresh_arrays_sha256"] == hashlib.sha256((TV1 / "reps_fresh.npz").read_bytes()).hexdigest()
    assert control["clean_arrays_sha256"] == hashlib.sha256((TV1 / "reps_clean.npz").read_bytes()).hexdigest()


# ------------------------------------------------------------------ first contact


def test_contact_splits_share_what_the_level_says_and_nothing_more():
    for name in ("telepathy_search", "telepathy_landmarks"):
        _load(name, TV1 / f"{name}.py")
    rc = _load("run_contact", TV1 / "run_contact.py")
    r = np.random.default_rng(3)
    for level, shared in rc.J_SHARED.items():
        sa, sb = rc.split_j(r, shared)
        assert len(sa) == len(sb) == 48 and len(set(sa)) == len(set(sb)) == 48
        assert all((sa // 12 == k).sum() == 6 and (sb // 12 == k).sum() == 6 for k in range(8))
        assert len(set(sa) & set(sb)) == 8 * shared
        assert all(len(set(sa[sa // 12 == k]) & set(sb[sb // 12 == k])) == shared for k in range(8))
    assert rc.J_SHARED == {"full": 6, "half": 3, "none": 0} and rc.A_SHARED == {"full": 196, "half": 98, "none": 0}
    for shared in (196, 98, 0):
        sa, sb = rc.split_a(r, 392, 196, shared)
        assert len(set(sa)) == len(set(sb)) == 196 and len(set(sa) & set(sb)) == shared
        assert max(sa.max(), sb.max()) < 392


def test_contact_handshake_on_the_made_up_world():
    for name in ("telepathy_search", "telepathy_landmarks"):
        _load(name, TV1 / f"{name}.py")
    rc = _load("run_contact", TV1 / "run_contact.py")
    rc._init(rc.worlds(True))
    a, b = run.MINDS[0], run.MINDS[2]
    same = rc.contact(("J", "full", a, a, 0, 0))                # a copy in hidden orders: the identity
    assert same["self"] is True and same["xfam"] is False and same["n_held"] == same["n_shared"] == 48
    assert same["shared_paired_right"] == 1.0 and same["sibling_pairing_agrees"] == 1.0
    none = rc.contact(("J", "none", a, b, 1, 2))
    assert none["xfam"] is True and none["n_shared"] == 0 and none["shared_paired_right"] is None
    assert 0.0 <= none["top1"] <= 1.0 and 0.0 <= none["paired_with_same_kind"] <= 1.0
    assert none["random_pairing_top1"] < 0.1                    # random pairings sit near chance, 1 in 96
    assert none == rc.contact(("J", "none", a, b, 1, 2))        # every draw comes from the row's own seed
    half = rc.contact(("A", "half", "Llama-3.2-3B", "gemma-2-2b", 0, 1))
    assert half["n_held"] == 100 and half["n_shared"] == 50 and "kind" not in half
    s = rc.summarise([rc.contact(("J", lv, a, y, 0, i)) for lv in rc.LEVELS for i, y in enumerate((a, b))])
    assert s["chance"] == pytest.approx(1 / 96, abs=1e-6) and s["full"]["n_rows"] == 1
    assert s["full"]["same_model"]["n_rows"] == 1 and s["none"]["n_shared"] == 0
    assert s["half_over_full"] == pytest.approx(s["half"]["top1"] / s["full"]["top1"], abs=1e-5)


def test_contact_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_contact.json"
    if not receipt.exists():
        pytest.skip("first contact's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_CONTACT.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    res = rec["result"]
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(PREREG_CONTACT)
    assert rec["arrays_sha256"]["reps_clean.npz"] == hashlib.sha256((TV1 / "reps_clean.npz").read_bytes()).hexdigest()
    rows = res["rows"]
    assert len(rows) == 3 * (100 * 3 + 25)
    for arena, n_x, held, shared in (("J", 240, 48, {"full": 48, "half": 24, "none": 0}),
                                     ("A", 16, 196, {"full": 196, "half": 98, "none": 0})):
        for level in ("full", "half", "none"):
            X = [r for r in rows if r["arena"] == arena and r["level"] == level and r["xfam"]]
            assert len(X) == n_x == res[arena][level]["n_rows"]
            assert all(r["n_held"] == held and r["n_shared"] == shared[level] for r in X)
            assert res[arena][level]["top1"] == pytest.approx(np.mean([r["top1"] for r in X]), abs=1e-5)
    assert res["control"]["n"] == 35
    assert res["half_ok"] == int(res["J"]["half_over_full"] >= 0.5 and res["A"]["half_over_full"] >= 0.5)


# ------------------------------------------------------------------ the interpreter


def _interpreter():
    for name in ("telepathy_search", "telepathy_landmarks"):
        _load(name, TV1 / f"{name}.py")
    return _load("run_interpreter", TV1 / "run_interpreter.py")


def test_interpreter_lists_share_no_word_and_are_cut_as_the_plan_says():
    ri = _interpreter()
    W = ri.worlds(True)
    assert (ri.SPLITS, ri.A_TWO, ri.A_THREE, ri.KEEPS) == (3, 196, 130, 0.8) and 2 * ri.A_TWO == 392 >= 3 * ri.A_THREE
    seen = set()
    for split in range(ri.SPLITS):
        s1, s2 = ri.lists_for("J", 2, split, W["J"])
        assert not set(s1) & set(s2) and set(s1) | set(s2) == set(range(96))
        assert all((s1 // 12 == k).sum() == 6 and (s2 // 12 == k).sum() == 6 for k in range(8))
        assert np.array_equal(s1, ri.lists_for("J", 2, split, W["J"])[0])      # a split is its seed and nothing else
        seen.add(tuple(sorted(s1)))
        for layout, size in ((2, W["A"]["two"]), (3, W["A"]["three"])):
            L = ri.lists_for("A", layout, split, W["A"])
            assert len(L) == layout and all(len(x) == size for x in L)
            flat = np.concatenate(L)
            assert len(set(flat)) == len(flat) and flat.max() < len(W["A"]["anchors"])
    assert len(seen) == ri.SPLITS
    jobs = ri.jobs_for("A", list(ri.rl.A_MINDS)) + ri.jobs_for("J", list(run.MINDS))
    assert len(jobs) == 3 * (25 * 2 + 20 + 20 * 3) + 3 * (100 * 2 + 90) and len({j[:7] for j in jobs}) == len(jobs)


def test_interpreter_paths_on_the_made_up_world():
    ri = _interpreter()
    W = ri.worlds(True)
    ri._init(W)
    w = W["J"]
    a, c, b = run.MINDS[0], run.MINDS[4], run.MINDS[2]
    L = [w["anchors"][x] for x in ri.lists_for("J", 2, 0, w)]
    ident = [np.arange(48), np.arange(48)]
    truth = np.arange(96)
    # one model in all three seats with the true dictionaries: an interpreter that holds the word returns it
    assert (ri.relay_route(w, [a, a, a], L, ident) == truth).all()
    # a path with one list and no interpreter is June's ordinary handshake
    S = ri.blind_route(w, [a, b], L[:1], ident[:1])
    assert np.allclose(S, lib.decode_scores(ri._msg(w, a, L[0], truth + 96), ri._msg(w, b, L[0], truth + 96), ident[0]))
    # through a blind interpreter of another made-up "model" a word still crosses, far above chance
    blind = ri.blind_route(w, [a, c, b], L, ident)
    assert ri._top1(blind) > 10 / 96 and ri._top1(ri.likeness_route(w, [a, c, b], L, ident)) > 10 / 96
    wrong = [np.random.default_rng(0).permutation(48)] * 2
    assert np.array_equal(ri.blind_route(w, [a, c, b], L, wrong, True), blind)   # true_dicts ignores the found ones
    assert ri._top1(ri.blind_route(w, [a, c, b], L, wrong)) < ri._top1(blind)    # and a wrong dictionary costs
    # blind means blind: scramble the interpreter's arrays for the candidate words and nothing it passes on moves
    reps = dict(w["reps"])
    reps[c] = np.array(reps[c], copy=True)
    reps[c][96:] = np.random.default_rng(1).standard_normal(reps[c][96:].shape)
    w2 = dict(w, reps=reps)
    assert np.array_equal(ri.blind_route(w2, [a, c, b], L, ident), blind)
    assert np.array_equal(ri.likeness_route(w2, [a, c, b], L, ident), ri.likeness_route(w, [a, c, b], L, ident))
    assert np.array_equal(ri.guide_route(w2, a, c, b, L, ident), ri.guide_route(w, a, c, b, L, ident))
    relay = (ri.relay_route(w, [a, c, b], L, ident) == truth).mean()
    assert (ri.relay_route(w2, [a, c, b], L, ident) == truth).mean() < 0.3 < relay   # the relay does read them
    # the interpreter's one setting comes from the sender's table and its own anchors, off the fixed list
    table = ri.rl.profiles_split(w["reps"][a], L[0], L[0][:1])[0]
    out, lam = ri.rebuild(w, c, L[0], L[1], table, ri._msg(w, a, L[0], truth + 96), ident[0])
    assert lam in ri.RIDGES and out.shape == (96, 48) and np.isfinite(out).all()
    # a found dictionary: a copy in hidden orders pairs with itself, and the job is its own seed
    key, pi = ri.dictionary(("J", 2, 0, 0, 0, a, a, 0, 0))
    assert key == ("J", 2, 0, 0, 0, a, a) and (pi == np.arange(48)).mean() >= 0.99
    assert np.array_equal(pi, ri.dictionary(("J", 2, 0, 0, 0, a, a, 0, 0))[1])


def test_interpreter_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_interpreter.json"
    if not receipt.exists():
        pytest.skip("the interpreter's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_INTERPRETER.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    res = rec["result"]
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(PREREG_INTERPRETER)
    assert rec["arrays_sha256"]["reps_clean.npz"] == hashlib.sha256((TV1 / "reps_clean.npz").read_bytes()).hexdigest()
    assert res["n_dictionaries"] == 3 * (25 * 2 + 20 + 20 * 3) + 3 * (100 * 2 + 90)
    for arena, n_gated, n_pairs, bar in (("J", 3 * 492, 80, 10 / 96), ("A", 3 * 24, 16, 10 / 70)):
        rows = res["detail"][arena]["rows"]
        T = [r for r in rows if r["xfam"] and r["third"] and not r["self"]]
        assert len(T) == n_gated == res[arena]["n_rows"] and res[arena]["pairs"]["n"] == n_pairs
        for arm in ("blind", "guide", "relay", "likeness"):
            assert res[arena][arm]["top1"] == pytest.approx(np.mean([r[arm] for r in T]), abs=1e-5)
        by = {}
        for r in T:
            by.setdefault((r["x"], r["y"]), []).append(r["blind"])
        assert res[arena]["pairs"]["every_pair_at_bar"] == int(all(np.mean(v) >= round(bar, 4) for v in by.values()))
        assert res[arena]["blind_over_relay"] == pytest.approx(res[arena]["blind"]["top1"] / res[arena]["relay"]["top1"], abs=1e-5)
    chains = [r for r in res["detail"]["A"]["chains"] if r["xfam"]]
    assert len(chains) == 3 * 96 == res["A"]["chain"]["n_rows"]
    assert res["A"]["chain"]["top1"] == pytest.approx(np.mean([r["blind"] for r in chains]), abs=1e-5)
    assert res["every_pair_ok"] == int(res["J"]["pairs"]["every_pair_at_bar"] and res["A"]["pairs"]["every_pair_at_bar"])
    assert res["blind_keeps_ok"] == int(min(res["J"]["blind_over_relay"], res["A"]["blind_over_relay"]) >= 0.8)


# ------------------------------------------------------------------ no agreed candidate list


def _nolist():
    for name in ("telepathy_search", "telepathy_landmarks"):
        _load(name, TV1 / f"{name}.py")
    return _load("run_nolist", TV1 / "run_nolist.py")


def test_nolist_helpers_read_what_they_say():
    rn = _nolist()
    assert rn.auc([3, 4, 5], [0, 1, 2]) == 1.0 and rn.auc([0, 1], [2, 3]) == 0.0
    assert rn.auc([1, 1], [1, 1]) == 0.5 and rn.auc([2, 1], [1, 0]) == pytest.approx(0.875)
    assert rn.auc([], [1.0]) is None
    cut = rn.best_threshold(np.array([0.8, 0.9, 0.7]), np.array([0.1, 0.2, 0.3]))
    assert 0.3 < cut <= 0.7
    # one made-up model against itself: every word is named, a held word always scores above a missing one
    r = np.random.default_rng(5)
    R = r.standard_normal((120, 30))
    anchors, words = np.arange(40), np.arange(40, 120)
    D, M = rn.rl.profiles_split(R, anchors, words)
    ident = np.arange(40)
    K = np.zeros(80, dtype=bool)
    K[r.permutation(80)[:40]] = True
    tau = rn.handshake_threshold(D, D, ident)
    row = rn.read_pair(lib.decode_scores(M, M, ident), None, [K], tau)
    assert row["name_top1"] == 1.0 and row["open"][0]["auc"] == 1.0 and row["open"][0]["known_top1"] == 1.0
    assert 0.0 < tau <= 1.0 and row["open"][0]["balanced_accuracy_at_handshake_cut"] > 0.5
    # teaching with one model in all three seats: a taught entry is the word's own profile
    t = rn.teach_read(M, M, M, ident, ident, K)
    assert t == {"taught_top1": 1.0, "native_top1": 1.0, "taught_picked_among_taught": 1.0}
    # a dictionary that is wrong scrambles the taught entries and leaves the learner's own words alone
    wrong = r.permutation(40)
    t2 = rn.teach_read(M, M, M, wrong, ident, K)
    assert t2["native_top1"] == 1.0 and t2["taught_top1"] < 0.5
    # the rebuild decoder names a model's own words
    assert (rn.rebuild_scores(R, R, anchors, words, ident).argmax(1) == np.arange(80)).all()


def test_nolist_fresh_world_and_arena_on_made_up_data():
    rn = _nolist()
    names, R, anchors, words, kinds, dict_of, stamp = rn.fresh_world(True)
    assert stamp is None and len(names) == 15 and all(R[m].shape[0] == 576 for m in names)
    assert len(anchors) == len(words) == 288 and not set(anchors) & set(words)
    assert sorted(set(anchors) | set(words)) == list(range(576))
    assert (kinds[:96] == np.arange(96) // 12).all() and (kinds[96:192] == 8 + np.arange(96) // 12).all()
    assert (kinds[192:] == -1).all()
    a, b, c = "Qwen2.5-1.5B", "Llama-3.2-1B", "gpt2"
    pi = dict_of(0, a, b)
    assert sorted(pi) == list(range(288)) and all((pi[96 * i:96 * (i + 1)] // 96 == i).all() for i in range(3))
    pairs, teach, selfs = rn.run_arena("F", [a, b, c], R, lambda sp: anchors, words, kinds, dict_of, 1)
    assert len(pairs) == 6 and len(teach) == 6 and len(selfs) == 3 and all(p["xfam"] for p in pairs)
    assert all(s["name_top1"] == 1.0 for s in selfs)
    p = pairs[0]
    assert len(p["open"]) == rn.SPLITS and p["dictionary_right"] == pytest.approx(1 - 8 / 96, abs=1e-4)
    assert all(0.0 <= o["gist_chance"] < 0.1 and o["gist_n"] > 60 for o in p["open"])
    s = rn.summarise(pairs, teach, selfs, len(words), True)
    assert s["chance"] == pytest.approx(1 / 288, abs=1e-6) and s["n_pairs"] == 6 and s["open"]["n"] == 18
    assert s["name"]["top1"] == pytest.approx(np.mean([q["name_top1"] for q in pairs]), abs=1e-5)
    again = rn.run_arena("F", [a, b, c], R, lambda sp: anchors, words, kinds, dict_of, 1)
    assert again[0] == pairs and again[1] == teach                 # every draw is seeded
    assert not rn._three_families("Qwen2.5-1.5B", "Qwen2.5-3B", "gpt2") and rn._three_families(a, b, c)


def test_nolist_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_nolist.json"
    if not receipt.exists():
        pytest.skip("the no-list study's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_NOLIST.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    res = rec["result"]
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(PREREG_NOLIST)
    for f in ("reps_fresh.npz", "reps_clean.npz", "dictionaries_forward.npz"):
        assert rec["arrays_sha256"][f] == hashlib.sha256((TV1 / f).read_bytes()).hexdigest()
    for arena, n_pairs, n_words in (("F", 200, 288), ("A", 32, 266)):
        X = [p for p in res["detail"][arena]["pairs"] if p["xfam"]]
        assert len(X) == n_pairs == res[arena]["n_pairs"] and res[arena]["n_words"] == n_words
        assert res[arena]["name"]["top1"] == pytest.approx(np.mean([p["name_top1"] for p in X]), abs=1e-5)
        O = [o for p in X for o in p["open"]]
        assert res[arena]["open"]["auc"] == pytest.approx(np.mean([o["auc"] for o in O]), abs=1e-5)
        T = res["detail"][arena]["teach"]
        assert res[arena]["teach"]["taught_top1"] == pytest.approx(np.mean([t["taught_top1"] for t in T]), abs=1e-5)
    O = [o for p in res["detail"]["F"]["pairs"] if p["xfam"] for o in p["open"]]
    assert res["F"]["gist"]["same_kind"] == pytest.approx(np.mean([o["gist_same_kind"] for o in O]), abs=1e-5)
    lows = [s["name_top1"] for k in ("F", "A") for s in res["detail"][k]["same_model"]]
    assert res["control"]["ok"] == int(min(lows) >= 0.99) and res["control"]["n"] == len(lows) == 25



def test_nolist_write_up_figures_are_the_receipts_and_the_checks_recount_agrees():
    receipt, checks = TV1 / "receipt_nolist.json", TV1 / "checks_after_nolist.json"
    if not (receipt.exists() and checks.exists()):
        pytest.skip("the no-list study's sealed run has not been committed yet")
    rec = json.loads(receipt.read_text(encoding="utf-8"))["result"]
    chk = json.loads(checks.read_text(encoding="utf-8"))
    # the after-run recount (separate arithmetic) is the receipt's naming rate, pair by pair
    assert chk["recount"]["pairs"] == 200 and chk["recount"]["mean"] == pytest.approx(rec["F"]["name"]["top1"], abs=1e-6)
    assert chk["recount"]["largest_difference_from_the_receipt_pair_by_pair"] <= 1e-4
    assert chk["open"]["recount_auc"] == pytest.approx(rec["F"]["open"]["auc"], abs=1e-6)
    assert chk["words"]["distinct"] == chk["words"]["n"] == 576
    assert chk["controls"]["random_dictionary"] < 0.01 < 0.5 < rec["F"]["name"]["top1"]
    # the figures the RESULT states, including the ones that cut against it
    text = (TV1 / "RESULT_telepathy_v1_nolist_2026_12_22.md").read_text(encoding="utf-8")
    X = [p for p in rec["detail"]["F"]["pairs"] if p["xfam"]]
    O = [o for p in X for o in p["open"]]
    XA = [p for p in rec["detail"]["A"]["pairs"] if p["xfam"]]
    OA = [o for p in XA for o in p["open"]]
    said = {"0.9219": rec["F"]["name"]["top1"], "0.8200": rec["F"]["open"]["auc"], "0.7144": rec["F"]["gist"]["same_kind"],
            "0.8644": rec["F"]["teach"]["taught_top1"], "0.5713": rec["A"]["name"]["top1"],
            "0.705": rec["F"]["open"]["balanced_accuracy_at_handshake_cut"],
            "0.536": rec["F"]["open"]["known_kept_and_right"], "0.638": rec["A"]["open"]["auc"],
            "0.393": rec["A"]["teach"]["taught_top1"]}
    for shown, value in said.items():
        assert shown in text and float(shown) == pytest.approx(value, abs=0.5 * 10 ** -len(shown.split(".")[1]) + 1e-9)
    assert "381 of 600" in text and sum(o["auc"] >= 0.8 for o in O) == 381
    assert "12 of the 32 rows are under" in text and sum(p["name_top1"] < 0.5 for p in XA) == 12
    assert "3 of 96 halvings" in text and sum(o["auc"] >= 0.8 for o in OA) == 3
    assert "33 of 48 triples under 0.5" in text and sum(t["taught_top1"] < 0.5 for t in rec["detail"]["A"]["teach"]) == 33
    assert "37 of 2,352" in text and sum(t["taught_top1"] < 0.5 for t in rec["detail"]["F"]["teach"]) == 37


def _cloud_world(seed=5, n=240, d=24):
    """Two 'models' that are rotations of one lumpy cloud (lumps of unlike sizes and spreads) plus noise."""
    r = np.random.default_rng(seed)
    sizes = [60, 45, 35, 30, 25, 20, 15, 10]
    cents = r.standard_normal((len(sizes), d)) * np.linspace(3.0, 1.0, d)
    Z = np.concatenate([c + (0.4 + 0.1 * i) * r.standard_normal((s, d)) for i, (c, s) in enumerate(zip(cents, sizes))])
    Z = Z[r.permutation(len(Z))]
    out = []
    for _ in range(2):
        Q, _ = np.linalg.qr(r.standard_normal((d, d)))
        out.append((Z + 0.05 * r.standard_normal(Z.shape)) @ Q)
    return out


def test_cloud_fit_pieces_do_what_they_say():
    sys.path.insert(0, str(TV1))
    import run_landmarks as rl
    import telepathy_cloud as tc
    Ra, Rb = _cloud_world()
    anchors, words = np.arange(0, 100), np.arange(200, 240)
    DA, MA = rl.profiles_split(Ra, anchors, words)
    c = tc.coordinates(DA, 20)
    # an anchor placed from its own row of the table lands on its own coordinates
    assert np.allclose(tc.place(DA, c), c["X"], atol=1e-6)
    # a known rotation is recovered from paired rows
    Q0, _ = np.linalg.qr(np.random.default_rng(1).standard_normal((20, 20)))
    assert np.allclose(tc.rotation(c["X"], c["X"] @ Q0), Q0, atol=1e-8)
    assert tc.cloud_distance(c["X"], c["X"] @ Q0, Q0) < 1e-6 < tc.cloud_distance(c["X"], c["X"] @ Q0, np.eye(20))
    # one model on both sides, the rotation that changes nothing: every word is itself
    S = tc.scores(MA, MA, c, c, np.eye(20))
    assert (S.argmax(1) == np.arange(len(words))).all()
    # the implied pairing of a cloud with itself is the identity
    assert (tc.pairing(c, c, np.eye(20)) == np.arange(100)).all()


def test_cloud_fit_carries_words_between_two_made_up_models_with_no_shared_anchor():
    sys.path.insert(0, str(TV1))
    import run_landmarks as rl
    import telepathy_cloud as tc
    Ra, Rb = _cloud_world()
    a_idx, b_idx, words = np.arange(0, 100), np.arange(100, 200), np.arange(200, 240)
    assert not np.isin(a_idx, b_idx).any()
    DA, MA = rl.profiles_split(Ra, a_idx, words)
    DB, MB = rl.profiles_split(Rb, b_idx, words)
    fit = tc.align(DA, DB, [3])
    S = tc.scores(MA, MB, fit["ca"], fit["cb"], fit["Q"])
    hit = float((S.argmax(1) == np.arange(len(words))).mean())
    Qr, _ = np.linalg.qr(np.random.default_rng(2).standard_normal((fit["dim"], fit["dim"])))
    rnd = float((tc.scores(MA, MB, fit["ca"], fit["cb"], Qr).argmax(1) == np.arange(len(words))).mean())
    assert hit >= 0.25 and rnd <= 0.2 and fit["n_candidates"] == 100      # ten times chance (1 in 40)
    # the same seed gives the same handshake on both sides
    again = tc.align(DA, DB, [3])
    assert np.array_equal(fit["Q"], again["Q"])


def test_cloud_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_cloud.json"
    if not receipt.exists():
        pytest.skip("the cloud-fit study's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_CLOUD.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    res = rec["result"]
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(PREREG_CLOUD)
    assert max(r["n_shared"] for r in res["rows"]) == 0
    for arena, n_rows, n_cand, n_old in (("A", 48, 70, 48), ("F", 200, 288, 40)):
        X = [r for r in res["rows"] if r["arena"] == arena and r["xfam"]]
        assert len(X) == n_rows == res[arena]["n_rows"] and res[arena]["n_candidates"] == n_cand
        assert res[arena]["top1"] == pytest.approx(np.mean([r["top1"] for r in X]), abs=1e-5)
        assert res[arena]["top1_min"] == pytest.approx(min(r["top1"] for r in X), abs=1e-9)
        O = [r for r in X if r.get("old_search_top1") is not None]
        assert len(O) == n_old == res[arena]["old_search"]["n_rows"]
        gain = np.mean([r["top1"] for r in O]) - np.mean([r["old_search_top1"] for r in O])
        assert res[arena]["gain_over_old_search"] == pytest.approx(gain, abs=1e-5)


def test_cloud_write_up_states_the_receipts_figures_and_the_failure():
    receipt, checks = TV1 / "receipt_cloud.json", TV1 / "checks_after_cloud.json"
    if not (receipt.exists() and checks.exists()):
        pytest.skip("the cloud-fit study's sealed run has not been committed yet")
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    res, chk = rec["result"], json.loads(checks.read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_cloud_2026_12_22.md").read_text(encoding="utf-8")
    assert rec["verdict"] in text and rec["gates"]["G_fresh"] is False and "**false**" in text
    A, F = res["A"], res["F"]
    said = {"0.6887": A["top1"], "0.3039": A["old_search"]["old_top1"], "0.3848": A["gain_over_old_search"],
            "0.0714": F["top1"], "0.871": A["sighted_rotation_top1"], "0.439": F["sighted_rotation_top1"],
            "0.058": F["old_search"]["old_top1"], "0.073": F["old_search"]["new_top1_same_rows"],
            "0.969": A["same_model"]["top1"], "0.204": F["same_model"]["top1"]}
    for shown, value in said.items():
        assert shown in text and float(shown) == pytest.approx(value, abs=0.5 * 10 ** -len(shown.split(".")[1]) + 1e-9)
    XA = [r for r in res["rows"] if r["arena"] == "A" and r["xfam"]]
    XF = [r for r in res["rows"] if r["arena"] == "F" and r["xfam"]]
    assert "48 of 48" in text and A["rows_at_or_above_ten_times_chance"] == 48
    assert "25 of 48" in text and A["old_search"]["old_rows_at_or_above_ten_times_chance"] == 25
    assert "3 of 200" in text and sum(r["top1"] >= 0.25 for r in XF) == 3
    assert "79 of 200" in text and sum(r["top1"] < 10 / 288 for r in XF) == 79
    assert "higher in 21 and lower in 16" in text and F["old_search"]["rows_where_new_is_higher"] == 21 \
        and F["old_search"]["rows_where_new_is_lower"] == 16
    assert "Six of the 48 rows are under 0.5" in text and sum(r["top1"] < 0.5 for r in XA) == 6
    assert chk["rerun"]["largest_difference"] == 0.0 and chk["fresh"]["at_or_over_0.25"] == 3


def test_blend_pieces_do_what_they_say():
    sys.path.insert(0, str(TV1))
    import run_blend as rb
    import run_forward as rf
    import run_landmarks as rl
    r = np.random.default_rng(4)
    Z = np.concatenate([c + r.standard_normal((20, 30)) for c in r.standard_normal((8, 30))])
    Q, _ = np.linalg.qr(r.standard_normal((30, 30)))
    Ra, Rb = Z + 0.02 * r.standard_normal(Z.shape), (Z + 0.02 * r.standard_normal(Z.shape)) @ Q
    anchors, words = np.arange(0, 100), np.arange(100, 160)
    # one word per set is the ordinary message
    DA, MA = rl.profiles_split(Ra, anchors, words)
    M1 = rb.blend_messages(Ra, anchors, words, np.arange(len(words))[:, None])
    assert np.allclose(M1, MA, atol=1e-6)
    # a blend is not any word's message
    sets = np.stack([r.permutation(len(words))[:3] for _ in range(40)])
    M3 = rb.blend_messages(Ra, anchors, words, sets)
    assert M3.shape == (40, 100) and np.abs(M3[0] - MA[sets[0, 0]]).max() > 1e-3
    # the receiver rebuilds the point and peels it: most parts of a three-word blend come back
    mu = Rb[anchors].mean(0)
    Ab, Wb = rb.unit(Rb, anchors, mu), rb.unit(Rb, words, mu)
    back = rb.rebuilder(DA, Ab)
    picks = [rb.peel(z, Wb, 3) for z in back(M3)]
    got = rb.read_blends(sets, picks)
    assert got["recall"] >= 0.8 and 0.0 <= got["whole"] <= 1.0
    assert all(len(set(p)) == 3 for p in picks)
    # scrambling the dictionary destroys it
    bad = rb.rebuilder(DA, Ab[r.permutation(100)])
    assert rb.read_blends(sets, [rb.peel(z, Wb, 3) for z in bad(M3)])["recall"] < 0.4
    # two-word readings split pairs of one kind from the rest
    kinds = np.arange(len(words)) // 10
    two = np.array([[0, 1], [0, 15], [20, 21]])
    out = rb.read_blends(two, [[0, 1], [0, 3], [20, 22]], kinds)
    assert out["n_same_kind"] == 2 and out["recall_same_kind"] == 0.75 and out["recall_other"] == 0.5
    # the set-aside models are the seeded draw the plan describes
    names = list(rf.OLD) + [n for n in rf.NEW_ALL if n != "deepseek-coder-1.3b"]
    assert tuple(rb.held_out(names)) == rb.HELD and len(names) == 15


def test_blend_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_blend.json"
    if not receipt.exists():
        pytest.skip("the blend study's sealed run has not been committed yet")
    sys.path.insert(0, str(ROOT))
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_BLEND.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None
    assert sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    res = rec["result"]
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(PREREG_BLEND)
    held = set(res["held_out_models"])
    assert len(held) == 6
    H = [r for r in res["rows"] if r["arena"] == "F" and r["xfam"] and r["a"] in held and r["b"] in held]
    assert len(H) == 28 == res["F"]["held_out"]["n_rows"] and all(r["held_a"] and r["held_b"] for r in H)
    for k in ("2", "4"):
        assert res["F"]["held_out"]["k" + k]["recall"] == pytest.approx(np.mean([r["k"][k]["recall"] for r in H]), abs=1e-5)
    assert res["F"]["held_out"]["k2"]["whole"] == pytest.approx(np.mean([r["k"]["2"]["whole"] for r in H]), abs=1e-5)
    assert res["F"]["held_out"]["k2"]["recall_min"] == pytest.approx(min(r["k"]["2"]["recall"] for r in H), abs=1e-9)
    XA = [r for r in res["rows"] if r["arena"] == "A" and r["xfam"]]
    assert len(XA) == 32 == res["A"]["all_cross_family"]["n_rows"]
    assert res["A"]["all_cross_family"]["k2"]["recall"] == pytest.approx(np.mean([r["k"]["2"]["recall"] for r in XA]), abs=1e-5)
    assert res["control"]["n_pairs_matched"] == 210


def test_blend_write_up_states_the_receipts_figures_and_the_miss():
    receipt, checks = TV1 / "receipt_blend.json", TV1 / "checks_after_blend.json"
    if not (receipt.exists() and checks.exists()):
        pytest.skip("the blend study's sealed run has not been committed yet")
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    res, chk = rec["result"], json.loads(checks.read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_blend_2026_12_22.md").read_text(encoding="utf-8")
    assert rec["verdict"] in text and rec["gates"]["G_bank"] is False and "**false**" in text
    H, P, A, S = res["F"]["held_out"], res["F"]["practice"], res["A"]["all_cross_family"], res["F"]["same_model"]
    said = {"0.8078": H["k2"]["recall"], "0.6725": H["k2"]["whole"], "0.5892": H["k4"]["recall"],
            "0.4713": A["k2"]["recall"], "0.610": H["k2"]["recall_min"], "0.907": P["k2"]["recall"],
            "0.704": P["k4"]["recall"], "0.650": H["k2"]["recall_nearest"], "0.342": H["k2"]["recall_june"],
            "0.987": S["k8"]["recall"], "0.906": S["k8"]["whole"], "0.663": H["k2"]["recall_same_kind"],
            "0.811": H["k2"]["recall_other"], "0.473": H["k6"]["recall"], "0.280": A["k2"]["whole"]}
    for shown, value in said.items():
        assert shown in text and float(shown) == pytest.approx(value, abs=0.5 * 10 ** -len(shown.split(".")[1]) + 1e-9)
    rows = [r for r in res["rows"] if r["arena"] == "F" and r["xfam"] and r["held_a"] and r["held_b"]]
    assert "Nine of the 28 pairs are under 0.75" in text and sum(r["k"]["2"]["recall"] < 0.75 for r in rows) == 9
    assert "eleven are under 0.5" in text and sum(r["k"]["4"]["recall"] < 0.5 for r in rows) == 11
    XA = [r for r in res["rows"] if r["arena"] == "A" and r["xfam"]]
    assert "17 of the 32 rows" in text and sum(r["k"]["2"]["recall"] >= 0.5 for r in XA) == 17
    assert res["control"]["one_word_messages_match_the_no_list_receipt_largest_difference"] == 0.0
    assert "0.8074" in text and chk["recount"]["two_word_recall"] == 0.8074
    assert chk["scrambled"]["two_word_recall_through_a_random_dictionary"] < 0.02


def test_own_pairs_are_rings_and_no_test_word_is_in_calibration():
    import own_pairs as op
    cal, test = op.pairs()
    assert cal.shape == (576, 2) and test.shape == (288, 2) and len(op.words()) == 576
    for ring, idx in ((cal[:288], op.anchors()), (cal[288:], op.anchors()), (test, op.others())):
        for col in (0, 1):                                  # every word once as the first word, once as the second
            assert sorted(ring[:, col].tolist()) == sorted(idx.tolist())
        assert (ring[:, 0] != ring[:, 1]).all()
    assert not set(cal.ravel().tolist()) & set(test.ravel().tolist())
    assert not set(op.CHECK_WORDS) & set(op.words())
    X = np.random.default_rng(3).standard_normal((50, 20)) * np.linspace(0.1, 40, 20)
    assert np.abs(op.unpack(*op.pack(X)) - X).max(0).max() <= (np.ptp(X, axis=0) / 255).max()


def _made_up_reader(seed, d=48, breaks=False):
    """A stand-in for a language model: one token a word, and a state that keeps a fading trace of the words
    before it. With `breaks` its tokenizer cuts the word before " together" differently."""
    ids, r = {}, np.random.default_rng(seed)
    vec = r.standard_normal((4000, d))

    def encode(text):
        out = [ids.setdefault(w, len(ids) + 1) for w in text.split()]
        if breaks and text.endswith("together"):
            out[-2] = ids.setdefault(text.split()[-2] + "#", len(ids) + 1)
        return [0] + out

    def read(tokens):
        h, rows = np.zeros(d), []
        for t in tokens:
            h = 0.6 * h + vec[t]
            rows.append(h.copy())
        return np.stack(rows)
    return encode, read


def test_own_extraction_reads_the_right_tokens_and_goes_on_after_a_failure(tmp_path):
    import extract_pairs_own as xo
    import extract_reps_clean as ext
    import own_pairs as op
    wl, readers = op.words(), {"good": _made_up_reader(1), "cut": _made_up_reader(2, breaks=True)}
    seen, broken = [], {"cut"}

    def opener(repo, revision):
        seen.append(repo)
        if repo in broken:
            raise OSError("not in the cache")
        return (*readers[repo], {"repo": repo, "revision": revision, "layer": 7, "n_layers": 12}, lambda: None)

    def stored(name):
        enc, read = readers[name]
        return np.stack([np.mean([xo._unit(read(enc(t.format(w=wl[i])))[-1]) for t in ext.TEMPLATES[1:]], 0)
                         for i in op.SINGLES])
    todo = [("good", "good", "r1", 7), ("cut", "cut", "r2", 7)]
    m = xo.run(tmp_path, opener, stored, todo)
    assert m["written"] is False and list(m["failed"]) == ["cut"] and not (tmp_path / xo.OUT_FILES[0]).exists()
    broken.clear()
    m = xo.run(tmp_path, opener, stored, todo)              # only the missing model is opened again
    assert m["written"] is True and seen == ["good", "cut", "cut"] and m["control_ok"] is True and not m["failed"]
    assert m["models"]["good"]["head_read_alone"] == 0 and m["models"]["cut"]["head_read_alone"] == 864 * 7
    cal, test = op.pairs()
    i, j = test[5]
    enc, read = readers["good"]
    z = np.load(tmp_path / "pairs_own_word.npz"), np.load(tmp_path / "pairs_own_after.npz")
    want = [np.mean([xo._unit(read(enc(t[k]))[-1]) for t in op.texts(wl[i], wl[j])], 0) for k in (0, 1)]
    for zz, w in zip(z, want):
        got = op.unpack(zz["good|q"], zz["good|lo"], zz["good|step"])
        assert got.shape == (864, 48) and np.abs(got[len(cal) + 5] - w).max() < 0.02
    # a wrong layer, or word states that are not the stored ones, do not pass quietly
    assert "layer" in xo.run(tmp_path / "b", opener, stored, [("good", "good", "r1", 8)])["failed"]["good"]
    off = xo.run(tmp_path / "c", opener, lambda n: np.roll(stored(n), 1, axis=0), todo[:1])
    assert off["control_ok"] is False


def test_own_plan_names_the_models_and_revisions_on_record():
    import extract_pairs_own as xo
    import run_blend as rb
    got = xo.models()
    assert len(got) == 15 and set(rb.HELD) <= {n for n, *_ in got} and all(len(rev) == 40 for _, _, rev, _ in got)
    src = (TV1 / "extract_pairs_own.py").read_text(encoding="utf-8")
    assert src.count("local_files_only=True)") + src.count("local_files_only=True,") == 2


def test_own_readings_find_the_first_word_only_when_the_state_holds_it():
    import own_pairs as op
    import run_blend as rb
    import run_own as ro
    r = np.random.default_rng(8)
    X = r.standard_normal((576, 60))
    cal, test = op.pairs()
    allp = np.concatenate([cal, test])
    mix, off = np.eye(60) + 0.3 * r.standard_normal((60, 60)) / 60 ** 0.5, 2 * r.standard_normal(60)
    both = (0.6 * X[allp[:, 0]] + X[allp[:, 1]]) @ mix + off
    last = X[allp[:, 1]] @ mix + off                        # a state that holds only the word it is on
    anchors, words = op.anchors(), op.others()
    pos = {int(i): n for n, i in enumerate(words)}
    sets = np.array([[pos[int(a)], pos[int(b)]] for a, b in test])
    Wb = rb.unit(X, words, X[anchors].mean(0))

    def read(own, key):
        P, fits, _ = ro.sender_points(X, {"word": own, "after": own}, anchors, cal, test)
        picks = [rb.peel(z, Wb, 2) for z in P[key]]
        coef = [np.linalg.lstsq(Wb[p].T, z, rcond=None)[0] for p, z in zip(picks, P[key])]
        return ro.score(picks, np.asarray(coef), sets)
    good = read(both, "word/fitted")
    assert good["first"] > 0.8 and good["whole"] > 0.8
    for key in ("word/centre", "word/fitted"):
        bad = read(last, key)
        assert bad["second"] > 0.9 and bad["first"] < 0.05, "the reading put a first word there by itself"
    assert read(both, "second_alone")["first"] < 0.05 and read(both, "arithmetic")["whole"] > 0.9


def test_own_choice_is_made_on_practice_models_only():
    import run_own as ro

    def row(a, b, ha, hb, best):
        v = {k: {"first": 0.5, "second": 0.5, "recall": 0.5, "whole": 0.9 if k == best else 0.2,
                 "heavier_is_second_when_whole": None} for k in ro.MENU + ["arithmetic", "second_alone"]}
        return {"a": a, "b": b, "self": a == b, "xfam": a != b, "held_a": ha, "held_b": hb, "read": v}
    rows = [row("p", "q", False, False, "word/centre"), row("h", "k", True, True, "after/fitted"),
            row("h", "h", True, True, "after/fitted")]
    s = ro.summarise(rows)
    assert s["chosen_on_practice_models"] == "word/centre" and s["held_out"]["whole"] == 0.2


def test_own_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_own.json"
    if not receipt.exists():
        pytest.skip("the two-word extraction has not been run yet")
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_OWN.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None and sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(PREREG_OWN)


def test_own_write_up_states_the_receipts_figures_and_the_two_misses():
    receipt, checks = TV1 / "receipt_own.json", TV1 / "checks_after_own.json"
    if not (receipt.exists() and checks.exists()):
        pytest.skip("the two-word run has not been committed yet")
    rec, chk = json.loads(receipt.read_text(encoding="utf-8")), json.loads(checks.read_text(encoding="utf-8"))
    res = rec["result"]
    text = (TV1 / "RESULT_telepathy_v1_own_2026_12_24.md").read_text(encoding="utf-8")
    assert rec["verdict"] in text and rec["gates"]["G_whole"] is False and rec["gates"]["G_half"] is False
    assert "Three result gates of five" in text and sum(v for k, v in rec["gates"].items() if k != "G_ctrl") == 3
    key = res["chosen_on_practice_models"]
    assert key == "after/fitted" and f"`{key}`" in text and "a map trained on the" in text
    H, S, T = res["held_out"], res["same_model"], res["table"]
    A, one = T["held_out"], chk["one_word_maps"]
    said = [("0.345", H["first"]), ("0.582", H["second"]), ("0.199", H["whole"]), ("0.297", H["whole_over_arithmetic"]),
            ("0.229", H["first_min"]), ("0.587", S["first"]), ("0.850", S["second"]), ("0.508", S["whole"]),
            ("0.808", A["arithmetic"]["first"]), ("0.669", A["arithmetic"]["whole"]), ("0.942", A["second_alone"]["second"]),
            ("0.188", A["word/fitted"]["first"]), ("0.934", A["word/plain"]["second"]), ("0.009", A["word/plain"]["first"]),
            ("0.050", A["after/centre"]["first"]), ("0.418", A["after/centre"]["second"]), ("0.067", A["after/plain"]["second"]),
            ("0.371", T["practice"][key]["first"]), ("0.215", T["practice"][key]["whole"]),
            ("0.345", chk["recount"]["across"]["first"]), ("0.199", chk["recount"]["across"]["whole"]),
            ("0.008", chk["shuffled_map"]["across"]["first"]), ("0.602", one["first_word_named_at_home"]),
            ("0.405", one["first_word_named_across"]), ("0.920", one["second_word_named_at_home"]),
            ("0.701", one["second_word_named_across"]), ("0.539", chk["by_word"]["first_word_drawn"]),
            ("0.248", chk["by_word"]["first_word_of_a_hand_written_kind"])]
    for shown, value in said:
        assert shown in text and float(shown) == pytest.approx(value, abs=0.00051), shown
    X = [r["read"][key] for r in res["rows"] if r["xfam"] and r["held_a"] and r["held_b"]]
    assert len(X) == 28 and sum(v["first"] >= 0.25 for v in X) == 26 and sum(v["whole"] >= 0.25 for v in X) == 5
    assert "in 26 of the 28" in text and "in 5 of the 28" in text and "in all 28" in text
    assert all(v["second"] > v["first"] for v in X)
    assert max(v["whole"] for v in X) == pytest.approx(0.458, abs=0.00051)


def _tuned_world(seed=5, noise=0.55, d=60):
    """Made-up models of one set of meanings, each turned its own way and with its own error, which is large in
    a third of the directions: an error with a shape is what the tuned receiver can learn."""
    r = np.random.default_rng(seed)
    Z = r.standard_normal((400, d))
    noise = noise * np.where(np.arange(d) < d // 3, 1.7, 0.4)
    Q = [np.linalg.qr(r.standard_normal((d, d)))[0] for _ in range(3)]
    return [(Z + noise * r.standard_normal(Z.shape)) @ q for q in Q], np.arange(200), np.arange(200, 400)


def _tuned_receiver(A, B, anchors, words, pi, found=None):
    import run_blend as rb
    import run_interpreter as ri
    import run_landmarks as rl
    import telepathy_tuned as tt
    mu = B[anchors].mean(0)
    inv = np.argsort(pi)                                    # the receiver holds its anchors in an order of its own
    return tt.tune(ri._cos(rl.profiles_split(A, anchors, words[:1])[0]), rb.unit(B, anchors, mu)[inv],
                   rb.unit(B, words, mu), pi if found is None else found)


def test_tuned_receiver_beats_the_peel_and_needs_its_dictionary():
    import run_blend as rb
    import run_interpreter as ri
    import run_landmarks as rl
    import telepathy_tuned as tt
    (A, B, _), anchors, words = _tuned_world()
    r = np.random.default_rng(1)
    pi = r.permutation(200)
    t = _tuned_receiver(A, B, anchors, words, pi)
    sets = np.stack([r.permutation(200)[:4] for _ in range(40)])
    M = rb.blend_messages(A, anchors, words, sets)

    def recall(tuned):
        z, W, G = tt.hear([tuned], [ri._cos(M)])
        return np.mean([len(set(tt.path(x, W, G, 4)[0][3]) & set(s)) / 4 for x, s in zip(z, sets)])
    voc = rb.unit(B, words, B[anchors].mean(0))
    back = rb.rebuilder(rl.profiles_split(A, anchors, words[:1])[0], rb.unit(B, anchors, B[anchors].mean(0)))
    peel = np.mean([len(set(rb.peel(x, voc, 4)) & set(s)) / 4 for x, s in zip(back(M), sets)])
    assert recall(t) > peel and recall(t) > 0.6
    assert recall(_tuned_receiver(A, B, anchors, words, pi, found=r.permutation(200))) < 0.15


def test_tuned_exchange_never_lowers_the_score_and_the_path_grows():
    import telepathy_tuned as tt
    r = np.random.default_rng(2)
    W = tt.norm(r.standard_normal((80, 30)))
    G = W @ W.T
    for _ in range(10):
        z = tt.norm(W[r.permutation(80)[:3]].sum(0) + 0.3 * r.standard_normal(30))
        start = r.permutation(80)[:3].tolist()
        s, cos = tt.exchange(W @ z, G, start)
        first = (W @ z)[start].sum() / np.sqrt(G[np.ix_(start, start)].sum())
        assert cos >= first - 1e-12 and len(set(s)) == 3
        assert cos == pytest.approx(float(tt.norm(W[s].sum(0)) @ z), abs=1e-9)
    sets, cs = tt.path(z, W, G, 5)
    assert [len(set(q)) for q in sets] == [1, 2, 3, 4, 5] and len(cs) == 5


def test_tuned_count_is_learned_without_a_message_and_a_chorus_hears_more():
    import run_blend as rb
    import run_interpreter as ri
    import telepathy_tuned as tt
    (A, B, C), anchors, words = _tuned_world(noise=0.5)
    r = np.random.default_rng(3)
    same = np.arange(200)
    a, c = (_tuned_receiver(X, B, anchors, words, same) for X in (A, C))
    beta, practice = tt.count_rule([a], np.random.default_rng(0))
    assert 0 < beta < 1.2 and practice > 0.5
    right, one, two = [], [], []
    for k in (1, 2, 3, 6):
        sets = np.stack([r.permutation(200)[:k] for _ in range(25)])
        MA, MC = (ri._cos(rb.blend_messages(X, anchors, words, sets)) for X in (A, C))
        for ts, Ms, box in (([a], [MA], one), ([a, c], [MA, MC], two)):
            z, W, G = tt.hear(ts, Ms)
            P = [tt.path(x, W, G, tt.KMAX) for x in z]
            if k == 6:
                box += [len(set(p[0][5]) & set(s)) / 6 for p, s in zip(P, sets)]
            elif len(ts) == 1:
                right += [tt.count(p[1], beta) == k for p in P]
    assert np.mean(right) > 0.6                             # always giving one length scores a third
    assert np.mean(two) > np.mean(one)


def test_tuned_chorus_has_no_sender_of_the_receivers_family_and_no_two_of_one():
    import run_blend as rb
    import run_tuned as ru
    names = list(rb.FAMILY)
    jobs = ru.chorus_jobs(names, set(rb.HELD))
    assert [g for g, *_ in jobs].count("held_out") == 6
    for group, b, senders, _ in jobs:
        fams = [rb.FAMILY[m] for m in senders]
        assert rb.FAMILY[b] not in fams and len(set(fams)) == len(fams)
        if group == "held_out":
            assert b in rb.HELD and set(senders) <= set(rb.HELD) and len(senders) == 4


def test_tuned_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_tuned.json"
    if not receipt.exists():
        pytest.skip("the tuned receiver's sealed run has not been committed yet")
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_TUNED.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None and sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(PREREG_TUNED)
    assert rec["result"]["F"]["held_out"]["n_rows"] == 28 and rec["result"]["A"]["all_cross_family"]["n_rows"] == 32
    assert rec["result"]["control"]["n_rows_matched"] == len(rec["result"]["rows"]) == 275


def test_tuned_write_up_states_the_receipts_figures_and_how_fresh_the_models_are():
    receipt, checks = TV1 / "receipt_tuned.json", TV1 / "checks_after_tuned.json"
    if not (receipt.exists() and checks.exists()):
        pytest.skip("the tuned receiver's sealed run has not been committed yet")
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    res, chk = rec["result"], json.loads(checks.read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_tuned_2026_12_23.md").read_text(encoding="utf-8")
    assert rec["verdict"] in text and "were already the test for the several-words result" in text
    H, A, C = res["F"]["held_out"], res["A"]["all_cross_family"], res["chorus"]["held_out"]
    E, S, P = res["chorus"]["everyone"], res["A"]["same_model"], res["F"]["practice"]
    said = [("0.794", H["k4"]["recall"]), ("0.601", H["k4"]["recall_earlier"]), ("0.782", H["untold"]["count_right"]),
            ("0.674", H["untold"]["untold_whole"]), ("0.771", A["k2"]["recall"]), ("0.468", A["k2"]["recall_earlier"]),
            ("0.834", C["k6"]["recall"]), ("0.578", H["k4"]["count_right"]), ("0.402", H["k4"]["untold_whole"]),
            ("0.663", H["k6"]["recall"]), ("0.963", H["name_every_word"]), ("0.919", H["name_every_word_earlier"]),
            ("0.917", P["k4"]["recall"]), ("0.841", S["k4"]["recall"]), ("0.871", S["k4"]["recall_earlier"]),
            ("0.920", C["k4"]["recall"]), ("0.568", C["k12"]["recall"]), ("0.964", E["k4"]["recall"]),
            ("0.904", E["k6"]["recall"]), ("0.689", E["k12"]["recall"]), ("0.180", A["k2"]["recall_min"])]
    parts = chk["parts_four_words"]
    said += [("0.815", chk["recount"]["four_word_recall_told"]), ("0.737", parts["the same, scored as an equal mix, with exchanges"]),
             ("0.780", parts["the same blur, scored as an equal mix, with exchanges"]),
             ("0.694", parts["its peel, on points rebuilt with the fixed ridge"]), ("0.687", parts["peel, own words through the same blur"]),
             ("0.749", chk["four_word_recall_by_word"]["kinds"])]
    for shown, value in said:
        assert shown in text and float(shown) == pytest.approx(value, abs=0.00051), shown
    X = [r for r in res["rows"] if r["arena"] == "F" and r["xfam"] and r["held_a"] and r["held_b"]]
    four = [r["k"]["4"] for r in X]
    assert "in all 28 pairs" in text and all(v["recall"] > v["recall_earlier"] for v in four)
    assert "Nine of 28 pairs are under 0.75" in text and sum(v["recall"] < 0.75 for v in four) == 9

    def untold(r, f):
        return np.mean([r["k"][str(k)][f] for k in (1, 2, 3, 4)])
    assert "six pairs are under the count bar and ten under the exact bar" in text
    assert sum(untold(r, "count_right") < 0.7 for r in X) == 6 and sum(untold(r, "untold_whole") < 0.6 for r in X) == 10
    bank = [r["k"]["2"] for r in res["rows"] if r["arena"] == "A" and r["xfam"]]
    assert "All 32 rows improve" in text and all(v["recall"] > v["recall_earlier"] for v in bank)
    assert "28 are at or over 0.5" in text and sum(v["recall"] >= 0.5 for v in bank) == 28
    assert chk["scrambled"]["four_word_recall_through_a_random_dictionary"] < 0.03


def _phrase_world(seed=4, d=70, noise=0.25, order=True):
    """Two made-up models of one set of meanings, and the first one's states for pairs of words: each word goes in
    through a map of its own, or through one shared map when the order is meant to be invisible."""
    r = np.random.default_rng(seed)
    Z = r.standard_normal((300, d))
    own, other = (Z @ np.linalg.qr(r.standard_normal((d, d)))[0] for _ in range(2))
    M = [r.standard_normal((d, d)) / np.sqrt(d) for _ in range(2)]
    if not order:
        M[1] = M[0]
    cal = np.concatenate([np.stack([p, np.roll(p, -1)], 1) for p in (r.permutation(200) for _ in range(3))])
    test = np.stack([r.permutation(100), np.arange(100)], 1)
    test = test[test[:, 0] != test[:, 1]]

    def state(p):
        return own[p[:, 0]] @ M[0] + own[p[:, 1]] @ M[1] + 3.0 + noise * r.standard_normal((len(p), d))
    unit = other / np.linalg.norm(other, axis=1, keepdims=True)
    return state(cal), state(test + 200), cal, test, unit[:200], unit[200:]


def test_phrase_receiver_draws_the_senders_space_from_distances_alone():
    import telepathy_phrase as tp
    S, Q, *_ = _phrase_world()
    Y, z = tp.embed(tp.distances(S, S), tp.distances(Q, S))
    assert np.allclose(tp.distances(Y, Y) ** 2, tp.distances(S, S) ** 2, atol=1e-6)
    assert np.allclose(tp.distances(z, Y) ** 2, tp.distances(Q, S) ** 2, atol=1e-6)
    r = np.random.default_rng(0)
    turn = np.linalg.qr(r.standard_normal((S.shape[1], S.shape[1])))[0]
    T = (S - 2.0) @ turn                                    # a turned and moved space sends the same table
    assert np.allclose(tp.distances(T, T) ** 2, tp.distances(S, S) ** 2, atol=1e-6)


def test_phrase_receiver_names_both_words_in_order_and_needs_its_handshake():
    import telepathy_phrase as tp
    S, Q, cal, test, anchors, words = _phrase_world()
    Y, z = tp.embed(tp.distances(S, S), tp.distances(Q, S))
    r = np.random.default_rng(2)
    good = tp.marks(tp.best(tp.read(tp.learn(Y, anchors, cal), z, words)), test)
    assert good["whole"] > 0.8 and good["swapped"] == 0.0
    for own, ph in ((anchors[r.permutation(200)], cal), (anchors, cal[r.permutation(len(cal))])):
        assert tp.marks(tp.best(tp.read(tp.learn(Y, own, ph), z, words)), test)["whole"] < 0.05
    S, Q, cal, test, anchors, words = _phrase_world(order=False)
    Y, z = tp.embed(tp.distances(S, S), tp.distances(Q, S))
    blind = tp.marks(tp.best(tp.read(tp.learn(Y, anchors, cal), z, words)), test)
    assert blind["whole"] + blind["swapped"] > 0.8 and blind["swapped"] > 0.2      # order it cannot see, it does not claim


def test_phrase_scores_are_the_weighed_distances_to_every_ordered_pair():
    import telepathy_phrase as tp
    S, Q, cal, _, anchors, words = _phrase_world(seed=6)
    Y, z = tp.embed(tp.distances(S, S), tp.distances(Q, S))
    m = tp.learn(Y, anchors, cal)
    got = tp.read(m, z[:3], words[:12])
    for i in range(3):
        for a in range(12):
            for b in range(12):
                p = (z[i] - m["mean"]) @ m["L"] - words[a] @ m["first"] - words[b] @ m["second"]
                assert got[i, a, b] == (-np.inf if a == b else pytest.approx(-(p ** 2).sum(), rel=1e-7))
    f = tp.word_folds(288)
    assert np.array_equal(np.bincount(f), np.full(tp.FOLDS, 36))


def test_phrase_practice_file_holds_no_set_aside_model():
    import run_blend as rb
    rec = json.loads((TV1 / "practice_phrase.json").read_text(encoding="utf-8"))["result"]
    seen = {r[k] for r in rec["rows"] for k in "ab"} | {m for c in rec["chorus_rows"] for m in [c["b"], *c["senders"]]}
    assert len(seen) == 9 and not seen & set(rb.HELD)


def test_phrase_receipt_verdict_is_the_sealed_table_reading_of_its_numbers():
    receipt = TV1 / "receipt_phrase.json"
    if not receipt.exists():
        pytest.skip("the phrase receiver's sealed run has not been committed yet")
    from styxx.prereg_ci import rescore
    rec = json.loads(receipt.read_text(encoding="utf-8"))
    sc = rescore(PREREG_PHRASE.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None and sc["verdict"] == rec["verdict"] and sc["gates"] == rec["gates"]
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(PREREG_PHRASE)


def test_phrase_write_up_states_the_receipts_figures_and_how_fresh_the_test_is():
    receipt, checks = TV1 / "receipt_phrase.json", TV1 / "checks_after_phrase.json"
    if not (receipt.exists() and checks.exists()):
        pytest.skip("the phrase receiver's sealed run has not been committed yet")
    rec, chk = json.loads(receipt.read_text(encoding="utf-8")), json.loads(checks.read_text(encoding="utf-8"))
    own = json.loads((TV1 / "receipt_own.json").read_text(encoding="utf-8"))["result"]
    res = rec["result"]
    text = (TV1 / "RESULT_telepathy_v1_phrase_2026_12_25.md").read_text(encoding="utf-8")
    assert rec["verdict"] in text and "Five result gates of five" in text and all(rec["gates"].values())
    assert "Neither the six set-aside models nor the 288 test phrases are new" in text
    H, S, C = res["held_out"]["after"], res["same_model_held_out"]["after"], res["chorus"]
    parts, few = chk["parts"], chk["phrases"]
    said = [("0.479", H["whole"]), ("0.571", H["first"]), ("0.829", H["second"]), ("0.295", H["whole_min"]),
            ("0.370", H["whole_hand_written"]), ("0.732", H["whole_drawn"]), ("0.00025", H["swapped"]),
            ("0.796", S["whole"]), ("0.818", S["first"]), ("0.972", S["second"]), ("0.755", C["held_out"]["whole"]),
            ("0.792", C["held_out"]["first"]), ("0.948", C["held_out"]["second"]), ("0.622", C["held_out"]["whole_min"]),
            ("0.843", C["everyone"]["whole"]), ("0.543", res["held_out"]["both"]["whole"]),
            ("0.567", res["held_out"]["both"]["first"]), ("0.529", res["practice"]["after"]["whole"]),
            ("0.735", res["same_model_practice"]["after"]["whole"]), ("0.199", own["held_out"]["whole"]),
            ("0.508", own["same_model"]["whole"]), ("0.073", own["held_out"]["whole_min"]),
            ("0.476", chk["recount"]["whole"]), ("0.278", chk["recount"]["lowest_whole"]),
            ("0.300", parts["from states to words"]["whole"]), ("0.127", parts["errors not weighed"]["whole"]),
            ("0.391", parts["each word by itself"]["whole"]), ("0.112", few["144 phrases"]["whole"]),
            ("0.290", few["288 phrases"]["whole"]), ("0.404", few["432 phrases"]["whole"]),
            ("0.576", chk["misses"]["named_one_of_the_same_kind"]), ("0.739", chk["misses"]["named_one_of_the_same_kind_second"]),
            ("0.038", chk["misses"]["chance_of_the_same_kind"])]
    for shown, value in said:
        assert shown in text and float(shown) == pytest.approx(value, abs=0.00055), shown
    X = [r for r in res["rows"] if r["xfam"] and r["held_a"] and r["held_b"]]
    v = [r["read"]["after"]["whole"] for r in X]
    old = {(r["a"], r["b"]): r["read"]["after/fitted"]["whole"] for r in own["rows"]}
    assert "All 28 pairs read more" in text and all(r["read"]["after"]["whole"] > old[r["a"], r["b"]] for r in X)
    assert "22 are at or over the bar of 0.4 and 11 at or over 0.5" in text
    assert sum(x >= 0.4 for x in v) == 22 and sum(x >= 0.5 for x in v) == 11
    assert "Seven of the 28 pairs" in text and sum(r["read"]["after"]["whole_hand_written"] < 0.3 for r in X) == 7
    ones = [np.mean([c["by_senders"][str(n)]["whole"] for c in res["chorus_rows"] if c["group"] == "held_out"])
            for n in (1, 2, 3, 4)]
    assert "0.497, 0.651, 0.716, 0.755" in text and np.allclose(ones, [0.497, 0.651, 0.716, 0.755], atol=0.00055)


# ---- sentences: who did what to whom ----------------------------------------------------------------------------------

def test_sentence_set_tells_every_event_both_ways_about_nouns_never_used():
    import fresh_words as fw
    import sentence_set as ss
    wl, new, old = ss.words(), ss.new_nouns(), {w.lower() for s in fw.word_sets().values() for w in s}
    assert len(wl) == 672 and len(set(new)) == 96 and not {w.lower() for w in new} & old
    shared, test = (ss.tellings(e) for e in ss.events())
    assert len(shared) == 2 * 768 and len(test) == 2 * 192
    is_new = set(range(576, 672))
    assert {int(i) for i in test[:, :2].ravel()} == is_new and not {int(i) for i in shared[:, :2].ravel()} & is_new
    for t in (shared, test):
        assert (t[:, 0] != t[:, 1]).all()
        a, p = ({tuple(r[:3]) for r in t[t[:, 3] == v].tolist()} for v in (0, 1))
        assert a == p and len(a) >= len(t) // 2 - (t is shared)          # one shared event was drawn twice
        # each noun acts as often as it is acted on
        assert np.array_equal(np.sort(t[:, 0]), np.sort(t[:, 1]))
    x, y = ss.texts("fox", "pushed", "barrel", 0), ss.texts("fox", "pushed", "barrel", 1)
    assert x[0].endswith("he fox pushed the barrel today") and y[0].endswith("he barrel was pushed by the fox today")
    assert len(x) == len(y) == 4


def _sentence_world(goes_by, seed=5, d=60):
    """A made-up sender whose state follows what a noun does (`roles`) or where it stands (`order`)."""
    import telepathy_sentence as ts
    r = np.random.default_rng(seed)
    X = r.standard_normal((90, 24))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    A, V, O = r.standard_normal((2, 24, d)), 0.4 * r.standard_normal((4, d)), 0.4 * r.standard_normal((2, d))

    def tell(n, lo, hi):
        e = np.array([[*r.choice(np.arange(lo, hi), 2, replace=False), r.integers(4)] for _ in range(n)])
        return np.concatenate([np.c_[e, np.zeros(n, int)], np.c_[e, np.ones(n, int)]])

    def place(t):
        f, g = (t[:, 0], t[:, 1]) if goes_by == "roles" else ts._named(t)
        return X[f] @ A[0] + X[g] @ A[1] + V[t[:, 2]] + O[t[:, 3]] + 0.05 * r.standard_normal((len(t), d))
    return X, tell(200, 0, 60), tell(40, 60, 90), place


def test_sentence_receiver_tells_what_a_noun_does_from_where_it_stands():
    import telepathy_phrase as tp
    import telepathy_sentence as ts
    for goes_by in ("roles", "order"):
        X, shared, test, place = _sentence_world(goes_by)
        S, T = place(shared), place(test)
        Y, z = tp.embed(tp.distances(S, S), tp.distances(T, S), 300)
        got = {f: ts.marks(ts.read([ts.learn(Y, X[:60], shared, f, 4)], [z], X), test) for f in ts.FORMS}
        assert got[goes_by]["both"] > 0.8 and got["mixed"]["both"] > 0.6 and got[goes_by]["verb"] > 0.95
        # learnt from one voice and read in the other: right for a state that goes by role, turned round for one by place
        s, t = shared[:, 3] == 0, test[:, 3] == 1
        gap = S[~s].mean(0) - S[s].mean(0)
        Y1, z1 = tp.embed(tp.distances(S[s], S[s]), tp.distances(T[t] - gap, S[s]), 150)
        k = ts.marks(ts.read([ts.learn(Y1, X[:60], shared[s], "roles", 4)], [z1], X, voices=(0,)), test[t])
        right, turned = (k["both"], k["turned"]) if goes_by == "roles" else (k["turned"], k["both"])
        assert right > 0.6 and turned < 0.05


def test_sentence_extraction_reads_the_plans_tellings_and_goes_on_after_a_failure(tmp_path, monkeypatch):
    import extract_sentences as xs
    import own_pairs as op
    import sentence_set as ss
    ev = [e[:6] for e in ss.events()]                                       # a few events: the reading is the same
    monkeypatch.setattr(ss, "events", lambda: ev)
    readers, broken = {"old": _made_up_reader(1), "new": _made_up_reader(2)}, {"new"}

    def opener(repo, revision):
        if repo in broken:
            raise OSError("not in the cache")
        return (*readers[repo], {"repo": repo, "revision": revision, "layer": 7, "n_layers": 12}, lambda: None)
    wl = ss.words()

    def stored(name):
        return np.stack([xs.read_word(*readers[name], wl[i]) for i in op.SINGLES])
    todo = [("old", "old", "r1", 7), ("new", "new", "r2", None)]
    m = xs.run(tmp_path, opener, stored, todo)
    assert m["written"] is False and list(m["failed"]) == ["new"] and not (tmp_path / xs.OUT_FILES[0]).exists()
    broken.clear()
    m = xs.run(tmp_path, opener, stored, todo)
    assert m["written"] is True and m["control_ok"] is True and not m["failed"]
    assert m["models"]["new"]["fresh"] is True and m["models"]["old"]["fresh"] is False
    a, b, v, voice = (int(i) for i in ss.tellings(ev[1])[7])
    want = [xs._unit(readers["new"][1](readers["new"][0](x))[-1]) for x in ss.texts(wl[a], ss.VERBS[v], wl[b], voice)]
    with np.load(tmp_path / xs.OUT_FILES[1]) as z, np.load(tmp_path / xs.OUT_FILES[2]) as w:
        for tag, full in (("test", np.mean(want, 0)), ("one", want[0])):
            got = op.unpack(z[f"{tag}|new|q"], z[f"{tag}|new|lo"], z[f"{tag}|new|step"])
            assert np.abs(got[7] - full).max() < 0.02
        assert w["old|q"].shape[0] == 96 and w["new|q"].shape[0] == 672
    off = xs.run(tmp_path / "c", opener, lambda n: np.roll(stored(n), 1, axis=0), todo[:1])
    assert off["control_ok"] is False


def test_sentence_plan_tests_models_no_study_here_has_read():
    import extract_sentences as xs
    import run_sentence as rs
    fresh = [f[0] for f in xs.FRESH]
    read = {m[0] for m in xs.xo.models()}
    assert len(fresh) == 6 and not set(fresh) & read and len({rs.FAMILY[m] for m in fresh}) == 6
    assert not {f[1] for f in xs.FRESH} & {m[1] for m in xs.xo.models()} and all(len(f[2]) == 40 for f in xs.FRESH)
    after = {f"RESULT_telepathy_v1_{s}_2026_12_25.md" for s in ("sentence", "vocab", "signals", "swap", "scenes", "unexplained",
                                                                "retry")}
    after |= {f"RESULT_telepathy_v1_{s}_2026_12_26.md" for s in ("strangers", "once")}
    after.add("RESULT_telepathy_v1_trust_2026_12_27.md")
    after |= {f"RESULT_telepathy_v1_{s}_2026_12_28.md" for s in ("sure", "ask", "what", "room", "telephone")}
    for p in TV1.glob("RESULT_*.md"):
        if p.name not in after:
            text = p.read_text(encoding="utf-8")
            assert not [m for m in fresh if m in text], p.name


def test_sentence_spelling_control_knows_letters_and_nothing_else():
    import run_sentence as rs
    import sentence_set as ss
    shared, vocab = rs.spelled()
    assert shared.shape[0] == 192 and vocab.shape[0] == 288 and np.allclose((vocab ** 2).sum(1), 1)
    w = [ss.words()[i] for i in ss.vocabulary()]
    G = vocab @ vocab.T - 2 * np.eye(len(w))
    near = [w[int(j)] for j in G.argmax(1)]
    assert np.mean([len(set(a.lower()) & set(b.lower())) >= 2 for a, b in zip(w, near)]) > 0.9


# ---- a whole vocabulary -----------------------------------------------------------------------------------------------

def test_vocab_set_is_every_word_on_record_and_nothing_picked():
    import vocab_set as vs
    wl = vs.words()
    pool = json.loads((ROOT / "papers/disjoint-worlds/concept_pool.json").read_text(encoding="utf-8"))["eligible"]["words"]
    assert len(wl) == 5463 and len({w.lower() for w in wl}) == 5463 and set(pool) <= {w.lower() for w in wl}
    assert len(vs.anchors()) == 288 and len(vs.others()) == 5175 and not set(vs.anchors()) & set(vs.others())
    g = vs.groups()
    assert sorted(np.concatenate(list(g.values())).tolist()) == list(range(5175)) and len(g["hand_written"]) == 288
    assert len(set(vs.short())) == 64 and vs.N_SHORT * vs.BITS == 8 * 32


def _vocab_pair(n=700, d=40, noise=0.3, seed=3):
    """Two made-up models' distances to the 288 anchors, the second seen through a turn."""
    import extract_vocab as xv
    r = np.random.default_rng(seed)
    Z = r.standard_normal((576 + n, d))
    turn = np.linalg.qr(r.standard_normal((d, d)))[0]
    return [xv.unpack(xv.pack(xv.near((Z + noise * r.standard_normal(Z.shape)) @ q))) for q in (np.eye(d), turn)]


def test_vocab_receiver_names_words_from_distances_and_needs_its_dictionary():
    import telepathy_vocab as tv
    import vocab_set as vs
    a, b = _vocab_pair()
    A, O = vs.anchors(), np.setdiff1d(np.arange(len(a)), vs.anchors())
    order = np.random.default_rng(1).permutation(288)                       # the sender keeps its anchors in its own order
    G, W = b[A][:, order][order], b[O][:, order]
    m = tv.learn(a[A][:, order][order], tv.products(G), tv.products(W))
    k = tv.ranks(tv.scores(m, a[O][:, order]))
    assert (k == 0).mean() > 0.95
    wrong = tv.learn(a[A], tv.products(G), tv.products(W))                  # the same tables, matched wrongly
    assert (tv.ranks(tv.scores(wrong, a[O])) == 0).mean() < 0.02
    # a message on a 16-step grid takes 16 values, and still says a good deal
    q = tv.short(m["table"], a[O][:, order], 4)
    assert len(np.unique(q)) == 16 and (tv.ranks(tv.scores(m, q)) == 0).mean() > 0.5


def test_vocab_list_curve_is_the_share_right_on_shorter_lists():
    import run_vocab as rv
    r = np.random.default_rng(0)
    rank = r.integers(0, 12, size=400) * (r.random(400) < 0.6)
    got = rv.list_curve(rank, 400, (50, 1000))
    beat = [[(r.permutation(399)[:49] >= k).all() for _ in range(40)] for k in rank]
    assert list(got) == ["50"] and abs(got["50"] - np.mean(beat)) < 0.02


def test_vocab_extraction_groups_by_length_and_keeps_only_distances(tmp_path):
    import extract_pairs_own as xo
    import extract_reps_clean as ext
    import extract_vocab as xv
    import own_pairs as op
    import vocab_set as vs
    wl = vs.words()[:640]
    readers, broken, sizes = {"old": _made_up_reader(1), "new": _made_up_reader(2)}, {"new"}, []

    def opener(repo, revision, dtype):
        if repo in broken:
            raise OSError("not in the cache")
        enc, read = readers[repo]

        def many(batch):
            assert len({len(x) for x in batch}) == 1                         # nothing is padded
            sizes.append(len(batch))
            return np.stack([read(x)[-1] for x in batch])
        return enc, many, {"repo": repo, "revision": revision, "layer": 7, "n_layers": 12, "dtype": dtype}, lambda: None

    def word(name, w):
        enc, read = readers[name]
        return np.mean([xo._unit(read(enc(t.format(w=w)))[-1]) for t in ext.TEMPLATES[1:]], 0)
    todo = [("old", "old", "r1", "float16", 7), ("new", "new", "r2", "float32", None)]
    stored = lambda n: np.stack([word(n, wl[i]) for i in op.SINGLES])        # noqa: E731
    m = xv.run(tmp_path, opener, stored, todo, wl)
    assert list(m["failed"]) == ["new"] and list(m["models"]) == ["old"] and max(sizes) == xv.BATCH
    broken.clear()
    m = xv.run(tmp_path, opener, stored, todo, wl)
    assert not m["failed"] and m["models"]["new"]["fresh"] is True and "against_stored_words" not in m["models"]["new"]
    assert m["models"]["old"]["against_stored_words"]["ok"] and m["models"]["new"]["together_against_alone"]["ok"]
    X = np.stack([word("new", w) for w in wl])
    with np.load(tmp_path / "vocab_new.npz") as z:
        assert list(z.files) == ["near"] and z["near"].shape == (640, 288)
        D = xv.unpack(z["near"])
    A = vs.anchors()
    U = xv.unit(X - X[A].mean(0))
    assert np.abs(D ** 2 - ((U[:, None, :] - U[A][None]) ** 2).sum(-1)).max() < 2e-4
    bad = xv.run(tmp_path / "c", opener, lambda n: np.roll(stored(n), 1, axis=0), todo[:1], wl)
    assert bad["models"]["old"]["against_stored_words"]["ok"] is False


# ---- the kit for an outside rerun -------------------------------------------------------------------------------------

def test_rerun_kit_tells_a_match_from_a_change():
    import copy
    import rerun
    old = json.loads((TV1 / "receipt_own.json").read_text(encoding="utf-8"))
    same = rerun.compare(old, copy.deepcopy(old))
    assert same["matches"] and same["n_missing"] == 0 and same["largest_difference"] == 0.0 and same["n_numbers"] > 1000
    small = copy.deepcopy(old)
    small["result"]["held_out"]["n_rows"] += 1
    c = rerun.compare(old, small)
    assert c["matches"] and c["largest_difference"] == 1.0 and c["largest_at"] == "result.held_out.n_rows"
    for change in ({"verdict": "OTHER"}, {"gates": {**old["gates"], "G_ctrl": False}}, {"result": {}}):
        assert not rerun.compare(old, {**old, **change})["matches"]


def test_rerun_kit_knows_every_study_and_its_locked_files():
    import rerun
    for name, (runner, receipt) in rerun.STUDIES.items():
        assert (TV1 / runner).exists(), name
        if (TV1 / receipt).exists():
            assert rerun.changed(json.loads((TV1 / receipt).read_text(encoding="utf-8"))) == [], name
    assert set(rerun.SETS["main"]) < set(rerun.SETS["all"]) == set(rerun.STUDIES)


# ---- signals of their own ---------------------------------------------------------------------------------------------

def _signal_players(n=240, d=50, seed=2):
    import telepathy_signals as sg
    r = np.random.default_rng(seed)
    Z = r.standard_normal((n, d)) * np.linspace(2.0, 0.3, d)
    game, new = np.arange(180), np.arange(180, n)
    F = [sg.features(Z @ np.linalg.qr(r.standard_normal((d, d)))[0] + 0.1 * r.standard_normal((n, d)), game)
         for _ in range(3)]
    return F, game, new


def test_signals_two_players_name_new_words_and_rote_does_not():
    import telepathy_signals as sg
    (A, B, C), game, new = _signal_players()
    S, H, first, last = sg.play(A, B, game, 16, 16, [1], rounds=500)
    s, I = sg.say(S, A, 16), np.arange(len(new))
    assert first < last and last > 0.9 and s.shape == (240, 16) and s.max() < 16
    assert (sg.name(H, s[new], B[new]) == I).mean() > 0.6                    # chance 1 in 60
    assert (sg.taught(C[game], s[game], C[new], s[new], 16) == I).mean() > 0.6
    noisy = sg.disturb(s[new], 16, 0.5, np.random.default_rng(0))
    assert 0.35 < (noisy != s[new]).mean() < 0.6 and np.array_equal(sg.disturb(s, 16, 0.0, np.random.default_rng(0)), s)
    # a sender whose states belong to other words learns the played ones a little, by rote, and no new one
    A2 = A[np.random.default_rng(3).permutation(len(A))]
    S, H, _, last = sg.play(A2, B, game, 16, 16, [1], rounds=500)
    assert (sg.name(H, sg.say(S, A2, 16)[new], B[new]) == I).mean() < 0.12
    # the same seed gives the same game
    again = [sg.play(A, B, game, 4, 8, [7], rounds=20) for _ in range(2)]
    assert np.array_equal(again[0][0], again[1][0]) and again[0][3] == again[1][3]


def test_signals_cold_reading_gets_strings_and_a_set_of_words_and_no_order():
    import telepathy_signals as sg
    r = np.random.default_rng(5)
    kinds = r.standard_normal((8, 30)) * 2.0
    X = kinds[np.arange(96) // 12] + r.standard_normal((96, 30))             # kinds, as in the word sets
    strings = ((X @ r.standard_normal((30, 256))) > 0).astype(int)           # a code: which side of 256 lines
    order = r.permutation(96)
    pi, q = sg.cold((X @ np.linalg.qr(r.standard_normal((30, 30)))[0])[order], strings, [1], tries=2)
    assert (order[pi] == np.arange(96)).mean() > 0.9 and q > 0.8


def test_signals_words_of_the_game_and_new_words_do_not_meet():
    import run_signals as rg
    game, new = rg.split()
    assert len(game) == 480 and len(new) == 192 and not set(game) & set(new) and set(game) | set(new) == set(range(672))
    names = [f[0] for f in rg.xs.FRESH] + list(rg.rb.HELD)
    group = {m: "fresh" if i < 6 else "set_aside" for i, m in enumerate(names)}
    J = rg.jobs(names, group)
    true = [j for j in J if not j[4]]
    assert sum(group[j[0]] == "fresh" for j in true) == 30 and len(true) == 58 and len(J) == 64
    assert all(len({rg.FAMILY[m] for m in j[:3]}) == 3 and len({group[m] for m in j[:3]}) == 1 for j in J)
    assert len({j[3] for j in true}) == 58 and {j[0] for j in J if j[4]} == set(names[:6])


def test_plans_not_run_yet_can_score_what_their_runners_write():
    """Each runner's zero receipt (inputs that fail the control) and one with every gate at its bar, through the plan."""
    import re as _re
    from styxx.prereg_ci import rescore
    for plan in (PREREG_SENTENCE, PREREG_VOCAB, PREREG_SIGNALS, PREREG_SWAP, PREREG_SCENES):
        text = plan.read_text(encoding="utf-8")
        table = json.loads(_re.search(r"```gates\n(.*?)\n```", text, _re.S).group(1))
        res = {}
        for g in table["gates"].values():
            at, *path, last = [res, *g["metric"].split(".")[1:]]
            for k in path:
                at = at.setdefault(k, {})
            at[last] = g["value"]
        got = rescore(text, {"smoke": False, "result": res})
        assert got["code"] is None and all(got["gates"].values()) and got["verdict"] == table["outcomes"][1]["verdict"]
        runner = _re.search(r"run_[a-z]+", text).group(0)
        src = (TV1 / f"{runner}.py").read_text(encoding="utf-8")
        zero = eval(_re.search(r"zero = (\{.*\})\n", src).group(1))             # the runner's own literal
        for g in table["gates"].values():
            path = g["metric"].split(".")[2:]
            if g["metric"].startswith("result.fresh."):
                at = zero
                for k in path:
                    at = at[k]
                assert at == 0.0


# ---- words first, then sentences --------------------------------------------------------------------------------------

def _small_world(seed=3, n_anchor=24, n_words=40, d=12, n=120):
    """A made-up sender whose tellings are a linear mix of the noun named first, the one named last, verb and voice."""
    r = np.random.default_rng(seed)
    U = r.standard_normal((n_anchor + n_words, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    A, B, V, O = r.standard_normal((d, 20)), r.standard_normal((d, 20)), r.standard_normal((3, 20)), r.standard_normal((2, 20))

    def tell(lo, hi, m):
        t = np.stack([r.integers(lo, hi, m), r.integers(lo, hi, m), r.integers(3, size=m), r.integers(2, size=m)], 1)
        t[:, 1] = np.where(t[:, 0] == t[:, 1], lo + (t[:, 1] - lo + 1) % (hi - lo), t[:, 1])
        f, l = np.where(t[:, 3] == 0, t[:, 0], t[:, 1]), np.where(t[:, 3] == 0, t[:, 1], t[:, 0])
        return t, 4 * U[f] @ A + 4 * U[l] @ B + V[t[:, 2]] + O[t[:, 3]] + 0.05 * r.standard_normal((m, 20))
    s, Y = tell(0, n_anchor, n)
    t, z = tell(n_anchor, n_anchor + n_words, 30)
    t[:, :2] -= n_anchor
    return U[:n_anchor], U[n_anchor:], s, Y, t, z


def test_swap_receiver_is_the_sentence_receiver_of_the_form_kept_and_reads_a_made_up_sender():
    import telepathy_sentence as ts
    import telepathy_swap as sw
    own, words, s, Y, t, z = _small_world()
    m = sw.learn(Y, own @ own.T, words @ own.T, s, 3)
    old = ts.learn(Y, own, s, "order", 3)
    assert abs(m["explained_left_out"] - old["explained_left_out"]) < 1e-9
    assert np.allclose(m["first"], words @ old["slot"]["who", 0], atol=1e-4)
    assert np.allclose(m["last"], words @ old["slot"]["whom", 0], atol=1e-4) and np.allclose(m["rest"], old["rest"], atol=1e-4)
    got = sw.read([m], [z])
    assert (got == ts.read([old], [z], words)).all() and (got == t).all(1).mean() > 0.6
    per = np.random.default_rng(1).permutation(len(words))              # the same list in another order, put back
    m2 = sw.learn(Y, own @ own.T, words[per] @ own.T, s, 3)
    assert (sw.read([m, m2], [z, z], [np.arange(len(words)), np.argsort(per)]) == got).all()


def test_swap_runner_uses_the_two_studies_words_and_sentences_unchanged():
    import run_swap as rw
    import sentence_set as ss
    import vocab_set as vs
    wl, o, t = vs.words(), vs.others(), rw.test_tellings()
    ev = ss.tellings(ss.events()[1])
    assert len(o) == 5175 and (vs.anchors()[:192] == ss.shared_nouns()).all()
    assert [[wl[o[a]], wl[o[b]]] for a, b in t[:, :2]] == [[ss.words()[a], ss.words()[b]] for a, b in ev[:, :2]]
    assert (t[:, 2:] == ev[:, 2:]).all() and not set(ss.shared_nouns()) & set(o[t[:, :2]].ravel())
    lab = np.random.default_rng(0).permutation(5175)
    assert rw.marks(rw.said(np.column_stack([np.argsort(lab)[t[:, :2]], t[:, 2:]]), lab), t)["whole"] == 1.0


# ---- the runs of 2026-12-25 -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, plan", [("sentence", PREREG_SENTENCE), ("vocab", PREREG_VOCAB),
                                        ("signals", PREREG_SIGNALS), ("swap", PREREG_SWAP),
                                        ("scenes", PREREG_SCENES), ("unexplained", PREREG_UNEXPLAINED),
                                        ("retry", PREREG_RETRY), ("strangers", PREREG_STRANGERS),
                                        ("once", PREREG_ONCE), ("trust", PREREG_TRUST), ("sure", PREREG_SURE),
                                        ("ask", PREREG_ASK), ("what", PREREG_WHAT), ("room", PREREG_ROOM)])
def test_december_25_receipts_are_the_sealed_tables_reading_of_their_numbers(name, plan):
    from styxx.prereg_ci import rescore
    rec = json.loads((TV1 / f"receipt_{name}.json").read_text(encoding="utf-8"))
    sc = rescore(plan.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None and (sc["verdict"], sc["gates"]) == (rec["verdict"], rec["gates"])
    assert rec["smoke"] is False and rec["locked_sha256"] == _locked(plan)
    if name in ("ask", "what"):                             # these go on from the lists of `sure`, whose control stands for them
        on = TV1 / "receipt_sure.json"
        assert rec["lists_from"]["sha256"] == hashlib.sha256(on.read_bytes()).hexdigest()
        assert json.loads(on.read_text(encoding="utf-8"))["result"]["control"]["ok"] == 1
    elif name == "room":                                    # this one goes on from what two receipts stored, and its control is a gate
        assert len(rec["goes_on_from_sha256"]) == 4 and rec["gates"]["G_ctrl"]
    else:
        assert rec["result"]["control"]["ok"] == 1
    for f, h in {**rec.get("arrays_sha256", {}), **rec.get("goes_on_from_sha256", {})}.items():
        assert hashlib.sha256((TV1 / f).read_bytes()).hexdigest() == h, f
    text = (TV1 / plan.name.replace("PREREG", "RESULT")).read_text(encoding="utf-8")
    assert f"## verdict: `{rec['verdict']}`" in text and "Outside reruns: 0" in text


def test_sentence_write_up_says_it_missed_and_by_how_much():
    r = json.loads((TV1 / "receipt_sentence.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / "checks_after_sentence.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_sentence_2026_12_25.md").read_text(encoding="utf-8")
    assert [g for g, ok in r["gates"].items() if not ok] == ["G_both", "G_every"]
    r = r["result"]
    for x in (r["home"]["fresh"]["both"], r["fresh"]["both"], r["fresh"]["passive_right_way"], r["fresh"]["both_min"],
              r["chorus"]["fresh"]["both"], r["chorus"]["fresh"]["both_min"], r["held_out"]["both"], r["one_pass"]["fresh"]["both"],
              r["one_voice_learned"]["fresh"]["active"]["right_way"], r["one_voice_learned"]["fresh"]["passive"]["right_way"],
              r["dictionary_right"]["fresh"], c["with_the_true_dictionary"]["both"],
              c["find_both_nouns_and_guess_the_roles"]):
        assert f"{x:.3f}" in text, x
    assert "The bar was 0.25" in text and "A near miss is a\nmiss" in text and "places, not roles" in text
    assert abs(c["recount"]["both"] - r["fresh"]["both"]) < 1e-4 and r["form_kept_on_practice_models"] == "order"


def test_vocab_write_up_states_the_receipts_figures_and_what_it_is_not():
    r = json.loads((TV1 / "receipt_vocab.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / "checks_after_vocab.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_vocab_2026_12_25.md").read_text(encoding="utf-8")
    assert all(r["gates"].values())
    r = r["result"]
    for x in (r["fresh"]["top1"], r["fresh"]["top1_min"], r["fresh"]["top10"], r["short"]["fresh"]["top1"], r["above_spelling"],
              r["chorus"]["fresh"]["top1"], r["spelling"]["fresh"]["top1"], r["true_dictionary"]["fresh"]["top1"],
              r["set_aside"]["top1"], *r["list_curve"]["fresh"].values(), *r["fewer_anchors"]["fresh"].values()):
        assert f"{x:.3f}" in text, x
    assert "**an open vocabulary.**" in text and abs(c["recount"]["all"] - r["fresh"]["top1"]) < 1e-4


def test_signals_write_up_states_the_receipts_figures_and_what_learned():
    r = json.loads((TV1 / "receipt_signals.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_signals_2026_12_25.md").read_text(encoding="utf-8")
    assert all(r["gates"].values())
    f = r["result"]["fresh"]
    for x in (f["new"], f["new_min"], f["short"]["new"], f["cold"], f["game_first"], f["game_last"], f["cold_letters"],
              f["taught_letters"], f["cold_then_the_rest"], *f["noise"].values(), *f["lost"].values(), *f["taught"].values(),
              r["result"]["scrambled_sender"]["new"], r["result"]["scrambled_sender"]["cold"]):
        assert f"{x:.3f}" in text, x
    rows = [x for x in r["result"]["rows"] if x["group"] == "fresh" and not x["scrambled"]]
    assert sum(x["cold"] >= 0.5 for x in rows) == 19 and "In 19 it gets at least half" in text
    assert "Not the language models" in text and "The listener knew the set" in text


def test_swap_write_up_states_the_receipts_figures_the_miss_and_the_second_look():
    r = json.loads((TV1 / "receipt_swap.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / "checks_after_swap.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_swap_2026_12_25.md").read_text(encoding="utf-8")
    assert [g for g, ok in r["gates"].items() if not ok] == ["G_every"]
    r = r["result"]
    for x in (r["fresh"]["whole"], r["fresh"]["whole_min"], r["above_no_swap"], r["above_spelling"],
              r["one_pass"]["fresh"]["whole"], r["chorus"]["fresh"]["whole"], r["chorus"]["fresh"]["whole_min"],
              r["without_the_swap"]["fresh"]["whole"], r["own_names"]["fresh"]["whole"], r["noun_names_right"]["fresh"],
              r["true_dictionary"]["fresh"]["whole"], r["spelling"]["fresh"]["whole"], r["set_aside"]["whole"],
              c["missed_for_another_of_the_96"]):
        assert f"{x:.3f}" in text, x
    assert abs(c["recount"] - r["fresh"]["whole"]) < 1e-4 and c["largest_gap_in_one_pair"] == 0
    assert "This is a second look at messages that missed" in text and "What it brings is the names" in text
    low = sorted((p["mean"]["whole"], x["a"]) for x in r["rows"] if x["group"] == "fresh" for p in x["pairs"])[:5]
    assert {a for _, a in low} == {"Qwen3-0.6B"}


# ---- new sentences and scenes -----------------------------------------------------------------------------------------

def test_scene_set_uses_nouns_no_sentence_here_has_used_and_every_slot_alike():
    import scene_set as sc
    import vocab_set as vs
    assert len(sc.NOUNS) == len(set(sc.NOUNS)) == 96 and sc.noun_positions().min() >= 672
    assert [vs.words()[i] for i in sc.noun_positions()] == sc.NOUNS
    s, t = sc.scenes()
    assert s.shape == (3072, 5) and t.shape == (192, 5) and sc.events().shape == (192, 3)
    for rows, n, each in ((s[:, :3], 192, 16), (t[:, :3], 96, 2), (sc.events()[:, :2], 96, 2)):
        assert all(len(set(x)) == rows.shape[1] for x in rows.tolist())
        assert all((np.bincount(rows[:, j], minlength=n) == each).all() for j in range(rows.shape[1]))
    assert (np.bincount(s[:, 3]) == 192).all() and (np.bincount(s[:, 4]) == 768).all()
    assert sc.scene_text("painter", "pushed", "bottle", "temple", 1) == \
        "they said the painter pushed the bottle near the temple today"


def test_scene_extraction_reads_the_plans_sentences_and_goes_on_after_a_failure(tmp_path, monkeypatch):
    import extract_scenes as xc
    import extract_sentences as xs
    import own_pairs as op
    import scene_set as sc
    import sentence_set as ss
    seen, ids = [], {}
    vec = np.random.default_rng(0).standard_normal((4000, 16))

    def opener(repo, revision):
        if repo == "broken":
            raise RuntimeError("cannot open")

        def encode(text):
            seen.append(text)
            return [ids.setdefault(w, len(ids)) for w in text.split()]

        def read(x):                                    # a state that depends on every word and where it stands
            return np.cumsum(vec[x] * (1 + np.arange(len(x)))[:, None], 0)
        return encode, read, {"repo": repo, "revision": revision, "layer": 3, "n_layers": 5}, lambda: None
    encode, read, _, _ = opener("a", "r")
    wl = ss.words()
    old = np.stack([xs.read_telling(encode, read, wl, t).mean(0) for t in ss.tellings(ss.events()[0])[xc.CHECKED]])
    seen.clear()
    meta = xc.run(tmp_path, opener, lambda name: old, [("a", "a", "r", 3), ("b", "broken", "r", 3)], accept_missing=True)
    assert meta["control_ok"] and list(meta["models"]) == ["a"] and "cannot open" in meta["failed"]["b"]
    assert len(seen) == 5472 and all(x.endswith(" today") for x in seen)
    assert seen[96] == "the {} {} the {} today".format(*(sc.NOUNS[i] for i in sc.events()[0][:1]),
                                                       ss.VERBS[sc.events()[0][2]], sc.NOUNS[sc.events()[0][1]])
    with np.load(tmp_path / "scene_shared.npz") as z, np.load(tmp_path / "scene_test.npz") as t:
        S = op.unpack(*(z[f"a|{k}"] for k in ("q", "lo", "step")))
        assert S.shape == (3072, 16)
        assert {k: t[f"{k}|a|q"].shape for k in ("new", "new_one", "scene", "scene_one")} == \
            {"new": (384, 16), "new_one": (384, 16), "scene": (192, 16), "scene_one": (192, 16)}
        a, b, c, v, o = sc.scenes()[0][7]
        own = [wl[i] for i in ss.shared_nouns()]
        want = xc.last(encode, read, sc.scene_text(own[a], ss.VERBS[v], own[b], own[c], o))
        assert (want @ S[7]) / np.linalg.norm(S[7]) > 0.999
    n = len(seen)
    meta = xc.run(tmp_path, opener, lambda name: old, [("a", "a", "r", 3), ("b", "b", "r", 3)])
    assert meta["written"] and list(meta["models"]) == ["a", "b"] and len(seen) == n + 5472
    bad = xc.run(tmp_path / "x", opener, lambda name: old[::-1], [("a", "a", "r", 3)])
    assert not bad["control_ok"]
    assert [m[0] for m in xc.models()] == [f[0] for f in xs.FRESH] + list(xc.xv.SET_ASIDE)


def test_scene_receiver_finds_the_best_three_of_a_short_list():
    import scene_set as sc
    import telepathy_scene as tc
    r = np.random.default_rng(3)
    U = r.standard_normal((192 + 24, 20))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    A, V, O = r.standard_normal((3, 20, 60)), 0.5 * r.standard_normal((16, 60)), 0.3 * r.standard_normal((4, 60))
    s = sc.scenes()[0]
    Y = 2 * sum(U[s[:, j]] @ A[j] for j in range(3)) + V[s[:, 3]] + O[s[:, 4]] + 0.5 * r.standard_normal((len(s), 60))
    t = np.array([[*r.permutation(24)[:3], r.integers(16), 0] for _ in range(12)])
    z = 2 * sum(U[192 + t[:, j]] @ A[j] for j in range(3)) + V[t[:, 3]] + O.mean(0) + 1.5 * r.standard_normal((12, 60))
    m = tc.learn(Y, U[:192] @ U[:192].T, U[192:] @ U[:192].T, s, 16)
    got, q = tc.read([m], [z]), (z - m["mean"]) @ m["L"] - m["opening"].mean(0)
    P = m["parts"]
    for i in range(12):
        best = (np.inf, None)
        for v in range(16):
            x = q[i] - m["verb"][v]
            T = ((x - P[0][:, None, None] - P[1][None, :, None] - P[2][None, None]) ** 2).sum(-1)
            for k in range(24):
                T[k, k, :] = T[k, :, k] = T[:, k, k] = np.inf
            k = np.unravel_index(int(T.argmin()), T.shape)
            best = min(best, (float(T[k]), (*map(int, k), v)))
        assert tuple(got[i]) == best[1]
    assert tc.marks(got, t[:, :4])["two_or_more"] > 0.5


def test_scenes_write_up_states_the_receipts_figures_and_who_cannot_do_it():
    r = json.loads((TV1 / "receipt_scenes.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / "checks_after_scenes.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_scenes_2026_12_25.md").read_text(encoding="utf-8")
    assert all(r["gates"].values())
    n, s = r["result"]["new"], r["result"]["scenes"]
    alone = {x["a"]: x["own_names"]["mean"]["whole"] for x in s["rows"]}
    for x in (n["fresh"]["whole"], n["fresh"]["whole_min"], n["above_no_swap"], n["chorus"]["fresh"]["whole"],
              n["chorus"]["fresh"]["whole_min"], n["without_the_swap"]["fresh"]["whole"], n["spelling"]["fresh"]["whole"],
              n["one"]["fresh"]["whole"], n["own_names"]["fresh"]["whole"], s["fresh"]["whole"], s["fresh"]["whole_min"],
              s["fresh"]["near"], s["fresh"]["who"], s["fresh"]["whom"], s["fresh"]["two_or_more"], s["above_spelling"],
              s["chorus"]["fresh"]["whole"], s["chorus"]["fresh"]["whole_min"], s["without_the_swap"]["fresh"]["whole"],
              s["spelling"]["fresh"]["whole"], s["one"]["fresh"]["whole"], alone["Qwen3-0.6B"], alone["gemma-3-1b"],
              alone["pythia-1.4b"], alone["gpt2-medium"]):
        assert f"{x:.3f}" in text or f"{x + 1e-9:.3f}" in text, x
    assert "not every pair can do this" in text and "It brings the names" in text
    assert "At 0.5 this reading would have missed" in text
    for part, rec in (("new", n), ("scenes", s)):
        assert abs(c[part]["recount"] - rec["fresh"]["whole"]) < 0.002


# ---- nothing explained ------------------------------------------------------------------------------------------------

def _two_readers(n, m, both, seed=5):
    """Two made-up models that write a sentence as a private linear mix of its two nouns, verb and voice, and lists cut from
    the shared sentences with `both` in common. The later noun weighs more and the verb and voice little, as in the real models: with
    equal weights a list is matched just as well with every sentence taken for its twin in the other voice."""
    import run_sentence as rs
    import telepathy_phrase as tp
    r = np.random.default_rng(seed)
    t, p = rs.tables()[0], r.permutation(1536)
    ia, ib = p[:n], r.permutation(np.concatenate([p[:both], p[n:n + m - both]]))
    U = r.standard_normal((288, 24))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    side = []
    for rows in (ia, ib):
        A = np.eye(24, 80) + 0.15 * r.standard_normal((2, 24, 80))
        Q = np.linalg.qr(r.standard_normal((80, 80)))[0]
        V, O = 0.06 * r.standard_normal((16, 80)), 0.06 * r.standard_normal((2, 80))
        x = t[rows]
        f, l = np.where(x[:, 3] == 0, x[:, 0], x[:, 1]), np.where(x[:, 3] == 0, x[:, 1], x[:, 0])
        S = (0.5 * U[f] @ A[0] + U[l] @ A[1] + V[x[:, 2]] + O[x[:, 3]] + 0.04 * r.standard_normal((len(x), 80))) @ Q
        W = (U @ np.eye(24, 80) + 0.02 * r.standard_normal((288, 80))) @ Q
        D = tp.distances(S, S)
        side.append((D, tp.distances(W, W), tp.distances(S, W), tp.embed(D, D[:1], 80)[0]))
    return t, ia, ib, U[:192] @ U[:192].T, side


@pytest.mark.parametrize("n, m, both", [(600, 600, 600), (800, 800, 400)])
def test_unexplained_labels_a_list_nobody_explained_and_says_what_is_on_both(n, m, both):
    import telepathy_unexplained as tu
    t, ia, ib, G, (a, b) = _two_readers(n, m, both)
    r = np.random.default_rng(1)
    to, sure, seeds = tu.match(tu.towards(*a[:3]), tu.towards(*b[:3]), a[3], b[3], G, t[ib], 16, r)
    got, keep = tu.teach(a[3], G, t[ib][to], sure > -9, seeds, 16, r, rounds=3)
    right, common = (got == t[ia]).all(1), np.isin(ia, ib)
    assert (ib[to] == ia)[common].mean() > 0.95 and right.mean() > 0.9
    assert common.all() or ((keep == common).mean() > 0.95 and right[~common].mean() > 0.85)


def test_unexplained_reads_nothing_when_nothing_is_in_common():
    import telepathy_unexplained as tu
    t, ia, ib, G, (a, b) = _two_readers(600, 600, 0)
    r = np.random.default_rng(1)
    to, sure, seeds = tu.match(tu.towards(*a[:3]), tu.towards(*b[:3]), a[3], b[3], G, t[ib], 16, r)
    assert not np.isin(ia, ib).any() and (t[ib][to] == t[ia]).all(1).mean() == 0.0


def test_unexplained_mends_a_dictionary_from_the_words_it_names():
    import telepathy_unexplained as tu
    r = np.random.default_rng(2)
    X, A = r.standard_normal((900, 12)), r.standard_normal((60, 12))
    near = np.sqrt(((X[:, None] - A[None]) ** 2).sum(-1))
    q, h = r.permutation(900), r.permutation(60)            # the receiver's anchor h[i] is the sender's anchor i
    theirs = near + 0.05 * r.standard_normal(near.shape)
    mine = np.empty_like(near)
    mine[:, h] = near + 0.05 * r.standard_normal(near.shape)
    bad = h.copy()
    bad[:12] = np.roll(bad[:12], 1)

    def names(pi):
        return -((theirs[q][:, None] - mine[None][:, :, pi]) ** 2).sum(-1)
    assert (bad == h).mean() == 0.8 and (tu.mend(names, theirs[q], mine, bad) == h).all()
    assert (np.sort(tu.one_to_one(r.standard_normal((30, 30)))) == np.arange(30)).all()
    x = np.concatenate([r.normal(0, 1, 300), r.normal(9, 1, 80)])
    assert 2 < tu.split(x) < 8


def test_unexplained_lists_are_cut_as_the_plan_says_and_the_told_reader_uses_the_same_ones():
    import run_unexplained as ru
    ru._W.update(names=[f"m{i}" for i in range(6)])
    for k, (n, m, both) in ru.LISTS.items():
        a, b = ru.lists(k, "m1", "m4")
        assert (len(a), len(b), len(set(a) & set(b))) == (n, m, both) and len(set(a)) == n and len(set(b)) == m
        assert (a == ru.lists(k, "m1", "m2")[0]).all() and (not both or not (b[:both] == a[:both]).all())


def test_unexplained_write_up_states_the_receipts_figures_and_the_pairs_that_read_nothing():
    r = json.loads((TV1 / "receipt_unexplained.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / "checks_after_unexplained.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_unexplained_2026_12_25.md").read_text(encoding="utf-8")
    assert all(r["gates"].values())
    assert hashlib.sha256((TV1 / "receipt_unexplained_said.npz").read_bytes()).hexdigest() == r["said_sha256"]
    r = r["result"]
    for k in ("same", "half", "quarter"):
        for x in (r[k]["read"]["whole"], r[k]["read"]["whole_min"], r[k]["told"]["whole"], r[k]["found"], r[k]["kept_right"],
                  r[k]["chorus"]["whole"], *([r[k]["never_read_right"]] if k != "same" else [])):
            assert f"{x:.3f}" in text, (k, x)
        assert abs(c[k]["messages_whole"] - r[k]["read"]["whole"]) < 1e-5
        assert abs(c[k]["labels"]["right"] - r[k]["labels_right"]) < 1e-3
    lost = [x for x in r["half"]["rows"] if x["read"]["whole"] == 0]
    assert len(lost) == 4 and all("Qwen3-0.6B" in (x["a"], x["b"]) for x in lost)
    assert "four of the 30 pairs read nothing at all" in text and "It is not two strangers" in text
    old = json.loads((TV1 / "practice_unexplained.json").read_text(encoding="utf-8"))
    assert old["group"] == "set_aside" and "not a receipt" in old["note"] and "prereg" not in old


# ---- a receiver that knows when it has understood ---------------------------------------------------------------------

def _two_scene_readers(both, n=600, seed=8):
    """Two made-up models that write a scene as a private linear mix of its three nouns, verb and opening, and two lists of
    `n` shared scenes with `both` in common. The later noun weighs more, as in the real models."""
    import scene_set as sc
    import telepathy_phrase as tp
    r = np.random.default_rng(seed)
    t, p = sc.scenes()[0], r.permutation(3072)
    ia, ib = p[:n], r.permutation(np.concatenate([p[:both], p[n:2 * n - both]]))
    U = r.standard_normal((288, 24))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    side = []
    for rows in (ia, ib):
        A = np.eye(24, 80) + 0.15 * r.standard_normal((3, 24, 80))
        Q = np.linalg.qr(r.standard_normal((80, 80)))[0]
        V, O = 0.06 * r.standard_normal((16, 80)), 0.04 * r.standard_normal((4, 80))
        x = t[rows]
        S = sum(w * U[x[:, j]] @ A[j] for j, w in enumerate((0.45, 0.65, 1.0))) + V[x[:, 3]] + O[x[:, 4]]
        S = (S + 0.03 * r.standard_normal((n, 80))) @ Q
        W = (U @ np.eye(24, 80) + 0.02 * r.standard_normal((288, 80))) @ Q
        D = tp.distances(S, S)
        side.append(((D, tp.distances(W, W), tp.distances(S, W)), tp.embed(D, D[:1], 80)[0]))
    return t, ia, ib, U[:192] @ U[:192].T, side


def test_retry_says_it_has_understood_when_it_has_and_labels_the_scenes():
    import telepathy_retry as tr
    t, ia, ib, G, ((a, A), (b, B)) = _two_scene_readers(400)
    best, agreed, understood, tried = tr.attempts(a, b, A, B, G, t[ib], 16, 1)
    common = np.isin(ia, ib)
    assert understood and agreed >= tr.AGREE and tr.AT_LEAST <= len(tried) <= tr.ATTEMPTS
    assert (ib[best["to"]] == ia)[common].mean() > 0.9 and best["sense"] == max(x["sense"] for x in tried)
    got, keep = tr.teach(A, B, G, t[ib], best["to"], best["sure"], best["seeds"], 16, 1, rounds=3)
    ok = (got[:, :4] == t[ia][:, :4]).all(1)
    assert ok[common].mean() > 0.9 and ok[~common].mean() > 0.8 and (keep == common).mean() > 0.9


def test_retry_says_it_has_not_understood_when_there_is_nothing_to_understand(monkeypatch):
    import telepathy_retry as tr
    monkeypatch.setattr(tr, "ATTEMPTS", 5)
    s = tr.settings()
    monkeypatch.setattr(tr, "settings", lambda: s[:5])
    t, ia, ib, G, ((a, A), (b, B)) = _two_scene_readers(0)
    best, agreed, understood, tried = tr.attempts(a, b, A, B, G, t[ib], 16, 1)
    assert not understood and agreed < tr.AGREE and len(tried) == 5 and not np.isin(ia, ib).any()


def test_retry_reader_finds_the_label_a_full_search_finds():
    import scene_set as sc
    import telepathy_retry as tr
    import telepathy_scene as tc
    r = np.random.default_rng(4)
    U = r.standard_normal((192, 16))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    s = sc.scenes()[0]
    A, V, O = r.standard_normal((3, 16, 50)), 0.5 * r.standard_normal((16, 50)), 0.3 * r.standard_normal((4, 50))
    Y = 2 * sum(U[s[:, j]] @ A[j] for j in range(3)) + V[s[:, 3]] + O[s[:, 4]] + 0.4 * r.standard_normal((len(s), 50))
    m = tc.learn(Y[:2000], U @ U.T, U @ U.T, s[:2000], 16)
    got, far = tr.read(m, Y[2000:])
    true = s[2000:]
    here = (((Y[2000:] - m["mean"]) @ m["L"] - tr.spots(m, true)) ** 2).sum(1)
    assert (got == true).all(1).mean() > 0.9 and (far <= here + 1e-3).mean() > 0.98
    assert all(len(set(x)) == 3 for x in got[:, :3])


def test_retry_write_up_states_the_receipts_figures_and_the_miss():
    r = json.loads((TV1 / "receipt_retry.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / "checks_after_retry.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_retry_2026_12_25.md").read_text(encoding="utf-8")
    assert [k for k, v in r["gates"].items() if not v] == ["G_same"]
    assert hashlib.sha256((TV1 / "receipt_retry_said.npz").read_bytes()).hexdigest() == r["said_sha256"]
    r = r["result"]
    for k in ("same", "half", "quarter"):
        for x in (r[k]["understood"], r[k]["read"]["whole"], r[k]["told"]["whole"], r[k]["found"], r[k]["found_first"],
                  r[k]["chorus"]["whole"], c[k]["every_twelfth_message"]["again"]):
            assert f"{x:.3f}" in text, (k, x)
    lost = [x for x in r["rows"] if x["lists"] == "same" and not x["understood"]]
    assert len(lost) == 8 and all("Qwen3-0.6B" in (x["a"], x["b"]) for x in lost)
    assert sum(x["right_about_itself"] for x in r["rows"]) == 118 and r["claimed_and_wrong"] == 0
    assert "22 of 30 pairs" in text and "0.733 against a bar of 0.8" in text and "Five result gates of six" in text
    old = json.loads((TV1 / "practice_retry.json").read_text(encoding="utf-8"))
    assert old["group"] == "set_aside" and "not a receipt" in old["note"] and "prereg" not in old


# ---- two strangers: no sentence in common ------------------------------------------------------------------------------

def _two_strangers(n_events=383, seed=6):
    """Two made-up models as in `_two_readers`, whose lists tell different events, each in both voices."""
    import run_sentence as rs
    import telepathy_phrase as tp
    import telepathy_unexplained as tu
    r = np.random.default_rng(seed)
    t = rs.tables()[0]
    ev = np.unique(t[:, :3], axis=0, return_inverse=True)[1].ravel()
    p = r.permutation(ev.max() + 1)
    U = r.standard_normal((288, 24))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    V, O = 0.12 * r.standard_normal((16, 80)), 0.12 * r.standard_normal((2, 80))
    mix, side = np.eye(24, 80) + 0.15 * r.standard_normal((2, 24, 80)), []
    for part in (p[:n_events], p[n_events:2 * n_events]):
        rows = r.permutation(np.flatnonzero(np.isin(ev, part)))
        x, Q = t[rows], np.linalg.qr(r.standard_normal((80, 80)))[0]
        f, l = np.where(x[:, 3] == 0, x[:, 0], x[:, 1]), np.where(x[:, 3] == 0, x[:, 1], x[:, 0])
        own = [m + 0.04 * r.standard_normal(m.shape) for m in (mix[0], mix[1], V, O)]
        verb = own[2][x[:, 2]] * np.where(x[:, 3] == 0, 1.1, 0.9)[:, None]
        S = (0.5 * U[f] @ own[0] + U[l] @ own[1] + verb + own[3][x[:, 3]] + 0.03 * r.standard_normal((len(x), 80))) @ Q
        W = (U @ np.eye(24, 80) + 0.02 * r.standard_normal((288, 80))) @ Q
        D, far = tp.distances(S, S), tp.distances(S, W)
        side.append((x, (tp.embed(D, D[:1], 80)[0], tu.towards(D, tp.distances(W, W), far), far)))
    return U[:192] @ U[:192].T, side


def test_strangers_work_out_a_list_with_nothing_in_common_and_not_with_the_anchors_dealt_at_random():
    import telepathy_strangers as st
    G, ((true, a), (tell, b)) = _two_strangers()
    assert not {tuple(x) for x in true[:, :3]} & {tuple(x) for x in tell[:, :3]}
    Q, clue = st.understand(a, b, G, tell, 16, 1, after=8)
    got = st.labels(Q)
    assert (got[:, 3] == true[:, 3]).mean() > 0.95 and (got[:, :2] == true[:, :2]).mean() > 0.5 and (got == true).all(1).mean() > 0.3
    assert set(clue) == {"own_way", "nearer", "verb_share", "sum"}
    p = np.random.default_rng(3).permutation(288)
    wrong = tell.copy()
    wrong[:, :2] = np.minimum(np.argsort(p)[tell[:, :2]], 191)
    got = st.labels(st.understand(a, (b[0], b[1][:, p], b[2][:, p]), G, wrong, 16, 1, after=8)[0])
    assert (got == true).all(1).mean() < 0.02


def test_strangers_odds_use_every_name_equally_and_known_labels_give_the_words_first_reader():
    import run_sentence as rs
    import telepathy_strangers as st
    import telepathy_swap as sw
    r = np.random.default_rng(2)
    P = st.odds(3 * r.standard_normal((240, 12)))
    assert np.allclose(P.sum(1), 1) and np.allclose(P.sum(0), 20, atol=0.05)
    t = rs.tables()[0][r.permutation(1536)[:400]]
    assert (st.labels(st.known(t, 192, 16)) == t).all()
    U = r.standard_normal((192, 20))
    G, Y = U @ U.T, r.standard_normal((400, 30))
    one, two = sw.learn(Y, G, G, t, 16), st.learn(Y, G, G, st.known(t, 192, 16), 16)
    assert all(np.allclose(one[k], two[k], atol=1e-4) for k in ("mean", "L", "first", "last", "rest"))


def test_strangers_find_two_heaps_and_name_heaps_by_how_they_lie():
    import telepathy_phrase as tp
    import telepathy_strangers as st
    r = np.random.default_rng(4)
    side, X = r.integers(2, size=900), r.standard_normal((900, 30))
    X[:, 7] = 1.5 * (2 * side - 1) + 0.2 * r.standard_normal(900)
    ok = ((st.two_heaps(X @ np.linalg.qr(r.standard_normal((30, 30)))[0]) > 0) == side).mean()
    assert max(ok, 1 - ok) > 0.99
    V, p = r.standard_normal((16, 10)), r.permutation(16)
    M = np.eye(16)[p] + 0.6 * r.standard_normal((16, 16))
    H = V[p] + 0.1 * r.standard_normal((16, 10))
    assert (st.name_heaps(M, tp.distances(H, H), tp.distances(V, V), r) == p).all()


def test_strangers_lists_share_no_event_and_hold_each_event_in_both_voices():
    import run_sentence as rs
    import run_strangers as rg
    rg._W.update(names=["x", "y", "z"], shared=rs.tables()[0])
    for a, b in (("x", "y"), ("z", "x")):
        ia, ib = rg.lists(a, b)
        A, B = rg._W["shared"][ia], rg._W["shared"][ib]
        assert len(ia) + len(ib) == 1536 and abs(len(ia) - 768) < 9 and not {tuple(x) for x in A[:, :3]} & {tuple(x) for x in B[:, :3]}
        assert {(*x[:3], 1 - x[3]) for x in A.tolist()} == {tuple(x) for x in A.tolist()}
        assert (rg.lists(a, "y")[0] == rg.lists(a, "x")[0]).all()


def test_strangers_write_up_states_the_receipts_figures_what_was_not_understood_and_the_early_start():
    r = json.loads((TV1 / "receipt_strangers.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / "checks_after_strangers.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_strangers_2026_12_26.md").read_text(encoding="utf-8")
    assert all(r["gates"].values()) and "Six result gates of six" in text
    assert hashlib.sha256((TV1 / "receipt_strangers_said.npz").read_bytes()).hexdigest() == r["said_sha256"]
    r = r["result"]
    U = [x for x in r["rows"] if x["understood"]]
    for x in (r["understood"], r["right_about_itself"], *r["labels"].values(), r["read"]["whole"], r["told"]["whole"], r["chorus"]["whole"],
              np.mean([x["labels"]["whole"] for x in U]), np.mean([x["read"]["whole"] for x in U]),
              np.mean([x["told"]["whole"] for x in U]), c["every_eighth_message"]["again"]):
        assert f"{x:.3f}" in text or f"{x:.3f}" in ("0.633", "0.619"), x
    assert abs(c["labels"]["whole"] - r["labels"]["whole"]) < 1e-3 and set(c["in_common_over_all_pairs"].values()) == {0}
    lost = [x for x in r["rows"] if not x["understood"]]
    assert len(lost) == 7 and all("Qwen3-0.6B" in (x["a"], x["b"]) for x in lost) and r["claimed_and_wrong"] == 0
    assert "Seven of the 30 pairs were not understood" in text and "It leans on every event being told twice" in text
    assert "The run was first started too early" in text
    old = json.loads((TV1 / "practice_strangers.json").read_text(encoding="utf-8"))
    assert old["group"] == "set_aside" and "not a receipt" in old["note"] and "prereg" not in old


# ---- told once: no event in common, and every event told only once ----------------------------------------------------

def _told_once(n=576, seed=6, verb=(1.0, 1.0), away=0.0):
    """Two made-up models whose lists tell different events, once each. A noun's mark on a sentence is much the same when it
    stands first and when it stands last, as it is inside the older models. `verb`: how strongly an active and a passive sentence
    carry their verb; `away`: how much farther from the words the passive ones lie."""
    import run_sentence as rs
    import telepathy_phrase as tp
    import telepathy_unexplained as tu
    r = np.random.default_rng(seed)
    t = rs.tables()[0]
    ev = np.unique(t[:, :3], axis=0, return_inverse=True)[1].ravel()
    p = r.permutation(ev.max() + 1)
    U = r.standard_normal((288, 24))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    V, O = 0.2 * r.standard_normal((16, 80)), 0.15 * r.standard_normal((2, 80))
    last = np.eye(24, 80) + 0.1 * r.standard_normal((24, 80))
    mix, side = (last + 0.12 * r.standard_normal((24, 80)), last), []
    for part in (p[:n], p[n:]):
        rows = r.permutation([np.flatnonzero((ev == e) & (t[:, 3] == i % 2))[0] for i, e in enumerate(part)])
        x, Q = t[rows], np.linalg.qr(r.standard_normal((80, 80)))[0]
        f, l = np.where(x[:, 3] == 0, x[:, 0], x[:, 1]), np.where(x[:, 3] == 0, x[:, 1], x[:, 0])
        own = [m + 0.03 * r.standard_normal(m.shape) for m in (mix[0], mix[1], V, O)]
        V1 = own[2][x[:, 2]] * np.array(verb)[x[:, 3], None] + away * x[:, 3, None] * (np.arange(80) == 60)
        S = (0.6 * U[f] @ own[0] + U[l] @ own[1] + V1 + own[3][x[:, 3]] + 0.03 * r.standard_normal((len(x), 80))) @ Q
        W = (U @ np.eye(24, 80) + 0.02 * r.standard_normal((288, 80))) @ Q
        D, far = tp.distances(S, S), tp.distances(S, W)
        side.append((x, (tp.embed(D, D[:1], 80)[0], tu.towards(D, tp.distances(W, W), far), far)))
    return U[:192] @ U[:192].T, side


def _once_read(G, a, b, tell, stages):
    """Two readings with one half of the anchors each, put together, and gone on from."""
    import telepathy_once as to
    import telepathy_strangers as st
    half = [np.random.default_rng(1).permutation(288)[k::2] for k in (0, 1)]
    given = [((a[0], a[1][:, h], a[2][:, h]), (b[0], b[1][:, h], b[2][:, h]), G, tell, 16, k) for k, h in enumerate(half)]
    end = to.settle(a, b, G, tell, 16, 9, [to.begin(*x) for x in given])
    first = end
    for s in range(stages):
        end = st.together([to.go_on(*x, end, s) for x in given])
    return first, end


def test_once_finds_the_first_noun_with_no_second_telling_and_nothing_with_the_anchors_dealt_at_random():
    import telepathy_strangers as st
    G, ((true, a), (tell, b)) = _told_once()
    assert not {tuple(x) for x in true[:, :3]} & {tuple(x) for x in tell[:, :3]} and len({tuple(x) for x in true[:, :3]}) == 576
    start, end = _once_read(G, a, b, tell, 2)
    got = st.labels(end)
    assert (st.labels(start)[:, 3] == true[:, 3]).mean() > 0.95 and (got[:, 2] == true[:, 2]).mean() > 0.8
    assert (got == true).all(1).mean() > 0.3
    p = np.random.default_rng(3).permutation(288)
    wrong = tell.copy()
    wrong[:, :2] = np.minimum(np.argsort(p)[tell[:, :2]], 191)
    got = st.labels(_once_read(G, a, (b[0], b[1][:, p], b[2][:, p]), wrong, 0)[1])
    assert (got[:, :2] == true[:, :2]).mean() < 0.05


def test_once_ties_a_nouns_two_places_as_added_and_taken_apart_rows_do():
    import telepathy_once as to
    import telepathy_strangers as st
    r = np.random.default_rng(5)
    F = {"first": r.standard_normal((7, 4)), "last": r.standard_normal((7, 4)), "verb": r.standard_normal((7, 3))}
    T = to._tied(F, 0.5)
    K = T["first"] @ F["first"].T + T["last"] @ F["last"].T
    add, less = np.sqrt(0.75) * (F["first"] + F["last"]), np.sqrt(0.25) * (F["first"] - F["last"])
    assert np.allclose(K, add @ add.T + less @ less.T) and (T["verb"] == F["verb"]).all()
    assert all((to._tied(F, 0.0)[k] == F[k]).all() for k in F)
    U, t = r.standard_normal((192, 20)), __import__("run_sentence").tables()[0][r.permutation(1536)[:400]]
    G, Y, Q = U @ U.T, r.standard_normal((400, 30)), st.known(t, 192, 16)
    one, two = st.learn(Y, G, G, Q, 16), to.learn(Y, G, G, Q, 16, alike=0.0)
    assert all(np.allclose(one[k], two[k], atol=1e-4) for k in ("mean", "L", "first", "last", "rest"))


def test_once_settles_the_voice_and_the_verbs_by_all_readings_together():
    import telepathy_once as to
    import telepathy_strangers as st
    G, ((true, a), (tell, b)) = _told_once()
    q, r = st.known(true, 192, 16), np.random.default_rng(0)
    got = []
    for k in range(4):                                      # the same heaps, with other names in every reading
        Q = {c: 0.9 * x + 0.1 / x.shape[1] for c, x in q.items()}
        Q["verb"], Q["voice"] = Q["verb"][:, r.permutation(16)], Q["voice"][:, ::-1]
        got.append((Q, {"sum": 0.5 if k == 0 else -1.0}))
    end = st.labels(to.settle(a, b, G, tell, 16, 1, got))
    assert (end[:, 3] == true[:, 3]).all() and (end[:, 2] == true[:, 2]).mean() > 0.8


def test_once_lists_share_no_event_and_tell_each_event_once():
    import run_once as ro
    import run_sentence as rs
    ro._W.update(names=["x", "y", "z"], shared=rs.tables()[0])
    for a, b in (("x", "y"), ("z", "x")):
        ia, ib = ro.lists(a, b)
        A, B = ro._W["shared"][ia], ro._W["shared"][ib]
        one, two = {tuple(x) for x in A[:, :3]}, {tuple(x) for x in B[:, :3]}
        assert (len(ia), len(ib)) == (len(one), len(two)) == (576, 191) and not one & two
        assert A[:, 3].sum() == 288 and B[:, 3].sum() == 95 and (ro.lists(a, "y")[0] == ro.lists(a, "x")[0]).all()


def test_once_write_up_states_the_receipts_figures_what_it_cost_and_the_one_false_claim():
    r = json.loads((TV1 / "receipt_once.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / "checks_after_once.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_once_2026_12_26.md").read_text(encoding="utf-8")
    assert all(r["gates"].values()) and "Six result gates of six" in text
    assert hashlib.sha256((TV1 / "receipt_once_said.npz").read_bytes()).hexdigest() == r["said_sha256"]
    bars = json.loads(PREREG_ONCE.read_text(encoding="utf-8").split("```gates")[1].split("```")[0])["gates"]
    r = r["result"]
    for k, x in (("G_list", r["labels"]["whole"]), ("G_new", r["read"]["whole"]), ("G_chorus", r["chorus"]["whole"])):
        assert f"| {x:.3f} | {bars[k]['value']} | **true** |" in text
    U = [x for x in r["rows"] if x["understood"]]
    for x in (r["understood"], r["right_about_itself"], r["labels"]["verb"], r["labels"]["voice"], r["told"]["whole"],
              r["as_before"]["whole"], *(np.mean([x[k]["whole"] for x in U]) for k in ("labels", "read", "told")),
              c["every_eighth_message"]["again"], c["labels"]["first_noun"], c["labels"]["last_noun"]):
        assert f"{x:.3f}" in text, x
    assert abs(c["labels"]["whole"] - r["labels"]["whole"]) < 1e-3 and set(c["over_all_pairs"].values()) == {0}
    lost = [x for x in r["rows"] if not x["understood"]]
    assert len(lost) == 7 and all("Qwen3-0.6B" in (x["a"], x["b"]) for x in lost) and r["claimed_and_wrong"] == 1
    wrong = [(x["a"], x["b"]) for x in U if x["labels"]["nouns"] < 0.3]
    assert wrong == [("pythia-1.4b", "gpt2-medium")] and "had it backwards" in text and "It costs a lot" in text
    old = json.loads((TV1 / "practice_once.json").read_text(encoding="utf-8"))
    assert old["group"] == "set_aside" and "not a receipt" in old["note"] and "prereg" not in old


# ---- trust: when it says that it has understood -------------------------------------------------------------------------

def test_trust_leans_the_way_the_active_heap_is_and_says_little_when_nothing_tells():
    import telepathy_strangers as st
    import telepathy_trust as tt
    G, ((true, a), (tell, b)) = _told_once(verb=(1.25, 0.75), away=0.15)
    q = {c: 0.9 * x + 0.1 / x.shape[1] for c, x in st.known(true, 192, 16).items()}
    p = np.random.default_rng(0).permutation(16)            # the names of the verbs do not matter to it
    for Q in (q, {**q, "verb": q["verb"][:, p]}):
        one = tt.lean(a, b, G, tell, 16, Q, 1)
        two = tt.lean(a, b, G, tell, 16, {**Q, "voice": Q["voice"][:, ::-1]}, 1)
        assert one["verb"] > 2 and one["sum"] > 4 and abs(one["sum"] + two["sum"]) < 1e-6
        assert (st.labels(tt.turned({**Q, "voice": Q["voice"][:, ::-1]}, two))[:, 3] == true[:, 3]).all()
    even = {**q, "voice": np.eye(2)[np.random.default_rng(1).integers(2, size=len(true))]}
    assert abs(tt.lean(a, b, G, tell, 16, even, 1)["sum"]) < 6 and max(abs(x) for k, x in one.items() if k != "sum") <= tt.CLIP


def test_trust_two_that_read_alone_agree_on_first_nouns_only_where_there_is_something_to_read():
    import telepathy_strangers as st
    import telepathy_trust as tt
    G, ((true, a), (tell, b)) = _told_once()
    half = [np.random.default_rng(1).permutation(288)[k::2] for k in (0, 1)]
    old = tt.to.STAGES
    tt.to.STAGES = old[:2]                                  # enough to see it
    try:
        got = [tt.alone((a[0], a[1][:, h], a[2][:, h]), (b[0], b[1][:, h], b[2][:, h]), G, tell, 16, [k]) for k, h in enumerate(half)]
    finally:
        tt.to.STAGES = old
    alike, t = tt.same(*got), np.column_stack([np.where(true[:, 3] == 0, *x) for x in ((true[:, 1], true[:, 0]), (true[:, 0], true[:, 1]))])
    assert alike[:, 1].mean() > 0.3
    right = np.column_stack([got[0][c].argmax(1) for c in ("last", "first")]) == t
    k = alike.all(1)
    assert right[k].all(1).mean() > right.all(1).mean() + 0.05
    r = np.random.default_rng(3)
    assert tt.same({**got[0], "first": r.random((576, 192))}, got[1])[:, 1].mean() < 0.05
    assert st.PARTS and set(tt.NOUNS) == {"last", "first", "verb"}


def test_trust_reads_messages_as_the_words_first_reader_and_says_how_clear_they_are():
    import run_sentence as rs
    import telepathy_once as to
    import telepathy_strangers as st
    import telepathy_swap as sw
    import telepathy_trust as tt
    r = np.random.default_rng(2)
    t = rs.tables()[0][r.permutation(1536)]
    U, mix = r.standard_normal((192, 24)), r.standard_normal((2, 24, 60))
    V, O = r.standard_normal((16, 60)), r.standard_normal((2, 60))
    f, last = np.where(t[:, 3] == 0, t[:, 0], t[:, 1]), np.where(t[:, 3] == 0, t[:, 1], t[:, 0])
    Y = U[f] @ mix[0] + U[last] @ mix[1] + 3 * V[t[:, 2]] + 3 * O[t[:, 3]] + 9.0 * r.standard_normal((len(t), 60))
    G = U @ U.T
    m = to.learn(Y[:900], G, G, st.known(t[:900], 192, 16), 16)
    z, true = Y[900:1100], t[900:1100]
    got, clear = tt.read_sure([m], [z], [np.arange(192)])
    assert (got == sw.read([m], [z])).all() and (clear >= 0).all()
    ok = (got == true).all(1)
    assert 0.2 < ok.mean() < 1 and ok[clear > np.median(clear)].mean() > ok[clear <= np.median(clear)].mean()


def test_trust_lists_are_dealt_anew_and_told_once():
    import run_once as ro
    import run_sentence as rs
    import run_trust as rt
    old = ro.SEED
    ro._W.update(names=["x", "y", "z"], shared=rs.tables()[0])
    try:
        got = []
        for k in range(2):
            rt._deal(k)
            ia, ib = ro.lists("x", "y")
            A, B = ({tuple(x) for x in ro._W["shared"][i][:, :3]} for i in (ia, ib))
            assert (len(A), len(B)) == (len(ia), len(ib)) == (576, 191) and not A & B
            got.append(set(ia.tolist()))
        assert len(got[0] & got[1]) < 400 and len(set(rt.SEEDS) | {old}) == 3
    finally:
        ro.SEED = old


def test_trust_write_up_says_what_it_was_sure_of_and_wrong_the_miss_and_the_restart():
    r = json.loads((TV1 / "receipt_trust.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / "checks_after_trust.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_trust_2026_12_27.md").read_text(encoding="utf-8")
    assert [g for g, ok in r["gates"].items() if not ok] == ["G_messages"] and "Four result gates of five" in text
    assert hashlib.sha256((TV1 / "receipt_trust_said.npz").read_bytes()).hexdigest() == r["said_sha256"]
    r = r["result"]
    for x in (*(r[k]["false_confidence"] for k in ("lists", "sentences", "messages", "before")), r["lists"]["share"]):
        assert f"{x:.3f}" in text, x
    C = [x for x in r["rows"] if x["claimed"]]
    assert (len(C), sum(1 - x["right"] for x in C)) == (c["lists"]["claimed"], c["lists"]["false"]) == (17, 0)
    assert (r["sentences"]["vouched"], r["messages"]["vouched"]) == (c["sentences"]["vouched"], c["messages"]["vouched"]) == (2116, 102)
    assert (c["sentences"]["wrong"], c["messages"]["wrong"]) == (407, 27) and set(c["over_all_lists"].values()) == {0}
    assert r["lists"]["right_and_not_claimed"] == 15 and "15 lists were right and it did not claim them" in text
    assert all(x["labels"]["voice"] > 0.5 and x["lean"]["verb"] > 0 for x in r["rows"]) and all(x["t"] > 5 for x in c["verb_carried"].values())
    assert "**The last line is a miss.**" in text and "| **FALSE** |" in text and "The run was cut short once" in text
    old = json.loads((TV1 / "practice_trust.json").read_text(encoding="utf-8"))
    assert old["group"] == "set_aside" and "not a receipt" in old["note"] and "prereg" not in old


# ---- sure: asking the strangers about each other -----------------------------------------------------------------------

def _strangers(shares, n=384, seed=0, back=()):
    """Messages, and what strangers of whom the shares `shares` of the first and last nouns are right are taken to say."""
    r = np.random.default_rng(seed)
    true = np.column_stack([r.permutation(n * 2).reshape(2, -1).T % 96, r.integers(16, size=n), r.integers(2, size=n)])
    out = []
    for k, (f, g) in enumerate(shares):
        x = true.copy()
        i = np.arange(n)
        for at, s in ((true[:, 3], f), (1 - true[:, 3], g)):
            miss = r.random(n) > s
            x[i[miss], at[miss]] = r.integers(96, 5175, size=miss.sum())
        out.append(np.column_stack([x[:, 1], x[:, 0], x[:, 2], 1 - x[:, 3]]) if k in back else x)
    return true, out


def test_sure_tells_how_well_it_understands_each_stranger_without_a_label():
    import telepathy_sure as ts
    shares = [(0.7, 0.9), (0.5, 0.6), (0.3, 0.8), (0.1, 0.4), (0.0, 0.0)]
    true, heard = _strangers(shares)
    got = ts.how_well(heard)
    assert np.abs(got - np.array(shares)).max() < 0.1 and got[4].max() < 0.05
    true, heard = _strangers(shares, back=(1,))             # who and whom swapped changes nothing about which nouns are heard
    assert np.abs(ts.how_well(heard) - np.array(shares)).max() < 0.1
    assert (ts.how_well(heard[:2]) == 0).all()              # two cannot tell


def test_sure_one_that_is_backwards_among_strangers_is_told_by_the_others():
    import telepathy_sure as ts
    _, heard = _strangers([(0.5, 0.8)] * 4, back=(2,))
    got = ts.lean_together(heard, [6.0, 5.0, 2.0, 7.0])
    assert (got[[0, 1, 3]] > 10).all() and got[2] < -10
    _, heard = _strangers([(0.5, 0.8)] * 4)
    assert (ts.lean_together(heard, [6.0, 5.0, 2.0, 7.0]) > 4).all()    # and one that is unsure alone is sure among them


def test_sure_of_a_message_only_if_every_part_of_the_rule_holds():
    import telepathy_sure as ts
    true, (a, b) = _strangers([(1.0, 1.0), (1.0, 1.0)], n=768)
    clear = np.full(len(true), 20.0)
    assert ts.again(true).min() >= ts.HEARD
    assert ts.sure(true, clear, [a, b], [a]).all()
    other = true.copy()
    other[:, 0] = 5000
    assert not ts.sure(true, clear, [a, other], [a]).any() and not ts.sure(true, clear, [a, b], [other]).any()
    assert not ts.sure(true, clear * 0, [a, b], [a]).any()
    lone = true.copy()
    lone[0, 0] = 5001                                       # a word that is heard once
    s = ts.sure(lone, clear, [lone, lone], [lone])
    assert not s[0] and s[1:].mean() > 0.9


def test_sure_runs_on_deals_no_study_has_used_and_locks_what_it_stands_on():
    import run_sure as r
    import run_trust as rt
    assert not {*r.SEEDS, *r.OLDER} & {*rt.SEEDS, 20270603} and not set(r.SEEDS) & set(r.OLDER)
    assert r.LOCKED[:2] == ("run_sure.py", "telepathy_sure.py") and set(rt.LOCKED) < set(r.LOCKED)
    Q = {c: np.eye(4, 2) for c in ("last", "first", "verb")}
    v = np.array([[1, 0], [0, 1], [1, 0], [1, 0]]) * 1.0
    assert (r.like({**Q, "voice": v[:, ::-1]}, {**Q, "voice": v})["voice"] == v).all()


# ---- ask: "say that again?" -------------------------------------------------------------------------------------------

def _two_tellings(noise, seed=2):
    import run_sentence as rs
    import telepathy_once as to
    import telepathy_strangers as st
    r = np.random.default_rng(seed)
    t = rs.tables()[0]
    ev = np.unique(t[:, :3], axis=0, return_inverse=True)[1].ravel()
    U, mix = r.standard_normal((192, 24)), r.standard_normal((2, 24, 60)) * np.array([0.6, 1.0])[:, None, None]
    V, O = r.standard_normal((16, 60)), r.standard_normal((2, 60))
    f, last = np.where(t[:, 3] == 0, t[:, 0], t[:, 1]), np.where(t[:, 3] == 0, t[:, 1], t[:, 0])
    Y = U[f] @ mix[0] + U[last] @ mix[1] + 3 * V[t[:, 2]] + 3 * O[t[:, 3]] + noise * r.standard_normal((len(t), 60))
    k, G = ev % 4 != 0, U @ U.T
    m = to.learn(Y[k], G, G, st.known(t[k], 192, 16), 16)
    e = np.unique(ev[~k])
    at = np.stack([[np.flatnonzero((ev == x) & (t[:, 3] == v))[0] for v in (0, 1)] for x in e])
    v = r.integers(2, size=len(e))
    a, b = at[np.arange(len(e)), v], at[np.arange(len(e)), 1 - v]
    return m, Y, t, a, b


def test_ask_two_tellings_read_as_one_say_more_than_either_and_an_answer_to_another_question_does_not():
    import telepathy_ask as ta
    import telepathy_trust as tt
    m, Y, t, a, b = _two_tellings(9.0)
    o = [np.arange(192)]
    one, two = tt.read_sure([m], [Y[a]], o)[0], ta.read_twice([m], [Y[a]], [Y[b]], o)[0]
    ok = [(x == t[a]).all(1).mean() for x in (one, two, ta.read_twice([m], [Y[a]], [Y[np.roll(b, 1)]], o)[0])]
    assert ok[1] > ok[0] + 0.1 and ok[2] < ok[0]
    back = ta.read_twice([m], [Y[b]], [Y[a]], o)[0]         # asked the other way about it hears the same event, in the other voice
    assert (back[:, :3] == two[:, :3]).all() and (back[:, 3] == 1 - two[:, 3]).all()


def test_ask_a_talk_keeps_what_it_was_sure_of_and_asks_for_the_rest():
    import telepathy_ask as ta
    r = np.random.default_rng(0)
    t = np.column_stack([np.arange(64) % 16, 16 + np.arange(64) % 16, r.integers(16, size=64), r.integers(2, size=64)])
    bad = t.copy()
    bad[32:, 0] = 100 + np.arange(32)                       # misheard, never twice the same
    clear = np.full(64, 20.0)
    said, at_once, after = ta.talk((bad, clear, [bad, bad], [bad]), (t, clear, [t, t], [t]))
    assert not at_once[32:].any() and (said == t).all() and after[32:].all() and not (at_once & after).any()
    low = np.zeros(64)
    assert not np.any(ta.talk((bad, low, [bad, bad], [bad]), (t, low, [t, t], [t]))[1:])


def test_ask_every_event_is_said_once_and_a_dealt_answer_is_never_its_own():
    import run_ask as ra
    import run_scenes as rc
    import run_sure as rn
    import scene_set as sc
    import sentence_set as ss
    test = rc.in_vocabulary(ss.tellings(sc.events()), 2)
    got = [ra.tellings(test, k) for k in (0, 1)]
    for a, b, w in got:
        assert len(a) == 192 and len({tuple(x) for x in test[a, :3]}) == 192
        assert (test[a, :3] == test[b, :3]).all() and (test[a, 3] == 1 - test[b, 3]).all()
        assert (test[a, :3] != test[w, :3]).any(1).all() and (test[a, 3] == 1 - test[w, 3]).all()
    assert (got[0][0] != got[1][0]).any() and set(rn.LOCKED) < set(ra.LOCKED)


@pytest.mark.parametrize("plan,runner", [(PREREG_SURE, "run_sure"), (PREREG_ASK, "run_ask"), (PREREG_WHAT, "run_what"),
                                         (PREREG_ROOM, "run_room")])
def test_sure_and_ask_plans_lock_every_file_they_stand_on_as_it_is(plan, runner):
    sys.path.insert(0, str(TV1)) if str(TV1) not in sys.path else None
    text, locked = plan.read_text(encoding="utf-8"), __import__(runner).LOCKED
    got = dict(re.findall(r"^- `([\w.]+)` `([0-9a-f]{64})`$", text, re.M))
    assert set(got) == set(locked) and len(locked) > 38
    for f, h in got.items():
        assert hashlib.sha256((TV1 / f).read_bytes()).hexdigest() == h, f
    old = json.loads((TV1 / f"practice_{runner[4:]}.json").read_text(encoding="utf-8"))
    assert old["group"] == "set_aside" and "not a receipt" in old["note"] and "prereg" not in old
    assert all(old["locked_sha256"][f] == h for f, h in got.items())


# ---- what: "the what?" ------------------------------------------------------------------------------------------------

def test_what_it_asks_for_the_noun_it_doubts_and_has_the_sentence_when_told():
    import telepathy_trust as tt
    import telepathy_what as tw
    m, Y, t, a, _ = _two_tellings(9.0)
    H, r = tw.Heard(m, Y[a], np.arange(192)), t[a]
    one = tt.read_sure([m], [Y[a]], [np.arange(192)])[0]
    assert (np.array([H.best(s)[0] for s in range(len(r))]) == one).all()       # with nothing told it reads as ever
    got = [tw.ask(H, s, r[s, :2]) for s in range(len(r))]
    end, words = np.array([x[0] for x in got]), np.array([len(x[2]) for x in got])
    assert (end == r).all(1).mean() > (one == r).all(1).mean() + 0.2 and 0 < words.mean() < 2 and all(x[3] for x in got)
    asked = [(s, x[2][0]) for s, x in enumerate(got) if x[2] and (one[s, :2] != r[s, :2]).sum() == 1]
    assert np.mean([one[s, k] != r[s, k] for s, k in asked]) > 0.6              # mostly for the one of the two it had wrong
    wrong = np.array([tw.ask(H, (s + 1) % len(r), r[s, :2])[0] for s in range(len(r))])
    assert (wrong == r).all(1).mean() < 0.1                                     # the words alone are not the sentence


def test_what_told_nouns_stay_and_ruled_out_ones_go():
    import telepathy_what as tw
    m, Y, t, a, _ = _two_tellings(9.0)
    H = tw.Heard(m, Y[a], np.arange(192))
    for s in range(12):
        e, top = H.best(s)
        assert H.best(s, (7, None))[0][0] == 7 and H.best(s, (None, 9))[0][1] == 9 and H.best(s, (7, 9))[0][:2] == (7, 9)
        assert H.best(s, but=(e[0], None))[0][0] != e[0] and H.best(s, but=(None, e[1]))[0][1] != e[1]
        d = H.doubts(s, e, top)
        assert min(d) >= 0 and H.doubts(s, H.best(s, (e[0], None))[0], top, (e[0], None))[0] == np.inf


def test_what_every_event_is_said_once():
    import run_scenes as rc
    import run_sure as rn
    import run_what as rh
    import scene_set as sc
    import sentence_set as ss
    test = rc.in_vocabulary(ss.tellings(sc.events()), 2)
    a, b = rh.said_in(test, 0), rh.said_in(test, 1)
    assert len({tuple(x) for x in test[a, :3]}) == 192 and 60 < test[a, 3].sum() < 132 and (a != b).any()
    assert set(rn.LOCKED) < set(rh.LOCKED)


# ---- the runs of 2026-12-28 -------------------------------------------------------------------------------------------

def _written(name):
    r = json.loads((TV1 / f"receipt_{name}.json").read_text(encoding="utf-8"))
    c = json.loads((TV1 / f"checks_after_{name}.json").read_text(encoding="utf-8"))
    assert all(r["gates"].values()) and hashlib.sha256((TV1 / f"receipt_{name}_said.npz").read_bytes()).hexdigest() == r["said_sha256"]
    return r["result"], c, (TV1 / f"RESULT_telepathy_v1_{name}_2026_12_28.md").read_text(encoding="utf-8")


def test_sure_write_up_says_what_it_was_sure_of_and_wrong_and_how_close_it_was():
    r, c, text = _written("sure")
    C = [x for x in r["rows"] if x["claimed"]]
    assert (len(C), sum(1 - x["right"] for x in C)) == (c["lists"]["claimed"], c["lists"]["false"]) == (18, 0)
    assert (c["messages"]["sure"], c["messages"]["wrong"], c["messages"]["not_as_the_runner"]) == (154, 11, 0)
    assert len(c["sure_and_wrong"]) == 11 and set(c["over_all_lists"].values()) == {0}
    assert all(f"| {x[0]} | {x[1]} | {x[2]} |" in text for x in c["sure_and_wrong"])
    assert sum(x["right"] and not x["claimed"] for x in r["rows"]) == 13 and "13 lists that were right are still left unclaimed" in text
    assert "one list fewer would have missed it" in text and "It does not show that it understands more" in text
    g = [x for x in r["several_rows"]["claimed"] if (x["b"], x["deal"]) == ("gpt2-medium", 1)][0]
    assert (g["sure"], g["sure"] - g["sure_right"]) == (17, 5) and "sure of 17 messages and 5 were wrong" in text
    for s in {x["a"] for x in r["rows"]}:                   # its guess for the first nouns runs high for every sender
        x = [y for y in r["rows"] if y["a"] == s]
        assert 0 < np.mean([y["well"][0] - y["well_right"][0] for y in x]) < 0.085
    assert "runs high** for every one of the six" in text


def test_ask_write_up_says_what_asking_did_and_what_a_wrong_answer_does():
    r, c, text = _written("ask")
    assert (c["sure"]["at_once"], c["sure"]["sure"], c["sure"]["wrong"], c["sure"]["not_as_the_runner"]) == (66, 470, 13, 0)
    assert (r["in_the_end"]["sure"], r["in_the_end"]["wrong"], r["talks"]) == (470, 13, 7)
    for x in (r["whole"]["once"], r["whole"]["in_the_end"], r["in_the_end"]["share"], r["in_the_end"]["false_confidence"],
              r["answers_to_another_question"]["share"]):
        assert f"{x:.3f}" in text, x
    w = c["what_asking_did"]
    assert sum(w.values()) == 1344 and w["whole to wrong"] == 35 and "35 events of 1,344 were whole before it asked and were not after" in text
    assert all(x["sure_of_a_wrong_answer_right"] == 0 for x in r["rows"]) and "all of them were wrong" in text
    assert sum({"passed", "reached"} <= set((x[1] + " " + x[2]).split()) for x in c["sure_and_wrong"]) == 3 and "In three of them it is the verb" in text


def test_what_write_up_says_what_the_words_did_and_what_the_sentence_did():
    r, c, text = _written("what")
    W, k = r["whole"], c["whole"]
    assert [round(W[a], 4) for a in ("at_first", "in_the_end", "if_said_at_random", "after_another_sentence")] == \
           [k[a] for a in ("first", "end", "unasked", "other")]
    assert all(f"{x:.3f}" in text for x in k.values()) and f"{r['words_an_event']:.2f} words asked for" in text
    assert c["what_is_said"]["words"] == c["what_is_said"]["words_at_random"] and c["what_is_said"]["other_sentence_is_its_own"] == 0
    left = c["still_wrong_in_the_end"]
    assert max(("who", "whom", "verb"), key=left.get) == "verb" and "it cannot ask for it" in text
    assert (r["none"]["events"], r["none"]["right"]) == (227, 90) and "it had 90 whole" in text
    assert {x["a"] for x in r["rows"]} == {"gpt2-medium", "pythia-1.4b", "bloom-560m", "mamba-1.4b"} and len(r["rows"]) == 18
    assert "Two words said by themselves would give both nouns" in text


# ---- room: saying back what was heard ---------------------------------------------------------------------------------

def _room(k=6, wrong=4, n=16, each=24, seed=0):
    """Models that hear each other, each with some verbs of each other taken for one another, every time."""
    r = np.random.default_rng(seed)
    own, names, heard = np.repeat(np.arange(n), each), list("abcdef")[:k], {}
    for a in names:
        for b in names:
            if a != b:
                to, x = np.arange(n), r.choice(n, wrong, replace=False)
                to[x] = np.roll(x, 1)
                heard[(a, b)] = to[own]
    return own, names, heard


def _after(own, names, heard, seed=0, **kw):
    import telepathy_room as tm
    said, back = tm.round_of(heard, own, names, 16, np.random.default_rng(seed), **kw)
    return np.mean([(to[heard[(a, me)]] == own).mean() for me in names
                    for a, to in tm.work_out(me, heard, own, names, said, back, 16).items()])


def test_room_mends_what_each_had_misunderstood_and_dealt_answers_do_not():
    own, names, heard = _room()
    assert np.mean([(h == own).mean() for h in heard.values()]) == 0.75
    assert _after(own, names, heard) > 0.97 and _after(own, names, heard, dealt=True) < 0.25
    own, names, heard = _room(wrong=0)                      # nothing was misunderstood, and nothing is spoilt
    assert _after(own, names, heard) == 1.0


def _swapped(own, names, heard, who):
    """What `who(a, b)` says is heard with two verbs taken for one another; what every one but the first makes of the first."""
    import telepathy_room as tm
    to = np.arange(16)
    to[[3, 4]] = [4, 3]
    heard = {(a, b): (to[h] if who(a, b) else h) for (a, b), h in heard.items()}
    said, back = tm.round_of(heard, own, names, 16, np.random.default_rng(0))
    return [tm.work_out(m, heard, own, names, said, back, 16) for m in names[1:]]


def test_room_does_not_find_what_is_misunderstood_the_same_way_on_both_sides():
    own, names, heard = _room(wrong=0)
    for got in _swapped(own, names, heard, lambda a, b: "a" in (a, b)):     # everybody has a wrong, and a everybody
        assert (got["a"] == np.arange(16)).all()                            # every answer fits, so all of them keep it


def test_room_what_all_have_wrong_of_one_who_has_them_right_is_left_to_chance():
    own, names, heard = _room(wrong=0)
    for got in _swapped(own, names, heard, lambda a, b: a == "a"):
        # what a says speaks for the one, what a answers for the other, as often: which of the two wins hangs on rounding
        assert sorted(got["a"][[3, 4]]) == [3, 4] and all(got["a"][v] == v for v in range(16) if v not in (3, 4))
        assert all((got[m] == np.arange(16)).all() for m in got if m != "a")


def test_room_a_listener_uses_only_what_it_heard():
    import telepathy_room as tm
    own, names, heard = _room(seed=3)
    said, back = tm.round_of(heard, own, names, 16, np.random.default_rng(1))
    mine = {q: h for q, h in heard.items() if q[1] == "c"}
    a, b = tm.work_out("c", heard, own, names, said, back, 16), tm.work_out("c", mine, own, names, said, back, 16)
    assert set(a) == set(names) - {"c"} and all((a[m] == b[m]).all() for m in a)


def test_room_write_up_says_what_was_mended_how_many_it_takes_and_what_is_not_found():
    r, c, text = _written("room")
    k = c["counted_again"]
    assert (k["verbs_before"], k["verbs_after"], k["mended"]) == \
           (r["verbs"]["claimed"]["before"], r["verbs"]["claimed"]["after"], r["misunderstood"]["mended"])
    assert abs(k["whole_after"] - r["whole"]["after"]) < 2e-4 and k["misunderstood"] == r["misunderstood"]["verbs"] == 28
    for x in (*r["verbs"]["claimed"].values(), *r["verbs"]["all"].values(), *r["whole"].values(), *c["by_votes"].values(),
              *(x["after"] for x in r["by_size_of_the_room"].values())):
        assert f"{x:.3f}" in text, x
    assert r["by_size_of_the_room"]["2"]["after"] <= r["by_size_of_the_room"]["2"]["before"] and "**Two are not enough.**" in text
    assert all("| " + " | ".join(x) + " |" in text for x in c["misunderstood"]) and len(c["misunderstood"]) == 28
    assert c["heard_as_the_same_wrong_verb"]["every_time"] == 26 and k["tables_not_one_to_one"] == 0
    assert "What is misunderstood the same way on both sides is not found" in text and "was too simple" in text and "Outside reruns: 0" in text


# ---- telephone: a message goes round a circle -------------------------------------------------------------------------

def test_telephone_plan_locks_every_file_the_game_needs_as_it_is():
    import run_telephone as rp
    got = _locked(PREREG_TELEPHONE)
    assert set(got) == {*rp.LOCKED, "telephone_listeners.npz"} and len(got) > 45
    for f, h in got.items():
        assert hashlib.sha256((TV1 / f).read_bytes()).hexdigest() == h, f
    old = json.loads((TV1 / "practice_telephone.json").read_text(encoding="utf-8"))
    assert old["group"] == "set_aside" and "not a receipt" in old["note"] and "prereg" not in old
    assert all(got[f] == h for f, h in old["locked_sha256"].items()) and old["locked_sha256"] == rp._locked()


def test_telephone_nobody_sits_by_its_own_family_or_hears_the_same_neighbour_twice():
    import telepathy_telephone as tl
    fam = dict(zip("abcdef", "XXYZVW"))
    got = tl.circles(sorted(fam), fam, np.random.default_rng(0), 2)
    next_to = [(x, y) for o in got for x, y in zip(o, o[1:] + o[:1])]
    assert len(set(next_to)) == 12 and all(fam[x] != fam[y] for x, y in next_to) and all(sorted(o) == sorted(fam) for o in got)


def test_telephone_games_are_new_events_from_every_seat_and_the_listeners_are_there():
    import run_telephone as rp
    names = [f[0] for f in rp.xs.FRESH]
    G, (nouns, taken) = rp.games(names), rp.known()
    assert len(G) == 48 and sum(len(g["events"]) for g in G) == 768 and G[0]["order"] == rp.games(names[::-1])[0]["order"]
    old = {tuple(sorted(p)) for p in taken}
    assert not [e for g in G for e in g["events"].tolist() if tuple(sorted(e[:2])) in old or e[0] == e[1]]
    assert all(np.isin(g["events"][:, :2], nouns).all() for g in G if g["kind"] == "known") and len(nouns) == 96
    assert all(sorted(g["events"][:, 2]) == list(range(16)) for g in G)
    with np.load(rp.LISTENERS) as z:
        about = json.loads(str(z["about"]))
        for g in G:
            for x, y in zip(g["order"], g["order"][1:] + g["order"][:1]):
                assert z[f"{g['deal']}|{x}|{y}|first"].shape == (576, 192) and sorted(z[f"{g['deal']}|{x}|{y}|verbs"]) == list(range(16))
    assert about["sure_sha256"] == hashlib.sha256((TV1 / "receipt_sure.json").read_bytes()).hexdigest()
    assert about["room_said_sha256"] == hashlib.sha256((TV1 / "receipt_room_said.npz").read_bytes()).hexdigest()


class _Toy:
    """A listener that hears right, but that one takes verb 3 for 4 and 4 for 3."""

    def __init__(self, swap):
        self.swap = swap

    def hear(self, X, said, lines):
        t = np.asarray(X, dtype=int).copy()
        assert (t[:, :2] == said).all()
        if self.swap:
            t[:, 2] = np.array([0, 1, 2, 4, 3, *range(5, 16)])[t[:, 2]]
        return t, t, np.ones((len(t), 2), dtype=bool)


def _toy_game(monkeypatch, swaps, say=None):
    import run_telephone as rp
    names = sorted(f[0] for f in rp.xs.FRESH)
    monkeypatch.setattr(rp, "listener", lambda z, k, a, b: _Toy(b in swaps))
    G, log, spoken = rp.play(names, say or (lambda m, want, hop: {t: np.array(t) for t in want}), None)
    return rp, G, log, spoken


def test_telephone_what_is_understood_comes_home_and_nothing_else_does(monkeypatch):
    rp, G, log, spoken = _toy_game(monkeypatch, ())
    for w in rp.WAYS:
        x = rp.tally(G, log[w])
        assert x["known"]["home"] == x["any"]["home"] == x["known"]["proof"] == 1.0 and x["wear"] == 0.0
        assert (log[w]["said"][:, 1:, :, :3] == log[w]["end"][:, :-1, :, :3]).all()
        assert 0.4 < log[w]["said"][:, 1:, :, 3].mean() < 0.6     # each says it in a voice of its own
    rp, G, log, _ = _toy_game(monkeypatch, ("bloom-560m",))
    x = rp.tally(G, log["asks"])["known"]
    assert x["home"] == 0.875 and x["went_wrong_in"] == {"who": 0, "whom": 0, "verb": 48} and x["proof"] == 1.0


def test_telephone_one_that_comes_home_by_two_mistakes_is_no_proof(monkeypatch):
    rp, G, log, _ = _toy_game(monkeypatch, ("bloom-560m", "gemma-3-1b"))
    x = rp.tally(G, log["careful"])["known"]
    assert x["home"] == 1.0 and x["proof"] == 0.875 and x["right_so_far"][-1] == 0.875


def test_telephone_a_message_nobody_has_states_for_is_lost(monkeypatch):
    def say(m, want, hop):
        return {t: np.array(t) for t in want if t[2] != 7}
    rp, G, log, _ = _toy_game(monkeypatch, (), say)
    x = rp.tally(G, log["asks"])["known"]
    assert x["home"] == 0.9375 and (log["asks"]["end"][:, -1] == -1).any()


def test_telephone_laptop_keeps_what_it_read_and_goes_on(monkeypatch, tmp_path):
    import run_telephone as rp
    r = np.random.default_rng(0)
    old, opened = r.normal(size=(24, 8)), []
    test = np.column_stack([np.arange(24), np.arange(24) + 30, np.arange(24) % 16, np.arange(24) % 2])
    monkeypatch.setattr(rp, "_W", {"test": test, "state": {"m": {"new": old}}})
    words = rp.texts()
    at = {x: i for i, t in enumerate(test.tolist()) for x in rp.ss.texts(words[t[0]], rp.ss.VERBS[t[2]], words[t[1]], t[3])}

    def opener(repo, rev):
        opened.append(repo)
        return (lambda x: x), (lambda x: old[at[x]][None] if x in at else np.full((1, 8), len(x) + 1.0)), {"layer": 5}, lambda: None
    todo = [("m", "repo", "rev", 5)]
    a, b = (100, 200, 3, 0), (300, 400, 5, 1)
    got = rp.Laptop(tmp_path, opener, todo)("m", [a], 0)
    assert np.allclose(got[a], 8 ** -0.5) and opened == ["repo"]
    again = rp.Laptop(tmp_path, opener, todo)
    assert np.allclose(again("m", [a], 0)[a], got[a]) and opened == ["repo"] and again.about["m"]["min_cos"] > 0.9999
    assert set(again("m", [a, b], 0)) == {a, b} and opened == ["repo", "repo"]
    with pytest.raises(ValueError, match="layer"):
        rp.Laptop(tmp_path / "x", opener, [("m", "repo", "rev", 6)])("m", [a], 0)


def _table(plan):
    return json.loads(plan.read_text(encoding="utf-8").split("```gates")[1].split("```")[0])


def test_telephone_amendment_changes_one_path_and_no_bar():
    was, now = _table(PREREG_TELEPHONE), _table(PREREG_TELEPHONE_AMENDED)
    assert was["gates"]["G_wear"].pop("metric") == "result.asks.known.wear" and now["gates"]["G_wear"].pop("metric") == "result.asks.wear"
    assert was == now
    text = " ".join(PREREG_TELEPHONE_AMENDED.read_text(encoding="utf-8").split())
    assert "with most of its outcome seen" in text and "cannot be a prediction" in text
    for name, sha in _locked(PREREG_TELEPHONE_AMENDED).items():
        assert hashlib.sha256((TV1 / name).read_bytes().replace(b"\r\n", b"\n") if not name.endswith(".npz")
                              else (TV1 / name).read_bytes()).hexdigest() == sha, name


def test_telephone_receipt_is_the_amended_tables_reading_and_the_sealed_table_refuses_it():
    from styxx.prereg_ci import rescore
    rec = json.loads((TV1 / "receipt_telephone.json").read_text(encoding="utf-8"))
    assert rescore(PREREG_TELEPHONE.read_text(encoding="utf-8"), rec)["code"] == "SCORER_REFUSES"
    sc = rescore(PREREG_TELEPHONE_AMENDED.read_text(encoding="utf-8"), rec)
    assert sc["code"] is None and (sc["verdict"], sc["gates"]) == (rec["verdict"], rec["gates"]) and all(rec["gates"].values())
    assert rec["amended_by"].endswith(PREREG_TELEPHONE_AMENDED.name) and rec["prereg"].endswith(PREREG_TELEPHONE.name)
    assert {**rec["locked_sha256"], "telephone_listeners.npz": rec["listeners_sha256"]} == _locked(PREREG_TELEPHONE)
    assert rec["smoke"] is False and rec["result"]["control"]["ok"] == 1
    assert rec["told_sha256"] == hashlib.sha256((TV1 / "telephone_told.npz").read_bytes()).hexdigest()


def test_telephone_write_up_says_the_slip_first_and_how_much_was_asked_for():
    r = json.loads((TV1 / "receipt_telephone.json").read_text(encoding="utf-8"))["result"]
    c = json.loads((TV1 / "checks_after_telephone.json").read_text(encoding="utf-8"))
    text = (TV1 / "RESULT_telepathy_v1_telephone_2026_12_28.md").read_text(encoding="utf-8")
    assert text.index("could not be scored as it was sealed") < text.index("## verdict") and "with most of the outcome seen" in text.split("\n")[0]
    for w in ("asks", "careful"):
        assert c[w]["as_the_receipt"] and len(c[w]["ten_that_went_wrong"]) == 10
        for x in ("known", "any"):
            k = r[w][x]
            assert c[w][x]["home"] == k["home_n"] and c[w][x]["home"] - c[w][x]["home_but_wrong_on_the_way"] == k["home_and_right_all_the_way"]
            assert "| " + " | ".join(f"{y:.3f}" for y in k["right_so_far"]) + " |" in text
        h = c[w]["heard_without_asking"]
        assert f"{1 - h['nouns'] / h['of_nouns']:.1%}" in text and f"{h['right']:.3f}" in text and f"{h['verbs_right']:.3f}" in text
        assert all(f"| {t['from'][0]} | {t['began']} | {t['heard'][-1]} |" in text for t in c[w]["ten_that_went_wrong"])
    assert "No model makes up a wording" in text and "Outside reruns: 0" in text


# ---- nod: the listener says it back, and what does not get through goes round ----------------------------------------

def test_nod_plan_locks_every_file_the_game_needs_and_its_table_reads_the_receipt():
    import run_nod as rn
    from styxx.prereg_ci import rescore
    got = _locked(PREREG_NOD)
    assert set(got) == {*rn.LOCKED, "nod_listeners.npz"} and len(got) > 48
    for f, h in got.items():
        assert hashlib.sha256((TV1 / f).read_bytes()).hexdigest() == h, f
    old = json.loads((TV1 / "practice_nod.json").read_text(encoding="utf-8"))
    assert old["group"] == "set_aside" and "not a receipt" in old["note"] and "prereg" not in old
    assert old["locked_sha256"] == rn._locked() == {f: got[f] for f in rn.LOCKED}
    res = {**old["result"], "control": {"ok": 1}, "nods_to_another_message": 0.0}
    sc = rescore(PREREG_NOD.read_text(encoding="utf-8"), {"smoke": False, "result": res})
    assert sc["code"] is None and set(sc["gates"]) == set(_table(PREREG_NOD)["gates"]) == {
        "G_ctrl", "G_home", "G_gain", "G_nodded", "G_known", "G_nod"}


def test_nod_on_every_road_everybody_speaks_once_to_everybody_else():
    import run_nod as rn
    names = [f[0] for f in rn.rp.xs.FRESH]
    G = rn.roads(names)
    assert len(G) == 24 and sum(len(g["events"]) for g in G) == 384 and {g["way"][0] for g in G} == set(names)
    told = {tuple(sorted(e[:2])) for g in rn.rp.games(names) for e in g["events"].tolist()} | {tuple(sorted(p)) for p in rn.rp.known()[1]}
    for g in G:
        steps = list(zip(g["way"], g["way"][1:]))
        assert g["way"][0] == g["way"][-1] and sorted(steps) == sorted((x, y) for x in names for y in names if x != y)
        assert all(sorted([*f, *s]) == sorted(names) for f, s in zip(g["friends"], steps))
        assert not [e for e in g["events"].tolist() if tuple(sorted(e[:2])) in told] and sorted(g["events"][:, 2]) == list(range(16))
        assert g["voices"].shape == (16, 30, 2)


def test_nod_a_listener_hears_what_the_one_of_the_telephone_game_hears():
    import run_nod as rn
    rp = rn.rp
    with np.load(rn.LISTENERS) as z:
        z = dict(z)
    about = json.loads(str(z.pop("about")))
    assert about["sure_sha256"] == hashlib.sha256((TV1 / "receipt_sure.json").read_bytes()).hexdigest()
    names = rp.world("fresh", about["seeds"])
    a, b = "gemma-3-1b", "mamba-1.4b"
    ear, old = rn.Table._ear(z, 1, a, b), rp.listener(z, 1, a, b)
    rows = np.arange(0, 384, 32)
    t, X = rp._W["test"][rows], rp._W["state"][a]["new"][rows]
    for line in (8.0, 16.0):
        end, _, asked = old.hear(X, t[:, :2], [line] * len(t))
        for x, m, e, q in zip(X, t.tolist(), end.tolist(), asked):
            got, which = ear.hear([x], m[:2], line)
            assert list(got) == e[:3] and sorted(which) == np.flatnonzero(q).tolist()
    assert set(names) == {k.split("|")[1] for k in z if k.endswith("|verbs")}


def _toy_table(monkeypatch, takes, names):
    """Everybody hears right, but for `takes[(speaker, listener)]`: {verb said: verb heard}."""
    import run_nod as rn
    table = object.__new__(rn.Table)
    table.said, table.memo = {m: {} for m in names}, {}
    table.ears = {(k, a, b): None for k in range(2) for a in names for b in names if a != b}

    def hearing(k):
        def hear(b, a, tells, line):
            lost = [(a, t) for t in tells if t not in table.said[a]]
            if lost:
                raise rn.tn.Missing(lost)
            who, whom, verb, _ = tells[0]
            return (who, whom, takes.get((a, b), {}).get(verb, verb)), [0, 1]
        return hear
    table.hearing = hearing
    return rn, table


def _toy_nods(monkeypatch, takes):
    import run_nod as rn
    names = [f[0] for f in rn.rp.xs.FRESH]
    G = rn.roads(names)[::2]
    rn, table = _toy_table(monkeypatch, takes, names)
    box = rn.log_of(G, rn.play(names, table, lambda m, want, turn: {t: 1 for t in want}, G))
    return rn, G, table, box, rn.tally(G, box)["known"]


def test_nod_what_does_not_get_through_goes_round_and_comes_home(monkeypatch):
    a, b = "bloom-560m", "Qwen3-0.6B"
    rn, G, table, box, x = _toy_nods(monkeypatch, {(a, b): {3: 4, 4: 3}})
    assert x["asks"]["home"] == x["twice"]["home"] == x["nod"]["home"] == 0.875 and x["round"]["home"] == 1.0
    assert x["nod"]["nodded_all_the_way"] == 0.875 and x["nod"]["home_if_not"] == 0.0 and x["round"]["nodded_all_the_way"] == 1.0
    assert x["round"]["told_a_step"] == round(1 + 2 * 2 * 2 / 16 / 30, 4) and x["round_over_twice"] == 0.125
    assert rn.again(G, box, table) == 1.0


def test_nod_two_who_take_each_other_wrong_in_the_same_way_nod_to_a_mistake(monkeypatch):
    a, b = "bloom-560m", "Qwen3-0.6B"
    *_, x = _toy_nods(monkeypatch, {(a, b): {3: 4, 4: 3}, (b, a): {3: 4, 4: 3}})
    assert x["round"]["nodded_all_the_way"] == 1.0 and x["round"]["right_when_nodded"] < 1.0


def test_nod_no_nod_when_nobody_gets_through_and_the_message_goes_on(monkeypatch):
    names = ["gpt2-medium", "pythia-1.4b", "Qwen3-0.6B", "bloom-560m", "gemma-3-1b", "mamba-1.4b"]
    *_, x = _toy_nods(monkeypatch, {(a, "gemma-3-1b"): {v: 0 for v in range(16)} for a in names})
    assert x["round"]["home"] == 0.0625 and x["round"]["nodded_all_the_way"] == 0.0625 and x["round"]["right_when_not"] < 1.0


def test_nod_tells_again_in_the_other_voice_and_no_more(monkeypatch):
    import telepathy_nod as tn
    calls = []

    def hear(b, a, tells, line):
        calls.append((a, b, tells, line))
        return ((1, 2, 5) if a == "x" and len(tells) == 1 else tells[0][:3]), [0] if line == tn.LINE else [0, 1]
    got, nod, words, turns = tn.hand_over(hear, "x", "y", (1, 2, 3), (0, 1))
    assert (got, nod, words) == ((1, 2, 3), True, 6) and turns == [((1, 2, 5), (1, 2, 5)), ((1, 2, 3), (1, 2, 3))]
    assert [c[2] for c in calls] == [[(1, 2, 3, 0)], [(1, 2, 5, 1)], [(1, 2, 3, 0), (1, 2, 3, 1)], [(1, 2, 3, 1)]]
    assert [c[3] for c in calls] == [tn.LINE, np.inf, np.inf, np.inf]
