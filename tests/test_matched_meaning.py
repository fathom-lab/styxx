# -*- coding: utf-8 -*-
"""Offline tests on made-up words and vectors, where the right answer is known."""
import numpy as np
import pytest

from styxx.matched_meaning import _clash, _pools, matched_agreement


def _words(n=240, seed=5):
    rng, out = np.random.default_rng(seed), []
    while len(out) < n:
        w = "".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), rng.integers(4, 9)))
        if w not in out:
            out.append(w)
    return out


W = _words()
N = len(W)


def _turned(X, rng, noise):
    """the same structure in another space, with some noise"""
    return X @ rng.standard_normal((X.shape[1], 48)) + noise * rng.standard_normal((len(X), 48))


def test_two_models_with_the_same_structure_agree_and_no_baseline_comes_near():
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((N, 8))
    r = matched_agreement(_turned(Z, rng, 0.3), _turned(Z, rng, 0.3), W, frequency=rng.random(N))
    assert r["agreement"] > 0.5 and r["above_best_baseline"] > 0.35
    assert max(r["baselines"].values()) < 0.16
    low, high = r["interval95"]
    assert low < r["agreement"] < high and 0.02 < high - low < 0.2
    assert r["chance"] == 0.1 and r["words_used"] == N


def test_two_unrelated_models_stay_at_chance():
    rng = np.random.default_rng(1)
    got = [matched_agreement(rng.standard_normal((N, 48)), rng.standard_normal((N, 48)), W, rounds=2, seed=k) for k in range(8)]
    assert abs(np.mean([r["agreement"] for r in got]) - 0.1) < 0.02
    assert -0.05 < np.mean([r["above_best_baseline"] for r in got]) < 0.01      # the best of five baselines is a little lucky


def test_token_count_alone_fools_the_whole_table_but_not_the_matched_test():
    rng = np.random.default_rng(2)
    tokens = rng.integers(1, 3, N)
    one = lambda: rng.standard_normal((N, 48)) + 40 * np.outer(tokens, rng.standard_normal(48))
    a, b = one(), one()
    table = lambda X: np.corrcoef(X - X.mean(0))[np.triu_indices(N, 1)]
    assert np.corrcoef(table(a), table(b))[0, 1] > 0.95
    r = matched_agreement(a, b, W, groups=tokens)
    assert r["above_best_baseline"] < 0.05                                    # whatever is left, the shuffled model has it too


def test_models_that_only_spell_are_named_as_such():
    rng = np.random.default_rng(3)
    letters = np.array([[w.count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for w in W], float)
    r = matched_agreement(_turned(letters, rng, 0.05), _turned(letters, rng, 0.05), W)
    assert r["agreement"] > 0.3 and r["best_baseline"] in ("the letters", "pairs of letters")
    assert r["baselines"]["the letters"] > 0.3


def test_models_that_only_see_the_ends_of_words_are_named_as_such():
    rng = np.random.default_rng(4)
    abc = "abcdefghijklmnopqrstuvwxyz"
    ends = np.array([[w[0] == c for c in abc] + [w[-1] == c for c in abc] for w in W], float)
    r = matched_agreement(_turned(ends, rng, 0.05), _turned(ends, rng, 0.05), W)
    assert r["best_baseline"] == "starts and ends" and r["baselines"]["starts and ends"] > 0.25


def test_models_that_only_see_pairs_of_letters_are_named_as_such():
    rng = np.random.default_rng(8)
    pairs = sorted({w[i:i + 2] for w in W for i in range(len(w) - 1)})
    X = np.array([[sum(w[i:i + 2] == p for i in range(len(w) - 1)) for p in pairs] for w in W], float)
    r = matched_agreement(X, X, W, standardize=False)
    assert r["best_baseline"] == "pairs of letters" and r["baselines"]["pairs of letters"] > 0.3


def test_models_that_only_see_length_are_named_as_such():
    rng = np.random.default_rng(9)
    length = np.array([float(len(w)) for w in W])
    only = lambda: np.column_stack([np.cos(length), np.sin(length)]) + 0.01 * rng.standard_normal((N, 2))
    r = matched_agreement(only(), only(), W, pool=100)
    assert r["baselines"]["length"] > 0.08 and r["best_baseline"] == "length"      # guessing gives 0.05 here


def test_a_baseline_counts_with_the_model_it_is_closer_to():
    rng = np.random.default_rng(10)
    letters = np.array([[w.count(c) for c in "abcdefghijklmnopqrstuvwxyz"] for w in W], float)
    for a, b in ((letters, rng.standard_normal((N, 48))), (rng.standard_normal((N, 48)), letters)):
        assert matched_agreement(a, b, W)["baselines"]["the letters"] > 0.3


def test_models_that_cannot_tell_words_apart_stay_at_chance():
    flat = np.ones((N, 5))
    assert abs(matched_agreement(flat, flat, W)["agreement"] - 0.1) < 0.03   # ties are drawn, not read off the order


def test_frequency_is_matched_away():
    rng = np.random.default_rng(6)
    f = rng.random(N)
    only_f = lambda: np.outer(f, rng.standard_normal(48)) * 20 + rng.standard_normal((N, 48))
    a, b = only_f(), only_f()
    loose, tight = matched_agreement(a, b, W), matched_agreement(a, b, W, frequency=f)
    assert tight["agreement"] < loose["agreement"] - 0.05


def test_pools_share_no_three_letters_and_never_hold_the_word_itself():
    words = W[:60] + [w + "s" for w in W[:30]] + W[60:]
    length = np.array([float(len(w)) for w in words])
    keep, pools = _pools(_clash(words), [length], 50, np.random.default_rng(0).random((len(words), len(words))))
    three = lambda w: {f" {w} "[i:i + 3] for i in range(len(w))}
    assert len(keep) == len(words)
    for i, p in zip(keep, pools):
        assert i not in p and len(set(p)) == 50
        assert all(not three(words[i]) & three(words[j]) for j in p)
        free = [abs(length[j] - length[i]) for j in range(len(words)) if j != i and not three(words[i]) & three(words[j])]
        assert max(abs(length[j] - length[i]) for j in p) <= sorted(free)[49]      # and no nearer word was passed over


def test_the_interval_covers_what_other_words_would_give():
    """Draw the words again and again from the same world: the interval should hold the mean score at least 95% of the time.
    It is cautious, so it is wider than the scores really scatter."""
    rng = np.random.default_rng(11)
    many = _words(1500, seed=12)
    Z = rng.standard_normal((1500, 8))
    a, b = _turned(Z, rng, 1.5), _turned(Z, rng, 1.5)
    got = []
    for k in range(40):
        i = np.sort(rng.permutation(1500)[:200])
        got.append(matched_agreement(a[i], b[i], [many[j] for j in i], rounds=40, seed=k))
    truth = np.mean([g["agreement"] for g in got])
    spread = np.std([g["agreement"] for g in got])
    halves = [(g["interval95"][1] - g["interval95"][0]) / 2 for g in got]
    assert 1.0 < np.mean(halves) / (1.96 * spread) < 2.6
    assert sum(g["interval95"][0] < truth < g["interval95"][1] for g in got) >= 37


def test_it_is_repeatable_and_refuses_bad_input():
    rng = np.random.default_rng(7)
    a, b = rng.standard_normal((N, 20)), rng.standard_normal((N, 20))
    assert matched_agreement(a, b, W) == matched_agreement(a, b, W)
    other = matched_agreement(a, b, W, seed=1)
    assert matched_agreement(a, b, W)["interval95"] != other["interval95"]
    hole = a.copy()
    hole[3, 3] = np.nan
    for args, kw, why in (((a[:-1], b, W), {}, "one row"), ((a, b[:-1], W), {}, "one row"), ((hole, b, W), {}, "finite"),
                          ((a, b, W[:-1] + [W[0].upper()]), {}, "twice.*" + W[0]), ((a, b, W[:-1] + [" "]), {}, "empty"), ((a, b, W), dict(picks=50), "smaller than pool"),
                          ((a, b, W), dict(frequency=[1.0]), "frequency"), ((a, b, W), dict(groups=[1]), "groups"), ((a, b, W), dict(groups=range(N)), "too many"),
                          ((a[:40], b[:40], W[:40]), {}, "have a pool")):
        with pytest.raises(ValueError, match=why):
            matched_agreement(*args, **kw)


def test_the_kind_of_label_does_not_change_the_answer():
    """Text labels once gave another shuffle in every run of Python, because they went through a set."""
    rng = np.random.default_rng(13)
    a, b = rng.standard_normal((N, 20)), rng.standard_normal((N, 20))
    names = ["one", "two", "three", "four", "five", "six", "seven"]
    as_numbers = matched_agreement(a, b, W, groups=[i % 7 for i in range(N)], rounds=3)
    assert as_numbers == matched_agreement(a, b, W, groups=[names[i % 7] for i in range(N)], rounds=3)
    assert as_numbers == matched_agreement(a, b, W, groups=np.arange(N) % 7, rounds=3)


def test_the_seed_reaches_the_shuffle(monkeypatch):
    import styxx.matched_meaning as mm
    seen, real = [], mm.orders_inside
    monkeypatch.setattr(mm, "orders_inside", lambda *a: seen.append(a[1:]) or real(*a))
    X = np.random.default_rng(14).standard_normal((N, 20))
    matched_agreement(X, X, W, rounds=2, seed=5)
    assert seen == [(N, 1, 5)]


def test_capitals_and_spaces_do_not_count():
    X = np.random.default_rng(15).standard_normal((N, 20))
    Y = X + np.random.default_rng(16).standard_normal((N, 20))
    assert matched_agreement(X, Y, W, rounds=2) == matched_agreement(X, Y, [f" {w.capitalize()} " for w in W], rounds=2)


def test_every_dimension_is_brought_to_the_same_spread_unless_told_not_to():
    rng = np.random.default_rng(17)
    shared = rng.standard_normal((N, 8))
    a, b = (np.column_stack([shared, 100 * rng.standard_normal(N)]) for _ in range(2))      # one loud dimension of its own
    assert matched_agreement(a, b, W, rounds=2)["agreement"] > 0.5 > 0.3 > matched_agreement(a, b, W, rounds=2, standardize=False)["agreement"]


def test_chance_is_picks_over_pool_and_the_pools_are_not_the_first_words_of_the_list():
    X = np.random.default_rng(18).standard_normal((N, 20))
    assert matched_agreement(X, X, W, pool=40, picks=6, rounds=2)["chance"] == 0.15
    flat = [np.zeros(N)]                                             # nothing to match: every word is as near as any other
    _, pools = _pools(_clash(W), flat, 20, np.random.default_rng(0).random((N, N)))
    assert len(set(pools.ravel().tolist())) == N


def test_the_first_and_the_last_letter_are_both_looked_at():
    rng = np.random.default_rng(19)
    for place in (0, -1):
        X = np.array([[w[place] == c for c in "abcdefghijklmnopqrstuvwxyz"] for w in W], float)
        r = matched_agreement(_turned(X, rng, 0.01), _turned(X, rng, 0.01), W, rounds=2, standardize=False)
        assert r["baselines"]["starts and ends"] > 0.16


def test_too_few_words_with_a_pool_are_refused_and_an_interval_that_cannot_be_had_is_none():
    import json
    X = np.random.default_rng(20).standard_normal((N, 20))
    words = W[:28] + ["qzx" + w for w in W[28:52]]                   # the last 24 clash with each other: no pool of 50
    with pytest.raises(ValueError, match=r"only \d\d of 52 words have a pool"):
        matched_agreement(X[:52], X[:52], words)
    r = matched_agreement(X, X, W, rounds=1)
    assert r["interval95"] is None and json.loads(json.dumps(r, allow_nan=False)) == r


def test_a_tenth_of_the_words_is_left_out_each_time(monkeypatch):
    import styxx.matched_meaning as mm
    sizes, real = [], mm._pools
    monkeypatch.setattr(mm, "_pools", lambda clash, *a: sizes.append(len(clash)) or real(clash, *a))
    X = np.random.default_rng(21).standard_normal((N, 20))
    matched_agreement(X, X, W, rounds=3)
    assert sizes == [N, N - N // 10, N - N // 10, N - N // 10]


def test_the_interval_is_196_standard_errors_of_a_delete_a_tenth_jackknife(monkeypatch):
    seen, real = [], np.var
    monkeypatch.setattr(np, "var", lambda x: seen.append(list(x)) or real(x))
    rng = np.random.default_rng(22)
    X = rng.standard_normal((N, 20))
    r = matched_agreement(X, X + rng.standard_normal((N, 20)), W, rounds=7)
    again = seen[-1]
    half = 1.96 * np.sqrt((N - N // 10) / (N // 10) * real(again))
    assert len(again) == 7 and half > 0.01
    assert abs(r["interval95"][1] - r["agreement"] - half) < 2e-4 and abs(r["agreement"] - r["interval95"][0] - half) < 2e-4
