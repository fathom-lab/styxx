"""Tests for styxx.meaning_diff — the meaning-regression instrument (no torch, no network)."""
import numpy as np
import pytest

import styxx.meaning_diff as md   # the submodule (styxx.meaning_diff the attribute is the function)


def _rng(seed=0):
    return np.random.default_rng(seed)


def test_self_comparison_is_perfect():
    R = _rng().standard_normal((40, 16))
    r = md.meaning_diff(R, R, words=[f"w{i}" for i in range(40)])
    assert r["agreement"] == 1.0
    assert r["verdict"] == "HEALTHY"
    assert r["divergent_concepts"] == []          # no false divergence vs itself


def test_shuffle_breaks_agreement():
    R = _rng().standard_normal((40, 16))
    S = R[_rng(1).permutation(40)]
    r = md.meaning_diff(R, S)
    assert r["agreement"] < 0.5 and r["verdict"] == "BROKEN"


def test_rdm_matches_norm_equalized_cosine():
    R = _rng().standard_normal((30, 12))
    D = md.rdm(R)                                   # norm_equalized cosine geometry
    assert D.shape == (30, 30)
    assert np.allclose(np.diag(D), 0.0, atol=1e-3)  # ~4e-5 from the cosine epsilon (matches distmat)
    assert np.allclose(D, D.T)


def test_norm_sensitive_flag_changes_geometry():
    R = _rng().standard_normal((25, 10))
    R[0] *= 50.0                                    # one high-norm concept
    eq = md.meaning_diff(R, R, norm_equalized=True)
    se = md.meaning_diff(R, R, norm_equalized=False)
    assert eq["agreement"] == 1.0 and se["agreement"] == 1.0   # self always agrees
    assert not np.allclose(md.rdm(R, norm_equalized=True), md.rdm(R, norm_equalized=False))


def test_divergent_concepts_named_and_ranked():
    R = _rng().standard_normal((30, 16))
    S = R.copy()
    # move two concepts' geometry by scrambling their relations
    S[5] = _rng(7).standard_normal(16) * 3
    S[12] = _rng(8).standard_normal(16) * 3
    words = [f"c{i}" for i in range(30)]
    r = md.meaning_diff(R, S, words=words, top_k=5)
    moved = {w for w, _ in r["divergent_concepts"]}
    assert "c5" in moved or "c12" in moved
    scores = [s for _, s in r["divergent_concepts"]]
    assert scores == sorted(scores, reverse=True)   # ranked descending


def test_reliability_caveat_path():
    R = _rng().standard_normal((20, 8))
    r = md.meaning_diff(R, R + 0.01 * _rng(2).standard_normal((20, 8)))
    assert r["reliability"] is None
    assert r["reliable"] is True                    # caveat path = indicative
    assert r["reliability_caveat"] is not None


def test_template_path_measures_reliability():
    base = _rng().standard_normal((20, 8))
    Ta = np.stack([base + 0.01 * _rng(i).standard_normal((20, 8)) for i in range(8)])
    Tb = np.stack([base + 0.01 * _rng(i + 99).standard_normal((20, 8)) for i in range(8)])
    r = md.meaning_diff_templates(Ta, Tb, words=[f"w{i}" for i in range(20)])
    assert r["reliability"] is not None and 0.0 < r["reliability"] <= 1.0


def test_mismatched_concept_counts_raise():
    with pytest.raises(ValueError):
        md.meaning_diff(_rng().standard_normal((10, 4)), _rng().standard_normal((11, 4)))


def test_no_torch_at_import():
    # order-independent: a FRESH interpreter importing only the module must not pull torch
    import subprocess
    import sys
    code = "import styxx.meaning_diff, sys; print('torch' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"            # core-wheel safe


def test_module_and_function_reachable():
    import styxx
    from styxx.meaning_diff import meaning_diff      # the product call path
    R = _rng().standard_normal((20, 8))
    assert meaning_diff(R, R)["agreement"] == 1.0
    assert styxx.meaning_diff.meaning_diff(R, R)["agreement"] == 1.0   # via the module


def test_verdict_bands_frozen():
    assert md.VERDICT_BANDS == {"HEALTHY": 0.80, "DRIFTED": 0.50}


# --- 7.17.4: typed MeaningDiff contract (every headline instrument returns a
#     dataclass) — must stay fully dict-compatible so pre-7.17.4 callers don't break.

def test_returns_typed_meaning_diff():
    from styxx.meaning_diff import MeaningDiff
    R = _rng().standard_normal((20, 8))
    r = md.meaning_diff(R, R)
    assert isinstance(r, MeaningDiff)
    assert "MeaningDiff" in md.__all__
    # n_concepts is a clean python int, not numpy
    assert isinstance(r.n_concepts, int) and r.n_concepts == 20


def test_attribute_and_dict_access_are_equivalent():
    R = _rng().standard_normal((25, 10))
    S = R[_rng(3).permutation(25)]
    r = md.meaning_diff(R, S, words=[f"w{i}" for i in range(25)])
    for k in ("agreement", "verdict", "divergent_concepts", "n_concepts",
              "reliability", "reliable", "reliability_caveat", "norm_equalized",
              "verdict_bands"):
        assert getattr(r, k) == r[k]            # attribute access == old dict access
        assert k in r                            # membership
    assert r.get("nope", "dflt") == "dflt"


def test_to_dict_and_dict_cast_roundtrip():
    R = _rng().standard_normal((15, 6))
    r = md.meaning_diff(R, R)
    d1, d2 = r.to_dict(), dict(r)
    assert d1 == d2
    assert set(r.keys()) == set(d1) == {
        "agreement", "verdict", "divergent_concepts", "n_concepts", "reliability",
        "reliable", "reliability_caveat", "norm_equalized", "verdict_bands",
    }
    # to_dict returns a fresh copy — mutating it must not touch the (frozen) result
    d1["agreement"] = -999
    assert r.agreement != -999


def test_result_is_frozen():
    import dataclasses
    R = _rng().standard_normal((12, 5))
    r = md.meaning_diff(R, R)
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.agreement = 0.0


def test_templates_path_returns_typed_result():
    from styxx.meaning_diff import MeaningDiff
    base = _rng().standard_normal((20, 8))
    Ta = np.stack([base + 0.01 * _rng(i).standard_normal((20, 8)) for i in range(6)])
    Tb = np.stack([base + 0.01 * _rng(i + 50).standard_normal((20, 8)) for i in range(6)])
    r = md.meaning_diff_templates(Ta, Tb)
    assert isinstance(r, MeaningDiff)
    assert r["reliability"] is not None        # dict access still works on the typed result


# --- the control: a score that survives a shuffle inside groups is VOID ---

def _read_at_position_0(n=200, d=64, seed=3):
    """Two unrelated models whose vectors share one thing, a large direction set by each word's token count."""
    rng = _rng(seed)
    tokens = rng.integers(1, 3, n)
    one = lambda: rng.standard_normal((n, d)) + 40 * np.outer(tokens, rng.standard_normal(d))
    return one(), one(), [int(t) for t in tokens]


def test_a_healthy_score_that_is_only_token_count_is_void():
    a, b, tokens = _read_at_position_0()
    plain = md.meaning_diff(a, b)
    assert plain.verdict == "HEALTHY"                                 # the fault: nothing but token count is shared
    assert plain.reliable is False and "one single direction holds" in plain.reliability_caveat
    r = md.meaning_diff(a, b, groups=tokens)
    assert r.agreement > 0.9 and r.verdict == "VOID" and r.reliable is False
    assert r.shuffled_in_groups["mean"] > 0.9 and r["shuffled_in_groups"]["moved"] > 0.9
    assert "shuffled inside their groups" in r.reliability_caveat and "no proof that they differ either" in r.reliability_caveat
    assert f"still {r.shuffled_in_groups['mean']:.2f}, so a score of {r.agreement:.2f} is no proof" in r.reliability_caveat
    copy = md.meaning_diff(a, a, groups=tokens)                       # true of an exact copy as well: the score cannot tell
    assert copy.agreement == 1.0 and copy.verdict == "VOID"
    (x, _), tokens = _only_tokens(200, (2.0, 2.0), _rng(20))
    copy = md.meaning_diff(x, x, groups=tokens)                       # the message holds the real score, not a shuffled one
    assert copy.shuffled_in_groups["max"] < 0.99 and "so a score of 1.00 is no proof" in copy.reliability_caveat


def test_a_real_agreement_keeps_its_verdict():
    rng = _rng(4)
    Z = rng.standard_normal((150, 10))
    a, b = (Z @ rng.standard_normal((10, 40)) + 0.2 * rng.standard_normal((150, 40)) for _ in range(2))
    groups = [i % 4 for i in range(150)]
    plain, r = md.meaning_diff(a, b), md.meaning_diff(a, b, groups=groups)
    assert r.verdict == plain.verdict != "BROKEN" and r.agreement == plain.agreement
    assert r.reliable is True and r.reliability_caveat == plain.reliability_caveat
    assert r.shuffled_in_groups["mean"] < 0.1 and r.shuffled_in_groups["mean"] < r.shuffled_in_groups["max"]
    assert r.to_dict() == md.meaning_diff(a, b, groups=groups).to_dict()
    assert r.shuffled_in_groups != md.meaning_diff(a, b, groups=groups, seed=1).shuffled_in_groups


def test_half_of_the_score_is_the_limit_and_broken_stays_broken():
    rng = _rng(5)
    tokens = rng.integers(1, 3, 200)
    shared = rng.standard_normal((200, 12))
    def one(k):
        return shared @ rng.standard_normal((12, 60)) + k * np.outer(tokens, rng.standard_normal(60))
    seen = set()
    for k in (0.0, 2.0, 4.0, 6.0, 9.0, 14.0, 25.0):
        a, b = one(k), one(k)
        r = md.meaning_diff(a, b, groups=tokens.tolist())
        if md.meaning_diff(a, b).verdict == "BROKEN":
            assert r.verdict == "BROKEN"
        else:
            assert (r.verdict == "VOID") == (r.shuffled_in_groups["mean"] >= 0.5 * r.agreement)
        seen.add(r.verdict)
    assert "VOID" in seen and seen & {"HEALTHY", "DRIFTED"}
    noise = md.meaning_diff(rng.standard_normal((200, 30)), rng.standard_normal((200, 30)), groups=tokens.tolist())
    assert noise.verdict == "BROKEN" and noise.reliable is True


def test_without_groups_nothing_changes_and_bad_groups_are_refused():
    a, b, tokens = _read_at_position_0(n=40)
    r = md.meaning_diff(a, b)
    assert r.shuffled_in_groups is None and "shuffled_in_groups" not in r.to_dict() and "shuffled_in_groups" not in r
    for kw, why in ((dict(groups=tokens[:-1]), "must match"), (dict(groups=range(40)), "too many"),
                    (dict(groups=tokens, shuffles=0), "at least 1"), (dict(groups=np.array(tokens[:-1] + [np.nan])), "missing"),
                    (dict(groups=[(t, float("nan")) for t in tokens]), "missing"), (dict(groups=tokens[:-1] + [None]), "missing")):
        with pytest.raises(ValueError, match=why):
            md.meaning_diff(a, b, **kw)
    with pytest.raises(ValueError, match="at least four concepts"):
        md.meaning_diff(a[:3], b[:3], groups=[1, 1, 1])


def test_the_largest_direction_is_the_first_component():
    rng = _rng(6)
    X = rng.standard_normal((80, 30)) + 12 * np.outer(rng.standard_normal(80), rng.standard_normal(30))
    for norm_equalized in (True, False):
        R = X - X.mean(0)
        if norm_equalized:
            R = R / np.linalg.norm(R, axis=1, keepdims=True)
        u, e, v = np.linalg.svd(R, full_matrices=False)
        share, rest = md._without_largest_direction(X, norm_equalized)
        assert abs(share - e[0] ** 2 / (e ** 2).sum()) < 1e-6
        assert np.allclose(rest, R - e[0] * np.outer(u[:, 0], v[0]), atol=1e-6)
    share, rest = md._without_largest_direction(np.ones((5, 4)), True)
    assert share == 0.0 and not rest.any()


def test_the_warning_needs_a_dominant_direction_and_a_score():
    rng = _rng(7)
    Z = rng.standard_normal((150, 10))
    a, b = (Z @ rng.standard_normal((10, 40)) + 0.2 * rng.standard_normal((150, 40)) for _ in range(2))
    r = md.meaning_diff(a, b)
    assert r.verdict != "BROKEN" and r.reliable is True and "one single direction" not in r.reliability_caveat
    x, _, _ = _read_at_position_0()
    r = md.meaning_diff(x, rng.standard_normal((200, 64)))            # one model is dominated, but nothing is shared
    assert r.verdict == "BROKEN" and r.reliable is True


def test_groups_that_are_too_small_are_refused_and_never_make_a_good_pair_void():
    """A shuffle that moves few concepts leaves any score standing. Without the refusal a faithful pair reads VOID here."""
    rng = _rng(8)
    n = 120
    Z = rng.standard_normal((n, 40))
    a, b = Z @ rng.standard_normal((40, 64)), Z @ rng.standard_normal((40, 80)) + 0.3 * rng.standard_normal((n, 80))
    assert md.meaning_diff(a, b).verdict == "DRIFTED"
    for alone in (30, 60, 90, 110, n):
        with pytest.raises(ValueError, match="too many"):
            md.meaning_diff(a, b, groups=[f"word {i}" for i in range(alone)] + ["rest"] * (n - alone))
    for groups in ([i // 4 for i in range(n)], [f"word {i}" for i in range(29)] + ["rest"] * (n - 29)):
        r = md.meaning_diff(a, b, groups=groups)                     # the finest groups that are allowed
        assert r.verdict == "DRIFTED" and r.reliable is True
        assert 0.7 < r.shuffled_in_groups["moved"] < 0.8


def test_a_dominant_direction_that_the_groups_do_not_explain_is_still_named():
    a, b, tokens = _read_at_position_0()
    r = md.meaning_diff(a, b, groups=[i % 3 for i in range(len(tokens))])
    assert r.verdict == "HEALTHY" and r.reliable is False and r.shuffled_in_groups["mean"] < 0.1
    assert "one single direction holds" in r.reliability_caveat and "explain less than half" in r.reliability_caveat
    assert "Pass groups=" in md.meaning_diff(a, b).reliability_caveat


def test_templates_take_the_same_control():
    a, b, tokens = _read_at_position_0()
    rng = _rng(9)
    Ta, Tb = (np.stack([x + 0.1 * rng.standard_normal(x.shape) for _ in range(4)]) for x in (a, b))
    plain, r = md.meaning_diff_templates(Ta, Tb), md.meaning_diff_templates(Ta, Tb, groups=tokens, shuffles=5)
    assert plain.verdict != "BROKEN" and plain.shuffled_in_groups is None
    assert r.verdict == "VOID" and r.reliable is False and r.reliability == plain.reliability
    assert r.shuffled_in_groups["shuffles"] == 5
    assert r.shuffled_in_groups != md.meaning_diff_templates(Ta, Tb, groups=tokens, shuffles=5, seed=1).shuffled_in_groups


def _only_tokens(n, weights, rng):
    """Unrelated models that share only a direction set by token count, one weight per model."""
    tokens = rng.integers(1, 3, n)
    return [rng.standard_normal((n, 64)) + w * np.outer(tokens, rng.standard_normal(64)) for w in weights], tokens.tolist()


def test_a_score_that_rests_on_a_smaller_shared_direction_is_marked_too():
    """The direction holds about half of the spread, so its share alone gives no warning. Taking it out does."""
    (a, b), tokens = _only_tokens(200, (2.0, 2.0), _rng(10))
    assert max(md._without_largest_direction(x, True)[0] for x in (a, b)) < md.ONE_DIRECTION
    r = md.meaning_diff(a, b)
    assert r.verdict == "HEALTHY" and r.reliable is False and "rests on one single direction" in r.reliability_caveat
    assert md.meaning_diff(a, b, groups=tokens).verdict == "VOID"
    rng = _rng(15)
    tokens = 1 + (rng.random(200) < 0.2)                             # one word in five has two tokens
    a, b = (rng.standard_normal((200, 64)) + 3 * np.outer(tokens, rng.standard_normal(64)) for _ in range(2))
    r = md.meaning_diff(a, b)                                        # what is left must be compared as cosines too
    assert r.verdict != "BROKEN" and r.reliable is False and "rests on one" in r.reliability_caveat


def test_one_dominated_model_is_enough_for_the_warning():
    for weights in ((40.0, 1.6), (1.6, 40.0)):
        (a, b), _ = _only_tokens(80, weights, _rng(11))              # under 90 concepts only the share is looked at
        shares = sorted(md._without_largest_direction(x, True)[0] for x in (a, b))
        assert shares[0] < md.ONE_DIRECTION < shares[1]
        r = md.meaning_diff(a, b)
        assert r.verdict != "BROKEN" and r.reliable is False and "one single direction holds" in r.reliability_caveat


def test_what_the_automatic_warning_does_not_see():
    """Two limits that the module states: fewer than 90 concepts, and a pattern with more than one direction."""
    (a, b), tokens = _only_tokens(80, (2.0, 2.0), _rng(10))
    r = md.meaning_diff(a, b)
    assert r.verdict == "HEALTHY" and r.reliable is True             # wrong, and not seen
    assert md.meaning_diff(a, b, groups=tokens).verdict == "VOID"    # the control sees it
    rng = _rng(12)
    tokens = rng.integers(0, 6, 200)
    a, b = (rng.standard_normal((200, 64)) + 3 * rng.standard_normal((6, 64))[tokens] for _ in range(2))
    r = md.meaning_diff(a, b)
    assert r.verdict == "HEALTHY" and r.reliable is True
    assert md.meaning_diff(a, b, groups=tokens.tolist()).verdict == "VOID"


def test_the_limits_are_frozen():
    assert (md.VOID_SHARE, md.ONE_DIRECTION, md.LEFT_OVER, md.ENOUGH) == (0.50, 0.70, 0.50, 90)


def test_each_limit_decides_where_it_says(monkeypatch):
    (a, b), tokens = _only_tokens(120, (1.0, 1.0), _rng(13))
    with monkeypatch.context() as m:                                 # VOID from this share of the score on, on the mean
        r = md.meaning_diff(a, b, groups=tokens)
        share = r.shuffled_in_groups["mean"] / r.agreement
        assert r.shuffled_in_groups["max"] / r.agreement > share + 0.004
        for limit, void in ((share - 0.001, True), (share + 0.001, False)):
            m.setattr(md, "VOID_SHARE", limit)
            assert (md.meaning_diff(a, b, groups=tokens).verdict == "VOID") is void
    (a, b), tokens = _only_tokens(120, (2.0, 2.0), _rng(13))
    largest = max(md._without_largest_direction(x, True)[0] for x in (a, b))
    with monkeypatch.context() as m:                                 # the share of the spread, with the second test off
        m.setattr(md, "ENOUGH", 10 ** 9)
        for limit, reliable in ((largest, False), (largest + 1e-9, True)):
            m.setattr(md, "ONE_DIRECTION", limit)
            assert md.meaning_diff(a, b).reliable is reliable
    with monkeypatch.context() as m:                                 # the number of concepts
        for limit, reliable in ((120, False), (121, True)):
            m.setattr(md, "ENOUGH", limit)
            assert md.meaning_diff(a, b).reliable is reliable
    rng = _rng(14)                                                   # a pair that shares a direction and more than that
    Z = np.column_stack([6 * (np.array(tokens) - 1.5), rng.standard_normal((120, 6))])
    a, b = (Z @ rng.standard_normal((7, 64)) + 2 * rng.standard_normal((120, 64)) for _ in range(2))
    rest = [md.rdm(md._without_largest_direction(x, True)[1])[np.triu_indices(120, 1)] for x in (a, b)]
    r = md.meaning_diff(a, b)
    share = float(np.corrcoef(*rest)[0, 1]) / r.agreement
    assert r.verdict != "BROKEN" and 0.1 < share < 0.95
    with monkeypatch.context() as m:                                 # what is left without the largest direction
        m.setattr(md, "ONE_DIRECTION", 1.1)
        for limit, reliable in ((share - 0.001, True), (share + 0.001, False)):
            m.setattr(md, "LEFT_OVER", limit)
            assert md.meaning_diff(a, b).reliable is reliable


def test_the_warning_works_in_both_geometries_and_through_templates():
    """The direction is gone, but the length of what is left still tells the token count. Compared by distance, the
    scrambled model kept all of its score, and the templates path called it HEALTHY and reliable."""
    for weight, seed in ((2.0, 1), (3.0, 2), (6.0, 3)):
        (a, b), tokens = _only_tokens(200, (weight, weight), _rng(seed))
        Ta, Tb = (np.stack([x, x]) for x in (a, b))
        for r in (md.meaning_diff(a, b), md.meaning_diff_templates(Ta, Tb),
                  md.meaning_diff(*(x / np.linalg.norm(x, axis=1, keepdims=True) for x in (a, b)), norm_equalized=False)):
            assert r.verdict != "BROKEN" and r.reliable is False and "one single direction" in r.reliability_caveat
        assert md.meaning_diff_templates(Ta, Tb, groups=tokens).verdict == "VOID"


def test_the_control_is_the_score_of_the_shuffled_model():
    rng = _rng(16)
    for n, weight in ((60, 0.0), (60, 1.0), (12, 0.0)):
        (a, b), tokens = _only_tokens(n, (weight, weight), rng)
        a = a + 2 * b                                                # something real is shared too
        for norm_equalized in (True, False):
            got = md.meaning_diff(a, b, groups=tokens, shuffles=9, seed=4, norm_equalized=norm_equalized).shuffled_in_groups
            orders = md.orders_inside(tokens, n, 9, 4)
            again = [md.meaning_diff(a[o], b, norm_equalized=norm_equalized).agreement for o in orders]
            assert abs(got["mean"] - np.mean(again)) < 1e-4 and abs(got["max"] - np.max(again)) < 1e-4


def test_models_that_give_every_concept_the_same_vector_are_broken():
    """An extraction that failed, or position 0 read behind a start token. Rounding alone made this 1.0, HEALTHY, reliable."""
    rng = _rng(17)
    for n in (3, 7, 20, 100):
        same = [np.tile(rng.standard_normal(d).astype("float32"), (n, 1)) for d in (64, 96)]
        almost = [x * (1 + 1e-7 * rng.standard_normal(x.shape)) for x in same]
        for a, b in ((same[0], same[1]), (np.zeros((n, 8)), np.zeros((n, 8))), (almost[0], almost[1]),
                     (same[0], rng.standard_normal((n, 64))), (rng.standard_normal((n, 64)), same[1])):
            for r in (md.meaning_diff(a, b), md.meaning_diff(a, b, norm_equalized=False), md.meaning_diff_templates(np.stack([a, a]), np.stack([b, b]))):
                assert (r.agreement, r.verdict, r.reliable) == (0.0, "BROKEN", False) and "same vector" in r.reliability_caveat
                assert r.divergent_concepts == []
        r = md.meaning_diff(same[0], same[1], groups=[0] * n if n > 3 else None)
        assert r.verdict == "BROKEN" and (n == 3 or r.shuffled_in_groups["max"] == 0.0)
    for part in (1e3, 1e5):                                          # close together for their size, but not the same
        far = rng.standard_normal((50, 64)) + part
        assert md.meaning_diff(far, far).verdict == "HEALTHY"
    for n in (1, 2):                                                 # 1.0 by definition, as before
        r = md.meaning_diff(np.ones((n, 4)), np.ones((n, 4)))
        assert (r.agreement, r.verdict, r.reliable) == (1.0, "HEALTHY", True)


def test_a_label_can_be_a_row_of_several():
    """Two models that split words differently: both token counts together are the label."""
    a, b, tokens = _read_at_position_0(n=60)
    other = [t % 2 for t in range(60)]
    as_pairs = md.meaning_diff(a, b, groups=list(zip(tokens, other)))
    assert as_pairs.shuffled_in_groups == md.meaning_diff(a, b, groups=np.column_stack([tokens, other])).shuffled_in_groups
    assert as_pairs.shuffled_in_groups == md.meaning_diff(a, b, groups=[f"{t} {o}" for t, o in zip(tokens, other)]).shuffled_in_groups
    assert as_pairs.verdict == "VOID"


def test_the_largest_direction_is_looked_for_in_the_geometry_that_is_compared():
    """One concept with a very long vector in both models decides every distance, and no angle."""
    rng = _rng(18)
    a, b = rng.standard_normal((50, 64)), rng.standard_normal((50, 64))
    a[0], b[0] = 15 * a[0], 15 * b[0]
    r = md.meaning_diff(a, b, norm_equalized=False)
    assert r.verdict == "HEALTHY" and r.reliable is False and "one single direction holds" in r.reliability_caveat
    assert md.meaning_diff(a, b).verdict == "BROKEN"


def test_a_value_that_is_not_a_number_is_broken_and_says_so():
    rng = _rng(19)
    for n in (2, 30):
        good, bad, endless = rng.standard_normal((n, 16)), rng.standard_normal((n, 16)), rng.standard_normal((n, 16))
        bad[1, 3], endless[0, 0] = np.nan, np.inf
        for a, b in ((bad, good), (good, bad), (endless, good)):
            r = md.meaning_diff(a, b)
            assert (r.agreement, r.verdict, r.reliable) == (0.0, "BROKEN", False) and "not a finite number" in r.reliability_caveat


def test_labels_may_come_out_of_a_tensor():
    """A torch tensor gives tensors of one number, and two of them with the same number are two different keys."""
    class Number:
        def __init__(self, value):
            self.value = value

        def tolist(self):
            return self.value

    a, b, tokens = _read_at_position_0(n=60)
    plain = md.meaning_diff(a, b, groups=tokens)
    for labels in ([Number(t) for t in tokens], np.array(tokens), [Number([t, 1]) for t in tokens], [str(t) for t in tokens]):
        assert md.meaning_diff(a, b, groups=labels).to_dict() == plain.to_dict()
