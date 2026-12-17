# -*- coding: utf-8 -*-
"""Offline tests for styxx.meaning_integrity — the machine-side meaning-integrity monitor.
Uses a synthetic human reference + a model embedding that shares its latent structure, so the
alignment is genuine, then checks the monitor's defining properties hold."""
import numpy as np
import pytest

from styxx.meaning_integrity import (
    MeaningReference, MeaningVitalSign,
    meaning_alignment, meaning_dispersion, per_concept_alignment, meaning_integrity_report,
    meaning_agreement,
)


def _setup(N=80, F=12, D=64, seed=0):
    """A human reference and a model embedding that share a latent code (so they genuinely align)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((N, 8))
    human = Z @ rng.standard_normal((8, F)) + 0.1 * rng.standard_normal((N, F))
    model = Z @ rng.standard_normal((8, D)) + 0.1 * rng.standard_normal((N, D))
    return MeaningReference(human, words=[f"c{i}" for i in range(N)]), model, rng


def test_alignment_is_positive_when_geometry_shared():
    ref, model, _ = _setup()
    assert meaning_alignment(model, ref) > 0.3


def test_invariant_to_rotation_scale_translation():
    ref, model, rng = _setup()
    base = meaning_alignment(model, ref)
    Q, _ = np.linalg.qr(rng.standard_normal((model.shape[1], model.shape[1])))
    assert abs(meaning_alignment(model @ Q, ref) - base) < 1e-6     # rotation
    assert abs(meaning_alignment(model * 7.3, ref) - base) < 1e-6   # isotropic scale
    assert abs(meaning_alignment(model + 3.1, ref) - base) < 1e-6   # translation


def test_sensitive_to_shuffle():
    ref, model, rng = _setup()
    shuffled = model[rng.permutation(model.shape[0])]
    assert abs(meaning_alignment(shuffled, ref)) < 0.15


def test_dispersion_catches_collapse_that_alignment_misses():
    ref, model, _ = _setup()
    base_a = meaning_alignment(model, ref)
    base_d = meaning_dispersion(model)
    collapsed = 0.1 * model + 0.9 * model.mean(0)          # uniform blur toward the mean
    assert abs(meaning_alignment(collapsed, ref) - base_a) < 1e-6   # angular channel is blind (by design)
    assert meaning_dispersion(collapsed) / base_d < 0.2            # dispersion channel catches it


def test_localizes_corrupted_concepts():
    ref, model, rng = _setup()
    N = model.shape[0]; k = N // 3
    C = rng.choice(N, k, replace=False)
    corrupted = model.copy()
    corrupted[C] = model[rng.permutation(N)][:k]
    pc = per_concept_alignment(corrupted, ref)
    assert pc[C].mean() < np.delete(pc, C).mean()         # corrupted concepts score lower


def test_vital_sign_verdicts():
    ref, model, rng = _setup()
    vs = MeaningVitalSign(ref).calibrate(model)
    assert vs.check(model)["status"] == "HEALTHY"
    assert vs.check(model[rng.permutation(model.shape[0])])["status"] == "BROKEN"
    collapsed = 0.2 * model + 0.8 * model.mean(0)
    assert vs.check(collapsed)["status"] == "DEGRADED"     # caught by the dispersion channel


def test_report_shape_and_keys():
    ref, model, _ = _setup()
    rep = meaning_integrity_report(model, ref, top=5)
    assert set(rep) >= {"alignment", "status", "worst_concepts"}
    assert len(rep["worst_concepts"]) == 5
    assert rep["status"] in {"HEALTHY", "DEGRADED", "BROKEN"}


def test_shape_mismatch_raises():
    ref, model, _ = _setup()
    with pytest.raises(ValueError):
        meaning_alignment(model[:-1], ref)


def test_meaning_agreement_reference_free():
    """Two models that share latent structure agree; a corrupted one diverges, and the divergence is named."""
    _, model_a, rng = _setup(seed=1)
    model_b = model_a + 0.05 * rng.standard_normal(model_a.shape)      # near-identical model
    words = [f"c{i}" for i in range(model_a.shape[0])]
    rep = meaning_agreement(model_a, model_b, words=words)
    assert rep["agreement"] > 0.8                                      # they mean the same
    corrupted = model_a.copy()
    bad = rng.choice(model_a.shape[0], model_a.shape[0] // 4, replace=False)
    corrupted[bad] = model_a[rng.permutation(model_a.shape[0])][:len(bad)]
    rep2 = meaning_agreement(corrupted, model_a, words=words)
    assert rep2["agreement"] < rep["agreement"]                        # corruption lowers agreement
    flagged = {w for w, _ in rep2["most_divergent_concepts"]}
    assert len(flagged & {f"c{i}" for i in bad}) >= 5                  # it names the corrupted concepts


def _token_count_trap(N=200, D=64, seed=3):
    """Two unrelated models that share ONE thing: a large direction set by each word's token count."""
    rng = np.random.default_rng(seed)
    tokens = rng.integers(1, 3, N)
    def model():
        return rng.standard_normal((N, D)) + 40 * np.outer(tokens, rng.standard_normal(D))
    return model(), model(), [int(t) for t in tokens]


def test_shuffling_in_groups_exposes_an_agreement_that_is_only_token_count():
    a, b, tokens = _token_count_trap()
    rep = meaning_agreement(a, b, groups=tokens)
    assert rep["agreement"] > 0.95                                     # looks like the same meaning
    assert rep["shuffled_in_groups"]["mean"] > 0.95                    # and it is the token count alone
    assert rep["shuffled_in_groups"]["moved"] > 0.9
    plain = [meaning_agreement(a[np.random.default_rng(i).permutation(len(a))], b)["agreement"] for i in range(5)]
    assert abs(np.mean(plain)) < 0.1                                   # a plain shuffle does not show it


def test_shuffling_in_groups_leaves_a_real_agreement_standing():
    _, a, rng = _setup(N=200, seed=4)
    b = a @ np.linalg.qr(rng.standard_normal((a.shape[1], a.shape[1])))[0] + 0.1 * rng.standard_normal(a.shape)
    groups = [i % 3 for i in range(len(a))]
    rep = meaning_agreement(a, b, groups=groups)
    assert rep["agreement"] > 0.9
    assert abs(rep["shuffled_in_groups"]["mean"]) < 0.1
    assert rep["shuffled_in_groups"]["mean"] < rep["shuffled_in_groups"]["max"] < 0.2
    assert rep == meaning_agreement(a, b, groups=groups)               # the same seed gives the same answer
    assert rep["shuffled_in_groups"] != meaning_agreement(a, b, groups=groups, seed=1)["shuffled_in_groups"]


def test_groups_are_optional_and_checked():
    a, b, tokens = _token_count_trap(N=40)
    plain, with_groups = meaning_agreement(a, b), meaning_agreement(a, b, groups=tokens, shuffles=3)
    assert set(plain) == {"agreement", "most_divergent_concepts"}      # unchanged without groups
    assert {k: with_groups[k] for k in plain} == plain
    assert with_groups["shuffled_in_groups"]["shuffles"] == 3
    for bad, why in ((dict(groups=tokens[:-1]), "must match"), (dict(groups=range(40)), "too many"),
                     (dict(groups=tokens, shuffles=0), "at least 1")):
        with pytest.raises(ValueError, match=why):
            meaning_agreement(a, b, **bad)
