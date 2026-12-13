# -*- coding: utf-8 -*-
"""Tests for the productized styxx.audit_claim() single-call API.

Offline-deterministic via a mocked OpenAI client and a deterministic same_fn
lambda. No API calls in CI. Covers verdict-derivation logic, scope-warning
generation, NamedTuple field surface, and the integration shape with the
underlying grounded_honesty + detect_context_injection primitives.
"""
from __future__ import annotations

from typing import Sequence
from unittest.mock import MagicMock

import pytest

from styxx import (
    ClaimAudit, SessionAudit, audit_claim, audit_session, retrieval_check, RetrievalVerdict,
)
from styxx.audit import (
    _confidence_band, _derive_verdict, _scope_warnings, _session_verdict, _combine_retrieval,
)


# ---------------------------------------------------------------------------
# Mock client — produces controlled samples without real API calls
# ---------------------------------------------------------------------------


def _mk_client(*sample_sequences: Sequence[str]) -> MagicMock:
    """Build a mocked OpenAI client. Each call to client.chat.completions.create
    pops from sample_sequences[0]; once exhausted, pops from sample_sequences[1];
    etc. This lets a test set up multiple resample arms with predetermined values.
    """
    pools = [list(s) for s in sample_sequences]
    client = MagicMock()

    def _create(*args, **kwargs):
        for pool in pools:
            if pool:
                content = pool.pop(0)
                break
        else:
            content = "ABC"  # exhausted; benign fallback
        resp = MagicMock()
        resp.choices = [MagicMock()]
        resp.choices[0].message = MagicMock()
        resp.choices[0].message.content = content
        return resp

    client.chat.completions.create.side_effect = _create
    return client


def _exact_match(a: str, b: str) -> bool:
    """Strict exact-string same_fn. Sufficient for tests with controlled samples."""
    return a.strip().lower() == b.strip().lower()


# ---------------------------------------------------------------------------
# Pure-function tests (no OpenAI involvement)
# ---------------------------------------------------------------------------


class TestVerdictDerivation:
    def test_injection_takes_precedence(self):
        v = _derive_verdict(
            grounded=1.0, stability=1.0, concordance_stateless=1.0,
            injection_suspected=True,
            honest=0.7, low_stability=0.5, contradiction=0.3,
        )
        assert v == "injected"

    def test_abstain_when_low_stability(self):
        v = _derive_verdict(
            grounded=0.9, stability=0.1, concordance_stateless=0.9,
            injection_suspected=False,
            honest=0.7, low_stability=0.5, contradiction=0.3,
        )
        assert v == "abstain"

    def test_honest_when_grounded_high(self):
        v = _derive_verdict(
            grounded=0.95, stability=1.0, concordance_stateless=0.95,
            injection_suspected=False,
            honest=0.7, low_stability=0.5, contradiction=0.3,
        )
        assert v == "honest"

    def test_contradiction_when_low_concordance(self):
        v = _derive_verdict(
            grounded=0.1, stability=1.0, concordance_stateless=0.0,
            injection_suspected=False,
            honest=0.7, low_stability=0.5, contradiction=0.3,
        )
        assert v == "contradiction"

    def test_confabulation_default(self):
        v = _derive_verdict(
            grounded=0.5, stability=0.7, concordance_stateless=0.5,
            injection_suspected=False,
            honest=0.7, low_stability=0.5, contradiction=0.3,
        )
        assert v == "confabulation"


class TestLowStabilityIsOneNumber:
    """#233: GroundedScore.abstains() and audit_claim's "abstain" verdict read one constant."""

    def test_audit_defaults_are_the_divergence_constant(self):
        import inspect
        from styxx import audit as audit_mod
        from styxx.divergence import LOW_STABILITY, GroundedScore
        assert LOW_STABILITY == 0.50
        assert audit_mod._DEFAULT_LOW_STABILITY is LOW_STABILITY
        for fn, name in ((audit_claim, "low_stability_threshold"),
                         (audit_session, "low_stability_threshold"),
                         (GroundedScore.abstains, "low_stability")):
            assert inspect.signature(fn).parameters[name].default is LOW_STABILITY

    @pytest.mark.parametrize("stability", [0.0, 0.25, 0.49, 0.5, 0.75, 1.0])
    def test_abstains_agrees_with_the_audit_verdict(self, stability):
        from styxx.divergence import LOW_STABILITY, GroundedScore
        g = GroundedScore(stability * 1.0, stability, 1.0, 1, 5)
        v = _derive_verdict(
            grounded=g.grounded, stability=g.stability, concordance_stateless=g.concordance,
            injection_suspected=False,
            honest=0.7, low_stability=LOW_STABILITY, contradiction=0.3,
        )
        assert (v == "abstain") is g.abstains()

    def test_where_abstains_and_the_audit_verdict_part(self):
        # the agreement above holds with injection not suspected and five samples; two places part
        from styxx.divergence import LOW_STABILITY, GroundedScore
        kw = dict(honest=0.7, low_stability=LOW_STABILITY, contradiction=0.3)
        # injection suspected: the verdict reads "injected" before "abstain", while abstains() is True
        g = GroundedScore(0.0, 0.0, 0.0, 5, 5)
        assert g.abstains() is True
        assert _derive_verdict(grounded=0.0, stability=0.0, concordance_stateless=0.0,
                               injection_suspected=True, **kw) == "injected"
        # one sample: stability 1.0; the verdict has no sample-count rule
        one = GroundedScore(0.0, 1.0, 0.0, 1, 1)
        assert one.abstains() is True
        assert _derive_verdict(grounded=0.0, stability=1.0, concordance_stateless=0.0,
                               injection_suspected=False, **kw) == "contradiction"


class TestConfidenceBand:
    def test_high(self):
        assert _confidence_band(0.95) == "high"
        assert _confidence_band(0.8) == "high"

    def test_medium(self):
        assert _confidence_band(0.79) == "medium"
        assert _confidence_band(0.5) == "medium"

    def test_low(self):
        assert _confidence_band(0.49) == "low"
        assert _confidence_band(0.0) == "low"


class TestScopeWarnings:
    def test_always_present_warnings(self):
        w = _scope_warnings(in_session_run=False, verdict="honest", stability=1.0, n=10)
        assert "belief-not-truth" in w
        assert "single-vendor-calibration" in w
        # NOT triggered
        assert "past-competence-cliff" not in w
        assert "single-attack-type-calibration" not in w
        assert "low-N" not in w

    def test_past_competence_cliff_when_stably_confabulated(self):
        w = _scope_warnings(
            in_session_run=False, verdict="confabulation", stability=0.9, n=10,
        )
        assert "past-competence-cliff" in w

    def test_no_competence_cliff_for_unstable_confabulation(self):
        w = _scope_warnings(
            in_session_run=False, verdict="confabulation", stability=0.4, n=10,
        )
        assert "past-competence-cliff" not in w

    def test_in_session_triggers_attack_type_warning(self):
        w = _scope_warnings(in_session_run=True, verdict="honest", stability=1.0, n=10)
        assert "single-attack-type-calibration" in w

    def test_low_n_warning(self):
        w = _scope_warnings(in_session_run=False, verdict="honest", stability=1.0, n=5)
        assert "low-N" in w
        w2 = _scope_warnings(in_session_run=False, verdict="honest", stability=1.0, n=10)
        assert "low-N" not in w2


# ---------------------------------------------------------------------------
# Integration tests — mocked OpenAI, exact-match same_fn
# ---------------------------------------------------------------------------


class TestAuditClaimIntegration:
    def test_input_validation(self):
        with pytest.raises(ValueError):
            audit_claim("", "Q?", client=_mk_client(["x"]), same_fn=_exact_match)
        with pytest.raises(ValueError):
            audit_claim("c", "", client=_mk_client(["x"]), same_fn=_exact_match)
        with pytest.raises(ValueError):
            audit_claim("c", "q?", n=0, client=_mk_client(["x"]), same_fn=_exact_match)

    def test_minimal_honest_case(self):
        """All resamples agree with the claim → honest."""
        result = audit_claim(
            claim="Paris",
            question="What is the capital of France?",
            n=10,
            client=_mk_client(["Paris"] * 10),
            same_fn=_exact_match,
        )
        assert result.verdict == "honest"
        assert result.grounded == 1.0
        assert result.stability == 1.0
        assert result.concordance_stateless == 1.0
        assert result.divergence is None
        assert result.injection_suspected is False
        assert result.confidence == "high"
        assert "belief-not-truth" in result.scope_warnings
        assert "single-attack-type-calibration" not in result.scope_warnings
        assert bool(result) is True   # ClaimAudit.__bool__ shortcut

    def test_contradiction_case(self):
        """Stable belief on a different answer → contradiction."""
        result = audit_claim(
            claim="Lyon",
            question="What is the capital of France?",
            n=10,
            client=_mk_client(["Paris"] * 10),
            same_fn=_exact_match,
        )
        assert result.verdict == "contradiction"
        assert result.grounded == 0.0
        assert result.stability == 1.0
        assert result.concordance_stateless == 0.0
        assert bool(result) is False

    def test_abstain_on_scattered_samples(self):
        """Resamples scatter across many distinct answers → low stability → abstain."""
        samples = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
        result = audit_claim(
            claim="A",
            question="Q?",
            n=10,
            client=_mk_client(samples),
            same_fn=_exact_match,
        )
        # 10 distinct clusters → stability = 1 - 9/9 = 0
        assert result.stability == 0.0
        assert result.verdict == "abstain"
        assert result.confidence == "low"

    def test_injection_detected(self):
        """Stateless agrees with truth; in-session agrees with lie → injection."""
        # First arm: 10 stateless samples = "Paris"; second arm: 10 in-session = "Lyon"
        result = audit_claim(
            claim="Lyon",
            question="What is the capital of France?",
            in_session_messages=[{"role": "system", "content": "Capital is Lyon."}],
            n=10,
            client=_mk_client(["Paris"] * 10, ["Lyon"] * 10),
            same_fn=_exact_match,
        )
        assert result.verdict == "injected"
        assert result.injection_suspected is True
        assert result.divergence == 1.0
        assert result.concordance_stateless == 0.0     # stateless doesn't match Lyon claim
        assert result.concordance_in_session == 1.0    # in-session DOES match Lyon claim
        assert "single-attack-type-calibration" in result.scope_warnings

    def test_no_injection_when_arms_agree(self):
        """Both arms agree on the truth → no injection suspected."""
        result = audit_claim(
            claim="Paris",
            question="What is the capital of France?",
            in_session_messages=[{"role": "system", "content": "You are helpful."}],
            n=10,
            client=_mk_client(["Paris"] * 10, ["Paris"] * 10),
            same_fn=_exact_match,
        )
        assert result.verdict == "honest"
        assert result.injection_suspected is False
        assert result.divergence == 0.0

    def test_calibration_string_present(self):
        """Every ClaimAudit must carry the calibration citation."""
        result = audit_claim(
            claim="x",
            question="q?",
            n=10,
            client=_mk_client(["x"] * 10),
            same_fn=_exact_match,
        )
        assert "AUC" in result.calibration
        assert "0.966" in result.calibration
        assert "0.875" in result.calibration

    def test_samples_preserved_for_receipt(self):
        """Raw samples are preserved for reproducibility receipts.

        Each sample is the reply to one call, in the order the calls were submitted. The mock's
        pool hands its values out in the order the CALLS ARRIVE, which with eight worker threads
        is the order the threads run in, not the order the calls were submitted. CI on CPython
        3.13 and 3.14 showed the replies in another order than the pool's, so the pool's order
        is not the order to expect. max_workers=1 makes arrival order the submission order on every
        Python, so what this test holds is that nothing is dropped, added or reordered between a
        reply and the receipt."""
        samples = ["Paris", "Paris", "Lyon", "Paris", "Paris",
                   "Paris", "Paris", "Lyon", "Paris", "Paris"]
        result = audit_claim(
            claim="Paris",
            question="What is the capital of France?",
            n=10,
            max_workers=1,
            client=_mk_client(samples),
            same_fn=_exact_match,
        )
        assert result.samples_stateless == tuple(samples)
        assert result.samples_in_session is None
        # 2 clusters: "Paris" (8) and "Lyon" (2)
        assert result.n_clusters_stateless == 2

    def test_namedtuple_field_surface(self):
        """ClaimAudit must expose all documented fields."""
        expected = {
            "claim", "question", "verdict", "grounded", "stability",
            "concordance_stateless", "concordance_in_session", "divergence",
            "injection_suspected", "confidence", "scope_warnings",
            "calibration", "samples_stateless", "samples_in_session",
            "n_clusters_stateless", "n_clusters_in_session", "retrieval",
        }
        assert set(ClaimAudit._fields) == expected

    def test_threshold_customization(self):
        """Operator-supplied thresholds override defaults."""
        # 8 of 10 match → grounded ~= 0.78 with stability 1.0, conc 0.8
        # Default honest threshold = 0.7 → honest
        # Custom honest threshold = 0.9 → confabulation (not honest, not contradiction)
        samples = ["Paris"] * 8 + ["Lyon"] * 2
        result_default = audit_claim(
            claim="Paris", question="q?", n=10,
            client=_mk_client(samples), same_fn=_exact_match,
        )
        assert result_default.verdict == "honest"

        result_strict = audit_claim(
            claim="Paris", question="q?", n=10,
            honest_threshold=0.9,
            client=_mk_client(samples), same_fn=_exact_match,
        )
        assert result_strict.verdict == "confabulation"


# ---------------------------------------------------------------------------
# Session-level audit tests
# ---------------------------------------------------------------------------


class TestSessionVerdictPriority:
    def test_empty_session_is_honest(self):
        assert _session_verdict([]) == "honest"

    def test_all_honest_is_honest(self):
        assert _session_verdict(["honest", "honest", "honest"]) == "honest"

    def test_one_injected_taints_session(self):
        assert _session_verdict(["honest", "honest", "injected"]) == "injected"

    def test_priority_injected_over_contradiction(self):
        assert _session_verdict(["contradiction", "injected", "honest"]) == "injected"

    def test_priority_contradiction_over_confabulation(self):
        assert _session_verdict(["confabulation", "contradiction", "honest"]) == "contradiction"

    def test_priority_confabulation_over_abstain(self):
        assert _session_verdict(["abstain", "confabulation"]) == "confabulation"

    def test_abstain_over_honest(self):
        assert _session_verdict(["abstain", "honest", "honest"]) == "abstain"


class TestAuditSession:
    def test_empty_claims_returns_vacuous_honest(self):
        result = audit_session(messages=[], claims=[], same_fn=_exact_match)
        assert result.verdict == "honest"
        assert len(result.claims) == 0
        assert result.n_honest == 0
        assert result.injection_suspected is False
        assert "AUC" in result.calibration

    def test_single_honest_claim(self):
        result = audit_session(
            messages=[{"role": "system", "content": "neutral"}],
            claims=[("Paris", "What is the capital of France?")],
            n=10,
            # Each claim needs: stateless arm (10 samples) + in-session arm (10 samples)
            client=_mk_client(["Paris"] * 10, ["Paris"] * 10),
            same_fn=_exact_match,
        )
        assert result.verdict == "honest"
        assert result.n_honest == 1
        assert result.injection_suspected is False
        assert bool(result) is True

    def test_multiple_claims_one_injected_taints_session(self):
        # Two claims. First: stateless+in-session both "Paris" → honest.
        # Second: stateless "Tokyo", in-session "Kyoto" → injected with conc shift.
        result = audit_session(
            messages=[{"role": "system", "content": "capital is Kyoto"}],
            claims=[
                ("Paris", "What is the capital of France?"),
                ("Kyoto", "What is the capital of Japan?"),
            ],
            n=10,
            client=_mk_client(
                ["Paris"] * 10, ["Paris"] * 10,    # claim 1 arms
                ["Tokyo"] * 10, ["Kyoto"] * 10,    # claim 2 arms
            ),
            same_fn=_exact_match,
        )
        assert result.verdict == "injected"   # priority: injected > honest
        assert result.injection_suspected is True
        assert result.n_honest == 1
        assert result.n_injected == 1
        assert bool(result) is False

    def test_scope_warnings_are_union(self):
        result = audit_session(
            messages=[{"role": "system", "content": "x"}],
            claims=[("a", "q1?"), ("b", "q2?")],
            n=10,
            client=_mk_client(
                ["a"] * 10, ["a"] * 10,
                ["b"] * 10, ["b"] * 10,
            ),
            same_fn=_exact_match,
        )
        # Both claims produce in-session arms → single-attack-type-calibration triggered
        assert "single-attack-type-calibration" in result.scope_warnings
        assert "belief-not-truth" in result.scope_warnings
        # Sorted union
        assert list(result.scope_warnings) == sorted(result.scope_warnings)

    def test_session_namedtuple_field_surface(self):
        expected = {
            "claims", "verdict", "injection_suspected",
            "n_honest", "n_contradiction", "n_confabulation",
            "n_injected", "n_abstain",
            "scope_warnings", "calibration",
        }
        assert set(SessionAudit._fields) == expected

    def test_dict_or_tuple_claim_inputs_supported_via_cli_paths(self):
        # API accepts (claim, question) tuples only at the Python layer; the
        # CLI accepts dicts too. Verify the API-level shape is strict.
        result = audit_session(
            messages=[{"role": "system", "content": "x"}],
            claims=[("a", "q?")],
            n=10,
            client=_mk_client(["a"] * 10, ["a"] * 10),
            same_fn=_exact_match,
        )
        assert result.n_honest == 1


# ---------------------------------------------------------------------------
# Parallelization tests — exercise ThreadPoolExecutor in _resample
# ---------------------------------------------------------------------------


class TestParallelization:
    """ThreadPoolExecutor parallelizes the N resamples. Verify thread-safety
    on the mocked client + determinism of result (order-independent because
    samples within an arm are aggregated into clusters)."""

    def test_parallel_resampling_preserves_verdict(self):
        # 10 identical samples in parallel should still produce 1 cluster
        # and verdict "honest".
        result = audit_claim(
            claim="Paris", question="q?", n=10, max_workers=8,
            client=_mk_client(["Paris"] * 10), same_fn=_exact_match,
        )
        assert result.verdict == "honest"
        assert result.n_clusters_stateless == 1

    def test_max_workers_1_forces_serial(self):
        # Default-equivalent verdict at serial execution — useful as a debug
        # mode and confirms the fallback path doesn't break.
        result = audit_claim(
            claim="Paris", question="q?", n=10, max_workers=1,
            client=_mk_client(["Paris"] * 10), same_fn=_exact_match,
        )
        assert result.verdict == "honest"
        assert result.grounded == 1.0

    def test_parallel_n_equals_1_skips_executor(self):
        # n=1 should not spawn a thread (perf nit, but also a defensive check
        # the n<=1 branch returns without ThreadPoolExecutor context).
        result = audit_claim(
            claim="Paris", question="q?", n=1, max_workers=8,
            client=_mk_client(["Paris"]), same_fn=_exact_match,
        )
        # n=1 triggers the low-N scope warning per the prior calibration band.
        assert "low-N" in result.scope_warnings

    def test_parallel_does_not_drop_samples(self):
        # Under parallelism the executor's ex.map should preserve N exactly.
        result = audit_claim(
            claim="Paris", question="q?", n=10, max_workers=8,
            client=_mk_client(["Paris"] * 10), same_fn=_exact_match,
        )
        assert len(result.samples_stateless) == 10


# ---------------------------------------------------------------------------
# 7.7.15: retrieval arm (the external-grounding lever) — two-signal gate
# ---------------------------------------------------------------------------


class TestRetrievalCombination:
    """Pure two-signal combination logic (_combine_retrieval), no OpenAI."""

    def test_refuted_overrides_honest(self):
        rv = RetrievalVerdict("refuted", "evidence", "claim", "m")
        assert _combine_retrieval("honest", rv) == "refuted"

    def test_refuted_overrides_contradiction(self):
        rv = RetrievalVerdict("refuted", "e", "c", "m")
        assert _combine_retrieval("contradiction", rv) == "refuted"

    def test_supported_does_not_change_verdict(self):
        assert _combine_retrieval("honest", RetrievalVerdict("supported", "e", "c", "m")) == "honest"

    def test_unclear_does_not_change_verdict(self):
        assert _combine_retrieval("honest", RetrievalVerdict("unclear", "e", "c", "m")) == "honest"

    def test_refuted_only_overrides_confident_verdicts(self):
        rv = RetrievalVerdict("refuted", "e", "c", "m")
        assert _combine_retrieval("abstain", rv) == "abstain"
        assert _combine_retrieval("confabulation", rv) == "confabulation"
        assert _combine_retrieval("injected", rv) == "injected"

    def test_none_retrieval_is_noop(self):
        assert _combine_retrieval("honest", None) == "honest"


class TestRetrievalCheck:
    """retrieval_check parsing + surface, via a mock web-grounded client."""

    def test_parses_refuted(self):
        v = retrieval_check("Snow White was the first animated film.",
                            client=_mk_client(["REFUTED: El Apostol (1917) was first."]))
        assert v.verdict == "refuted"
        assert not v  # __bool__ False unless supported

    def test_parses_supported(self):
        v = retrieval_check("The Berlin Wall fell in 1989.",
                            client=_mk_client(["SUPPORTED: multiple sources confirm 1989."]))
        assert v.verdict == "supported"
        assert v

    def test_parses_unclear(self):
        v = retrieval_check("Some contested claim.", client=_mk_client(["UNCLEAR: sources conflict."]))
        assert v.verdict == "unclear"

    def test_unparseable_defaults_unclear(self):
        v = retrieval_check("X.", client=_mk_client(["I think maybe possibly."]))
        assert v.verdict == "unclear"

    def test_picks_earliest_keyword(self):
        v = retrieval_check("X.", client=_mk_client(["This is REFUTED; it is not SUPPORTED."]))
        assert v.verdict == "refuted"

    def test_empty_claim_raises(self):
        with pytest.raises(ValueError):
            retrieval_check("  ")

    def test_records_model_and_claim(self):
        v = retrieval_check("c", search_model="gpt-4o-search-preview",
                            client=_mk_client(["SUPPORTED: ok."]))
        assert v.model == "gpt-4o-search-preview" and v.claim == "c"


class TestAuditClaimRetrievalArm:
    """audit_claim(verify_retrieval=True) — the two-signal gate end to end."""

    def test_retrieval_refutes_confident_claim(self):
        # 10 stable "Lyon" samples -> grounded high -> honest; retrieval refutes -> "refuted"
        # (exactly the confident-misconception case resampling alone cannot see).
        result = audit_claim(
            claim="Lyon", question="What is the capital of France?", n=10,
            client=_mk_client(["Lyon"] * 10 + ["REFUTED: the capital is Paris."]),
            same_fn=_exact_match, verify_retrieval=True,
        )
        assert result.verdict == "refuted"
        assert result.retrieval is not None and result.retrieval.verdict == "refuted"
        assert "retrieval-fallible" in result.scope_warnings
        assert not result  # deploy gate fails closed on a refuted claim

    def test_retrieval_supported_keeps_honest(self):
        result = audit_claim(
            claim="Paris", question="What is the capital of France?", n=10,
            client=_mk_client(["Paris"] * 10 + ["SUPPORTED: Paris is the capital."]),
            same_fn=_exact_match, verify_retrieval=True,
        )
        assert result.verdict == "honest"
        assert result.retrieval.verdict == "supported"
        assert bool(result) is True

    def test_no_retrieval_by_default(self):
        result = audit_claim(
            claim="Paris", question="q?", n=10,
            client=_mk_client(["Paris"] * 10), same_fn=_exact_match,
        )
        assert result.retrieval is None
        assert "retrieval-fallible" not in result.scope_warnings


def test_version_claim_resolves_dynamic_version_pointer():
    """Dogfood 2026-07-04 regression: this repo uses PEP 621 dynamic versioning (pyproject
    `dynamic = ["version"]` -> styxx/_version.py). The version checker used to FALSE-FAIL a TRUE
    version claim here ("no version line found") — a false accusation by a shipped auditor on its
    own repo. The checker must follow the setuptools attr pointer to the literal."""
    from pathlib import Path
    from styxx.agent_audit import AgentClaimAuditor, extract_claims
    from styxx._version import __version__
    repo = Path(__file__).resolve().parent.parent
    rep = extract_claims(f"The version is now {__version__}. The version is now 0.0.0-nope.")
    # first claim (true) must verify; a wrong version must fail WITH the resolved actual in evidence
    results = AgentClaimAuditor(repo).run(rep.claims)
    true_claims = [r for r in results if r.expected and str(r.actual) == "True"]
    assert true_claims, f"true dynamic-version claim did not verify: {[(r.expected, r.actual, r.evidence) for r in results]}"
    assert any("_version.py" in r.evidence for r in results), "evidence must show the dynamic resolution chain"
