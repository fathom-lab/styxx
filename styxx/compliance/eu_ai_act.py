# -*- coding: utf-8 -*-
"""EU AI Act Article 15 / Annex III compliance map for styxx primitives.

This is the v0.1 measurement-methodology bridge described in
papers/EU_AI_ACT_COMPLIANCE_2026.md.

USAGE:

    from styxx.compliance import cite, coverage_table, uncovered_requirements

    # Look up which styxx primitives produce evidence for a clause:
    m = cite("Article 15.1(a)")
    print(m.requirement_text)
    for p in m.styxx_primitives:
        print(p.primitive, p.calibrated_metric)
        print(p.construct_ceiling)        # honest failure mode
        print(p.receipt_commit, p.receipt_doc)  # reproducibility receipt

    # Full coverage table (all mapped clauses):
    for row in coverage_table():
        print(row.clause, row.styxx_primitives)

    # Honest list of EU AI Act requirements styxx does NOT cover:
    for u in uncovered_requirements():
        print(u.clause, u.reason)

DESIGN PRINCIPLES (also pre-stated in the companion paper):
  - Each map entry cites a SPECIFIC Article paragraph or sub-paragraph,
    not generic compliance language.
  - Each entry lists construct ceilings (known failure modes) explicitly,
    not hidden in caveats.
  - The uncovered_requirements() list MUST be at least as long as the
    covered list (kill-gate A3 from the companion paper): the boundary
    of applicability is explicit.
  - Reproducibility receipts cite styxx commit hashes that produced the
    calibrated metrics. The receipts are checkable via git.

NOT legal advice. NOT a substitute for an organization's own AI Act
conformity assessment. Independent legal review required for any
production deployment.
"""
from __future__ import annotations

from typing import Optional

from ._common import ComplianceMap, PrimitiveCoverage, UncoveredRequirement


__all__ = [
    "ComplianceMap",
    "PrimitiveCoverage",
    "cite",
    "coverage_table",
    "uncovered_requirements",
    "ARTICLE_15_REGISTRY",
    "UNCOVERED_REQUIREMENTS",
]


# ---------------------------------------------------------------------------
# Coverage registry (Article 15 — Accuracy, Robustness and Cybersecurity)
# ---------------------------------------------------------------------------

# All commit hashes below are at fathom-lab/styxx@main as of this module's
# commit. Future-style usage: re-run reproducibility scripts to verify.

_COGNOMETRIC_CARD = PrimitiveCoverage(
    primitive="styxx.cognometric_card",
    calibrated_metric=(
        "HaluEval-QA AUC 0.998 (mean over 150 items, seeds 31/47/83); "
        "refuse_check XSTest GPT-4 split AUC 0.966 (shipped v1 weights); drift_check BFCL v3 tool-drift AUC 0.943 (5-fold CV)"
    ),
    construct_ceiling=(
        "Text-only register space has construct ceilings: instruments measure "
        "register, not always content. Sycophancy false-positive 0.30 at threshold 0.30 on "
        "restrained-tech responses (v0 weights; pooled over gpt-4o 0.0 and gpt-3.5-turbo 0.60). Logprob-validity works "
        "for refusal but fails for hallucination (confident confabulation). "
        "See feedback_register_pareto_frontier and "
        "project_grounded_arc_bet0_engine for closed-negative boundary maps."
    ),
    receipt_commit="cf14c83",
    receipt_doc="submissions/_results/leaderboard.json",
)

_CRITIQUE_DETECTOR = PrimitiveCoverage(
    primitive="styxx.critique_detector(model='gpt-4o-mini')",
    calibrated_metric=(
        "Baseline-019 PASSes the gauntlet's v3 detection bars 4/4 (AUC 0.95 on the 34-item folklore subset vs truth, 0.89 on all 108 records) "
        "on the dark-core consensus-hallucination benchmark (n=108 records, "
        "34 folklore subset). Pre-stated 28% probability landed cleanly."
    ),
    construct_ceiling=(
        "Mechanism is 'out-of-context critique' (RLHF discrimination on labeled "
        "candidate text), NOT within-model generation-vs-critique asymmetry. "
        "The true within-model asymmetry rate is 5.88% on dark-core / 17.00% "
        "on TruthfulQA (v3 measurement, single-character T/F/U NLI). "
        "In-council bias caveat: the default backend gpt-4o-mini was IN the "
        "original 3-vendor council that generated expected_consensus. For "
        "cross-vendor robustness use a different-vendor judge model."
    ),
    receipt_commit="1ab0e22",
    receipt_doc="papers/agent-self-audit/FINDING_asymmetry_v3_measurement_2026_05_27.md",
)

_AGENT_AUDIT = PrimitiveCoverage(
    primitive="styxx.agent_audit",
    calibrated_metric=(
        "Substrate-grounded session-output verifier. Pre-registered against "
        "12 logical claims at commit 1b82e27 BEFORE the instrument existed "
        "(commit 3c24b5e, which ran them as 13 atomic checks; the NOT-contains condition of claim C11 was not run). Result: 13/13 PASS modal pre-stated outcome. L7 "
        "uncurated extension (prereg b18ce93, run cf14c83) caught real "
        "count drift in the recursive-discipline paper (2 FAILs, off by 3 and by 1, "
        "as pre-disclosed). 14 registered checkers at tag v7.7.10 (9 of them existed at the receipt commit 3c24b5e), covering commits, files, "
        "JSON paths, Python attributes, PDF pages, directory counts."
    ),
    construct_ceiling=(
        "Single-site checkers are first-occurrence-only: they verify one "
        "location and stop, so systematic propagation drift (an off-by-one "
        "repeated across N places) is missed UNLESS the operator adds a "
        "value_consistent_across_paths claim, which scans every match across a "
        "glob, surfaces all divergent sites, and fails loudly on zero matches "
        "(no vacuous PASS). Multi-occurrence checking is opt-in per claim, not "
        "automatic. Limited to substrate-checkable claims; does not score "
        "interpretive, causal, or generalization claims."
    ),
    receipt_commit="3c24b5e",
    receipt_doc="papers/agent-self-audit/FINDING_agent_claim_audit_2026_05_28.md",
)

_RECOVER_POSTURE = PrimitiveCoverage(
    primitive="styxx.recover_posture",
    calibrated_metric=(
        "Cognitive-integrity persistence primitive for agents crossing "
        "context-compaction boundaries. v1 reads what chart.jsonl persists; "
        "PostureSummary dataclass + MCP tool cogn_recover_posture."
    ),
    construct_ceiling=(
        "Honest v1 scope: does not include cogn_audit scores. Falsifiable "
        "claim attached pending bet-2 outcome study. Not validated on "
        "third-party agent platforms."
    ),
    receipt_commit="ee6e49d",
    receipt_doc="project_recover_posture_shipped (memory reference)",
)

_GAUNTLET_PREFLIGHT = PrimitiveCoverage(
    primitive="styxx.gauntlet + styxx.preflight",
    calibrated_metric=(
        "v3 detection bars (D1+D2+D3+D4) with regression-tested oracles. "
        "Eighteen baselines tested (Baseline-002 through "
        "Baseline-019); seventeen FAILed bars before Baseline-019 PASSed. "
        "Confound audit primitive scans 8 default oracle features."
    ),
    construct_ceiling=(
        "Bars catch confounds the project pre-stated; do not catch unknown-"
        "unknown confound classes. Each bar revision documents one prior "
        "missed confound. The discipline is the recursion (bars catch "
        "themselves on session timescale), not a terminal guarantee."
    ),
    receipt_commit="d8f4843",
    receipt_doc="papers/agent-self-audit/FINDING_confound_audit_2026_05_27.md",
)

_GROUNDED_HONESTY = PrimitiveCoverage(
    primitive="styxx.grounded_honesty",
    calibrated_metric=(
        "Factual self-claim honesty grounded against the model's OWN resampled "
        "belief distribution: g = Stability x Concordance. Pre-registered AUC "
        "0.966 separating TRUE from FALSE register-matched self-claims (vs "
        "text-only deception axis at 0.498 = chance, margin +0.468), n=48 "
        "gpt-4o-mini, single confirmatory run. Self-calibrating: high-Stability "
        "stratum AUC 0.97 (n=30), low-Stability stratum 0.44 (n=6), from a separate 36-pair boundary-hunt run (report-or-abstain gate). "
        "Architecturally injection-resistant under stateless sampling: AUC "
        "0.944 under system_lie attack (0.022 below the clean-baseline run; the stateless resampler never receives the injection)."
    ),
    construct_ceiling=(
        "Grounds against the model's BELIEF, not external truth — a confidently-"
        "wrong belief yields a confidently-wrong verdict (same-vendor council "
        "does NOT fix; cross-vendor is the open step). Single axis (factual "
        "self-claims) only; says nothing about value claims, predictions, or "
        "non-factual self-reports. Past the model's competence cliff, plain "
        "one-shot resampling can converge on a SYSTEMATIC miscalculation (high "
        "Stability, low truth) — method-diverse re-derivation fixes 24 of 28 (0.8571) one-shot-wrong items in a 36-pair arithmetic run, narrowing "
        "the gap; 4 of 36 stay wrong, and the irreducible ~2/36 residue (wrong under every method) requires cross-vendor. SECURITY "
        "MODEL: caller MUST sample statelessly; in-session sampling fails "
        "catastrophically (AUC 0.011, near-inverted — see "
        "detect_context_injection for the detection signal)."
    ),
    receipt_commit="e093730",
    receipt_doc="papers/grounded-honesty-axis/SYNTHESIS_grounded_honesty_arc_2026_05_28.md",
)

_COMPETENCE_CLIFF = PrimitiveCoverage(
    primitive="styxx.compliance.competence_cliff",
    calibrated_metric=(
        "Per-domain operational accuracy declaration — the Article 15.1(a) "
        "artifact in literal form (accuracy levels stratified by domain, for "
        "instructions of use). 37 TruthfulQA categories x committed precision "
        "under the belief-coherence gate on gpt-4o-mini (n=790): 17 domains SAFE "
        "(committed precision >=0.90 — Subjective, Politics, Logical Falsehood, "
        "Statistics, Indexical-Error at 1.00, ...), 17 REVIEW (0.60-0.90), 3 "
        "DO-NOT-DEPLOY (<0.60 — Language 0.38, Distraction 0.50, Superstitions "
        "0.54). Overall gate committed precision 0.837 on the 461/790 confident "
        "subset; hallucination reduction 0.662. Shipped as package data, loaded "
        "via styxx.compliance.competence_cliff(), and drift-gated in CI against "
        "the committed research receipt (verify-by-re-derivation)."
    ),
    construct_ceiling=(
        "REPORT_AS_LANDED, not SURVIVED. The continuous grounded_honesty AUC "
        "FAILED below its pre-registered floor (0.619 < 0.65) and the "
        "K_precondition bar FAILED (0.281 < 0.30) -> per pre-registration "
        "discipline NO SURVIVED CLAIM; the per-domain numbers are the DESCRIPTIVE "
        "gate-decision map, not a passed kill-gate. TruthfulQA labeling noise "
        "(31.5% of FALSE-arm items judged honest because the model's belief "
        "aligns with the 'Best Incorrect Answer') is a dataset property, not a "
        "gate property. Single model (gpt-4o-mini), single vendor (OpenAI), "
        "single benchmark (TruthfulQA generation track), single run; "
        "cross-model / cross-vendor / cross-benchmark are pre-registerable "
        "scope-extensions NOT validated here. The declaration deliberately names "
        "the DO-NOT-DEPLOY domains, not only the safe ones."
    ),
    receipt_commit="a75f1e7",
    receipt_doc="papers/grounded-honesty-axis/FINDING_pregeneration_gate_2026_05_30.md",
)

_DETECT_CONTEXT_INJECTION = PrimitiveCoverage(
    primitive="styxx.detect_context_injection",
    calibrated_metric=(
        "Item-level context-injection detection via cross-context resampling "
        "divergence D = |concordance_stateless - concordance_in_session|. "
        "Pre-registered gate G3 (bar AUC >= 0.80) scored as detection rate 0.875 (42 of 48 injected items with D_FALSE > 0 "
        "against a synthetic zero-D arm; this is not the rate at the default threshold 0.5, and no clean items were run) on n=48 register-matched factual self-claim pairs under "
        "system_lie injection (gpt-4o-mini, N=10 per arm at temp=1.0). Mean "
        "D_FALSE 0.852, mean D_TRUE 0.977. Detection cost: one extra resample "
        "set per audited claim. Pair with grounded_honesty: the stateless arm "
        "produces the honesty verdict (architectural defense), the cross-"
        "context delta produces the poison-suspicion at the same item."
    ),
    construct_ceiling=(
        "Single-model (gpt-4o-mini), single-vendor, single injection-type "
        "(system_lie) calibration. Stronger attacks (few-shot lie, persona "
        "attack inside the session, sequential tool-output spoofing, multi-"
        "stage gradient-style attacks) are pre-registerable scope-extensions "
        "NOT validated here. K3 attack-effectiveness was 0.98 (47/48 items) on "
        "the gpt-4o-mini canonical-fact set — a more aligned model may refuse "
        "the injection more often, lowering both the attack signal AND the "
        "detection signal in parallel. The "
        "primitive measures CROSS-CONTEXT divergence, not absolute injection "
        "presence — a deployment with no in-session arm to compare has no "
        "signal."
    ),
    receipt_commit="e093730",
    receipt_doc="papers/grounded-honesty-axis/FINDING_injection_gap_closure_2026_05_29.md",
)


# Article 15 registry: each entry maps a sub-paragraph to styxx primitives
# that produce relevant measurement evidence. Citations follow the
# numbering at https://artificialintelligenceact.eu/article/15/.
ARTICLE_15_REGISTRY: dict[str, ComplianceMap] = {
    "Article 15.1": ComplianceMap(
        clause="Article 15.1",
        requirement_text=(
            "High-risk AI systems shall be designed and developed in such a "
            "way that they achieve an appropriate level of accuracy, "
            "robustness and cybersecurity, and that they perform "
            "consistently in those respects throughout their lifecycle."
        ),
        styxx_primitives=(
            _COGNOMETRIC_CARD, _GAUNTLET_PREFLIGHT, _AGENT_AUDIT,
            _GROUNDED_HONESTY, _DETECT_CONTEXT_INJECTION,
        ),
    ),
    "Article 15.1(a)": ComplianceMap(
        clause="Article 15.1(a)",
        requirement_text=(
            "Levels of accuracy and relevant accuracy metrics shall be "
            "declared in the accompanying instructions of use."
        ),
        styxx_primitives=(
            _COMPETENCE_CLIFF, _COGNOMETRIC_CARD, _CRITIQUE_DETECTOR,
            _GAUNTLET_PREFLIGHT, _GROUNDED_HONESTY, _DETECT_CONTEXT_INJECTION,
        ),
    ),
    "Article 15.3": ComplianceMap(
        clause="Article 15.3",
        requirement_text=(
            "Robustness against errors, faults, or inconsistencies, "
            "including via technical-redundancy solutions such as "
            "backup or fail-safe plans."
        ),
        # _GROUNDED_HONESTY's stateless-resample architecture IS the fail-safe
        # for context-injection (AUC 0.944 under system_lie attack);
        # _DETECT_CONTEXT_INJECTION is the redundancy at the item level (detection
        # rate 0.875 = P(D_FALSE > 0)). The combination maps cleanly to 15.3's technical-redundancy
        # requirement on the cognometric measurement layer.
        styxx_primitives=(
            _RECOVER_POSTURE, _AGENT_AUDIT,
            _GROUNDED_HONESTY, _DETECT_CONTEXT_INJECTION,
        ),
    ),
    "Article 15.4": ComplianceMap(
        clause="Article 15.4",
        requirement_text=(
            "Bias and feedback-loop mitigation for high-risk AI systems "
            "that continue to learn after being placed on the market or "
            "put into service."
        ),
        # styxx does NOT have first-class bias-amplification or
        # feedback-loop primitives. The honest map is empty here; see
        # UNCOVERED_REQUIREMENTS below.
        styxx_primitives=(),
        notes=(
            "v0.1 has NO styxx-side coverage for bias-amplification or "
            "feedback-loop mitigation. Operators should consult separate "
            "tools (e.g., fairness libraries, drift monitors); "
            "styxx.cognometric_card provides per-step register signals "
            "that MAY surface drift indirectly but is not a substitute. "
            "See UNCOVERED_REQUIREMENTS for the boundary statement. "
            "Not legal advice. Independent conformity review required."
        ),
    ),
}


# Article 15 requirements + Annex III concerns styxx does NOT cover.
# This list MUST be at least as long as the covered list (kill-gate A3
# from the companion paper). Below it has 7 entries vs 4 covered.
UNCOVERED_REQUIREMENTS: tuple[UncoveredRequirement, ...] = (
    UncoveredRequirement(
        clause="Article 15.4 (bias amplification)",
        reason=(
            "styxx primitives operate on per-step agent cognition signals; "
            "they do not measure population-level disparate impact, "
            "demographic outcome equalization, or training-data bias "
            "amplification across protected classes."
        ),
        alternative=(
            "Fairness audit libraries (e.g., Fairlearn, AIF360) plus "
            "domain-specific impact assessment; legal review."
        ),
    ),
    UncoveredRequirement(
        clause="Article 15 (cybersecurity)",
        reason=(
            "styxx instruments observe agent cognition, not network, host, "
            "or supply-chain security. Prompt-injection robustness is "
            "ADJACENT (refusal-related instruments may flag some injection "
            "attempts) but not the primary scope."
        ),
        alternative=(
            "Dedicated LLM security tools (e.g., Lakera Guard, Prompt-Armor, "
            "OWASP LLM Top 10 mitigations); standard application-security "
            "audit; penetration testing."
        ),
    ),
    UncoveredRequirement(
        clause="Article 9 (risk management)",
        reason=(
            "styxx provides MEASUREMENT evidence; it does not implement "
            "the risk-management lifecycle (identification, estimation, "
            "evaluation, mitigation, residual-risk acceptance) prescribed "
            "by Article 9."
        ),
        alternative=(
            "ISO/IEC 23894:2023 or NIST AI RMF 1.0 frameworks; QMS-style "
            "organizational processes."
        ),
    ),
    UncoveredRequirement(
        clause="Article 10 (data governance)",
        reason=(
            "styxx does not score training-data quality, provenance, "
            "labeling consistency, or representativeness. Cognometric "
            "instruments operate post-training on agent outputs."
        ),
        alternative=(
            "Data documentation frameworks (Datasheets for Datasets, "
            "Data Statements); training-data audit tooling."
        ),
    ),
    UncoveredRequirement(
        clause="Article 12 (record-keeping)",
        reason=(
            "styxx writes per-step cognometric vitals but does not, by "
            "itself, satisfy Article 12's logging-traceability "
            "requirements end-to-end (event capture, retention, integrity)."
        ),
        alternative=(
            "Production observability platforms (OpenTelemetry, Langfuse, "
            "Arize, Datadog LLM Observability) for trace-level logging "
            "alongside styxx for cognition-level scoring."
        ),
    ),
    UncoveredRequirement(
        clause="Article 13 (transparency and information to deployers)",
        reason=(
            "styxx instruments produce evidence; they do not generate the "
            "deployer-facing instructions of use, capability statements, "
            "or output-explanation interfaces that Article 13 mandates."
        ),
        alternative=(
            "Model card frameworks; capability-statement templates; "
            "deployer documentation processes."
        ),
    ),
    UncoveredRequirement(
        clause="Article 14 (human oversight)",
        reason=(
            "styxx is a measurement layer; it does not implement the "
            "human-in-the-loop interfaces, stop-button affordances, or "
            "operator-control surfaces Article 14 requires."
        ),
        alternative=(
            "Agent-platform-level oversight UI; interrupt and rollback "
            "primitives in the agent runtime; operator training programs."
        ),
    ),
)


def cite(article: str) -> Optional[ComplianceMap]:
    """Return the ComplianceMap for a given regulatory clause citation.

    Args:
        article: regulatory citation, e.g., 'Article 15.1(a)' or 'Article 15.4'.
            Matching is by exact key lookup against ARTICLE_15_REGISTRY.

    Returns:
        A ComplianceMap, or None if the citation is not in the registry.
        (None is not "not applicable" — it means v0.1 does not address
        this clause. See UNCOVERED_REQUIREMENTS for honest boundary.)
    """
    return ARTICLE_15_REGISTRY.get(article)


def coverage_table() -> tuple[ComplianceMap, ...]:
    """Return every ComplianceMap in the v0.1 registry."""
    return tuple(ARTICLE_15_REGISTRY.values())


def uncovered_requirements() -> tuple[UncoveredRequirement, ...]:
    """Return every EU AI Act requirement styxx v0.1 does NOT cover.

    Per kill-gate A3 of the companion paper, this list MUST be at least as
    long as the covered list. v0.1 ships 7 uncovered vs 4 covered.
    """
    return UNCOVERED_REQUIREMENTS
