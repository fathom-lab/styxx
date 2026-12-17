"""styxx.meaning_diff — the meaning-regression instrument.

Did two models MEAN the same thing? Given two models' concept representations, report an agreement
score, a HEALTHY/DRIFTED/BROKEN verdict, the concepts that diverge most, and a reliability flag that
says when NOT to trust the comparison. Norm-equalized by default: every vector is brought to the same
length. (Doing that to each template before averaging raised the agreement between models in all eight word
groups of papers/mind-instrument/FINDING_anatomy_v2_2026_06_10.md.) That alone does not make a score safe,
see below.

Pure stdlib + numpy. No torch import at module load — ships in the core wheel; the heavy
template-extraction stays caller-side.

    from styxx.meaning_diff import meaning_diff
    r = meaning_diff(model_a_reps, model_b_reps, words=concepts)
    r.agreement               # 0..1 geometry agreement   (or r["agreement"])
    r.verdict                 # HEALTHY / DRIFTED / BROKEN (or VOID, see `groups`)
    r.divergent_concepts      # [(word, score), ...] what moved most
    r.to_dict()               # the plain dict, for logging / JSON

Three things the verdict cannot know:

1. Whether the score is about meaning. Give two models bare words, each alone with no start token or text in
   front, and DistilGPT-2 with its words shuffled among words of equal token count scores 0.95 against GPT-2.
   There one single direction carries the score, and ``reliable`` is False. That warning is a hint and not a
   test: it sees one direction and no more, and it can stay silent where token count still makes up most of the
   score. To test a label, pass ``groups=`` (one label per concept, such as its token count). In this example
   the verdict is then VOID.
2. Whether a copy is faithful. On the lab's own 96 words, averaged over 8 templates, a plain ``meaning_diff``
   call reads all 45 pairs of ten different models HEALTHY. Score a pair of unrelated models the same way and
   compare.
3. Whether the bands fit your way of reading. The tool was validated on those template averages. DistilGPT-2
   and GPT-2, read after "The word is", score 0.41 and read BROKEN.

``meaning_diff`` returns a typed :class:`MeaningDiff` (like every other headline
instrument). It stays dict-compatible — ``r["agreement"]``, ``dict(r)``, ``k in r``
and iteration all still work — so callers written against the pre-7.17.4 dict are
untouched.

Validated port: papers/mind-instrument/PREREG_meaning_diff_v0_2026_06_10.md (gates D1-D5).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ._group_shuffle import orders_inside, summary

__all__ = ["meaning_diff", "meaning_diff_templates", "rdm", "VERDICT_BANDS", "MeaningDiff"]

# Frozen verdict bands (heuristics calibrated to the program's receipts; disclosed, not universal).
VERDICT_BANDS = {"HEALTHY": 0.80, "DRIFTED": 0.50}   # >=0.80 healthy; >=0.50 drifted; else broken
# With `groups`: a HEALTHY or DRIFTED verdict is VOID when this share of the score, or more, is left after the
# concepts were shuffled inside their groups. A chosen limit, like the bands.
VOID_SHARE = 0.50
# With or without `groups`, a HEALTHY or DRIFTED verdict is marked not reliable in two cases. Either one direction holds
# ONE_DIRECTION of a model's spread, or more (papers/mind-instrument/CENSUS_start_token_exposure_2026_11_10.md screened
# stored arrays with the same measure). Or less than LEFT_OVER of the score is left when the largest direction of each
# model is taken out; that is tested from ENOUGH concepts up, because with fewer it warns about good pairs too.
# All three are chosen after looking; papers/ai-human-alignment/en/meaning_diff_control.py counts the false warnings.
ONE_DIRECTION, LEFT_OVER, ENOUGH = 0.70, 0.50, 90
# Vectors that differ from their mean by less than this share of their size are one and the same vector up to rounding:
# 32-bit numbers hold about seven digits.
ROUNDING = 1e-6


@dataclass(frozen=True)
class MeaningDiff:
    """Typed result of :func:`meaning_diff` — the meaning-regression readout.

    Every other headline styxx instrument returns a typed dataclass; this brings
    meaning_diff in line. It stays **fully back-compatible** with the plain dict
    it used to return: ``r["agreement"]``, ``r.get(...)``, ``k in r``, iteration,
    ``dict(r)`` and ``.to_dict()`` all still work, now alongside attribute access
    (``r.agreement``).
    """

    agreement: float
    verdict: str
    divergent_concepts: List[Tuple[Any, float]]
    n_concepts: int
    reliability: Optional[float]
    reliable: bool
    reliability_caveat: Optional[str]
    norm_equalized: bool
    verdict_bands: Dict[str, float]
    shuffled_in_groups: Optional[Dict[str, float]] = None     # only when `groups` was passed

    def to_dict(self) -> dict:
        """The exact dict the instrument used to return (a fresh copy), plus the shuffle when one was run."""
        extra = {} if self.shuffled_in_groups is None else {"shuffled_in_groups": dict(self.shuffled_in_groups)}
        return {
            "agreement": self.agreement,
            "verdict": self.verdict,
            "divergent_concepts": self.divergent_concepts,
            "n_concepts": self.n_concepts,
            "reliability": self.reliability,
            "reliable": self.reliable,
            "reliability_caveat": self.reliability_caveat,
            "norm_equalized": self.norm_equalized,
            "verdict_bands": self.verdict_bands,
            **extra,
        }

    # --- dict back-compat: the instrument shipped a plain dict through 7.17.3 ---
    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)

    def keys(self):
        return self.to_dict().keys()

    def values(self):
        return self.to_dict().values()

    def items(self):
        return self.to_dict().items()

    def __contains__(self, key: object) -> bool:
        return key in self.to_dict()

    def __iter__(self):
        return iter(self.to_dict())


def rdm(R: np.ndarray, *, norm_equalized: bool = True) -> np.ndarray:
    """RDM of a (concepts x dims) representation matrix.

    norm_equalized=True (default): the program's `distmat` exactly — center, per-row normalize,
    cosine-distance geometry. Per-concept scale is removed, so a few high-norm concepts cannot
    dominate. (The artifact tonight's anatomy arc fixed lives one stage earlier, at TEMPLATE
    averaging — handled by ``meaning_diff_templates``; here the per-concept normalization is intrinsic
    to the cosine RDM.)
    norm_equalized=False: centered Euclidean geometry WITHOUT per-row normalization — norm-sensitive,
    exposed so callers can see what scale domination does to the comparison.
    """
    R = np.asarray(R, dtype=float)
    R = R - R.mean(0)
    if norm_equalized:
        R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
        G = R @ R.T
        return np.sqrt(np.maximum(2.0 - 2.0 * G, 0.0))
    G = R @ R.T
    nrm = np.diag(G)
    return np.sqrt(np.maximum(nrm[:, None] + nrm[None, :] - 2.0 * G, 0.0))


def _without_largest_direction(reps, norm_equalized: bool) -> Tuple[float, np.ndarray]:
    """(share of the spread along the largest direction, the vectors without it), in the geometry that is compared."""
    R = np.asarray(reps, dtype=float)
    R = R - R.mean(0)
    if norm_equalized:
        R = R / (np.linalg.norm(R, axis=1, keepdims=True) + 1e-9)
    v = np.random.default_rng(0).standard_normal(R.shape[1])
    for _ in range(50):                        # power iteration: exact where one direction dominates, else close to it
        v = R.T @ (R @ v)
        v = v / (np.linalg.norm(v) + 1e-300)
    along = R @ v
    return float(along @ along) / max(float((R ** 2).sum()), 1e-300), R - np.outer(along, v)


def _nothing_to_compare(reps) -> Optional[str]:
    """Why these vectors cannot be compared at all, as after an extraction that failed, else None."""
    R = np.asarray(reps, dtype=float)
    if not np.isfinite(R).all():
        return "a value in one of the models is not a finite number, so there is nothing to compare"
    if len(R) > 2 and np.linalg.norm(R - R.mean(0)) <= ROUNDING * np.linalg.norm(R):      # would score 0 or 1 by chance
        return "every concept has the same vector, up to rounding, in one of the models, so there is nothing to compare"
    return None


def _rests_on_one_direction(reps_a, reps_b, agreement: float, norm_equalized: bool, iu) -> Optional[str]:
    """Why the score should not be trusted when one single direction carries it, else None."""
    (share_a, A), (share_b, B) = (_without_largest_direction(X, norm_equalized) for X in (reps_a, reps_b))
    if max(share_a, share_b) >= ONE_DIRECTION:
        return (f"one single direction holds {max(share_a, share_b):.0%} of the spread in one of the models, so the "
                "score sees little else")
    if len(A) >= ENOUGH:
        # by angle in both geometries: the length of what is left still tells how much was taken out
        left = max(0.0, float(np.corrcoef(rdm(A)[iu], rdm(B)[iu])[0, 1]))
        if left < LEFT_OVER * agreement:
            return (f"the score rests on one single direction: it is {agreement:.2f}, and {left:.2f} when the largest "
                    "direction of each model is taken out and the rest is compared by angle")
    return None


def _verdict(agreement: float) -> str:
    if agreement >= VERDICT_BANDS["HEALTHY"]:
        return "HEALTHY"
    if agreement >= VERDICT_BANDS["DRIFTED"]:
        return "DRIFTED"
    return "BROKEN"


def meaning_diff(reps_a, reps_b, *, words=None, top_k: int = 10,
                 reliability: float | None = None, norm_equalized: bool = True,
                 groups=None, shuffles: int = 20, seed: int = 0) -> MeaningDiff:
    """Compare two models' concept geometries. reps_a/reps_b: (N, d_a)/(N, d_b), rows aligned by
    concept (same order). Returns a :class:`MeaningDiff` (dict-compatible) with agreement, verdict,
    divergent_concepts, and the reliability flag.

    ``groups`` (optional, one label per concept, for example its token count) runs a control: model A's
    concepts are shuffled inside each group and scored again, ``shuffles`` times. When half of the score or
    more is still there, a HEALTHY or DRIFTED verdict becomes VOID and ``reliable`` is False: the height of this
    score is no proof that the models agree on the concepts. It is no proof that they differ either. Read from
    bare words, even an exact copy of GPT-2 is VOID. Compare the score with the shuffled one, which is in
    ``shuffled_in_groups``, or read the words another way. A BROKEN verdict stays BROKEN.

    Pass a label that should not matter. With one that carries meaning, such as a category, VOID only says that
    the two models agree on the categories. Count the tokens of each word as the model read it: a space in front
    can change them. When two models split words differently, use both token counts as one label:
    ``groups=list(zip(counts_a, counts_b))``. Fewer than four concepts per group on average are refused,
    because too many would stay in place. With fewer than about 20 concepts VOID can be chance. With
    ``norm_equalized=False`` the lengths of the vectors count too, and they can follow the token count even
    after a start token, so VOID comes more often there."""
    Da, Db = rdm(reps_a, norm_equalized=norm_equalized), rdm(reps_b, norm_equalized=norm_equalized)
    if Da.shape != Db.shape:
        raise ValueError(f"concept counts differ: {Da.shape[0]} vs {Db.shape[0]} (rows must align)")
    n = Da.shape[0]
    iu = np.triu_indices(n, 1)
    a, b = Da[iu], Db[iu]
    nothing = _nothing_to_compare(reps_a) or _nothing_to_compare(reps_b)
    score = lambda x: 0.0 if nothing else max(0.0, float(np.corrcoef(x, b)[0, 1]))
    agreement = score(a) if n > 2 or nothing else 1.0

    # per-concept divergence: 1 - correlation of each concept's distance row across the two models
    div = []
    for i in range(0 if nothing else n):
        ra = np.delete(Da[i], i)
        rb = np.delete(Db[i], i)
        c = float(np.corrcoef(ra, rb)[0, 1]) if len(ra) > 1 else 1.0
        div.append(1.0 - max(-1.0, min(1.0, c)))
    order = np.argsort(div)[::-1]
    labels = list(words) if words is not None else list(range(n))
    # self-comparison -> no false divergence (D2): identical RDMs give ~0 everywhere
    divergent = [(labels[i], round(div[i], 4)) for i in order[:top_k] if div[i] > 1e-9]

    reliable = (reliability is None) or (reliability >= 0.5)
    verdict, control, void = _verdict(agreement), None, None
    if nothing:
        void, reliable = nothing, False
    elif verdict != "BROKEN":
        void = _rests_on_one_direction(reps_a, reps_b, agreement, norm_equalized, iu)
        if void is not None:
            void += (". Words given alone, with no start token or text in front, can do this: in GPT-2 the direction "
                     "then follows how many tokens a word has. "
                     + ("Pass groups= to test it" if groups is None else "The groups passed here explain less than half of it"))
            reliable = False
    if groups is not None:
        orders = orders_inside(groups, n, shuffles, seed)
        control = summary([score(Da[np.ix_(o, o)][iu]) for o in orders], orders)
        if verdict != "BROKEN" and control["mean"] >= VOID_SHARE * agreement:
            void = (f"VOID: with the concepts shuffled inside their groups the score is still {control['mean']:.2f}, so "
                    f"a score of {agreement:.2f} is no proof that the models agree on the concepts. It is no proof that "
                    "they differ either")
            verdict, reliable = "VOID", False
    return MeaningDiff(
        agreement=round(agreement, 4),
        verdict=verdict,
        divergent_concepts=divergent,
        n_concepts=int(n),
        reliability=(round(reliability, 4) if reliability is not None else None),
        reliable=bool(reliable),
        reliability_caveat=void or (None if reliability is not None else
                            "no template reps supplied; reliability unmeasured — treat agreement "
                            "as indicative, not certified"),
        norm_equalized=norm_equalized,
        verdict_bands=dict(VERDICT_BANDS),
        shuffled_in_groups=control,
    )


def _sb_split_half_reliability(template_reps: np.ndarray) -> float:
    """Spearman-Brown split-half (odd/even templates) reliability of the battery geometry —
    the frozen anatomy-v2 convention (per-template L2 normalize, average each half)."""
    T = np.asarray(template_reps, dtype=float)              # (T, N, d)
    Tn = T / (np.linalg.norm(T, axis=2, keepdims=True) + 1e-9)
    A, B = Tn[0::2].mean(0), Tn[1::2].mean(0)
    Da, Db = rdm(A), rdm(B)                                  # cosine RDM (anatomy-v2 convention)
    iu = np.triu_indices(Da.shape[0], 1)
    r = float(np.corrcoef(Da[iu], Db[iu])[0, 1])
    return max(0.0, 2 * r / (1 + r)) if r > 0 else 0.0


def meaning_diff_templates(template_reps_a, template_reps_b, *, words=None, top_k: int = 10,
                           groups=None, shuffles: int = 20, seed: int = 0) -> MeaningDiff:
    """Caller supplies (T, N, d) per-template reps for each model; applies the frozen
    per-template-L2-then-average convention, measures split-half reliability, and compares.
    The recommended entry point when raw template states are available. ``groups`` runs the same control
    as in :func:`meaning_diff`."""
    Ta = np.asarray(template_reps_a, dtype=float)
    Tb = np.asarray(template_reps_b, dtype=float)
    def avg(T):
        Tn = T / (np.linalg.norm(T, axis=2, keepdims=True) + 1e-9)
        return Tn.mean(0)
    rel = min(_sb_split_half_reliability(Ta), _sb_split_half_reliability(Tb))
    return meaning_diff(avg(Ta), avg(Tb), words=words, top_k=top_k,
                        reliability=rel, norm_equalized=False, groups=groups, shuffles=shuffles, seed=seed)
