"""Text against insides: what every tvi_* module shares.

The model table, the family table and the cut order; the three locked word sets with the lab's sha check;
exemplars, the reserve rule and the smoke words; the prompt texts; the seed rule and generator factory;
the seal check against the lab's seals manifest (no amendment, the plan's locked-files table); the sealed
per-model table (tvi_sealed_table.json, built by tvi_build_table.py from pilot outputs on made-up words);
offline model and tokenizer loaders (the lean safetensors loader on cuda, the standard loader otherwise), the
weights and tokenizer-file hashes; residual blocks, last-position logits; file helpers (sha256, atomic JSON
and npz, done markers); version facts.

    python tvi_common.py --selftest              CPU, loads no model
    python tvi_common.py --tokcheck REPO [REPO]  loads tokenizers only (offline, by snapshot folder)
    python tvi_common.py --archcheck             builds tiny random-weight networks from configs (no
                                                 weights read) and checks blocks, hidden indices, logits
    python tvi_common.py --leancheck             writes a tiny random-weight safetensors model to a temp
                                                 folder; lean_load on the CPU against the standard loader

Contract: TVI_CONTRACT.md (kept outside the repository). numpy at module level; torch, transformers and
huggingface_hub are imported inside the functions that need them.
"""
from __future__ import annotations

import os

# Offline before anything can import transformers or huggingface_hub (ruling L1).
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse          # noqa: E402
import hashlib           # noqa: E402
import json              # noqa: E402
import math              # noqa: E402
import platform          # noqa: E402
import re                # noqa: E402
import struct            # noqa: E402
import sys               # noqa: E402
import tempfile          # noqa: E402
from dataclasses import dataclass, asdict   # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np       # noqa: E402

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import fresh_words as fw  # noqa: E402  locked; imported, never changed

SEALS_MANIFEST = "prereg-ci.seals.jsonl"
FRESH_META = HERE / "extract_fresh_meta.json"


class TviError(RuntimeError):
    """A check failed. Scripts stop with this message."""


class ModelDropped(TviError):
    """A model cannot be used under the sealed drop rules (load failure, .bin-only weights, ...)."""


# ------------------------------------------------------------------------------------------ model table

@dataclass(frozen=True)
class Model:
    index: int              # sealed table order 0-19; used in every seed list
    key: str                # name in this test; stored_key is the name in run_forward.load()
    repo: str
    family: str
    model_type: str         # config.model_type, from the probe of the cached snapshots
    n_layers: int           # config.num_hidden_layers
    hidden: int             # config.hidden_size
    read_layer: int         # max(1, int(0.66 * n_layers)), the lab's rule
    text_arm: bool          # has a text record (mamba: no)
    twin_pair: int          # 1-5, 0 if none
    twin_role: str          # "instruct", "base" or ""
    d2: bool                # one of the four D2 models
    transport_source: str   # D2: key of the model whose direction is carried in; "" if not D2
    stored_key: str         # key in run_forward.load() / reps arrays; "" for the five base twins
    adds_bos: bool          # measured: default encoding puts the start token in front
    has_pad: bool           # measured: tokenizer has a pad token
    instruct: int           # +1 instruct or chat tuned, -1 otherwise (ruling B1; covariate zI)
    n_params: int           # floating elements in the weight files' headers (ruling B1; covariate zS)
    text_dtype: str         # text-arm dtype (ruling B3): float32 where pilot label logits exceed 64; "" if no
                            # text arm


def _rl(n: int) -> int:
    return max(1, int(0.66 * n))


_T = [
    # key, repo, family, type, L, d, text, twin, role, d2, source, stored, bos, pad
    ("Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", "qwen2.5", "qwen2", 24, 896, True, 1, "instruct",
     False, "", "Qwen2.5-0.5B", False, True),
    ("Qwen2.5-0.5B-base", "Qwen/Qwen2.5-0.5B", "qwen2.5", "qwen2", 24, 896, True, 1, "base",
     False, "", "", False, True),
    ("Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5", "qwen2", 28, 1536, True, 2, "instruct",
     True, "Llama-3.2-1B", "Qwen2.5-1.5B", False, True),
    ("Qwen2.5-1.5B-base", "Qwen/Qwen2.5-1.5B", "qwen2.5", "qwen2", 28, 1536, True, 2, "base",
     False, "", "", False, True),
    ("Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct", "qwen2.5", "qwen2", 36, 2048, True, 3, "instruct",
     False, "", "Qwen2.5-3B", False, True),
    ("Qwen2.5-3B-base", "Qwen/Qwen2.5-3B", "qwen2.5", "qwen2", 36, 2048, True, 3, "base",
     False, "", "", False, True),
    ("Llama-3.2-1B", "meta-llama/Llama-3.2-1B-Instruct", "llama3.2", "llama", 16, 2048, True, 4, "instruct",
     True, "Qwen2.5-1.5B", "Llama-3.2-1B", True, False),
    ("Llama-3.2-1B-base", "meta-llama/Llama-3.2-1B", "llama3.2", "llama", 16, 2048, True, 4, "base",
     False, "", "", True, False),
    ("Llama-3.2-3B", "meta-llama/Llama-3.2-3B-Instruct", "llama3.2", "llama", 28, 3072, True, 5, "instruct",
     False, "", "Llama-3.2-3B", True, False),
    ("Llama-3.2-3B-base", "meta-llama/Llama-3.2-3B", "llama3.2", "llama", 28, 3072, True, 5, "base",
     False, "", "", True, False),
    ("Phi-3.5-mini", "microsoft/Phi-3.5-mini-instruct", "phi", "phi3", 32, 3072, True, 0, "",
     False, "", "Phi-3.5-mini", False, True),
    ("gemma-2-2b", "google/gemma-2-2b-it", "gemma", "gemma2", 26, 2304, True, 0, "",
     False, "", "gemma-2-2b", True, True),
    ("gpt2", "gpt2", "gpt2", "gpt2", 12, 768, True, 0, "",
     False, "", "gpt2", False, False),
    ("gpt2-large", "gpt2-large", "gpt2", "gpt2", 36, 1280, True, 0, "",
     False, "", "gpt2-large", False, False),
    ("pythia-410m", "EleutherAI/pythia-410m", "pythia", "gpt_neox", 24, 1024, True, 0, "",
     False, "", "pythia-410m", False, False),
    ("SmolLM2-1.7B", "HuggingFaceTB/SmolLM2-1.7B", "smollm", "llama", 24, 2048, True, 0, "",
     True, "granite-3.1-2b", "SmolLM2-1.7B", False, False),
    ("TinyLlama-1.1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "tinyllama", "llama", 22, 2048, True, 0, "",
     False, "", "TinyLlama-1.1B", True, True),
    ("OLMo-2-1B", "allenai/OLMo-2-0425-1B", "olmo", "olmo2", 16, 2048, True, 0, "",
     False, "", "OLMo-2-1B", False, True),
    ("granite-3.1-2b", "ibm-granite/granite-3.1-2b-instruct", "granite", "granite", 40, 2048, True, 0, "",
     True, "SmolLM2-1.7B", "granite-3.1-2b", False, True),
    ("mamba-790m", "state-spaces/mamba-790m-hf", "mamba", "mamba", 48, 1536, False, 0, "",
     False, "", "mamba-790m", False, True),
]

# Covariates of the residual model R (ruling B1). instruct: +1 instruct or chat tuned (gemma-2-2b: its
# repository is the -it one), -1 otherwise. n_params: floating elements in the weight files' headers,
# from the lean loader check (covariates.json).
_COV = {
    "Qwen2.5-0.5B": (1, 494032768),
    "Qwen2.5-0.5B-base": (-1, 494032768),
    "Qwen2.5-1.5B": (1, 1543714304),
    "Qwen2.5-1.5B-base": (-1, 1543714304),
    "Qwen2.5-3B": (1, 3085938688),
    "Qwen2.5-3B-base": (-1, 3085938688),
    "Llama-3.2-1B": (1, 1235814400),
    "Llama-3.2-1B-base": (-1, 1235814400),
    "Llama-3.2-3B": (1, 3212749824),
    "Llama-3.2-3B-base": (-1, 3212749824),
    "Phi-3.5-mini": (1, 3821079552),
    "gemma-2-2b": (1, 2614341888),
    "gpt2": (-1, 137022720),
    "gpt2-large": (-1, 811778816),
    "pythia-410m": (-1, 405334232),
    "SmolLM2-1.7B": (-1, 1711376384),
    "TinyLlama-1.1B": (1, 1100048384),
    "OLMo-2-1B": (-1, 1484916736),
    "granite-3.1-2b": (1, 2533531648),
    "mamba-790m": (-1, 793204224),
}

# Ruling B3: label logits of these three exceed 64 in size in the pilot on made-up words (float16 steps there
# are 0.06 to 0.125), so their text arms run in float32. Every other text arm, every layer extraction and
# every steering run is float16.
TEXT_F32 = ("gpt2", "gpt2-large", "pythia-410m")
LAYERS_DTYPE = "float16"
STEER_DTYPE = "float16"
LABEL_LOGIT_F32_BAR = 64.0
PHI_MIN_PROMPTS_PER_S = 50.0       # ruling B4: Phi-3.5-mini keeps its text arm only at this speed or more
PHI_MIN_PROMPTS = 1000
OPTIONAL_TEXT = ("Phi-3.5-mini",)  # ruling B4: may become hidden-only; the text models are then 18


def _tdt(key: str, text: bool) -> str:
    return "" if not text else ("float32" if key in TEXT_F32 else "float16")


MODELS = tuple(Model(i, k, r, f, t, L, d, _rl(L), tx, tw, ro, d2, src, st, bos, pad,
                     _COV[k][0], _COV[k][1], _tdt(k, tx))
               for i, (k, r, f, t, L, d, tx, tw, ro, d2, src, st, bos, pad) in enumerate(_T))
BY_KEY = {m.key: m for m in MODELS}
BY_REPO = {m.repo: m for m in MODELS}
KEYS = tuple(m.key for m in MODELS)
TEXT_KEYS = tuple(m.key for m in MODELS if m.text_arm)
D2_KEYS = tuple(m.key for m in MODELS if m.d2)

# The design's read layers, asserted against the rule in check_tables().
_DESIGN_READ = (15, 15, 18, 18, 23, 23, 10, 10, 18, 18, 21, 17, 7, 23, 15, 15, 14, 10, 26, 31)

# Sealed family table, in this order.
FAMILIES = {
    "qwen2.5": ("Qwen2.5-0.5B", "Qwen2.5-0.5B-base", "Qwen2.5-1.5B", "Qwen2.5-1.5B-base",
                "Qwen2.5-3B", "Qwen2.5-3B-base"),
    "llama3.2": ("Llama-3.2-1B", "Llama-3.2-1B-base", "Llama-3.2-3B", "Llama-3.2-3B-base"),
    "phi": ("Phi-3.5-mini",),
    "gemma": ("gemma-2-2b",),
    "gpt2": ("gpt2", "gpt2-large"),
    "pythia": ("pythia-410m",),
    "smollm": ("SmolLM2-1.7B",),
    "tinyllama": ("TinyLlama-1.1B",),
    "olmo": ("OLMo-2-1B",),
    "granite": ("granite-3.1-2b",),
    "mamba": ("mamba-790m",),
}
FAMILY_OF = {k: f for f, ks in FAMILIES.items() for k in ks}
TWIN_PAIRS = {p: (next(m.key for m in MODELS if m.twin_pair == p and m.twin_role == "instruct"),
                  next(m.key for m in MODELS if m.twin_pair == p and m.twin_role == "base"))
              for p in range(1, 6)}

# If the pilot projects GPU time over 6 h, drop in this order until under (fixed choice).
CUT_ORDER = ("d2:random", "d2:layer_0.85", "text:Phi-3.5-mini", "text:gemma-2-2b",
             "text:gpt2", "text:gpt2-large", "text:pythia-410m")
UNCACHED_TEXT = ("gemma-2-2b",)          # text arm never uses a prefix cache

# D2
D2_FRACS = (0.25, 0.5, 0.66, 0.85)
D2_STEPS = (0.125, 0.25, 0.5)
D2_TRANSPORT_STEP = 0.25
D2_TRANSPORT_FRAC = 0.66
D2_ITEMS_PER_KIND = 24


def d2_layers(n_layers: int) -> tuple:
    """Hidden-state indices int(f * L) for f in D2_FRACS. Index 0.66 equals the read layer."""
    return tuple(int(f * n_layers) for f in D2_FRACS)


def model(key: str) -> Model:
    if key not in BY_KEY:
        raise TviError(f"unknown model key {key!r}; keys are {list(KEYS)}")
    return BY_KEY[key]


# ------------------------------------------------------------------------------------------ word material

SETS = ("J", "N", "R")
SET_INDEX = {"J": 0, "N": 1, "R": 2}
SMOKE_SET_INDEX = 9                     # the smoke set "S" in seed lists
NB = 96                                 # anchors are rows 0-95, probes 96-191
GROUP = 12
N_KINDS_HALF = 8
WORDS_SHA256 = {"J": "17176e51d7d681044158285de71e3978e0feae2b4d66bfd71ae57c16edfee437",
                "N": "251d158217b358d10d96a1295431cdd17f70fe2e22286f00bf08da6e8cd6a204",
                "R": "9c2b4f219b2fa70f5e985816ce2af85a1ff24754ba4ce40bf71573579d0fa609"}

_WORDS_CACHE: dict = {}


def word_sets() -> dict:
    """{'J','N','R'} -> 192 words (96 anchors then 96 probes), sha-checked against this file and
    extract_fresh_meta.json, as run_forward.load() checks them."""
    if _WORDS_CACHE:
        return {s: list(v) for s, v in _WORDS_CACHE.items()}
    sets = fw.word_sets()
    meta = json.loads(FRESH_META.read_text(encoding="utf-8"))
    for s in SETS:
        if len(sets[s]) != 2 * NB:
            raise TviError(f"word set {s} has {len(sets[s])} words, not 192")
        got = fw.sha(sets[s])
        if got != WORDS_SHA256[s] or got != meta.get("words_sha256", {}).get(s):
            raise TviError(f"word set {s} sha256 {got} differs from the sealed value")
    _WORDS_CACHE.update({s: list(sets[s]) for s in SETS})
    return {s: list(v) for s, v in _WORDS_CACHE.items()}


def all_test_words() -> set:
    w = word_sets()
    return {x for s in SETS for x in w[s]}


def has_kinds(set_name: str) -> bool:
    return set_name in ("J", "N", "S")


def kind_of(row: int) -> int:
    """Kind block of a row in J, N or S: anchors 0-7, probes 8-15 (J, N). R has no kinds."""
    return int(row) // GROUP


def kind_blocks(n: int = NB) -> list:
    """Row lists of the consecutive kind blocks of 12 among rows 0 to n-1."""
    if n % GROUP:
        raise TviError("n is not a multiple of 12")
    return [list(range(b, b + GROUP)) for b in range(0, n, GROUP)]


def within_kind_pairs(n: int = NB) -> np.ndarray:
    """(8 * 66, 2) int16 for n = 96: pairs (i, j), i < j, inside each kind block, blocks in order, then
    lexicographic. The canonical cell order of within-kind cells (J, N, S)."""
    out = [(i, j) for blk in kind_blocks(n) for ii, i in enumerate(blk) for j in blk[ii + 1:]]
    return np.asarray(out, dtype=np.int16).reshape(-1, 2)


def all_pairs(n: int = NB) -> np.ndarray:
    """(n(n-1)/2, 2) int16: pairs (i, j), i < j, lexicographic. The canonical cell order of rating cells."""
    iu = np.triu_indices(n, 1)
    return np.stack(iu, 1).astype(np.int16)


# Exemplars as the design lists them, and the reserve. Collisions with the 576 test words are replaced in
# reserve order, by position in EXEMPLAR_BASE.
EXEMPLAR_BASE = ("river", "lake", "pillow", "kayak", "canoe", "tractor", "glad", "happy", "angry", "fast",
                 "quick", "heavy")
RESERVE = ("lantern", "carpet", "pebble", "ribbon", "saddle")
# The result of the rule on the locked word sets (no exemplar is a test word, so it is empty); check_words()
# recomputes it and stops if it differs.
EXEMPLAR_MAP = {}


def ex(word: str) -> str:
    """An exemplar word after the reserve rule."""
    return EXEMPLAR_MAP.get(word, word)


EXEMPLARS = tuple(ex(w) for w in EXEMPLAR_BASE)


def exemplar_map_by_rule(test_words: set) -> dict:
    reserve = [w for w in RESERVE if w not in test_words]
    out = {}
    for w in EXEMPLAR_BASE:
        if w in test_words:
            if not reserve:
                raise TviError("the exemplar reserve is exhausted")
            out[w] = reserve.pop(0)
    return out


# Smoke words: two made-up kinds of 12 ordinary words, none among the 576 test words, none an exemplar.
SMOKE_KINDS = {
    "vegetable": ("carrot", "potato", "onion", "cabbage", "lettuce", "spinach", "celery", "broccoli",
                  "cucumber", "turnip", "radish", "pumpkin"),
    "colour": ("red", "blue", "green", "yellow", "purple", "pink", "brown", "black", "white", "gray",
               "beige", "crimson"),
}
SMOKE_WORDS = tuple(w for ws in SMOKE_KINDS.values() for w in ws)


def smoke_set() -> dict:
    """The smoke word set 'S': 24 words, 2 kinds of 12; every row is both anchor and probe in smoke runs."""
    return {"name": "S", "set_index": SMOKE_SET_INDEX, "words": list(SMOKE_WORDS), "n_anchor": len(SMOKE_WORDS),
            "group": GROUP, "kinds": list(SMOKE_KINDS)}


def check_words() -> dict:
    """Stops unless: word hashes hold; the reserve rule gives EXEMPLAR_MAP; no final exemplar, reserve word
    used, or smoke word is a test word; smoke words are 24 distinct and no exemplar."""
    tw = all_test_words()
    if len(tw) != 576:
        raise TviError(f"the three sets hold {len(tw)} distinct words, not 576")
    rule = exemplar_map_by_rule(tw)
    if rule != EXEMPLAR_MAP:
        raise TviError(f"reserve rule gives {rule}, the table holds {EXEMPLAR_MAP}")
    bad_ex = sorted(w for w in EXEMPLARS if w in tw)
    bad_sm = sorted(w for w in SMOKE_WORDS if w in tw)
    sm_ex = sorted(w for w in SMOKE_WORDS if w in EXEMPLARS)
    if bad_ex or bad_sm or sm_ex or len(set(SMOKE_WORDS)) != 24 or len(set(EXEMPLARS)) != 12:
        raise TviError(f"collision: exemplars {bad_ex}, smoke {bad_sm}, smoke-exemplar {sm_ex}")
    return {"test_words": len(tw), "exemplar_map": rule, "exemplars": list(EXEMPLARS),
            "smoke_words": len(SMOKE_WORDS), "collisions": 0}


# ------------------------------------------------------------------------------------------ prompt texts

FORMS = ("T1", "T2", "R1", "R2", "C1", "C2")   # C1, C2: calibration, T1 and T2 with x = CAL_QUERY
FORM_CODE = {f: i for i, f in enumerate(FORMS)}
BLOCKS = ("alpha", "beta")
CAL_QUERY = "N/A"
TRIPLET_LABELS = ("A", "B")
RATING_LABELS = ("1", "2", "3", "4", "5", "6", "7")
LABEL_HEAD = {"T1": "Answer:", "T2": "Answer:", "R1": "Answer:", "R2": "Similarity (1-7):"}

_T1_EX = "Question: Which word is closer in meaning to {x}?\nA: {a}\nB: {b}\nAnswer: {L}\n\n"
_T2_EX = "Word: {x}\nCloser in meaning: (A) {a} or (B) {b}?\nAnswer: {L}\n\n"
_R1_EX = "Question: How similar in meaning are {a} and {b}, from 1 (not at all) to 7 (nearly the same)?\nAnswer: {k}\n\n"
_R2_EX = "Words: {a}, {b}\nSimilarity (1-7): {k}\n\n"
# Item = HEAD (cached with the exemplars) + SUFFIX (run per prompt). The suffix starts with the space
# before the slot word.
ITEM_HEAD = {"T1": "Question: Which word is closer in meaning to", "T2": "Word:",
             "R1": "Question: How similar in meaning are", "R2": "Words:"}
ITEM_SUFFIX = {"T1": " {x}?\nA: {a}\nB: {b}\nAnswer:",
               "T2": " {x}\nCloser in meaning: (A) {a} or (B) {b}?\nAnswer:",
               "R1": " {a} and {b}, from 1 (not at all) to 7 (nearly the same)?\nAnswer:",
               "R2": " {a}, {b}\nSimilarity (1-7):"}
# Triplet exemplars, block alpha: (x, option A, option B, answer). Beta swaps options and answer.
_TRIP_EX = (("river", "lake", "pillow", "A"), ("kayak", "tractor", "canoe", "B"),
            ("glad", "angry", "happy", "B"), ("fast", "quick", "heavy", "A"))
_RATE_EX = (("lake", "river", "5"), ("kayak", "tractor", "2"), ("glad", "happy", "7"), ("heavy", "quick", "1"))


def triplet_exemplars(block: str) -> list:
    if block not in BLOCKS:
        raise TviError(f"block {block!r}")
    out = []
    for x, a, b, L in _TRIP_EX:
        x, a, b = ex(x), ex(a), ex(b)
        if block == "beta":
            a, b, L = b, a, ("B" if L == "A" else "A")
        out.append((x, a, b, L))
    return out


def prefix_text(form: str, block: str) -> str:
    """Exemplar block + item head, the text whose ids are cached. form in T1,T2,R1,R2 (C1 -> T1,
    C2 -> T2); block in alpha, beta for T forms and is ignored ('-') for R forms."""
    f = {"C1": "T1", "C2": "T2"}.get(form, form)
    if f in ("T1", "T2"):
        tmpl = _T1_EX if f == "T1" else _T2_EX
        body = "".join(tmpl.format(x=x, a=a, b=b, L=L) for x, a, b, L in triplet_exemplars(block))
    elif f in ("R1", "R2"):
        tmpl = _R1_EX if f == "R1" else _R2_EX
        body = "".join(tmpl.format(a=ex(a), b=ex(b), k=k) for a, b, k in _RATE_EX)
    else:
        raise TviError(f"form {form!r}")
    return body + ITEM_HEAD[f]


def suffix_text(form: str, x: str, a: str, b: str) -> str:
    """Per-prompt text after the prefix, ending at the label head (no trailing space)."""
    f = {"C1": "T1", "C2": "T2"}.get(form, form)
    if form in ("C1", "C2"):
        x = CAL_QUERY
    if f in ("T1", "T2"):
        return ITEM_SUFFIX[f].format(x=x, a=a, b=b)
    if f in ("R1", "R2"):
        return ITEM_SUFFIX[f].format(a=a, b=b)
    raise TviError(f"form {form!r}")


# ------------------------------------------------------------------------------------------ seeds

STRATA = {"triplet_order": 0, "exemplar_block": 1, "rating_order": 2, "d2_items": 3, "bootstrap": 4,
          "permutation": 5, "search": 6, "random_directions": 7, "consensus": 8}
SMOKE_SEED = 20261222                    # labelled smoke seed: unsealed modes only, never a sealed run
SMOKE_SEED_LABEL = "smoke-unsealed-20261222"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seed_from_prereg(path) -> int:
    """int of the leading 16 hex digits of the plan file's sha256 (its bytes as committed)."""
    return int(sha256_file(path)[:16], 16)


def rng(seed: int, set_index: int, stratum: int, *extra: int) -> np.random.Generator:
    """numpy default_rng([seed, set_index, stratum, *extra]). All entries non-negative ints."""
    parts = [seed, set_index, stratum, *extra]
    for p in parts:
        if isinstance(p, bool) or not isinstance(p, (int, np.integer)) or int(p) < 0:
            raise TviError(f"seed list entry {p!r} is not a non-negative int")
    return np.random.default_rng([int(p) for p in parts])


def check_seed_accepted(seed: int) -> None:
    """The pilot's assertion that default_rng accepts the 64-bit seed inside a list."""
    a = rng(seed, 0, 0).integers(0, 2 ** 31, 4)
    b = rng(seed, 0, 0).integers(0, 2 ** 31, 4)
    if not np.array_equal(a, b):
        raise TviError("default_rng is not reproducible on this seed")


# ------------------------------------------------------------------------------------------ the seal

def _repo_top(start: Path) -> Path:
    for p in [start] + list(start.parents):
        if (p / SEALS_MANIFEST).is_file():
            return p
    raise TviError(f"no {SEALS_MANIFEST} above {start.name}: not inside the lab's work tree")


def seal_line(prereg_path) -> dict:
    """The plan's own line in the lab's seals manifest, with the no-amendment rule (ruling B7).

    Rule: the file has no CR byte and no byte-order mark; walking up from it, the nearest folder holding
    prereg-ci.seals.jsonl is the work-tree top; that manifest (CRLF read as LF) holds a line, parsed as
    JSON, whose 'path' equals the file's top-relative POSIX path, whose 'kind' is 'prereg' and whose
    'blob_sha256' equals the sha256 of the file's bytes. Refused: a matching line of kind 'amendment' (a
    changed plan is a new plan and a new run), any line of kind 'withdrawn' naming the path, and any other
    line (amendment, withdrawn or any kind) whose 'amends' names the plan's line id or its path, followed
    along chains: a line whose 'amends' names the id or path of such a line is refused too. Returns {path,
    sha256, seed, line_id, commit}; the seed is the leading 16 hex digits of the plan's sha256.
    """
    p = Path(prereg_path).resolve()
    if not p.is_file():
        raise TviError(f"plan {p.name} not found")
    data = p.read_bytes()
    if b"\r" in data or data.startswith(b"\xef\xbb\xbf"):
        raise TviError(f"plan {p.name} holds CR bytes or a BOM; sealed blobs are LF")
    sha = hashlib.sha256(data).hexdigest()
    top = _repo_top(p.parent)
    rel = p.relative_to(top).as_posix()
    raw = (top / SEALS_MANIFEST).read_bytes().replace(b"\r\n", b"\n").decode("utf-8")
    lines = []
    for n, line in enumerate(raw.split("\n"), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise TviError(f"{SEALS_MANIFEST} line {n} is not JSON: {e}")
        if isinstance(obj, dict):
            lines.append(obj)
    hit, withdrawn, as_amendment = None, False, False
    for obj in lines:
        if obj.get("path") != rel:
            continue
        if obj.get("kind") == "withdrawn":
            withdrawn = True
        elif obj.get("blob_sha256") == sha and obj.get("kind") == "amendment":
            as_amendment = True
        elif obj.get("blob_sha256") == sha and obj.get("kind") == "prereg":
            hit = obj
    if as_amendment:
        raise TviError(f"plan {rel} is sealed as an amendment; this test takes no amendment (a changed plan is "
                       f"a new plan and a new run)")
    if hit is None:
        raise TviError(f"plan {rel} (sha256 {sha}) is not sealed: no matching prereg line in {SEALS_MANIFEST}")
    if withdrawn:
        raise TviError(f"plan {rel} has a withdrawn line in {SEALS_MANIFEST}")
    names = {str(hit.get("id")), rel}
    later, grew = [], True
    while grew:                       # follow chains: a line amending a line that amends the plan
        grew = False
        for o in lines:
            if o is hit or o.get("amends") is None or str(o.get("amends")) not in names:
                continue
            for nm in (str(o.get("id")), o.get("path")):
                if nm is not None and nm not in names:
                    names.add(nm)
                    grew = True
            if str(o.get("id")) not in later:
                later.append(str(o.get("id")))
    if later:
        raise TviError(f"plan {rel} is amended by manifest line(s) {later}; this test takes no amendment")
    return {"path": rel, "sha256": sha, "seed": int(sha[:16], 16), "line_id": hit.get("id"),
            "commit": hit.get("commit")}


# One locked-files line of the plan: a file name, white space, its 64-hex sha256; an optional leading '- '
# and backticks around either part are allowed. Example:  - `tvi_common.py` `<64 hex>`
_LOCK_LINE = re.compile(r"^\s*(?:[-*]\s+)?`?([A-Za-z0-9_.\-]+\.(?:py|json|npz))`?\s+`?([0-9a-f]{64})`?\s*$")


def plan_locked_lines(text: str) -> dict:
    """{file name: sha256} from the plan's locked-files lines; a name listed twice is an error."""
    out = {}
    for n, line in enumerate(text.split("\n"), 1):
        m = _LOCK_LINE.match(line)
        if not m:
            continue
        name, h = m.group(1), m.group(2)
        if name in out:
            raise TviError(f"plan line {n}: {name} is listed twice in the locked-files lines")
        out[name] = h
    return out


def check_locked(text: str, here: Path | None = None) -> dict:
    """Ruling B6: compare the plan's locked-files lines with the files in this folder. Every PLAN_LOCKED file
    must have a line; every line must name a file of PLAN_LOCKED or LOCKED_FILES that exists here and whose
    sha256 equals the line's. Returns {file: sha256} of the checked lines."""
    here = HERE if here is None else Path(here)
    lines = plan_locked_lines(text)
    missing_line = [f for f in PLAN_LOCKED if f not in lines]
    if missing_line:
        raise TviError(f"the plan has no locked-files line for {missing_line}")
    known = set(PLAN_LOCKED) | set(LOCKED_FILES)
    bad = []
    for f, h in sorted(lines.items()):
        if f not in known:
            bad.append(f"{f}: not a file this code locks")
            continue
        fp = here / f
        if not fp.is_file():
            bad.append(f"{f}: missing on disk")
        elif sha256_file(fp) != h:
            bad.append(f"{f}: sha256 differs from the plan")
    if bad:
        raise TviError("locked files do not match the plan: " + "; ".join(bad))
    return dict(lines)


def assert_sealed(prereg_path) -> dict:
    """The sealed-mode gate of every stage: seal_line() (the manifest line, no amendment) and check_locked()
    (the plan's locked-files table against the files here, tvi_sealed_table.json among them). Returns the
    seal_line() dict plus locked {file: sha256} and sealed_table_sha256."""
    info = seal_line(prereg_path)
    text = Path(prereg_path).read_bytes().decode("utf-8")
    locked = check_locked(text)
    info["locked"] = locked
    info["sealed_table_sha256"] = locked.get(SEALED_TABLE_NAME)
    return info


# ------------------------------------------------------------------------------------------ the sealed table

SEALED_TABLE_NAME = "tvi_sealed_table.json"
SEALED_TABLE_VERSION = 1
TABLE_FORMS = ("T1", "T2", "R1", "R2")    # the forms whose label rules the table seals (tvi_prompts.BASE_FORMS)
_ROW_KEYS = ("key", "repo", "text_arm", "text_dtype", "layers_dtype", "text_batch", "uncached", "loader",
             "weights_sha256", "config_sha256", "snapshot", "tokenizer_sha256", "label_rules", "label_ids",
             "pilot_text", "steer")


def load_sealed_table(path=None, expect_sha256: str | None = None) -> dict:
    """Read and check tvi_sealed_table.json (default: this folder); this reader is the run-time gate. Every
    one of the 20 models has a row with the keys of _ROW_KEYS. The cut is a prefix of CUT_ORDER. text_arm is
    false for every model the model table gives no text arm and for every "text:K" of the cut; a model with
    a text arm in the model table keeps it otherwise, except OPTIONAL_TEXT (ruling B4). Every D2 model
    carries a steer row whose cut equals the "d2:" part of the table cut. uncached is true for every text
    arm of UNCACHED_TEXT, of model type gemma2 and of OPTIONAL_TEXT (B4 admits it only uncached). Every text
    or D2 model carries the label rules of all TABLE_FORMS and label_ids equal to the rules' ids. Every row
    carries the loader per dtype it has weights for, and config_sha256 (rulings S1, S2).
    Ruling S6: the file is read once; those bytes are hashed, compared with expect_sha256 (the plan's line,
    given by every sealed caller) and parsed. The returned dict carries the hash as _sha256."""
    p = HERE / SEALED_TABLE_NAME if path is None else Path(path)
    if not p.is_file():
        raise TviError(f"{p.name} not found: build it with tvi_build_table.py from the pilot outputs")
    raw = p.read_bytes()
    sha = sha256_bytes(raw)
    if expect_sha256 is not None and sha != expect_sha256:
        raise TviError(f"{p.name}: sha256 {sha[:16]} differs from the plan's line ({str(expect_sha256)[:16]})")
    t = json.loads(raw.decode("ascii"))
    if t.get("version") != SEALED_TABLE_VERSION or not isinstance(t.get("models"), dict):
        raise TviError(f"{p.name}: version {t.get('version')!r} or no models map")
    if sorted(t["models"]) != sorted(KEYS):
        raise TviError(f"{p.name}: models {sorted(t['models'])} are not the 20 table models")
    cut = t.get("cut")
    if not isinstance(cut, list) or cut != list(CUT_ORDER[:len(cut)]):
        raise TviError(f"{p.name}: cut {cut!r} is not a prefix of the cut order {list(CUT_ORDER)}")
    d2_cut = [c for c in cut if c.startswith("d2:")]
    for k, row in t["models"].items():
        miss = [f for f in _ROW_KEYS if f not in row]
        if miss:
            raise TviError(f"{p.name}: row {k} lacks {miss}")
        m = BY_KEY[k]
        if row["key"] != k or row["repo"] != m.repo:
            raise TviError(f"{p.name}: row {k} names {row['key']}/{row['repo']}")
        if row["text_arm"] and not m.text_arm:
            raise TviError(f"{p.name}: {k} has no text arm in the model table")
        if m.text_arm and not row["text_arm"] and k not in OPTIONAL_TEXT and not _cut_text(t, k):
            raise TviError(f"{p.name}: {k} lost its text arm, which only {list(OPTIONAL_TEXT)} or a cut may do")
        if row["text_arm"] and _cut_text(t, k):
            raise TviError(f"{p.name}: the cut names text:{k} but {k} keeps its text arm")
        if row["text_arm"] and (k in UNCACHED_TEXT or m.model_type == "gemma2" or k in OPTIONAL_TEXT) \
                and row["uncached"] is not True:
            raise TviError(f"{p.name}: {k} must run its text arm uncached (uncached {row['uncached']!r})")
        if row["text_arm"] or m.d2:
            lr, li = row["label_rules"], row["label_ids"]
            if not isinstance(lr, dict) or sorted(lr) != sorted(TABLE_FORMS) or not isinstance(li, dict) or \
                    sorted(li) != sorted(TABLE_FORMS) or \
                    any(not isinstance(lr[f], dict) or lr[f].get("label_ids") != li[f] or not li[f]
                        for f in TABLE_FORMS):
                raise TviError(f"{p.name}: {k} label rules or label ids are not the forms {list(TABLE_FORMS)} "
                               f"with matching ids")
        if row["text_arm"]:
            if row["text_dtype"] != m.text_dtype:
                raise TviError(f"{p.name}: {k} text dtype {row['text_dtype']} differs from the model table "
                               f"({m.text_dtype})")
            if not isinstance(row["text_batch"], int) or row["text_batch"] < 1 or \
                    not isinstance(row["uncached"], bool) or not isinstance(row["label_rules"], dict):
                raise TviError(f"{p.name}: {k} text batch, uncached or label rules malformed")
            if row["text_dtype"] not in row["weights_sha256"]:
                raise TviError(f"{p.name}: {k} has no weights_sha256 for its text dtype")
        if row["layers_dtype"] != LAYERS_DTYPE or LAYERS_DTYPE not in row["weights_sha256"]:
            raise TviError(f"{p.name}: {k} layers dtype or its weights_sha256 wrong")
        if m.d2 and not (isinstance(row["steer"], dict) and isinstance(row["steer"].get("batch"), int)
                         and row["steer"].get("dtype") == STEER_DTYPE and isinstance(row["steer"].get("cut"), list)):
            raise TviError(f"{p.name}: D2 model {k} has no well-formed steer row")
        if m.d2 and row["steer"]["cut"] != d2_cut:
            raise TviError(f"{p.name}: steer cut of {k} {row['steer']['cut']} differs from the table cut's "
                           f"d2 part {d2_cut}")
        if not re.fullmatch(r"[0-9a-f]{64}", str(row["tokenizer_sha256"])):
            raise TviError(f"{p.name}: {k} tokenizer_sha256 malformed")
        if not re.fullmatch(r"[0-9a-f]{64}", str(row["config_sha256"])):
            raise TviError(f"{p.name}: {k} config_sha256 malformed")
        for dt, h in row["weights_sha256"].items():
            if dt not in _DTYPES or not re.fullmatch(r"[0-9a-f]{64}", str(h)):
                raise TviError(f"{p.name}: {k} weights_sha256[{dt}] malformed")
        if not isinstance(row["loader"], dict) or sorted(row["loader"]) != sorted(row["weights_sha256"]) or \
                any(not isinstance(v, dict) or v.get("loader") not in ("lean", "standard")
                    for v in row["loader"].values()):
            raise TviError(f"{p.name}: {k} loader is not lean or standard for exactly the dtypes it has weights for")
    tk = sealed_text_keys(t)
    if len(tk) not in (18, 19) and not t.get("cut"):
        raise TviError(f"{p.name}: {len(tk)} text models, not 18 or 19")
    t["_sha256"] = sha
    return t


def _cut_text(t: dict, key: str) -> bool:
    return f"text:{key}" in (t.get("cut") or [])


def sealed_text_keys(table: dict) -> tuple:
    """Text models of the sealed table, in model-table order (18 or 19 without a cut)."""
    return tuple(k for k in KEYS if table["models"][k]["text_arm"])


def sealed_row(table: dict, key: str) -> dict:
    if key not in table["models"]:
        raise TviError(f"{key} has no row in the sealed table")
    return table["models"][key]


def sealed_value(name: str, given, sealed):
    """In sealed mode a value comes from the table; a command-line value (not None) that differs is an
    error (ruling B5)."""
    if given is not None and given != sealed:
        raise TviError(f"--{name} {given!r} differs from the sealed table's {sealed!r}")
    return sealed


def check_sealed_tokenizer(row: dict, tok_facts: dict) -> None:
    """Ruling B5: the tokenizer files' sha256 and the snapshot id equal the sealed table's."""
    if tok_facts.get("tokenizer_sha256") != row["tokenizer_sha256"]:
        raise TviError(f"{row['key']}: tokenizer files sha256 differs from the sealed table")
    if tok_facts.get("revision") != row["snapshot"]:
        raise TviError(f"{row['key']}: snapshot {tok_facts.get('revision')} differs from the sealed table's "
                       f"{row['snapshot']}")


def check_sealed_label_rules(row: dict, rules: dict) -> None:
    """Ruling B5: the label rule and ids of every given form equal the sealed table's."""
    for f, r in rules.items():
        want = (row.get("label_rules") or {}).get(f)
        if want is None or _jsonable(r) != want:
            raise TviError(f"{row['key']}: label rule of {f} differs from the sealed table "
                           f"({None if want is None else want.get('label_ids')} sealed, {r.get('label_ids')} now)")


def check_sealed_weights(row: dict, dtype: str, wsha: str) -> None:
    """Ruling B5: weights_sha256 of the loaded model equals the sealed table's for this dtype."""
    want = row["weights_sha256"].get(dtype)
    if want is None or want != wsha:
        raise TviError(f"{row['key']}: weights_sha256 ({dtype}) {wsha[:16]} differs from the sealed table "
                       f"({str(want)[:16]})")


def check_sealed_model(row: dict, dtype: str, facts: dict, wsha: str) -> None:
    """Rulings S1, S2, B5, after the load and before any forward pass: the loader used, config.json's sha256
    and weights_sha256 equal the sealed table's for this model and dtype."""
    want = sealed_loader(row, dtype)
    if facts.get("loader") != want:
        raise TviError(f"{row['key']}: loaded with the {facts.get('loader')} loader; the sealed table names "
                       f"{want} for {dtype}")
    if facts.get("config_sha256") != row.get("config_sha256"):
        raise TviError(f"{row['key']}: config.json sha256 differs from the sealed table")
    check_sealed_weights(row, dtype, wsha)


# ------------------------------------------------------------------------------------------ loaders

_DTYPES = ("float16", "float32")


def _offline_guard() -> None:
    import huggingface_hub.constants as hc
    if not hc.HF_HUB_OFFLINE:
        raise TviError("huggingface_hub was imported before tvi_common set offline mode; import tvi_common "
                       "before transformers")


def snapshot_path(repo: str) -> str:
    """The local snapshot folder of a cached repository (never the network). Never write it to a file."""
    _offline_guard()
    from huggingface_hub import snapshot_download
    try:
        return snapshot_download(repo, local_files_only=True)
    except Exception as e:
        raise ModelDropped(f"{repo}: no local snapshot ({type(e).__name__}: {str(e).splitlines()[0][:200]})")


# Lean loading (ruling B2), moved here from the lean loader check unchanged in substance. The library's
# standard loader holds a CPU copy of every weight while the model is put on the device, so a load briefly
# needs about twice the weights' size. lean_load reads one tensor at a time, casts it, moves it to the device,
# and hands the finished dictionary to the library's own from_pretrained (state_dict=...), which does the key
# mapping, the weight tying and its checks as usual. It refuses (LeanRefused) instead of guessing, but only for
# the refusals it states; any other exception propagates (ruling S1). Unsealed, the caller then uses the
# standard loader; sealed, the table names the loader per model and dtype and a refusal stops the run.
# Checked on all 20 models against the standard loader (state dict sha256,
# other buffers, config, last-token logits): same on 19; mamba-790m is refused (its class keeps A_log in
# float32).

class LeanRefused(Exception):
    """The lean loader will not handle this model; the caller uses the standard loader."""


_ST = {"F16": "float16", "BF16": "bfloat16", "F32": "float32", "F64": "float64", "I64": "int64", "I32": "int32",
       "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool"}


def weight_files(path) -> list:
    """The safetensors weight files of a snapshot folder: model.safetensors, or the shards an index names."""
    one = os.path.join(path, "model.safetensors")
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(one):
        return [one]
    if os.path.exists(idx):
        with open(idx, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        return [os.path.join(path, n) for n in sorted(set(wm.values()))]
    return []


def read_header(fn) -> tuple:
    """(header length, header dict, file size) of one safetensors file."""
    size = os.path.getsize(fn)
    with open(fn, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n < 2 or 8 + n > size:
            raise LeanRefused("bad header length in %s" % os.path.basename(fn))
        hdr = json.loads(f.read(n).decode("utf-8"))
    return n, hdr, size


def lean_load(path, device, dtype) -> tuple:
    """Returns (model, info). Raises LeanRefused only for its stated refusals (no safetensors, a missing
    shard, no causal LM class, a class keeping float32 modules, a bad header, offsets or dtype, a tensor in
    two shards, a short read, non-empty loading info, floating weights in another precision). Every other
    exception, out of memory included, propagates (ruling S1)."""
    import gc
    import torch
    from transformers import AutoConfig
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING
    import transformers.modeling_utils as MU

    files = weight_files(path)
    if not files:
        raise LeanRefused("no safetensors weights in the snapshot")
    for fn in files:
        if not os.path.exists(fn):
            raise LeanRefused("a weight shard is missing: %s" % os.path.basename(fn))
    cfg = AutoConfig.from_pretrained(path)
    try:
        cls = MODEL_FOR_CAUSAL_LM_MAPPING[type(cfg)]
    except KeyError:
        raise LeanRefused("no causal LM class for %s" % type(cfg).__name__)
    for attr in ("_keep_in_fp32_modules", "_keep_in_fp32_modules_strict"):
        if getattr(cls, attr, None):
            raise LeanRefused("%s keeps some modules in float32 (%s)" % (cls.__name__, attr))
    tdt = getattr(torch, dtype)
    sd = {}
    stored = {}

    def cleanup():
        sd.clear()
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

    try:
        for fn in files:
            n, hdr, size = read_header(fn)
            with open(fn, "rb") as f:
                for name, info in hdr.items():
                    if name == "__metadata__":
                        continue
                    if name in sd:
                        raise LeanRefused("tensor %s is in two shards" % name)
                    st = info["dtype"]
                    if st not in _ST:
                        raise LeanRefused("dtype %s of %s" % (st, name))
                    sdt = getattr(torch, _ST[st])
                    b, e = info["data_offsets"]
                    shape = [int(x) for x in info["shape"]]
                    count = 1
                    for x in shape:
                        count *= x
                    item = torch.empty((), dtype=sdt).element_size()
                    if e < b or e - b != count * item or 8 + n + e > size:
                        raise LeanRefused("offsets of %s do not match its shape" % name)
                    if e > b:
                        f.seek(8 + n + b)
                        buf = bytearray(e - b)
                        if f.readinto(buf) != e - b:
                            raise LeanRefused("short read of %s" % name)
                        t = torch.frombuffer(buf, dtype=sdt).reshape(shape)
                        del buf
                    else:
                        t = torch.empty(shape, dtype=sdt)
                    if t.is_floating_point() and t.dtype != tdt:
                        t = t.to(tdt)
                    sd[name] = t.to(device)
                    stored[st] = stored.get(st, 0) + 1
                    del t
        n_tensors = len(sd)
        warm = getattr(MU, "caching_allocator_warmup", None)
        if warm is not None:
            MU.caching_allocator_warmup = lambda *a, **k: None
        try:
            model, linfo = cls.from_pretrained(None, config=cfg, state_dict=sd, torch_dtype=tdt,
                                               device_map={"": device}, output_loading_info=True)
        finally:
            if warm is not None:
                MU.caching_allocator_warmup = warm
    except BaseException:
        # ruling S1: only the stated refusals above are LeanRefused; any other exception (out of memory
        # included) propagates and stops the run, so it never turns into a silent standard-loader fallback
        cleanup()
        raise
    bad = {k: (v if len(str(v)) < 300 else str(v)[:300]) for k, v in linfo.items() if v}
    if bad:
        del model
        cleanup()
        raise LeanRefused("loading info not empty: %s" % json.dumps(bad, default=str)[:600])
    odd = sorted({str(p.dtype) for p in model.parameters() if p.is_floating_point() and p.dtype != tdt})
    if odd:
        # the class keeps some weights in another precision; they were cast here before it could do so
        del model
        cleanup()
        raise LeanRefused("%s holds floating weights in %s after a %s load" % (cls.__name__, ", ".join(odd), dtype))
    sd.clear()
    info = {"loader": "lean", "class": cls.__name__, "files": [os.path.basename(f) for f in files],
            "n_file_tensors": n_tensors, "stored_dtypes": stored}
    return model, info


def weights_sha256(model) -> str:
    """Ruling B2: sha256 over the state dict in sorted key order of key, str(dtype), str(tuple(shape)) and the
    raw bytes moved to the CPU one tensor at a time (as the lean loader check computes sd_sha256). A bfloat16
    tensor, which numpy cannot hold, is hashed through an int16 view of the same bytes."""
    import torch
    h = hashlib.sha256()
    st = model.state_dict()
    for k in sorted(st):
        t = st[k]
        c = t.detach().to("cpu").contiguous()
        b = (c.view(torch.int16) if c.dtype == torch.bfloat16 else c).numpy().tobytes()
        h.update(k.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(b)
        del b, c
    return h.hexdigest()


# Tokenizer files whose bytes decide the ids (ruling B5); those present in the snapshot are hashed.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "vocab.json", "merges.txt", "tokenizer.model", "vocab.txt")


def tokenizer_files_sha256(folder) -> tuple:
    """(sha256, names): sha256 over, per present file of TOKENIZER_FILES in that order, its name, a NUL, the
    sha256 hex of its bytes and a newline. Refuses a folder holding none of them."""
    folder = Path(folder)
    names = [f for f in TOKENIZER_FILES if (folder / f).is_file()]
    if not names:
        raise TviError("the snapshot holds no tokenizer file")
    h = hashlib.sha256()
    for f in names:
        h.update(f.encode("ascii") + b"\0" + sha256_file(folder / f).encode("ascii") + b"\n")
    return h.hexdigest(), names


def load_tokenizer(repo: str) -> tuple:
    """(tokenizer, facts). facts: repo, revision, tokenizer_class, is_fast, vocab_size, bos_id, eos_id,
    pad_id, adds_bos, tokenizer_sha256, tokenizer_files. Stops if default encoding appends an end token or
    adds anything but a leading BOS."""
    from transformers import AutoTokenizer
    p = snapshot_path(repo)
    tok = AutoTokenizer.from_pretrained(p)
    probe = "a b"
    with_sp = tok(probe).input_ids
    without = tok(probe, add_special_tokens=False).input_ids
    bos = tok.bos_token_id
    if with_sp == without:
        adds_bos = False
    elif bos is not None and with_sp == [bos] + without:
        adds_bos = True
    else:
        raise TviError(f"{repo}: default special tokens do more than a leading start token "
                       f"({with_sp} vs {without})")
    if repo in BY_REPO and BY_REPO[repo].adds_bos != adds_bos:
        raise TviError(f"{repo}: adds_bos {adds_bos} differs from the probed table")
    facts = {"repo": repo, "revision": Path(p).name, "tokenizer_class": type(tok).__name__,
             "is_fast": bool(getattr(tok, "is_fast", False)), "vocab_size": int(len(tok)),
             "bos_id": bos, "eos_id": tok.eos_token_id, "pad_id": tok.pad_token_id, "adds_bos": adds_bos}
    facts["tokenizer_sha256"], facts["tokenizer_files"] = tokenizer_files_sha256(p)
    return tok, facts


def config_sha256(folder) -> str:
    """Ruling S2: sha256 of the bytes of the snapshot's config.json."""
    fp = Path(folder) / "config.json"
    if not fp.is_file():
        raise TviError("the snapshot holds no config.json")
    return sha256_file(fp)


_OOM_TEXTS = ("out of memory", "cublas_status_alloc_failed", "not enough memory")


def _is_oom(e: BaseException) -> bool:
    """Out of memory on the host or the device (these are never a model drop, ruling S1). Recognised:
    MemoryError, torch.cuda.OutOfMemoryError, torch.OutOfMemoryError where it exists, and a RuntimeError whose
    text holds "out of memory", "CUBLAS_STATUS_ALLOC_FAILED" or "not enough memory" (case ignored)."""
    if isinstance(e, MemoryError):
        return True
    try:
        import torch
        kinds = tuple(k for k in (getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None),
                                  getattr(torch, "OutOfMemoryError", None)) if isinstance(k, type))
        if kinds and isinstance(e, kinds):
            return True
    except Exception:
        pass
    if isinstance(e, RuntimeError):
        msg = str(e).lower()
        return any(t in msg for t in _OOM_TEXTS)
    return False

# Ruling M1 (round 4). On this driver a full dedicated GPU memory is extended with system memory without any
# error, so the out-of-memory rules never fire and a too-large batch runs many times slower. Every GPU load
# therefore caps the GPU memory of its own process right after the weights are on the device.
CUDA_CAP_MARGIN_BYTES = 256 << 20      # kept free under the dedicated memory that was free before the load
CUDA_CAP_MIN_WORK_BYTES = 512 << 20    # a model always gets at least this much above its loaded weights


def cuda_cap_bytes(free_before: int, total: int, reserved_after_load: int) -> int:
    """Ruling M1: the cap, in bytes, of this process's GPU memory: the dedicated memory that was free before
    the load minus CUDA_CAP_MARGIN_BYTES, but at least the memory reserved after the load plus
    CUDA_CAP_MIN_WORK_BYTES, and never more than the total."""
    if min(int(free_before), int(total), int(reserved_after_load)) < 0 or int(total) <= 0:
        raise TviError("cuda_cap_bytes: negative size or no total")
    cap = max(int(free_before) - CUDA_CAP_MARGIN_BYTES, int(reserved_after_load) + CUDA_CAP_MIN_WORK_BYTES)
    return int(min(cap, int(total)))


def _cuda_index(device: str) -> int:
    """The index of a cuda device string ("cuda" is the current device)."""
    import torch
    dev = torch.device(device)
    return int(dev.index) if dev.index is not None else int(torch.cuda.current_device())


def _cuda_free_total(device: str):
    """Ruling M1: (free, total) bytes of the device before a load, with any earlier cap of this process
    lifted; None off the GPU."""
    if not str(device).startswith("cuda"):
        return None
    import torch
    idx = _cuda_index(device)
    torch.cuda.set_per_process_memory_fraction(1.0, idx)
    free, total = torch.cuda.mem_get_info(idx)
    return int(free), int(total)


def _apply_cuda_cap(device: str, before) -> dict | None:
    """Ruling M1: set the cap after a load. Returns the numbers for the load facts (None off the GPU)."""
    if before is None:
        return None
    import gc
    import torch
    idx = _cuda_index(device)
    gc.collect()
    torch.cuda.empty_cache()
    reserved = int(torch.cuda.memory_reserved(idx))
    free_before, total = before
    cap = cuda_cap_bytes(free_before, total, reserved)
    torch.cuda.set_per_process_memory_fraction(cap / float(total), idx)
    print(f"[load] GPU memory cap {cap / 2 ** 20:.0f} MiB (free before the load {free_before / 2 ** 20:.0f}, "
          f"reserved after it {reserved / 2 ** 20:.0f}, total {total / 2 ** 20:.0f})", flush=True)
    return {"free_before_bytes": free_before, "total_bytes": total, "reserved_after_load_bytes": reserved,
            "cap_bytes": cap, "margin_bytes": CUDA_CAP_MARGIN_BYTES, "min_work_bytes": CUDA_CAP_MIN_WORK_BYTES}


def sealed_loader(row: dict, dtype: str) -> str:
    """Ruling S1: the loader ("lean" or "standard") the sealed table names for this model and dtype."""
    want = ((row.get("loader") or {}).get(dtype) or {}).get("loader")
    if want not in ("lean", "standard"):
        raise TviError(f"{row.get('key')}: the sealed table names no loader for dtype {dtype} ({want!r})")
    return want


def load_model(repo: str, device: str = "cuda", dtype: str = "float16", _try_lean: bool | None = None,
               sealed_row: dict | None = None) -> tuple:
    """(model in eval mode, gradients off, facts). facts: repo, revision, model_type, n_layers, hidden,
    read_layer, usable_indices [1, L-1], hidden_offset, vocab_size, n_params, dtype, device, loader ("lean" or
    "standard"), loader_reason (the lean refusal, "cpu device", "sealed table", or None), lean_info,
    config_sha256 (ruling S2), cuda_cap (ruling M1: the GPU memory cap set after the load; None on the CPU).
    Unsealed (sealed_row None): on cuda the lean loader is tried, and the standard loader is used when it
    states a refusal (ruling B2); on the CPU the standard loader is used. Any other exception inside the lean
    loader propagates (ruling S1).
    Sealed (sealed_row given): config.json's sha256 is compared with the row before any weight is read, and
    only the loader the row names for this dtype is used; a lean refusal is then an error, never a fallback.
    Raises ModelDropped on .bin-only weights or a standard-loader failure other than out of memory (out of
    memory always propagates); TviError if the table disagrees. weights_sha256(model) is the caller's (every
    GPU stage writes it). _try_lean overrides the device rule (the CPU leancheck only; unsealed)."""
    import torch
    from transformers import AutoModelForCausalLM
    if dtype not in _DTYPES:
        raise TviError(f"dtype {dtype!r}; allowed {_DTYPES}")
    p = snapshot_path(repo)
    csha = config_sha256(p)
    want = None
    if sealed_row is not None:
        if csha != sealed_row.get("config_sha256"):
            raise TviError(f"{repo}: config.json sha256 {csha[:16]} differs from the sealed table "
                           f"({str(sealed_row.get('config_sha256'))[:16]})")
        want = sealed_loader(sealed_row, dtype)
    if not list(Path(p).glob("*.safetensors")):
        raise ModelDropped(f"{repo}: .bin-only weights (torch 2.5.1 refuses them)")
    cap_before = _cuda_free_total(device)
    mdl, loader, reason, lean_info = None, "standard", "cpu device", None
    if want is not None:
        try_lean, reason = want == "lean", "sealed table"
    else:
        try_lean = str(device).startswith("cuda") if _try_lean is None else _try_lean
    if try_lean:
        try:
            mdl, lean_info = lean_load(p, device, dtype)
            loader, reason = "lean", None
        except LeanRefused as e:
            if want is not None:
                raise TviError(f"{repo}: the sealed table names the lean loader for {dtype}, and it refused "
                               f"({str(e)[:300]})")
            reason = f"lean refused: {str(e)[:600]}"
            print(f"[load] {repo}: {reason}; using the standard loader", flush=True)
    if mdl is None:
        try:
            mdl = AutoModelForCausalLM.from_pretrained(p, torch_dtype=getattr(torch, dtype), low_cpu_mem_usage=True,
                                                       device_map={"": device}, use_safetensors=True)
        except Exception as e:
            if _is_oom(e):
                raise
            raise ModelDropped(f"{repo}: load failed ({type(e).__name__}: "
                               f"{str(e).splitlines()[0][:200] if str(e) else ''})")
    mdl.eval()
    mdl.requires_grad_(False)
    cuda_cap = _apply_cuda_cap(device, cap_before)
    cfg = mdl.config
    L = int(cfg.num_hidden_layers)
    blocks = block_list(mdl)
    facts = {"repo": repo, "revision": Path(p).name, "model_type": cfg.model_type, "n_layers": L,
             "hidden": int(cfg.hidden_size), "read_layer": _rl(L), "usable_indices": [1, L - 1],
             "hidden_offset": hidden_offset(cfg.model_type), "vocab_size": int(cfg.vocab_size),
             "n_params": int(sum(t.numel() for t in mdl.parameters())), "dtype": dtype, "device": device,
             "n_blocks": len(blocks), "loader": loader, "loader_reason": reason, "lean_info": lean_info,
             "config_sha256": csha, "cuda_cap": cuda_cap}
    if repo in BY_REPO:
        m = BY_REPO[repo]
        if (m.model_type, m.n_layers, m.hidden, m.read_layer) != (facts["model_type"], L, facts["hidden"],
                                                                 facts["read_layer"]):
            raise TviError(f"{repo}: config {facts['model_type']}/{L}/{facts['hidden']} differs from the table")
    return mdl, facts


_BLOCK_PATH = {"gpt2": ("transformer", "h"), "gpt_neox": ("gpt_neox", "layers"), "llama": ("model", "layers"),
               "qwen2": ("model", "layers"), "phi3": ("model", "layers"), "gemma2": ("model", "layers"),
               "granite": ("model", "layers"), "olmo2": ("model", "layers"), "mamba": ("backbone", "layers")}


def block_list(mdl) -> list:
    """The residual blocks in order, asserted to number config.num_hidden_layers."""
    import torch
    mt = mdl.config.model_type
    if mt not in _BLOCK_PATH:
        raise TviError(f"model type {mt!r} has no block path; known {sorted(_BLOCK_PATH)}")
    a, b = _BLOCK_PATH[mt]
    mods = getattr(getattr(mdl, a), b)
    if not isinstance(mods, torch.nn.ModuleList) or len(mods) != int(mdl.config.num_hidden_layers):
        raise TviError(f"{mt}: {a}.{b} is not a ModuleList of num_hidden_layers blocks")
    return list(mods)


def hidden_offset(model_type: str) -> int:
    """hidden_states[l] is the output of block l - offset for l in 1..L-1. 1 for every transformer here
    (index 0 is the embedding output); 0 for mamba, whose L+1 hidden states are the L block outputs and the
    final-normed state (no embedding entry). Index L is final-normed in every type and never used."""
    return 0 if model_type == "mamba" else 1


def block_for_hidden_index(mdl, l: int):
    """The block whose output is hidden_states[l], for l in the usable range 1..L-1."""
    L = int(mdl.config.num_hidden_layers)
    if not 1 <= l <= L - 1:
        raise TviError(f"hidden index {l} outside 1..{L - 1}")
    return block_list(mdl)[l - hidden_offset(mdl.config.model_type)]


def final_norm_and_head(mdl) -> dict:
    """{'base': module whose last_hidden_state is already final-normed, 'head': output embedding,
    'logits_div': granite's logits_scaling or None, 'softcap': gemma-2's final_logit_softcapping or None}.
    Use last_logits() on base(...).last_hidden_state[:, -1]."""
    cfg = mdl.config
    base = mdl.base_model
    head = mdl.get_output_embeddings()
    if base is mdl or head is None:
        raise TviError(f"{cfg.model_type}: no separate base model or output embedding")
    div = float(cfg.logits_scaling) if cfg.model_type == "granite" else None
    cap = getattr(cfg, "final_logit_softcapping", None) if cfg.model_type == "gemma2" else None
    return {"base": base, "head": head, "logits_div": div, "softcap": None if cap is None else float(cap)}


def last_logits(nh: dict, h_last):
    """Logits (B, V) float32 from last-position states (B, d), in the order the causal-LM head applies:
    head, granite division, gemma-2 soft cap (all in model dtype), then cast to float32."""
    import torch
    x = nh["head"](h_last)
    if nh["logits_div"] is not None:
        x = x / nh["logits_div"]
    if nh["softcap"] is not None:
        x = torch.tanh(x / nh["softcap"]) * nh["softcap"]
    return x.float()


# ------------------------------------------------------------------------------------------ file helpers

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def array_sha256(a: np.ndarray) -> str:
    """sha256 over dtype string, shape and C-order little-endian bytes."""
    a = np.ascontiguousarray(a)
    if a.dtype.byteorder == ">":
        a = a.astype(a.dtype.newbyteorder("<"))
    head = json.dumps([a.dtype.str, list(a.shape)]).encode("ascii")
    return hashlib.sha256(head + a.tobytes()).hexdigest()


def ids_sha256(seqs) -> str:
    """sha256 of a list of token-id sequences: per sequence, its length then its ids, all int32 LE."""
    h = hashlib.sha256()
    for s in seqs:
        s = np.asarray(s, dtype="<i4")
        h.update(np.asarray([s.size], dtype="<i4").tobytes())
        h.update(s.tobytes())
    return h.hexdigest()


def refuse_existing(*paths) -> None:
    hit = [str(Path(p).name) for p in paths if Path(p).exists()]
    if hit:
        raise TviError(f"refusing to overwrite existing outputs: {hit}")


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        if not math.isfinite(f):
            raise TviError("non-finite number in JSON output")
        return f
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write_json_atomic(path, obj, overwrite: bool = False) -> str:
    """Write JSON (indent 1, sorted keys off, ASCII, LF, trailing newline) via a temp file and rename.
    Refuses an existing file unless overwrite. Reads it back and returns its sha256."""
    path = Path(path)
    if not overwrite:
        refuse_existing(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_jsonable(obj), indent=1, ensure_ascii=True, allow_nan=False) + "\n"
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w", encoding="ascii", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if json.loads(path.read_text(encoding="ascii")) != json.loads(text):
        raise TviError(f"{path.name} did not read back as written")
    return sha256_file(path)


def write_npz_atomic(path, overwrite: bool = False, **arrays) -> str:
    """np.savez (uncompressed) via a temp file and rename; refuses an existing file; reads every member back
    and compares; returns the file's sha256. Member names may hold '|'."""
    path = Path(path)
    if path.suffix != ".npz":
        raise TviError(f"{path.name}: npz path must end in .npz")
    if not overwrite:
        refuse_existing(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".npz")
    os.close(fd)
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    with np.load(path, allow_pickle=False) as z:
        if sorted(z.files) != sorted(arrays):
            raise TviError(f"{path.name}: members differ after write")
        for k, v in arrays.items():
            if not np.array_equal(z[k], np.asarray(v), equal_nan=np.asarray(v).dtype.kind == "f"):
                raise TviError(f"{path.name}: member {k} did not read back as written")
    return sha256_file(path)


# Lab files of this folder that a sealed path imports or reads (ruling S3), found by reading the imports:
# tvi_common imports fresh_words and reads extract_fresh_meta.json; fresh_words imports extract_reps_clean;
# tvi_extract_layers imports telepathy_lib and run_forward; run_forward imports extract_reps_fresh, run,
# run_landmarks, run_vote, telepathy_landmarks, telepathy_lib, telepathy_vote (telepathy_landmarks and
# run_landmarks import telepathy_search) and run_forward.load() reads reps_fresh.npz, reps_clean.npz and
# extract_fresh_meta.json; tvi_steer and tvi_score read dictionaries_forward.npz.
LAB_SEALED_FILES = ("fresh_words.py", "extract_reps_clean.py", "extract_reps_fresh.py", "run_forward.py", "run.py",
                    "run_landmarks.py", "run_vote.py", "telepathy_lib.py", "telepathy_landmarks.py",
                    "telepathy_search.py", "telepathy_vote.py", "extract_fresh_meta.json", "reps_fresh.npz",
                    "reps_clean.npz", "dictionaries_forward.npz")

# Ruling B6, S3 and G-d: the files the plan must carry a locked-files line for (name and 64-hex sha256).
PLAN_LOCKED = ("tvi_common.py", "tvi_prompts.py", "tvi_elicit.py", "tvi_extract_layers.py", "tvi_steer.py",
               "tvi_records.py", "tvi_stats.py", "tvi_score.py", "tvi_build_table.py", "made_up_tvi.py",
               "tvi_sealed_table.json", "tvi_gpre.json") + LAB_SEALED_FILES

# Files whose sha256 every meta JSON and the receipt carry: every PLAN_LOCKED file except tvi_gpre.json, which
# itself records locked_sha256() at the time it is written (made_up_tvi full mode) and would make that circular.
LOCKED_FILES = tuple(f for f in PLAN_LOCKED if f != "tvi_gpre.json")


def locked_sha256() -> dict:
    """{file: sha256 or None if absent} for LOCKED_FILES in this folder."""
    return {f: (sha256_file(HERE / f) if (HERE / f).is_file() else None) for f in LOCKED_FILES}


def smoke_key(repo: str) -> str:
    """Output key of a smoke run on any cached repository."""
    return "smoke-" + repo.replace("/", "--")


def stage_dir(out, stage: str, key: str | None = None) -> Path:
    """OUT/<stage>[/<key>]; stage in prompts, text, layers, d2, records, score, gpre."""
    if stage not in ("prompts", "text", "layers", "d2", "records", "score", "gpre"):
        raise TviError(f"unknown stage {stage!r}")
    p = Path(out) / stage
    return p / key if key else p


DONE_NAME = "DONE.json"


def write_done(out_dir, files, extra: dict | None = None) -> str:
    """Write out_dir/DONE.json: {files: {name: sha256}, extra}. names relative to out_dir, POSIX.
    Refuses if DONE.json exists or a listed file is missing."""
    out_dir = Path(out_dir)
    done = out_dir / DONE_NAME
    refuse_existing(done)
    rec = {}
    for f in files:
        fp = out_dir / f
        if not fp.is_file():
            raise TviError(f"done marker lists missing file {f}")
        rec[Path(f).as_posix()] = sha256_file(fp)
    return write_json_atomic(done, {"files": rec, "extra": extra or {}})


def check_done(out_dir) -> dict:
    """Read out_dir/DONE.json and verify every listed sha256; returns its 'files' map."""
    out_dir = Path(out_dir)
    done = out_dir / DONE_NAME
    if not done.is_file():
        raise TviError(f"no {DONE_NAME} in {out_dir.name}: stage not finished")
    rec = json.loads(done.read_text(encoding="ascii"))["files"]
    for f, h in rec.items():
        if sha256_file(out_dir / f) != h:
            raise TviError(f"{out_dir.name}/{f}: sha256 differs from {DONE_NAME}")
    return rec


def env_facts(device: str | None = None) -> dict:
    """Versions and device name for the meta JSON. Imports torch and transformers only if installed."""
    out = {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform()}
    try:
        import scipy
        out["scipy"] = scipy.__version__
    except ImportError:
        out["scipy"] = None
    try:
        import torch
        out["torch"] = torch.__version__
        out["cuda_available"] = bool(torch.cuda.is_available())
        if device is not None and str(device).startswith("cuda"):
            if not torch.cuda.is_available():
                raise TviError("--device cuda asked for and CUDA is not available")
            out["device_name"] = torch.cuda.get_device_name(torch.device(device))
        else:
            out["device_name"] = "cpu" if device in (None, "cpu") else str(device)
    except ImportError:
        out["torch"] = None
    try:
        import transformers
        out["transformers"] = transformers.__version__
    except ImportError:
        out["transformers"] = None
    return out


class Progress:
    """One short ASCII line per 5 percent (ruling L7)."""

    def __init__(self, tag: str, total: int):
        self.tag, self.total, self.next = tag, max(1, int(total)), 0

    def update(self, done: int) -> None:
        pct = int(100 * done / self.total)
        if pct >= self.next:
            print(f"[{self.tag}] {done}/{self.total} {pct}%", flush=True)
            self.next = (pct // 5 + 1) * 5


# ------------------------------------------------------------------------------------------ checks

def check_tables() -> dict:
    if len(MODELS) != 20 or len(set(KEYS)) != 20 or len(set(m.repo for m in MODELS)) != 20:
        raise TviError("model table is not 20 distinct models")
    if tuple(m.read_layer for m in MODELS) != _DESIGN_READ:
        raise TviError("read layers by the 0.66 rule differ from the design's")
    if sorted(FAMILY_OF) != sorted(KEYS) or any(FAMILY_OF[m.key] != m.family for m in MODELS):
        raise TviError("family table and model table disagree")
    if len(TEXT_KEYS) != 19 or len(D2_KEYS) != 4:
        raise TviError("text or D2 model count wrong")
    for m in MODELS:
        if m.d2:
            src = BY_KEY[m.transport_source]
            if not src.d2 or src.transport_source != m.key or src.family == m.family:
                raise TviError(f"transport pairs are not mutual cross-family D2 pairs at {m.key}")
    for p, (i, b) in TWIN_PAIRS.items():
        if BY_KEY[i].n_layers != BY_KEY[b].n_layers or BY_KEY[i].family != BY_KEY[b].family:
            raise TviError(f"twin pair {p} differs in depth or family")
    smallest = min(sum(1 for k in KEYS if FAMILY_OF[k] not in (FAMILY_OF[a], FAMILY_OF[b]))
                   for a in TEXT_KEYS for b in KEYS)
    if smallest < 10:
        raise TviError(f"smallest consensus pool is {smallest}, under 10")
    # cross-check against the lab's meta files
    meta = json.loads(FRESH_META.read_text(encoding="utf-8"))["models"]
    for m in MODELS:
        if m.stored_key:
            r = meta.get(m.stored_key)
            if r is None or r["repo"] != m.repo or r["layer"] != m.read_layer or r["n_layers"] != m.n_layers:
                raise TviError(f"{m.key}: disagrees with extract_fresh_meta.json")
    plus = {"Qwen2.5-0.5B", "Qwen2.5-1.5B", "Qwen2.5-3B", "Llama-3.2-1B", "Llama-3.2-3B", "Phi-3.5-mini",
            "gemma-2-2b", "TinyLlama-1.1B", "granite-3.1-2b"}
    for m in MODELS:
        if m.instruct != (1 if m.key in plus else -1):
            raise TviError(f"{m.key}: instruct {m.instruct} differs from ruling B1")
        if not isinstance(m.n_params, int) or m.n_params <= 0:
            raise TviError(f"{m.key}: n_params {m.n_params!r}")
        if m.twin_pair and m.instruct != (1 if m.twin_role == "instruct" else -1):
            raise TviError(f"{m.key}: twin role {m.twin_role} and instruct {m.instruct} disagree")
        if m.text_dtype != _tdt(m.key, m.text_arm):
            raise TviError(f"{m.key}: text dtype {m.text_dtype!r}")
    for p_, (i, b) in TWIN_PAIRS.items():
        if BY_KEY[i].n_params != BY_KEY[b].n_params:
            raise TviError(f"twin pair {p_} differs in n_params")
    if not set(TEXT_F32) <= set(TEXT_KEYS) or not set(OPTIONAL_TEXT) <= set(TEXT_KEYS):
        raise TviError("TEXT_F32 or OPTIONAL_TEXT names a model without a text arm")
    perms = math.factorial(6) * math.factorial(4) * math.factorial(2)
    return {"models": 20, "text_models": 19, "d2_models": 4, "families": len(FAMILIES),
            "smallest_consensus_pool": smallest, "within_family_perms": perms}


def _print_table() -> None:
    print("idx key                 family     type      L   d    read text twin   d2 source          ins "
          "n_params    text dtype")
    for m in MODELS:
        tw = f"{m.twin_pair}{m.twin_role[:1]}" if m.twin_pair else "-"
        print(f"{m.index:>3} {m.key:<19} {m.family:<10} {m.model_type:<9}{m.n_layers:>3} {m.hidden:>5} "
              f"{m.read_layer:>3}  {'y' if m.text_arm else 'n'}    {tw:<5}  {'y' if m.d2 else '-'}  "
              f"{m.transport_source or '-':<16} {m.instruct:+d} {m.n_params:>11} {m.text_dtype or '-'}")


def selftest() -> int:
    print("tvi_common selftest (CPU, no model)")
    _print_table()
    t = check_tables()
    print(f"tables ok: {t}")
    w = word_sets()
    print("word sets ok: " + ", ".join(f"{s} {fw.sha(w[s])[:12]}" for s in SETS))
    c = check_words()
    print(f"words ok: exemplar map {c['exemplar_map']}, smoke words {c['smoke_words']}, collisions 0")
    for f in ("T1", "T2", "R1", "R2"):
        for blk in (BLOCKS if f[0] == "T" else ("-",)):
            txt = prefix_text(f, blk if blk != "-" else "alpha") + suffix_text(f, "carrot", "potato", "red")
            if not txt.isascii():
                raise TviError("prompt text not ASCII")
    print("prompt texts ok (ASCII, all forms)")
    wk, ap = within_kind_pairs(), all_pairs()
    if wk.shape != (528, 2) or ap.shape != (4560, 2) or within_kind_pairs(24).shape != (132, 2):
        raise TviError("cell tables have wrong shapes")
    print(f"cell tables ok: within-kind {wk.shape[0]}, all pairs {ap.shape[0]}, smoke within-kind 132")
    print("D2 layers: " + ", ".join(f"{k} {d2_layers(BY_KEY[k].n_layers)}" for k in D2_KEYS))
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "plan.md"
        fp.write_bytes(b"made-up plan\n")
        s = seed_from_prereg(fp)
        want = int(hashlib.sha256(b"made-up plan\n").hexdigest()[:16], 16)
        if s != want:
            raise TviError("seed rule mismatch")
        check_seed_accepted(s)
        draw = rng(s, SET_INDEX["N"], STRATA["d2_items"]).integers(0, 660, 3).tolist()
        print(f"seed rule ok: sha256[:16] -> {s}; rng([seed,1,3]) draws {draw}")
        try:
            assert_sealed(fp)
            raise TviError("assert_sealed passed an unsealed file")
        except TviError as e:
            if "passed an unsealed" in str(e):
                raise
            print("assert_sealed refuses an unsealed file: ok")
    fwd = HERE / "PREREG_telepathy_v1_forward_2026_12_22.md"
    if fwd.is_file():
        info = seal_line(fwd)
        print(f"seal_line accepts the sealed forward plan: line {info['line_id']}, seed {info['seed']}")
        try:
            assert_sealed(fwd)
            raise TviError("assert_sealed passed a plan without locked-files lines")
        except TviError as e:
            if "passed a plan" in str(e):
                raise
            print("assert_sealed refuses the forward plan (no locked-files table): ok")
    _selftest_seal()
    _selftest_table()
    _selftest_oom()
    _selftest_cuda_cap()
    with tempfile.TemporaryDirectory() as td:
        h1 = write_json_atomic(Path(td) / "a.json", {"x": 1})
        try:
            write_json_atomic(Path(td) / "a.json", {"x": 2})
            raise TviError("overwrite not refused")
        except TviError as e:
            if "not refused" in str(e):
                raise
        write_npz_atomic(Path(td) / "b.npz", **{"J|x": np.arange(3, dtype=np.int16)})
        write_done(td, ["a.json", "b.npz"])
        check_done(td)
        print(f"file helpers ok (atomic write, refuse overwrite, done marker) {h1[:12]}")
    print("selftest PASS")
    return 0


def _selftest_oom() -> None:
    """Ruling S1: every out-of-memory form is recognised (and so propagates); other errors are not."""
    yes = [MemoryError("x"), RuntimeError("CUDA error: out of memory"),
           RuntimeError("CUDA error: CUBLAS_STATUS_ALLOC_FAILED when calling `cublasCreate(handle)`"),
           RuntimeError("[enforce fail at alloc_cpu.cpp:114] . DefaultCPUAllocator: not enough memory: you "
                        "tried to allocate 1024 bytes.")]
    no = [RuntimeError("Error(s) in loading state_dict"), ValueError("out of memory"), OSError("no file")]
    try:
        import torch
        yes.append(torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"))
        if isinstance(getattr(torch, "OutOfMemoryError", None), type):
            yes.append(torch.OutOfMemoryError("x"))
    except ImportError:
        pass
    bad = [repr(e)[:60] for e in yes if not _is_oom(e)] + [repr(e)[:60] for e in no if _is_oom(e)]
    if bad:
        raise TviError(f"_is_oom misclassifies {bad}")
    print(f"out-of-memory recognition ok: {len(yes)} forms recognised, {len(no)} other errors not")


def _expect(fn, text: str) -> None:
    try:
        fn()
    except TviError as e:
        if text not in str(e):
            raise TviError(f"expected a refusal with {text!r}, got {e}")
        return
    raise TviError(f"expected a refusal with {text!r}, nothing was raised")


def _selftest_cuda_cap() -> None:
    mib = 1 << 20
    cases = ((7650 * mib, 8188 * mib, 3000 * mib, 7394 * mib),      # room: free minus the margin
             (7650 * mib, 8188 * mib, 7288 * mib, 7800 * mib),      # large weights: reserved plus the work floor
             (7650 * mib, 8188 * mib, 7900 * mib, 8188 * mib),      # never above the total
             (100 * mib, 8188 * mib, 0, 512 * mib))                 # a busy device: the work floor
    for free, total, reserved, want in cases:
        got = cuda_cap_bytes(free, total, reserved)
        if got != want:
            raise TviError(f"cuda_cap_bytes({free}, {total}, {reserved}) = {got}, expected {want}")
    try:
        cuda_cap_bytes(-1, 8188 * mib, 0)
        raise TviError("cuda_cap_bytes accepted a negative size")
    except TviError as e:
        if "accepted" in str(e):
            raise
    if _cuda_free_total("cpu") is not None or _apply_cuda_cap("cpu", None) is not None:
        raise TviError("the GPU memory cap must do nothing off the GPU")
    print("GPU memory cap ok: 4 sizes, a negative size refused, nothing done off the GPU")


def _selftest_seal() -> None:
    """seal_line's no-amendment rule and check_locked on a made-up work tree in a temp folder."""
    with tempfile.TemporaryDirectory() as td:
        top = Path(td)
        (top / "p").mkdir()
        plan = top / "p" / "PLAN.md"
        plan.write_bytes(b"made-up plan\n")
        sha = hashlib.sha256(b"made-up plan\n").hexdigest()
        man = top / SEALS_MANIFEST

        def lines(*objs):
            man.write_bytes(("\n".join(json.dumps(o) for o in objs) + "\n").encode("ascii"))
        base = {"id": "9", "kind": "prereg", "path": "p/PLAN.md", "commit": "c" * 40, "blob_sha256": sha,
                "amends": None, "decision": "own", "seen": None, "time": []}
        lines(base)
        if seal_line(plan)["seed"] != int(sha[:16], 16):
            raise TviError("seal_line seed")
        lines(dict(base, kind="amendment", amends="1", id="9b"))
        _expect(lambda: seal_line(plan), "sealed as an amendment")
        lines(base, dict(base, id="10", kind="amendment", path="p/OTHER.md", blob_sha256="0" * 64, amends="9"))
        _expect(lambda: seal_line(plan), "is amended by")
        lines(base, dict(base, id="10", kind="amendment", path="p/OTHER.md", blob_sha256="0" * 64,
                         amends="p/PLAN.md"))
        _expect(lambda: seal_line(plan), "is amended by")
        lines(base, dict(base, id="11", kind="withdrawn"))
        _expect(lambda: seal_line(plan), "withdrawn")
        lines(base, dict(base, id="12", kind="withdrawn", path="p/WITHDRAW.md", blob_sha256="0" * 64, amends="9"))
        _expect(lambda: seal_line(plan), "is amended by")
        lines(base, dict(base, id="13", kind="amendment", path="p/A.md", blob_sha256="0" * 64, amends="12"),
              dict(base, id="12", kind="withdrawn", path="p/W.md", blob_sha256="1" * 64, amends="9b"),
              dict(base, id="9b", kind="amendment", path="p/B.md", blob_sha256="2" * 64, amends="9"))
        _expect(lambda: seal_line(plan), "is amended by")
        lines(base, dict(base, id="14", kind="amendment", path="p/C.md", blob_sha256="0" * 64, amends="15"),
              dict(base, id="15", kind="prereg", path="p/OTHER.md", blob_sha256="1" * 64))
        if seal_line(plan)["line_id"] != "9":
            raise TviError("seal_line refused a plan whose neighbour, not the plan, is amended")
        lines(dict(base, blob_sha256="1" * 64))
        _expect(lambda: seal_line(plan), "not sealed")
        # locked files against a made-up folder
        here = top / "code"
        here.mkdir()
        shas = {}
        for f in PLAN_LOCKED:
            (here / f).write_bytes(f"made-up {f}\n".encode("ascii"))
            shas[f] = sha256_file(here / f)
        text = "Locked files:\n" + "".join(f"- `{f}` `{h}`\n" for f, h in shas.items()) + "word J " + "a" * 64
        got = check_locked(text, here)
        if got != shas:
            raise TviError("check_locked did not return the plan's lines")
        _expect(lambda: check_locked(text.replace(f"- `tvi_score.py` `{shas['tvi_score.py']}`\n", ""), here),
                "no locked-files line")
        (here / "tvi_stats.py").write_bytes(b"changed\n")
        _expect(lambda: check_locked(text, here), "tvi_stats.py: sha256 differs")
        (here / "tvi_stats.py").write_bytes(b"made-up tvi_stats.py\n")
        _expect(lambda: check_locked(text + f"\nstranger.py {'b' * 64}\n", here), "not a file this code locks")
        mp = here / "reps_clean.npz"
        mp.rename(here / "reps_clean.npz.away")
        _expect(lambda: check_locked(text, here), "reps_clean.npz: missing on disk")
        (here / "reps_clean.npz.away").rename(mp)
        for f in ("tvi_gpre.json", "fresh_words.py", "run_forward.py", "telepathy_lib.py", "telepathy_landmarks.py",
                  "dictionaries_forward.npz", "reps_fresh.npz", "extract_fresh_meta.json"):
            if f not in PLAN_LOCKED or f not in got:
                raise TviError(f"{f} is not a plan-locked file (rulings S3, G-d)")
        _expect(lambda: check_locked(text + f"\ntvi_common.py {'b' * 64}\n", here), "listed twice")
    print("seal rules ok: amendment line, amended plan, withdrawn (same path, other path naming the plan), "
          "amendment chains and unsealed refused; an unrelated amendment passes; locked-files table "
          f"checked (missing line, changed file, unknown name, missing file, duplicate); {len(PLAN_LOCKED)} "
          f"plan-locked files, the lab files of the sealed paths and tvi_gpre.json among them")


def made_up_sealed_table(text_keys=None) -> dict:
    """A well-formed sealed table with made-up hashes and label ids (selftests only; never a real table)."""
    tk = set(TEXT_KEYS if text_keys is None else text_keys)
    rows = {}
    for m in MODELS:
        h = hashlib.sha256(m.key.encode("ascii")).hexdigest()
        text = m.text_arm and m.key in tk
        wsha = {LAYERS_DTYPE: h}
        if text:
            wsha[m.text_dtype] = hashlib.sha256((m.key + m.text_dtype).encode("ascii")).hexdigest()
        rules = {f: {"form": f, "mode": "joined", "space_id": None,
                     "label_ids": [10, 11] if f[0] == "T" else list(range(20, 27)),
                     "labels": list(TRIPLET_LABELS if f[0] == "T" else RATING_LABELS)}
                 for f in ("T1", "T2", "R1", "R2")}
        rows[m.key] = {"key": m.key, "repo": m.repo, "text_arm": text, "text_dtype": m.text_dtype if text else None,
                       "layers_dtype": LAYERS_DTYPE, "text_batch": 16 if text else None,
                       "uncached": (m.key in UNCACHED_TEXT or m.key in OPTIONAL_TEXT) if text else None,
                       "loader": {dt: {"loader": "lean", "reason": None} for dt in wsha},
                       "weights_sha256": wsha,
                       "config_sha256": hashlib.sha256((m.key + "cfg").encode("ascii")).hexdigest(),
                       "snapshot": "made-up-snapshot", "tokenizer_sha256": h,
                       "label_rules": rules if (text or m.d2) else None,
                       "label_ids": {f: r["label_ids"] for f, r in rules.items()} if (text or m.d2) else None,
                       "pilot_text": None, "steer": ({"batch": 8, "cut": [], "dtype": STEER_DTYPE} if m.d2 else None)}
    return {"version": SEALED_TABLE_VERSION, "made_up_words_only": True, "cut": [], "models": rows}


def _selftest_table() -> None:
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / SEALED_TABLE_NAME
        for tk, n in ((None, 19), ([k for k in TEXT_KEYS if k != "Phi-3.5-mini"], 18)):
            t = made_up_sealed_table(tk)
            write_json_atomic(fp, t, overwrite=True)
            got = load_sealed_table(fp)
            if len(sealed_text_keys(got)) != n:
                raise TviError("sealed_text_keys count")
        t = made_up_sealed_table([k for k in TEXT_KEYS if k != "gpt2"])
        write_json_atomic(fp, t, overwrite=True)
        _expect(lambda: load_sealed_table(fp), "lost its text arm")
        t = made_up_sealed_table()
        t["models"]["gpt2"]["text_dtype"] = "float16"
        write_json_atomic(fp, t, overwrite=True)
        _expect(lambda: load_sealed_table(fp), "text dtype float16 differs")
        t = made_up_sealed_table()
        t["models"]["mamba-790m"]["text_arm"] = True
        write_json_atomic(fp, t, overwrite=True)
        _expect(lambda: load_sealed_table(fp), "no text arm in the model table")
        # the reader is the run-time gate: cut, uncached, steer cut and label forms (adv2G-3)
        def edited(fn, want):
            tt = made_up_sealed_table()
            fn(tt)
            write_json_atomic(fp, tt, overwrite=True)
            _expect(lambda: load_sealed_table(fp), want)
        edited(lambda tt: tt["models"]["gemma-2-2b"].update(uncached=False), "must run its text arm uncached")
        edited(lambda tt: tt["models"]["Phi-3.5-mini"].update(uncached=False), "must run its text arm uncached")
        edited(lambda tt: tt.update(cut=list(CUT_ORDER[:4])) or
               [tt["models"][k]["steer"].update(cut=list(CUT_ORDER[:2])) for k in D2_KEYS], "keeps its text arm")
        edited(lambda tt: tt.update(cut=["text:gpt2"]) or tt["models"]["gpt2"].update(text_arm=False),
               "not a prefix of the cut order")
        edited(lambda tt: tt.update(cut="d2:random"), "not a prefix of the cut order")
        edited(lambda tt: [tt["models"][k]["steer"].update(cut=["d2:layer_0.85"]) for k in D2_KEYS],
               "differs from the table cut")
        edited(lambda tt: tt.update(cut=list(CUT_ORDER[:2])), "differs from the table cut")
        edited(lambda tt: tt["models"]["Qwen2.5-0.5B"].update(label_rules={}), "label rules or label ids")
        edited(lambda tt: tt["models"]["Qwen2.5-0.5B"]["label_ids"].update(T2=[10, 12]), "label rules or label ids")
        # rulings S1, S2: loader per dtype and config_sha256 in every row
        edited(lambda tt: tt["models"]["gpt2"].update(config_sha256="x"), "config_sha256 malformed")
        edited(lambda tt: tt["models"]["gpt2"].pop("config_sha256"), "lacks ['config_sha256']")
        edited(lambda tt: tt["models"]["gpt2"]["loader"].pop("float32"), "loader is not lean or standard")
        edited(lambda tt: tt["models"]["gpt2"]["loader"].update(float32={"loader": "fallback"}),
               "loader is not lean or standard")
        # ruling S6: read once, the bytes hashed, compared with the plan line and parsed
        tt = made_up_sealed_table()
        sha6 = write_json_atomic(fp, tt, overwrite=True)
        if load_sealed_table(fp, expect_sha256=sha6)["_sha256"] != sha6:
            raise TviError("load_sealed_table _sha256 is not the sha256 of the bytes it parsed")
        _expect(lambda: load_sealed_table(fp, expect_sha256="0" * 64), "differs from the plan's line")
        tt = made_up_sealed_table([k for k in TEXT_KEYS if k not in ("Phi-3.5-mini", "gemma-2-2b", "gpt2")])
        tt["cut"] = list(CUT_ORDER[:5])
        for k in D2_KEYS:
            tt["models"][k]["steer"]["cut"] = list(CUT_ORDER[:2])
        write_json_atomic(fp, tt, overwrite=True)
        if len(sealed_text_keys(load_sealed_table(fp))) != 16:
            raise TviError("a consistent cut of five did not load with 16 text models")
        row = made_up_sealed_table()["models"]["gpt2"]
        if sealed_value("batch", None, 16) != 16 or sealed_value("batch", 16, 16) != 16:
            raise TviError("sealed_value")
        _expect(lambda: sealed_value("batch", 32, 16), "--batch 32 differs")
        check_sealed_tokenizer(row, {"tokenizer_sha256": row["tokenizer_sha256"], "revision": "made-up-snapshot"})
        _expect(lambda: check_sealed_tokenizer(row, {"tokenizer_sha256": "0" * 64, "revision": "made-up-snapshot"}),
                "tokenizer files sha256 differs")
        _expect(lambda: check_sealed_tokenizer(row, {"tokenizer_sha256": row["tokenizer_sha256"], "revision": "x"}),
                "snapshot x differs")
        good = {f: dict(r) for f, r in row["label_rules"].items()}
        check_sealed_label_rules(row, good)
        bad = dict(good, T1=dict(good["T1"], label_ids=[10, 12]))
        _expect(lambda: check_sealed_label_rules(row, bad), "label rule of T1 differs")
        check_sealed_weights(row, "float32", row["weights_sha256"]["float32"])
        _expect(lambda: check_sealed_weights(row, "float32", "f" * 64), "weights_sha256 (float32)")
        _expect(lambda: check_sealed_weights(row, "bfloat16", "f" * 64), "weights_sha256 (bfloat16)")
        facts = {"loader": "lean", "config_sha256": row["config_sha256"]}
        check_sealed_model(row, "float32", facts, row["weights_sha256"]["float32"])
        _expect(lambda: check_sealed_model(row, "float32", dict(facts, loader="standard"),
                                           row["weights_sha256"]["float32"]), "loaded with the standard loader")
        _expect(lambda: check_sealed_model(row, "float32", dict(facts, config_sha256="0" * 64),
                                           row["weights_sha256"]["float32"]), "config.json sha256 differs")
        _expect(lambda: check_sealed_model(row, "bfloat16", facts, "f" * 64), "names no loader for dtype bfloat16")
    print("sealed table ok: 19 and 18 text models load; a lost text arm, a wrong text dtype and mamba with a "
          "text arm are refused; a cut off the cut order, a cut text model keeping its arm, a steer cut unlike the "
          "table's, gemma or Phi cached, missing label forms refused; a consistent cut loads; flag, tokenizer, "
          "label-rule and weights comparisons refuse differences; S1/S2: a malformed or missing config_sha256 "
          "and a loader not lean or standard per weights dtype refused, a loader or config differing from the "
          "row refused after the load; S6: _sha256 is the hash of the parsed bytes, a plan-line mismatch "
          "refused")


def leancheck() -> int:
    """lean_load on the CPU against the standard loader on a tiny random-weight model written as safetensors
    in a temp folder (no weights of any real model read): same weights_sha256, same logits; then a float16
    lean load against a float16 standard load; then refusals (a missing shard, a class keeping float32)."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    torch.manual_seed(0)
    print("tvi_common leancheck (CPU, tiny random-weight models written to a temp folder)")
    cfgs = {"llama": dict(vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                          intermediate_size=64, max_position_embeddings=64, num_key_value_heads=2,
                          tie_word_embeddings=False),
            "gpt2": dict(vocab_size=128, n_embd=32, n_layer=2, n_head=4, n_positions=64),
            "qwen2": dict(vocab_size=128, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                          intermediate_size=64, max_position_embeddings=64, num_key_value_heads=2,
                          tie_word_embeddings=True)}
    ids = torch.randint(3, 128, (2, 9))
    with tempfile.TemporaryDirectory() as td:
        for mt, kw in cfgs.items():
            d = Path(td) / mt
            src = AutoModelForCausalLM.from_config(AutoConfig.for_model(mt, **kw)).eval()
            src.save_pretrained(d, safe_serialization=True)
            if weight_files(str(d)) != [os.path.join(str(d), "model.safetensors")]:
                raise TviError(f"{mt}: weight_files did not find model.safetensors")
            n, hdr, size = read_header(weight_files(str(d))[0])
            for dt in ("float32", "float16"):
                lean, info = lean_load(str(d), "cpu", dt)
                std = AutoModelForCausalLM.from_pretrained(str(d), torch_dtype=getattr(torch, dt),
                                                           low_cpu_mem_usage=True, device_map={"": "cpu"},
                                                           use_safetensors=True).eval()
                lean.eval()
                h1, h2 = weights_sha256(lean), weights_sha256(std)
                if h1 != h2:
                    raise TviError(f"{mt} {dt}: lean weights_sha256 {h1[:12]} differs from standard {h2[:12]}")
                bl = [k for k, _ in lean.named_buffers()]
                bs = [k for k, _ in std.named_buffers()]
                if sorted(bl) != sorted(bs):
                    raise TviError(f"{mt} {dt}: buffers differ")
                diff = None
                if dt == "float32":
                    with torch.no_grad():
                        a = lean(input_ids=ids).logits[:, -1]
                        b = std(input_ids=ids).logits[:, -1]
                    diff = float((a - b).abs().max())
                    if diff != 0.0:
                        raise TviError(f"{mt}: lean and standard logits differ by {diff}")
                print(f"{mt} {dt}: {info['class']}, {info['n_file_tensors']} file tensors, header {n} bytes, "
                      f"weights_sha256 equal ({h1[:12]}), logits diff {diff}  ok")
                del lean, std
        # refusals
        d = Path(td) / "sharded"
        d.mkdir()
        (d / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "part-1.safetensors"}}),
                                                       encoding="ascii")
        try:
            lean_load(str(d), "cpu", "float32")
            raise TviError("a missing shard was not refused")
        except LeanRefused as e:
            if "missing" not in str(e):
                raise TviError(f"wrong refusal {e}")
        try:
            lean_load(str(Path(td) / "nothing"), "cpu", "float32")
            raise TviError("an empty folder was not refused")
        except LeanRefused:
            pass
        dm = Path(td) / "mamba"
        mcfg = AutoConfig.for_model("mamba", vocab_size=128, hidden_size=32, num_hidden_layers=2, state_size=4,
                                    expand=2, conv_kernel=4)
        AutoModelForCausalLM.from_config(mcfg).save_pretrained(dm, safe_serialization=True)
        try:
            lean_load(str(dm), "cpu", "float16")
            print("mamba float16: lean load accepted (this transformers version keeps no float32 module)")
        except LeanRefused as e:
            print(f"mamba float16: refused as on the GPU check ({str(e)[:90]})")
    print("refusals ok: missing shard, empty folder")
    # load_model's branch: lean when asked, the standard loader on the CPU rule and on a refusal
    global snapshot_path
    saved = snapshot_path
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "llama"
        AutoModelForCausalLM.from_config(AutoConfig.for_model("llama", **cfgs["llama"])).save_pretrained(
            d, safe_serialization=True)
        dm = Path(td) / "mamba"
        AutoModelForCausalLM.from_config(mcfg).save_pretrained(dm, safe_serialization=True)
        try:
            snapshot_path = lambda repo: str(dm if "mamba" in repo else d)  # noqa: E731
            m1, f1 = load_model("made-up/llama", "cpu", "float32", _try_lean=True)
            m2, f2 = load_model("made-up/llama", "cpu", "float32")
            if (f1["loader"], f1["loader_reason"], f2["loader"], f2["loader_reason"]) != \
                    ("lean", None, "standard", "cpu device") or weights_sha256(m1) != weights_sha256(m2):
                raise TviError(f"load_model branch facts wrong: {f1['loader']} {f2['loader']}")
            h_before = weights_sha256(m2)
            with torch.no_grad():
                next(m2.parameters()).view(-1)[0] += 1e-3
            if weights_sha256(m2) == h_before:
                raise TviError("weights_sha256 did not change when one weight changed")
            m3, f3 = load_model("made-up/mamba", "cpu", "float16", _try_lean=True)
            if f3["loader"] != "standard" or not str(f3["loader_reason"]).startswith("lean refused"):
                raise TviError(f"mamba fallback facts wrong: {f3['loader']} {f3['loader_reason']}")
            m4, _ = load_model("made-up/mamba", "cpu", "float16")
            if weights_sha256(m3) != weights_sha256(m4):
                raise TviError("mamba fallback weights differ from the standard load")
            # ruling S1: an exception inside lean_load that is not a stated refusal propagates
            _s1_propagation(d)
            # rulings S1, S2: sealed loads use only the table's loader, and config.json is checked before
            _s1_sealed_loads(d, dm, f1, f3)
        finally:
            snapshot_path = saved
    print("load_model ok: lean when tried (same weights_sha256 as the standard load), standard on the CPU rule, "
          "standard after a lean refusal (mamba float16) with the reason recorded; S1: other exceptions inside "
          "lean_load propagate (no fallback); sealed loads take the table's loader, a lean refusal or a loader "
          "or config differing from the table stops before any forward pass")
    print("leancheck PASS")
    return 0


def _s1_propagation(d) -> None:
    """Ruling S1 on the CPU: a made-up MemoryError and RuntimeError inside lean_load (not stated refusals)
    reach the caller of lean_load and of load_model; neither becomes LeanRefused or a standard-loader load."""
    global read_header
    saved_rh = read_header
    for exc in (MemoryError, RuntimeError):
        def boom(fn, exc=exc):
            raise exc("made-up failure inside lean_load (check)")
        read_header = boom
        try:
            for call in (lambda: lean_load(str(d), "cpu", "float32"),
                         lambda: load_model("made-up/llama", "cpu", "float32", _try_lean=True)):
                try:
                    call()
                except LeanRefused:
                    raise TviError(f"S1: a {exc.__name__} inside lean_load became LeanRefused")
                except exc as e:
                    if "made-up failure" not in str(e):
                        raise
                else:
                    raise TviError(f"S1: a {exc.__name__} inside lean_load did not propagate")
        finally:
            read_header = saved_rh
    print("S1 ok: a MemoryError and a RuntimeError inside lean_load propagate through lean_load and load_model")


def _s1_sealed_loads(d, dm, f_lean: dict, f_mamba: dict) -> None:
    """Rulings S1, S2 on the CPU: sealed rows name the loader per dtype; config.json is compared before any
    weight is read."""
    global lean_load
    csha = config_sha256(d)
    ref = {dt: weights_sha256(load_model("made-up/llama", "cpu", dt)[0]) for dt in ("float32", "float16")}
    row = {"key": "made-up-llama", "config_sha256": csha, "weights_sha256": ref,
           "loader": {"float32": {"loader": "lean"}, "float16": {"loader": "standard"}}}
    m, f = load_model("made-up/llama", "cpu", "float32", sealed_row=row)
    if f["loader"] != "lean" or f["config_sha256"] != csha or f_lean.get("config_sha256") != csha:
        raise TviError(f"sealed lean load facts wrong: {f['loader']}")
    check_sealed_model(row, "float32", f, weights_sha256(m))
    m, f = load_model("made-up/llama", "cpu", "float16", sealed_row=row)
    if f["loader"] != "standard" or f["loader_reason"] != "sealed table":
        raise TviError(f"sealed standard load facts wrong: {f['loader']} {f['loader_reason']}")
    check_sealed_model(row, "float16", f, weights_sha256(m))
    try:
        check_sealed_model(dict(row, loader={"float16": {"loader": "lean"}}), "float16", f, weights_sha256(m))
        raise TviError("S1: a loader unlike the table's passed check_sealed_model")
    except TviError as e:
        if "loaded with the standard loader" not in str(e):
            raise
    saved_ll = lean_load
    calls = []

    def spy(*a, **k):
        calls.append(1)
        return saved_ll(*a, **k)
    lean_load = spy
    try:
        try:
            load_model("made-up/llama", "cpu", "float32", sealed_row=dict(row, config_sha256="0" * 64))
            raise TviError("S2: a config.json unlike the table's was loaded")
        except TviError as e:
            if "config.json sha256" not in str(e):
                raise
        if calls:
            raise TviError("S2: weights were read before the config.json check")
    finally:
        lean_load = saved_ll
    if f_mamba["loader"] == "standard":
        mrow = {"key": "made-up-mamba", "config_sha256": config_sha256(dm), "loader": {"float16": {"loader": "lean"}}}
        try:
            load_model("made-up/mamba", "cpu", "float16", sealed_row=mrow)
            raise TviError("S1: a sealed lean row fell back to the standard loader")
        except TviError as e:
            if "names the lean loader" not in str(e):
                raise
        print("S1 ok: a sealed row naming lean stops on a lean refusal (mamba float16), no fallback")
    print("S1/S2 ok: sealed rows choose the loader per dtype; config.json checked before any weight is read")


def tokcheck(repos) -> int:
    for r in repos:
        tok, f = load_tokenizer(r)
        ids = tok("Answer: A").input_ids
        print(f"{r}: {f['tokenizer_class']} adds_bos {f['adds_bos']} pad {f['pad_id'] is not None} "
              f"'Answer: A' -> {tok.convert_ids_to_tokens(ids)}")
    return 0


def archcheck() -> int:
    """Tiny random-weight networks of every model type (no weights read): blocks, the hidden-index offset
    against forward hooks, and last_logits against the causal-LM logits."""
    import torch
    from transformers import AutoModelForCausalLM, AutoConfig
    torch.manual_seed(0)
    common = dict(vocab_size=128, hidden_size=32, num_hidden_layers=3, num_attention_heads=4,
                  intermediate_size=64, max_position_embeddings=64)
    cfgs = {
        "gpt2": dict(vocab_size=128, n_embd=32, n_layer=3, n_head=4, n_positions=64),
        "gpt_neox": dict(common, rotary_pct=0.25),
        "llama": dict(common, num_key_value_heads=2),
        "qwen2": dict(common, num_key_value_heads=2),
        "phi3": dict(common, num_key_value_heads=4, pad_token_id=0, bos_token_id=1, eos_token_id=2),
        "gemma2": dict(common, num_key_value_heads=2, head_dim=8, sliding_window=16),
        "granite": dict(common, num_key_value_heads=2, logits_scaling=4.0),
        "olmo2": dict(common, num_key_value_heads=2),
        "mamba": dict(vocab_size=128, hidden_size=32, num_hidden_layers=3, state_size=4, expand=2,
                      conv_kernel=4),
    }
    ids = torch.randint(3, 128, (2, 7))
    for mt, kw in cfgs.items():
        cfg = AutoConfig.for_model(mt, **kw)
        mdl = AutoModelForCausalLM.from_config(cfg).eval()
        L = int(cfg.num_hidden_layers)
        blocks = block_list(mdl)
        got = {}
        hooks = [b.register_forward_hook(lambda mod, inp, out, i=i: got.__setitem__(
            i, (out[0] if isinstance(out, tuple) else out).detach().clone())) for i, b in enumerate(blocks)]
        with torch.no_grad():
            full = mdl(input_ids=ids, output_hidden_states=True, use_cache=False)
            nh = final_norm_and_head(mdl)
            base_out = nh["base"](input_ids=ids, use_cache=False)
            lg = last_logits(nh, base_out.last_hidden_state[:, -1])
        for h in hooks:
            h.remove()
        hs = full.hidden_states
        off = hidden_offset(mt)
        if len(hs) != L + 1:
            raise TviError(f"{mt}: {len(hs)} hidden states, expected {L + 1}")
        for l in range(1, L):
            if not torch.allclose(hs[l], got[l - off], atol=1e-6):
                raise TviError(f"{mt}: hidden_states[{l}] is not block {l - off}'s output")
            if block_for_hidden_index(mdl, l) is not blocks[l - off]:
                raise TviError(f"{mt}: block_for_hidden_index wrong at {l}")
        diff = float((lg - full.logits[:, -1].float()).abs().max())
        if diff > 1e-5:
            raise TviError(f"{mt}: last_logits differs from causal-LM logits by {diff}")
        print(f"{mt}: {L} blocks, offset {off}, hidden states {len(hs)}, last_logits diff {diff:.1e}  ok")
    print("archcheck PASS")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="tvi_common: shared table and helpers")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--tokcheck", nargs="+", default=None, metavar="REPO")
    ap.add_argument("--archcheck", action="store_true")
    ap.add_argument("--leancheck", action="store_true")
    a = ap.parse_args()
    if not (a.selftest or a.tokcheck or a.archcheck or a.leancheck):
        ap.error("give --selftest, --tokcheck, --archcheck or --leancheck")
    try:
        if a.selftest:
            selftest()
        if a.archcheck:
            archcheck()
        if a.leancheck:
            leancheck()
        if a.tokcheck:
            tokcheck(a.tokcheck)
    except TviError as e:
        print(f"FAIL: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
