"""TELEPATHY v1, the forward test: the two word sets no model has been read on in this protocol.

Two sets of 96 anchor words and 96 probe words, fixed before any of them was put through a model:

- NEW KINDS (`new_kinds()`): 16 hand-written categories of 12 common words, none of June's 16 categories,
  no word of June's 192 and no word of the August bank (`papers/disjoint-worlds/run_g0clear._BANK`).
  Which 8 categories are anchors and which 8 are probes is a seeded draw, not a choice.
- DRAWN (`drawn()`): 192 words drawn by seed from the lab's recorded pool of 5199 eligible words
  (`papers/disjoint-worlds/concept_pool.json`: one corpus, eight stated filters, no part-of-speech filter),
  after removing June's words, the August bank, that pool's own 462-word battery and the NEW KINDS words.
  No categories: the first 96 drawn are anchors, the next 96 probes. `DRAWN` below is the literal result;
  `derive_drawn()` builds it again from the pool file and a test holds the two equal.

numpy only. No model is touched here.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent.parent
POOL = REPO / "papers" / "disjoint-worlds" / "concept_pool.json"
AUGUST = REPO / "papers" / "disjoint-worlds" / "run_g0clear.py"
SEED = 20261225
N_ANCHOR = N_PROBE = 96

KINDS = {
    "insect": ["mosquito", "cricket", "grasshopper", "dragonfly", "ladybug", "termite", "hornet", "flea",
               "cockroach", "locust", "firefly", "caterpillar"],
    "relative": ["mother", "father", "sister", "brother", "uncle", "aunt", "cousin", "grandmother",
                 "grandfather", "nephew", "niece", "daughter"],
    "subject": ["physics", "chemistry", "biology", "geometry", "algebra", "history", "geography",
                "astronomy", "economics", "philosophy", "grammar", "anatomy"],
    "shape": ["circle", "square", "triangle", "rectangle", "oval", "cube", "sphere", "cone", "cylinder",
              "pyramid", "hexagon", "spiral"],
    "time": ["second", "minute", "hour", "day", "week", "month", "year", "decade", "century", "morning",
             "evening", "midnight"],
    "gem": ["ruby", "emerald", "sapphire", "pearl", "opal", "quartz", "jade", "amber", "topaz", "garnet",
            "turquoise", "onyx"],
    "dish": ["muffin", "bagel", "pancake", "waffle", "biscuit", "pretzel", "donut", "croissant", "sandwich",
             "burger", "noodle", "omelet"],
    "fabric": ["cotton", "wool", "silk", "linen", "velvet", "denim", "leather", "nylon", "satin", "lace",
               "fleece", "canvas"],
    "room": ["kitchen", "bedroom", "bathroom", "attic", "basement", "hallway", "closet", "pantry",
             "balcony", "cellar", "lobby", "nursery"],
    "sea animal": ["salmon", "tuna", "trout", "cod", "eel", "squid", "jellyfish", "starfish", "seahorse",
                   "oyster", "clam", "herring"],
    "bird": ["falcon", "ostrich", "flamingo", "pelican", "seagull", "raven", "vulture", "stork", "heron",
             "woodpecker", "hummingbird", "canary"],
    "landform": ["canyon", "glacier", "volcano", "meadow", "swamp", "lagoon", "plateau", "peninsula",
                 "waterfall", "prairie", "tundra", "reef"],
    "metal": ["zinc", "tin", "lead", "nickel", "aluminum", "platinum", "titanium", "mercury", "cobalt",
              "chromium", "tungsten", "brass"],
    "spice": ["cinnamon", "ginger", "basil", "oregano", "thyme", "parsley", "mint", "vanilla", "nutmeg",
              "paprika", "saffron", "cumin"],
    "stationery": ["pen", "pencil", "paper", "notebook", "eraser", "ruler", "stapler", "envelope", "folder",
                   "marker", "crayon", "calendar"],
    "device": ["computer", "phone", "radio", "television", "camera", "printer", "keyboard", "monitor",
               "speaker", "microphone", "laptop", "tablet"],
}

DRAWN = [
    # anchors
    "scrap", "colleague", "phenomenon", "diagnosed", "concert", "submit", "asylum", "safe", "smell", "slip",
    "borough", "drought", "uncomfortable", "tobacco", "comeback", "tough", "try", "harsh", "disguise",
    "notice", "earn", "inmates", "preferring", "player", "remake", "combine", "intact", "travelers", "case",
    "probability", "lent", "regulation", "und", "magical", "accidental", "technology", "controversial",
    "alter", "settlement", "complement", "consciousness", "deployment", "attack", "committees",
    "predecessor", "taxation", "bout", "fuel", "eclipse", "mass", "embedded", "balloon", "width", "moons",
    "minimal", "recipes", "felt", "backdrop", "coordinate", "exchange", "genuine", "airports", "option",
    "property", "acceptance", "upright", "anxiety", "role", "retain", "migration", "prosecutor", "nerve",
    "cosmic", "curious", "disturbance", "demon", "lifelong", "infinite", "owed", "legal", "distinct",
    "flexible", "won", "offset", "gone", "trauma", "unions", "swing", "prohibition", "box", "altitude",
    "promotion", "forgotten", "absorption", "afraid", "recruit",
    # probes
    "neighbor", "maturity", "display", "equality", "strike", "paranormal", "district", "tribal", "movie",
    "filled", "cross", "funk", "ideal", "orbital", "rare", "worker", "inland", "protein", "fuck",
    "simplicity", "patron", "plus", "firearms", "poetic", "excitement", "optional", "dose", "ing",
    "previous", "specimen", "high", "hiatus", "judgment", "percussion", "downstream", "inaugural", "mast",
    "intermediate", "attain", "divers", "bishops", "environmental", "pulp", "country", "poll", "milestone",
    "light", "passage", "setting", "crack", "banner", "bright", "childhood", "constant", "confessed",
    "filter", "lasting", "marks", "equivalent", "betrayal", "huge", "lung", "manage", "inappropriate",
    "upheld", "sulfur", "depression", "comedian", "servant", "married", "direct", "tendency", "shell",
    "compound", "hole", "tournament", "quarter", "memorable", "invested", "offence", "pillar", "diagnosis",
    "taxa", "bills", "forbidden", "poor", "pending", "material", "stint", "screenplay", "excessive", "limb",
    "operational", "ferry", "interpretation", "coalition",
]


def june_words() -> list:
    """June's 96 anchors (styxx.mind.BATTERY) and 96 probes, in stored order."""
    import sys
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import extract_reps_clean as ext
    return ext.words()


def august_bank() -> list:
    """The August bank's words, read from the source text of run_g0clear.py (importing it needs torch)."""
    src = AUGUST.read_text(encoding="utf-8")
    m = re.search(r'_BANK = """(.*?)"""', src, re.S)
    if not m:
        raise ValueError("fresh_words.py: _BANK not found in run_g0clear.py")
    return m.group(1).split()


def new_kinds() -> tuple:
    """(192 words: 96 anchors then 96 probes, the 8 anchor kinds, the 8 probe kinds)."""
    names = list(KINDS)
    order = np.random.default_rng([SEED, 1]).permutation(len(names))
    a_kinds = [names[i] for i in order[:8]]
    p_kinds = [names[i] for i in order[8:]]
    words = [w for k in a_kinds for w in KINDS[k]] + [w for k in p_kinds for w in KINDS[k]]
    return words, a_kinds, p_kinds


def derive_drawn() -> list:
    """The DRAWN set, built again from the recorded pool."""
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    out = set(june_words()) | set(august_bank()) | set(pool["battery"]["words"])
    out |= {w for ws in KINDS.values() for w in ws}
    frame = sorted(w for w in pool["eligible"]["words"] if w not in out)
    idx = np.random.default_rng([SEED, 2]).permutation(len(frame))[:N_ANCHOR + N_PROBE]
    return [frame[i] for i in idx]


def drawn() -> list:
    return list(DRAWN)


def sha(words) -> str:
    return hashlib.sha256("\n".join(words).encode("utf-8")).hexdigest()


def word_sets() -> dict:
    """The three word sets of the forward test, each 96 anchors then 96 probes."""
    return {"J": june_words(), "N": new_kinds()[0], "R": drawn()}
