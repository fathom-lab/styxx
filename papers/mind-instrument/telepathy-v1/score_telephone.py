"""Scores the telephone game with the plan's amendment, which names one number by the place where it is.

    python papers/mind-instrument/telepathy-v1/score_telephone.py

Everything is `run_telephone.py`'s own `score`, unmodified. The one difference is the file that the table is read from. The receipt says so.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent.parent.parent))

import run_telephone as rp           # noqa: E402

AMENDMENT = HERE / "PREREG_telepathy_v1_telephone_amended_2026_12_28.md"
RECEIPT = HERE / "receipt_telephone.json"


def main():
    t0 = time.time()
    if not AMENDMENT.exists() or RECEIPT.exists():
        print("score_telephone.py: there is no amendment yet, or there is a receipt already", file=sys.stderr)
        return 2
    z = {k: v for k, v in np.load(rp.LISTENERS).items()}
    about = json.loads(str(z.pop("about")))
    code = rp.score(z, about, argparse.Namespace(out=None, listeners=str(rp.LISTENERS)), t0, prereg=AMENDMENT)
    if code == 0:
        rec = json.loads(RECEIPT.read_text(encoding="utf-8"))
        rec["amended_by"] = AMENDMENT.relative_to(rp.REPO).as_posix()
        RECEIPT.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    sys.exit(main())
