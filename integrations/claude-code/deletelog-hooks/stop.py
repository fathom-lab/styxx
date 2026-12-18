#!/usr/bin/env python3
"""Stop entry for the delete record (see README.md in this directory).

Takes the turn's last listing, folds the session into ``<dir>/<session_id>.deletelog.json`` and
sets the turn against the agent's final message in ``<dir>/<session_id>.deletelog.report.json``.
This is the one place the pair imports ``styxx`` (for the canonical digest), once per turn.
Prints nothing on stdout (Stop's stdout is parsed for a decision); one summary line goes to
stderr. Exits zero on every input.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    try:
        from styxx import deletelog
        deletelog.main(["stop"] + sys.argv[1:])
    except BaseException as exc:                                        # never block stopping
        try:
            sys.stderr.write("deletelog stop: %s: %s\n" % (type(exc).__name__, exc))
        except Exception:
            pass
    sys.exit(0)
