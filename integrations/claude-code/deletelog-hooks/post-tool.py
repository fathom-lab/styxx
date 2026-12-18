#!/usr/bin/env python3
"""PostToolUse entry for the delete record (see README.md in this directory).

Loads ``styxx/deletelog.py`` by file path under a private module name, so ``styxx/__init__.py``
and its eager imports never run on this path, which fires once per tool call. Takes no listing:
notes a file the call printed whole with ``cat`` (path and SHA-256 only); exits zero on every input, because a hook that blocks the
agent is a gate without a measured precision.
"""
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODULE = HERE.parent.parent.parent / "styxx" / "deletelog.py"


def load():
    spec = importlib.util.spec_from_file_location("_styxx_deletelog", str(MODULE))
    module = importlib.util.module_from_spec(spec)
    sys.modules["_styxx_deletelog"] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    try:
        load().main(["post-tool"] + sys.argv[1:])
    except BaseException as exc:                                        # never block the agent
        try:
            sys.stderr.write("deletelog post-tool: %s: %s\n" % (type(exc).__name__, exc))
        except Exception:
            pass
    sys.exit(0)
