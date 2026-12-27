"""The Crossing's own tests are in JavaScript (crossing/tests). This runs them where Node is new enough."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _node():
    node = shutil.which("node")
    if not node:
        pytest.skip("node is not installed")
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout
    found = re.match(r"v(\d+)", version)
    if not found or int(found.group(1)) < 20:
        pytest.skip(f"node 20 or later is needed, this is {version.strip()}")
    return node


def test_the_crossing():
    run = subprocess.run([_node(), "--test", str(ROOT / "crossing" / "tests" / "crossing.test.js")], capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert run.returncode == 0, run.stdout[-6000:] + run.stderr[-2000:]
