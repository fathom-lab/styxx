"""Guards for the CI Python matrix (3.9-3.14), Node 24.13.0 pin, and pyproject classifiers.

The PATH-2a differential suite pins Unicode behavior against CPython 3.9-3.14
(Unicode 13.0.0-16.0.0) and Node 24.13.0 (Unicode major 16). These tests keep
`.github/workflows/test.yml` and `pyproject.toml` aligned with those pins and
verify the Node Unicode guard step directly.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "test.yml"
PYPROJECT = ROOT / "pyproject.toml"
EXPECTED_PYTHONS = ["3.9", "3.10", "3.11", "3.12", "3.13", "3.14"]
EXPECTED_NODE = "24.13.0"


def _strip_quotes(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def _parse_workflow_fallback(text: str) -> dict:
    """Minimal parser for `.github/workflows/test.yml` when PyYAML is absent."""
    lines = text.splitlines()
    jobs_idx = next(i for i, line in enumerate(lines) if line == "jobs:")
    jobs: dict = {}
    i = jobs_idx + 1
    while i < len(lines):
        line = lines[i]
        m_job = re.match(r"^  ([A-Za-z0-9_-]+):\s*$", line)
        if not m_job:
            i += 1
            continue
        job_name = m_job.group(1)
        i += 1
        job_lines: list[str] = []
        while i < len(lines) and not re.match(r"^  [A-Za-z0-9_-]+:\s*$", lines[i]):
            job_lines.append(lines[i])
            i += 1

        job: dict = {"steps": []}
        j = 0
        while j < len(job_lines):
            jl = job_lines[j]
            m_runs = re.match(r"^    runs-on:\s*(.+?)\s*$", jl)
            if m_runs:
                job["runs-on"] = _strip_quotes(m_runs.group(1))
            m_ff = re.match(r"^      fail-fast:\s*(true|false)\s*$", jl)
            if m_ff:
                job.setdefault("strategy", {})["fail-fast"] = m_ff.group(1) == "true"
            m_py = re.match(r"^        python-version:\s*(\[.+\])\s*$", jl)
            if m_py:
                job.setdefault("strategy", {}).setdefault("matrix", {})["python-version"] = json.loads(m_py.group(1))
            if re.match(r"^      - ", jl):
                step: dict = {}
                first = jl[8:]
                if ":" in first:
                    k, v = first.split(":", 1)
                    step[k.strip()] = _strip_quotes(v)
                j += 1
                while j < len(job_lines) and not re.match(r"^      - ", job_lines[j]):
                    sl = job_lines[j]
                    m_uses = re.match(r"^        uses:\s*(.+?)\s*$", sl)
                    if m_uses:
                        step["uses"] = _strip_quotes(m_uses.group(1))
                    elif re.match(r"^        with:\s*$", sl):
                        w: dict = {}
                        j += 1
                        while j < len(job_lines) and (job_lines[j].startswith("          ") or job_lines[j].strip() == ""):
                            if job_lines[j].strip() and not job_lines[j].strip().startswith("#"):
                                wk, wv = job_lines[j].strip().split(":", 1)
                                w[wk.strip()] = _strip_quotes(wv)
                            j += 1
                        step["with"] = w
                        continue
                    elif re.match(r"^        run:\s*\|\s*$", sl):
                        block: list[str] = []
                        j += 1
                        while j < len(job_lines) and (job_lines[j].startswith("          ") or job_lines[j].strip() == ""):
                            block.append(job_lines[j][10:] if len(job_lines[j]) >= 10 else "")
                            j += 1
                        step["run"] = "\n".join(block).rstrip("\n") + "\n"
                        continue
                    elif re.match(r"^        run:\s*(.+?)\s*$", sl):
                        step["run"] = sl.split(":", 1)[1].strip()
                    j += 1
                job["steps"].append(step)
                continue
            j += 1
        jobs[job_name] = job
    return {"jobs": jobs}


def _load_workflow() -> dict:
    text = WORKFLOW.read_text(encoding="utf-8")
    try:
        import yaml
    except ModuleNotFoundError:
        return _parse_workflow_fallback(text)
    return yaml.safe_load(text)


def _load_pyproject() -> dict:
    text = PYPROJECT.read_text(encoding="utf-8")
    try:
        import tomllib
    except ModuleNotFoundError:
        try:
            import tomli as tomllib  # type: ignore
        except ModuleNotFoundError:
            m_req = re.search(r'^requires-python\s*=\s*"([^"]+)"', text, re.M)
            m_cls = re.search(r"^classifiers\s*=\s*\[(.*?)\]", text, re.M | re.S)
            assert m_req and m_cls
            classifiers = re.findall(r'"([^"]+)"', m_cls.group(1))
            return {"project": {"requires-python": m_req.group(1), "classifiers": classifiers}}
    return tomllib.loads(text)


def test_ci_test_job_matrix_and_runner():
    wf = _load_workflow()
    test_job = wf["jobs"]["test"]
    assert test_job["runs-on"] == "ubuntu-24.04"
    assert test_job["strategy"]["fail-fast"] is False
    assert test_job["strategy"]["matrix"]["python-version"] == EXPECTED_PYTHONS


def test_ci_test_job_pins_node_and_checks_unicode():
    wf = _load_workflow()
    steps = wf["jobs"]["test"]["steps"]

    assert steps[0]["uses"] == "actions/checkout@v4"
    assert steps[1]["uses"] == "actions/setup-node@v4"
    assert steps[1].get("with") == {"node-version": EXPECTED_NODE}
    assert "cache" not in steps[1].get("with", {})

    guard = steps[2]
    assert "run" in guard
    assert "process.versions.unicode" in guard["run"]
    assert "process.version" in guard["run"]

    setup_node_steps = [
        (job_name, step)
        for job_name, job in wf["jobs"].items()
        for step in job.get("steps", [])
        if str(step.get("uses", "")).startswith("actions/setup-node")
    ]
    assert len(setup_node_steps) == 1 and setup_node_steps[0][0] == "test"

    # package and core-minimal stay on 3.11 and 3.12 with no setup-node.
    pkg_py = [s for s in wf["jobs"]["package"]["steps"] if str(s.get("uses", "")).startswith("actions/setup-python")]
    min_py = [s for s in wf["jobs"]["core-minimal"]["steps"] if str(s.get("uses", "")).startswith("actions/setup-python")]
    assert len(pkg_py) == 1 and pkg_py[0]["with"]["python-version"] == "3.11"
    assert len(min_py) == 1 and min_py[0]["with"]["python-version"] == "3.12"


def test_pyproject_classifiers_match_ci_matrix():
    data = _load_pyproject()
    project = data["project"]
    assert project["requires-python"] == ">=3.9"

    classifiers = project["classifiers"]
    assert "Programming Language :: Python :: 3" in classifiers
    py_versions = [
        c.removeprefix("Programming Language :: Python :: ")
        for c in classifiers
        if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", c)
    ]
    assert py_versions == EXPECTED_PYTHONS


def test_node_unicode_guard_step_behaviour():
    node = shutil.which("node")
    if node is None:
        if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
            pytest.fail("node is not on PATH under CI")
        pytest.skip("node is not on PATH")

    wf = _load_workflow()
    run_cmd = wf["jobs"]["test"]["steps"][2]["run"]
    argv = shlex.split(run_cmd)
    assert argv[:2] == ["node", "-e"] and len(argv) == 3, f"unexpected node guard command: {argv!r}"
    js_script = argv[2]

    probe = subprocess.run(
        [node, "-p", "JSON.stringify([process.version, process.versions.unicode])"],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert probe.returncode == 0, probe.stderr
    actual_version, actual_unicode = json.loads(probe.stdout)

    # Real runtime: prints both strings either way; exits 0 iff Unicode major is 16.
    real = subprocess.run(
        [node, "-e", js_script],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
    )
    assert actual_version in real.stdout
    assert actual_unicode in real.stdout
    if actual_unicode.split(".")[0] == "16":
        assert real.returncode == 0
    else:
        assert real.returncode != 0

    # Simulated Unicode strings: major 16 passes; anything else exits non-zero, still printing both strings.
    for fake_unicode, should_pass in [
        ("16.0", True),
        ("16.0.0", True),
        ("16", True),
        ("15.1", False),
        ("17.0", False),
        ("18.0", False),
        ("160.0", False),
        ("", False),
    ]:
        wrapped = (
            f'Object.defineProperty(process.versions, "unicode", '
            f'{{value: {json.dumps(fake_unicode)}, configurable: true}});\n'
            f"{js_script}"
        )
        res = subprocess.run(
            [node, "-e", wrapped],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30,
        )
        assert actual_version in res.stdout, (fake_unicode, res.stdout)
        assert fake_unicode in res.stdout, (fake_unicode, res.stdout)
        if should_pass:
            assert res.returncode == 0, (fake_unicode, res.stdout, res.stderr)
        else:
            assert res.returncode != 0, (fake_unicode, res.stdout, res.stderr)
