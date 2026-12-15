#!/usr/bin/env bash
# The kill gate of web/pq/slhdsa_verify.js, end to end: cases, three verifiers, the comparison, the planted faults.
# It needs the network once, to fill a work directory outside the repository (README.md in web/pq says how):
#   W/acvp/              fetch_acvp.py's four ACVP files at c719d09b
#   W/oracle/            npm install --ignore-scripts --save-exact @noble/post-quantum@0.7.1
#   W/data/fresh_sigs.json   fresh_sigs.py's signatures (throwaway keys)
# usage: bash web/pq/killgate/run_gate.sh <W>        (PY defaults to "py -3.12"; on Linux PY=python3)
set -euo pipefail
abs() { (cd "$1" && (pwd -W 2>/dev/null || pwd)); }
K="$(abs "$(dirname "$0")")"; REPO="$(abs "$K/../../..")"; W="$(abs "$1")"; PY="${PY:-py -3.12}"
cd "$W"
mkdir -p data
echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ) repo $REPO"
node "$K/make_cases.js" acvp data/fresh_sigs.json data/cases.json
node "$K/run_js.js" data/cases.json "$REPO/web/pq/slhdsa_verify.js" data/verdicts_js.json
node "$K/run_noble.mjs" oracle data/cases.json data/verdicts_noble.json
PYTHONPATH="$REPO" $PY "$K/run_py.py" data/cases.json data/verdicts_py.json "$REPO/styxx"
node "$K/compare.js" data/cases.json data/verdicts_js.json data/verdicts_py.json data/verdicts_noble.json \
  data/RECEIPT_killgate.json "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
node "$K/mutants.js" data/cases.json "$REPO/web/pq/slhdsa_verify.js" data/mutants
echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ)"
