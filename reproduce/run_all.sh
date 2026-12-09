#!/usr/bin/env bash
# Reproduce every number in the manuscript and keep the logs.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p reproduce/logs
STAMP=$(date -u +%Y%m%dT%H%M%SZ)

echo "AlgeClick reproduction run $STAMP"
python3 --version
echo

run () {
  local name="$1"; shift
  echo "==> $name"
  "$@" 2>&1 | tee "reproduce/logs/${name}.log"
  echo
}

run triples        python3 reproduce/emit_triples.py
run paper_values   python3 reproduce/reproduce_paper.py
run figures        python3 reproduce/make_figures.py
run blocker_audit  python3 verify_blocker_projection.py
run canonical_form python3 canonical_form.py

echo "All logs in reproduce/logs/"
