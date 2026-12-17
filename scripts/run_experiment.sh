#!/usr/bin/env bash
# Compatibility entry point; the result-oriented interface is reproduce.py.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-smoke}" in
 smoke) exec python reproduce.py run --smoke --root artifacts/smoke ;;
 full) exec python reproduce.py run --root artifacts/full ;;
 *) echo 'Usage: bash scripts/run_experiment.sh [smoke|full]' >&2; exit 2 ;;
esac
