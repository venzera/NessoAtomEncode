#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required to run the MoleculeACE benchmark" >&2
  exit 1
fi

# conda run can resolve a system python when PATH is unusual; python3 is the
# interpreter provided by both the moleculeace and nesso environments.
conda run -n moleculeace --no-capture-output python3 test/export_data.py
conda run -n nesso --no-capture-output python3 test/featurize.py
conda run -n moleculeace --no-capture-output python3 test/fit_eval.py
conda run -n moleculeace --no-capture-output python3 test/plot_results.py
conda run -n nesso --no-capture-output python3 test/test_pooling.py
conda run -n nesso --no-capture-output python3 test/cache_atoms.py
conda run -n nesso --no-capture-output python3 test/pool_features.py
conda run -n moleculeace --no-capture-output python3 test/benchmark_pooling.py
conda run -n nesso --no-capture-output python3 test/visualize_pooling.py
