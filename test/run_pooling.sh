#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

conda run -n nesso --no-capture-output python3 test/test_pooling.py
conda run -n nesso --no-capture-output python3 test/cache_atoms.py
conda run -n nesso --no-capture-output python3 test/pool_features.py
conda run -n moleculeace --no-capture-output python3 test/benchmark_pooling.py
conda run -n nesso --no-capture-output python3 test/visualize_pooling.py
