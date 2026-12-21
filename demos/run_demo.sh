#!/usr/bin/env bash
# Path A: Zero-GPU self-check, archived headline audit, synthetic router walkthrough,
# and archived paper figure replotting (~15 seconds, CPU only — does NOT load an LLM).
#
# Usage:
#   bash demos/run_demo.sh
#
# For real GPU inference, live speed/H2D benchmarking, and full paper reproduction
# (Path B), use scripts/reproduction/run_experiments.py (see README.md).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/demo}"
mkdir -p "$OUT_DIR"

echo "=== [1/4] Unit & regression tests (CPU) ==="
"$PYTHON" -m pytest -q tests/
"$PYTHON" scripts/engine_sglang/harmony_tasks/test_canonical_final.py

echo "=== [2/4] Verify paper headline arithmetic from archived snapshots (data/reported/) ==="
"$PYTHON" scripts/reproduction/check_reported.py --output "$OUT_DIR/reported_headlines.json"
echo "Verified archived paper headlines -> $OUT_DIR/reported_headlines.json"

echo "=== [3/4] Synthetic router walkthrough (zero-GPU educational simulation using frozen Qwen3 calibration table) ==="
"$PYTHON" demos/demo_cpu_walkthrough.py --out "$OUT_DIR/demo_cpu_walkthrough.png"

echo "=== [4/4] Replot paper Figures 2-4 from archived snapshots (data/reported/) ==="
if "$PYTHON" -c "import matplotlib" 2>/dev/null; then
  "$PYTHON" scripts/figures/plot_all_figures.py \
    --data-dir "$ROOT/data/reported" \
    --out "$OUT_DIR/figures"
else
  echo "(skipping figure replotting: install matplotlib via 'pip install -e \".[viz]\"')"
fi

echo ""
echo "Path A complete (CPU-only self-check + archived data replotting; no LLM weights loaded)."
echo "For real GPU benchmarking and reproduction (Path B), run:"
echo "  python scripts/reproduction/run_experiments.py --suite quick-compare --help"
