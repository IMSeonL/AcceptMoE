#!/usr/bin/env bash
# One-click AcceptMoE verification, visualization, and optional single-GPU demo.
#
# Tier 0 (zero GPU, ~15s):
#   bash demos/run_demo.sh
#
# Tier 1 (optional single-GPU live SGLang smoke test):
#   MODEL=/path/to/Qwen3-30B-A3B-Instruct-2507 \
#   DRAFT=/path/to/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex \
#   STORAGE=offload \
#   bash demos/run_demo.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
OUT_DIR="${OUT_DIR:-$ROOT/outputs/demo}"
mkdir -p "$OUT_DIR"

echo "=== [1/4] Running unit and regression tests ==="
"$PYTHON" -m pytest -q tests/

echo "=== [2/4] Recomputing paper headline metrics from data/reported/ ==="
"$PYTHON" scripts/reproduction/check_reported.py --output "$OUT_DIR/reported_headlines.json"
echo "Verified all paper headline numbers -> $OUT_DIR/reported_headlines.json"

echo "=== [3/4] Running zero-GPU visual walkthrough ==="
"$PYTHON" demos/demo_cpu_walkthrough.py --out "$OUT_DIR/demo_cpu_walkthrough.png"

echo "=== [4/4] Regenerating paper figures ==="
if "$PYTHON" -c "import matplotlib" 2>/dev/null; then
  "$PYTHON" scripts/figures/plot_all_figures.py --out "$OUT_DIR/figures"
else
  echo "(skipping figure regeneration: install matplotlib via 'pip install .[viz]')"
fi

if [[ -n "${MODEL:-}" && -n "${DRAFT:-}" ]]; then
  FAMILY="${FAMILY:-instruct}"
  STORAGE="${STORAGE:-offload}"
  TASK="${TASK:-humaneval}"
  GPU="${GPU:-0}"
  PORT="${PORT:-31070}"
  RATES="${ACCEPT_RATES:-$ROOT/data/calibration/qwen3_instruct_tree_5_10_64.json}"
  PROMPTS="${PROMPTS:-$ROOT/data/prompts/qwen_speed_prompts.json}"
  if [[ "$FAMILY" == "coder" ]]; then
    RATES="${ACCEPT_RATES:-$ROOT/data/calibration/qwen3_coder_tree_5_10_64.json}"
  elif [[ "$FAMILY" == "gptoss" ]]; then
    RATES="${ACCEPT_RATES:-$ROOT/data/calibration/gptoss_tree_5_10_64.json}"
    PROMPTS="${PROMPTS:-$ROOT/data/prompts/gptoss_speed_prompts.json}"
  fi
  echo "=== [GPU Smoke] Running live single-GPU SGLang smoke cell ($STORAGE / $FAMILY / $TASK) ==="
  "$PYTHON" scripts/reproduction/run_speed.py \
    --storage "$STORAGE" --mode smoke --family "$FAMILY" --method acceptmoe \
    --task "$TASK" --model "$MODEL" --draft "$DRAFT" \
    --accept-rates "$RATES" --prompts "$PROMPTS" \
    --gpu "$GPU" --port "$PORT" --allow-nonpaper-gpu \
    --output "$OUT_DIR/gpu_smoke_${STORAGE}_${FAMILY}_${TASK}.json"
  echo "Live GPU smoke completed -> $OUT_DIR/gpu_smoke_${STORAGE}_${FAMILY}_${TASK}.json"
else
  echo ""
  echo "Tier 0 complete! To run a live GPU smoke test, pass MODEL=/path/to/target DRAFT=/path/to/eagle3."
  echo "To record a live side-by-side RTX 5090 speed GIF, see demos/record_side_by_side_demo.py --help."
fi
