#!/usr/bin/env bash
# Model comparison on the forest task, current harness, 5 episodes per cell (2026-12-28).
# Optional: USAGE_FILE=<json with seven_day.utilization> stops the runs at 45% of a weekly limit.
cd "$(dirname "$0")/../.."
LEGS="--mode nav --legs topodr-k5+jepa-latent-n2-b --pointing --ckpt runs/jepa_v8/latest.pt --topo runs/jepa_v8/topo_r1_doors_pix0.5.pt"
COMMON="--task forest --brain claude-code --episodes 5 --max_calls 150 --max_buttons 6000 --max_cost 60 --out runs/m5_models"
run() { # model, mode args...
  u=-
  if [ -n "${USAGE_FILE:-}" ]; then
    u=$(python3 -c "import json,sys;print(json.load(open(sys.argv[1]))['seven_day']['utilization'])" "$USAGE_FILE")
    if python3 -c "import sys;sys.exit(0 if float(sys.argv[1])>=45 else 1)" "$u"; then echo "STOP: weekly usage $u% >= 45%"; exit 0; fi
  fi
  echo "=== $(date +%H:%M) usage $u% : $*"
  uv run python scripts/claude_play.py $COMMON --model "$@" 2>&1 | grep -vE "Warning|warn" | tail -8
}
run claude-haiku-5-5 --mode hints
run claude-haiku-5-5 --mode minimal
run claude-sonnet-5-6 $LEGS
run claude-sonnet-5-6 --mode hints
run claude-opus-5-6 $LEGS
run claude-opus-5-6 --mode hints
echo "=== done $(date +%H:%M)"
