#!/bin/bash
# Sonnet/Opus with legs on the CPU (the GPU was busy); the legs are small enough for it.
cd "$(dirname "$0")/../.."
export GBNAV_DEVICE=cpu
C="--task forest --brain claude-code --episodes 5 --max_calls 150 --max_buttons 6000 --max_cost 60 --out runs/m5_models"
LEGS="--mode nav --legs topodr-k5+jepa-latent-n2-b --pointing --ckpt runs/jepa_v8/latest.pt --topo runs/jepa_v8/topo_r1_doors_pix0.5.pt"
for m in claude-sonnet-5-6 claude-opus-5-6; do
  echo "=== $(date +%H:%M) $m legs (cpu)"
  uv run python scripts/claude_play.py $C --model $m $LEGS
done
echo "=== done $(date +%H:%M)"
