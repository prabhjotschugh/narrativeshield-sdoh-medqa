#!/bin/bash
# Submit 6 jobs (big + small models paired, ~2 h each); each runs all three controls.
# Resume-safe: if a job dies, just run this script again.
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GROUPS_=(
  "mistral_small_24b"
  "qwen25_14b llama32_3b"
  "gemma3_12b medgemma_4b"
  "qwen25_7b mistral7b phi4_mini"
  "qwen3_8b ministral8b"
  "llama31_8b openbiollm_8b"
)
i=1
for g in "${GROUPS_[@]}"; do
    sbatch --job-name="ctl_$i" --export="ALL,MODEL_KEYS=$g" "$D/run_controls_model.sbatch"
    i=$((i+1))
done
