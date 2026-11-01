#!/bin/bash
# One job = a few models (MODEL_KEYS, space separated); each is run on all three control CSVs.
# Submit all 12 with:  bash submit_controls_by_model.sh
#SBATCH -J ctl
#SBATCH -o ctl_%x.o%j
#SBATCH -e ctl_%x.e%j
#SBATCH -p gh
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 06:00:00

# ---- EDIT THESE THREE PATHS ONCE (they match your earlier TACC runs) ----
ENV_DIR="${ENV_DIR:-$WORK/envs/gpu_env}"                                   # conda env
CODE_DIR="${CODE_DIR:-/scratch/10778/prabhjotschugh/narrative_shield}"     # folder containing run_b1.py
CTRL_DIR="${CTRL_DIR:-$CODE_DIR/controls}"                                 # folder with the 3 ctrl_*.csv
export SCRATCH_BASE="${SCRATCH_BASE:-/scratch/10778/prabhjotschugh}"
# -------------------------------------------------------------------------

source ~/.bashrc
export PATH="$ENV_DIR/bin:$PATH"
export CC="$(which gcc)"; export CXX="$(which g++)"
export HF_HOME="$SCRATCH_BASE/hf_cache"; export HF_HUB_CACHE="$HF_HOME/hub"
cd "$CODE_DIR" || exit 1

echo "Models: ${MODEL_KEYS:?MODEL_KEYS not set}  start: $(date)"
for m in $MODEL_KEYS; do
  for ctrl in neutral qstem orig_appended; do
    echo "=== $m / $ctrl  $(date)"
    DATASET_NAME="$CTRL_DIR/ctrl_${ctrl}.csv" \
    B1_OUTPUT_DIR="$SCRATCH_BASE/controls/$ctrl" \
    python run_b1.py --model "$m"
  done
done
echo "done: $(date)"
