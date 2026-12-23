#!/usr/bin/env bash
#SBATCH --job-name=s2s-gc-step
#SBATCH --partition=gpu_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:H100:1
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
test -f flake.nix && test -f pixi.toml
source slurm/common/run_context.sh
s2s_run_begin
NIX_BIN="${NIX_BIN:-$HOME/.local/bin/nix}"
export NIX_BIN
nvidia-smi | tee "$S2S_RUN_DIR/nvidia-smi.txt"
s2s_gpu_monitor_start
bash slurm/common/ensure_nix.sh
export XLA_CLIENT_MEM_FRACTION="${XLA_CLIENT_MEM_FRACTION:-0.98}"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export JAX_COMPILATION_CACHE_DIR="/lscratch/$USER/s2s-finetuning/jax-cache"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

# The project lockfiles are shared even though the Pixi environment is local.
# Serialize environment setup across this project's jobs.
(
    flock -x 9
    "$NIX_BIN" develop --command pixi install -e graphcast
) 9>"$HOME/.cache/s2s-finetuning-environment.lock"

export S2S_ASSET_DIR="${S2S_ASSET_DIR:-/scratch/$USER/s2s-finetuning/assets}"
(
    flock -x 9
    "$NIX_BIN" develop --command pixi run -e graphcast prepare-example \
        --cache "$S2S_ASSET_DIR" --manifest "$S2S_RUN_DIR/input-assets.json"
) 9>"$HOME/.cache/s2s-finetuning-assets.lock"

"$NIX_BIN" develop --command pixi run -e graphcast train-step \
    "data.manifest=$S2S_RUN_DIR/input-assets.json" "hydra.run.dir=$S2S_RUN_DIR/hydra" "$@"

# Reload weights in a fresh process to measure the loss after the update.
"$NIX_BIN" develop --command pixi run -e graphcast verify-checkpoint "$S2S_RUN_DIR"
