#!/usr/bin/env bash
#SBATCH --job-name=s2s-gc-check
#SBATCH --partition=hu_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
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

"$NIX_BIN" develop --command bash -c '
    set -euo pipefail
    pixi run -e graphcast test-config
    pixi run -e graphcast config "hydra.run.dir=$S2S_RUN_DIR/hydra"
    pixi run -e graphcast check-optimizer
'
