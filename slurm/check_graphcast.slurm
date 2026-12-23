#!/usr/bin/env bash
#SBATCH --job-name=s2s-gc-check
#SBATCH --partition=hu_p
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
test -f flake.nix && test -f pixi.toml
NIX_BIN="${NIX_BIN:-$HOME/.local/bin/nix}"
if [[ ! -x "$NIX_BIN" ]]; then
    echo "Missing rootless Nix wrapper: $NIX_BIN" >&2
    exit 1
fi
nvidia-smi
# Bootstrap is intentionally not rerun automatically; use the existing rootless
# Nix workflow to recover an absent node-local store before retrying.
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export JAX_COMPILATION_CACHE_DIR="/lscratch/$USER/s2s-finetuning/jax-cache"
mkdir -p "$JAX_COMPILATION_CACHE_DIR"

"$NIX_BIN" develop --command bash -c '
    set -euo pipefail
    pixi install -e graphcast
    pixi run -e graphcast test-config
    pixi run -e graphcast config
    pixi run -e graphcast check-optimizer
'
