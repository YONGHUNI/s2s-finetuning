#!/usr/bin/env bash
set -euo pipefail
test -f flake.nix && test -f pixi.toml
mkdir -p logs
exec sbatch --output="$PWD/logs/slurm-%j.out" "$@"
