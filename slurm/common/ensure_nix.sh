#!/usr/bin/env bash
# Initialize the existing rootless Nix setup only when the allocated node needs it.
set -euo pipefail

: "${SLURM_JOB_ID:?Run within a Slurm allocation}"

NIX_BIN="${NIX_BIN:-$HOME/.local/bin/nix}"
BOOTSTRAP_DIR="${BOOTSTRAP_DIR:-$HOME/rootless-nix-bootstrap}"
STORE_ROOT="/lscratch/$USER/.nix"

# The bootstrap also writes shared wrapper/config files in HOME. Use the same
# lock as s2s-ar-forecasting, including for jobs on different compute nodes.
mkdir -p "$HOME/.cache"
(
    flock -x 9
    if [[ ! -x "$NIX_BIN" || ! -f "$STORE_ROOT/var/nix/db/db.sqlite" ]]; then
        if [[ ! -f "$BOOTSTRAP_DIR/bootstrap.sh" ]]; then
            echo "Bootstrap not found: $BOOTSTRAP_DIR/bootstrap.sh" >&2
            exit 1
        fi
        if [[ "$(basename "$NIX_BIN")" != nix ]]; then
            echo "For automatic initialization, NIX_BIN must be named nix." >&2
            exit 1
        fi
        echo "Initializing node-local Nix on $(hostname): $STORE_ROOT"
        bash "$BOOTSTRAP_DIR/bootstrap.sh" --store-root "$STORE_ROOT" \
            --bin-dir "$(dirname "$NIX_BIN")"
    else
        echo "Reusing node-local Nix on $(hostname): $STORE_ROOT"
    fi
    # Do not reinstall an existing store in response to arbitrary Nix errors.
    "$NIX_BIN" --version
) 9>"$HOME/.cache/rootless-nix-bootstrap.lock"
