# s2s-finetuning

Research infrastructure for fine-tuning AI weather models for subseasonal-to-seasonal (S2S) atmospheric river forecasting.

The companion [s2s-ar-forecasting](https://github.com/YONGHUNI/s2s-ar-forecasting) repository owns forecast generation and AR evaluation. This repository owns training and model improvement.

## Status

Initial Sapelo2 development environment and a synthetic JAX/Optax GPU smoke test. GraphCast model training, checkpointing, custom loss, multi-device sharding and 42-day BPTT are **not implemented or validated** yet.

## Environment

Based on the [python-pixi-sapelo2 preset](https://github.com/YONGHUNI/nix-data-science-templates/tree/main/python-pixi-sapelo2), with NixOS 26.05 for the base toolchain and Pixi from the preset's separately pinned Nixpkgs revision. Nix provides Pixi; the root Pixi workspace manages model-specific Python stacks.

- Pixi cache: `/lscratch/$USER/pixi-cache`
- Detached Pixi environments: `/lscratch/$USER/pixi-envs`
- Project-local generated settings: `.pixi/config.toml`
- Use the existing [rootless Nix bootstrap](https://github.com/YONGHUNI/rootless-nix-bootstrap) on Sapelo2; it bridges the host NVIDIA driver.

## Quick start (Sapelo2)

Clone from the login node, then request a compute allocation for dependency installation and GPU tests:

```bash
git clone https://github.com/YONGHUNI/s2s-finetuning.git
cd s2s-finetuning

sbatch slurm/smoke_graphcast.slurm
```

The smoke job uses one L40S in `hu_p`, installs the GraphCast named environment, and verifies a synthetic gradient and optimizer update on GPU. It requires an operational rootless Nix install on the allocated node. If the node-local Nix store is missing, follow the bootstrap repository's recovery instructions inside an allocation.

To override GPU type, for example:

```bash
sbatch --partition=gpu_p --gres=gpu:H100:1 slurm/smoke_graphcast.slurm
```

Interactive, **inside a Slurm GPU allocation**, from the repository root:

```bash
nix develop
pixi install -e graphcast
pixi run -e graphcast smoke
```

The initial GPU environment uses JAX's CUDA 13 wheels (driver >= 580); the examined L40S/A100/H100 nodes reported driver 590.48.01. The actual combination must be tested on Sapelo2. See [JAX installation](https://docs.jax.dev/en/latest/installation.html).

This initial commit does not contain resolved project lockfiles: generate and commit `flake.lock` and `pixi.lock` after the first successful resolution on Sapelo2. Until then, environment resolution is not fully reproducible. Do not copy lockfiles from a different project or commit generated environments.

## Research milestones

1. Review [Subich's GraphCast training implementation](https://github.com/csubich/graphcast) and [upstream GraphCast](https://github.com/google-deepmind/graphcast); select a compatible pinned source and checkpoint.
2. Reproduce a baseline forward pass, then a single GraphCast optimizer step.
3. Complete a small documented epoch and verify checkpoint save/reload.
4. Add configurable differentiable losses and a physics-informed objective.
5. Profile autoregressive training lengths, gradient checkpointing and CPU offloading; validate gradients.
6. Extend to multi-GPU sharding and investigate 42-day rollouts with full or truncated BPTT.
7. Evaluate against independent S2S verification data in the companion repository. Add Pangu/SFNO only after their training code and checkpoints are verified.

See [design notes](docs/design.md).

No upstream model code or weights are redistributed here. Their licenses must be reviewed before import.
