# Project instructions

- This repository develops fine-tuning methods for S2S atmospheric river forecasting. Keep inference, hindcast evaluation and scientific diagnostics in the companion `s2s-ar-forecasting` repository.
- Start with GraphCast. Keep model-specific code and dependencies separate; do not implement Pangu/SFNO before verifying their trainable implementations.
- Nix provides Pixi; the root Pixi workspace owns named environments. Use the Sapelo2 preset and existing rootless Nix wrapper. Commit the generated lockfiles once resolved; do not commit detached environments, data, checkpoints or logs.
- On Sapelo2, all computationally intensive work (training, data processing, GPU and communication benchmarks) must run in a Slurm allocation on compute nodes, never on login nodes.
- Use `hu_p` L40S for initial GPU checks, then request A100/H100 through `gpu_p` if needed. GPU counts and memory are scheduler resources; never assume an allocation from `nvidia-smi`.
- Keep rollout length, backpropagation length, epochs and loss configuration independent. Distinguish full BPTT from truncated BPTT and gradient checkpointing.
- Validate a single model training step before a small epoch, then checkpoint reload and custom losses. Do not claim training or forecast skill based on synthetic optimizer checks.
- Record run configurations, software versions, hardware, peak memory and results. Keep training/validation/test periods separate.
- Review upstream code, commit versions and licenses before importing GraphCast, Pangu or SFNO source or checkpoints.
- In documentation, logs and commit messages, describe the actual operation and result. Prefer specific terms such as configuration validation, GPU optimizer check and GraphCast training step. Avoid generic labels such as "smoke test", "scaffold" and promotional language unless needed to quote an existing source.
- For Slurm runs, use the shared run context and name directories by UTC start time, job ID and Git SHA. Record the full commit, lockfile hashes, Hydra configuration and actual measurements. Use a clean tree for scientific experiments; identify dirty development runs explicitly.
