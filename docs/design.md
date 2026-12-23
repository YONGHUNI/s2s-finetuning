# Design

Use a single research repository with independent model adapters and trainers. The first implementation is GraphCast; Pangu and SFNO are future candidates, not working backends.

## Boundaries

- `models/graphcast/`: JAX/Haiku/Optax training and model-specific differentiable operations.
- Future `models/pangu/` and `models/sfno/`: independent stacks with named Pixi environments.
- Introduce shared data or configuration utilities only after genuine reuse is identified.
- Common scientific quantities and metrics must have consistent units, variable/level definitions and evaluation splits. Backend-specific differentiable implementations are allowed.

## Training controls

Keep `rollout_steps`, `backprop_steps`, `epochs`, `batch_size`, and loss definition independent. At six-hour resolution, a 42-day rollout is 168 steps. Full BPTT is an experimental goal, not a requirement for the first milestone or a demonstrated improvement. Gradient checkpointing preserves the differentiation path; a truncated horizon does not.

## Hardware and benchmarking

Initial development: `hu_p` L40S. Public A100/H100 nodes in `gpu_p` have four 80 GB cards per node per GACRC documentation. Observed examples have NV4 (A100) and NV6 (H100) between GPU pairs; the lab L40S pair has P2P support over SYS/PCIe. Node availability and task memory limits must be verified in Slurm. See [GACRC GPU documentation](https://wiki.gacrc.uga.edu/wiki/GPU).

Compare one and multiple GPUs only under equivalent training settings. Record peak GPU/host memory, compile time, step duration, gradient finite checks and loss values. Data parallelism primarily changes batch throughput; it does not automatically pool VRAM.
