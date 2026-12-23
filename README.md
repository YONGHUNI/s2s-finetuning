# s2s-finetuning

Fine-tuning AI weather models for S2S atmospheric river forecasting. Forecast generation and AR verification remain in [s2s-ar-forecasting](https://github.com/YONGHUNI/s2s-ar-forecasting).

## Environment

The existing [Sapelo2 Nix preset](https://github.com/YONGHUNI/nix-data-science-templates/tree/main/python-pixi-sapelo2) provides Pixi. The Pixi workspace keeps GraphCast dependencies in the `graphcast` environment and Hydra/Submitit in the common environment. No centrally installed Hydra module is required.

Use the [rootless Nix bootstrap](https://github.com/YONGHUNI/rootless-nix-bootstrap) on Sapelo2. The preset stores the Pixi cache and detached environments under `/lscratch/$USER`. The initial `flake.lock` and `pixi.lock` were resolved and committed after the successful Sapelo2 check.

## Sapelo2

From the repository root, submit the configuration tests and JAX optimizer check:

```bash
bash slurm/submit.sh slurm/check_graphcast.slurm
```

The job requests one L40S in `hu_p` and checks a scalar loss and optimizer update on GPU. It does not load GraphCast weights or forecast data. The job initializes `/lscratch/$USER/.nix` if needed, using the existing bootstrap checkout at `$HOME/rootless-nix-bootstrap` (override with `BOOTSTRAP_DIR`). It reuses an initialized store and serializes bootstrap with the same shared lock as `s2s-ar-forecasting`. If the checkout is missing, clone it before submitting. An existing store that fails to run Nix is reported as an error rather than automatically replaced.

```bash
# Only if the bootstrap checkout is missing:
git clone https://github.com/YONGHUNI/rootless-nix-bootstrap.git "$HOME/rootless-nix-bootstrap"
```

Keep the Nix Store node-local: previous Sapelo2 tests found slower metadata operations on shared storage and encountered Lustre extended-attribute errors. Pixi environments and caches remain node-local. The first job can take longer while dependencies are installed.

Inside an initialized Slurm allocation:

```bash
nix develop
pixi install -e graphcast
pixi run -e graphcast test-config
pixi run -e graphcast config
pixi run -e graphcast check-optimizer
```

JAX currently requests CUDA 13 wheels. The examined Sapelo2 GPUs reported driver 590.48.01; the initial scalar optimizer check completed on an L40S with JAX 0.12.2.

## Run records

Submit from the repository root with `bash slurm/submit.sh slurm/check_graphcast.slurm`. The initial scheduler log is in `logs/slurm-<job_id>.out` and points to the run directory created on the compute node. Direct `sbatch` still works, but its initial scheduler log uses the script's default location.

Each run uses UTC start time, Slurm job ID and a seven-character Git hash, for example `runs/20261223T180000Z_job-51395001_git-43da08d/`. Array task IDs and restart counts are appended when present. A dirty working tree adds `-dirty`.

- `metadata.json`: full commit, branch, scheduler information and initial lockfile hashes.
- `git-status.txt`, `git-diff.patch`: tracked changes and names of untracked files. Untracked contents are not saved.
- `slurm.log`, `nvidia-smi.txt`: execution output and GPU inventory.
- `hydra/.hydra/`: configuration and overrides for the validation task.
- `metrics/`: actual measurements; the GPU CSV is a device-wide sample at one-second intervals, not an exact process peak.
- `summary.json`: script exit status and final lockfile hashes. An abrupt kill may prevent creation; use `sacct` for authoritative job completion.

For research runs, require a clean tree with `S2S_REQUIRE_CLEAN=1 bash slurm/submit.sh ...`. Keep generated logs and weights out of Git. Changes to lockfiles during execution are detectable but should not be treated as a reproducible research run until the updated locks have been committed.

## Experiment configuration

Hydra composes the model, training, loss, optimizer and evaluation settings. The `config` task validates these settings and records the configuration under `runs/config/` for standalone invocations or the job's `hydra/` directory when submitted. It does not launch training.

```bash
pixi run -e graphcast config training.rollout_steps=12 training.backprop_steps=12
pixi run -e graphcast config training.rollout_steps=168 training.backprop_steps=12
pixi run -e graphcast config --multirun training.rollout_steps=168 training.backprop_steps=1,4,12
```

Inspect the Submitit launcher settings without submitting a job:

```bash
pixi run -e graphcast config hydra/launcher=submitit_slurm --cfg hydra -p hydra.launcher
```

Submitit is a dependency, but its execution on another node is not verified. Use the explicit Slurm script until the node-local Nix and Pixi initialization works with generated jobs.

## Next work

- Select and pin the trainable GraphCast source, checkpoint, normalization statistics and matching input data. The [official repository](https://github.com/google-deepmind/weathernext/tree/main/docs/weathernext1_graph) now documents GraphCast as WeatherNext 1 Graph. Compare it with [Subich's implementation](https://github.com/csubich/graphcast) before choosing a version.
- Run one actual GraphCast loss/gradient/update, then complete an epoch on a defined training split and verify checkpoint reload.
- Add native and custom differentiable loss implementations and compare training horizons at a common 42-day evaluation horizon.
- Profile memory and step time before choosing distributed training or offloading. Add other models only after verifying their training implementations.

See [design notes](docs/design.md). No upstream code, model weights or data are redistributed in this repository.
