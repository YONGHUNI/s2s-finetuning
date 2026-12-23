"""Run one full GraphCast optimizer update on the official example."""

import dataclasses
import json
import os
from pathlib import Path
import time

import hydra
from omegaconf import OmegaConf
from src.s2s_finetuning.config import validate


@hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
def main(cfg):
    validate(OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True))
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GraphCast training requires a Slurm allocation.")
    if (cfg.model.name != "graphcast" or cfg.training.rollout_steps != 1
            or cfg.training.backprop_steps != 1 or cfg.training.epochs != 1
            or cfg.training.batch_size != 1 or cfg.loss.name != "native"
            or cfg.optimizer.name != "adamw"):
        raise ValueError("This entry point supports exactly one native GraphCast optimizer update.")
    if not cfg.data.manifest:
        raise ValueError("Supply data.manifest from prepare-example.")
    manifest = json.loads(Path(cfg.data.manifest).read_text())
    if manifest["source"] != "official_hres_example":
        raise ValueError("Only the official HRES example is supported by this entry point.")

    import jax
    import numpy as np
    import optax
    from weathernext.utils import checkpoint
    from models.graphcast.native_loss import load_example, make_objective

    device = jax.devices("gpu")[0]
    started = time.perf_counter()
    if cfg.model.checkpoint:
        raise ValueError("The engineering check uses the checkpoint recorded in the manifest.")
    ckpt, inputs, targets, forcings, stats = load_example(manifest)
    params = jax.device_put(ckpt.params, device)
    state = {}
    rng = jax.random.PRNGKey(cfg.seed)
    optimizer = optax.adamw(cfg.optimizer.learning_rate,
                            weight_decay=cfg.optimizer.weight_decay)
    opt_state = optimizer.init(params)

    objective = make_objective(ckpt, stats, cfg.training.gradient_checkpointing)

    @jax.jit
    def update(p, model_state, optimizer_state, i, t, f, key):
        def loss_fn(weights):
            (loss, _), next_state = objective.apply(weights, model_state, key, i, t, f)
            return loss, next_state
        (loss, next_state), gradients = jax.value_and_grad(loss_fn, has_aux=True)(p)
        updates, next_opt_state = optimizer.update(gradients, optimizer_state, p)
        next_params = optax.apply_updates(p, updates)
        change = jax.tree_util.tree_map(lambda new, old: new - old, next_params, p)
        return next_params, next_state, next_opt_state, loss, optax.global_norm(gradients), optax.global_norm(change)

    jax.block_until_ready((params, opt_state))
    load_seconds = time.perf_counter() - started
    print(f"Loaded checkpoint and data in {load_seconds:.2f}s; compiling update", flush=True)
    started = time.perf_counter()
    result = update(params, state, opt_state, inputs, targets, forcings, rng)
    jax.block_until_ready(result)
    elapsed = time.perf_counter() - started
    new_params, _, _, loss, norm, delta = result
    values = [float(loss), float(norm), float(delta)]
    if not np.isfinite(values).all() or values[1] <= 0 or values[2] <= 0:
        raise RuntimeError(f"Invalid loss, gradient or parameter change: {values}")
    run = Path(os.environ["S2S_RUN_DIR"])
    metrics = {
        "operation": "graphcast_single_optimizer_update",
        "data_source": manifest["source"],
        "jax_version": jax.__version__,
        "optax_version": optax.__version__,
        "parameter_count": sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)),
        "loss_before_update": values[0],
        "gradient_l2_norm": values[1],
        "parameter_change_l2_norm": values[2],
        "load_seconds": load_seconds,
        "compile_and_update_seconds": elapsed,
        "gradient_checkpointing": cfg.training.gradient_checkpointing,
        "device": str(device),
        "optimizer_updates": 1,
    }
    (run / "metrics" / "graphcast-step.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)
    # Save model weights only; optimizer/RNG state and resume are a later milestone.
    destination = run / "graphcast-updated.npz"
    temporary = destination.with_suffix(".npz.partial")
    with temporary.open("wb") as stream:
        checkpoint.dump(stream, dataclasses.replace(ckpt, params=jax.device_get(new_params)))
    temporary.replace(destination)
    print(f"Updated weight checkpoint: {destination}", flush=True)


if __name__ == "__main__":
    main()
