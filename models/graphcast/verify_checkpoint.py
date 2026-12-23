"""Reload updated GraphCast weights and compare native loss on the same sample."""

import argparse
import json
import math
import os
from pathlib import Path
import time

from models.graphcast.prepare_example import digests


def compare_losses(before, after):
    if not all(math.isfinite(x) for x in (before, after)):
        raise ValueError("Both losses must be finite.")
    return {"loss_before_update": before, "loss_after_update": after,
            "loss_change": after - before, "loss_decreased": after < before,
            "loss_reduction_percent": 100 * (before - after) / before if before != 0 else None}


def parameter_metrics(total, changed):
    if total <= 0 or not 0 <= changed <= total:
        raise ValueError("Invalid parameter counts.")
    return {"parameter_count": total,
            "changed_parameter_elements": changed,
            "unchanged_parameter_elements": total - changed,
            "changed_parameter_percent": 100 * changed / total}


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Checkpoint verification requires a Slurm allocation.")
    parser = argparse.ArgumentParser()
    parser.add_argument("source_run", type=Path)
    args = parser.parse_args()
    source = args.source_run.resolve()
    manifest_path = source / "input-assets.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest["source"] != "official_hres_example":
        raise ValueError("Expected the official HRES example.")
    training = json.loads((source / "metrics/graphcast-step.json").read_text())
    if training["optimizer_updates"] != 1:
        raise ValueError("Expected one optimizer update.")
    for asset in (manifest["checkpoint"], manifest["dataset"], *manifest["statistics"].values()):
        if digests(Path(asset["path"]))[0] != asset["sha256"]:
            raise ValueError(f"Source asset changed: {asset['path']}")

    import jax
    import numpy as np
    import yaml
    from models.graphcast.native_loss import load_checkpoint, load_example, make_objective

    cfg = yaml.safe_load((source / "hydra/.hydra/config.yaml").read_text())
    if jax.__version__ != training["jax_version"]:
        raise ValueError("JAX version differs from the training run.")
    device = jax.devices("gpu")[0]
    original, inputs, targets, forcings, stats = load_example(manifest)
    updated_path = source / "graphcast-updated.npz"
    updated = load_checkpoint(updated_path)
    if (original.model_config != updated.model_config
            or original.task_config != updated.task_config):
        raise ValueError("Checkpoint configuration differs from the original.")
    a, structure_a = jax.tree_util.tree_flatten(original.params)
    b, structure_b = jax.tree_util.tree_flatten(updated.params)
    if structure_a != structure_b or any(
        x.shape != y.shape or x.dtype != y.dtype for x, y in zip(a, b)
    ):
        raise ValueError("Checkpoint parameter structures differ.")
    changed = sum(int(np.count_nonzero(x != y)) for x, y in zip(a, b))
    total = sum(x.size for x in a)
    if total != training["parameter_count"]:
        raise ValueError("Parameter count differs from the training record.")
    if changed == 0:
        raise ValueError("No parameter changes found in the saved checkpoint.")
    objective = make_objective(original, stats, cfg["training"]["gradient_checkpointing"])
    key = jax.random.PRNGKey(cfg["seed"])

    @jax.jit
    def evaluate(params, i, t, f, rng):
        (loss, _), _ = objective.apply(params, {}, rng, i, t, f)
        return loss

    def native_loss(params):
        result = evaluate(jax.device_put(params, device), inputs, targets, forcings, key)
        return float(result), str(result.dtype)

    start = time.perf_counter()
    before, dtype = native_loss(original.params)
    after, after_dtype = native_loss(updated.params)
    if dtype != after_dtype:
        raise ValueError("Loss dtypes differ between evaluations.")
    metrics = {
        "operation": "graphcast_checkpoint_loss_comparison",
        "source_run": str(source),
        "updated_checkpoint_sha256": digests(updated_path)[0],
        "data_source": manifest["source"],
        "jax_version": jax.__version__,
        "device": str(device),
        **parameter_metrics(total, changed),
        "training_optimizer_updates": training["optimizer_updates"],
        "gradient_l2_norm": training["gradient_l2_norm"],
        "parameter_change_l2_norm": training["parameter_change_l2_norm"],
        "training_load_seconds": training["load_seconds"],
        "training_compile_and_update_seconds": training["compile_and_update_seconds"],
        "gradient_checkpointing": training["gradient_checkpointing"],
        "optax_version": training["optax_version"],
        "training_logged_loss": training["loss_before_update"],
        "loss_dtype": dtype,
        **compare_losses(before, after),
        "evaluation_seconds": time.perf_counter() - start,
        "optimizer_updates": 0,
    }
    run = Path(os.environ["S2S_RUN_DIR"])
    (run / "metrics/checkpoint-loss.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
