"""Check a JAX/Optax update on an allocated GPU using a scalar loss."""

import os
import json
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import optax


def main() -> None:
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run this check in a Slurm GPU allocation.")
    devices = jax.devices("gpu")
    if not devices:
        raise RuntimeError("No GPU detected; run within a Slurm GPU allocation.")
    print(f"JAX {jax.__version__}; GPU devices: {devices}", flush=True)

    params = jax.device_put(jnp.array(2.0, dtype=jnp.float32), devices[0])
    optimizer = optax.sgd(0.1)
    state = optimizer.init(params)

    def loss(p):
        return (p - 1.0) ** 2

    @jax.jit
    def train_step(p, opt_state):
        value, grad = jax.value_and_grad(loss)(p)
        updates, opt_state = optimizer.update(grad, opt_state, p)
        return optax.apply_updates(p, updates), opt_state, value, grad

    started = time.perf_counter()
    updated, _, before, grad = train_step(params, state)
    after = loss(updated)
    after.block_until_ready()
    elapsed = time.perf_counter() - started
    if not (bool(jnp.isfinite(grad)) and float(after) < float(before)):
        raise RuntimeError("Synthetic gradient/update check failed.")
    print(f"Synthetic loss: {float(before):.6f} -> {float(after):.6f}")
    print("GPU gradient and optimizer update verified. GraphCast weights were not used.")
    if os.environ.get("S2S_RUN_DIR"):
        path = Path(os.environ["S2S_RUN_DIR"]) / "metrics" / "optimizer-check.json"
        path.write_text(json.dumps({
            "operation": "scalar_optimizer_check",
            "jax_version": jax.__version__,
            "optax_version": optax.__version__,
            "devices": [str(device) for device in devices],
            "initial_parameter": float(params),
            "updated_parameter": float(updated),
            "initial_loss": float(before),
            "updated_loss": float(after),
            "gradient": float(grad),
            "first_update_and_loss_seconds": elapsed,
        }, indent=2) + "\n")


if __name__ == "__main__":
    main()
