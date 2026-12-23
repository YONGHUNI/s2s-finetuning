"""Synthetic infrastructure check only; this does not train GraphCast."""

import jax
import jax.numpy as jnp
import optax


def main() -> None:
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

    updated, _, before, grad = train_step(params, state)
    after = loss(updated)
    if not (bool(jnp.isfinite(grad)) and float(after) < float(before)):
        raise RuntimeError("Synthetic gradient/update check failed.")
    print(f"Synthetic loss: {float(before):.6f} -> {float(after):.6f}")
    print("PASS: GPU gradient and optimizer update (not a GraphCast training step).")


if __name__ == "__main__":
    main()
