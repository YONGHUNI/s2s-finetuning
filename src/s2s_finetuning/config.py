"""Compose and validate experiment settings without loading model weights."""

import math
from collections.abc import Mapping


def positive_int(value, field):
    if type(value) is not int or value < 1:
        raise ValueError(f"{field} must be a positive integer")
    return value


def validate(cfg: Mapping) -> dict:
    """Return horizon metadata; do not imply the requested run fits in memory."""
    model, training = cfg["model"], cfg["training"]
    step = positive_int(model["step_hours"], "model.step_hours")
    rollout = positive_int(training["rollout_steps"], "training.rollout_steps")
    backprop = positive_int(training["backprop_steps"], "training.backprop_steps")
    positive_int(training["epochs"], "training.epochs")
    positive_int(training["batch_size"], "training.batch_size")
    evaluation = positive_int(cfg["evaluation"]["rollout_steps"], "evaluation.rollout_steps")
    if backprop > rollout:
        raise ValueError("training.backprop_steps cannot exceed training.rollout_steps")
    if type(training["gradient_checkpointing"]) is not bool:
        raise ValueError("training.gradient_checkpointing must be boolean")
    lr = cfg["optimizer"]["learning_rate"]
    decay = cfg["optimizer"]["weight_decay"]
    for value, field, allow_zero in (
        (lr, "learning_rate", False), (decay, "weight_decay", True)
    ):
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (not allow_zero and value == 0)):
            raise ValueError(f"optimizer.{field} has an invalid value")
    if model["name"] == "graphcast" and (model["backend"] != "jax" or step != 6):
        raise ValueError("GraphCast requires the JAX backend and six-hour steps")
    return {
        "model": model["name"],
        "rollout_hours": step * rollout,
        "backprop_hours": step * backprop,
        "evaluation_hours": step * evaluation,
        "gradient_scope": "full" if rollout == backprop else "truncated",
    }


def main():
    import json

    import hydra
    from omegaconf import OmegaConf

    @hydra.main(version_base="1.3", config_path="../../configs", config_name="config")
    def run(cfg):
        settings = OmegaConf.to_container(cfg, resolve=True, throw_on_missing=True)
        print(json.dumps(validate(settings), indent=2))
        print("Configuration validated; no model training was performed.")

    run()


if __name__ == "__main__":
    main()
