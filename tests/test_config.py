import copy
import importlib.util
import unittest
from pathlib import Path

import yaml

from src.s2s_finetuning.config import validate


ROOT = Path(__file__).resolve().parents[1] / "configs"


def load_defaults():
    with (ROOT / "config.yaml").open() as handle:
        settings = yaml.safe_load(handle)
    defaults = settings.pop("defaults")
    settings.pop("hydra")
    for group in defaults:
        if group == "_self_":
            continue
        for key, name in group.items():
            with (ROOT / key / f"{name}.yaml").open() as handle:
                settings[key] = yaml.safe_load(handle)
    return settings


class HorizonTests(unittest.TestCase):
    def setUp(self):
        self.config = load_defaults()

    def test_defaults(self):
        result = validate(self.config)
        self.assertEqual(result["rollout_hours"], 6)
        self.assertEqual(result["evaluation_hours"], 42 * 24)
        self.assertEqual(result["gradient_scope"], "full")

    def test_truncation(self):
        self.config["training"].update(rollout_steps=168, backprop_steps=12)
        result = validate(self.config)
        self.assertEqual(result["rollout_hours"], 42 * 24)
        self.assertEqual(result["backprop_hours"], 72)
        self.assertEqual(result["gradient_scope"], "truncated")

    def test_full_42_days(self):
        self.config["training"].update(rollout_steps=168, backprop_steps=168)
        self.assertEqual(validate(self.config)["gradient_scope"], "full")

    def test_invalid_horizons(self):
        for value in (0, -1, True, 1.5, 2):
            with self.subTest(value=value):
                config = copy.deepcopy(self.config)
                config["training"]["backprop_steps"] = value
                with self.assertRaises(ValueError):
                    validate(config)

    def test_invalid_optimizer(self):
        for value in (0, -1, float("nan"), float("inf"), True):
            with self.subTest(value=value):
                config = copy.deepcopy(self.config)
                config["optimizer"]["learning_rate"] = value
                with self.assertRaises(ValueError):
                    validate(config)


@unittest.skipUnless(importlib.util.find_spec("hydra"), "Hydra is not installed")
class HydraTests(unittest.TestCase):
    def test_composition_and_overrides(self):
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT)):
            cfg = compose(config_name="config", overrides=[
                "training.rollout_steps=168", "training.backprop_steps=12"
            ])
        result = validate(OmegaConf.to_container(cfg, resolve=True))
        self.assertEqual(result["gradient_scope"], "truncated")
        self.assertEqual(result["evaluation_hours"], 1008)

    def test_submitit_configuration(self):
        from hydra import compose, initialize_config_dir

        with initialize_config_dir(version_base="1.3", config_dir=str(ROOT)):
            cfg = compose(config_name="config", return_hydra_config=True,
                          overrides=["hydra/launcher=submitit_slurm"])
        self.assertTrue(cfg.hydra.launcher._target_.endswith(".SlurmLauncher"))


if __name__ == "__main__":
    unittest.main()
