"""Shared official-example data and native GraphCast loss."""

import dataclasses
from pathlib import Path


def load_checkpoint(path):
    from weathernext.utils import checkpoint
    from weathernext.weathernext1_graph import graphcast

    with Path(path).open("rb") as stream:
        return checkpoint.load(stream, graphcast.CheckPoint)


def load_example(manifest):
    import xarray as xr
    from weathernext.utils import data_utils

    ckpt = load_checkpoint(manifest["checkpoint"]["path"])
    if ckpt.model_config.resolution != 0.25 or len(ckpt.task_config.pressure_levels) != 13:
        raise ValueError("The checkpoint must be the 0.25-degree, 13-level operational model.")
    if "total_precipitation_6hr" in ckpt.task_config.input_variables:
        raise ValueError("The operational checkpoint must not require precipitation inputs.")
    with xr.open_dataset(manifest["dataset"]["path"]) as source:
        if source.sizes["time"] < 3 or source.sizes.get("batch") != 1:
            raise ValueError("Expected a batch of one with at least three analysis times.")
        batch = source.isel(time=slice(0, 3)).load()
    if batch.sizes["lon"] != 1440 or batch.sizes["lat"] != 721:
        raise ValueError("Example grid must match the operational checkpoint.")
    inputs, targets, forcings = data_utils.extract_inputs_targets_forcings(
        batch, target_lead_times=slice("6h", "6h"), **dataclasses.asdict(ckpt.task_config)
    )
    if inputs.sizes["time"] != 2 or targets.sizes["time"] != 1:
        raise ValueError("Expected two input times and one target.")
    stats = {name: xr.load_dataset(asset["path"])
             for name, asset in manifest["statistics"].items()}
    return ckpt, inputs, targets, forcings, stats


def make_objective(ckpt, stats, gradient_checkpointing):
    import haiku as hk
    import xarray_jax
    from weathernext.utils import autoregressive, casting, normalization, xarray_tree
    from weathernext.weathernext1_graph import graphcast

    # Wrapper order follows the pinned upstream GraphCast training notebook.
    @hk.transform_with_state
    def objective(i, t, f):
        predictor = graphcast.GraphCast(ckpt.model_config, ckpt.task_config)
        predictor = casting.Bfloat16Cast(predictor)
        predictor = normalization.InputsAndResiduals(
            predictor,
            diffs_stddev_by_level=stats["diffs_stddev_by_level.nc"],
            mean_by_level=stats["mean_by_level.nc"],
            stddev_by_level=stats["stddev_by_level.nc"],
        )
        predictor = autoregressive.Predictor(
            predictor, gradient_checkpointing=gradient_checkpointing
        )
        loss, diagnostics = predictor.loss(i, t, f)
        return xarray_tree.map_structure(
            lambda value: xarray_jax.unwrap_data(value.mean(), require_jax=True),
            (loss, diagnostics),
        )

    return objective
