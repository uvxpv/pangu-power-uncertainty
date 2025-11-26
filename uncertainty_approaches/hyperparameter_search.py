"""
Hyperparameter search module for ensemble forecasting perturbation methods.

This module performs hyperparameter search over noise scales for different perturbation
types (Gaussian, Perlin noise, Random Field Perturbation) and evaluates ensemble
forecasts using Continuous Ranked Probability Score (CRPS). Results are saved to
zarr files for analysis.
"""

import argparse
import os
import sys

sys.path.append("/home/hk-project-ftp/ls4711/pangu-power-uncertainty")
import torch
from pangu_power.era5_data import utils, utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.finetune.finetune_power import create_dataloader, ddp_setup
from pangu_power.models.train_power import model_inference_power
import xarray as xr
import numpy as np
from datetime import datetime
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import time
from pangu_power.finetune.finetune_windparks import create_single_windpark_dataloader
import properscoring as ps
import zarr
import pandas as pd
from uncertainty_approaches.easyuq.run_euq import (
    get_valid_lsm_indices,
    load_lsm_for_easyuq,
    get_valid_windpark_indices,
)
from uncertainty_approaches.utils import (
    load_mean_stds,
    random_field_perturbation,
    random_noise_perturbation,
    perlin_noise_perturbation,
    load_era5_data,
)


def _compute_crps_for_batch(
    forecast: np.ndarray, target: np.ndarray, lsm_indices: list
) -> dict:
    """
    Compute Continuous Ranked Probability Score (CRPS) for ensemble forecasts.

    Calculates CRPS between ensemble forecasts and target observations, masking
    results to only include valid land-sea mask (LSM) indices. Returns both
    spatial CRPS maps and mean CRPS value.

    Parameters
    ----------
    forecast : np.ndarray
        Ensemble forecast array with shape (ensemble, time, lat, lon).
    target : np.ndarray
        Target observations array with shape (time, lat, lon).
    lsm_indices : list
        List of (lat_idx, lon_idx) tuples representing valid land-sea mask
        grid points where CRPS should be computed.

    Returns
    -------
    dict
        Dictionary containing:
        - "mean_crps": float, mean CRPS value over all valid grid points
        - "crps_spatial": np.ndarray, spatial CRPS map with shape (time, lat, lon),
          with NaN values for invalid grid points
    """
    # vectorized CRPS over axis=0 (ensemble)
    crps_map = ps.crps_ensemble(
        target.astype(np.float32), forecast.astype(np.float32), axis=0
    )  # (time, lat, lon)

    # build a 2D mask once, then broadcast over time
    n_lat, n_lon = target.shape[1], target.shape[2]
    mask2d = np.zeros((n_lat, n_lon), dtype=bool)
    if lsm_indices:
        lat_idx, lon_idx = np.array(lsm_indices).T
        mask2d[lat_idx, lon_idx] = True

    crps_spatial = np.where(mask2d[None, :, :], crps_map, np.nan)
    mean_crps = np.nanmean(crps_spatial)

    return {
        "mean_crps": float(mean_crps),
        "crps_spatial": crps_spatial.astype(np.float32),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    parser.add_argument(
        "--perturbation_type",
        type=str,
        choices=["gaussian", "perlin", "rfp"],
        default=None,
        help="Type of noise perturbation to use. If None, uses config default.",
    )
    args = parser.parse_args()

    cfg_hp = cfg.UQ.HYPERPARAMETER_SEARCH

    output_dir = cfg_hp.OUTPUT_DIR
    num_batches = cfg_hp.NUM_BATCHES
    ensemble_size = cfg_hp.ENSEMBLE_SIZE
    noise_scales = cfg_hp.NOISE_SCALES
    use_windpark_indices = cfg_hp.USE_WINDPARK_INDICES
    start_time = cfg_hp.START_TIME
    end_time = cfg_hp.END_TIME
    frequency = cfg_hp.FREQUENCY
    perturbation_type = (
        args.perturbation_type
        if args.perturbation_type is not None
        else cfg_hp.PERTURBATION_TYPE
    )

    if use_windpark_indices:
        mean_stds_path = cfg.UQ.REAL.MEAN_STDS_PATH
        model_path = cfg.UQ.REAL.MODEL_PATH
        output_dir = os.path.join(output_dir, perturbation_type, "real")
    else:
        mean_stds_path = cfg.UQ.SYNTH.MEAN_STDS_PATH
        model_path = cfg.UQ.SYNTH.MODEL_PATH
        output_dir = os.path.join(output_dir, perturbation_type, "synth")
    # Select perturbation function based on type
    if perturbation_type == "gaussian":
        perturbation_fn = random_noise_perturbation
        perturbation_prefix = "Gaussian"
    elif perturbation_type == "perlin":
        perturbation_fn = perlin_noise_perturbation
        perturbation_prefix = "Perlin"
    elif perturbation_type == "rfp":
        perturbation_fn = None
        perturbation_prefix = "RFP"

    # Setup distributed environment
    if args.dist:
        rank, world_size, local_rank = ddp_setup()
    else:
        rank = 0
        world_size = 1
        local_rank = 0

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    # Load model
    model = torch.load(model_path, map_location=device, weights_only=False)
    if args.dist:
        model = DDP(model, device_ids=[local_rank])
    model.to(device)
    model.eval()

    if rank == 0:
        utils.mkdirs(output_dir)

    if args.dist:
        torch.distributed.barrier()

    # Load data
    if use_windpark_indices:

        test_loader = create_single_windpark_dataloader(
            start_date=start_time,
            end_date=end_time,
            freq=frequency,
            shuffle=False,
            rank=rank,
            world_size=world_size,
            distributed=args.dist,
            use_new_era5_path=True,
            pin_memory=True,
        )
    else:

        test_loader = create_dataloader(
            start_time,
            end_time,
            frequency,
            cfg.PG.HORIZON,
            cfg.PG.TEST.BATCH_SIZE,
            False,  # No shuffle for inference
            args.dist,
        )

    lat = test_loader.dataset.era5_surface["latitude"].values.astype(np.float32)
    lon = test_loader.dataset.era5_surface["longitude"].values.astype(np.float32)

    if perturbation_type == "rfp":
        ds_upper, ds_surface = load_era5_data(cfg.ERA5_PATH)
        keys = pd.DatetimeIndex(ds_surface.indexes["time"])
    else:
        stds_upper, stds_surface = load_mean_stds(mean_stds_path)
        stds_upper = stds_upper.to(device)
        stds_surface = stds_surface.to(device)
        ds_upper = ds_surface = keys = None

    aux_constants = utils_data.loadAllConstants(device=device)

    # Get valid LSM indices for CRPS computation
    lsm_cpu = load_lsm_for_easyuq(device="cpu")
    lsm_indices = get_valid_lsm_indices(lsm_cpu)

    if use_windpark_indices:
        windpark_indices = get_valid_windpark_indices(
            xr.open_zarr(cfg.REAL_WINDPARKS.DATA_PATH)
        )
        # speed up using intersection of sets
        lsm_indices = list(set(lsm_indices) & set(windpark_indices))
        lsm_indices = [idx for idx in windpark_indices if idx in lsm_indices]

    # Results storage
    results_summary = []

    # Hyperparameter search loop
    for noise_scale in noise_scales:
        time_start = time.time()

        if rank == 0:
            print(f"\n{'='*60}")
            print(f"Testing {perturbation_type} noise_scale = {noise_scale}")
            print(f"{'='*60}")

        out_path = os.path.join(
            output_dir, f"{perturbation_prefix}_ns{noise_scale}.zarr"
        )
        crps_path = os.path.join(
            output_dir, f"{perturbation_prefix}_ns{noise_scale}_crps.zarr"
        )

        if rank == 0:
            if os.path.exists(out_path):
                raise FileExistsError(f"Zarr store at {out_path} already exists")
            if os.path.exists(crps_path):
                raise FileExistsError(f"Zarr store at {crps_path} already exists")

        if args.dist:
            torch.distributed.barrier()

        already_initialized = False
        all_forecasts = []
        all_targets = []
        all_timestamps = []

        # Generate ensemble forecasts
        for batch_id, batch in enumerate(test_loader):
            if batch_id >= num_batches:
                break

            if use_windpark_indices:
                (
                    input_upper,
                    input_surface,
                    _,
                    target_power,
                    _,
                    _,
                    periods,
                    _,
                    target_mask,
                ) = batch
            else:
                (input_upper, input_surface, _, target_power, _, _, periods) = batch
                target_mask = None

            input_upper = input_upper.to(device)
            input_surface = input_surface.to(device)
            target_power = target_power.to(device)

            forecast_batch = []

            for m in range(ensemble_size):
                if perturbation_type == "rfp":
                    t0 = np.datetime64(
                        datetime.strptime(periods[0][0], "%Y%m%d%H"), "ns"
                    )
                    pu_np, ps_np = random_field_perturbation(
                        ds_upper,
                        ds_surface,
                        keys,
                        t0,
                        alpha=noise_scale,
                        years=tuple(cfg.RFP.YEARS),
                        window_days=cfg.RFP.WINDOW_DAYS,
                    )
                    ip_u = (input_upper[0].cpu().numpy() + pu_np).astype(np.float32)
                    ip_s = (input_surface[0].cpu().numpy() + ps_np).astype(np.float32)
                    perturbed_upper = torch.from_numpy(ip_u).unsqueeze(0).to(device)
                    perturbed_surface = torch.from_numpy(ip_s).unsqueeze(0).to(device)
                else:
                    perturbed_upper, perturbed_surface = perturbation_fn(
                        input_upper.clone(),
                        input_surface.clone(),
                        noise_scale=noise_scale,
                        stds_upper=stds_upper,
                        stds_surface=stds_surface,
                    )
                forecast = model_inference_power(
                    model, perturbed_upper, perturbed_surface, aux_constants
                )
                forecast_np = forecast.squeeze().detach().cpu().numpy()
                forecast_batch.append(forecast_np)

            if rank == 0:
                print(f"Batch {batch_id} done")

            target_np = target_power.squeeze().detach().cpu().numpy()
            timestamp = periods[1][0]
            timestamp_np = np.datetime64(datetime.strptime(timestamp, "%Y%m%d%H"), "ns")
            timestamp_int = timestamp_np.astype("datetime64[ns]").astype("int64")
            timestamp_tensor = torch.tensor(
                timestamp_int, dtype=torch.int64, device=device
            )

            forecast_tensor = torch.stack(
                [torch.from_numpy(f).to(device) for f in forecast_batch], dim=0
            )
            target_tensor = torch.from_numpy(target_np).to(device)

            if args.dist:
                gathered_forecasts = [
                    torch.zeros_like(forecast_tensor) for _ in range(world_size)
                ]
                gathered_targets = [
                    torch.zeros_like(target_tensor) for _ in range(world_size)
                ]
                gathered_timestamps = [
                    torch.zeros_like(timestamp_tensor) for _ in range(world_size)
                ]
                torch.distributed.barrier()
                torch.distributed.all_gather(gathered_forecasts, forecast_tensor)
                torch.distributed.all_gather(gathered_targets, target_tensor)
                torch.distributed.all_gather(gathered_timestamps, timestamp_tensor)
            else:
                gathered_forecasts = [forecast_tensor]
                gathered_targets = [target_tensor]
                gathered_timestamps = [timestamp_tensor]

            if rank == 0:
                for i in range(world_size):
                    forecast_batch_np = gathered_forecasts[i].cpu().numpy()
                    target_np = gathered_targets[i].cpu().numpy()
                    ts = np.datetime64(int(gathered_timestamps[i].cpu().item()), "ns")

                    all_forecasts.append(forecast_batch_np)
                    all_targets.append(target_np)
                    all_timestamps.append(ts)

                    batch_ds = xr.Dataset(
                        {
                            "forecast": (
                                ["ensemble", "time", "lat", "lon"],
                                np.expand_dims(forecast_batch_np, axis=1),
                            ),
                            "target": (
                                ["time", "lat", "lon"],
                                np.expand_dims(target_np, axis=0),
                            ),
                        },
                        coords={
                            "ensemble": np.arange(ensemble_size),
                            "time": np.array([ts]),
                            "lat": lat,
                            "lon": lon,
                        },
                    )

                    if not already_initialized:
                        batch_ds.to_zarr(out_path, mode="w")
                        already_initialized = True
                    else:
                        batch_ds.to_zarr(
                            out_path, mode="a", append_dim="time", consolidated=True
                        )

        # Compute CRPS on rank 0
        if rank == 0:
            all_forecasts_array = np.array(
                all_forecasts
            )  # (n_samples, ensemble, lat, lon)
            all_targets_array = np.array(all_targets)  # (n_samples, lat, lon)

            # Reshape to (ensemble, time, lat, lon)
            forecasts_reshaped = np.transpose(all_forecasts_array, (1, 0, 2, 3))
            targets_reshaped = all_targets_array  # (time, lat, lon)

            crps_result = _compute_crps_for_batch(
                forecasts_reshaped, targets_reshaped, lsm_indices
            )
            mean_crps = crps_result["mean_crps"]
            crps_spatial = crps_result["crps_spatial"]

            # Save CRPS results
            crps_ds = xr.Dataset(
                {"crps": (["time", "lat", "lon"], crps_spatial)},
                coords={"time": all_timestamps, "lat": lat, "lon": lon},
            )
            crps_ds.attrs = {
                "perturbation_type": perturbation_type,
                "noise_scale": noise_scale,
                "mean_crps": float(mean_crps),
                "ensemble_size": ensemble_size,
                "num_batches": num_batches,
            }

            encoding = {
                "crps": {"compressor": zarr.Blosc(cname="lz4", clevel=5, shuffle=1)}
            }
            crps_ds.to_zarr(crps_path, mode="w", encoding=encoding)

            time_elapsed = time.time() - time_start
            results_summary.append(
                {
                    "noise_scale": noise_scale,
                    "mean_crps": float(mean_crps),
                    "time_seconds": time_elapsed,
                }
            )

            print(
                f"noise_scale={noise_scale}: mean_crps={mean_crps:.6f}, time={time_elapsed:.1f}s"
            )

    # Save summary results
    if rank == 0:
        summary_path = os.path.join(
            output_dir, f"hyperparameter_search_results_{perturbation_prefix}.zarr"
        )
        summary_ds = xr.Dataset(
            {
                "mean_crps": (
                    ["noise_scale"],
                    [r["mean_crps"] for r in results_summary],
                ),
                "time_seconds": (
                    ["noise_scale"],
                    [r["time_seconds"] for r in results_summary],
                ),
            },
            coords={"noise_scale": [r["noise_scale"] for r in results_summary]},
        )
        summary_ds.attrs = {
            "perturbation_type": perturbation_type,
            "ensemble_size": ensemble_size,
            "num_batches": num_batches,
            "creation_date": datetime.now().isoformat(),
        }
        summary_ds.to_zarr(summary_path, mode="w")

        print(f"\n{'='*60}")
        print("Hyperparameter Search Summary:")
        print(f"{'='*60}")
        for result in results_summary:
            print(
                f"noise_scale={result['noise_scale']:.2f}: mean_crps={result['mean_crps']:.6f}"
            )
        print(f"\nResults saved to {output_dir}")

    if args.dist:
        destroy_process_group()
