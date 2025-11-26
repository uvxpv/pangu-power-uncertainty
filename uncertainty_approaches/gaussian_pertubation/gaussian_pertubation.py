"""
Gaussian perturbation ensemble forecasting module.

This module generates ensemble forecasts by adding Gaussian noise perturbations
to input weather data and running multiple model inferences. The perturbations
can use either pre-calculated mean standard deviations (the preferred way) or per-sample standard
deviations computed from the input data.
"""

import argparse
import os
import torch
from pangu_power.era5_data import utils, utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.finetune.finetune_power import create_dataloader, ddp_setup
from pangu_power.models.train_power import (
    model_inference_power,
    load_land_sea_mask,
)
import xarray as xr
import numpy as np
from datetime import datetime
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import time
from pangu_power.finetune.finetune_windparks import create_single_windpark_dataloader
from uncertainty_approaches.utils import load_mean_stds, random_noise_perturbation

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    args = parser.parse_args()

    cfg_gaussian = cfg.UQ.GAUSSIAN

    output_dir = cfg_gaussian.OUTPUT_DIR
    num_batches = cfg_gaussian.NUM_BATCHES
    ensemble_size = cfg_gaussian.ENSEMBLE_SIZE
    noise_scale = cfg_gaussian.NOISE_SCALE
    start_time = cfg_gaussian.START_TIME
    end_time = cfg_gaussian.END_TIME
    frequency = cfg_gaussian.FREQUENCY
    use_windpark_indices = cfg_gaussian.USE_WINDPARK_INDICES
    time_start = time.time()
    already_initialized = False

    try:
        if args.dist:
            rank, world_size, local_rank = ddp_setup()
        else:
            rank = 0
            world_size = 1
            local_rank = 0
    except RuntimeError as e:
        print(f"Distributed setup failed: {e}")
        exit(1)

    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)

    if use_windpark_indices:
        model_path = cfg.UQ.REAL.MODEL_PATH
        mean_stds_path = cfg.UQ.REAL.MEAN_STDS_PATH
        output_dir = os.path.join(output_dir, "real")
    else:
        model_path = cfg.UQ.SYNTH.MODEL_PATH
        mean_stds_path = cfg.UQ.SYNTH.MEAN_STDS_PATH
        output_dir = os.path.join(output_dir, "synth")

    model = torch.load(model_path, map_location=device, weights_only=False)
    if args.dist:
        model = DDP(model, device_ids=[local_rank])

    model.to(device)
    model.eval()
    if rank == 0:
        utils.mkdirs(output_dir)

        # Log which standard deviation approach is being used
        if mean_stds_path is not None:
            print(
                f"Using pre-calculated mean standard deviations from: {mean_stds_path}"
            )
            if not os.path.exists(mean_stds_path):
                print(f"ERROR: Mean stds file not found at {mean_stds_path}")
                exit(1)
        else:
            print("Using per-sample standard deviations (original approach)")

    # Sync before all processes start
    if args.dist:
        torch.distributed.barrier()

    # Load data + constants
    if use_windpark_indices:
        test_loader = create_single_windpark_dataloader(
            start_date=start_time,
            end_date=end_time,
            freq=frequency,
            shuffle=False,
            rank=rank,
            world_size=world_size,
            use_new_era5_path=True,
            pin_memory=True,
        )
    else:
        test_loader = create_dataloader(
            start_time,
            end_time,
            frequency,
            cfg.PG.HORIZON,
            1,  # Batch size
            False,
            args.dist,
        )
    lat = test_loader.dataset.era5_surface["latitude"].values
    lon = test_loader.dataset.era5_surface["longitude"].values
    lat = lat.astype(np.float32)
    lon = lon.astype(np.float32)

    # Rank 0 initializes output
    if rank == 0:
        out_path = os.path.join(
            output_dir, f"Gaussian_{int(time.time())}_{noise_scale}.zarr"
        )
        if os.path.exists(out_path):
            raise FileExistsError(f"Zarr store at {out_path} already exists")

    aux_constants = utils_data.loadAllConstants(device=device)
    # Load land-sea mask once on the correct device
    lsm_expanded = load_land_sea_mask(device)

    stds_upper, stds_surface = load_mean_stds(mean_stds_path)
    stds_upper = stds_upper.to(device)
    stds_surface = stds_surface.to(device)

    for batch_id, batch in enumerate(test_loader):
        if batch_id >= num_batches:
            break

        # Windpark dataset returns masks as last two elements
        # (input_upper, input_surface, input_power, target_power, target_upper, target_surface, periods, input_mask, target_mask)
        if len(batch) == 9:
            (
                input_upper,
                input_surface,
                _input_power,
                target_power,
                _target_upper,
                _target_surface,
                periods,
                _input_mask,
                target_mask,
            ) = batch
        else:
            (
                input_upper,
                input_surface,
                _input_power,
                target_power,
                _target_upper,
                _target_surface,
                periods,
            ) = batch
            target_mask = None

        input_upper = input_upper.to(device)
        input_surface = input_surface.to(device)
        target_power = target_power.to(device)
        if target_mask is not None:
            target_mask = target_mask.to(device)

        forecast_batch = []

        for m in range(ensemble_size):
            perturbed_upper, perturbed_surface = random_noise_perturbation(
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

            print(f"[RANK {rank}] Batch {batch_id} ensemble {m} done")

        target_np = target_power.squeeze().detach().cpu().numpy()
        timestamp = periods[1][0]
        timestamp_np = np.datetime64(datetime.strptime(timestamp, "%Y%m%d%H"), "ns")
        timestamp_int = timestamp_np.astype("datetime64[ns]").astype("int64")
        timestamp_tensor = torch.tensor(timestamp_int, dtype=torch.int64, device=device)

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

            # Sync
            torch.distributed.barrier()

            torch.distributed.all_gather(gathered_forecasts, forecast_tensor)
            torch.distributed.all_gather(gathered_targets, target_tensor)
            torch.distributed.all_gather(gathered_timestamps, timestamp_tensor)
        else:
            gathered_forecasts = [forecast_tensor]
            gathered_targets = [target_tensor]
            gathered_timestamps = [timestamp_tensor]

        # Only rank 0 writes
        if rank == 0:
            for i in range(world_size):
                forecast_batch = gathered_forecasts[i].cpu().numpy()
                target_np = gathered_targets[i].cpu().numpy()
                ts = np.datetime64(int(gathered_timestamps[i].cpu().item()), "ns")

                batch_ds = xr.Dataset(
                    {
                        "forecast": (
                            ["ensemble", "time", "lat", "lon"],
                            np.expand_dims(np.array(forecast_batch), axis=1),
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
                    batch_ds.to_zarr(
                        out_path, mode="w"
                    )  # we overwrite files if the same output directory is used
                    already_initialized = True
                else:
                    batch_ds.to_zarr(
                        out_path, mode="a", append_dim="time", consolidated=True
                    )
        print(f"[RANK {rank}] Batch {batch_id} done.")
    # Done
    if rank == 0:
        print(f"Saved Zarr dataset to {out_path}")

    time_end = time.time()
    print(f"[RANK {rank}] Time taken: {time_end - time_start:.2f}s")
    if args.dist:
        destroy_process_group()
