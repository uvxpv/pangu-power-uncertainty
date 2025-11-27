"""
Random Field Perturbation (RFP) ensemble forecasting module.

This module generates ensemble forecasts using Random Field Perturbation, which
creates perturbations by selecting two past states from the same calendar month,
computing their difference, and normalizing by the total-energy norm. This approach
provides physically realistic perturbations that respect the dynamics of the system.
"""

import argparse
import os
import torch
from pangu_power.era5_data import utils, utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.finetune.finetune_power import ddp_setup, create_dataloader
from pangu_power.finetune.finetune_windparks import create_single_windpark_dataloader
from pangu_power.models.train_power import model_inference_power
import xarray as xr
import numpy as np
import pandas as pd
from datetime import datetime
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import time
from uncertainty_approaches.utils import load_era5_data, random_field_perturbation

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    args = parser.parse_args()

    cfg_rfp = cfg.UQ.RFP

    output_dir = cfg_rfp.OUTPUT_DIR
    num_batches = cfg_rfp.NUM_BATCHES
    ensemble_size = cfg_rfp.ENSEMBLE_SIZE
    noise_scale = cfg_rfp.NOISE_SCALE
    start_time = cfg_rfp.START_TIME
    end_time = cfg_rfp.END_TIME
    frequency = cfg_rfp.FREQUENCY
    use_windpark_indices = cfg_rfp.USE_WINDPARK_INDICES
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
        output_dir = os.path.join(output_dir, "real")
    else:
        model_path = cfg.UQ.SYNTH.MODEL_PATH
        output_dir = os.path.join(output_dir, "synth")

    model = torch.load(model_path, map_location=device, weights_only=False)
    if args.dist:
        model = DDP(model, device_ids=[local_rank])

    model.to(device)
    model.eval()
    if rank == 0:
        utils.mkdirs(output_dir)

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
            distributed=args.dist,
            use_new_era5_path=use_windpark_indices,  # if on real wind farms use the new era5 path, otherwise use the old one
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

    ds_upper, ds_surface = load_era5_data(cfg.ERA5_PATH)
    keys = pd.DatetimeIndex(ds_surface.indexes["time"])

    lat = test_loader.dataset.era5_surface["latitude"].values
    lon = test_loader.dataset.era5_surface["longitude"].values
    lat = lat.astype(np.float32)
    lon = lon.astype(np.float32)

    # Initialize output path
    current_time = int(time.time())
    out_path = os.path.join(output_dir, f"RFP_{current_time}_{int(noise_scale)}.zarr")

    # Only rank 0 removes previous output
    if rank == 0:
        if os.path.exists(out_path):
            raise FileExistsError(f"Zarr store at {out_path} already exists")

    # Sync after cleanup
    if args.dist:
        torch.distributed.barrier()

    aux_constants = utils_data.loadAllConstants(device=device)

    for batch_id, batch in enumerate(test_loader):
        if batch_id >= num_batches:
            break

        # Windpark dataset may include masks as last two elements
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
        # periods is a tuple (start_str, end_str)
        t0 = np.datetime64(datetime.strptime(periods[0][0], "%Y%m%d%H"), "ns")

        input_upper = input_upper.to(device)
        input_surface = input_surface.to(device)
        target_power = target_power.to(device)

        forecast_batch = []

        for m in range(ensemble_size):
            # call random‐field perturbation
            t0 = np.datetime64(datetime.strptime(periods[0][0], "%Y%m%d%H"), "ns")
            pu_np, ps_np = random_field_perturbation(
                ds_upper,
                ds_surface,
                keys,
                t0,
                alpha=noise_scale,
                years=tuple(cfg.RFP.YEARS),
                window_days=cfg.RFP.WINDOW_DAYS,
            )

            # now add your delta to the input batch
            ip_u = (input_upper[0].cpu().numpy() + pu_np).astype(np.float32)
            ip_s = (input_surface[0].cpu().numpy() + ps_np).astype(np.float32)

            # convert back to torch and move to device
            perturbed_upper = torch.from_numpy(ip_u).unsqueeze(0).to(device)
            perturbed_surface = torch.from_numpy(ip_s).unsqueeze(0).to(device)

            forecast = model_inference_power(
                model, perturbed_upper, perturbed_surface, aux_constants
            )

            forecast_np = forecast.squeeze().detach().cpu().numpy()
            forecast_batch.append(forecast_np)

            print(f"[RANK {rank}] Batch {batch_id} ensemble {m} done")

        target_np = target_power.squeeze().detach().cpu().numpy()
        timestamp = periods[1][0]
        timestamp_np = np.datetime64(datetime.strptime(timestamp, "%Y%m%d%H"), "ns")

        # Convert timestamp to tensor for gathering
        timestamp_int = timestamp_np.astype("datetime64[ns]").astype("int64")
        timestamp_tensor = torch.tensor(timestamp_int, dtype=torch.int64, device=device)

        # Prepare tensors for all_gather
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

            # Sync then gather
            torch.distributed.barrier()
            torch.distributed.all_gather(gathered_forecasts, forecast_tensor)
            torch.distributed.all_gather(gathered_targets, target_tensor)
            torch.distributed.all_gather(gathered_timestamps, timestamp_tensor)
        else:
            gathered_forecasts = [forecast_tensor]
            gathered_targets = [target_tensor]
            gathered_timestamps = [timestamp_tensor]

        # Only rank 0 writes to avoid conflicts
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
                    batch_ds.to_zarr(out_path, mode="w")
                    already_initialized = True
                else:
                    batch_ds.to_zarr(
                        out_path, mode="a", append_dim="time", consolidated=True
                    )

            print(f"[RANK {rank}] Saved batch {batch_id}")

        # Optional sync after writing
        if args.dist:
            torch.distributed.barrier()

    # Done
    if rank == 0:
        print(f"Saved Zarr dataset to {out_path}")

    time_end = time.time()
    print(f"[RANK {rank}] Time taken: {time_end - time_start:.2f}s")
    if args.dist:
        destroy_process_group()
