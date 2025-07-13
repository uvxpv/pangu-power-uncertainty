import argparse
import os
import torch
from pangu_power.era5_data import utils, utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.finetune.finetune_power import create_dataloader, ddp_setup
from pangu_power.models.train_power import model_inference_power, calculate_loss, load_land_sea_mask
import xarray as xr
import numpy as np
from datetime import datetime
import torch.nn as nn
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import time
import pandas as pd
import random

def tke(ds_pl: xr.Dataset, ds_sfc: xr.Dataset) -> xr.DataArray:
    """
    Compute total-energy norm of the state: upper-air + surface.

    ds_pl: Dataset containing upper-air variables (U, V, T) with dims (level, latitude, longitude)
    ds_sfc: Dataset containing surface variable SP with dims (latitude, longitude)
    returns: DataArray scalar total energy
    """
    cc = dict()
    # Reference temperature
    cc['T_r'] = 300.
    # Reference pressure
    cc['P_r'] = 800.
    # gravitational acceleration
    cc['g'] = 9.80665
    # Molar gas constant
    cc['R'] = 8.314462618
    # dry air molecular weight
    cc['Md'] = 28.96546e-3
    # dry air gas constant
    cc['Rd'] = (cc['R'] \
        / cc['Md'])
    # dry air specific heat ratio
    cc['dry_air_spec_heat_ratio'] = 1.4
    # dry air specific heat at constant pressure
    cc['Cp_d'] = (cc['dry_air_spec_heat_ratio'] * cc['Rd'] \
        / (cc['dry_air_spec_heat_ratio'] - 1))
    # latitude weights for area
    lat = ds_pl.coords["latitude"]
    weights = np.cos(np.deg2rad(lat))
    weights.name = "weights"

    # upper-air kinetic + thermal proxy: dims (level, latitude, longitude)
    Etot1 = (1.0 / cc["g"]) * 0.5 * (
        ds_pl["u"]**2 + ds_pl["v"]**2 + (cc["Cp_d"]/cc["T_r"]) * ds_pl["t"]**2
    )
    Etot1_w = Etot1.weighted(weights)
    # mean over lon/lat then integrate over levels
    upper_term = Etot1_w.mean(("longitude", "latitude")).integrate("level")

    # surface pressure contribution
    # Add small epsilon to avoid log(0) and handle negative values
    msl_safe = np.maximum(ds_sfc["msl"], 1e-10)
    Etot2 = (0.5 * cc["Rd"] * cc["T_r"] * cc["P_r"] / cc["g"]) * (
        np.log(msl_safe)**2
    )
    Etot2_w = Etot2.weighted(weights)
    surf_term = Etot2_w.mean(("longitude", "latitude"))

    return upper_term + surf_term


def random_field_perturbation(
    ds_upper: xr.Dataset,
    ds_surface: xr.Dataset,
    keys: list[pd.Timestamp],
    t0: np.datetime64,
    alpha: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Random Field Perturbation (RFP): pick two past states in same month,
    compute their difference, normalize by total-energy norm, scale by alpha.

    ds_upper: xr.Dataset with variables at pressure-levels [time, level, latitude, longitude]
    ds_surface: xr.Dataset with surface variables [time, latitude, longitude]
    keys: list of pandas Timestamp for available times
    t0: initial datetime64 timestamp
    alpha: scaling perturbation magnitude
    """
    # 1) pick two random dates in same calendar month (exclude t0)
    month = pd.to_datetime(t0).month
    candidates = [k for k in keys if k.month == month and np.datetime64(k) != t0]
    tau1, tau2 = random.sample(candidates, 2)

    # 2) select two ERA5 states
    state1 = ds_upper.sel(time=tau1).drop_vars("time")
    state2 = ds_upper.sel(time=tau2).drop_vars("time")
    surf1  = ds_surface.sel(time=tau1).drop_vars("time")
    surf2  = ds_surface.sel(time=tau2).drop_vars("time")

    # 3) compute differences
    delta_upper = state1 - state2    # Dataset U,V,T dims(level,lat,lon)
    delta_surf  = surf1  - surf2     # Dataset msl dims(lat,lon)

    # 4) compute total-energy norm of the difference
    Etot_diff = tke(delta_upper, delta_surf).item()
    Etot_diff = max(Etot_diff, 1e-12)

    # 5) convert differences Dataset to numpy arrays
    arr_up = delta_upper.to_array().values  # shape (var, level, lat, lon)
    arr_sf = delta_surf.to_array().values   # shape (var, lat, lon)

    # 6) scale by alpha and normalize
    pu_np = (alpha * arr_up / Etot_diff).astype(np.float32)
    ps_np = (alpha * arr_sf / Etot_diff).astype(np.float32)

    return pu_np, ps_np



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/fformula2-lora/24/models/best_model.pth", help="Path to saved model checkpoint")
    parser.add_argument("--output_dir", type=str, default="./ensemble_forecast_output", help="Directory to save outputs")
    parser.add_argument("--num_batches", type=int, default=100, help="Number of batches to process")
    parser.add_argument("--dist", action="store_true", help="Enable distributed mode")
    parser.add_argument("--ensemble_size", type=int, default=50, help="Number of ensemble members")
    parser.add_argument("--noise_scale", type=float, default=5e6, help="Scale of the noise (multiplied with per-variable std)")
    args = parser.parse_args()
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


    model = torch.load(args.model_path, map_location=device)
    if args.dist:
        model = DDP(model, device_ids=[local_rank])
        
    model.to(device)
    model.eval()
    if rank == 0:
        utils.mkdirs(args.output_dir)

    # Sync before all processes start
    if args.dist:
        torch.distributed.barrier()
    # Load data + constants
    # 2021-12-21 2021-12-22 ... 2022-12-18 -> currently the testset for the easyuq method
    test_loader = create_dataloader(
        '20211220',
        # cfg.PG.TEST.START_TIME,
        '20221218',
        #cfg.PG.TEST.END_TIME,
        cfg.PG.TEST.FREQUENCY,
        cfg.PG.HORIZON,
        1, #cfg.PG.TEST.BATCH_SIZE,
        shuffle=False,
        distributed=args.dist,
    )
    # grab the full ERA5 xarrays & time keys from the dataset
    ds_up   = test_loader.dataset.era5_upper   # xr.Dataset [time, level, lat, lon]
    ds_sfc  = test_loader.dataset.era5_surface # xr.Dataset [time, lat, lon]
    keys    = test_loader.dataset.keys         # list of pandas.Timestamp

    lat = test_loader.dataset.era5_surface["latitude"].values
    lon = test_loader.dataset.era5_surface["longitude"].values
    lat = lat.astype(np.float32)
    lon = lon.astype(np.float32)

    # Rank 0 initializes output
    if rank == 0:
        out_path = os.path.join(args.output_dir, f"Ensemble_Forecast_RFP_{args.noise_scale}.zarr")
        if os.path.exists(out_path):
            print(f"Removing previous output at {out_path}")
            import shutil
            shutil.rmtree(out_path)

    aux_constants = utils_data.loadAllConstants(device=device)
    for batch_id, batch in enumerate(test_loader):
        if batch_id >= args.num_batches:
            break

        input_upper, input_surface, _, target_power, _, _, periods = batch
        # periods is a tuple (start_str, end_str)
        t0 = np.datetime64(datetime.strptime(periods[0][0], "%Y%m%d%H"), 'ns')  # this is your initial forecast time

        input_upper = input_upper.to(device)
        input_surface = input_surface.to(device)
        target_power = target_power.to(device)

        forecast_batch = []
        loss_batch = []

        for m in range(args.ensemble_size):
            # call random‐field perturbation
            pu_np, ps_np = random_field_perturbation(
                ds_up, ds_sfc, keys, t0, alpha=args.noise_scale  # or use a separate alpha flag
            )

            # now add your delta to the input batch
            # drop batch dim, add perturbation, re‐insert batch dim
            ip_u = (input_upper[0].cpu().numpy() + pu_np).astype(np.float32)
            ip_s = (input_surface[0].cpu().numpy() + ps_np).astype(np.float32)

            # convert back to torch and move to device
            perturbed_upper   = torch.from_numpy(ip_u).unsqueeze(0).to(device)
            perturbed_surface = torch.from_numpy(ip_s).unsqueeze(0).to(device)


            forecast = model_inference_power(model, perturbed_upper, perturbed_surface, aux_constants)
            lsm_expanded = load_land_sea_mask(forecast.device)
            forecast = forecast * lsm_expanded

            forecast_np = forecast.squeeze().detach().cpu().numpy()
            forecast_batch.append(forecast_np)

            loss_val = calculate_loss(forecast, target_power, nn.L1Loss(), lsm_expanded).item()
            loss_batch.append(loss_val)

            print(f"[RANK {rank}] Batch {batch_id} ensemble {m} done. Loss: {loss_val}")

        target_np = target_power.squeeze().detach().cpu().numpy()
        timestamp = periods[1][0]
        timestamp_np = np.datetime64(datetime.strptime(timestamp, "%Y%m%d%H"), 'ns')

        # Sync
        if args.dist:
            torch.distributed.barrier()

        # ToDo: only saves on rank 0 currently without merging results
        # Only rank 0 writes
        if rank == 0:
            batch_ds = xr.Dataset(
                {
                    "forecast": (["ensemble", "time", "lat", "lon"],
                                np.expand_dims(np.array(forecast_batch), axis=1)),
                    "target": (["time", "lat", "lon"],
                            np.expand_dims(target_np, axis=0)),
                },
                coords={
                    "ensemble": np.arange(args.ensemble_size),
                    "time": np.array([timestamp_np]),
                    "lat": lat,
                    "lon": lon,
                },
            )

            if not already_initialized:
                batch_ds.to_zarr(out_path, mode="w") # we overwrite files if the same output directory is used
                already_initialized = True
            else:
                batch_ds.to_zarr(out_path, mode="a", append_dim="time", consolidated=True)
    # Done
    if rank == 0:
        print(f"Saved Zarr dataset to {out_path}")

    time_end = time.time()
    print(f"[RANK {rank}] Time taken: {time_end - time_start:.2f}s")
    if args.dist:
        destroy_process_group()
