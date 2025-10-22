import argparse
import os
import sys

sys.path.append("/home/hk-project-ftp/ls4711/pangu-power-uncertainty")
from sympy import false
import torch
from pangu_power.era5_data import utils, utils_data
from pangu_power.era5_data.config import cfg
from pangu_power.finetune.finetune_power import create_dataloader, ddp_setup
from pangu_power.models.train_power import model_inference_power, load_land_sea_mask
import xarray as xr
import numpy as np
from datetime import datetime, date, timedelta
from torch.distributed import destroy_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
import time
from pangu_power.finetune.finetune_windparks import create_windpark_dataloaders
import properscoring as ps
import zarr
from uncertainty_approaches.perlin_noise.perlin_noise import perlin_noise_perturbation
import pandas as pd
import random
import calendar
from typing import Type, Union
from uncertainty_approaches.easyuq.run_euq import (
    get_valid_lsm_indices,
    load_lsm_for_easyuq,
    get_valid_windpark_indices,
)


def load_mean_stds(zarr_path: str) -> tuple:
    """
    Load pre-calculated mean standard deviations from zarr file.

    Args:
        zarr_path (str): Path to the zarr file containing mean standard deviations

    Returns:
        tuple: (upper_stds, surface_stds) as tensors ready for broadcasting
    """
    ds = xr.open_zarr(zarr_path)
    upper_stds = ds["upper_std"].values[:, ::-1].copy()
    surface_stds = ds["surface_std"].values

    upper_stds = torch.from_numpy(upper_stds).float()
    surface_stds = torch.from_numpy(surface_stds).float()

    upper_stds = upper_stds.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
    surface_stds = surface_stds.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)

    return upper_stds, surface_stds


def tke(ds_pl: xr.Dataset, ds_sfc: xr.Dataset) -> xr.DataArray:
    """
    Compute total-energy norm of the state: upper-air + surface.
    """
    cc = dict()
    cc["T_r"] = 300.0
    cc["P_r"] = 800.0
    cc["g"] = 9.80665
    cc["R"] = 8.314462618
    cc["Md"] = 28.96546e-3
    cc["Rd"] = cc["R"] / cc["Md"]
    cc["dry_air_spec_heat_ratio"] = 1.4
    cc["Cp_d"] = (
        cc["dry_air_spec_heat_ratio"] * cc["Rd"] / (cc["dry_air_spec_heat_ratio"] - 1)
    )

    lat = ds_pl.coords["latitude"]
    weights = np.cos(np.deg2rad(lat))
    weights.name = "weights"

    Etot1 = (
        (1.0 / cc["g"])
        * 0.5
        * (
            ds_pl["u"] ** 2
            + ds_pl["v"] ** 2
            + (cc["Cp_d"] / cc["T_r"]) * ds_pl["t"] ** 2
        )
    )
    Etot1_w = Etot1.weighted(weights)
    upper_term = Etot1_w.mean(("longitude", "latitude")).integrate("level")

    msl_safe = np.maximum(ds_sfc["msl"], 1e-10)
    Etot2 = (0.5 * cc["Rd"] * cc["T_r"] * cc["P_r"] / cc["g"]) * (np.log(msl_safe) ** 2)
    Etot2_w = Etot2.weighted(weights)
    surf_term = Etot2_w.mean(("longitude", "latitude"))

    return upper_term + surf_term


def _days_in_year(year: int) -> int:
    return 366 if calendar.isleap(year) else 365


def _random_date_near_doy_in_year(
    doy: int, year: int, window: int, rng: random.Random
) -> date:
    """
    Choose a random date in `year` whose day-of-year is within ±window of `doy`,
    clamped to [1, days_in_year(year)].
    """
    dmax = _days_in_year(year)
    start = max(1, doy - window)
    end = min(dmax, doy + window)
    sel_doy = rng.randint(start, end)
    return date(year, 1, 1) + timedelta(days=sel_doy - 1)


def pick_two_past_states(
    t0: Type[Union[date, datetime]],
    years: Type[Union[tuple[int, ...], list[int]]] = (2018, 2019, 2020),
    window_days: int = 20,
    seed: Type[Union[int, None]] = None,
) -> tuple[date, date]:
    """
    Pick tau_1 and tau_2 from different years in `years`, uniformly at random
    within a ±`window_days` DOY range around t0's DOY (clamped to the year).
    """
    if isinstance(t0, datetime):
        t0 = t0.date()

    rng = random.Random(seed) if seed is not None else random
    years_list = list(years)
    if len(years_list) < 2:
        raise ValueError("Need at least two candidate years to ensure different years.")

    doy = t0.timetuple().tm_yday
    y1, y2 = rng.sample(years_list, 2)

    tau_1 = _random_date_near_doy_in_year(doy, y1, window_days, rng)
    tau_2 = _random_date_near_doy_in_year(doy, y2, window_days, rng)
    return tau_1, tau_2


def random_field_perturbation(
    ds_upper: xr.Dataset,
    ds_surface: xr.Dataset,
    keys: list[pd.Timestamp],
    t0: np.datetime64,
    alpha: float = 0.05,
    years: tuple[int, ...] = (2018, 2019, 2020),
    window_days: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Random Field Perturbation (RFP): pick two past states from different years
    within a DOY window, compute their difference, normalize by total-energy norm,
    scale by alpha.
    """
    tau1, tau2 = pick_two_past_states(
        pd.to_datetime(t0).date(), years=years, window_days=window_days
    )

    tau1_ts = pd.Timestamp(tau1)
    tau2_ts = pd.Timestamp(tau2)

    state1 = ds_upper.sel(time=tau1_ts).drop_vars("time")
    state2 = ds_upper.sel(time=tau2_ts).drop_vars("time")
    surf1 = ds_surface.sel(time=tau1_ts).drop_vars("time")
    surf2 = ds_surface.sel(time=tau2_ts).drop_vars("time")

    delta_upper = state1 - state2
    delta_surf = surf1 - surf2

    Etot_diff = tke(delta_upper, delta_surf).compute().item()
    Etot_diff = max(Etot_diff, 1e-10)

    arr_up = delta_upper.to_array().compute().values
    arr_sf = delta_surf.to_array().compute().values

    pu_np = (alpha * arr_up / Etot_diff).astype(np.float32)
    # sort pressure levels in descending order, because it is done in the dataset -> see WindparkDataset, or EnergyDataset
    pu_np = pu_np[:, ::-1, :, :].copy()
    ps_np = (alpha * arr_sf / Etot_diff).astype(np.float32)

    return pu_np, ps_np


def random_noise_perturbation(
    input_upper: torch.Tensor,
    input_surface: torch.Tensor,
    noise_scale: float = 0.01,
    stds_upper: torch.Tensor = None,
    stds_surface: torch.Tensor = None,
) -> tuple:
    """
    Adds Gaussian noise to upper and surface level input tensors.

    Args:
        input_upper (torch.Tensor): Tensor of shape (1, 5, 13, H, W)
        input_surface (torch.Tensor): Tensor of shape (1, 4, H, W)
        noise_scale (float): Scale of the noise (multiplied with per-variable std)
        mean_stds_path (str): Path to zarr file with pre-calculated mean standard deviations

    Returns:
        tuple: Perturbed tensors of same shape as inputs
    """
    assert input_upper.dim() == 5 and input_upper.shape[0] == 1
    assert input_surface.dim() == 4 and input_surface.shape[0] == 1

    device = input_upper.device

    if stds_upper is not None and stds_surface is not None:
        stds_upper = stds_upper.to(device)
        stds_surface = stds_surface.to(device)
    else:
        stds_upper = (
            input_upper.view(1, 5, 13, -1).std(dim=3, keepdim=True).view(1, 5, 13, 1, 1)
        )
        stds_surface = (
            input_surface.view(1, 4, -1).std(dim=2, keepdim=True).view(1, 4, 1, 1)
        )

    noise_upper = torch.randn_like(input_upper) * stds_upper * noise_scale
    noise_surface = torch.randn_like(input_surface) * stds_surface * noise_scale

    perturbed_upper = input_upper + noise_upper
    perturbed_surface = input_surface + noise_surface

    return perturbed_upper.to(torch.float32), perturbed_surface.to(torch.float32)


def compute_crps_for_batch(
    forecast: np.ndarray, target: np.ndarray, lsm_indices: list
) -> dict:
    """
    forecast: (ensemble, time, lat, lon)
    target:   (time,     lat, lon)
    """
    # vectorized CRPS over axis=0 (ensemble)
    crps_map = ps.crps_ensemble(
        target.astype(np.float32), forecast.astype(np.float32), axis=0
    )  # (time, lat, lon)

    # build a 2D mask once, then broadcast over time
    n_time, n_lat, n_lon = target.shape[0], target.shape[1], target.shape[2]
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


def load_era5_data(filepath: str) -> tuple[xr.Dataset, xr.Dataset]:
    """Load ERA5 upper and surface data.
    copied from WindparkDataset to allow for differrent era5 path outside loader"""
    era5_data = xr.open_zarr(filepath)

    if filepath == cfg.ERA5_PATH:
        # the mapping/renaming is only needed when loading from intial era5 path in the config file
        # in the new one the names are already inplace
        # ERA5_PATH was from Elias and just ranges to 2023-01-09, the new path ranges from 2021-01-01 to 2023-12-31 but only has 24 hours resolution
        variable_mapping = {
            "geopotential": "z",
            "specific_humidity": "q",
            "temperature": "t",
            "u_component_of_wind": "u",
            "v_component_of_wind": "v",
            "mean_sea_level_pressure": "msl",
            "10m_u_component_of_wind": "u10",
            "10m_v_component_of_wind": "v10",
            "2m_temperature": "t2m",
        }
        # Select and rename variables according to the mapping
        era5_data = era5_data[list(variable_mapping.keys())].rename(variable_mapping)

    # Split into upper and surface variables
    upper_vars = ["z", "q", "t", "u", "v"]
    surface_vars = ["msl", "u10", "v10", "t2m"]
    era5_upper = era5_data[upper_vars]
    era5_surface = era5_data[surface_vars]

    return era5_upper, era5_surface


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model_path",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/pangu_power/result/real_data/lora_ups_r16_from_ups/models/best_model.pth",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/ensemble_forecast_output/hyperparam_search_rfp_real_1e8_final",
    )
    parser.add_argument("--num_batches", type=int, default=1000)
    parser.add_argument("--dist", action="store_true")
    parser.add_argument("--ensemble_size", type=int, default=50)
    parser.add_argument(
        "--noise_scales", type=float, nargs="+", default=[1e8]
    )  # np.linspace(66666666.67, 83333333.33, 10)
    parser.add_argument(
        "--mean_stds_path_real",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/uncertainty_approaches/gaussian_pertubation/mean_stds_2022_corrected.zarr",
    )
    parser.add_argument(
        "--mean_stds_path_synth",
        type=str,
        default="/home/hk-project-ftp/ls4711/pangu-power-uncertainty/uncertainty_approaches/gaussian_pertubation/mean_stds_2019_2020_corrected.zarr",
    )
    parser.add_argument("--use_windpark_indices", type=bool, default=True)
    parser.add_argument(
        "--perturbation_type",
        type=str,
        choices=["gaussian", "perlin", "rfp"],
        default="rfp",
        help="Type of noise perturbation to use",
    )
    parser.add_argument(
        "--rfp_years",
        type=int,
        nargs="+",
        default=[2018, 2019, 2020],
        help="Years to sample from for RFP (requires at least 2 years)",
    )
    parser.add_argument(
        "--rfp_window_days",
        type=int,
        default=20,
        help="Window size in days around target DOY for RFP sampling",
    )
    args = parser.parse_args()
    use_windpark_indices = args.use_windpark_indices

    if use_windpark_indices:
        mean_stds_path = args.mean_stds_path_real
    else:
        mean_stds_path = args.mean_stds_path_synth

    # Select perturbation function based on type
    if args.perturbation_type == "gaussian":
        perturbation_fn = random_noise_perturbation
        perturbation_prefix = "Gaussian"
    elif args.perturbation_type == "perlin":
        perturbation_fn = perlin_noise_perturbation
        perturbation_prefix = "Perlin"
    elif args.perturbation_type == "rfp":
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
    model = torch.load(args.model_path, map_location=device)
    if args.dist:
        model = DDP(model, device_ids=[local_rank])
    model.to(device)
    model.eval()

    if rank == 0:
        utils.mkdirs(args.output_dir)

    if args.dist:
        torch.distributed.barrier()

    # Load data
    if use_windpark_indices:
        _, test_loader, _ = create_windpark_dataloaders(rank, world_size, args.dist)
    else:
        test_loader = create_dataloader(
            cfg.PG.TEST.START_TIME,
            cfg.PG.TEST.END_TIME,
            cfg.PG.TEST.FREQUENCY,
            cfg.PG.HORIZON,
            cfg.PG.TEST.BATCH_SIZE,
            True,
            args.dist,
        )

    lat = test_loader.dataset.era5_surface["latitude"].values.astype(np.float32)
    lon = test_loader.dataset.era5_surface["longitude"].values.astype(np.float32)

    if args.perturbation_type == "rfp":
        # ds_upper = test_loader.dataset.era5_upper
        # ds_surface = test_loader.dataset.era5_surface
        ds_upper, ds_surface = load_era5_data(cfg.ERA5_PATH)
        # keys = test_loader.dataset.keys
        keys = pd.DatetimeIndex(ds_surface.indexes["time"])
    else:
        stds_upper, stds_surface = load_mean_stds(mean_stds_path)
        stds_upper = stds_upper.to(device)
        stds_surface = stds_surface.to(device)
        ds_upper = ds_surface = keys = None

    aux_constants = utils_data.loadAllConstants(device=device)
    lsm_expanded = load_land_sea_mask(device)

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
    for noise_scale in args.noise_scales:
        time_start = time.time()

        if rank == 0:
            print(f"\n{'='*60}")
            print(f"Testing {args.perturbation_type} noise_scale = {noise_scale}")
            print(f"{'='*60}")

        out_path = os.path.join(
            args.output_dir, f"{perturbation_prefix}_ns{noise_scale}.zarr"
        )
        crps_path = os.path.join(
            args.output_dir, f"{perturbation_prefix}_ns{noise_scale}_crps.zarr"
        )

        if rank == 0:
            if os.path.exists(out_path):
                import shutil

                shutil.rmtree(out_path)
            if os.path.exists(crps_path):
                import shutil

                shutil.rmtree(crps_path)

        if args.dist:
            torch.distributed.barrier()

        already_initialized = False
        all_forecasts = []
        all_targets = []
        all_timestamps = []

        # Generate ensemble forecasts
        for batch_id, batch in enumerate(test_loader):
            if batch_id >= args.num_batches:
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
            if target_mask is not None:
                target_mask = target_mask.to(device)

            forecast_batch = []

            for m in range(args.ensemble_size):
                if args.perturbation_type == "rfp":
                    t0 = np.datetime64(
                        datetime.strptime(periods[0][0], "%Y%m%d%H"), "ns"
                    )
                    pu_np, ps_np = random_field_perturbation(
                        ds_upper,
                        ds_surface,
                        keys,
                        t0,
                        alpha=noise_scale,
                        years=tuple(args.rfp_years),
                        window_days=args.rfp_window_days,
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
                            "ensemble": np.arange(args.ensemble_size),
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

            crps_result = compute_crps_for_batch(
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
                "perturbation_type": args.perturbation_type,
                "noise_scale": noise_scale,
                "mean_crps": float(mean_crps),
                "ensemble_size": args.ensemble_size,
                "num_batches": args.num_batches,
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
            args.output_dir, f"hyperparameter_search_results_{perturbation_prefix}.zarr"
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
            "perturbation_type": args.perturbation_type,
            "ensemble_size": args.ensemble_size,
            "num_batches": args.num_batches,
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
        print(f"\nResults saved to {args.output_dir}")

    if args.dist:
        destroy_process_group()
