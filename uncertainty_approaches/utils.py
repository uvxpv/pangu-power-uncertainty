import sys

sys.path.append("/home/hk-project-ftp/ls4711/pangu-power-uncertainty")
import xarray as xr
from pangu_power.era5_data.config import cfg
import torch
from perlin_numpy import generate_perlin_noise_2d
import numpy as np
import math
import random
import calendar
from typing import Type, Union
from datetime import datetime, date, timedelta
import pandas as pd


def load_mean_stds(zarr_path: str) -> tuple:
    """
    Load pre-calculated mean standard deviations from zarr file.

    Args:
        zarr_path (str): Path to the zarr file containing mean standard deviations

    Returns:
        tuple: (upper_stds, surface_stds) as tensors ready for broadcasting
    """
    ds = xr.open_zarr(zarr_path)

    # reverse the order of pressure levels
    upper_stds = ds["upper_std"].values[:, ::-1].copy()
    surface_stds = ds["surface_std"].values

    # Load the standard deviations
    upper_stds = torch.from_numpy(upper_stds).float()  # Shape: (5, 13)
    surface_stds = torch.from_numpy(surface_stds).float()  # Shape: (4,)

    # Reshape for broadcasting with input tensors
    # upper_stds: (5, 13) -> (1, 5, 13, 1, 1) for broadcasting with (batch, 5, 13, H, W)
    # surface_stds: (4,) -> (1, 4, 1, 1) for broadcasting with (batch, 4, H, W)
    upper_stds = upper_stds.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # (1, 5, 13, 1, 1)
    surface_stds = surface_stds.unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # (1, 4, 1, 1)

    return upper_stds, surface_stds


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


def perlin_noise_perturbation(
    input_upper: torch.Tensor,
    input_surface: torch.Tensor,
    noise_scale: float = 0.01,
    stds_upper: torch.Tensor = None,
    stds_surface: torch.Tensor = None,
) -> tuple:
    """
    Add 2D Perlin noise (3 octaves) to upper and surface level input tensors.

    Adds spatially correlated Perlin noise perturbations to weather input tensors,
    scaled by variable-specific standard deviations. Perlin noise provides more
    realistic spatial correlations compared to uncorrelated Gaussian noise.
    Currently only supports batch size 1.

    Parameters
    ----------
    input_upper : torch.Tensor
        Upper level input tensor of shape (1, 5, 13, H, W) where 5 is the number
        of variables and 13 is the number of pressure levels.
    input_surface : torch.Tensor
        Surface level input tensor of shape (1, 4, H, W) where 4 is the number
        of surface variables.
    noise_scale : float, optional
        Global scale factor applied to the combined Perlin noise field, multiplied
        with per-variable standard deviation. Default is 0.01.
    stds_upper : torch.Tensor, optional
        Pre-calculated standard deviations for upper level variables, shape (1, 5, 13, 1, 1).
        If None, calculates per-sample standard deviations from the input data.
        Default is None.
    stds_surface : torch.Tensor, optional
        Pre-calculated standard deviations for surface level variables, shape (1, 4, 1, 1).
        If None, calculates per-sample standard deviations from the input data.
        Default is None.

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        Tuple containing (perturbed_upper, perturbed_surface) tensors of the same
        shape as the input tensors, with dtype float32.

    Notes
    -----
    Only works for batch size 1 currently. The Perlin noise is generated using
    3 octaves with the following parameters:
    - weights: [0.2, 0.1, 0.05]
    - periods per axis (res): [(12, 12), (24, 24), (48, 48)]

    The noise field is tileable in the longitude dimension (periodic boundary)
    but not in the latitude dimension. The resulting combined field is broadcast
    across variables/levels and scaled by each variable's spatial standard deviation
    and the provided noise_scale.
    """
    assert input_upper.dim() == 5 and input_upper.shape[0] == 1
    assert input_surface.dim() == 4 and input_surface.shape[0] == 1

    device = input_upper.device

    if stds_upper is not None and stds_surface is not None:
        # Use pre-calculated mean standard deviations
        stds_upper = stds_upper.to(device)
        stds_surface = stds_surface.to(device)
    else:
        # Original behavior: compute stds for each variable (across spatial dimensions)
        stds_upper = (
            input_upper.view(1, 5, 13, -1).std(dim=3, keepdim=True).view(1, 5, 13, 1, 1)
        )
        stds_surface = (
            input_surface.view(1, 4, -1).std(dim=2, keepdim=True).view(1, 4, 1, 1)
        )

    # Spatial dimensions
    H = input_surface.shape[-2]
    W = input_surface.shape[-1]

    # Helper: generate 3-octave Perlin field with specified weights/resolutions.
    # perlin-numpy requires shape to be a multiple of res for each octave; use 48 (lcm of 12,24,48).
    lcm_res = 48
    H_adj = math.ceil(H / lcm_res) * lcm_res  # 768 for H=721
    W_adj = math.ceil(W / lcm_res) * lcm_res  # 1440 for W=1440

    weights = [0.2, 0.1, 0.05]
    periods = [(12, 12), (24, 24), (48, 48)]

    combined = np.zeros((H_adj, W_adj), dtype=np.float32)
    for w, res in zip(weights, periods):
        perlin = generate_perlin_noise_2d(
            (H_adj, W_adj), res, tileable=(False, True)
        ).astype(
            np.float32
        )  # only tileable at longitude, through periodicity
        combined += w * perlin

    # Resize to (H, W) by cropping
    combined = combined[:H, :W]

    perlin_field = torch.from_numpy(combined).to(device=device, dtype=torch.float32)
    perlin_field = perlin_field.unsqueeze(0).unsqueeze(0).unsqueeze(0)  # (1,1,1,H,W)

    noise_upper = perlin_field * stds_upper * noise_scale
    noise_surface = (
        perlin_field.squeeze(2) * stds_surface * noise_scale
    )  # (1,1,H,W) broadcast to (1,4,1,1)

    perturbed_upper = input_upper + noise_upper
    perturbed_surface = input_surface + noise_surface

    return perturbed_upper.to(torch.float32), perturbed_surface.to(torch.float32)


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


def _total_energy_norm(ds_pl: xr.Dataset, ds_sfc: xr.Dataset) -> xr.DataArray:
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


def _pick_two_past_states(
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
    tau1, tau2 = _pick_two_past_states(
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

    Etot_diff = _total_energy_norm(delta_upper, delta_surf).compute().item()
    Etot_diff = max(Etot_diff, 1e-10)

    arr_up = delta_upper.to_array().compute().values
    arr_sf = delta_surf.to_array().compute().values

    pu_np = (alpha * arr_up / Etot_diff).astype(np.float32)
    # sort pressure levels in descending order, because it is done in the dataset -> see WindparkDataset, or EnergyDataset
    pu_np = pu_np[:, ::-1, :, :].copy()
    ps_np = (alpha * arr_sf / Etot_diff).astype(np.float32)

    return pu_np, ps_np
