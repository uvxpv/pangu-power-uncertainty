#!/usr/bin/env python3
"""
Compute PIT (Probability Integral Transform) for ensemble forecasts and save to Zarr.

This script computes PIT values from ensemble forecasts using either deterministic
mid-rank tie handling or randomized rank (better suited for discrete/step ECDF) handling. The structure mirrors the CRPS
script, but focuses on PIT computation. Only sea points (or windpark points if
specified) are computed, with land points set to NaN in the output.

The output is saved as a Zarr dataset with compression, preserving the spatial
and temporal structure of the input forecast data.
"""

import os
import numpy as np
import xarray as xr
import zarr
from dask.diagnostics import ProgressBar
from datetime import datetime
import argparse
import pangu_power.era5_data.config as cfg

from uncertainty_approaches.easyuq.run_euq import (
    get_valid_lsm_indices,
    load_lsm_for_easyuq,
    get_valid_windpark_indices,
)


def _pit_midrank_1d(forecast_members: np.ndarray, observation: float) -> float:
    """Compute deterministic PIT using mid-rank handling of ties for one point/time.

    The mid-rank rule creates many PIT values around 0.5 due to clipping at 0 and 1.
    This method uses a deterministic approach to handle ties in the ensemble forecast.

    Formula: PIT = (k + 0.5 * ties) / N where
      - k is the number of ensemble members strictly less than observation
      - ties is the number of ensemble members equal to observation
      - N is the number of valid (finite) ensemble members

    Args:
        forecast_members: Array of ensemble forecast values for a single point/time.
        observation: Observed value for the same point/time.

    Returns:
        PIT value as float32, or NaN if observation is non-finite or if there are
        no valid ensemble members.
    """
    y = np.float32(observation)
    if not np.isfinite(y):
        return np.nan

    f = np.asarray(forecast_members, dtype=np.float32)
    valid = np.isfinite(f)
    n = int(np.count_nonzero(valid))
    if n == 0:
        return np.nan

    fv = f[valid]
    k = int(np.count_nonzero(fv < y))
    ties = int(np.count_nonzero(fv == y))
    return np.float32((k + 0.5 * ties) / float(n))


def pit_randomized_rank_1d(
    forecast_members: np.ndarray, observation: float, rng=None
) -> float:
    """Compute randomized PIT for an ensemble forecast.

    This method handles discrete/step ECDF properly by randomizing the rank when
    ties occur. The randomization ensures uniform distribution under the null
    hypothesis of perfect calibration.

    Formula: PIT = (a + u * (b - a)) / (n + 1) where
      - a is the number of ensemble members strictly less than observation
      - b is the number of ensemble members less than or equal to observation
      - u is a random number from [0, 1)
      - n is the number of valid ensemble members

    Args:
        forecast_members: Array of ensemble forecast values for a single point/time.
        observation: Observed value for the same point/time.
        rng: Optional numpy random number generator. If None, creates a new one.

    Returns:
        Randomized PIT value as float32, or NaN if observation is non-finite or
        if there are no valid ensemble members.
    """
    if rng is None:
        rng = np.random.default_rng()

    y = np.float32(observation)
    if not np.isfinite(y):
        return np.nan

    f = np.asarray(forecast_members, dtype=np.float32)
    valid = np.isfinite(f)
    n = int(np.count_nonzero(valid))
    if n == 0:
        return np.nan

    fv = f[valid]
    a = int(np.count_nonzero(fv < y))
    b = int(np.count_nonzero(fv <= y))
    u = rng.random()
    return np.float32((a + u * (b - a)) / (n + 1))


def main():
    """Main function to compute PIT from ensemble forecasts and save to Zarr.

    Loads ensemble forecast data, computes PIT values for sea points (or windpark
    points if specified), reconstructs the full grid with land points as NaN,
    and saves the result to a Zarr file with compression.
    """
    parser = argparse.ArgumentParser(
        description="Compute PIT from ensemble forecasts and save to Zarr."
    )
    parser.add_argument(
        "input_zarr",
        type=str,
        help="Path to input Zarr file containing ensemble forecasts (forecast and target variables).",
    )
    parser.add_argument(
        "--use_windpark_indices",
        action="store_true",
        help="Use windpark indices instead of all sea points.",
    )
    parser.set_defaults(use_windpark_indices=True)
    args = parser.parse_args()
    use_windpark_indices = args.use_windpark_indices
    input_zarr = args.input_zarr

    # Generate output path from input path
    output_zarr = os.path.join(
        os.path.dirname(input_zarr),
        os.path.basename(input_zarr).replace(".zarr", "_pit.zarr"),
    )

    # Create output directory
    os.makedirs(os.path.dirname(output_zarr), exist_ok=True)

    print("Loading ensemble forecast data...")
    ds = xr.open_zarr(input_zarr)
    print(f"Dataset: {ds}")

    # Get data and load all into memory for faster computation (analogous to CRPS script)
    print("Loading data into memory...")
    forecast = ds["forecast"].load()  # (ensemble, time, lat, lon)
    target = ds["target"].load()  # (time, lat, lon)
    print("Data loaded into memory successfully!")

    print("Loading land-sea mask...")
    lsm = load_lsm_for_easyuq(device="cpu")
    lsm_indices = get_valid_lsm_indices(lsm)
    if use_windpark_indices:
        windpark_indices = get_valid_windpark_indices(
            xr.open_zarr(cfg.__C.REAL_WINDPARKS.DATA_PATH)
        )
        # speed up using numpy list comprehension
        valid_lsm_indices = [idx for idx in windpark_indices if idx in lsm_indices]
    else:
        valid_lsm_indices = lsm_indices
    print(f"Found {len(valid_lsm_indices)} valid sea points")

    # Stack spatial dimensions and extract sea points only
    fc_flat = forecast.stack(space=("lat", "lon"))  # (ensemble, time, space)
    obs_flat = target.stack(space=("lat", "lon"))  # (time, space)

    # Convert valid indices to flat indices
    n_lon = int(lsm.shape[1])  # 1440
    flat_idx = [ilat * n_lon + ilon for ilat, ilon in valid_lsm_indices]

    # Extract only sea points - faster
    fc_sea = fc_flat.isel(space=flat_idx)  # (ensemble, time, space_sea)
    obs_sea = obs_flat.isel(space=flat_idx)  # (time, space_sea)

    print(
        f"Computing PIT only for {len(flat_idx)} sea points (instead of all {fc_flat.shape[-1]} points)..."
    )

    # Compute PIT only on sea points
    pit_sea = xr.apply_ufunc(
        # _pit_midrank_1d,
        pit_randomized_rank_1d,
        fc_sea,
        obs_sea,
        input_core_dims=[["ensemble"], []],
        output_core_dims=[[]],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[np.float32],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )

    print("Reconstructing full grid with land points as NaN...")
    # Reconstruct full grid: create full PIT array and fill only sea points
    n_time, n_lat, n_lon = target.shape
    pit_full = np.full((n_time, n_lat, n_lon), np.nan, dtype=np.float32)

    # Fill sea points with computed PIT values
    with ProgressBar():
        pit_sea_values = pit_sea.compute()  # (time, space_sea)

    for i, (lat_idx, lon_idx) in enumerate(valid_lsm_indices):
        pit_full[:, lat_idx, lon_idx] = pit_sea_values[:, i]

    # Convert back to xarray with proper coordinates
    pit_masked = xr.DataArray(
        pit_full,
        dims=["time", "lat", "lon"],
        coords={
            "time": target.coords["time"],
            "lat": target.coords["lat"],
            "lon": target.coords["lon"],
        },
    )

    # Add metadata
    pit_masked.attrs = {
        "long_name": "Probability Integral Transform (PIT)",
        "units": "1",
        "description": "PIT computed from ensemble forecasts with deterministic mid-rank tie handling; land points set to NaN",
        "tie_handling": "mid-rank (k + 0.5 * ties) / N",
        "computation_date": datetime.now().isoformat(),
        "source_file": input_zarr,
        "valid_sea_points": len(valid_lsm_indices),
    }

    # Data is already computed, just assign
    print("Final PIT data ready!")
    pit_computed = pit_masked

    # Create output dataset
    output_ds = xr.Dataset({"pit": pit_computed})

    # Add global attributes
    output_ds.attrs = {
        "title": "PIT from Ensemble Forecasts",
        "source": "Computed from ensemble forecasts using deterministic mid-rank PIT",
        "creation_date": datetime.now().isoformat(),
        "input_file": input_zarr,
        "land_points_masked": True,
    }

    # Save to Zarr with compression
    print(f"Saving to {output_zarr}...")
    encoding = {
        "pit": {
            "compressor": zarr.Blosc(cname="zstd", clevel=3),
            "chunks": (46, 91, 180),
        },
    }

    output_ds.to_zarr(output_zarr, mode="w", encoding=encoding)

    # Print statistics
    sea_pit = pit_computed.where(~np.isnan(pit_computed))
    print("\nPIT Statistics (sea points only):")
    print(f"  Mean: {float(sea_pit.mean()):.6f}")
    print(f"  Std:  {float(sea_pit.std()):.6f}")
    print(f"  Min:  {float(sea_pit.min()):.6f}")
    print(f"  Max:  {float(sea_pit.max()):.6f}")

    print(f"\nSaved PIT data to: {output_zarr}")
    print(f"Dataset shape: {pit_computed.shape}")

    # Verify the output
    print("\nVerifying output...")
    test_ds = xr.open_zarr(output_zarr)
    print(f"Saved dataset: {test_ds}")


if __name__ == "__main__":
    main()
